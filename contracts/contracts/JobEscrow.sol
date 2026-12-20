// SPDX-License-Identifier: LicenseRef-MITNC-1.0
pragma solidity ^0.8.28;

import {IERC20} from "@openzeppelin/contracts/token/ERC20/IERC20.sol";
import {SafeERC20} from "@openzeppelin/contracts/token/ERC20/utils/SafeERC20.sol";
import {AccessControl} from "@openzeppelin/contracts/access/AccessControl.sol";
import {ReentrancyGuard} from "@openzeppelin/contracts/utils/ReentrancyGuard.sol";
import {MerkleProof} from "@openzeppelin/contracts/utils/cryptography/MerkleProof.sol";

/// @notice Holds each sponsor's job budget and pays nodes from Merkle roots published by the
/// job's coordinator.
///
/// Per-job accounting (all amounts in token units):
///   budget       = rewardPerRound * rounds
///   feeDeposit   = budget * feeBps / 10000 (rounded down), pulled on top of the budget
///   finalTotal   = cumulative rewards covered by the latest final root, <= budget
///   feePaid      = floor(finalTotal * feeBps / 10000), so feePaid <= feeDeposit always
///   claimedTotal = paid to nodes so far, never above finalTotal
/// What the contract owes for an open job is budget + feeDeposit - feePaid - claimedTotal; for a
/// closed job it is finalTotal - claimedTotal. Both are covered by the tokens deposited for that
/// job and by nothing else, so one job can never spend another job's funds.
contract JobEscrow is AccessControl, ReentrancyGuard {
    using SafeERC20 for IERC20;

    bytes32 public constant ARBITER_ROLE = keccak256("ARBITER_ROLE");
    uint16 public constant MAX_FEE_BPS = 1000;
    uint256 private constant BPS = 10_000;

    struct Job {
        address sponsor;
        address coordinator;
        bytes32 specHash;
        uint256 rewardPerRound;
        uint32 rounds;
        uint32 finalRounds;
        bool closed;
        uint64 closeRequestedAt; // 0 while the sponsor has not asked to close
        bytes32 finalRoot;
        uint256 finalTotal;
        uint256 feeDeposit;
        uint256 feePaid;
        uint256 claimedTotal;
    }

    struct PendingRoot {
        bool exists;
        bool challenged;
        bytes32 root;
        uint256 cumulativeTotal;
        uint32 roundsCompleted;
        uint64 proposedAt;
        uint64 finalizableAt;
        bool everChallenged; // stays true after an arbiter accepts, unlike `challenged`
        bool beforeClose; // proposed before the sponsor asked to close
    }

    IERC20 public immutable token;
    uint16 public immutable feeBps;
    address public immutable treasury;
    uint64 public immutable challengePeriod;
    uint64 public immutable arbiterTimeout;
    uint64 public immutable closeDelay;

    uint256 public jobCount;
    mapping(uint256 => Job) private _jobs;
    mapping(uint256 => PendingRoot) private _pending;
    mapping(uint256 => mapping(address => uint256)) private _claimed;

    event JobCreated(
        uint256 indexed jobId,
        address indexed sponsor,
        address indexed coordinator,
        bytes32 specHash,
        uint256 rewardPerRound,
        uint32 rounds,
        uint256 feeDeposit
    );
    event RootProposed(
        uint256 indexed jobId, bytes32 root, uint256 cumulativeTotal, uint32 roundsCompleted, uint64 finalizableAt
    );
    event RootChallenged(uint256 indexed jobId, bytes32 root, uint64 finalizableAt);
    event ChallengeResolved(uint256 indexed jobId, bytes32 root, bool accepted);
    event RootFinalized(uint256 indexed jobId, bytes32 root, uint256 cumulativeTotal, uint32 roundsCompleted, uint256 fee);
    event Claimed(uint256 indexed jobId, address indexed account, uint256 amount, uint256 cumulativeAmount);
    event CloseRequested(uint256 indexed jobId, uint64 closableAt);
    event CloseClockRestarted(uint256 indexed jobId, uint64 closableAt);
    event JobClosed(uint256 indexed jobId, address indexed sponsor, uint256 refund, uint256 feeRefund);

    error ZeroAddress();
    error ZeroAmount();
    error FeeTooHigh();
    error InvalidPeriods();
    error UnexpectedTransferAmount();
    error UnknownJob();
    error NotSponsor();
    error NotCoordinator();
    error JobIsClosed();
    error RootAlreadyPending();
    error NoPendingRoot();
    error TotalNotIncreasing();
    error RoundsOutOfRange();
    error TotalExceedsRounds();
    error ProposalWindowClosed();
    error ChallengeWindowOver();
    error AlreadyChallenged();
    error NotChallenged();
    error NotFinalizable(uint64 finalizableAt);
    error NoFinalRoot();
    error InvalidProof();
    error NothingToClaim();
    error ExceedsFinalTotal();
    error CloseAlreadyRequested();
    error CloseNotRequested();
    error CloseNotReady(uint64 closableAt);
    error RootStillPending();

    constructor(
        IERC20 token_,
        uint16 feeBps_,
        address treasury_,
        uint64 challengePeriod_,
        uint64 arbiterTimeout_,
        uint64 closeDelay_,
        address admin
    ) {
        if (address(token_) == address(0) || treasury_ == address(0) || admin == address(0)) revert ZeroAddress();
        if (feeBps_ > MAX_FEE_BPS) revert FeeTooHigh();
        if (challengePeriod_ == 0 || arbiterTimeout_ == 0 || closeDelay_ < 2 * challengePeriod_) revert InvalidPeriods();
        token = token_;
        feeBps = feeBps_;
        treasury = treasury_;
        challengePeriod = challengePeriod_;
        arbiterTimeout = arbiterTimeout_;
        closeDelay = closeDelay_;
        _grantRole(DEFAULT_ADMIN_ROLE, admin);
        _grantRole(ARBITER_ROLE, admin);
    }

    // ------------------------------------------------------------------ views

    function getJob(uint256 jobId) external view returns (Job memory) {
        return _job(jobId);
    }

    function getPendingRoot(uint256 jobId) external view returns (PendingRoot memory) {
        _job(jobId);
        return _pending[jobId];
    }

    function claimed(uint256 jobId, address account) external view returns (uint256) {
        return _claimed[jobId][account];
    }

    /// @notice Tokens the contract still owes on account of this job.
    function outstanding(uint256 jobId) external view returns (uint256) {
        Job storage j = _job(jobId);
        if (j.closed) return j.finalTotal - j.claimedTotal;
        return j.rewardPerRound * j.rounds + j.feeDeposit - j.feePaid - j.claimedTotal;
    }

    function leafHash(uint256 jobId, address account, uint256 cumulativeAmount) public pure returns (bytes32) {
        return keccak256(bytes.concat(keccak256(abi.encode(jobId, account, cumulativeAmount))));
    }

    // ------------------------------------------------------------------ sponsor

    /// @notice Locks `rewardPerRound * rounds` plus the protocol fee for that budget.
    function createJob(bytes32 specHash, uint256 rewardPerRound, uint32 rounds, address coordinator)
        external
        nonReentrant
        returns (uint256 jobId)
    {
        if (rewardPerRound == 0 || rounds == 0) revert ZeroAmount();
        if (coordinator == address(0)) revert ZeroAddress();
        uint256 budget = rewardPerRound * rounds;
        uint256 feeDeposit = (budget * feeBps) / BPS;

        jobId = ++jobCount;
        Job storage j = _jobs[jobId];
        j.sponsor = msg.sender;
        j.coordinator = coordinator;
        j.specHash = specHash;
        j.rewardPerRound = rewardPerRound;
        j.rounds = rounds;
        j.feeDeposit = feeDeposit;
        emit JobCreated(jobId, msg.sender, coordinator, specHash, rewardPerRound, rounds, feeDeposit);

        uint256 total = budget + feeDeposit;
        uint256 before = token.balanceOf(address(this));
        token.safeTransferFrom(msg.sender, address(this), total);
        if (token.balanceOf(address(this)) - before != total) revert UnexpectedTransferAmount();
    }

    /// @notice Sponsor disputes the pending root during its challenge period.
    function challengeRoot(uint256 jobId) external {
        Job storage j = _job(jobId);
        if (msg.sender != j.sponsor) revert NotSponsor();
        PendingRoot storage p = _pending[jobId];
        if (!p.exists) revert NoPendingRoot();
        if (p.challenged) revert AlreadyChallenged();
        if (block.timestamp >= p.finalizableAt) revert ChallengeWindowOver();
        p.challenged = true;
        p.everChallenged = true;
        p.finalizableAt = uint64(block.timestamp) + arbiterTimeout;
        emit RootChallenged(jobId, p.root, p.finalizableAt);
    }

    function requestClose(uint256 jobId) external {
        Job storage j = _job(jobId);
        if (msg.sender != j.sponsor) revert NotSponsor();
        if (j.closed) revert JobIsClosed();
        if (j.closeRequestedAt != 0) revert CloseAlreadyRequested();
        j.closeRequestedAt = uint64(block.timestamp);
        emit CloseRequested(jobId, uint64(block.timestamp) + closeDelay);
    }

    /// @notice Callable by anyone after `closeDelay`, with no root pending. Refunds the sponsor
    /// everything never finalized plus the fee that was never charged. Finalized rewards stay
    /// claimable.
    function close(uint256 jobId) external nonReentrant {
        Job storage j = _job(jobId);
        if (j.closed) revert JobIsClosed();
        if (j.closeRequestedAt == 0) revert CloseNotRequested();
        uint64 closableAt = j.closeRequestedAt + closeDelay;
        if (block.timestamp < closableAt) revert CloseNotReady(closableAt);
        if (_pending[jobId].exists) revert RootStillPending();

        uint256 refund = j.rewardPerRound * j.rounds - j.finalTotal;
        uint256 feeRefund = j.feeDeposit - j.feePaid;
        j.closed = true;
        j.feePaid = j.feeDeposit; // nothing of the fee deposit is left to account for
        emit JobClosed(jobId, j.sponsor, refund, feeRefund);
        uint256 total = refund + feeRefund;
        if (total != 0) token.safeTransfer(j.sponsor, total);
    }

    // ------------------------------------------------------------------ coordinator

    function proposeRoot(uint256 jobId, bytes32 root, uint256 cumulativeTotal, uint32 roundsCompleted) external {
        Job storage j = _job(jobId);
        if (msg.sender != j.coordinator) revert NotCoordinator();
        if (j.closed) revert JobIsClosed();
        if (_pending[jobId].exists) revert RootAlreadyPending();
        // Once the sponsor asked to close, a root must still be finalizable before the job can close.
        if (j.closeRequestedAt != 0 && block.timestamp + challengePeriod > j.closeRequestedAt + closeDelay) {
            revert ProposalWindowClosed();
        }
        if (root == bytes32(0) || cumulativeTotal <= j.finalTotal) revert TotalNotIncreasing();
        if (roundsCompleted < j.finalRounds || roundsCompleted > j.rounds) revert RoundsOutOfRange();
        if (cumulativeTotal > j.rewardPerRound * roundsCompleted) revert TotalExceedsRounds();

        uint64 finalizableAt = uint64(block.timestamp) + challengePeriod;
        _pending[jobId] = PendingRoot(true, false, root, cumulativeTotal, roundsCompleted, uint64(block.timestamp), finalizableAt, false, j.closeRequestedAt == 0);
        emit RootProposed(jobId, root, cumulativeTotal, roundsCompleted, finalizableAt);
    }

    // ------------------------------------------------------------------ arbiter

    /// @notice accept = the root stands and may be finalized now; reject = it is discarded.
    function resolveChallenge(uint256 jobId, bool accept) external onlyRole(ARBITER_ROLE) {
        _job(jobId);
        PendingRoot storage p = _pending[jobId];
        if (!p.exists) revert NoPendingRoot();
        if (!p.challenged) revert NotChallenged();
        bytes32 root = p.root;
        if (accept) {
            p.challenged = false;
            p.finalizableAt = uint64(block.timestamp);
        } else {
            _restartCloseClock(jobId, p);
            delete _pending[jobId];
        }
        emit ChallengeResolved(jobId, root, accept);
    }

    // ------------------------------------------------------------------ anyone

    /// @notice Makes the pending root final and pays the protocol fee on the newly finalized amount.
    /// A challenged root with no ruling becomes finalizable `arbiterTimeout` after the challenge.
    function finalizeRoot(uint256 jobId) external nonReentrant {
        Job storage j = _job(jobId);
        PendingRoot memory p = _pending[jobId];
        if (!p.exists) revert NoPendingRoot();
        if (block.timestamp < p.finalizableAt) revert NotFinalizable(p.finalizableAt);

        // The fee on the cumulative total is monotone and rounds down, so the fee paid over the life
        // of a job is at most floor(budget * feeBps / 10000) = feeDeposit.
        uint256 feeTarget = (p.cumulativeTotal * feeBps) / BPS;
        uint256 fee = feeTarget - j.feePaid;

        j.finalRoot = p.root;
        j.finalTotal = p.cumulativeTotal;
        j.finalRounds = p.roundsCompleted;
        j.feePaid = feeTarget;
        _restartCloseClock(jobId, p);
        delete _pending[jobId];
        emit RootFinalized(jobId, p.root, p.cumulativeTotal, p.roundsCompleted, fee);
        if (fee != 0) token.safeTransfer(treasury, fee);
    }

    /// @notice Pays `account` what the final root says it has earned, minus what it already took.
    function claim(uint256 jobId, address account, uint256 cumulativeAmount, bytes32[] calldata proof)
        external
        nonReentrant
    {
        Job storage j = _job(jobId);
        if (j.finalRoot == bytes32(0)) revert NoFinalRoot();
        if (!MerkleProof.verifyCalldata(proof, j.finalRoot, leafHash(jobId, account, cumulativeAmount))) {
            revert InvalidProof();
        }
        uint256 already = _claimed[jobId][account];
        if (cumulativeAmount <= already) revert NothingToClaim();
        uint256 amount = cumulativeAmount - already;
        // Even a malicious root cannot make the job pay out more than it finalized.
        if (j.claimedTotal + amount > j.finalTotal) revert ExceedsFinalTotal();

        _claimed[jobId][account] = cumulativeAmount;
        j.claimedTotal += amount;
        emit Claimed(jobId, account, amount, cumulativeAmount);
        token.safeTransfer(account, amount);
    }

    // ------------------------------------------------------------------ internal

    /// @dev A root that was pending (or challenged) when the sponsor asked to close must not be
    /// able to eat the coordinator's chance to propose what it earned afterwards. When such a root
    /// is settled the close clock restarts. Roots proposed after the request, and never challenged,
    /// do not restart it, so a coordinator cannot hold the refund hostage with endless tiny roots.
    function _restartCloseClock(uint256 jobId, PendingRoot memory p) private {
        Job storage j = _jobs[jobId];
        if (j.closeRequestedAt != 0 && (p.beforeClose || p.everChallenged)) {
            j.closeRequestedAt = uint64(block.timestamp);
            emit CloseClockRestarted(jobId, uint64(block.timestamp) + closeDelay);
        }
    }

    function _job(uint256 jobId) private view returns (Job storage j) {
        j = _jobs[jobId];
        if (j.sponsor == address(0)) revert UnknownJob();
    }
}
