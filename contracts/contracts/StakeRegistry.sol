// SPDX-License-Identifier: LicenseRef-MITNC-1.0
pragma solidity ^0.8.28;

import {IERC20} from "@openzeppelin/contracts/token/ERC20/IERC20.sol";
import {SafeERC20} from "@openzeppelin/contracts/token/ERC20/utils/SafeERC20.sol";
import {AccessControl} from "@openzeppelin/contracts/access/AccessControl.sol";
import {ReentrancyGuard} from "@openzeppelin/contracts/utils/ReentrancyGuard.sol";

/// @notice Nodes bond tokens here to take part in training. Misbehaviour is punished by a slash
/// that is proposed by the coordinator, delayed, and can be vetoed by a guardian.
///
/// Accounting, per node:  bonded stake + unbonding amount = everything the node has deposited and
/// not yet withdrawn. `reserved` is the sum of pending slash amounts. It never exceeds that total,
/// and a withdrawal can never take the total below `reserved`.
contract StakeRegistry is AccessControl, ReentrancyGuard {
    using SafeERC20 for IERC20;

    bytes32 public constant SLASHER_ROLE = keccak256("SLASHER_ROLE");
    bytes32 public constant GUARDIAN_ROLE = keccak256("GUARDIAN_ROLE");

    enum SlashStatus {
        None,
        Pending,
        Executed,
        Vetoed
    }

    struct Slash {
        address node;
        uint256 amount;
        uint64 executableAt;
        bytes32 evidence;
        SlashStatus status;
    }

    struct Unbonding {
        uint256 amount;
        uint64 releaseAt;
    }

    IERC20 public immutable token;
    uint256 public immutable minStake;
    uint64 public immutable unbondingPeriod;
    uint64 public immutable slashDelay;
    address public immutable treasury;

    mapping(address => uint256) private _stake;
    mapping(address => Unbonding) private _unbonding;
    mapping(address => uint256) public reserved;
    mapping(uint256 => Slash) private _slashes;
    uint256 public slashCount;
    /// @notice Slash id that used an evidence hash (0 = unused). Stays set after a veto, so one
    /// piece of evidence can never slash twice, even if the coordinator retries a transaction.
    mapping(bytes32 => uint256) public slashIdOfEvidence;

    event Staked(address indexed node, uint256 amount, uint256 newStake);
    event UnstakeRequested(address indexed node, uint256 amount, uint256 unbondingTotal, uint64 releaseAt);
    event Withdrawn(address indexed node, uint256 amount, uint256 unbondingLeft);
    event SlashProposed(
        uint256 indexed id, address indexed node, uint256 amount, bytes32 evidence, uint64 executableAt
    );
    event SlashExecuted(uint256 indexed id, address indexed node, uint256 amount, uint256 fromStake, uint256 fromUnbonding);
    event SlashVetoed(uint256 indexed id, address indexed node, uint256 amount);

    error ZeroAddress();
    error ZeroAmount();
    error InvalidPeriods();
    error InsufficientStake();
    error UnexpectedTransferAmount();
    error NothingToWithdraw();
    error StillUnbonding(uint64 releaseAt);
    error NothingToSlash();
    error ZeroEvidence();
    error DuplicateEvidence(uint256 existingId);
    error UnknownSlash();
    error SlashNotPending();
    error SlashNotReady(uint64 executableAt);

    constructor(
        IERC20 token_,
        uint256 minStake_,
        uint64 unbondingPeriod_,
        uint64 slashDelay_,
        address treasury_,
        address admin
    ) {
        if (address(token_) == address(0) || treasury_ == address(0) || admin == address(0)) revert ZeroAddress();
        if (minStake_ == 0) revert ZeroAmount();
        if (unbondingPeriod_ <= slashDelay_) revert InvalidPeriods();
        token = token_;
        minStake = minStake_;
        unbondingPeriod = unbondingPeriod_;
        slashDelay = slashDelay_;
        treasury = treasury_;
        _grantRole(DEFAULT_ADMIN_ROLE, admin);
        _grantRole(GUARDIAN_ROLE, admin);
    }

    // ------------------------------------------------------------------ views

    function stakeOf(address node) external view returns (uint256) {
        return _stake[node];
    }

    function unbondingOf(address node) external view returns (uint256 amount, uint64 releaseAt) {
        Unbonding storage u = _unbonding[node];
        return (u.amount, u.releaseAt);
    }

    /// @notice Bonded stake must cover the minimum on top of everything already reserved for slashes.
    function isActive(address node) external view returns (bool) {
        return _stake[node] >= minStake + reserved[node];
    }

    function getSlash(uint256 id) external view returns (Slash memory) {
        return _slashes[id];
    }

    /// @notice What `withdraw` would pay out right now.
    function withdrawable(address node) public view returns (uint256) {
        Unbonding storage u = _unbonding[node];
        if (u.amount == 0 || block.timestamp < u.releaseAt) return 0;
        uint256 total = _stake[node] + u.amount;
        uint256 res = reserved[node];
        if (total <= res) return 0;
        uint256 free = total - res;
        return free < u.amount ? free : u.amount;
    }

    // ------------------------------------------------------------------ staking

    function stake(uint256 amount) external nonReentrant {
        if (amount == 0) revert ZeroAmount();
        _stake[msg.sender] += amount;
        emit Staked(msg.sender, amount, _stake[msg.sender]);
        _pull(msg.sender, amount);
    }

    /// @notice Moves bonded stake into the unbonding queue. Unbonding stake is still slashable.
    /// Each request restarts the waiting time for the whole unbonding amount.
    function requestUnstake(uint256 amount) external nonReentrant {
        if (amount == 0) revert ZeroAmount();
        uint256 bonded = _stake[msg.sender];
        if (amount > bonded) revert InsufficientStake();
        Unbonding storage u = _unbonding[msg.sender];
        _stake[msg.sender] = bonded - amount;
        u.amount += amount;
        u.releaseAt = uint64(block.timestamp) + unbondingPeriod;
        emit UnstakeRequested(msg.sender, amount, u.amount, u.releaseAt);
    }

    /// @notice Pays out matured unbonding stake, except what pending slashes still put at risk.
    function withdraw() external nonReentrant {
        Unbonding storage u = _unbonding[msg.sender];
        if (u.amount == 0) revert NothingToWithdraw();
        if (block.timestamp < u.releaseAt) revert StillUnbonding(u.releaseAt);
        uint256 amount = withdrawable(msg.sender);
        if (amount == 0) revert NothingToWithdraw();
        u.amount -= amount;
        emit Withdrawn(msg.sender, amount, u.amount);
        token.safeTransfer(msg.sender, amount);
    }

    // ------------------------------------------------------------------ slashing

    /// @notice Reserves up to `amount` of the node's deposit for a slash. The reservation is clamped
    /// to what is not already reserved, so reserved amounts can never exceed the node's deposit.
    function proposeSlash(address node, uint256 amount, bytes32 evidence)
        external
        onlyRole(SLASHER_ROLE)
        returns (uint256 id)
    {
        if (evidence == bytes32(0)) revert ZeroEvidence();
        uint256 existing = slashIdOfEvidence[evidence];
        if (existing != 0) revert DuplicateEvidence(existing);
        if (amount == 0) revert ZeroAmount();
        uint256 total = _stake[node] + _unbonding[node].amount;
        uint256 res = reserved[node];
        if (total <= res) revert NothingToSlash();
        uint256 free = total - res;
        if (amount > free) amount = free;

        id = ++slashCount;
        slashIdOfEvidence[evidence] = id;
        uint64 executableAt = uint64(block.timestamp) + slashDelay;
        _slashes[id] = Slash(node, amount, executableAt, evidence, SlashStatus.Pending);
        reserved[node] = res + amount;
        emit SlashProposed(id, node, amount, evidence, executableAt);
    }

    /// @notice Anyone may execute once the delay has passed. Takes bonded stake first, then unbonding.
    function executeSlash(uint256 id) external nonReentrant {
        Slash storage s = _slashes[id];
        if (s.status == SlashStatus.None) revert UnknownSlash();
        if (s.status != SlashStatus.Pending) revert SlashNotPending();
        if (block.timestamp < s.executableAt) revert SlashNotReady(s.executableAt);

        address node = s.node;
        uint256 amount = s.amount;
        s.status = SlashStatus.Executed;
        reserved[node] -= amount;

        uint256 bonded = _stake[node];
        uint256 fromStake = amount < bonded ? amount : bonded;
        uint256 fromUnbonding = amount - fromStake;
        _stake[node] = bonded - fromStake;
        if (fromUnbonding != 0) _unbonding[node].amount -= fromUnbonding; // reverts on underflow: cannot happen

        emit SlashExecuted(id, node, amount, fromStake, fromUnbonding);
        token.safeTransfer(treasury, amount);
    }

    function vetoSlash(uint256 id) external onlyRole(GUARDIAN_ROLE) {
        Slash storage s = _slashes[id];
        if (s.status == SlashStatus.None) revert UnknownSlash();
        if (s.status != SlashStatus.Pending) revert SlashNotPending();
        s.status = SlashStatus.Vetoed;
        reserved[s.node] -= s.amount;
        emit SlashVetoed(id, s.node, s.amount);
    }

    // ------------------------------------------------------------------ internal

    function _pull(address from, uint256 amount) private {
        uint256 before = token.balanceOf(address(this));
        token.safeTransferFrom(from, address(this), amount);
        if (token.balanceOf(address(this)) - before != amount) revert UnexpectedTransferAmount();
    }
}
