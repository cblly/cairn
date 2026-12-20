// SPDX-License-Identifier: LicenseRef-MITNC-1.0
pragma solidity ^0.8.28;

import {Ownable, Ownable2Step} from "@openzeppelin/contracts/access/Ownable2Step.sol";
import {ECDSA} from "@openzeppelin/contracts/utils/cryptography/ECDSA.sol";
import {MessageHashUtils} from "@openzeppelin/contracts/utils/cryptography/MessageHashUtils.sol";

interface IJobEscrow {
    function proposeRoot(uint256 jobId, bytes32 root, uint256 cumulativeTotal, uint32 roundsCompleted) external;
}

interface IStakeRegistry {
    function proposeSlash(address node, uint256 amount, bytes32 evidence) external returns (uint256 id);
}

/// @notice Holds the coordinator's on-chain powers and uses them only with the signatures of
/// `threshold` independent witnesses, who recompute a payout or replay a slash before signing.
/// Jobs name this contract as their coordinator, and it holds SLASHER_ROLE. The operator, who runs
/// the coordinator server, can submit but cannot act alone; witnesses cannot act without the operator.
/// The owner should be a timelock controlled by a multisig, never the operator.
///
/// If witnesses are offline, a payout (never a slash) has a slower way through: the operator queues it
/// in public and may release it after `fallbackDelay`, unless any single witness objects. So people
/// are still paid when witnesses disappear, and one live honest witness is enough to stop a wrong
/// payout. A released root still goes through the escrow's own challenge period.
contract WitnessGate is Ownable2Step {
    bytes32 public constant ROOT_TAG = keccak256("CairnRoot(v1)");
    bytes32 public constant SLASH_TAG = keccak256("CairnSlash(v1)");
    uint256 public constant MAX_WITNESSES = 32;
    uint256 public constant MAX_COMPLAINT = 8192;

    struct Queued {
        bytes32 root;
        uint256 cumulativeTotal;
        uint32 roundsCompleted;
        uint64 releasableAt; // 0: nothing queued
        bool objected;
    }

    IJobEscrow public immutable escrow;
    IStakeRegistry public immutable registry;

    /// Seconds a root waits in public before it may go ahead unsigned. 0 turns the fallback off.
    uint64 public immutable fallbackDelay;

    address public operator;
    uint256 public threshold;
    address[] private _witnesses;
    mapping(address => bool) public isWitness;
    mapping(bytes32 => bool) public used;
    mapping(bytes32 => bool) public objected;
    mapping(uint256 => Queued) private _queued;

    event OperatorChanged(address indexed operator);
    event WitnessesChanged(address[] witnesses, uint256 threshold);
    event RootWitnessed(uint256 indexed jobId, bytes32 root, uint256 signatures);
    event SlashWitnessed(address indexed node, bytes32 evidence, uint256 signatures);

    event RootQueued(uint256 indexed jobId, bytes32 root, uint256 cumulativeTotal, uint32 roundsCompleted, uint64 releasableAt);
    event RootObjected(uint256 indexed jobId, bytes32 root, address indexed witness);
    event RootReleased(uint256 indexed jobId, bytes32 root);
    event Complaint(uint256 indexed jobId, address indexed node, uint256 at, bytes data);

    error GateZeroAddress();
    error FallbackDisabled();
    error NothingQueued();
    error NotReleasable(uint64 releasableAt);
    error RootHasObjection();
    error InvalidComplaint();
    error NotOperator();
    error InvalidWitnessSet();
    error NotEnoughSignatures(uint256 got, uint256 needed);
    error NotWitness(address signer);
    error SignersNotAscending();
    error AlreadyUsed();

    constructor(
        IJobEscrow escrow_,
        IStakeRegistry registry_,
        address operator_,
        address[] memory witnesses_,
        uint256 threshold_,
        address owner_,
        uint64 fallbackDelay_
    ) Ownable(owner_) {
        if (address(escrow_) == address(0) || address(registry_) == address(0)) revert GateZeroAddress();
        escrow = escrow_;
        registry = registry_;
        fallbackDelay = fallbackDelay_;
        _setOperator(operator_);
        _setWitnesses(witnesses_, threshold_);
    }

    function witnesses() external view returns (address[] memory) {
        return _witnesses;
    }

    // ------------------------------------------------------------------ owner

    function setOperator(address operator_) external onlyOwner {
        _setOperator(operator_);
    }

    /// @notice Replaces the whole set. Signatures by removed witnesses stop counting at once.
    function setWitnesses(address[] calldata witnesses_, uint256 threshold_) external onlyOwner {
        _setWitnesses(witnesses_, threshold_);
    }

    // ------------------------------------------------------------------ operator

    /// @param signatures ordered by ascending signer address, which also rules out duplicates
    function proposeRoot(
        uint256 jobId,
        bytes32 root,
        uint256 cumulativeTotal,
        uint32 roundsCompleted,
        bytes[] calldata signatures
    ) external {
        _authorise(rootDigest(jobId, root, cumulativeTotal, roundsCompleted), signatures);
        emit RootWitnessed(jobId, root, signatures.length);
        escrow.proposeRoot(jobId, root, cumulativeTotal, roundsCompleted);
    }

    function proposeSlash(address node, uint256 amount, bytes32 evidence, bytes[] calldata signatures)
        external
        returns (uint256 id)
    {
        _authorise(slashDigest(node, amount, evidence), signatures);
        emit SlashWitnessed(node, evidence, signatures.length);
        return registry.proposeSlash(node, amount, evidence);
    }

    // ------------------------------------------------------------------ fallback for offline witnesses

    function queuedRoot(uint256 jobId) external view returns (Queued memory q) {
        q = _queued[jobId];
        if (q.releasableAt != 0) q.objected = objected[rootDigest(jobId, q.root, q.cumulativeTotal, q.roundsCompleted)];
    }

    /// @notice Announces an unsigned root. Queueing another one for the job replaces it and waits anew.
    function queueRoot(uint256 jobId, bytes32 root, uint256 cumulativeTotal, uint32 roundsCompleted) external {
        if (msg.sender != operator) revert NotOperator();
        if (fallbackDelay == 0) revert FallbackDisabled();
        bytes32 digest = rootDigest(jobId, root, cumulativeTotal, roundsCompleted);
        if (used[digest]) revert AlreadyUsed();
        if (objected[digest]) revert RootHasObjection();
        uint64 at = uint64(block.timestamp) + fallbackDelay;
        _queued[jobId] = Queued(root, cumulativeTotal, roundsCompleted, at, false);
        emit RootQueued(jobId, root, cumulativeTotal, roundsCompleted, at);
    }

    /// @notice Any one witness can send a queued root back to needing signatures, for good.
    function objectRoot(uint256 jobId, bytes32 root) external {
        if (!isWitness[msg.sender]) revert NotWitness(msg.sender);
        Queued storage q = _queued[jobId];
        if (q.releasableAt == 0 || q.root != root) revert NothingQueued();
        objected[rootDigest(jobId, q.root, q.cumulativeTotal, q.roundsCompleted)] = true;
        emit RootObjected(jobId, root, msg.sender);
    }

    function releaseRoot(uint256 jobId) external {
        if (msg.sender != operator) revert NotOperator();
        Queued memory q = _queued[jobId];
        if (q.releasableAt == 0) revert NothingQueued();
        if (block.timestamp < q.releasableAt) revert NotReleasable(q.releasableAt);
        bytes32 digest = rootDigest(jobId, q.root, q.cumulativeTotal, q.roundsCompleted);
        if (used[digest]) revert AlreadyUsed();
        if (objected[digest]) revert RootHasObjection();
        used[digest] = true;
        delete _queued[jobId];
        emit RootReleased(jobId, q.root);
        escrow.proposeRoot(jobId, q.root, q.cumulativeTotal, q.roundsCompleted);
    }

    // ------------------------------------------------------------------ complaints

    /// @notice A public record the coordinator cannot suppress: a node's proof that it delivered work
    /// it was not credited for. Witnesses refuse payouts that ignore a valid one. Costs only gas.
    function complain(uint256 jobId, bytes calldata data) external {
        if (data.length == 0 || data.length > MAX_COMPLAINT) revert InvalidComplaint();
        emit Complaint(jobId, msg.sender, block.timestamp, data);
    }

    // ------------------------------------------------------------------ digests

    /// @dev Bound to this chain and this gate. Witnesses sign it as a 32-byte EIP-191 message.
    function rootDigest(uint256 jobId, bytes32 root, uint256 cumulativeTotal, uint32 roundsCompleted)
        public
        view
        returns (bytes32)
    {
        return keccak256(
            abi.encode(ROOT_TAG, block.chainid, address(this), jobId, root, cumulativeTotal, roundsCompleted)
        );
    }

    function slashDigest(address node, uint256 amount, bytes32 evidence) public view returns (bytes32) {
        return keccak256(abi.encode(SLASH_TAG, block.chainid, address(this), node, amount, evidence));
    }

    // ------------------------------------------------------------------ internal

    /// @dev Each approval works once, so a payout the arbiter rejected cannot be replayed. If the call
    /// that follows reverts, so does `used`, and the same signatures can be tried again.
    function _authorise(bytes32 digest, bytes[] calldata signatures) private {
        if (msg.sender != operator) revert NotOperator();
        if (used[digest]) revert AlreadyUsed();
        if (signatures.length < threshold) revert NotEnoughSignatures(signatures.length, threshold);
        used[digest] = true;
        bytes32 message = MessageHashUtils.toEthSignedMessageHash(digest);
        address last = address(0);
        for (uint256 i = 0; i < signatures.length; ++i) {
            address signer = ECDSA.recover(message, signatures[i]);
            if (signer <= last) revert SignersNotAscending();
            if (!isWitness[signer]) revert NotWitness(signer);
            last = signer;
        }
    }

    function _setOperator(address operator_) private {
        if (operator_ == address(0)) revert GateZeroAddress();
        if (isWitness[operator_]) revert InvalidWitnessSet();
        operator = operator_;
        emit OperatorChanged(operator_);
    }

    /// @dev At least two signatures and a majority are always required, and the operator cannot be a
    /// witness: otherwise one key could hold both powers again.
    function _setWitnesses(address[] memory set, uint256 threshold_) private {
        if (set.length > MAX_WITNESSES || threshold_ < 2 || threshold_ > set.length || threshold_ * 2 <= set.length) {
            revert InvalidWitnessSet();
        }
        for (uint256 i = 0; i < _witnesses.length; ++i) isWitness[_witnesses[i]] = false;
        for (uint256 i = 0; i < set.length; ++i) {
            if (set[i] == address(0) || set[i] == operator || isWitness[set[i]]) revert InvalidWitnessSet();
            isWitness[set[i]] = true;
        }
        _witnesses = set;
        threshold = threshold_;
        emit WitnessesChanged(set, threshold_);
    }
}
