// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/**
 * @title AuditLogger
 * @notice Immutable audit logger for Federated Learning NIDS model checkpoints
 *         and Explainable AI (SHAP/LIME/ETI) intrusion detection decisions.
 * @dev Normalized scores (ETI and confidence) use fixed-point scaling by 10,000
 *      (e.g., 0.75 -> 7500, 0.82 -> 8200, 1.00 -> 10000).
 *      Only cryptographic hashes, compact metadata, and off-chain URIs are
 *      stored on-chain; raw traffic and model weights remain off-chain.
 */
contract AuditLogger {
    uint256 public constant SCORE_SCALE = 10000;
    uint256 public constant DEFAULT_ETI_THRESHOLD = 7500; // 0.75

    // Precomputed hashes of the 5 supported NSL-KDD attack categories
    bytes32 private constant CAT_NORMAL = keccak256("Normal");
    bytes32 private constant CAT_DOS = keccak256("DoS");
    bytes32 private constant CAT_PROBE = keccak256("Probe");
    bytes32 private constant CAT_R2L = keccak256("R2L");
    bytes32 private constant CAT_U2R = keccak256("U2R");

    address public owner;
    uint256 public etiThreshold;

    mapping(address => bool) public authorizedLoggers;

    struct ModelUpdateRecord {
        string modelName;
        string runId;
        uint256 round;
        bytes32 weightsHash;
        string offChainURI;
        uint256 timestamp;
        address logger;
    }

    struct DecisionRecord {
        bytes32 decisionId;
        bytes32 decisionHash;
        bytes32 explanationHash;
        bytes32 modelHash;
        uint256 etiScore;
        string anomalyType;
        uint256 confidence;
        bool autoProcessed;
        string offChainURI;
        uint256 timestamp;
        address logger;
    }

    mapping(bytes32 => ModelUpdateRecord) private _modelUpdates;
    mapping(bytes32 => bool) public modelUpdateExists;
    bytes32[] private _modelKeys;

    mapping(bytes32 => DecisionRecord) private _decisions;
    mapping(bytes32 => bool) public decisionExists;
    bytes32[] private _decisionIds;

    // Events
    event OwnershipTransferred(address indexed previousOwner, address indexed newOwner);
    event AuthorizedLoggerUpdated(address indexed logger, bool authorized);
    event EtiThresholdUpdated(uint256 oldThreshold, uint256 newThreshold);

    event ModelUpdateLogged(
        bytes32 indexed checkpointKey,
        string modelName,
        string runId,
        uint256 indexed round,
        bytes32 indexed weightsHash,
        string offChainURI,
        uint256 timestamp,
        address logger
    );

    event DecisionLogged(
        bytes32 indexed decisionId,
        bytes32 indexed modelHash,
        bytes32 decisionHash,
        bytes32 explanationHash,
        uint256 etiScore,
        string anomalyType,
        uint256 confidence,
        bool indexed autoProcessed,
        string offChainURI,
        uint256 timestamp,
        address logger
    );

    // Custom errors (gas-efficient)
    error OnlyOwner(address caller);
    error UnauthorizedLogger(address caller);
    error ZeroAddress();
    error EmptyString(string field);
    error ZeroHash(string field);
    error InvalidRound(uint256 round);
    error InvalidScore(string field, uint256 value);
    error InvalidAnomalyType(string anomalyType);
    error InvalidRoutingStatus(uint256 etiScore, uint256 threshold, bool providedAuto);
    error DuplicateModelUpdate(bytes32 checkpointKey);
    error DuplicateDecision(bytes32 decisionId);
    error RecordNotFound(bytes32 key);

    modifier onlyOwner() {
        if (msg.sender != owner) revert OnlyOwner(msg.sender);
        _;
    }

    modifier onlyAuthorizedLogger() {
        if (!authorizedLoggers[msg.sender]) revert UnauthorizedLogger(msg.sender);
        _;
    }

    constructor() {
        owner = msg.sender;
        etiThreshold = DEFAULT_ETI_THRESHOLD;
        authorizedLoggers[msg.sender] = true;
        emit OwnershipTransferred(address(0), msg.sender);
        emit AuthorizedLoggerUpdated(msg.sender, true);
    }

    // -------------------------------------------------------------------------
    // Administration
    // -------------------------------------------------------------------------

    function setAuthorizedLogger(address logger, bool authorized) external onlyOwner {
        if (logger == address(0)) revert ZeroAddress();
        authorizedLoggers[logger] = authorized;
        emit AuthorizedLoggerUpdated(logger, authorized);
    }

    function setEtiThreshold(uint256 newThreshold) external onlyOwner {
        if (newThreshold > SCORE_SCALE) revert InvalidScore("etiThreshold", newThreshold);
        uint256 oldThreshold = etiThreshold;
        etiThreshold = newThreshold;
        emit EtiThresholdUpdated(oldThreshold, newThreshold);
    }

    function transferOwnership(address newOwner) external onlyOwner {
        if (newOwner == address(0)) revert ZeroAddress();
        address previousOwner = owner;
        owner = newOwner;
        authorizedLoggers[newOwner] = true;
        emit OwnershipTransferred(previousOwner, newOwner);
        emit AuthorizedLoggerUpdated(newOwner, true);
    }

    // -------------------------------------------------------------------------
    // Key & Validation Helpers
    // -------------------------------------------------------------------------

    function computeCheckpointKey(
        string calldata modelName,
        string calldata runId,
        uint256 round
    ) public pure returns (bytes32) {
        return keccak256(abi.encode(modelName, runId, round));
    }

    function _isValidAnomalyType(string calldata anomalyType) private pure returns (bool) {
        bytes32 h = keccak256(bytes(anomalyType));
        return (
            h == CAT_NORMAL ||
            h == CAT_DOS ||
            h == CAT_PROBE ||
            h == CAT_R2L ||
            h == CAT_U2R
        );
    }

    // -------------------------------------------------------------------------
    // Model Update Logging
    // -------------------------------------------------------------------------

    /**
     * @notice Extended model checkpoint logging supporting multiple architectures and runs.
     */
    function logModelUpdate(
        string calldata modelName,
        string calldata runId,
        uint256 round,
        bytes32 weightsHash,
        string calldata offChainURI
    ) external onlyAuthorizedLogger returns (bytes32 checkpointKey) {
        return _recordModelUpdate(modelName, runId, round, weightsHash, offChainURI);
    }

    /**
     * @notice Backward-compatible interface from the original research proposal.
     */
    function logModelUpdate(
        uint256 round,
        bytes32 weightsHash,
        string calldata offChainURI
    ) external onlyAuthorizedLogger returns (bytes32 checkpointKey) {
        return _recordModelUpdate("default", "default", round, weightsHash, offChainURI);
    }

    function _recordModelUpdate(
        string memory modelName,
        string memory runId,
        uint256 round,
        bytes32 weightsHash,
        string memory offChainURI
    ) private returns (bytes32 checkpointKey) {
        if (bytes(modelName).length == 0) revert EmptyString("modelName");
        if (bytes(runId).length == 0) revert EmptyString("runId");
        if (round == 0) revert InvalidRound(round);
        if (weightsHash == bytes32(0)) revert ZeroHash("weightsHash");
        if (bytes(offChainURI).length == 0) revert EmptyString("offChainURI");

        checkpointKey = keccak256(abi.encode(modelName, runId, round));
        if (modelUpdateExists[checkpointKey]) revert DuplicateModelUpdate(checkpointKey);

        modelUpdateExists[checkpointKey] = true;
        _modelKeys.push(checkpointKey);

        _modelUpdates[checkpointKey] = ModelUpdateRecord({
            modelName: modelName,
            runId: runId,
            round: round,
            weightsHash: weightsHash,
            offChainURI: offChainURI,
            timestamp: block.timestamp,
            logger: msg.sender
        });

        emit ModelUpdateLogged(
            checkpointKey,
            modelName,
            runId,
            round,
            weightsHash,
            offChainURI,
            block.timestamp,
            msg.sender
        );
    }

    // -------------------------------------------------------------------------
    // AI Decision Logging
    // -------------------------------------------------------------------------

    /**
     * @notice Extended AI decision & XAI explanation audit logging.
     */
    function logDecision(
        bytes32 decisionId,
        bytes32 decisionHash,
        bytes32 explanationHash,
        bytes32 modelHash,
        uint256 etiScore,
        string calldata anomalyType,
        uint256 confidence,
        bool autoProcessed,
        string calldata offChainURI
    ) external onlyAuthorizedLogger {
        if (decisionId == bytes32(0)) revert ZeroHash("decisionId");
        if (modelHash == bytes32(0)) revert ZeroHash("modelHash");
        if (bytes(offChainURI).length == 0) revert EmptyString("offChainURI");

        bool expectedAuto = etiScore >= etiThreshold;
        if (autoProcessed != expectedAuto) {
            revert InvalidRoutingStatus(etiScore, etiThreshold, autoProcessed);
        }

        _recordDecision(
            decisionId,
            decisionHash,
            explanationHash,
            modelHash,
            etiScore,
            anomalyType,
            confidence,
            autoProcessed,
            offChainURI
        );
    }

    /**
     * @notice Backward-compatible interface from the original research proposal.
     */
    function logDecision(
        bytes32 decisionHash,
        bytes32 explanationHash,
        uint256 etiScore,
        string calldata anomalyType,
        uint256 confidence
    ) external onlyAuthorizedLogger {
        bytes32 decisionId = keccak256(abi.encode(decisionHash, explanationHash));
        bool autoProcessed = etiScore >= etiThreshold;
        _recordDecision(
            decisionId,
            decisionHash,
            explanationHash,
            bytes32(0),
            etiScore,
            anomalyType,
            confidence,
            autoProcessed,
            "local://unspecified"
        );
    }

    function _recordDecision(
        bytes32 decisionId,
        bytes32 decisionHash,
        bytes32 explanationHash,
        bytes32 modelHash,
        uint256 etiScore,
        string calldata anomalyType,
        uint256 confidence,
        bool autoProcessed,
        string memory offChainURI
    ) private {
        if (decisionHash == bytes32(0)) revert ZeroHash("decisionHash");
        if (explanationHash == bytes32(0)) revert ZeroHash("explanationHash");
        if (etiScore > SCORE_SCALE) revert InvalidScore("etiScore", etiScore);
        if (confidence > SCORE_SCALE) revert InvalidScore("confidence", confidence);
        if (!_isValidAnomalyType(anomalyType)) revert InvalidAnomalyType(anomalyType);
        if (decisionExists[decisionId]) revert DuplicateDecision(decisionId);

        decisionExists[decisionId] = true;
        _decisionIds.push(decisionId);

        _decisions[decisionId] = DecisionRecord({
            decisionId: decisionId,
            decisionHash: decisionHash,
            explanationHash: explanationHash,
            modelHash: modelHash,
            etiScore: etiScore,
            anomalyType: anomalyType,
            confidence: confidence,
            autoProcessed: autoProcessed,
            offChainURI: offChainURI,
            timestamp: block.timestamp,
            logger: msg.sender
        });

        emit DecisionLogged(
            decisionId,
            modelHash,
            decisionHash,
            explanationHash,
            etiScore,
            anomalyType,
            confidence,
            autoProcessed,
            offChainURI,
            block.timestamp,
            msg.sender
        );
    }

    // -------------------------------------------------------------------------
    // Read / Audit Retrieval Helpers
    // -------------------------------------------------------------------------

    function getModelUpdate(bytes32 checkpointKey) external view returns (ModelUpdateRecord memory) {
        if (!modelUpdateExists[checkpointKey]) revert RecordNotFound(checkpointKey);
        return _modelUpdates[checkpointKey];
    }

    function getModelUpdateByMetadata(
        string calldata modelName,
        string calldata runId,
        uint256 round
    ) external view returns (ModelUpdateRecord memory) {
        bytes32 key = computeCheckpointKey(modelName, runId, round);
        if (!modelUpdateExists[key]) revert RecordNotFound(key);
        return _modelUpdates[key];
    }

    function getDecision(bytes32 decisionId) external view returns (DecisionRecord memory) {
        if (!decisionExists[decisionId]) revert RecordNotFound(decisionId);
        return _decisions[decisionId];
    }

    function getModelUpdateCount() external view returns (uint256) {
        return _modelKeys.length;
    }

    function getDecisionCount() external view returns (uint256) {
        return _decisionIds.length;
    }

    function getModelKeys(uint256 offset, uint256 limit) external view returns (bytes32[] memory) {
        uint256 total = _modelKeys.length;
        if (offset >= total || limit == 0) {
            return new bytes32[](0);
        }
        uint256 end = offset + limit;
        if (end > total) end = total;
        uint256 size = end - offset;
        bytes32[] memory page = new bytes32[](size);
        for (uint256 i = 0; i < size; ) {
            page[i] = _modelKeys[offset + i];
            unchecked { ++i; }
        }
        return page;
    }

    function getDecisionIds(uint256 offset, uint256 limit) external view returns (bytes32[] memory) {
        uint256 total = _decisionIds.length;
        if (offset >= total || limit == 0) {
            return new bytes32[](0);
        }
        uint256 end = offset + limit;
        if (end > total) end = total;
        uint256 size = end - offset;
        bytes32[] memory page = new bytes32[](size);
        for (uint256 i = 0; i < size; ) {
            page[i] = _decisionIds[offset + i];
            unchecked { ++i; }
        }
        return page;
    }
}
