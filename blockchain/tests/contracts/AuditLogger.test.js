const { expect } = require("chai");
const { ethers } = require("hardhat");

describe("AuditLogger", function () {
  let auditLogger;
  let owner;
  let logger;
  let unauthorized;

  const sampleHash = (label) => ethers.keccak256(ethers.toUtf8Bytes(label));

  beforeEach(async function () {
    [owner, logger, unauthorized] = await ethers.getSigners();
    const AuditLogger = await ethers.getContractFactory("AuditLogger");
    auditLogger = await AuditLogger.deploy();
    await auditLogger.waitForDeployment();
  });

  it("sets deployer as owner and authorized logger with 0.75 threshold", async function () {
    expect(await auditLogger.owner()).to.equal(owner.address);
    expect(await auditLogger.authorizedLoggers(owner.address)).to.equal(true);
    expect(await auditLogger.etiThreshold()).to.equal(7500);
    expect(await auditLogger.authorizedLoggers(unauthorized.address)).to.equal(false);
  });

  it("logs extended model update and retrieves record & emits event", async function () {
    const weightsHash = sampleHash("mlp_r1");
    const uri = "local://saved_models/mlp/global_model_round_1.pt";

    await expect(
      auditLogger.logModelUpdate("mlp", "run_1", 1, weightsHash, uri)
    ).to.emit(auditLogger, "ModelUpdateLogged");

    expect(await auditLogger.getModelUpdateCount()).to.equal(1);
    const rec = await auditLogger.getModelUpdateByMetadata("mlp", "run_1", 1);
    expect(rec.modelName).to.equal("mlp");
    expect(rec.runId).to.equal("run_1");
    expect(rec.round).to.equal(1);
    expect(rec.weightsHash).to.equal(weightsHash);
    expect(rec.offChainURI).to.equal(uri);
    expect(rec.logger).to.equal(owner.address);
  });

  it("supports multiple model architectures and multiple training runs", async function () {
    await auditLogger.logModelUpdate("mlp", "run_a", 1, sampleHash("m1"), "local://m1");
    await auditLogger.logModelUpdate("cnn_gru", "run_a", 1, sampleHash("c1"), "local://c1");
    await auditLogger.logModelUpdate("cnn_bilstm", "run_a", 1, sampleHash("b1"), "local://b1");
    await auditLogger.logModelUpdate("tabnet", "run_a", 1, sampleHash("t1"), "local://t1");
    await auditLogger.logModelUpdate("mlp", "run_b", 1, sampleHash("m1b"), "local://m1b");

    expect(await auditLogger.getModelUpdateCount()).to.equal(5);
    const keys = await auditLogger.getModelKeys(0, 10);
    expect(keys.length).to.equal(5);
  });

  it("supports original 3-arg logModelUpdate interface", async function () {
    const h = sampleHash("legacy_m1");
    await auditLogger["logModelUpdate(uint256,bytes32,string)"](1, h, "local://legacy");
    expect(await auditLogger.getModelUpdateCount()).to.equal(1);
  });

  it("rejects duplicate checkpoint in same model, run, and round", async function () {
    const h = sampleHash("mlp_r1");
    await auditLogger.logModelUpdate("mlp", "run_1", 1, h, "local://m1");
    await expect(
      auditLogger.logModelUpdate("mlp", "run_1", 1, h, "local://m1")
    ).to.be.revertedWithCustomError(auditLogger, "DuplicateModelUpdate");
  });

  it("rejects unauthorized model update and decision logging", async function () {
    await expect(
      auditLogger.connect(unauthorized).logModelUpdate("mlp", "run_1", 1, sampleHash("x"), "local://x")
    ).to.be.revertedWithCustomError(auditLogger, "UnauthorizedLogger");

    await expect(
      auditLogger.connect(unauthorized).logDecision(
        sampleHash("d1"),
        sampleHash("dh1"),
        sampleHash("eh1"),
        sampleHash("mh1"),
        8200,
        "DoS",
        9500,
        true,
        "local://dec1"
      )
    ).to.be.revertedWithCustomError(auditLogger, "UnauthorizedLogger");
  });

  it("allows owner to authorize a secondary logger", async function () {
    await auditLogger.setAuthorizedLogger(logger.address, true);
    await auditLogger.connect(logger).logModelUpdate("mlp", "run_2", 1, sampleHash("m2"), "local://m2");
    expect(await auditLogger.getModelUpdateCount()).to.equal(1);
  });

  it("logs extended AI decisions for all 5 attack categories and enforces routing", async function () {
    const categories = ["Normal", "DoS", "Probe", "R2L", "U2R"];
    for (let i = 0; i < categories.length; i++) {
      const eti = i % 2 === 0 ? 8200 : 6400;
      const autoProcessed = eti >= 7500;
      await expect(
        auditLogger.logDecision(
          sampleHash(`dec_${i}`),
          sampleHash(`dh_${i}`),
          sampleHash(`eh_${i}`),
          sampleHash("model_mlp_15"),
          eti,
          categories[i],
          9500,
          autoProcessed,
          `local://decision_${i}.json`
        )
      ).to.emit(auditLogger, "DecisionLogged");
    }

    expect(await auditLogger.getDecisionCount()).to.equal(5);
    const rec = await auditLogger.getDecision(sampleHash("dec_1"));
    expect(rec.anomalyType).to.equal("DoS");
    expect(rec.autoProcessed).to.equal(false);
    expect(rec.etiScore).to.equal(6400);
  });

  it("supports original 5-arg logDecision interface", async function () {
    await auditLogger["logDecision(bytes32,bytes32,uint256,string,uint256)"](
      sampleHash("dh_leg"),
      sampleHash("eh_leg"),
      8000,
      "Probe",
      9100
    );
    expect(await auditLogger.getDecisionCount()).to.equal(1);
  });

  it("rejects duplicate decisions", async function () {
    const id = sampleHash("dup_dec");
    await auditLogger.logDecision(id, sampleHash("dh"), sampleHash("eh"), sampleHash("mh"), 8000, "DoS", 9000, true, "local://d");
    await expect(
      auditLogger.logDecision(id, sampleHash("dh"), sampleHash("eh"), sampleHash("mh"), 8000, "DoS", 9000, true, "local://d")
    ).to.be.revertedWithCustomError(auditLogger, "DuplicateDecision");
  });

  it("rejects invalid ETI, invalid confidence, invalid category, and mismatched routing", async function () {
    await expect(
      auditLogger.logDecision(sampleHash("d1"), sampleHash("dh"), sampleHash("eh"), sampleHash("mh"), 10001, "DoS", 9000, true, "local://d")
    ).to.be.revertedWithCustomError(auditLogger, "InvalidScore");

    await expect(
      auditLogger.logDecision(sampleHash("d2"), sampleHash("dh"), sampleHash("eh"), sampleHash("mh"), 8000, "DoS", 10001, true, "local://d")
    ).to.be.revertedWithCustomError(auditLogger, "InvalidScore");

    await expect(
      auditLogger.logDecision(sampleHash("d3"), sampleHash("dh"), sampleHash("eh"), sampleHash("mh"), 8000, "UnknownAttack", 9000, true, "local://d")
    ).to.be.revertedWithCustomError(auditLogger, "InvalidAnomalyType");

    await expect(
      auditLogger.logDecision(sampleHash("d4"), sampleHash("dh"), sampleHash("eh"), sampleHash("mh"), 6000, "R2L", 9000, true, "local://d")
    ).to.be.revertedWithCustomError(auditLogger, "InvalidRoutingStatus");
  });
});
