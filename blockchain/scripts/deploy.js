const fs = require("fs");
const path = require("path");
const hre = require("hardhat");

async function main() {
  const [deployer] = await hre.ethers.getSigners();
  const network = await hre.ethers.provider.getNetwork();
  const latestBlockBefore = await hre.ethers.provider.getBlockNumber();

  console.log(`Deploying AuditLogger to network=${hre.network.name} chainId=${network.chainId.toString()}`);
  console.log(`Deployer account: ${deployer.address}`);

  const AuditLogger = await hre.ethers.getContractFactory("AuditLogger");
  const startMs = Date.now();
  const contract = await AuditLogger.deploy();
  const deployTx = contract.deploymentTransaction();
  const receipt = await deployTx.wait(1);
  const latencyMs = Date.now() - startMs;

  const contractAddress = await contract.getAddress();
  const code = await hre.ethers.provider.getCode(contractAddress);
  if (!code || code === "0x") {
    throw new Error(`Deployment verification failed: no bytecode at ${contractAddress}`);
  }

  const artifactPath = path.join(
    __dirname,
    "..",
    "artifacts",
    "contracts",
    "AuditLogger.sol",
    "AuditLogger.json"
  );
  const artifact = JSON.parse(fs.readFileSync(artifactPath, "utf8"));

  const deploymentsDir = path.join(__dirname, "..", "deployments");
  fs.mkdirSync(deploymentsDir, { recursive: true });

  const deploymentInfo = {
    contractName: "AuditLogger",
    address: contractAddress,
    chainId: Number(network.chainId),
    rpcUrl: hre.network.config.url || "http://127.0.0.1:8545",
    networkName: hre.network.name,
    deployer: deployer.address,
    txHash: receipt.hash,
    blockNumber: receipt.blockNumber,
    blockNumberBefore: latestBlockBefore,
    gasUsed: receipt.gasUsed.toString(),
    effectiveGasPriceWei: receipt.gasPrice ? receipt.gasPrice.toString() : "0",
    deployLatencyMs: latencyMs,
    deployedAtUtc: new Date().toISOString(),
    bytecodeHash: hre.ethers.keccak256(code),
    etiThresholdScaled: Number(await contract.etiThreshold()),
  };

  fs.writeFileSync(
    path.join(deploymentsDir, "AuditLogger.deployment.json"),
    JSON.stringify(deploymentInfo, null, 2)
  );
  fs.writeFileSync(
    path.join(deploymentsDir, "AuditLogger.abi.json"),
    JSON.stringify(artifact.abi, null, 2)
  );

  console.log(`AuditLogger deployed at: ${contractAddress}`);
  console.log(`Tx hash: ${receipt.hash} | Block: ${receipt.blockNumber} | Gas used: ${receipt.gasUsed.toString()}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
