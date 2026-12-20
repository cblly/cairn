import * as fs from "fs";
import * as path from "path";

// Copies the ABIs of the Cairn contracts into the Python package.
const NAMES = ["CairnToken", "StakeRegistry", "JobEscrow", "WitnessGate"];
const outDir = path.resolve(__dirname, "..", "..", "src", "cairn", "chain", "abi");
fs.mkdirSync(outDir, { recursive: true });
for (const name of NAMES) {
  const artifact = JSON.parse(
    fs.readFileSync(path.resolve(__dirname, "..", "artifacts", "contracts", `${name}.sol`, `${name}.json`), "utf8"),
  );
  fs.writeFileSync(path.join(outDir, `${name}.json`), JSON.stringify(artifact.abi, null, 2) + "\n");
  console.log(`exported ${name} (${artifact.abi.length} entries)`);
}
