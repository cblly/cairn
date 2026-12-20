import { StandardMerkleTree } from "@openzeppelin/merkle-tree";
import * as fs from "fs";
import * as path from "path";

// Produces fixed vectors from OpenZeppelin's reference implementation. The Python tests check
// cairn.chain.merkle against them. Deterministic: no randomness.
function addr(i: number): string {
  return "0x" + i.toString(16).padStart(40, "0");
}

const cases: { name: string; jobId: string; earnings: Record<string, string> }[] = [];
const sizes = [1, 2, 3, 4, 5, 7, 8, 13, 31, 64];
for (const n of sizes) {
  const earnings: Record<string, string> = {};
  for (let i = 1; i <= n; i++) {
    earnings[addr(i * 7919 + n)] = (BigInt(i) * 10n ** 17n + BigInt(n * 13 + i)).toString();
  }
  cases.push({ name: `n${n}`, jobId: String(n + 1), earnings });
}
cases.push({
  name: "huge-amounts",
  jobId: "115792089237316195423570985008687907853269984665640564039457584007913129639935",
  earnings: {
    [addr(1)]: "115792089237316195423570985008687907853269984665640564039457584007913129639935",
    [addr(2)]: "1",
    [addr(0xdeadbeef)]: "1000000000000000000000000000",
  },
});

const out = cases.map((c) => {
  const values = Object.entries(c.earnings).map(([a, v]) => [BigInt(c.jobId), a, BigInt(v)] as [bigint, string, bigint]);
  const tree = StandardMerkleTree.of(values, ["uint256", "address", "uint256"]);
  const proofs: Record<string, string[]> = {};
  for (const [i, v] of tree.entries()) proofs[(v[1] as string).toLowerCase()] = tree.getProof(i);
  return { name: c.name, job_id: c.jobId, earnings: c.earnings, root: tree.root, proofs };
});

const file = path.resolve(__dirname, "..", "..", "tests", "chain", "vectors", "merkle_vectors.json");
fs.mkdirSync(path.dirname(file), { recursive: true });
fs.writeFileSync(file, JSON.stringify(out, null, 2) + "\n");
console.log(`wrote ${out.length} vectors to ${file}`);
