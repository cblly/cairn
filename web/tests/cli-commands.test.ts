import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { COMMANDS } from "../src/pages/Run";

const cli = resolve(__dirname, "../../src/cairn/cli.py");

describe("commands match the CLI", () => {
  it.skipIf(!existsSync(cli))("every word of each shown command appears in cli.py", () => {
    const src = readFileSync(cli, "utf8");
    for (const cmd of Object.values(COMMANDS)) {
      for (const word of cmd.split(" ").slice(1).filter((w) => !w.startsWith("<") && !w.endsWith(".csv"))) {
        expect(src, `${word} in "${cmd}"`).toContain(word.replace(/^--/, ""));
      }
    }
  });
});
