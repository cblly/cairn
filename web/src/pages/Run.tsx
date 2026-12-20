import { config } from "../lib/config";
import { CopyCommand } from "../components/CopyCommand";

// Commands as the CLI documents them (checked against src/cairn/cli.py by tests/cli-commands.test.ts once that file exists).
export const COMMANDS = {
  wallet: "cairn wallet new",
  stake: "cairn node stake",
  run: "cairn node run --job <id>",
  donate: "cairn donate",
  runPrivate: "cairn node run --job <id> --data mydata.csv",
} as const;

export function RunPage() {
  return (
    <>
      <h1>Run a node</h1>
      <p className="lede">A node trains a small model on your computer and is paid for the work that passes checks. You will need a wallet address with some of the network&apos;s token to stake.</p>
      <ol className="steps">
        <li>
          <h2>Make a wallet</h2>
          <p>This creates an encrypted key file on your computer, locked with a password you choose, and prints the wallet address. Back up the file and remember the password; neither can be recovered for you.</p>
          <CopyCommand label="Create a wallet" command={COMMANDS.wallet} />
        </li>
        <li>
          <h2>Stake</h2>
          <p>Staking locks tokens as a deposit. It is what lets the network trust you with a share of the work, and it can be reduced if you submit provably bad work. You can ask to unstake later; there is a waiting period before you can withdraw.</p>
          <CopyCommand label="Stake tokens" command={COMMANDS.stake} />
          <p>You can also stake from the <a href="#/node">My node</a> page with a browser wallet.</p>
        </li>
        <li>
          <h2>Run on a job</h2>
          <p>Pick a job from the <a href="#/">network page</a> and use its number in place of <code>&lt;id&gt;</code>. Leave the node running; it waits for a round, trains, and sends back only what the job allows.</p>
          <CopyCommand label="Run a node on a job" command={COMMANDS.run} />
          <p>A private job trains on your own data, so point it at a CSV file. The file stays on your computer.</p>
          <CopyCommand label="Run a node on a private job" command={COMMANDS.runPrivate} />
        </li>
      </ol>
      <section aria-labelledby="donate-h">
        <h2 id="donate-h">Or just help, for free</h2>
        <p>You can give spare computing power without a wallet, tokens or pay. It only works on jobs that ask for help, only while your computer is plugged in and nobody is using it, and it stops when you close it.</p>
        <CopyCommand label="Donate compute" command={COMMANDS.donate} />
      </section>
      <p className="muted">This dashboard reads from the coordinator at <code>{config.coordinatorUrl}</code>.</p>
    </>
  );
}
