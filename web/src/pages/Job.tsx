import { useState } from "react";
import { api, type GroupResult, type JobView, type RoundView } from "../lib/api";
import { ago, clock, loss, percent, plural, shortAddress } from "../lib/format";
import { describeModel, describeReward, describeWork, modeHint, modeLabel, PHASE_LABEL, privacySentence, STATUS_LABEL } from "../lib/jobtext";
import { href } from "../lib/route";
import { formatWithSymbol } from "../lib/tokens";
import { useAsync } from "../lib/useAsync";
import { Cairn, stoneCount, stonesFilled } from "../components/Cairn";
import { Chart } from "../components/Chart";
import { Empty, Gate, StaleNote } from "../components/Status";

export function JobPage({ id }: { id: number }) {
  const state = useAsync(async (signal) => {
    const [job, rounds] = await Promise.all([api.job(id, signal), api.rounds(id, signal)]);
    return { job, rounds };
  }, [id], 5_000);

  return (
    <>
      <p className="crumb"><a href={href.network()}>Network</a> / Job {id}</p>
      <Gate state={state} what="job">
        {({ job, rounds }, stale) => (<><StaleNote stale={stale} /><JobDetail job={job} rounds={rounds} /></>)}
      </Gate>
    </>
  );
}

function JobDetail({ job, rounds }: { job: JobView; rounds: RoundView[] }) {
  const spec = job.spec;
  const n = stoneCount(spec.rounds, 10);
  const f = stonesFilled(job.rounds_completed, spec.rounds, n);

  // Finished rounds in order, for the charts.
  const finished = rounds.filter((r) => r.phase === "done").sort((a, b) => a.index - b.index);
  const acc = finished.filter((r) => r.val_accuracy !== null).map((r) => ({ x: r.index + 1, y: r.val_accuracy as number }));
  const los = finished.filter((r) => r.val_loss !== null).map((r) => ({ x: r.index + 1, y: r.val_loss as number }));

  return (
    <>
      <header className="job-head">
        <Cairn count={n} filled={f} height={170}
          label={`${job.rounds_completed} of ${spec.rounds} rounds added`} />
        <div>
          <h1>{spec.name}</h1>
          <p className="muted">
            {modeLabel(spec.mode)} job, {modeHint(spec.mode)}. {STATUS_LABEL[job.status]}.
            Sponsor <code title={job.sponsor}>{shortAddress(job.sponsor)}</code>, created {ago(job.created_at)}.
          </p>
          <p><strong>{job.rounds_completed.toLocaleString("en")}</strong> of {plural(spec.rounds, "round")} done
            {job.status === "open" && <>, {plural(job.waiting_nodes, "node")} waiting</>}.</p>
        </div>
      </header>

      <section aria-labelledby="what">
        <h2 id="what">What it does</h2>
        {spec.description && <p>{spec.description}</p>}
        <p>{describeModel(spec)}</p>
        <p>{describeWork(spec)}</p>
        {spec.accepts_donations && <p>This job also welcomes donated compute: <a href={href.run()}>help for free</a>, without a wallet. Donors take nothing from the nodes that are paid.</p>}
        <p>{describeReward(spec)} So far {formatWithSymbol(job.paid_total)} has been allocated.</p>
      </section>

      <section aria-labelledby="privacy">
        <h2 id="privacy">Privacy</h2>
        <p>{privacySentence(spec)}</p>
      </section>

      <section aria-labelledby="progress">
        <h2 id="progress">Progress</h2>
        <div className="charts">
          <Chart title="Accuracy on validation data" xLabel="Round" yLabel="Accuracy" points={acc} format={(y) => percent(y, 0)} domain={[0, 1]} />
          <Chart title="Loss on validation data" xLabel="Round" yLabel="Loss" points={los} format={(y) => y.toFixed(2)} />
        </div>
        <p className="muted">Latest: accuracy {percent(job.latest_val_accuracy)}, loss {loss(job.latest_val_loss)}.</p>
      </section>

      <section aria-labelledby="rounds">
        <h2 id="rounds">Rounds</h2>
        <RoundList rounds={rounds} mode={spec.mode} />
      </section>
    </>
  );
}

const PAGE = 10;

function RoundList({ rounds, mode }: { rounds: RoundView[]; mode: "private" | "compute" }) {
  const [shown, setShown] = useState(PAGE);
  if (rounds.length === 0) return <Empty title="No rounds yet">Rounds start once enough nodes have joined.</Empty>;
  return (
    <>
      <ol className="rounds" reversed>
        {rounds.slice(0, shown).map((r) => <RoundItem key={r.id} round={r} mode={mode} />)}
      </ol>
      {rounds.length > shown && (
        <p><button type="button" className="btn" onClick={() => setShown((s) => s + PAGE)}>
          Show {Math.min(PAGE, rounds.length - shown)} older {rounds.length - shown === 1 ? "round" : "rounds"}
        </button></p>
      )}
    </>
  );
}

function RoundItem({ round, mode }: { round: RoundView; mode: "private" | "compute" }) {
  const live = round.phase !== "done" && round.phase !== "failed";
  const acceptedN = round.groups.filter((g) => g.accepted).length;
  return (
    <li className={`round round-${round.phase}`}>
      <div className="round-head">
        <strong>{round.phase === "failed" ? `Failed attempt at round ${round.index + 1}` : `Round ${round.index + 1}`}</strong>
        <span className={`tag tag-${round.phase}`}>{PHASE_LABEL[round.phase]}</span>
        <span className="muted">
          {plural(round.participants, "node")}
          {round.finished_at !== null ? `, finished ${ago(round.finished_at)}` : `, started ${ago(round.started_at)}`}
          {live && round.deadline !== null && `, phase deadline ${clock(round.deadline)}`}
        </span>
      </div>
      {round.phase === "done" && (
        <p className="muted">Accuracy {percent(round.val_accuracy)}, loss {loss(round.val_loss)}.</p>
      )}
      {round.groups.length > 0 ? (
        <>
          <p className="muted">
            {mode === "private" ? plural(round.groups.length, "group") : plural(round.groups.length, "update")}:{" "}
            {acceptedN} accepted, {round.groups.length - acceptedN} rejected.
          </p>
          <ul className="groups">{round.groups.map((g) => <GroupItem key={g.group_id} group={g} mode={mode} />)}</ul>
        </>
      ) : live ? <p className="muted">Nothing to score yet.</p> : null}
    </li>
  );
}

function GroupItem({ group, mode }: { group: GroupResult; mode: "private" | "compute" }) {
  const who = mode === "private" ? `Group ${group.group_id + 1}, ${plural(group.members.length, "node")}` : `Update from ${group.members[0] ? shortAddress(group.members[0]) : "a node"}`;
  return (
    <li className={group.accepted ? "ok" : "bad"}>
      <span className="mark" aria-hidden="true">{group.accepted ? "✓" : "✗"}</span>
      <span>
        {who}: <strong>{group.accepted ? "accepted" : "rejected"}</strong>
        {group.reason && <>, {group.reason}</>}
        {group.val_loss !== null && <>, loss {loss(group.val_loss)}</>}
        {group.donated && <>, donated</>}
        {group.audited && <>, checked by re-running it</>}
      </span>
    </li>
  );
}
