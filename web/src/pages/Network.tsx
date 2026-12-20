import { api, type JobView } from "../lib/api";
import { ago, percent, plural } from "../lib/format";
import { modeHint, modeLabel, STATUS_LABEL } from "../lib/jobtext";
import { href } from "../lib/route";
import { formatWithSymbol } from "../lib/tokens";
import { useAsync } from "../lib/useAsync";
import { Cairn, stoneCount, stonesFilled } from "../components/Cairn";
import { Empty, Gate, StaleNote } from "../components/Status";

export function NetworkPage() {
  const state = useAsync(async (signal) => {
    const [stats, jobs] = await Promise.all([api.stats(signal), api.jobs(signal)]);
    return { stats, jobs };
  }, [], 10_000);

  return (
    <>
      <h1>Network</h1>
      <p className="lede">People lend their computers to train models. Sponsors pay for the work that passes checks.</p>
      <Gate state={state} what="network">
        {({ stats, jobs }, stale) => (
          <>
            <StaleNote stale={stale} />
            <dl className="facts" aria-label="Network totals">
              <div><dt>Nodes online</dt><dd>{stats.nodes_online.toLocaleString("en")}<span className="of"> of {stats.nodes_total.toLocaleString("en")}</span></dd></div>
              <div><dt>Jobs open</dt><dd>{stats.jobs_open.toLocaleString("en")}<span className="of"> of {stats.jobs_total.toLocaleString("en")}</span></dd></div>
              <div><dt>Rounds completed</dt><dd>{stats.rounds_completed.toLocaleString("en")}</dd></div>
              <div><dt>Rewards allocated</dt><dd>{formatWithSymbol(stats.rewards_allocated)}</dd></div>
            </dl>
            <h2>Jobs</h2>
            {jobs.length === 0 ? (
              <Empty title="No jobs yet">A sponsor needs to create one before nodes have anything to train. See <a href={href.run()}>Run a node</a> for how to get ready.</Empty>
            ) : (
              <ul className="jobs">{[...jobs].sort(byRecent).map((j) => <JobRow key={j.id} job={j} />)}</ul>
            )}
          </>
        )}
      </Gate>
    </>
  );
}

const byRecent = (a: JobView, b: JobView) => b.created_at - a.created_at;

function JobRow({ job }: { job: JobView }) {
  const n = stoneCount(job.spec.rounds, 6);
  const f = stonesFilled(job.rounds_completed, job.spec.rounds, n);
  return (
    <li className="job">
      <a className="job-stack" href={href.job(job.id)} tabIndex={-1} aria-hidden="true">
        <Cairn count={n} filled={f} label="" height={84} />
      </a>
      <div className="job-main">
        <h3><a href={href.job(job.id)}>{job.spec.name}</a></h3>
        <p className="muted">
          {modeLabel(job.spec.mode)} job, {modeHint(job.spec.mode)}. {STATUS_LABEL[job.status]}, created {ago(job.created_at)}.
        </p>
        <dl className="inline-facts">
          <div><dt>Progress</dt><dd>{job.rounds_completed.toLocaleString("en")} of {plural(job.spec.rounds, "round")}</dd></div>
          <div><dt>Reward per round</dt><dd>{formatWithSymbol(job.spec.reward_per_round)}</dd></div>
          <div><dt>Latest accuracy</dt><dd>{percent(job.latest_val_accuracy)}</dd></div>
          <div><dt>Nodes waiting</dt><dd>{job.waiting_nodes.toLocaleString("en")}</dd></div>
        </dl>
      </div>
    </li>
  );
}
