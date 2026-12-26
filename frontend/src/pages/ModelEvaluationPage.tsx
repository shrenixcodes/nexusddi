import { useState } from "react";
import { MetricDumbbell, MetricTable } from "../components/MetricDumbbell";
import { ErrorNotice, NoModelNotice, Pending } from "../components/Notice";
import { usePageTitle } from "../hooks/usePageTitle";
import { useRequest } from "../hooks/useRequest";
import { getModelInfo, getModelMetrics } from "../services/api";
import type {
  EvaluationRun,
  ModelInfoResponse,
  ModelMetricsResponse,
  SeverityMetrics,
  SliceMetrics,
} from "../types/api";

const loadModel = () => Promise.all([getModelMetrics(), getModelInfo()]);

/** The two held-out slices, named for how much of each pair the model never saw. */
const SLICE_LABELS: Record<string, string> = {
  "1_cold": "One drug unseen",
  "2_cold": "Both drugs unseen",
};

const sliceLabel = (name: string) => SLICE_LABELS[name] ?? name;

function Facts({ info, metrics }: { info: ModelInfoResponse; metrics: ModelMetricsResponse }) {
  return (
    <dl className="facts">
      <div>
        <dt>Kind</dt>
        <dd>{info.architecture}</dd>
      </div>
      <div>
        <dt>Drugs it knows</dt>
        <dd>{info.n_drugs_known.toLocaleString()}</dd>
      </div>
      <div>
        <dt>Held out of training</dt>
        <dd>{info.n_cold_drugs.toLocaleString()} drugs</dd>
      </div>
      <div>
        <dt>Recorded interactions</dt>
        <dd>{info.n_recorded_interactions.toLocaleString()} pairs</dd>
      </div>
      {info.feature_dim !== null && (
        <div>
          <dt>Numbers per drug</dt>
          <dd>{info.feature_dim.toLocaleString()}</dd>
        </div>
      )}
      {info.threshold !== null && (
        <div>
          <dt>Flagging threshold</dt>
          <dd>{info.threshold}</dd>
        </div>
      )}
      {metrics.epochs_run !== null && (
        <div>
          <dt>Training rounds</dt>
          <dd>
            {metrics.epochs_run}
            {metrics.best_epoch !== null && `, best at ${metrics.best_epoch}`}
          </dd>
        </div>
      )}
    </dl>
  );
}

function Severity({ severity }: { severity: SeverityMetrics }) {
  const accuracy = severity.accuracy;
  return (
    <section className="section">
      <h2>How severe, and how sure</h2>
      <p>
        The decoder also guesses a severity band for each pair. It is right{" "}
        {accuracy === null ? "an unrecorded share" : `${Math.round(accuracy * 100)}%`} of the time
        across three bands, so it is close to guessing and is published as exploratory. Read it as a
        hint about which flagged pairs to look up first, never as a clinical grading.
      </p>
      {severity.macro_f1 !== null && (
        <p>Macro F1 across the three bands is {severity.macro_f1.toFixed(3)}.</p>
      )}
    </section>
  );
}

function Run({ run }: { run: EvaluationRun }) {
  const [asTable, setAsTable] = useState(false);
  const easier = run.slices.find((slice) => slice.name === "1_cold");
  const harder = run.slices.find((slice) => slice.name === "2_cold");

  return (
    <section className="section">
      <div className="section__head">
        <h2>Where it holds up, and where it slips</h2>
      </div>
      <p>
        {run.overall.n.toLocaleString()} held-out pairs, none of them seen in training. Higher is
        better for every metric.
      </p>
      {harder && easier ? (
        <>
          {asTable ? (
            <MetricTable
              from={harder}
              to={easier}
              fromLabel={`${sliceLabel("2_cold")} (${harder.n.toLocaleString()} pairs)`}
              toLabel={`${sliceLabel("1_cold")} (${easier.n.toLocaleString()} pairs)`}
            />
          ) : (
            <MetricDumbbell
              from={harder}
              to={easier}
              fromLabel={`${sliceLabel("2_cold")} (${harder.n.toLocaleString()} pairs)`}
              toLabel={`${sliceLabel("1_cold")} (${easier.n.toLocaleString()} pairs)`}
            />
          )}
          <button type="button" className="text-button" onClick={() => setAsTable(!asTable)}>
            {asTable ? "Show as a chart" : "Show as a table"}
          </button>
          <p>
            Pairs where one drug is new to the model rank well. Pairs where both are new fall off,
            because nothing in the interaction graph anchors either side and only the molecules are
            left to go on. That gap is the honest limit of this model.
          </p>
        </>
      ) : (
        <SliceList slices={run.slices} />
      )}
    </section>
  );
}

function SliceList({ slices }: { slices: SliceMetrics[] }) {
  if (slices.length === 0) return <p>No per-slice results were saved.</p>;
  return (
    <div className="table-scroll">
      <table className="data-table">
        <thead>
          <tr>
            <th scope="col">Slice</th>
            <th scope="col">Pairs</th>
            <th scope="col">AUROC</th>
            <th scope="col">AUPRC</th>
          </tr>
        </thead>
        <tbody>
          {slices.map((slice) => (
            <tr key={slice.name}>
              <th scope="row">{sliceLabel(slice.name)}</th>
              <td>{slice.n.toLocaleString()}</td>
              <td>{slice.auc === null ? "none" : slice.auc.toFixed(3)}</td>
              <td>{slice.auprc === null ? "none" : slice.auprc.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Evaluation({ metrics, info }: { metrics: ModelMetricsResponse; info: ModelInfoResponse }) {
  const run = metrics.runs[0];
  const overall = run.overall.auc;

  return (
    <>
      <h1>How the model was tested</h1>
      {overall !== null && (
        <p className="lead">
          Shown one recorded pair and one random pair, both built from drugs it never trained on,
          the model scores the recorded pair higher {Math.round(overall * 100)}% of the time.
        </p>
      )}

      <Run run={run} />
      {metrics.severity && <Severity severity={metrics.severity} />}

      <section className="section">
        <h2>About this model</h2>
        <Facts info={info} metrics={metrics} />
        <h3>How the pairs were split</h3>
        <p>
          Whole drugs were held back rather than single pairs, so a drug in the test set appears
          nowhere in training. That is the harder split, and it is the one that matches asking about
          a drug the model has never been shown.
        </p>
        {metrics.notes && (
          <>
            <h3>Keep in mind</h3>
            <p>{metrics.notes}</p>
          </>
        )}
      </section>
    </>
  );
}

export function ModelEvaluationPage() {
  usePageTitle("The model");
  const request = useRequest(loadModel);
  if (request.status !== "ready") return <Pending request={request} what="the model's results" />;
  const [metrics, info] = request.data;
  if (!metrics.model_available || !info.model_available) {
    return (
      <>
        <h1>How the model was tested</h1>
        <NoModelNotice />
      </>
    );
  }
  if (metrics.runs.length === 0) {
    return (
      <>
        <h1>How the model was tested</h1>
        <ErrorNotice title="No test results yet">
          <p>
            The model is loaded, but its checkpoint carries no evaluation numbers. Run{" "}
            <code>train.py</code> again to produce them.
          </p>
        </ErrorNotice>
      </>
    );
  }
  return <Evaluation metrics={metrics} info={info} />;
}
