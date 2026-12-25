import { useState } from "react";
import { MetricDumbbell, MetricTable } from "../components/MetricDumbbell";
import { ErrorNotice, NoModelNotice, Pending } from "../components/Notice";
import { OutcomeBars } from "../components/OutcomeBars";
import { usePageTitle } from "../hooks/usePageTitle";
import { useRequest } from "../hooks/useRequest";
import { getModelInfo, getModelMetrics } from "../services/api";
import type { ConfusionMatrix, ModelInfoResponse, ModelMetricsResponse } from "../types/api";

const SPLITS = [
  { key: "test", label: "Test pairs" },
  { key: "val", label: "Validation pairs" },
];

const loadModel = () => Promise.all([getModelMetrics(), getModelInfo()]);

function Facts({ info }: { info: ModelInfoResponse }) {
  const trained = info.trained_at_utc
    ? new Date(info.trained_at_utc).toLocaleDateString(undefined, { dateStyle: "long" })
    : null;
  return (
    <dl className="facts">
      <div>
        <dt>Version</dt>
        <dd>{info.model_version}</dd>
      </div>
      <div>
        <dt>Kind</dt>
        <dd>Graph convolutional network that scores pairs ({info.architecture})</dd>
      </div>
      <div>
        <dt>Drugs it knows</dt>
        <dd>{info.n_drugs_known}</dd>
      </div>
      {info.feature_dim && (
        <div>
          <dt>Numbers per drug</dt>
          <dd>{info.feature_dim}</dd>
        </div>
      )}
      {trained && (
        <div>
          <dt>Trained</dt>
          <dd>{trained}</dd>
        </div>
      )}
    </dl>
  );
}

function TradeOff({ matrix }: { matrix: ConfusionMatrix }) {
  const { true_positive: found, false_negative: missed, false_positive: extra } = matrix;
  const caught = Math.round((found / Math.max(found + missed, 1)) * 100);
  const offRecord = Math.round((extra / Math.max(found + extra, 1)) * 100);
  return (
    <p>
      It flags {caught}% of the recorded pairs, and {offRecord}% of the pairs it flags are not on
      record. Some of those may be real interactions nobody recorded. The test was about half
      recorded pairs; among real drug pairs, where recorded interactions are rarer, a larger share
      of its flags would be off record.
    </p>
  );
}

function Evaluation({ metrics, info }: { metrics: ModelMetricsResponse; info: ModelInfoResponse }) {
  const [split, setSplit] = useState("test");
  const [asTable, setAsTable] = useState(false);
  const graph = metrics.graph_model_metrics.find((m) => m.split === split);
  const baseline = metrics.baseline_metrics.find((m) => m.split === split);
  const graphTest = metrics.graph_model_metrics.find((m) => m.split === "test");
  const baselineTest = metrics.baseline_metrics.find((m) => m.split === "test");

  return (
    <>
      <h1>How the model was tested</h1>
      {graphTest?.auroc && baselineTest?.auroc && (
        <p className="lead">
          Shown one recorded pair and one random pair it never trained on, the graph model scores
          the recorded pair higher {Math.round(graphTest.auroc * 100)}% of the time. A simpler
          baseline does so {Math.round(baselineTest.auroc * 100)}% of the time.
        </p>
      )}

      <section className="section">
        <div className="section__head">
          <h2>Graph model against the baseline</h2>
          <div className="segmented" role="radiogroup" aria-label="Which pairs">
            {SPLITS.map(({ key, label }) => (
              <button
                key={key}
                type="button"
                role="radio"
                aria-checked={split === key}
                onClick={() => setSplit(key)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
        {graph && baseline ? (
          <>
            <p>
              {graph.n_examples.toLocaleString()} pairs held back from training. Higher is better
              for every metric.
            </p>
            {asTable ? (
              <MetricTable baseline={baseline} graph={graph} />
            ) : (
              <MetricDumbbell baseline={baseline} graph={graph} />
            )}
            <button type="button" className="text-button" onClick={() => setAsTable(!asTable)}>
              {asTable ? "Show as a chart" : "Show as a table"}
            </button>
          </>
        ) : (
          <p>There are no results for these pairs.</p>
        )}
      </section>

      {graph?.confusion_matrix && (
        <section className="section">
          <h2>What it did with each pair</h2>
          <OutcomeBars matrix={graph.confusion_matrix} />
          <TradeOff matrix={graph.confusion_matrix} />
        </section>
      )}

      <section className="section">
        <h2>About this model</h2>
        <Facts info={info} />
        {metrics.split_strategy && (
          <>
            <h3>How the pairs were split</h3>
            <p>{metrics.split_strategy}</p>
          </>
        )}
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
  if (metrics.graph_model_metrics.length === 0) {
    return (
      <>
        <h1>How the model was tested</h1>
        <ErrorNotice title="No test results yet">
          <p>
            The model is loaded, but nothing was saved from its tests. Run{" "}
            <code>ml/training/train.py</code> again to produce them.
          </p>
        </ErrorNotice>
      </>
    );
  }
  return <Evaluation metrics={metrics} info={info} />;
}
