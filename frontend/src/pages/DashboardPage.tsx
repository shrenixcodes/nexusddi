import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, getModelInfo, getModelMetrics } from "../services/api";
import { ErrorState, LoadingState } from "../components/StatusStates";
import type { ModelInfoResponse, ModelMetricsResponse } from "../types/api";

export function DashboardPage() {
  const [info, setInfo] = useState<ModelInfoResponse | null>(null);
  const [metrics, setMetrics] = useState<ModelMetricsResponse | null>(null);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [errorMessage, setErrorMessage] = useState("");

  useEffect(() => {
    Promise.all([getModelInfo(), getModelMetrics()])
      .then(([infoResponse, metricsResponse]) => {
        setInfo(infoResponse);
        setMetrics(metricsResponse);
        setStatus("ready");
      })
      .catch((err: unknown) => {
        setErrorMessage(err instanceof ApiError ? err.message : "Failed to load dashboard data");
        setStatus("error");
      });
  }, []);

  const graphTest = metrics?.graph_model_metrics.find((m) => m.split === "test") ?? null;
  const baselineTest = metrics?.baseline_metrics.find((m) => m.split === "test") ?? null;

  return (
    <div className="page page--dashboard">
      <section className="page__intro">
        <h1>NexusDDI</h1>
        <p className="page__lede">
          Deep graph learning for polypharmacy risk forecasting and adverse event mitigation.
          NexusDDI predicts drug-drug interaction risk from a graph convolutional model trained
          on a public drug-interaction network, and surfaces the evidence behind each prediction.
          It is a research and educational prototype, not a validated clinical tool.
        </p>
      </section>

      {status === "loading" && <LoadingState label="Loading model status..." />}
      {status === "error" && <ErrorState message={errorMessage} />}

      {status === "ready" && info && (
        <section className="dashboard-grid">
          <div className="card">
            <h2>Model status</h2>
            {info.model_available ? (
              <>
                <p className="card__status card__status--ok">Trained model loaded</p>
                <dl className="card__facts">
                  <dt>Version</dt>
                  <dd>{info.model_version}</dd>
                  <dt>Architecture</dt>
                  <dd>{info.architecture}</dd>
                  <dt>Drugs known</dt>
                  <dd>{info.n_drugs_known}</dd>
                  <dt>Feature dimension</dt>
                  <dd>{info.feature_dim}</dd>
                  <dt>Trained at</dt>
                  <dd>{info.trained_at_utc ? new Date(info.trained_at_utc).toLocaleString() : "-"}</dd>
                </dl>
              </>
            ) : (
              <p className="card__status card__status--warn">
                No trained model artifacts found. Run the ml training pipeline
                (<code>ml/training/train.py</code>) to enable predictions.
              </p>
            )}
          </div>

          <div className="card">
            <h2>Evaluation snapshot</h2>
            {graphTest ? (
              <>
                <p className="card__status card__status--ok">Real evaluation results (test split)</p>
                <dl className="card__facts">
                  <dt>Graph model AUROC</dt>
                  <dd>{graphTest.auroc?.toFixed(3) ?? "-"}</dd>
                  <dt>Baseline AUROC</dt>
                  <dd>{baselineTest?.auroc?.toFixed(3) ?? "-"}</dd>
                  <dt>Graph model F1</dt>
                  <dd>{graphTest.f1?.toFixed(3) ?? "-"}</dd>
                  <dt>Test examples</dt>
                  <dd>{graphTest.n_examples}</dd>
                </dl>
                <Link to="/evaluation" className="card__link">
                  View full evaluation &rarr;
                </Link>
              </>
            ) : (
              <p className="card__status card__status--warn">No saved evaluation metrics yet.</p>
            )}
          </div>

          <div className="card card--actions">
            <h2>Get started</h2>
            <ul className="card__actions">
              <li>
                <Link to="/interactions">Check a pairwise drug interaction &rarr;</Link>
              </li>
              <li>
                <Link to="/polypharmacy">Analyze a multi-drug combination &rarr;</Link>
              </li>
              <li>
                <Link to="/graph">Explore the interaction graph &rarr;</Link>
              </li>
            </ul>
          </div>
        </section>
      )}
    </div>
  );
}
