import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ErrorState, LoadingState } from "../components/StatusStates";
import { ApiError, getModelMetrics } from "../services/api";
import type { ModelMetricsResponse, SplitMetrics } from "../types/api";

function MetricsTable({ title, metrics }: { title: string; metrics: SplitMetrics[] }) {
  if (metrics.length === 0) return null;
  return (
    <div className="table-scroll">
      <h3>{title}</h3>
      <table className="data-table">
        <thead>
          <tr>
            <th>Split</th>
            <th>AUROC</th>
            <th>AUPRC</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1</th>
            <th>n</th>
          </tr>
        </thead>
        <tbody>
          {metrics.map((m) => (
            <tr key={m.split}>
              <td>{m.split}</td>
              <td>{m.auroc?.toFixed(3) ?? "-"}</td>
              <td>{m.auprc?.toFixed(3) ?? "-"}</td>
              <td>{m.precision?.toFixed(3) ?? "-"}</td>
              <td>{m.recall?.toFixed(3) ?? "-"}</td>
              <td>{m.f1?.toFixed(3) ?? "-"}</td>
              <td>{m.n_examples}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ConfusionMatrixTable({ metrics }: { metrics: SplitMetrics | undefined }) {
  const cm = metrics?.confusion_matrix;
  if (!cm) return null;
  return (
    <div className="confusion-matrix">
      <h3>Confusion matrix ({metrics.split} split)</h3>
      <table className="data-table data-table--confusion">
        <tbody>
          <tr>
            <th scope="row">Predicted interaction</th>
            <td>TP {cm.true_positive}</td>
            <td>FP {cm.false_positive}</td>
          </tr>
          <tr>
            <th scope="row">Predicted no interaction</th>
            <td>FN {cm.false_negative}</td>
            <td>TN {cm.true_negative}</td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}

export function ModelEvaluationPage() {
  const [metrics, setMetrics] = useState<ModelMetricsResponse | null>(null);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [errorMessage, setErrorMessage] = useState("");

  useEffect(() => {
    getModelMetrics()
      .then((response) => {
        setMetrics(response);
        setStatus("ready");
      })
      .catch((err: unknown) => {
        setErrorMessage(err instanceof ApiError ? err.message : "Failed to load metrics");
        setStatus("error");
      });
  }, []);

  const graphTest = metrics?.graph_model_metrics.find((m) => m.split === "test");
  const baselineTest = metrics?.baseline_metrics.find((m) => m.split === "test");

  const chartData =
    graphTest && baselineTest
      ? [
          { metric: "AUROC", baseline: baselineTest.auroc, graph_model: graphTest.auroc },
          { metric: "AUPRC", baseline: baselineTest.auprc, graph_model: graphTest.auprc },
          { metric: "F1", baseline: baselineTest.f1, graph_model: graphTest.f1 },
        ]
      : [];

  return (
    <div className="page page--evaluation">
      <h1>Model evaluation</h1>
      <p className="page__lede">
        Real metrics computed on held-out validation and test splits, comparing the logistic
        regression baseline against the graph convolutional model.
      </p>

      {status === "loading" && <LoadingState label="Loading evaluation results..." />}
      {status === "error" && <ErrorState message={errorMessage} />}

      {status === "ready" && metrics && !metrics.model_available && (
        <ErrorState message="No saved evaluation metrics. Run ml/training/train.py to produce them." />
      )}

      {status === "ready" && metrics && metrics.model_available && (
        <>
          {metrics.split_strategy && (
            <p className="page__note">
              <strong>Split strategy:</strong> {metrics.split_strategy}
            </p>
          )}

          {chartData.length > 0 && (
            <div className="chart-container">
              <ResponsiveContainer width="100%" height={280}>
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="metric" />
                  <YAxis domain={[0, 1]} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="baseline" fill="var(--color-chart-baseline)" name="Baseline" />
                  <Bar dataKey="graph_model" fill="var(--color-chart-graph)" name="Graph model" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}

          <MetricsTable title="Baseline (logistic regression)" metrics={metrics.baseline_metrics} />
          <MetricsTable title="Graph model (GCN)" metrics={metrics.graph_model_metrics} />
          <ConfusionMatrixTable metrics={graphTest} />

          {metrics.notes && <p className="page__note">{metrics.notes}</p>}
        </>
      )}
    </div>
  );
}
