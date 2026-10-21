import { useState } from "react";
import { DrugPicker } from "../components/DrugPicker";
import { RiskBadge } from "../components/RiskBadge";
import { ErrorState, LoadingState } from "../components/StatusStates";
import { MAX_POLYPHARMACY_DRUGS, MIN_POLYPHARMACY_DRUGS } from "../constants";
import { analyzePolypharmacy, ApiError } from "../services/api";
import type { DrugSummary, PolypharmacyAnalyzeResponse } from "../types/api";

export function PolypharmacyAnalysisPage() {
  const [selected, setSelected] = useState<DrugSummary[]>([]);
  const [result, setResult] = useState<PolypharmacyAnalyzeResponse | null>(null);
  const [status, setStatus] = useState<"idle" | "loading" | "error">("idle");
  const [errorMessage, setErrorMessage] = useState("");

  const nameFor = (drugId: string) =>
    selected.find((d) => d.drug_id === drugId)?.name ?? drugId;

  function handleAdd(drug: DrugSummary) {
    setSelected((prev) => (prev.length >= MAX_POLYPHARMACY_DRUGS ? prev : [...prev, drug]));
    setResult(null);
  }

  function handleRemove(drugId: string) {
    setSelected((prev) => prev.filter((d) => d.drug_id !== drugId));
    setResult(null);
  }

  async function handleAnalyze() {
    if (selected.length < MIN_POLYPHARMACY_DRUGS) return;
    setStatus("loading");
    setResult(null);
    try {
      const response = await analyzePolypharmacy(selected.map((d) => d.drug_id));
      setResult(response);
      setStatus("idle");
    } catch (err) {
      setErrorMessage(err instanceof ApiError ? err.message : "Analysis failed");
      setStatus("error");
    }
  }

  return (
    <div className="page page--polypharmacy">
      <h1>Polypharmacy analysis</h1>
      <p className="page__lede">
        Select {MIN_POLYPHARMACY_DRUGS} to {MAX_POLYPHARMACY_DRUGS} drugs. Every pair is scored
        independently; this does not model combined three-or-more-drug effects.
      </p>

      <DrugPicker selected={selected} onAdd={handleAdd} onRemove={handleRemove} max={MAX_POLYPHARMACY_DRUGS} />

      <button
        type="button"
        className="button button--primary"
        disabled={selected.length < MIN_POLYPHARMACY_DRUGS || status === "loading"}
        onClick={handleAnalyze}
      >
        {status === "loading" ? "Analyzing..." : "Analyze combination"}
      </button>

      {status === "error" && <ErrorState message={errorMessage} />}
      {status === "loading" && <LoadingState label="Scoring every pair..." />}

      {result && status === "idle" && (
        <section className="result-panel" aria-live="polite">
          <p className="result-panel__summary">{result.summary_method}</p>
          <p className="result-panel__warning">{result.higher_order_warning}</p>

          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Drug A</th>
                  <th>Drug B</th>
                  <th>Result</th>
                </tr>
              </thead>
              <tbody>
                {result.pairwise_results.map((pair, index) => (
                  <tr key={index}>
                    <td>{nameFor(pair.drug_a)}</td>
                    <td>{nameFor(pair.drug_b)}</td>
                    <td>
                      {pair.status === "ok" ? (
                        <RiskBadge predictedLabel={pair.predicted_label} riskScore={pair.risk_score} />
                      ) : (
                        <span className="risk-badge risk-badge--unknown">{pair.status}</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
