import { useState } from "react";
import { DrugPicker } from "../components/DrugPicker";
import { EvidenceList } from "../components/EvidenceList";
import { RiskBadge } from "../components/RiskBadge";
import { ErrorState, LoadingState } from "../components/StatusStates";
import { ApiError, predictInteraction } from "../services/api";
import type { DrugSummary, InteractionPredictResponse } from "../types/api";

export function InteractionAnalysisPage() {
  const [selected, setSelected] = useState<DrugSummary[]>([]);
  const [result, setResult] = useState<InteractionPredictResponse | null>(null);
  const [status, setStatus] = useState<"idle" | "loading" | "error">("idle");
  const [errorMessage, setErrorMessage] = useState("");

  function handleAdd(drug: DrugSummary) {
    setSelected((prev) => (prev.length >= 2 ? prev : [...prev, drug]));
    setResult(null);
  }

  function handleRemove(drugId: string) {
    setSelected((prev) => prev.filter((d) => d.drug_id !== drugId));
    setResult(null);
  }

  async function handlePredict() {
    if (selected.length !== 2) return;
    setStatus("loading");
    setResult(null);
    try {
      const response = await predictInteraction(selected[0].drug_id, selected[1].drug_id);
      setResult(response);
      setStatus("idle");
    } catch (err) {
      setErrorMessage(err instanceof ApiError ? err.message : "Prediction failed");
      setStatus("error");
    }
  }

  return (
    <div className="page page--interactions">
      <h1>Interaction analysis</h1>
      <p className="page__lede">
        Select exactly two drugs to check whether the graph model predicts a likely interaction,
        and see the evidence behind that prediction.
      </p>

      <DrugPicker selected={selected} onAdd={handleAdd} onRemove={handleRemove} max={2} />

      <button
        type="button"
        className="button button--primary"
        disabled={selected.length !== 2 || status === "loading"}
        onClick={handlePredict}
      >
        {status === "loading" ? "Predicting..." : "Predict interaction"}
      </button>

      {status === "error" && <ErrorState message={errorMessage} />}
      {status === "loading" && <LoadingState label="Running prediction..." />}

      {result && status === "idle" && (
        <section className="result-panel" aria-live="polite">
          {result.status === "unknown_drug" && (
            <ErrorState
              message={`Unknown drug id(s): ${result.unresolved_drug_ids.join(", ")}`}
            />
          )}
          {result.status === "model_unavailable" && (
            <ErrorState message="The trained model is not currently available on the server." />
          )}
          {result.status === "ok" && (
            <>
              <div className="result-panel__header">
                <h2>
                  {selected[0]?.name ?? result.drug_a} + {selected[1]?.name ?? result.drug_b}
                </h2>
                <RiskBadge predictedLabel={result.predicted_label} riskScore={result.risk_score} />
              </div>
              <p className="result-panel__note">
                A "no recorded interaction" result means none was found in the training data,
                not that the combination is confirmed safe. Model version: {result.model_version}.
              </p>
              <h3>Evidence</h3>
              <EvidenceList evidence={result.evidence} />
            </>
          )}
        </section>
      )}
    </div>
  );
}
