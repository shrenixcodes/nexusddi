import { useEffect, useState } from "react";
import { DrugPicker } from "../components/DrugPicker";
import { GraphView } from "../components/GraphView";
import { ErrorState, LoadingState, EmptyState } from "../components/StatusStates";
import { ApiError, getDrugNeighbors, predictInteraction } from "../services/api";
import type { DrugSummary, InteractionPredictResponse } from "../types/api";

export function GraphVisualizationPage() {
  const [center, setCenter] = useState<DrugSummary[]>([]);
  const [candidate, setCandidate] = useState<DrugSummary[]>([]);
  const [neighbors, setNeighbors] = useState<DrugSummary[]>([]);
  const [predicted, setPredicted] = useState<InteractionPredictResponse | null>(null);
  const [status, setStatus] = useState<"idle" | "loading" | "error">("idle");
  const [errorMessage, setErrorMessage] = useState("");

  const centerDrug = center[0] ?? null;
  const candidateDrug = candidate[0] ?? null;

  useEffect(() => {
    if (!centerDrug) {
      setNeighbors([]);
      return;
    }
    setStatus("loading");
    getDrugNeighbors(centerDrug.drug_id)
      .then((response) => {
        setNeighbors(response.results);
        setStatus("idle");
      })
      .catch((err: unknown) => {
        setErrorMessage(err instanceof ApiError ? err.message : "Failed to load neighbors");
        setStatus("error");
      });
  }, [centerDrug]);

  useEffect(() => {
    setPredicted(null);
    if (!centerDrug || !candidateDrug) return;
    predictInteraction(centerDrug.drug_id, candidateDrug.drug_id)
      .then(setPredicted)
      .catch(() => setPredicted(null));
  }, [centerDrug, candidateDrug]);

  function recenter(drug: DrugSummary) {
    setCenter([drug]);
    setCandidate([]);
  }

  return (
    <div className="page page--graph">
      <h1>Interaction graph</h1>
      <p className="page__lede">
        Pick a drug to see its known recorded interactions from the training graph. Optionally
        pick a second drug to see a model-predicted edge, shown with a distinct style -- it is
        not a confirmed biomedical fact.
      </p>

      <div className="graph-controls">
        <DrugPicker
          selected={center}
          onAdd={(d) => setCenter([d])}
          onRemove={() => setCenter([])}
          max={1}
          label="Center drug"
        />
        {centerDrug && (
          <DrugPicker
            selected={candidate}
            onAdd={(d) => setCandidate([d])}
            onRemove={() => setCandidate([])}
            max={1}
            label="Optional: test a predicted edge against"
          />
        )}
      </div>

      {!centerDrug && <EmptyState message="Select a drug above to visualize its interaction graph." />}
      {status === "loading" && <LoadingState label="Loading known interactions..." />}
      {status === "error" && <ErrorState message={errorMessage} />}

      {centerDrug && status === "idle" && neighbors.length === 0 && (
        <EmptyState message={`No known interactions recorded for ${centerDrug.name ?? centerDrug.drug_id} in this dataset.`} />
      )}

      {centerDrug && status === "idle" && neighbors.length > 0 && (
        <GraphView
          center={centerDrug}
          neighbors={neighbors}
          predictedEdge={
            predicted && predicted.status === "ok" && candidateDrug
              ? { drug: candidateDrug, result: predicted }
              : null
          }
          onNodeClick={recenter}
        />
      )}
    </div>
  );
}
