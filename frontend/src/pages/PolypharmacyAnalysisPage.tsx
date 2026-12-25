import { useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { DrugPicker } from "../components/DrugPicker";
import { RiskBadge } from "../components/RiskBadge";
import { ErrorState, LoadingState } from "../components/StatusStates";
import { MAX_POLYPHARMACY_DRUGS, MIN_POLYPHARMACY_DRUGS } from "../constants";
import { analyzePolypharmacy, ApiError } from "../services/api";
import type { Focus } from "../network/layout";
import type { NetworkModel } from "../network/model";
import { useNetwork } from "../state/network";
import { rememberCheck } from "../state/recentChecks";
import { useStageFocus, WHOLE_NETWORK } from "../state/stage";
import type { DrugSummary, PolypharmacyAnalyzeResponse } from "../types/api";

/** Drugs passed in the link, such as /polypharmacy?drugs=DB00682,DB00252. */
function drugsFromLink(model: NetworkModel | null, param: string | null): DrugSummary[] {
  if (!model || !param) return [];
  return [...new Set(param.split(","))]
    .flatMap((id) => {
      const drug = model.byId.get(id);
      return drug ? [{ drug_id: drug.id, name: drug.name, formula: drug.formula }] : [];
    })
    .slice(0, MAX_POLYPHARMACY_DRUGS);
}

/** Shows the chosen drugs on a ring in the network, joined once their pairs are scored. */
function useRegimenFocus(
  model: NetworkModel | null,
  selected: DrugSummary[],
  result: PolypharmacyAnalyzeResponse | null,
) {
  useStageFocus(
    useMemo((): Focus => {
      const drugs = model
        ? selected.flatMap(({ drug_id }) => model.byId.get(drug_id) ?? [])
        : [];
      if (!model || drugs.length < MIN_POLYPHARMACY_DRUGS) return WHOLE_NETWORK;
      const links = (result?.pairwise_results ?? []).flatMap((pair) => {
        const a = model.byId.get(pair.drug_a);
        const b = model.byId.get(pair.drug_b);
        if (!a || !b || !drugs.includes(a) || !drugs.includes(b)) return [];
        return [{ a, b, score: pair.risk_score, flagged: pair.predicted_label === "likely_interaction" }];
      });
      return { kind: "regimen", drugs, links, highlight: null };
    }, [model, selected, result]),
  );
}

export function PolypharmacyAnalysisPage() {
  const network = useNetwork();
  const model = network.status === "ready" ? network.data : null;
  const param = useSearchParams()[0].get("drugs");
  const [chosen, setSelected] = useState<DrugSummary[] | null>(null);
  const fromLink = useMemo(() => drugsFromLink(model, param), [model, param]);
  // Until someone changes the list, it is the one from the link.
  const selected = chosen ?? fromLink;
  const [result, setResult] = useState<PolypharmacyAnalyzeResponse | null>(null);
  const [status, setStatus] = useState<"idle" | "loading" | "error">("idle");
  const [errorMessage, setErrorMessage] = useState("");

  const nameFor = (drugId: string) =>
    selected.find((d) => d.drug_id === drugId)?.name ?? drugId;

  function handleAdd(drug: DrugSummary) {
    setSelected(selected.length >= MAX_POLYPHARMACY_DRUGS ? selected : [...selected, drug]);
    setResult(null);
  }

  function handleRemove(drugId: string) {
    setSelected(selected.filter((d) => d.drug_id !== drugId));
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
      rememberCheck({
        kind: "regimen",
        drugIds: response.drug_ids,
        pairs: response.n_pairs_evaluated,
        flaggedPairs: response.n_likely_interactions,
      });
    } catch (err) {
      setErrorMessage(err instanceof ApiError ? err.message : "Analysis failed");
      setStatus("error");
    }
  }

  useRegimenFocus(model, selected, result);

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
