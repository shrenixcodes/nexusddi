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
function drugsFromLink(model: NetworkModel | null, param: string | null) {
  const ids = param ? [...new Set(param.split(",").filter(Boolean))] : [];
  const drugs: DrugSummary[] = [];
  const unknown: string[] = [];
  let overLimit = 0;
  for (const id of ids) {
    const drug = model?.byId.get(id);
    // Without the network the names are unknown, but the IDs still work.
    if (model && !drug) unknown.push(id);
    else if (drugs.length >= MAX_POLYPHARMACY_DRUGS) overLimit += 1;
    else drugs.push({ drug_id: id, name: drug?.name ?? null, formula: drug?.formula ?? null });
  }
  return { drugs, unknown, overLimit };
}

/** An answer, kept with the list of drugs it was asked for. */
type Run =
  | { param: string; state: "loading" }
  | { param: string; state: "done"; response: PolypharmacyAnalyzeResponse }
  | { param: string; state: "error"; message: string };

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
  // The link holds the list, so it can be shared and the back button works.
  const [params, setParams] = useSearchParams();
  const param = params.get("drugs") ?? "";
  const { drugs: selected, unknown, overLimit } = useMemo(() => drugsFromLink(model, param), [model, param]);
  const [run, setRun] = useState<Run | null>(null);
  // An answer only counts for the list it was asked for.
  const current = run?.param === param ? run : null;
  const result = current?.state === "done" ? current.response : null;
  const status = current?.state === "loading" ? "loading" : current?.state === "error" ? "error" : "idle";
  const errorMessage = current?.state === "error" ? current.message : "";

  const setSelected = (drugs: DrugSummary[]) =>
    setParams(drugs.length ? { drugs: drugs.map((d) => d.drug_id).join(",") } : {}, { replace: true });

  const nameFor = (drugId: string) =>
    selected.find((d) => d.drug_id === drugId)?.name ?? drugId;

  function handleAdd(drug: DrugSummary) {
    if (selected.some((d) => d.drug_id === drug.drug_id)) return;
    setSelected(selected.length >= MAX_POLYPHARMACY_DRUGS ? selected : [...selected, drug]);
  }

  function handleRemove(drugId: string) {
    setSelected(selected.filter((d) => d.drug_id !== drugId));
  }

  async function handleAnalyze() {
    if (selected.length < MIN_POLYPHARMACY_DRUGS) return;
    const asked = param;
    setRun({ param: asked, state: "loading" });
    try {
      const response = await analyzePolypharmacy(selected.map((d) => d.drug_id));
      setRun((latest) => (latest?.param === asked ? { param: asked, state: "done", response } : latest));
      // Only a fully scored regimen is worth listing; unscored pairs are not "not flagged".
      if (response.pairwise_results.every((pair) => pair.status === "ok")) {
        rememberCheck({
          kind: "regimen",
          drugIds: response.drug_ids,
          pairs: response.n_pairs_evaluated,
          flaggedPairs: response.n_likely_interactions,
        });
      }
    } catch (err) {
      const message = err instanceof ApiError ? err.message : "Analysis failed";
      setRun((latest) => (latest?.param === asked ? { param: asked, state: "error", message } : latest));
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

      {unknown.length > 0 && (
        <p className="status-state" role="status">
          Left out {unknown.join(", ")}, which {unknown.length === 1 ? "is" : "are"} not in the data.
        </p>
      )}
      {overLimit > 0 && (
        <p className="status-state" role="status">
          Only the first {MAX_POLYPHARMACY_DRUGS} drugs were kept, so {overLimit} more{" "}
          {overLimit === 1 ? "was" : "were"} left out.
        </p>
      )}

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
