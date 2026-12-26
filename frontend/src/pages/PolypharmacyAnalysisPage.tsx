import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { DrugBall } from "../components/DrugBall";
import { DrugField } from "../components/DrugField";
import { SmallLadder } from "../components/Ladder";
import { ErrorNotice, NoModelNotice, Pending } from "../components/Notice";
import { CloseIcon } from "../components/icons";
import { MAX_POLYPHARMACY_DRUGS, MIN_POLYPHARMACY_DRUGS } from "../constants";
import { formatScore } from "../format";
import { usePageTitle } from "../hooks/usePageTitle";
import { useRequest } from "../hooks/useRequest";
import type { Focus, PairLink } from "../network/layout";
import type { Drug, NetworkModel } from "../network/model";
import { isRecorded } from "../network/model";
import { pairPath, storyPath } from "../paths";
import { analyzePolypharmacy } from "../services/api";
import { useNetwork } from "../state/network";
import { rememberCheck } from "../state/recentChecks";
import { pointsAt, useStageFocus, WHOLE_NETWORK } from "../state/stage";

/** Reads the drugs in the link, such as /polypharmacy?drugs=DB00682,DB00252. */
function readLink(model: NetworkModel, param: string) {
  const ids = [...new Set(param.split(",").filter(Boolean))];
  const known = ids.flatMap((id) => model.byId.get(id) ?? []);
  return {
    drugs: known.slice(0, MAX_POLYPHARMACY_DRUGS),
    unknown: ids.filter((id) => !model.byId.has(id)),
    overLimit: Math.max(known.length - MAX_POLYPHARMACY_DRUGS, 0),
  };
}

interface ScoredPair extends PairLink {
  recorded: boolean;
}

function PairRow({
  pair,
  onPoint,
}: {
  pair: ScoredPair;
  onPoint: (pair: ScoredPair | null) => void;
}) {
  const { a, b, score, flagged, recorded } = pair;
  const names = `${a.name} and ${b.name}`;
  return (
    <li>
      <Link
        className="pair-row"
        to={pairPath(a, b)}
        onPointerEnter={() => onPoint(pair)}
        onPointerLeave={() => onPoint(null)}
        onFocus={() => onPoint(pair)}
        onBlur={() => onPoint(null)}
      >
        <span className="pair-row__names" title={names}>
          {names}
        </span>
        <span className="pair-row__record">{recorded ? "On record" : ""}</span>
        {score === null ? (
          <span className="pair-row__score">No score</span>
        ) : (
          <>
            <SmallLadder score={score} flagged={flagged} />
            <span className="pair-row__score">
              {formatScore(score)}
              <span className="visually-hidden">{flagged ? ", flagged" : ", not flagged"}</span>
            </span>
          </>
        )}
      </Link>
    </li>
  );
}

function Results({ model, drugs }: { model: NetworkModel; drugs: Drug[] }) {
  const load = useMemo(() => () => analyzePolypharmacy(drugs.map(({ id }) => id)), [drugs]);
  const request = useRequest(load);
  const [pointed, setPointed] = useState<ScoredPair | null>(null);
  const response = request.status === "ready" ? request.data : null;

  const pairs = useMemo<ScoredPair[]>(() => {
    if (!response) return [];
    return response.pairwise_results
      .flatMap((result) => {
        const a = model.byId.get(result.drug_a);
        const b = model.byId.get(result.drug_b);
        if (!a || !b) return [];
        return [
          {
            a,
            b,
            score: result.status === "ok" ? result.risk_score : null,
            flagged: result.predicted_label === "likely_interaction",
            recorded: isRecorded(model, a, b),
          },
        ];
      })
      .sort((x, y) => (y.score ?? -1) - (x.score ?? -1));
  }, [model, response]);

  const allScored = response?.pairwise_results.every(({ status }) => status === "ok") ?? false;
  useEffect(() => {
    // Unscored pairs are not "not flagged", so only full answers are kept.
    if (response && allScored) {
      rememberCheck({
        kind: "regimen",
        drugIds: response.drug_ids,
        pairs: response.n_pairs_evaluated,
        flaggedPairs: response.n_likely_interactions,
      });
    }
  }, [response, allScored]);

  // Hovering a pair singles out its strand in the network.
  const highlight = pointed && pairs.includes(pointed) ? pointed : null;
  useStageFocus(
    useMemo((): Focus => ({ kind: "regimen", drugs, links: pairs, highlight }), [drugs, pairs, highlight]),
  );

  if (request.status === "error") {
    return (
      <ErrorNotice title="Could not score the pairs" retry={request.retry}>
        <p>{request.message}</p>
      </ErrorNotice>
    );
  }
  if (!response) {
    return (
      <p className="pending" role="status">
        Scoring {(drugs.length * (drugs.length - 1)) / 2} pairs
      </p>
    );
  }
  if (response.pairwise_results.some(({ status }) => status === "model_unavailable")) {
    return <NoModelNotice />;
  }

  const recordedCount = pairs.filter(({ recorded }) => recorded).length;
  return (
    <section className="section" aria-live="polite">
      <h2 className="answer__title">
        {response.n_likely_interactions} of {response.n_pairs_evaluated} pairs flagged,{" "}
        {recordedCount} on record.
      </h2>
      <p>{response.higher_order_warning}</p>
      <p className="regimen__hint">Point at a pair to find it in the network. Open one for the full picture.</p>
      <ul className="rows">
        {pairs.map((pair) => (
          <PairRow key={`${pair.a.id}-${pair.b.id}`} pair={pair} onPoint={setPointed} />
        ))}
      </ul>
    </section>
  );
}

/** With fewer than two drugs there is no ring yet, so the network shows the one drug, or all. */
function FewDrugsFocus({ drug }: { drug: Drug | null }) {
  useStageFocus(useMemo(() => (drug ? { kind: "drug", drug } : WHOLE_NETWORK), [drug]));
  return null;
}

function Regimen({ model }: { model: NetworkModel }) {
  const [params, setParams] = useSearchParams();
  const param = params.get("drugs") ?? "";
  const { drugs, unknown, overLimit } = useMemo(() => readLink(model, param), [model, param]);
  usePageTitle(drugs.length ? `Regimen of ${drugs.length}` : "Check a regimen");
  const ready = drugs.length >= MIN_POLYPHARMACY_DRUGS;

  const setDrugs = (next: Drug[]) =>
    setParams(next.length ? { drugs: next.map(({ id }) => id).join(",") } : {}, { replace: true });
  const full = drugs.length >= MAX_POLYPHARMACY_DRUGS;

  return (
    <>
      <h1>Check a regimen</h1>
      <p className="lead">
        Add {MIN_POLYPHARMACY_DRUGS} to {MAX_POLYPHARMACY_DRUGS} drugs. Every pair among them gets
        checked against the record and scored by the model.
      </p>

      <div className="regimen__add">
        <DrugField
          model={model}
          label="Add a drug"
          placeholder={full ? `The limit is ${MAX_POLYPHARMACY_DRUGS} drugs` : "Add a drug by name or DrugBank ID"}
          value={null}
          exclude={drugs}
          onChange={(drug) => !full && setDrugs([...drugs, drug])}
        />
      </div>

      {drugs.length > 0 && (
        <ul className="chips regimen__drugs" aria-label="Drugs in this regimen">
          {drugs.map((drug) => (
            <li key={drug.id} className="pick-chip" {...pointsAt(drug)}>
              <DrugBall drug={drug} maxDegree={model.maxDegree} />
              <Link className="pick-chip__name" to={storyPath(drug)} title={drug.name}>
                {drug.name}
              </Link>
              <button
                type="button"
                className="pick-chip__remove"
                aria-label={`Remove ${drug.name}`}
                onClick={() => setDrugs(drugs.filter((other) => other !== drug))}
              >
                <CloseIcon />
              </button>
            </li>
          ))}
        </ul>
      )}

      {unknown.length > 0 && (
        <ErrorNotice title={`Left out ${unknown.join(", ")}`}>
          <p>{unknown.length === 1 ? "It is" : "They are"} not in the data.</p>
        </ErrorNotice>
      )}
      {overLimit > 0 && (
        <ErrorNotice title={`Kept the first ${MAX_POLYPHARMACY_DRUGS} drugs`}>
          <p>
            {overLimit} more {overLimit === 1 ? "was" : "were"} left out. Remove one to make room.
          </p>
        </ErrorNotice>
      )}

      {ready ? (
        <Results key={param} model={model} drugs={drugs} />
      ) : (
        <p className="regimen__hint">
          <FewDrugsFocus drug={drugs[0] ?? null} />
          {drugs.length === 0 ? "Start with any drug." : "Add one more drug to check the pairs."}
        </p>
      )}
    </>
  );
}

export function PolypharmacyAnalysisPage() {
  const network = useNetwork();
  return network.status === "ready" ? (
    <Regimen model={network.data} />
  ) : (
    <Pending request={network} what="the drug network" />
  );
}
