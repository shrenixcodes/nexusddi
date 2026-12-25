import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { formatScore } from "../format";
import { useRequest } from "../hooks/useRequest";
import type { Drug, NetworkModel } from "../network/model";
import { isRecorded, splitPartners } from "../network/model";
import { predictInteraction } from "../services/api";
import { rememberCheck } from "../state/recentChecks";
import { useStageFocus } from "../state/stage";
import { DrugChip } from "./DrugLink";
import { regimenPath, storyPath } from "../paths";
import { Ladder } from "./Ladder";
import { ErrorNotice, NoModelNotice } from "./Notice";
import { OverlapBar } from "./OverlapBar";

const SHOWN_PARTNERS = 9;

function verdictOf(recorded: boolean, flagged: boolean): { title: string; text: string } {
  if (recorded && flagged) {
    return {
      title: "Yes, it is on record, and the model agrees.",
      text: "The model learned from recorded pairs, possibly this one, so its score is not extra proof.",
    };
  }
  if (recorded) {
    return {
      title: "Yes, it is on record, but the model misses it.",
      text: "The score is too low to be flagged. The record counts for more than the model here.",
    };
  }
  if (flagged) {
    return {
      title: "Not on record, but the model expects it.",
      text: "These two look like pairs that are on record. Treat this as a lead to look up, not as a finding.",
    };
  }
  return {
    title: "Nothing on record, and the model does not flag it.",
    text: "That is not proof that the two are safe together. The data only knows what someone recorded.",
  };
}

function SharedPartners({ drugs, maxDegree }: { drugs: Drug[]; maxDegree: number }) {
  const [all, setAll] = useState(false);
  if (drugs.length === 0) return <p>No drug is recorded as interacting with both.</p>;
  const shown = all ? drugs : drugs.slice(0, SHOWN_PARTNERS);
  return (
    <>
      <p>
        {drugs.length === 1 ? "One drug interacts" : `${drugs.length} drugs interact`} with both. Pick
        one to open its story.
      </p>
      <ul className="chips">
        {shown.map((drug) => (
          <li key={drug.id}>
            <DrugChip drug={drug} maxDegree={maxDegree} />
          </li>
        ))}
      </ul>
      {drugs.length > SHOWN_PARTNERS && (
        <button type="button" className="text-button" onClick={() => setAll(!all)}>
          {all ? "Show fewer" : `Show all ${drugs.length}`}
        </button>
      )}
    </>
  );
}

/** Everything known about one pair: the record, the model's score and the evidence. */
export function PairResult({ model, a, b }: { model: NetworkModel; a: Drug; b: Drug }) {
  const load = useMemo(() => () => predictInteraction(a.id, b.id), [a, b]);
  const request = useRequest(load);
  const result = request.status === "ready" ? request.data : null;
  const score = result?.risk_score ?? null;
  const flagged = result?.predicted_label === "likely_interaction";
  const recorded = isRecorded(model, a, b);
  const split = useMemo(() => splitPartners(model, a, b), [model, a, b]);

  useStageFocus(
    useMemo(() => ({ kind: "pair", link: { a, b, score, flagged } }) as const, [a, b, score, flagged]),
  );

  useEffect(() => {
    if (score !== null) rememberCheck({ kind: "pair", drugIds: [a.id, b.id], score, flagged });
  }, [a, b, score, flagged]);

  const verdict = verdictOf(recorded, flagged);
  const similar = (result?.evidence ?? []).filter(({ type }) => type === "nearest_structural_neighbor");

  return (
    <>
      <section className="answer" aria-live="polite" aria-busy={request.status === "loading"}>
        {score !== null ? (
          <>
            <h2 className="answer__title">{verdict.title}</h2>
            <p>{verdict.text}</p>
          </>
        ) : (
          <>
            <h2 className="answer__title">
              {recorded ? "Yes, it is on record." : "Nothing on record."}
            </h2>
            <p>
              {recorded
                ? null
                : "That is not proof that the two are safe together. The data only knows what someone recorded."}
              {request.status === "loading" ? " Asking the model for a score." : null}
            </p>
          </>
        )}

        {request.status === "error" && (
          <ErrorNotice title="Could not get a score" retry={request.retry}>
            <p>{request.message}</p>
          </ErrorNotice>
        )}
        {result?.status === "model_unavailable" && <NoModelNotice />}
        {result?.status === "unknown_drug" && (
          <ErrorNotice title="The model does not know this pair">
            <p>It has never seen {result.unresolved_drug_ids.join(" or ")}, so it cannot score it.</p>
          </ErrorNotice>
        )}

        {(score !== null || request.status === "loading") && (
          <div className="answer__score">
            <Ladder score={score} flagged={flagged} />
            <div className="ladder-scale" aria-hidden="true">
              <span>0</span>
              <span>flagged from 0.50</span>
              <span>1</span>
            </div>
            {score !== null && (
              <p className="answer__reading">
                <strong>{formatScore(score)}</strong>
                <span>
                  Model score. It says how strongly the model expects a recorded interaction, not how
                  likely harm is.
                </span>
              </p>
            )}
          </div>
        )}
      </section>

      <section className="section">
        <h2>Who else they interact with</h2>
        <OverlapBar a={a} b={b} split={split} />
        <SharedPartners key={`${a.id}-${b.id}`} drugs={split.shared} maxDegree={model.maxDegree} />
      </section>

      {similar.length > 0 && (
        <section className="section">
          <h2>Evidence from similar drugs</h2>
          <ul className="evidence">
            {similar.map(({ detail }) => (
              <li key={detail}>{detail}.</li>
            ))}
          </ul>
        </section>
      )}

      <section className="section">
        <h2>Where to next</h2>
        <div className="actions">
          <Link className="button" to={regimenPath([a, b])}>
            Add a third drug
          </Link>
          <Link className="button button--quiet" to={storyPath(a)}>
            <span className="button__label">Open {a.name}</span>
          </Link>
          <Link className="button button--quiet" to={storyPath(b)}>
            <span className="button__label">Open {b.name}</span>
          </Link>
        </div>
      </section>
    </>
  );
}
