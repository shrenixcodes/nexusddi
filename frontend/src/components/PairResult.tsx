import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { formatScore } from "../format";
import { useRequest } from "../hooks/useRequest";
import type { Drug, NetworkModel } from "../network/model";
import { isRecorded, splitPartners } from "../network/model";
import { regimenPath, storyPath } from "../paths";
import { comparePairStructures, predictInteraction } from "../services/api";
import { rememberCheck } from "../state/recentChecks";
import { useStageFocus, WHOLE_NETWORK } from "../state/stage";
import { useVariant } from "../state/variant";
import type { DecoderExplanation, ResolvedDrugInfo, ReviewStatus, SeverityEstimate } from "../types/api";
import { DrugChip } from "./DrugLink";
import { Ladder } from "./Ladder";
import { ErrorNotice, NoModelNotice, WarningsBanner } from "./Notice";
import { OverlapBar } from "./OverlapBar";
import { PairStructureSection } from "./StructurePanels";

const SHOWN_PARTNERS = 9;

export type PairOperand =
  | { kind: "catalog"; drug: Drug }
  | { kind: "smiles"; smiles: string; label: string };

function verdictOf(
  recorded: boolean,
  flagged: boolean,
  reviewStatus?: ReviewStatus | null,
): { title: string; text: string } {
  if (reviewStatus === "abstain_manual_review") {
    return {
      title: recorded
        ? "On record, and model score is borderline."
        : "Borderline score — manual review suggested.",
      text: "The probability falls inside the ±0.10 abstention band around the threshold, so treat this as uncertain and verify against pharmacology references.",
    };
  }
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

function ReviewPill({ status }: { status: ReviewStatus | null | undefined }) {
  if (!status) return null;
  if (status === "alert_high_confidence") {
    return <span className="pill pill--alert">High-confidence alert</span>;
  }
  if (status === "abstain_manual_review") {
    return <span className="pill pill--warn">Abstain · manual review</span>;
  }
  return <span className="pill">Below threshold</span>;
}

function ModalityBadges({ info }: { info: ResolvedDrugInfo | null | undefined }) {
  if (!info) return null;
  return (
    <div className="badge-row">
      <strong className="badge-row__name">{info.name}</strong>
      <span className="pill">
        {info.source === "unseen_smiles_rdkit"
          ? "Unseen SMILES (KG zero-padded)"
          : info.is_cold_drug
            ? "Held-out cold drug"
            : "Training-seen catalog"}
      </span>
      <span className={`pill ${info.has_smiles ? "" : "pill--warn"}`}>
        {info.has_smiles ? "Structure available" : info.modality_badge.replaceAll("_", " ")}
      </span>
    </div>
  );
}

function SeverityPanel({
  severity,
  sideEffectCount,
}: {
  severity: SeverityEstimate;
  sideEffectCount: number | null;
}) {
  const labels = ["Low / Mild", "Moderate", "Severe"];
  return (
    <section className="section">
      <h2>Exploratory severity estimate</h2>
      <p>
        Estimated band: <strong>{severity.label}</strong>
        {sideEffectCount !== null
          ? ` (${sideEffectCount} recorded side-effect types in BioSNAP)`
          : ""}
        . The severity head is auxiliary (~45% accuracy across 3 bands), so treat it only as a
        triage hint rather than a clinical grading.
      </p>
      <div className="sev-bars">
        {severity.probabilities.map((p, idx) => (
          <div key={labels[idx] ?? idx} className="sev-bar">
            <span className="sev-bar__label">{labels[idx] ?? `Class ${idx}`}</span>
            <span className="sev-bar__track">
              <span
                className="sev-bar__fill"
                data-active={idx === severity.predicted_class}
                style={{ width: `${Math.round(p * 100)}%` }}
              />
            </span>
            <span className="sev-bar__val">{Math.round(p * 100)}%</span>
          </div>
        ))}
      </div>
    </section>
  );
}

function ExplainGatePanel({
  explanation,
  tanimoto,
  drugAInfo,
  drugBInfo,
}: {
  explanation: DecoderExplanation;
  tanimoto: number | null;
  drugAInfo?: ResolvedDrugInfo | null;
  drugBInfo?: ResolvedDrugInfo | null;
}) {
  return (
    <section className="section">
      <h2>Model signals &amp; modality provenance</h2>
      <div className="modality-stack">
        <ModalityBadges info={drugAInfo} />
        <ModalityBadges info={drugBInfo} />
      </div>
      <dl className="facts">
        <div>
          <dt>Pairwise Tanimoto</dt>
          <dd>{tanimoto !== null ? tanimoto.toFixed(4) : "n/a"}</dd>
        </div>
        <div>
          <dt>Explain gate mean</dt>
          <dd>{explanation.mean_gate_activation.toFixed(4)} across 512 fused dimensions</dd>
        </div>
        <div>
          <dt>Top active gate dims</dt>
          <dd>
            {explanation.top_embedding_dims
              .map((d) => `#${d.dim} (${d.gate_weight.toFixed(3)})`)
              .join(", ")}
          </dd>
        </div>
      </dl>
    </section>
  );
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

function nameOf(op: PairOperand): string {
  return op.kind === "catalog" ? op.drug.name : op.label;
}

/** Everything known about one pair: the record, the model's score, chemistry motifs, and Phase 2 metadata. */
export function PairResult({
  model,
  a,
  b,
}: {
  model: NetworkModel;
  a: PairOperand;
  b: PairOperand;
}) {
  const { selected: variant } = useVariant();
  const bothCatalog = a.kind === "catalog" && b.kind === "catalog";

  const loadPrediction = useMemo(() => {
    return () =>
      predictInteraction({
        drug_a: a.kind === "catalog" ? a.drug.id : undefined,
        drug_a_smiles: a.kind === "smiles" ? a.smiles : undefined,
        drug_a_label: a.kind === "smiles" ? a.label : undefined,
        drug_b: b.kind === "catalog" ? b.drug.id : undefined,
        drug_b_smiles: b.kind === "smiles" ? b.smiles : undefined,
        drug_b_label: b.kind === "smiles" ? b.label : undefined,
        variant,
      });
  }, [a, b, variant]);

  const loadStructures = useMemo(() => {
    return () =>
      comparePairStructures({
        drug_a: a.kind === "catalog" ? a.drug.id : undefined,
        drug_a_smiles: a.kind === "smiles" ? a.smiles : undefined,
        drug_b: b.kind === "catalog" ? b.drug.id : undefined,
        drug_b_smiles: b.kind === "smiles" ? b.smiles : undefined,
        variant,
      });
  }, [a, b, variant]);

  const request = useRequest(loadPrediction);
  const structureRequest = useRequest(loadStructures);
  const result = request.status === "ready" ? request.data : null;
  const score = result?.risk_score ?? null;
  const threshold = result?.threshold ?? 0.36;
  const flagged = result?.predicted_label === "likely_interaction";
  const recorded = bothCatalog ? isRecorded(model, a.drug, b.drug) : Boolean(result?.recorded);
  const split = useMemo(
    () => (bothCatalog ? splitPartners(model, a.drug, b.drug) : null),
    [bothCatalog, model, a, b],
  );

  useStageFocus(
    useMemo(() => {
      if (bothCatalog) {
        return { kind: "pair", link: { a: a.drug, b: b.drug, score, flagged } } as const;
      }
      if (a.kind === "catalog") return { kind: "drug", drug: a.drug } as const;
      if (b.kind === "catalog") return { kind: "drug", drug: b.drug } as const;
      return WHOLE_NETWORK;
    }, [bothCatalog, a, b, score, flagged]),
  );

  useEffect(() => {
    if (bothCatalog && score !== null) {
      rememberCheck({ kind: "pair", drugIds: [a.drug.id, b.drug.id], score, flagged });
    }
  }, [bothCatalog, a, b, score, flagged]);

  const verdict = verdictOf(recorded, flagged, result?.review_status);
  const evidence = result?.evidence ?? [];
  const allWarnings = useMemo(() => {
    const merged = [...(result?.domain_shift_warnings ?? []), ...(result?.warnings ?? [])];
    const seen = new Set<string>();
    return merged.filter((w) => {
      const k = w.code + w.message;
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    });
  }, [result]);

  return (
    <>
      <section className="answer" aria-live="polite" aria-busy={request.status === "loading"}>
        {score !== null ? (
          <>
            <div className="answer__badges">
              <ReviewPill status={result?.review_status} />
              {result?.variant_label && <span className="pill">{result.variant_label}</span>}
              {result?.domain_shift_warning && (
                <span className="pill pill--warn">Out-of-distribution input</span>
              )}
            </div>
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
            <Ladder
              score={score}
              flagged={flagged}
              threshold={threshold}
              abstentionBand={result?.abstention_band ?? null}
            />
            <div className="ladder-scale" aria-hidden="true">
              <span>0</span>
              <span>
                flagged from {threshold.toFixed(2)}
                {result?.abstention_band
                  ? ` (review ${result.abstention_band[0].toFixed(2)}–${result.abstention_band[1].toFixed(2)})`
                  : ""}
              </span>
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

        {result && (
          <WarningsBanner
            warnings={allWarnings}
            fallbackReason={result.fallback_applied ? result.fallback_reason : null}
          />
        )}
      </section>

      {result?.severity && (
        <SeverityPanel
          severity={result.severity}
          sideEffectCount={result.recorded_side_effect_count}
        />
      )}

      {structureRequest.status === "ready" && (
        <PairStructureSection comparison={structureRequest.data} />
      )}

      {result?.explanation && (
        <ExplainGatePanel
          explanation={result.explanation}
          tanimoto={result.tanimoto_similarity}
          drugAInfo={result.drug_a_info}
          drugBInfo={result.drug_b_info}
        />
      )}

      {bothCatalog && split && (
        <section className="section">
          <h2>Who else they interact with</h2>
          <OverlapBar a={a.drug} b={b.drug} split={split} />
          <SharedPartners
            key={`${a.drug.id}-${b.drug.id}`}
            drugs={split.shared}
            maxDegree={model.maxDegree}
          />
        </section>
      )}

      {evidence.length > 0 && (
        <section className="section">
          <h2>Shared partner evidence</h2>
          <ul className="evidence">
            {evidence.map(({ detail }) => (
              <li key={detail}>{detail}.</li>
            ))}
          </ul>
        </section>
      )}

      <section className="section">
        <h2>Where to next</h2>
        <div className="actions">
          {bothCatalog && (
            <Link className="button" to={regimenPath([a.drug, b.drug])}>
              Add a third drug
            </Link>
          )}
          {a.kind === "catalog" && (
            <Link className="button button--quiet" to={storyPath(a.drug)}>
              <span className="button__label">Open {nameOf(a)}</span>
            </Link>
          )}
          {b.kind === "catalog" && (
            <Link className="button button--quiet" to={storyPath(b.drug)}>
              <span className="button__label">Open {nameOf(b)}</span>
            </Link>
          )}
        </div>
      </section>
    </>
  );
}
