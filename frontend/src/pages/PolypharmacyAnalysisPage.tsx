import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { DrugBall } from "../components/DrugBall";
import { DrugField } from "../components/DrugField";
import { SmallLadder } from "../components/Ladder";
import { MoleculeViewer3D } from "../components/MoleculeViewer3D";
import { ErrorNotice, NoModelNotice, Pending, WarningsBanner } from "../components/Notice";
import { VariantPicker } from "../components/VariantPicker";
import { CloseIcon } from "../components/icons";
import { MAX_POLYPHARMACY_DRUGS, MIN_POLYPHARMACY_DRUGS } from "../constants";
import { formatScore } from "../format";
import { usePageTitle } from "../hooks/usePageTitle";
import { useRequest } from "../hooks/useRequest";
import type { Focus, PairLink } from "../network/layout";
import type { Drug, NetworkModel } from "../network/model";
import { isRecorded } from "../network/model";
import { pairPath, storyPath } from "../paths";
import { analyzePolypharmacy, getMoleculeProfile } from "../services/api";
import { useNetwork } from "../state/network";
import { rememberCheck } from "../state/recentChecks";
import { pointsAt, useStageFocus, WHOLE_NETWORK } from "../state/stage";
import { useVariant } from "../state/variant";
import type { MoleculeProfileResponse, RegimenEntryInput, ReviewStatus } from "../types/api";

interface UnseenEntry {
  key: string;
  smiles: string;
  label: string;
}

/** Reads the drugs in the link, such as /polypharmacy?drugs=cid000004594,cid000003672. */
function readLink(model: NetworkModel, param: string) {
  const ids = [...new Set(param.split(",").filter(Boolean))];
  const known = ids.flatMap((id) => model.byId.get(id) ?? []);
  return {
    drugs: known.slice(0, MAX_POLYPHARMACY_DRUGS),
    unknown: ids.filter((id) => !model.byId.has(id)),
    overLimit: Math.max(known.length - MAX_POLYPHARMACY_DRUGS, 0),
  };
}

interface ScoredPair {
  key: string;
  nameA: string;
  nameB: string;
  catalogLink: PairLink | null;
  href: string | null;
  score: number | null;
  flagged: boolean;
  recorded: boolean;
  reviewStatus: ReviewStatus | null;
  severityLabel: string | null;
}

function RegimenGallery({
  entries,
  variant,
}: {
  entries: RegimenEntryInput[];
  variant: string;
}) {
  const [open, setOpen] = useState(false);
  const loadGallery = useMemo(() => {
    if (!open || entries.length === 0) return null;
    return () =>
      Promise.all(
        entries.map((e) =>
          getMoleculeProfile({ drugId: e.drug_id, smiles: e.smiles, variant }).catch(
            (): MoleculeProfileResponse | null => null,
          ),
        ),
      );
  }, [open, entries, variant]);

  const request = useRequest(loadGallery);

  return (
    <section className="section">
      <div className="section__head">
        <h2>3D conformers for active drugs</h2>
        <button type="button" className="text-button" onClick={() => setOpen((v) => !v)}>
          {open ? "Hide 3D gallery" : `Show 3D conformers (${entries.length})`}
        </button>
      </div>
      {open && request.status === "loading" && (
        <p className="pending" role="status">
          Generating 3D conformers
        </p>
      )}
      {open && request.status === "ready" && (
        <>
          <div className="mol-grid">
            {request.data.map((prof, idx) =>
              prof ? (
                <MoleculeViewer3D
                  key={prof.drug_id ?? prof.smiles ?? idx}
                  title={prof.name ?? prof.drug_id ?? `Drug ${idx + 1}`}
                  molblock={prof.molblock_3d}
                  height={220}
                />
              ) : null,
            )}
          </div>
          <p className="mol-note">
            3D coordinates are MMFF structure visualizations; the model consumes 2D molecular graphs.
          </p>
        </>
      )}
    </section>
  );
}

function PairRow({
  pair,
  onPoint,
}: {
  pair: ScoredPair;
  onPoint: (pair: PairLink | null) => void;
}) {
  const { nameA, nameB, catalogLink, href, score, flagged, recorded, reviewStatus, severityLabel } =
    pair;
  const names = `${nameA} and ${nameB}`;
  const statusHint =
    reviewStatus === "abstain_manual_review"
      ? "Review"
      : recorded
        ? "On record"
        : severityLabel
          ? severityLabel.split(" /")[0]
          : "";

  const content = (
    <>
      <span className="pair-row__names" title={names}>
        {names}
      </span>
      <span
        className="pair-row__record"
        data-review={reviewStatus === "abstain_manual_review"}
      >
        {statusHint}
      </span>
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
    </>
  );

  if (!href) {
    return (
      <li>
        <div className="pair-row">{content}</div>
      </li>
    );
  }

  return (
    <li>
      <Link
        className="pair-row"
        to={href}
        onPointerEnter={() => onPoint(catalogLink)}
        onPointerLeave={() => onPoint(null)}
        onFocus={() => onPoint(catalogLink)}
        onBlur={() => onPoint(null)}
      >
        {content}
      </Link>
    </li>
  );
}

function Results({
  model,
  drugs,
  unseen,
}: {
  model: NetworkModel;
  drugs: Drug[];
  unseen: UnseenEntry[];
}) {
  const { selected: variant } = useVariant();

  const entries = useMemo<RegimenEntryInput[]>(
    () => [
      ...drugs.map((d) => ({ drug_id: d.id, label: d.name })),
      ...unseen.map((u) => ({ smiles: u.smiles, label: u.label })),
    ],
    [drugs, unseen],
  );

  const load = useMemo(
    () => () => analyzePolypharmacy({ drugs: entries, variant }),
    [entries, variant],
  );
  const request = useRequest(load);
  const [pointed, setPointed] = useState<PairLink | null>(null);
  const response = request.status === "ready" ? request.data : null;

  const pairs = useMemo<ScoredPair[]>(() => {
    if (!response) return [];
    return response.pairwise_results
      .map((result) => {
        const a = model.byId.get(result.drug_a);
        const b = model.byId.get(result.drug_b);
        const ua = unseen.find((u) => u.smiles === result.drug_a);
        const ub = unseen.find((u) => u.smiles === result.drug_b);
        const nameA = a?.name ?? result.drug_a_info?.name ?? ua?.label ?? result.drug_a;
        const nameB = b?.name ?? result.drug_b_info?.name ?? ub?.label ?? result.drug_b;
        const score = result.status === "ok" ? result.risk_score : null;
        const flagged = result.predicted_label === "likely_interaction";
        const recorded = a && b ? isRecorded(model, a, b) : Boolean(result.recorded);
        const catalogLink: PairLink | null = a && b ? { a, b, score, flagged } : null;
        const href =
          a && b
            ? pairPath(a, b)
            : a && ub
              ? `/interactions?a=${encodeURIComponent(a.id)}&bsmi=${encodeURIComponent(ub.smiles)}`
              : ua && b
                ? `/interactions?a=${encodeURIComponent(b.id)}&bsmi=${encodeURIComponent(ua.smiles)}`
                : null;
        return {
          key: `${result.drug_a}-${result.drug_b}`,
          nameA,
          nameB,
          catalogLink,
          href,
          score,
          flagged,
          recorded,
          reviewStatus: result.review_status ?? null,
          severityLabel: result.severity?.label ?? null,
        };
      })
      .sort((x, y) => (y.score ?? -1) - (x.score ?? -1));
  }, [model, response, unseen]);

  const stageLinks = useMemo(
    () => pairs.flatMap((p) => (p.catalogLink ? [p.catalogLink] : [])),
    [pairs],
  );

  const allScored = response?.pairwise_results.every(({ status }) => status === "ok") ?? false;
  useEffect(() => {
    if (response && allScored && unseen.length === 0) {
      rememberCheck({
        kind: "regimen",
        drugIds: response.drug_ids,
        pairs: response.n_pairs_evaluated,
        flaggedPairs: response.n_likely_interactions,
      });
    }
  }, [response, allScored, unseen.length]);

  const highlight = pointed && stageLinks.includes(pointed) ? pointed : null;
  useStageFocus(
    useMemo((): Focus => {
      if (drugs.length >= 2) return { kind: "regimen", drugs, links: stageLinks, highlight };
      if (drugs.length === 1) return { kind: "drug", drug: drugs[0] };
      return WHOLE_NETWORK;
    }, [drugs, stageLinks, highlight]),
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
        Scoring {(entries.length * (entries.length - 1)) / 2} pairs
      </p>
    );
  }
  if (response.pairwise_results.some(({ status }) => status === "model_unavailable")) {
    return <NoModelNotice />;
  }

  const recordedCount = pairs.filter(({ recorded }) => recorded).length;
  const reviewSummary = response.regimen_review_summary;
  const abstainCount = reviewSummary?.counts?.abstain_manual_review ?? 0;

  return (
    <>
      <section className="section" aria-live="polite">
        <div className="answer__badges">
          {response.variant_label && <span className="pill">{response.variant_label}</span>}
          {abstainCount > 0 && (
            <span className="pill pill--warn">{abstainCount} borderline (manual review)</span>
          )}
          {reviewSummary?.any_domain_shift && (
            <span className="pill pill--warn">Includes out-of-distribution drug</span>
          )}
        </div>
        <h2 className="answer__title">
          {response.n_likely_interactions} of {response.n_pairs_evaluated} pairs flagged,{" "}
          {recordedCount} on record.
        </h2>
        <p>{response.higher_order_warning}</p>
        <WarningsBanner
          warnings={[...(response.domain_shift_warnings ?? []), ...(response.warnings ?? [])]}
          fallbackReason={response.fallback_applied ? response.fallback_reason : null}
        />
        <p className="regimen__hint">
          Point at a pair to find it in the network. Open one for 2D/3D motifs and full details.
        </p>
        <ul className="rows">
          {pairs.map((pair) => (
            <PairRow key={pair.key} pair={pair} onPoint={setPointed} />
          ))}
        </ul>
      </section>
      <RegimenGallery entries={entries} variant={variant} />
    </>
  );
}

function FewDrugsFocus({ drug }: { drug: Drug | null }) {
  useStageFocus(useMemo(() => (drug ? { kind: "drug", drug } : WHOLE_NETWORK), [drug]));
  return null;
}

function Regimen({ model }: { model: NetworkModel }) {
  const [params, setParams] = useSearchParams();
  const param = params.get("drugs") ?? "";
  const { drugs, unknown, overLimit } = useMemo(() => readLink(model, param), [model, param]);
  const [unseen, setUnseen] = useState<UnseenEntry[]>([]);
  const [smilesDraft, setSmilesDraft] = useState("");
  const [labelDraft, setLabelDraft] = useState("");

  const totalCount = drugs.length + unseen.length;
  usePageTitle(totalCount ? `Regimen of ${totalCount}` : "Check a regimen");
  const ready = totalCount >= MIN_POLYPHARMACY_DRUGS;

  const setDrugs = (next: Drug[]) =>
    setParams(next.length ? { drugs: next.map(({ id }) => id).join(",") } : {}, { replace: true });
  const full = totalCount >= MAX_POLYPHARMACY_DRUGS;

  return (
    <>
      <h1>Check a regimen</h1>
      <p className="lead">
        Add {MIN_POLYPHARMACY_DRUGS} to {MAX_POLYPHARMACY_DRUGS} drugs (from the catalog or by
        SMILES). Every pair among them gets checked against the record and scored by the model.
      </p>
      <VariantPicker />

      <div className="regimen__add">
        <DrugField
          model={model}
          label="Add a drug"
          placeholder={
            full ? `The limit is ${MAX_POLYPHARMACY_DRUGS} drugs` : "Add a drug by name or drug ID"
          }
          value={null}
          exclude={drugs}
          onChange={(drug) => !full && setDrugs([...drugs, drug])}
        />
      </div>

      {!full && (
        <form
          className="regimen__smiles"
          onSubmit={(e) => {
            e.preventDefault();
            const smi = smilesDraft.trim();
            if (!smi || full) return;
            if (unseen.some((u) => u.smiles === smi)) return;
            const label = labelDraft.trim() || `SMILES #${unseen.length + 1}`;
            setUnseen((prev) => [...prev, { key: `${smi}-${prev.length}`, smiles: smi, label }]);
            setSmilesDraft("");
            setLabelDraft("");
          }}
        >
          <input
            type="text"
            value={smilesDraft}
            onChange={(e) => setSmilesDraft(e.target.value)}
            placeholder="Optional unseen SMILES (e.g. CC(=O)Oc1ccccc1C(=O)O)"
            aria-label="Unseen molecule SMILES"
          />
          <input
            type="text"
            value={labelDraft}
            onChange={(e) => setLabelDraft(e.target.value)}
            placeholder="Label (optional)"
            aria-label="Unseen molecule label"
          />
          <button type="submit" className="button button--quiet">
            Add SMILES
          </button>
        </form>
      )}

      {totalCount > 0 && (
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
          {unseen.map((u) => (
            <li key={u.key} className="pick-chip pick-chip--smiles">
              <span className="pick-chip__name" title={u.smiles}>
                {u.label} (SMILES)
              </span>
              <button
                type="button"
                className="pick-chip__remove"
                aria-label={`Remove ${u.label}`}
                onClick={() => setUnseen((prev) => prev.filter((item) => item.key !== u.key))}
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
        <Results
          key={`${param}|${unseen.map((u) => u.smiles).join(",")}`}
          model={model}
          drugs={drugs}
          unseen={unseen}
        />
      ) : (
        <p className="regimen__hint">
          <FewDrugsFocus drug={drugs[0] ?? null} />
          {totalCount === 0 ? "Start with any drug." : "Add one more drug to check the pairs."}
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
