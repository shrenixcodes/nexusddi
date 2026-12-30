"""Routes that back the web workspace, layered over the regimen screening service.

The screening endpoints in api.main speak the model's own language: catalogue
indices, SMILES, multi-variant runtime selection, and a regimen of two or more
drugs. The workspace asks slightly different questions -- what the recorded
interaction graph looks like, whether one named pair or unseen SMILES is flagged,
what chemistry motifs/conformers look like, and how Review 1 + Phase 2 models
performed -- so this router answers those in the shapes the interface consumes,
and delegates every prediction directly to api.main.predict_regimen.
"""
from __future__ import annotations

import json
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any, Literal

import networkx as nx
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from utils.chemistry_profile import canonicalize_smiles, compare_pair_structures, profile_smiles

RESEARCH_NOTICE = (
    "Experimental research decision-support output (TRL 3-4). Not a clinical "
    "decision, and the absence of a flagged pair is not evidence of safety."
)
HIGHER_ORDER_WARNING = (
    "This summarizes independent pairwise predictions. It does not model combined "
    "three-or-more-drug effects, so an unflagged regimen is not a safe regimen."
)
ARCHITECTURE = (
    "GAT molecular encoder + RGCN knowledge-graph encoder, fused into a tri-head "
    "pair decoder (interaction probability, exploratory severity, explanation gate)"
)
STRUCTURE_NOTE = (
    "Shared radius-2 Morgan substructures highlight structural similarity only, not "
    "model attention or a confirmed binding site. 3D conformers are RDKit ETKDG/MMFF "
    "visualizations for inspection; the model consumes 2D molecular graphs."
)
EVIDENCE_PARTNER_LIMIT = 5
GROUPING_SEED = 42
MIN_GROUP_SIZE = 3
ROOT = Path(__file__).resolve().parent.parent


class NetworkDrug(BaseModel):
    drug_id: str
    name: str | None
    formula: str | None
    known_interaction_count: int
    group: int | None


class NetworkGroup(BaseModel):
    hub_drug_id: str
    size: int


class NetworkResponse(BaseModel):
    drugs: list[NetworkDrug]
    interactions: list[tuple[int, int]]
    groups: list[NetworkGroup]


class WarningItem(BaseModel):
    code: str
    severity: str
    message: str
    applies_to: str | None = None


class VariantDescriptor(BaseModel):
    id: str
    label: str
    short_variant: str | None = None
    variant_full: str | None = None
    checkpoint: str
    available: bool
    loaded: bool
    is_default: bool
    is_phase2: bool
    threshold: float | None = None
    legacy_default_threshold: float | None = None
    best_epoch: int | None = None
    description: str = ""


class VariantsResponse(BaseModel):
    default_variant: str
    fallback_variant: str
    variants: list[VariantDescriptor]


class EvidenceItem(BaseModel):
    type: str
    detail: str


class SeverityEstimate(BaseModel):
    predicted_class: int
    label: str
    probabilities: list[float]
    exploratory: bool = True


class GateDimWeight(BaseModel):
    dim: int
    gate_weight: float


class DecoderExplanation(BaseModel):
    method: str
    mean_gate_activation: float
    top_embedding_dims: list[GateDimWeight] = Field(default_factory=list)


class ResolvedDrugInfo(BaseModel):
    slot: int | None = None
    name: str
    drug_id: str | None = None
    smiles: str = ""
    source: str = "catalog"
    has_smiles: bool = False
    structure_source: str = ""
    modality_badge: str = "structure_available"
    is_cold_drug: bool = False
    in_biosnap: bool | None = None
    in_mendeley: bool | None = None
    in_drugbank: bool | None = None


class InteractionPredictRequest(BaseModel):
    drug_a: str | None = None
    drug_b: str | None = None
    drug_a_smiles: str | None = None
    drug_b_smiles: str | None = None
    drug_a_label: str | None = None
    drug_b_label: str | None = None
    variant: str | None = None


class InteractionPredictResponse(BaseModel):
    drug_a: str
    drug_b: str
    status: str
    predicted_label: str | None = None
    risk_score: float | None = None
    threshold: float | None = None
    tanimoto_similarity: float | None = None
    recorded: bool | None = None
    recorded_side_effect_count: int | None = None
    severity: SeverityEstimate | None = None
    evidence: list[EvidenceItem] = Field(default_factory=list)
    unresolved_drug_ids: list[str] = Field(default_factory=list)
    model_version: str | None = None
    disclaimer: str = RESEARCH_NOTICE
    requested_variant: str | None = None
    served_variant: str | None = None
    variant_label: str | None = None
    fallback_applied: bool = False
    fallback_reason: str | None = None
    review_status: Literal["alert_high_confidence", "abstain_manual_review", "below_threshold"] | None = None
    in_abstention_band: bool | None = None
    abstention_band: list[float] | None = None
    domain_shift_flags: list[str] = Field(default_factory=list)
    domain_shift_warning: bool = False
    warnings: list[WarningItem] = Field(default_factory=list)
    domain_shift_warnings: list[WarningItem] = Field(default_factory=list)
    drug_a_info: ResolvedDrugInfo | None = None
    drug_b_info: ResolvedDrugInfo | None = None
    explanation: DecoderExplanation | None = None


class RegimenEntryInput(BaseModel):
    drug_id: str | None = None
    smiles: str | None = None
    label: str | None = None


class PolypharmacyAnalyzeRequest(BaseModel):
    drug_ids: list[str] = Field(default_factory=list)
    drugs: list[RegimenEntryInput] | None = None
    variant: str | None = None


class AbstentionBand(BaseModel):
    half_width: float
    lower: float
    upper: float
    rule: str


class RegimenReviewSummary(BaseModel):
    counts: dict[str, int]
    total_pairs: int
    any_abstain: bool
    any_domain_shift: bool
    abstention_band_lower: float
    abstention_band_upper: float


class PolypharmacyAnalyzeResponse(BaseModel):
    drug_ids: list[str]
    pairwise_results: list[InteractionPredictResponse]
    n_pairs_evaluated: int
    n_likely_interactions: int
    summary_method: str
    higher_order_warning: str = HIGHER_ORDER_WARNING
    disclaimer: str = RESEARCH_NOTICE
    requested_variant: str | None = None
    served_variant: str | None = None
    variant_label: str | None = None
    fallback_applied: bool = False
    fallback_reason: str | None = None
    threshold: float | None = None
    abstention_band: AbstentionBand | None = None
    regimen_review_summary: RegimenReviewSummary | None = None
    drugs: list[ResolvedDrugInfo] = Field(default_factory=list)
    warnings: list[WarningItem] = Field(default_factory=list)
    domain_shift_warnings: list[WarningItem] = Field(default_factory=list)


class MoleculeDescriptors(BaseModel):
    MolWt: float
    MolLogP: float
    TPSA: float
    HDonors: int
    HAcceptors: int
    RotatableBonds: int


class MoleculeBonds(BaseModel):
    total: int
    single: int
    double: int
    triple: int
    aromatic: int


class MoleculeProfileResponse(BaseModel):
    valid: bool
    drug_id: str | None = None
    name: str | None = None
    smiles: str = ""
    formula: str | None = None
    source: str = "catalog"
    has_smiles: bool = False
    structure_source: str = ""
    modality_badge: str = "structure_available"
    is_cold_drug: bool = False
    known_interaction_count: int | None = None
    heavy_atoms: int | None = None
    bonds: MoleculeBonds | None = None
    bond_summary: str = ""
    functional_groups: list[str] = Field(default_factory=list)
    brenk_pains_alerts: list[str] = Field(default_factory=list)
    descriptors: MoleculeDescriptors | None = None
    svg_2d: str | None = None
    molblock_3d: str | None = None


class PairCompareRequest(BaseModel):
    drug_a: str | None = None
    drug_b: str | None = None
    drug_a_smiles: str | None = None
    drug_b_smiles: str | None = None
    variant: str | None = None


class PairCompareResponse(BaseModel):
    drug_a: MoleculeProfileResponse
    drug_b: MoleculeProfileResponse
    shared_r2_bits: int
    tanimoto_similarity: float | None = None
    highlight_atoms_a: list[int] = Field(default_factory=list)
    highlight_atoms_b: list[int] = Field(default_factory=list)
    svg_2d_a: str | None = None
    svg_2d_b: str | None = None
    structure_note: str = STRUCTURE_NOTE


class SliceMetrics(BaseModel):
    """One evaluation slice. 1_cold holds pairs with one unseen drug, 2_cold both."""

    name: str
    n: int
    auc: float | None = None
    auprc: float | None = None
    accuracy: float | None = None
    f1: float | None = None


class EvaluationRun(BaseModel):
    name: str
    description: str
    split: str
    threshold: float | None = None
    overall: SliceMetrics
    slices: list[SliceMetrics] = Field(default_factory=list)


class SeverityMetrics(BaseModel):
    accuracy: float | None = None
    macro_f1: float | None = None
    exploratory: bool = True


class ModelMetricsResponse(BaseModel):
    model_available: bool
    epochs_run: int | None = None
    best_epoch: int | None = None
    selected_threshold: float | None = None
    runs: list[EvaluationRun] = Field(default_factory=list)
    severity: SeverityMetrics | None = None
    notes: str | None = None
    requested_variant: str | None = None
    served_variant: str | None = None
    variant_label: str | None = None
    fallback_applied: bool = False
    fallback_reason: str | None = None


class ModelInfoResponse(BaseModel):
    model_available: bool
    architecture: str | None = None
    n_drugs_known: int = 0
    n_cold_drugs: int = 0
    n_recorded_interactions: int = 0
    feature_dim: int | None = None
    embedding_dim: int | None = None
    threshold: float | None = None
    capabilities: list[str] = Field(default_factory=list)
    disclaimer: str = RESEARCH_NOTICE
    requested_variant: str | None = None
    served_variant: str | None = None
    variant_label: str | None = None
    fallback_applied: bool = False
    fallback_reason: str | None = None
    use_missing_modality: bool = False
    add_reverse_edges: bool = False
    calibration: dict[str, Any] = Field(default_factory=dict)
    warnings: list[WarningItem] = Field(default_factory=list)
    domain_shift_warnings: list[WarningItem] = Field(default_factory=list)
    modality_coverage: dict[str, Any] = Field(default_factory=dict)


class AblationRow(BaseModel):
    model: str
    split: str
    n: int
    auroc: float
    auprc: float
    acc_0_5: float | None = None
    f1_0_5: float | None = None
    acc_at_threshold: float | None = None
    f1_at_threshold: float | None = None
    brier: float | None = None


class Phase2SplitMetrics(BaseModel):
    split: str
    n: int
    auroc: float | None = None
    auprc: float | None = None
    f1_val_tuned: float | None = None
    accuracy_val_tuned: float | None = None
    f1_at_0_36: float | None = None
    brier_val_tuned: float | None = None


class Phase2VariantBenchmark(BaseModel):
    id: str
    short_variant: str
    variant_full: str
    label: str
    n_drugs: int
    n_relations: int
    use_missing_modality: bool
    add_reverse_edges: bool
    best_epoch: int | None = None
    epochs_run: int | None = None
    val_tuned_threshold: float | None = None
    device: str | None = None
    splits: list[Phase2SplitMetrics] = Field(default_factory=list)


class SotaRow(BaseModel):
    method: str
    dataset: str
    core_representation: str
    task: str
    key_metrics: str
    limitation_contrast: str


class BenchmarksResponse(BaseModel):
    review1_ablations: list[AblationRow] = Field(default_factory=list)
    phase2_ablations: list[Phase2VariantBenchmark] = Field(default_factory=list)
    sota_comparison: list[SotaRow] = Field(default_factory=list)
    dataset_cleanup: dict[str, Any] = Field(default_factory=dict)
    cross_db_enrichment: dict[str, Any] = Field(default_factory=dict)
    modality_coverage: dict[str, Any] = Field(default_factory=dict)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _to_resolved_info(node: dict[str, Any]) -> ResolvedDrugInfo:
    return ResolvedDrugInfo(
        slot=node.get("slot"),
        name=str(node.get("catalog_name") or node.get("name") or node.get("drug_id") or "Unknown"),
        drug_id=node.get("drug_id"),
        smiles=str(node.get("smiles") or ""),
        source=str(node.get("source") or "catalog"),
        has_smiles=bool(node.get("has_smiles", False)),
        structure_source=str(node.get("structure_source") or ""),
        modality_badge=str(node.get("modality_badge") or "structure_available"),
        is_cold_drug=bool(node.get("is_cold_drug", False)),
        in_biosnap=node.get("in_biosnap"),
        in_mendeley=node.get("in_mendeley"),
        in_drugbank=node.get("in_drugbank"),
    )


def _to_warnings(raw: list[dict[str, Any]] | None) -> list[WarningItem]:
    items: list[WarningItem] = []
    for entry in raw or []:
        items.append(
            WarningItem(
                code=str(entry.get("code") or "NOTICE"),
                severity=str(entry.get("severity") or "info"),
                message=str(entry.get("message") or ""),
                applies_to=entry.get("applies_to"),
            )
        )
    return items


def build_router() -> APIRouter:
    """Build the workspace router over api.main's multi-variant runtime engine."""
    from api.main import (
        DEFAULT_VARIANT,
        PHASE2_VARIANTS,
        SEV_LABELS,
        PredictRegimenRequest,
        RegimenItem,
        _build_modality_coverage_payload,
        _get_or_load_runtime,
        _resolve_runtime,
        _variant_descriptor,
        predict_regimen,
    )

    router = APIRouter()

    def label_of(runtime: Any, index: int) -> tuple[str | None, str | None]:
        record = runtime.names.get(runtime.drug_ids[index], {})
        fallback_name = None
        if runtime.catalog_drug_names and index < len(runtime.catalog_drug_names):
            fallback_name = runtime.catalog_drug_names[index]
        return record.get("name") or fallback_name, record.get("formula")

    @lru_cache(maxsize=4)
    def grouping_for(variant_key: str) -> tuple[list[int | None], list[tuple[int, int]]]:
        """Louvain communities over recorded interactions only."""
        runtime = _get_or_load_runtime(variant_key)
        graph = nx.Graph()
        graph.add_nodes_from(range(runtime.n_drugs))
        graph.add_edges_from(runtime.recorded)

        found = []
        for members in nx.community.louvain_communities(graph, seed=GROUPING_SEED):
            if len(members) < MIN_GROUP_SIZE:
                continue
            inside = graph.subgraph(members)
            hub = min(members, key=lambda i: (-inside.degree(i), i))
            found.append((hub, members))
        found.sort(key=lambda group: (-len(group[1]), group[0]))

        group_of: list[int | None] = [None] * runtime.n_drugs
        for position, (_, members) in enumerate(found):
            for member in members:
                group_of[member] = position
        return group_of, [(hub, len(members)) for hub, members in found]

    def shared_partner_evidence(runtime: Any, a: int, b: int) -> list[EvidenceItem]:
        if not runtime.partners or a >= len(runtime.partners) or b >= len(runtime.partners):
            return []
        shared = (runtime.partners[a] - {b}) & (runtime.partners[b] - {a})
        ranked = sorted(shared, key=lambda i: (-len(runtime.partners[i]), i))
        items = []
        for partner in ranked[:EVIDENCE_PARTNER_LIMIT]:
            name = label_of(runtime, partner)[0] or runtime.drug_ids[partner]
            items.append(
                EvidenceItem(
                    type="shared_interaction_partner",
                    detail=(
                        f"{name} is recorded as interacting with both drugs "
                        "independently of this prediction"
                    ),
                )
            )
        return items

    def _entry_identity(entry: RegimenItem, runtime: Any) -> str:
        if entry.drug_id is not None:
            idx = runtime.id_to_idx.get(str(entry.drug_id).strip().lower())
            if idx is not None:
                return f"idx:{idx}"
            return f"id:{str(entry.drug_id).strip().lower()}"
        canon = canonicalize_smiles(entry.smiles)
        return f"smi:{canon or (entry.smiles or '').strip()}"

    def _shape_pair(
        raw_pair: dict[str, Any],
        runtime: Any,
        screened: dict[str, Any],
        drug_a_key: str,
        drug_b_key: str,
    ) -> InteractionPredictResponse:
        node_a = raw_pair["drug_a"]
        node_b = raw_pair["drug_b"]
        idx_a = node_a.get("drug_index")
        idx_b = node_b.get("drug_index")

        recorded: bool | None = None
        effect_count: int | None = None
        evidence: list[EvidenceItem] = []
        if isinstance(idx_a, int) and isinstance(idx_b, int) and runtime.partners:
            recorded = idx_b in runtime.partners[idx_a]
            low, high = min(idx_a, idx_b), max(idx_a, idx_b)
            effect_count = runtime.effect_count.get((low, high))
            evidence = shared_partner_evidence(runtime, idx_a, idx_b)
        elif node_a.get("source") == "unseen_smiles_rdkit" or node_b.get("source") == "unseen_smiles_rdkit":
            recorded = False

        severity = raw_pair["severity"]
        expl = raw_pair.get("explanation") or {}
        top_dims = [
            GateDimWeight(dim=int(d["dim"]), gate_weight=float(d["gate_weight"]))
            for d in expl.get("top_embedding_dims", [])
        ]
        band_lo = raw_pair.get("abstention_band_lower")
        band_hi = raw_pair.get("abstention_band_upper")
        band = [float(band_lo), float(band_hi)] if band_lo is not None and band_hi is not None else None

        return InteractionPredictResponse(
            drug_a=drug_a_key,
            drug_b=drug_b_key,
            status="ok",
            predicted_label="likely_interaction" if raw_pair["alert"] else "below_threshold",
            risk_score=float(raw_pair["probability"]),
            threshold=float(raw_pair["threshold_used"]),
            tanimoto_similarity=float(raw_pair["tanimoto_similarity"]),
            recorded=recorded,
            recorded_side_effect_count=effect_count,
            severity=SeverityEstimate(
                predicted_class=int(severity["predicted_class"]),
                label=SEV_LABELS[int(severity["predicted_class"])],
                probabilities=[float(p) for p in severity["probabilities"]],
            ),
            evidence=evidence,
            model_version=str(screened.get("served_variant") or runtime.variant_id),
            requested_variant=screened.get("requested_variant"),
            served_variant=screened.get("served_variant"),
            variant_label=screened.get("variant_label"),
            fallback_applied=bool(screened.get("fallback_applied", False)),
            fallback_reason=screened.get("fallback_reason"),
            review_status=raw_pair.get("review_status"),
            in_abstention_band=raw_pair.get("in_abstention_band"),
            abstention_band=band,
            domain_shift_flags=list(raw_pair.get("domain_shift_flags") or []),
            domain_shift_warning=bool(raw_pair.get("domain_shift_warning", False)),
            warnings=_to_warnings(screened.get("warnings")),
            domain_shift_warnings=_to_warnings(screened.get("domain_shift_warnings")),
            drug_a_info=_to_resolved_info(node_a),
            drug_b_info=_to_resolved_info(node_b),
            explanation=DecoderExplanation(
                method=str(expl.get("method") or "decoder_explain_gate_and_tanimoto"),
                mean_gate_activation=float(expl.get("mean_gate_activation", 0.0)),
                top_embedding_dims=top_dims,
            ),
        )

    @router.get("/variants", response_model=VariantsResponse)
    def variants() -> VariantsResponse:
        order = ["review1_anchor", "phase2_a", "phase2_b", "phase2_c"]
        return VariantsResponse(
            default_variant=DEFAULT_VARIANT,
            fallback_variant="review1_anchor",
            variants=[VariantDescriptor(**_variant_descriptor(vid)) for vid in order],
        )

    @router.get("/network", response_model=NetworkResponse)
    def network(variant: str | None = Query(default=None)) -> NetworkResponse:
        """The recorded interaction graph, with no model prediction in it."""
        runtime, _, served, _, _ = _resolve_runtime(variant)
        if runtime.n_drugs == 0:
            raise HTTPException(status_code=503, detail="Catalogue not loaded.")
        group_of, groups = grouping_for(served)
        drugs = []
        for index, drug_id in enumerate(runtime.drug_ids):
            name, formula = label_of(runtime, index)
            partner_count = len(runtime.partners[index]) if runtime.partners else 0
            drugs.append(
                NetworkDrug(
                    drug_id=drug_id,
                    name=name,
                    formula=formula,
                    known_interaction_count=partner_count,
                    group=group_of[index],
                )
            )
        return NetworkResponse(
            drugs=drugs,
            interactions=runtime.recorded,
            groups=[
                NetworkGroup(hub_drug_id=runtime.drug_ids[hub], size=size) for hub, size in groups
            ],
        )

    @router.post("/interactions/predict", response_model=InteractionPredictResponse)
    def predict_pair(request: InteractionPredictRequest) -> InteractionPredictResponse:
        runtime, requested, served, fallback_applied, fallback_reason = _resolve_runtime(request.variant)

        a_id = request.drug_a.strip() if request.drug_a and request.drug_a.strip() else None
        b_id = request.drug_b.strip() if request.drug_b and request.drug_b.strip() else None
        a_smi = request.drug_a_smiles.strip() if request.drug_a_smiles and request.drug_a_smiles.strip() else None
        b_smi = request.drug_b_smiles.strip() if request.drug_b_smiles and request.drug_b_smiles.strip() else None

        if (a_id is None and a_smi is None) or (b_id is None and b_smi is None):
            raise HTTPException(status_code=400, detail="Provide two drugs by ID or SMILES.")

        unresolved: list[str] = []
        idx_a = runtime.id_to_idx.get(a_id.lower()) if a_id else None
        idx_b = runtime.id_to_idx.get(b_id.lower()) if b_id else None
        if a_id and idx_a is None and not a_smi:
            unresolved.append(a_id)
        if b_id and idx_b is None and not b_smi:
            unresolved.append(b_id)

        key_a = a_id or a_smi or ""
        key_b = b_id or b_smi or ""
        if unresolved:
            return InteractionPredictResponse(
                drug_a=key_a,
                drug_b=key_b,
                status="unknown_drug",
                unresolved_drug_ids=unresolved,
                requested_variant=requested,
                served_variant=served,
                variant_label=runtime.label,
                fallback_applied=fallback_applied,
                fallback_reason=fallback_reason,
            )

        if idx_a is not None and idx_b is not None and idx_a == idx_b:
            raise HTTPException(status_code=400, detail="Pick two different drugs.")
        if a_smi and b_smi and idx_a is None and idx_b is None:
            ca, cb = canonicalize_smiles(a_smi), canonicalize_smiles(b_smi)
            if ca and cb and ca == cb:
                raise HTTPException(status_code=400, detail="Pick two different molecules.")

        if runtime.decoder is None or runtime.embeddings is None:
            return InteractionPredictResponse(
                drug_a=key_a,
                drug_b=key_b,
                status="model_unavailable",
            )

        item_a = (
            RegimenItem(drug_id=a_id, label=request.drug_a_label)
            if idx_a is not None
            else RegimenItem(smiles=a_smi, label=request.drug_a_label or key_a)
        )
        item_b = (
            RegimenItem(drug_id=b_id, label=request.drug_b_label)
            if idx_b is not None
            else RegimenItem(smiles=b_smi, label=request.drug_b_label or key_b)
        )
        screened = predict_regimen(
            PredictRegimenRequest(drugs=[item_a, item_b], variant=request.variant, threshold=runtime.threshold),
            variant=request.variant,
        )
        return _shape_pair(screened["interactions"][0], runtime, screened, key_a, key_b)

    @router.post("/polypharmacy/analyze", response_model=PolypharmacyAnalyzeResponse)
    def analyze(request: PolypharmacyAnalyzeRequest) -> PolypharmacyAnalyzeResponse:
        runtime, requested, served, fallback_applied, fallback_reason = _resolve_runtime(request.variant)

        raw_entries: list[RegimenItem] = []
        raw_keys: list[str] = []
        if request.drugs:
            for i, entry in enumerate(request.drugs):
                did = entry.drug_id.strip() if entry.drug_id and entry.drug_id.strip() else None
                smi = entry.smiles.strip() if entry.smiles and entry.smiles.strip() else None
                if did is None and smi is None:
                    continue
                raw_entries.append(
                    RegimenItem(drug_id=did, smiles=smi, label=entry.label or did or f"Molecule {i + 1}")
                )
                raw_keys.append(did or smi or "")
        else:
            for did in request.drug_ids:
                cleaned = did.strip()
                if cleaned:
                    raw_entries.append(RegimenItem(drug_id=cleaned))
                    raw_keys.append(cleaned)

        seen_identities: set[str] = set()
        unique_entries: list[RegimenItem] = []
        unique_keys: list[str] = []
        for entry, key in zip(raw_entries, raw_keys):
            ident = _entry_identity(entry, runtime)
            if ident in seen_identities:
                continue
            seen_identities.add(ident)
            unique_entries.append(entry)
            unique_keys.append(key)

        if len(unique_entries) < 2:
            raise HTTPException(status_code=400, detail="Pick at least two different drugs.")

        # Validate unknown catalog IDs gracefully when a caller asks with unknown strings.
        unresolved = [
            key
            for entry, key in zip(unique_entries, unique_keys)
            if entry.drug_id is not None and entry.smiles is None and runtime.id_to_idx.get(entry.drug_id.lower()) is None
        ]
        if unresolved or runtime.decoder is None or runtime.embeddings is None:
            pair_placeholders = []
            for ka, kb in combinations(unique_keys, 2):
                missing = [k for k in (ka, kb) if k in unresolved]
                pair_placeholders.append(
                    InteractionPredictResponse(
                        drug_a=ka,
                        drug_b=kb,
                        status="unknown_drug" if missing else "model_unavailable",
                        unresolved_drug_ids=missing,
                    )
                )
            return PolypharmacyAnalyzeResponse(
                drug_ids=unique_keys,
                pairwise_results=pair_placeholders,
                n_pairs_evaluated=len(pair_placeholders),
                n_likely_interactions=0,
                summary_method="One or more drugs could not be scored.",
                requested_variant=requested,
                served_variant=served,
                variant_label=runtime.label,
                fallback_applied=fallback_applied,
                fallback_reason=fallback_reason,
            )

        screened = predict_regimen(
            PredictRegimenRequest(drugs=unique_entries, variant=request.variant, threshold=runtime.threshold),
            variant=request.variant,
        )
        slot_to_key = {i: unique_keys[i] for i in range(len(unique_keys))}
        pair_results = [
            _shape_pair(
                raw_pair,
                runtime,
                screened,
                slot_to_key[int(raw_pair["drug_a"]["slot"])],
                slot_to_key[int(raw_pair["drug_b"]["slot"])],
            )
            for raw_pair in screened["interactions"]
        ]
        flagged = sum(1 for r in pair_results if r.predicted_label == "likely_interaction")
        active_threshold = float(screened["threshold"])
        band_raw = screened.get("abstention_band") or {}
        summary_raw = screened.get("regimen_review_summary") or {}

        return PolypharmacyAnalyzeResponse(
            drug_ids=unique_keys,
            pairwise_results=pair_results,
            n_pairs_evaluated=len(pair_results),
            n_likely_interactions=flagged,
            summary_method=(
                f"Each of the {len(pair_results)} pairs among {len(unique_keys)} drugs was scored "
                f"separately at threshold {active_threshold:.2f}; {flagged} were flagged."
            ),
            requested_variant=screened.get("requested_variant"),
            served_variant=screened.get("served_variant"),
            variant_label=screened.get("variant_label"),
            fallback_applied=bool(screened.get("fallback_applied", False)),
            fallback_reason=screened.get("fallback_reason"),
            threshold=active_threshold,
            abstention_band=AbstentionBand(**band_raw) if band_raw else None,
            regimen_review_summary=RegimenReviewSummary(**summary_raw) if summary_raw else None,
            drugs=[_to_resolved_info(n) for n in screened.get("drugs", [])],
            warnings=_to_warnings(screened.get("warnings")),
            domain_shift_warnings=_to_warnings(screened.get("domain_shift_warnings")),
        )

    def _resolve_profile(
        drug_id: str | None, smiles: str | None, variant: str | None
    ) -> MoleculeProfileResponse:
        runtime, _, _, _, _ = _resolve_runtime(variant)
        idx = runtime.id_to_idx.get(drug_id.strip().lower()) if drug_id and drug_id.strip() else None

        if drug_id and idx is None and not (smiles and smiles.strip()):
            raise HTTPException(status_code=404, detail=f"Unknown drug_id: {drug_id!r}")

        if idx is not None:
            resolved_smiles = runtime.smiles_list[idx]
            name, _ = label_of(runtime, idx)
            prof = profile_smiles(resolved_smiles) if resolved_smiles else {"valid": False}
            return MoleculeProfileResponse(
                valid=bool(prof.get("valid", False)),
                drug_id=runtime.drug_ids[idx],
                name=name or runtime.drug_ids[idx],
                smiles=str(prof.get("canonical_smiles") or resolved_smiles),
                formula=prof.get("formula"),
                source="catalog",
                has_smiles=bool(runtime.has_smiles[idx]),
                structure_source=runtime.structure_source[idx],
                modality_badge="structure_available" if runtime.has_smiles[idx] else "missing_structure",
                is_cold_drug=idx in runtime.cold_set,
                known_interaction_count=len(runtime.partners[idx]) if runtime.partners else None,
                heavy_atoms=prof.get("heavy_atoms"),
                bonds=MoleculeBonds(**prof["bonds"]) if prof.get("bonds") else None,
                bond_summary=str(prof.get("bond_summary") or ""),
                functional_groups=list(prof.get("functional_groups") or []),
                brenk_pains_alerts=list(prof.get("brenk_pains_alerts") or []),
                descriptors=MoleculeDescriptors(**prof["descriptors"]) if prof.get("descriptors") else None,
                svg_2d=prof.get("svg_2d"),
                molblock_3d=prof.get("molblock_3d"),
            )

        clean_smiles = (smiles or "").strip()
        prof = profile_smiles(clean_smiles)
        if not prof.get("valid"):
            raise HTTPException(status_code=400, detail=f"Invalid SMILES string: {smiles!r}")
        return MoleculeProfileResponse(
            valid=True,
            drug_id=None,
            name="Unseen SMILES",
            smiles=str(prof["canonical_smiles"]),
            formula=prof.get("formula"),
            source="unseen_smiles_rdkit",
            has_smiles=True,
            structure_source="rdkit_unseen_smiles",
            modality_badge="structure_available",
            is_cold_drug=True,
            known_interaction_count=None,
            heavy_atoms=prof.get("heavy_atoms"),
            bonds=MoleculeBonds(**prof["bonds"]) if prof.get("bonds") else None,
            bond_summary=str(prof.get("bond_summary") or ""),
            functional_groups=list(prof.get("functional_groups") or []),
            brenk_pains_alerts=list(prof.get("brenk_pains_alerts") or []),
            descriptors=MoleculeDescriptors(**prof["descriptors"]) if prof.get("descriptors") else None,
            svg_2d=prof.get("svg_2d"),
            molblock_3d=prof.get("molblock_3d"),
        )

    @router.get("/molecules/profile", response_model=MoleculeProfileResponse)
    def molecule_profile(
        drug_id: str | None = Query(default=None),
        smiles: str | None = Query(default=None),
        variant: str | None = Query(default=None),
    ) -> MoleculeProfileResponse:
        if not drug_id and not smiles:
            raise HTTPException(status_code=400, detail="Provide 'drug_id' or 'smiles'.")
        return _resolve_profile(drug_id, smiles, variant)

    @router.post("/molecules/pair-compare", response_model=PairCompareResponse)
    def pair_compare(request: PairCompareRequest) -> PairCompareResponse:
        prof_a = _resolve_profile(request.drug_a, request.drug_a_smiles, request.variant)
        prof_b = _resolve_profile(request.drug_b, request.drug_b_smiles, request.variant)
        compared = compare_pair_structures(prof_a.smiles or None, prof_b.smiles or None)
        return PairCompareResponse(
            drug_a=prof_a,
            drug_b=prof_b,
            shared_r2_bits=int(compared["shared_r2_bits"]),
            tanimoto_similarity=compared["tanimoto_similarity"],
            highlight_atoms_a=list(compared["highlight_atoms_a"]),
            highlight_atoms_b=list(compared["highlight_atoms_b"]),
            svg_2d_a=compared["svg_2d_a"],
            svg_2d_b=compared["svg_2d_b"],
        )

    @router.get("/model/info", response_model=ModelInfoResponse)
    def model_info(variant: str | None = Query(default=None)) -> ModelInfoResponse:
        runtime, requested, served, fallback_applied, fallback_reason = _resolve_runtime(variant)
        available = runtime.decoder is not None
        return ModelInfoResponse(
            model_available=available,
            architecture=ARCHITECTURE if available else None,
            n_drugs_known=runtime.n_drugs,
            n_cold_drugs=len(runtime.cold_set),
            n_recorded_interactions=len(runtime.recorded),
            feature_dim=runtime.chem_dim if available else None,
            embedding_dim=runtime.drug_dim if available else None,
            threshold=runtime.threshold if available else None,
            capabilities=(
                [
                    "pairwise_interaction_prediction",
                    "regimen_pairwise_screening",
                    "unseen_smiles_scoring",
                    "exploratory_severity_estimate",
                    "shared_partner_evidence",
                    "abstention_manual_review_band",
                    "rdkit_2d_3d_chemistry_profiling",
                ]
                if available
                else []
            ),
            requested_variant=requested,
            served_variant=served,
            variant_label=runtime.label,
            fallback_applied=fallback_applied,
            fallback_reason=fallback_reason,
            use_missing_modality=bool(runtime.use_missing_modality),
            add_reverse_edges=bool(runtime.add_reverse_edges),
            calibration=dict(runtime.calibration),
            warnings=_to_warnings(runtime.warnings),
            domain_shift_warnings=_to_warnings(runtime.domain_shift_warnings),
            modality_coverage=_build_modality_coverage_payload(runtime),
        )

    def run_from(name: str, description: str, raw: dict[str, Any]) -> EvaluationRun | None:
        """Shape one evaluation report, tolerating the keys a report omits."""
        if not raw:
            return None
        slices = [
            SliceMetrics(
                name=slice_name,
                n=int(values.get("n", 0)),
                auc=values.get("auc"),
                auprc=values.get("auprc"),
                accuracy=values.get("acc_0.5"),
                f1=values.get("f1_0.5"),
            )
            for slice_name, values in sorted(raw.get("slices", raw.get("test_slices", {})).items())
        ]
        overall = raw.get("overall_test_cold")
        if overall is None:
            overall = {
                "n": sum(s.n for s in slices),
                "auc": raw.get("test_cold_auc"),
                "auprc": raw.get("test_cold_auprc"),
                "acc_0.5": raw.get("test_cold_acc_0.5"),
            }
        return EvaluationRun(
            name=name,
            description=description,
            split="cold_start_test",
            threshold=raw.get("val_selected_threshold") or raw.get("tuned_f1_threshold"),
            overall=SliceMetrics(
                name="overall",
                n=int(overall.get("n", 0)),
                auc=overall.get("auc"),
                auprc=overall.get("auprc"),
                accuracy=overall.get("acc_0.5"),
                f1=overall.get("f1_0.5"),
            ),
            slices=slices,
        )

    @router.get("/model/metrics", response_model=ModelMetricsResponse)
    def model_metrics(variant: str | None = Query(default=None)) -> ModelMetricsResponse:
        """Evaluation numbers recorded inside the served checkpoint."""
        runtime, requested, served, fallback_applied, fallback_reason = _resolve_runtime(variant)
        metrics = runtime.metrics
        if not metrics:
            return ModelMetricsResponse(
                model_available=runtime.decoder is not None,
                selected_threshold=runtime.threshold,
                requested_variant=requested,
                served_variant=served,
                variant_label=runtime.label,
                fallback_applied=fallback_applied,
                fallback_reason=fallback_reason,
            )

        served_run = run_from(
            "Loaded checkpoint",
            "The weights currently answering predictions, held out on unseen drugs.",
            metrics,
        )
        return ModelMetricsResponse(
            model_available=runtime.decoder is not None,
            epochs_run=metrics.get("epochs_run"),
            best_epoch=metrics.get("best_epoch"),
            selected_threshold=metrics.get("val_selected_threshold") or runtime.threshold,
            runs=[run for run in (served_run,) if run is not None],
            severity=SeverityMetrics(
                accuracy=metrics.get("test_severity_accuracy"),
                macro_f1=metrics.get("test_severity_macro_f1"),
            ),
            notes=(
                "Cold-start evaluation: 1_cold pairs hold one drug the model never saw "
                "in training, 2_cold pairs hold two. Severity is exploratory and is not "
                "a clinical grading."
            ),
            requested_variant=requested,
            served_variant=served,
            variant_label=runtime.label,
            fallback_applied=fallback_applied,
            fallback_reason=fallback_reason,
        )

    @router.get("/model/benchmarks", response_model=BenchmarksResponse)
    def model_benchmarks() -> BenchmarksResponse:
        """Expose Review 1 and Phase 2 experiment summaries committed under results/."""
        runtime = _get_or_load_runtime(DEFAULT_VARIANT)
        rev_abl = _read_json(ROOT / "results" / "sir_review_suite" / "model_ablation_comparison.json") or {}
        review1_rows = [
            AblationRow(
                model=str(r["model"]),
                split=str(r["split"]),
                n=int(r["n"]),
                auroc=float(r["auroc"]),
                auprc=float(r["auprc"]),
                acc_0_5=r.get("acc_0.5"),
                f1_0_5=r.get("f1_0.5"),
                acc_at_threshold=r.get("acc_at_threshold"),
                f1_at_threshold=r.get("f1_at_threshold"),
                brier=r.get("brier"),
            )
            for r in rev_abl.get("rows", [])
        ]

        p2_abl = _read_json(ROOT / "results" / "phase2" / "ablation_results.json") or {}
        phase2_list: list[Phase2VariantBenchmark] = []
        for vid, vdef in PHASE2_VARIANTS.items():
            short = str(vdef["short"])
            raw_v = (p2_abl.get("variants") or {}).get(short)
            if not raw_v:
                continue
            cfg = raw_v.get("config") or {}
            train_meta = cfg.get("training") or {}
            split_rows: list[Phase2SplitMetrics] = []
            metrics_map = raw_v.get("metrics") or {}
            for split_name in ("biosnap_cold_test", "biosnap_warm_test", "drugbank_heldout_test"):
                sv = metrics_map.get(split_name)
                if not sv:
                    continue
                mt = sv.get("metrics_at_val_tuned_threshold") or {}
                m36 = sv.get("metrics_at_0.36") or {}
                split_rows.append(
                    Phase2SplitMetrics(
                        split=split_name,
                        n=int(sv.get("n", mt.get("n", 0))),
                        auroc=mt.get("auroc"),
                        auprc=mt.get("auprc"),
                        f1_val_tuned=mt.get("f1"),
                        accuracy_val_tuned=mt.get("accuracy"),
                        f1_at_0_36=m36.get("f1"),
                        brier_val_tuned=mt.get("brier"),
                    )
                )
            phase2_list.append(
                Phase2VariantBenchmark(
                    id=vid,
                    short_variant=short,
                    variant_full=str(raw_v.get("variant_full") or vdef["variant_full"]),
                    label=str(vdef["label"]),
                    n_drugs=int(cfg.get("n_drugs", vdef["n_drugs"])),
                    n_relations=int(cfg.get("n_relations", 3)),
                    use_missing_modality=bool(cfg.get("use_missing_modality", False)),
                    add_reverse_edges=bool(cfg.get("add_reverse_edges", True)),
                    best_epoch=raw_v.get("best_epoch"),
                    epochs_run=train_meta.get("epochs_run"),
                    val_tuned_threshold=raw_v.get("best_val_threshold"),
                    device=train_meta.get("cuda_device_name") or train_meta.get("device"),
                    splits=split_rows,
                )
            )

        sota_raw = _read_json(ROOT / "results" / "sir_review_suite" / "sota_comparison.json") or {}
        sota_rows = [
            SotaRow(
                method=str(r.get("method", "")),
                dataset=str(r.get("dataset", "")),
                core_representation=str(r.get("core_representation", "")),
                task=str(r.get("task", "")),
                key_metrics=str(r.get("key_metrics", "")),
                limitation_contrast=str(r.get("limitation_contrast", "")),
            )
            for r in sota_raw.get("rows", [])
        ]

        manifest_root = _read_json(ROOT / "data_manifest.json") or {}
        ds_counts = manifest_root.get("dataset_counts") or {}
        kg_counts = ds_counts.get("kg") or {}
        manifest = _read_json(ROOT / "results" / "phase2" / "data_manifest_v2.json") or {}
        cleanup_raw = manifest.get("cleanup") or {}
        verification = manifest.get("verification") or {}
        dataset_cleanup = {
            "unified_drugs": ds_counts.get("unified_drugs"),
            "unified_drugs_with_smiles": ds_counts.get("unified_drugs_with_smiles"),
            "unified_drugs_missing_smiles": ds_counts.get("unified_drugs_missing_smiles"),
            "drug_membership_counts": ds_counts.get("drug_membership_counts") or {},
            "kg_nodes": kg_counts.get("num_nodes"),
            "kg_edges": kg_counts.get("total_edges"),
            "kg_relations": kg_counts.get("num_relations"),
            "edges_before": cleanup_raw.get("edges_unified_before"),
            "edges_after": cleanup_raw.get("edges_unified_after"),
            "self_loops_removed": cleanup_raw.get("n_unified_self_loops_removed"),
            "zero_leakage_verified": len(manifest.get("warnings") or []) == 0,
            "protocols": list((verification.get("protocols") or {}).keys()),
        }

        blind_raw = _read_json(ROOT / "results" / "phase2" / "blind_enriched_results.json") or {}
        kg_cov = _read_json(ROOT / "results" / "phase2" / "kg_enrichment_coverage.json") or {}
        base_ov = blind_raw.get("baseline_npz_overall") or {}
        enr_ov = blind_raw.get("enriched_overall") or {}
        deltas = (blind_raw.get("deltas_enriched_vs_baseline_npz") or {}).get("overall") or {}
        cross_db_enrichment = {
            "n_external_pairs": blind_raw.get("n_pairs"),
            "unseen_external_drugs": kg_cov.get("unseen_external_drugs"),
            "unseen_drugs_enriched": kg_cov.get("unseen_drugs_enriched"),
            "drug_coverage_rate": kg_cov.get("drug_coverage_rate"),
            "n_edge_rows": kg_cov.get("n_edge_rows"),
            "n_unique_proteins": kg_cov.get("n_unique_proteins"),
            "baseline_auroc": base_ov.get("auroc"),
            "baseline_auprc": base_ov.get("auprc"),
            "enriched_auroc": enr_ov.get("auroc"),
            "enriched_auprc": enr_ov.get("auprc"),
            "delta_auroc": deltas.get("auroc"),
            "delta_auprc": deltas.get("auprc"),
        }

        return BenchmarksResponse(
            review1_ablations=review1_rows,
            phase2_ablations=phase2_list,
            sota_comparison=sota_rows,
            dataset_cleanup=dataset_cleanup,
            cross_db_enrichment=cross_db_enrichment,
            modality_coverage=_build_modality_coverage_payload(runtime),
        )

    return router
