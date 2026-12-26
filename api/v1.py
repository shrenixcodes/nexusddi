"""Routes that back the web workspace, layered over the regimen screening service.

The screening endpoints in api.main speak the model's own language: catalogue
indices, SMILES and a regimen of two or more drugs. The workspace asks slightly
different questions -- what the recorded interaction graph looks like, whether one
named pair is on record, how the loaded checkpoint scored -- so this router answers
those in the shapes the interface consumes, and reuses the screening path itself
for every number the model produces.

Nothing here scores a pair on its own: predictions all come back from
api.main.predict_regimen, so the workspace and the regimen screen can never
disagree about the same pair.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from typing import Any

import networkx as nx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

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
EVIDENCE_PARTNER_LIMIT = 5
GROUPING_SEED = 42
MIN_GROUP_SIZE = 3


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


class EvidenceItem(BaseModel):
    type: str
    detail: str


class SeverityEstimate(BaseModel):
    predicted_class: int
    label: str
    probabilities: list[float]
    exploratory: bool = True


class InteractionPredictRequest(BaseModel):
    drug_a: str
    drug_b: str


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


class PolypharmacyAnalyzeRequest(BaseModel):
    drug_ids: list[str] = Field(..., min_length=2)


class PolypharmacyAnalyzeResponse(BaseModel):
    drug_ids: list[str]
    pairwise_results: list[InteractionPredictResponse]
    n_pairs_evaluated: int
    n_likely_interactions: int
    summary_method: str
    higher_order_warning: str = HIGHER_ORDER_WARNING
    disclaimer: str = RESEARCH_NOTICE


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


def build_router() -> APIRouter:
    """Build the workspace router.

    The screening service is imported here rather than at module scope: api.main
    registers this router as its last step, so by the time this runs the module is
    fully defined, and importing this module first stays safe.
    """
    from api.main import SEV_LABELS, STATE, PredictRegimenRequest, predict_regimen

    router = APIRouter()

    def label_of(index: int) -> tuple[str | None, str | None]:
        record = STATE.names.get(STATE.drug_ids[index], {})
        return record.get("name"), record.get("formula")

    @lru_cache(maxsize=1)
    def grouping() -> tuple[list[int | None], list[tuple[int, int]]]:
        """Louvain communities over recorded interactions only.

        A group says which drugs mostly interact with each other in the source
        data, not which pharmacological class they belong to, so each one is
        named after its best-connected member instead of an invented label.
        """
        graph = nx.Graph()
        graph.add_nodes_from(range(STATE.n_drugs))
        graph.add_edges_from(STATE.recorded)

        found = []
        for members in nx.community.louvain_communities(graph, seed=GROUPING_SEED):
            if len(members) < MIN_GROUP_SIZE:
                continue
            inside = graph.subgraph(members)
            hub = min(members, key=lambda i: (-inside.degree(i), i))
            found.append((hub, members))
        found.sort(key=lambda group: (-len(group[1]), group[0]))

        group_of: list[int | None] = [None] * STATE.n_drugs
        for position, (_, members) in enumerate(found):
            for member in members:
                group_of[member] = position
        return group_of, [(hub, len(members)) for hub, members in found]

    def resolve(drug_id: str) -> int | None:
        return STATE.id_to_idx.get(str(drug_id).strip().lower())

    def shared_partner_evidence(a: int, b: int) -> list[EvidenceItem]:
        shared = (STATE.partners[a] - {b}) & (STATE.partners[b] - {a})
        ranked = sorted(shared, key=lambda i: (-len(STATE.partners[i]), i))
        items = []
        for partner in ranked[:EVIDENCE_PARTNER_LIMIT]:
            name = label_of(partner)[0] or STATE.drug_ids[partner]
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

    def score_pair(drug_a: str, drug_b: str) -> InteractionPredictResponse:
        index_a, index_b = resolve(drug_a), resolve(drug_b)
        unresolved = [
            given for given, found in ((drug_a, index_a), (drug_b, index_b)) if found is None
        ]
        if unresolved:
            return InteractionPredictResponse(
                drug_a=drug_a, drug_b=drug_b, status="unknown_drug", unresolved_drug_ids=unresolved
            )
        if index_a == index_b:
            raise HTTPException(status_code=400, detail="Pick two different drugs.")
        if STATE.decoder is None or STATE.embeddings is None:
            return InteractionPredictResponse(
                drug_a=drug_a, drug_b=drug_b, status="model_unavailable"
            )

        screened = predict_regimen(
            PredictRegimenRequest(
                drugs=[{"drug_id": drug_a}, {"drug_id": drug_b}], threshold=STATE.threshold
            )
        )
        pair = screened["interactions"][0]
        low, high = min(index_a, index_b), max(index_a, index_b)
        severity = pair["severity"]

        return InteractionPredictResponse(
            drug_a=drug_a,
            drug_b=drug_b,
            status="ok",
            # The label is the model's verdict alone. A pair can sit below the
            # threshold and still be on record, which `recorded` reports separately.
            predicted_label="likely_interaction" if pair["alert"] else "below_threshold",
            risk_score=pair["probability"],
            threshold=STATE.threshold,
            tanimoto_similarity=pair["tanimoto_similarity"],
            recorded=index_b in STATE.partners[index_a],
            recorded_side_effect_count=STATE.effect_count.get((low, high)),
            severity=SeverityEstimate(
                predicted_class=severity["predicted_class"],
                label=SEV_LABELS[severity["predicted_class"]],
                probabilities=severity["probabilities"],
            ),
            evidence=shared_partner_evidence(index_a, index_b),
        )

    @router.get("/network", response_model=NetworkResponse)
    def network() -> NetworkResponse:
        """The whole recorded interaction graph, with no model prediction in it."""
        if STATE.n_drugs == 0:
            raise HTTPException(status_code=503, detail="Catalogue not loaded.")
        group_of, groups = grouping()
        drugs = []
        for index, drug_id in enumerate(STATE.drug_ids):
            name, formula = label_of(index)
            drugs.append(
                NetworkDrug(
                    drug_id=drug_id,
                    name=name,
                    formula=formula,
                    known_interaction_count=len(STATE.partners[index]),
                    group=group_of[index],
                )
            )
        return NetworkResponse(
            drugs=drugs,
            interactions=STATE.recorded,
            groups=[
                NetworkGroup(hub_drug_id=STATE.drug_ids[hub], size=size) for hub, size in groups
            ],
        )

    @router.post("/interactions/predict", response_model=InteractionPredictResponse)
    def predict_pair(request: InteractionPredictRequest) -> InteractionPredictResponse:
        return score_pair(request.drug_a, request.drug_b)

    @router.post("/polypharmacy/analyze", response_model=PolypharmacyAnalyzeResponse)
    def analyze(request: PolypharmacyAnalyzeRequest) -> PolypharmacyAnalyzeResponse:
        unique = list(dict.fromkeys(request.drug_ids))
        if len(unique) < 2:
            raise HTTPException(status_code=400, detail="Pick at least two different drugs.")
        results = [score_pair(a, b) for a, b in combinations(unique, 2)]
        flagged = sum(1 for r in results if r.predicted_label == "likely_interaction")
        return PolypharmacyAnalyzeResponse(
            drug_ids=unique,
            pairwise_results=results,
            n_pairs_evaluated=len(results),
            n_likely_interactions=flagged,
            summary_method=(
                f"Each of the {len(results)} pairs among {len(unique)} drugs was scored "
                f"separately at threshold {STATE.threshold}; {flagged} were flagged."
            ),
        )

    @router.get("/model/info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        available = STATE.decoder is not None
        return ModelInfoResponse(
            model_available=available,
            architecture=ARCHITECTURE if available else None,
            n_drugs_known=STATE.n_drugs,
            n_cold_drugs=len(STATE.cold_set),
            n_recorded_interactions=len(STATE.recorded),
            feature_dim=STATE.chem_dim if available else None,
            embedding_dim=STATE.drug_dim if available else None,
            threshold=STATE.threshold if available else None,
            capabilities=(
                [
                    "pairwise_interaction_prediction",
                    "regimen_pairwise_screening",
                    "unseen_smiles_scoring",
                    "exploratory_severity_estimate",
                    "shared_partner_evidence",
                ]
                if available
                else []
            ),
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
    def model_metrics() -> ModelMetricsResponse:
        """Evaluation numbers as recorded inside the checkpoint that is loaded.

        Reading them from the weights themselves keeps the reported scores and the
        served model in step, even when a report file on disk came from an earlier
        training run.
        """
        metrics = STATE.metrics
        if not metrics:
            return ModelMetricsResponse(model_available=STATE.decoder is not None)

        served = run_from(
            "Loaded checkpoint",
            "The weights currently answering predictions, held out on unseen drugs.",
            metrics,
        )
        return ModelMetricsResponse(
            model_available=STATE.decoder is not None,
            epochs_run=metrics.get("epochs_run"),
            best_epoch=metrics.get("best_epoch"),
            selected_threshold=metrics.get("val_selected_threshold"),
            runs=[run for run in (served,) if run is not None],
            severity=SeverityMetrics(
                accuracy=metrics.get("test_severity_accuracy"),
                macro_f1=metrics.get("test_severity_macro_f1"),
            ),
            notes=(
                "Cold-start evaluation: 1_cold pairs hold one drug the model never saw "
                "in training, 2_cold pairs hold two. Severity is exploratory and is not "
                "a clinical grading."
            ),
        )

    return router
