"""Clinical-grade Streamlit dashboard for NEXUSDDI multi-drug regimen screening."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, rdFingerprintGenerator
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "results" / "ablation.json"
DEFAULT_API_URL = "http://127.0.0.1:8000"

PRESETS: dict[str, list[dict[str, Any]]] = {
    "3-Drug Regimen (Drug 1 · 2 · 3)": [
        {"drug_id": 0, "label": "Catalog Drug 0"},
        {"drug_id": 1, "label": "Catalog Drug 1"},
        {"smiles": "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "label": "Ibuprofen"},
    ],
    "2-Drug: Catalog #0 + Aspirin": [
        {"drug_id": 0, "label": "Catalog Drug 0 (cid000000085)"},
        {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "label": "Aspirin"},
    ],
    "2-Drug Cold: Aspirin + Acetaminophen": [
        {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "label": "Aspirin"},
        {"smiles": "CC(=O)Nc1ccc(O)cc1", "label": "Acetaminophen"},
    ],
}

FUNCTIONAL_GROUP_PATTERNS: list[tuple[str, str]] = [
    ("Carboxylic acid (-COOH)", "[CX3](=O)[OX2H1]"),
    ("Ester (C(=O)O)", "[CX3](=O)[OX2H0][#6]"),
    ("Amide (C(=O)N)", "[CX3](=O)[NX3]"),
    ("Phenol (-OH)", "[OX2H1][c]"),
    ("Alcohol (-OH)", "[OX2H1][CX4]"),
    ("Primary/sec. amine", "[NX3;H2,H1;!$(NC=O)]"),
    ("Tertiary amine", "[NX3;H0;!$(NC=O);!$([N+])]"),
    ("Quaternary ammonium (N+)", "[NX4+]"),
    ("Sulfonamide (-SO2N-)", "[SX4](=O)(=O)[NX3]"),
    ("Aromatic ring", "a"),
    ("Halogen (F/Cl/Br/I)", "[F,Cl,Br,I]"),
]

# Small static offline reference dictionary for general educational side-effect cues.
# These are structural/class heuristics only — not verified BioSNAP/DrugBank pair labels.
SIDE_EFFECT_REFERENCE_BY_GROUP: dict[str, list[str]] = {
    "Carboxylic acid (-COOH)": [
        "Stomach irritation, heartburn, or GI bleeding cues are more likely with acidic/NSAID-like medicines.",
        "Watch for unusual bruising or black/tarry stools, which can be a bleeding signal.",
    ],
    "Ester (C(=O)O)": [
        "Possible GI upset or sensitivity reactions; ester-containing medicines include aspirin-like and prodrug structures.",
    ],
    "Amide (C(=O)N)": [
        "Possible GI upset or liver-enzyme changes depending on the specific medicine; monitor as clinically appropriate.",
    ],
    "Phenol (-OH)": [
        "Possible GI irritation or skin sensitivity reactions depending on the specific medicine.",
    ],
    "Alcohol (-OH)": [
        "May contribute to drowsiness or GI irritation depending on the medicine class.",
    ],
    "Primary/sec. amine": [
        "Possible dizziness, sedation, or blood-pressure effects depending on the medicine class.",
    ],
    "Tertiary amine": [
        "Possible drowsiness, dizziness, or anticholinergic-like effects (dry mouth, constipation) depending on the medicine class.",
    ],
    "Quaternary ammonium (N+)": [
        "Possible GI or neuromuscular effects depending on the specific compound.",
    ],
    "Sulfonamide (-SO2N-)": [
        "Possible rash or hypersensitivity reactions; a new rash should prompt medical advice.",
    ],
    "Halogen (F/Cl/Br/I)": [
        "Class-dependent liver-enzyme or heart-rhythm monitoring may apply; check the specific medicine's label.",
    ],
}

DRUG_CLASS_SIDE_EFFECT_CUES: list[tuple[tuple[str, ...], str, list[str]]] = [
    (
        (
            "aspirin",
            "ibuprofen",
            "naproxen",
            "diclofenac",
            "ketoprofen",
            "indomethacin",
            "celecoxib",
            "meloxicam",
            "nsaid",
        ),
        "NSAID-like drug-class cue",
        [
            "Stomach irritation, heartburn, or GI bleeding risk — especially when combined with another NSAID/acidic medicine or an anticoagulant.",
            "Kidney-function or blood-pressure changes with regular use; watch for swelling or reduced urine output.",
        ],
    ),
    (
        ("acetaminophen", "paracetamol"),
        "Acetaminophen drug-class cue",
        [
            "Liver-stress cue — stay within labeled daily limits and avoid duplicate acetaminophen in combination products.",
        ],
    ),
    (
        (
            "benzodiazep",
            "diazepam",
            "lorazepam",
            "alprazolam",
            "clonazepam",
            "zolpidem",
            "opioid",
            "morphine",
            "oxycodone",
            "tramadol",
            "diphenhydramine",
            "sedative",
            "sleep",
        ),
        "CNS/sedation drug-class cue",
        [
            "Drowsiness, dizziness, or slowed reaction time — avoid driving or alcohol until effects are known.",
            "Additive sedation or slowed breathing risk when combined with other sedating medicines.",
        ],
    ),
    (
        (
            "warfarin",
            "apixaban",
            "rivaroxaban",
            "dabigatran",
            "heparin",
            "clopidogrel",
            "anticoagulant",
            "antiplatelet",
        ),
        "Anticoagulant/antiplatelet drug-class cue",
        [
            "Bleeding or bruising cues — watch for black stools, nosebleeds, or unusual bruising, and monitor as prescribed.",
        ],
    ),
    (
        ("metformin",),
        "Metformin drug-class cue",
        [
            "GI upset (nausea, diarrhea) is common; kidney function and vitamin B12 are checked periodically.",
        ],
    ),
    (
        ("statin", "atorvastatin", "simvastatin", "rosuvastatin", "pravastatin"),
        "Statin drug-class cue",
        [
            "Muscle aches or weakness cues — report severe muscle pain or dark urine promptly.",
        ],
    ),
    (
        (
            "sertraline",
            "fluoxetine",
            "paroxetine",
            "citalopram",
            "escitalopram",
            "venlafaxine",
            "duloxetine",
            "ssri",
        ),
        "Serotonergic drug-class cue",
        [
            "Serotonin-excess cues (agitation, tremor, fast heartbeat, fever) if combined with other serotonergic medicines.",
        ],
    ),
]


def collect_side_effect_cues(
    name_a: str,
    name_b: str,
    shared_groups: list[str],
) -> list[tuple[str, str]]:
    """Return general-reference (cue, source) pairs from shared functional groups and class names."""
    cues: list[tuple[str, str]] = []
    seen: set[str] = set()

    for group in shared_groups:
        for cue in SIDE_EFFECT_REFERENCE_BY_GROUP.get(group, []):
            if cue not in seen:
                cues.append((cue, f"shared functional group: {group}"))
                seen.add(cue)

    combined_names = f"{name_a} {name_b}".lower()
    for keywords, class_label, class_cues in DRUG_CLASS_SIDE_EFFECT_CUES:
        if any(keyword in combined_names for keyword in keywords):
            for cue in class_cues:
                if cue not in seen:
                    cues.append((cue, class_label))
                    seen.add(cue)

    return cues


def _probability_band(prob: float, threshold: float) -> str:
    if prob >= threshold:
        if prob >= 0.75:
            return "well above"
        if prob >= 0.5:
            return "clearly above"
        return "just above"
    if prob >= max(threshold - 0.10, 0.0):
        return "slightly below"
    if prob >= 0.2:
        return "moderately below"
    return "well below"


def describe_tanimoto_similarity(value: float) -> str:
    if value >= 0.7:
        return "very similar structures sharing most fingerprint motifs"
    if value >= 0.4:
        return "moderately similar structures sharing a notable set of motifs"
    if value >= 0.15:
        return "mildly similar structures sharing a modest set of motifs"
    return "structurally dissimilar by this fingerprint, sharing few or no detected motifs"


def build_plain_english_summary_html(
    prob: float,
    threshold_used: float,
    is_alert: bool,
    tanimoto: float,
    severity: dict[str, Any],
) -> str:
    """Translate model numbers into plain-language explanation for a single interaction pair."""
    band = _probability_band(prob, threshold_used)
    if is_alert:
        alert_sentence = (
            f"<strong>Alert status:</strong> Flagged — the score is at or above the {threshold_used:.2f} cutoff, "
            "so this pair is marked for clinician review."
        )
    else:
        alert_sentence = (
            f"<strong>Alert status:</strong> Not flagged — the score is below the {threshold_used:.2f} cutoff, "
            "so this pair is not marked as an alert."
        )

    tanimoto_sentence = (
        f"<strong>Chemical similarity (Tanimoto):</strong> {tanimoto:.2f} out of 1.00 "
        "(0 = no shared chemical fingerprints, 1 = identical), meaning these two molecules are "
        f"{describe_tanimoto_similarity(tanimoto)}. Shared structure can reflect similar chemical motifs, "
        "but it does not by itself prove the same biological effect."
    )

    sev_label = str(severity.get("label", "Exploratory"))
    sev_probs = severity.get("probabilities", [])
    if isinstance(sev_probs, list) and len(sev_probs) == 3:
        try:
            sev_dist = (
                f" Probabilities by tier: Low/Mild {float(sev_probs[0]):.2f}, "
                f"Moderate {float(sev_probs[1]):.2f}, Severe {float(sev_probs[2]):.2f}."
            )
        except (TypeError, ValueError):
            sev_dist = ""
    else:
        sev_dist = ""

    severity_sentence = (
        f"<strong>Severity estimate ({html.escape(sev_label)}):</strong> This 3-tier severity head is "
        "<strong>exploratory and non-clinical (~0.32 accuracy)</strong> — treat the tier as a rough research hint only, "
        f"not a validated risk grade or diagnosis.{sev_dist}"
    )

    return f"""
    <div class="explain-card plain-english-card">
      <div class="explain-card-title">Plain-English Summary — What Happens in Everyday Terms</div>
      <ul class="plain-list">
        <li><strong>Risk score:</strong> {prob:.2f} out of 1.00 — {band} the screening cutoff of {threshold_used:.2f}. In everyday terms, higher numbers mean the model sees a stronger interaction signal; this is a screening score, not a diagnosis.</li>
        <li>{alert_sentence}</li>
        <li>{tanimoto_sentence}</li>
        <li>{severity_sentence}</li>
      </ul>
    </div>
    """


def build_mechanism_explanation_html(
    slot_a: int,
    name_a: str,
    slot_b: int,
    name_b: str,
    prof_a: dict[str, Any],
    prof_b: dict[str, Any],
    ctx_a: dict[str, Any],
    ctx_b: dict[str, Any],
    shared_groups: list[str],
    expl: dict[str, Any],
) -> str:
    """Explain possible interaction routes from verified fields, RDKit groups, and gate weights."""
    groups_a = prof_a.get("groups", []) or []
    groups_b = prof_b.get("groups", []) or []
    only_a = sorted(set(groups_a) - set(groups_b))
    only_b = sorted(set(groups_b) - set(groups_a))

    if shared_groups:
        fg_sentence = (
            f"Both molecules match the same RDKit functional-group patterns: {html.escape(', '.join(shared_groups))}. "
            f"Drug {slot_a} only: {html.escape(', '.join(only_a) if only_a else 'none of the other listed patterns')}; "
            f"Drug {slot_b} only: {html.escape(', '.join(only_b) if only_b else 'none of the other listed patterns')}. "
            "These are structural rule matches describing local chemistry — not proof of a shared enzyme, receptor, or pathway."
        )
    else:
        fg_sentence = (
            "No overlapping functional groups from the dashboard's RDKit pattern list were detected. "
            f"Drug {slot_a} matched: {html.escape(', '.join(groups_a) if groups_a else 'none')}; "
            f"Drug {slot_b} matched: {html.escape(', '.join(groups_b) if groups_b else 'none')}. "
            "Functional groups describe local chemistry only and do not establish a biological mechanism."
        )

    targets_a = ctx_a.get("known_targets", [])
    targets_b = ctx_b.get("known_targets", [])
    shared_targets = sorted(set(targets_a) & set(targets_b))
    if shared_targets:
        kg_sentence = (
            "Verified shared KG/target/enzyme field(s) present in the payload or catalog: "
            f"{html.escape(', '.join(shared_targets))}."
        )
    else:
        per_drug_bits: list[str] = []
        for slot, name, ctx, targets in (
            (slot_a, name_a, ctx_a, targets_a),
            (slot_b, name_b, ctx_b, targets_b),
        ):
            if targets:
                per_drug_bits.append(
                    f"Drug {slot} ({html.escape(name)}) lists: {html.escape(', '.join(targets))}"
                )
            elif ctx.get("is_cold"):
                per_drug_bits.append(
                    f"Drug {slot} ({html.escape(name)}) is a cold/SMILES molecule, so no pre-indexed KG "
                    "target/enzyme neighborhood is exposed in this prototype"
                )
            else:
                per_drug_bits.append(
                    f"Drug {slot} ({html.escape(name)}) is a catalog entry, but the current payload/catalog exposes "
                    "no KG target/enzyme fields for it"
                )
        kg_sentence = "No shared KG/target/enzyme fields are exposed for this pair. " + "; ".join(per_drug_bits) + "."

    top_dims = expl.get("top_embedding_dims", [])
    if isinstance(top_dims, list) and top_dims:
        dim_parts: list[str] = []
        for item in top_dims:
            if not isinstance(item, dict):
                continue
            dim = item.get("dim", "?")
            weight = item.get("gate_weight", item.get("weight", 0.0))
            try:
                weight_txt = f"{float(weight):.4f}"
            except (TypeError, ValueError):
                weight_txt = str(weight)
            dim_parts.append(f"dim {dim} (weight {weight_txt})")
        dims_txt = ", ".join(dim_parts[:8]) if dim_parts else "none returned"
        mean_gate = expl.get("mean_gate_activation")
        mean_txt = ""
        try:
            if mean_gate is not None:
                mean_txt = (
                    f" Average gate activation across the model's latent dimensions was {float(mean_gate):.4f}, "
                    "so the weights above show where the decoder focused most rather than a single on/off switch."
                )
        except (TypeError, ValueError):
            mean_txt = ""
        gate_sentence = (
            f"The model's <code>explain_gate</code> gave the largest weights to these internal latent dimensions: "
            f"{html.escape(dims_txt)}. Think of them as internal 'attention dials' the pair decoder turned up when "
            "comparing these two drugs — they are learned numerical features, not named proteins, enzymes, or pathways."
            f"{mean_txt}"
        )
    else:
        gate_sentence = (
            "No <code>explain_gate</code> top latent dimensions were returned for this pair, so the model's internal "
            "feature weighting cannot be described beyond the overall score."
        )

    return f"""
    <div class="explain-card">
      <div class="explain-card-title">How This Interaction Can Happen</div>
      <ul class="plain-list">
        <li><strong>Verified KG / target / enzyme fields:</strong> {kg_sentence}</li>
        <li><strong>RDKit functional-group overlap:</strong> {fg_sentence}</li>
        <li><strong>Model latent-feature weighting:</strong> {gate_sentence}</li>
      </ul>
    </div>
    """


def build_side_effects_html(
    name_a: str,
    name_b: str,
    shared_groups: list[str],
) -> str:
    """Render a guardrailed general-reference side-effect block for a single pair."""
    cues = collect_side_effect_cues(name_a, name_b, shared_groups)
    if cues:
        items_html = "".join(
            f"<li>{html.escape(cue)} "
            f'<span class="cue-source">(matched from: {html.escape(source)})</span></li>'
            for cue, source in cues
        )
    else:
        items_html = (
            "<li>No specific side-effect cues matched this pair in the small offline dictionary. "
            "Continue routine clinical monitoring and check standard references.</li>"
        )

    return f"""
    <div class="explain-card side-effects-card">
      <div class="explain-card-title">Possible Side Effects to Watch For (General Reference Only)</div>
      <ul class="plain-list">{items_html}</ul>
      <div class="side-effects-guardrail">
        These are general educational notes from a small offline dictionary keyed by structural/class heuristics —
        <strong>not verified BioSNAP/DrugBank pair labels, not a model prediction, and not patient-specific medical advice</strong>.
        Always confirm with a pharmacist or current prescribing information.
      </div>
    </div>
    """


def build_regimen_side_effect_checklist(
    alerts: list[dict[str, Any]],
) -> list[str]:
    """Build compact HTML bullet strings for the active regimen's flagged pairs only."""
    items: list[str] = []
    for row in alerts:
        da = row.get("drug_a", {}) or {}
        db = row.get("drug_b", {}) or {}
        slot_a = int(da.get("slot", 0)) + 1
        slot_b = int(db.get("slot", 0)) + 1
        name_a = str(da.get("name") or f"Drug {slot_a}")
        name_b = str(db.get("name") or f"Drug {slot_b}")
        prof_a = profile_molecule_chemistry(da.get("smiles"))
        prof_b = profile_molecule_chemistry(db.get("smiles"))
        shared_groups = sorted(set(prof_a.get("groups", [])) & set(prof_b.get("groups", [])))
        cues = collect_side_effect_cues(name_a, name_b, shared_groups)
        pair_label = html.escape(f"Drug {slot_a} ({name_a}) + Drug {slot_b} ({name_b})")
        if cues:
            cue_html = "; ".join(
                f"{html.escape(cue)} "
                f'<span class="cue-source">[source: {html.escape(source)}]</span>'
                for cue, source in cues[:2]
            )
            items.append(f"<strong>{pair_label}</strong> — {cue_html}")
        else:
            items.append(
                f"<strong>{pair_label}</strong> — no specific cue matched in the offline dictionary; "
                "continue routine monitoring and check standard references."
            )
    return items


def inject_clinical_theme() -> None:
    """Inject high-contrast light-mode clinical SaaS styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: system-ui, -apple-system, "Segoe UI", "IBM Plex Sans", sans-serif;
            font-size: 15px;
            line-height: 1.55;
            color: #0F172A !important;
        }

        /* Force the sans-serif stack over Streamlit's emotion-class & markdown font rules,
           while preserving Material icon fonts and monospace code/model identifiers. */
        .stApp,
        .stApp *:not(code):not(pre):not(kbd):not(samp):not(.drug-slot-meta):not([data-testid="stIconMaterial"]):not([class*="material-symbols"]):not(.material-icons),
        section[data-testid="stSidebar"] *:not(code):not(pre):not(kbd):not(samp):not(.drug-slot-meta):not([data-testid="stIconMaterial"]):not([class*="material-symbols"]):not(.material-icons),
        [data-testid="stMarkdownContainer"],
        [data-testid="stWidgetLabel"],
        [data-testid="stTab"] {
            font-family: system-ui, -apple-system, "Segoe UI", "IBM Plex Sans", sans-serif !important;
        }

        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            font-size: 15px;
            line-height: 1.55;
            background-color: #F4F7FB !important;
            color: #0F172A !important;
        }
        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stWidgetLabel"],
        label, button, input, textarea, select {
            line-height: 1.55;
        }

        code {
            font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
            background-color: #EFF6FF !important;
            color: #1D4ED8 !important;
            border: 1px solid #BFDBFE !important;
            border-radius: 6px !important;
            padding: 0.08rem 0.35rem !important;
        }
        .stMarkdown code,
        [data-testid="stMarkdownContainer"] code,
        [data-testid="stWidgetLabel"] code {
            font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
            background-color: #EFF6FF !important;
            color: #1D4ED8 !important;
            border: 1px solid #BFDBFE !important;
            border-radius: 6px !important;
        }
        pre code,
        .stMarkdown pre code,
        [data-testid="stMarkdownContainer"] pre code {
            background-color: transparent !important;
            border: none !important;
            padding: 0 !important;
        }

        /* Streamlit tabs: support both legacy button[data-baseweb="tab"] and newer stTab roles. */
        button[data-baseweb="tab"],
        div[data-testid="stTab"][role="tab"] {
            color: #334155 !important;
            font-family: system-ui, -apple-system, "Segoe UI", "IBM Plex Sans", sans-serif !important;
            font-weight: 600 !important;
        }
        button[data-baseweb="tab"] *,
        div[data-testid="stTab"][role="tab"] * {
            color: #334155 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"],
        button[data-baseweb="tab"][aria-selected="true"] *,
        div[data-testid="stTab"][role="tab"][aria-selected="true"],
        div[data-testid="stTab"][role="tab"][aria-selected="true"] * {
            color: #DC2626 !important;
        }
        div[data-baseweb="tab-highlight"],
        .react-aria-SelectionIndicator {
            background-color: #DC2626 !important;
        }

        section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border-right: 1px solid #E2E8F0 !important;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }

        label, .stMarkdown, .stMarkdown p, .stCaption, [data-testid="stWidgetLabel"] p {
            color: #0F172A !important;
        }
        .stCaption, [data-testid="stCaptionContainer"] {
            color: #475569 !important;
        }

        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
            color: #475569 !important;
        }
        [data-testid="stMetricValue"], [data-testid="stMetricValue"] > div {
            color: #0F172A !important;
            font-weight: 700 !important;
        }

        .stTextInput input, .stNumberInput input {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 10px !important;
        }
        .stTextInput input::placeholder {
            color: #64748B !important;
            opacity: 1 !important;
        }
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 10px !important;
        }
        div[data-baseweb="select"] span {
            color: #0F172A !important;
        }

        [data-testid="stAlert"] {
            background-color: #EFF6FF !important;
            color: #0F172A !important;
            border: 1px solid #BFDBFE !important;
            border-radius: 12px !important;
        }
        [data-testid="stAlert"] p, [data-testid="stAlert"] div {
            color: #0F172A !important;
        }

        .clinical-topbar {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 1.2rem 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
        }
        .clinical-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
        }
        .clinical-subtitle {
            font-size: 0.88rem;
            color: #475569;
            margin: 0.2rem 0 0 0;
        }
        .clinical-pill {
            background: #EFF6FF;
            color: #1D63ED;
            border: 1px solid #BFDBFE;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
        }
        .clinical-notice {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #F59E0B;
            border-radius: 12px;
            padding: 0.75rem 1rem;
            font-size: 0.86rem;
            color: #78350F;
            margin-bottom: 1.2rem;
        }

        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .kpi-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.8rem;
            font-weight: 600;
            color: #475569;
            margin-bottom: 0.45rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.76rem;
            margin-top: 0.35rem;
            color: #475569;
            font-weight: 500;
        }
        .badge-blue { background: #EFF6FF; color: #1D63ED; padding: 3px 8px; border-radius: 8px; font-weight: 600; }
        .badge-red { background: #FEF2F2; color: #DC2626; padding: 3px 8px; border-radius: 8px; font-weight: 600; }
        .badge-green { background: #ECFDF5; color: #059669; padding: 3px 8px; border-radius: 8px; font-weight: 600; }
        .badge-amber { background: #FFFBEB; color: #B45309; padding: 3px 8px; border-radius: 8px; font-weight: 600; }

        .drug-slot-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-top: 4px solid #1D63ED;
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            min-height: 118px;
            margin-bottom: 0.4rem;
        }
        .drug-slot-card.cold-card {
            border-top-color: #0284C7;
        }
        .drug-slot-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.45rem;
            font-size: 0.74rem;
        }
        .drug-slot-num {
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: #1D63ED;
            text-transform: uppercase;
        }
        .drug-slot-card.cold-card .drug-slot-num {
            color: #0284C7;
        }
        .drug-slot-name {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.25rem;
            word-break: break-word;
        }
        .drug-slot-meta {
            font-size: 0.75rem;
            color: #475569;
            font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
            word-break: break-all;
        }

        .chem-box {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.75rem;
        }
        .chem-box-title {
            font-size: 0.88rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.35rem;
        }
        .chem-line {
            font-size: 0.84rem;
            color: #334155;
            margin-bottom: 0.28rem;
        }

        .doctor-conclusion-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 5px solid #1D63ED;
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-top: 1.25rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }
        .doctor-conclusion-card.has-alerts {
            border-left-color: #DC2626;
        }
        .doctor-conclusion-card.clear-alerts {
            border-left-color: #059669;
        }
        .doctor-conclusion-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.45rem;
        }
        .doctor-conclusion-body {
            font-size: 0.92rem;
            line-height: 1.58;
            color: #1E293B;
        }
        .doctor-conclusion-note {
            font-size: 0.82rem;
            color: #475569;
            margin-top: 0.65rem;
            padding-top: 0.6rem;
            border-top: 1px solid #E2E8F0;
        }

        .section-card-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0.35rem 0 0.7rem 0;
        }

        div.stButton > button {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-family: system-ui, -apple-system, "Segoe UI", "IBM Plex Sans", sans-serif !important;
        }
        div.stButton > button:hover {
            border-color: #1D63ED !important;
            color: #1D63ED !important;
            background-color: #F8FAFC !important;
        }
        div.stButton > button[kind="primary"] {
            background-color: #1D63ED !important;
            color: #FFFFFF !important;
            border: none !important;
            padding: 0.6rem 1.25rem !important;
            box-shadow: 0 4px 12px rgba(29, 99, 237, 0.22) !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #1752C6 !important;
            color: #FFFFFF !important;
        }

        div[data-testid="stExpander"] {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 12px !important;
        }
        div[data-testid="stExpander"] summary {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
            border-radius: 12px !important;
        }
        div[data-testid="stExpander"] summary span,
        div[data-testid="stExpander"] summary p {
            color: #0F172A !important;
            font-weight: 600 !important;
        }

        .explain-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.75rem;
        }
        .explain-card-title {
            font-size: 0.9rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.4rem;
        }
        .plain-english-card {
            background: #F8FAFC;
            border-color: #CBD5E1;
        }
        .side-effects-card {
            background: #FFFBEB;
            border-color: #FDE68A;
        }
        .side-effects-card .explain-card-title {
            color: #78350F;
        }
        .plain-list {
            margin: 0.2rem 0 0.35rem 1.1rem;
            padding: 0;
            color: #1E293B;
            font-size: 0.88rem;
            line-height: 1.55;
        }
        .plain-list li {
            margin-bottom: 0.3rem;
        }
        .cue-source {
            color: #92400E;
            font-size: 0.78rem;
        }
        .side-effects-guardrail {
            font-size: 0.78rem;
            color: #78350F;
            border-top: 1px dashed #FCD34D;
            padding-top: 0.45rem;
            margin-top: 0.35rem;
        }
        .structure-legend {
            font-size: 0.84rem;
            color: #334155;
            background: #F8FAFC;
            border-left: 3px solid #DC2626;
            padding: 0.45rem 0.65rem;
            border-radius: 6px;
            margin-bottom: 0.5rem;
        }
        .doctor-conclusion-checklist {
            margin-top: 0.85rem;
            padding-top: 0.7rem;
            border-top: 1px solid #E2E8F0;
        }
        .doctor-conclusion-checklist-title {
            font-size: 0.9rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.3rem;
        }
        .checklist-scope {
            font-size: 0.76rem;
            color: #475569;
            margin-top: 0.3rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _escape_caption(text: str) -> str:
    return text.replace("$", r"\$").replace("*", r"\*").replace("_", r"\_")


@st.cache_data(ttl=3600, show_spinner=False)
def resolve_medicine_name_to_smiles(medicine_name: str) -> tuple[bool, str | None, str]:
    """Resolve a medicine name via PubChem REST API into a SMILES string."""
    clean_name = medicine_name.strip()
    if not clean_name:
        return False, None, "Enter a medicine name first."

    encoded = requests.utils.quote(clean_name)
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{encoded}"
        "/property/ConnectivitySMILES,CanonicalSMILES,IsomericSMILES,Title/JSON"
    )
    try:
        resp = requests.get(url, timeout=8)
        if resp.status_code != 200:
            return False, None, f"Could not find '{clean_name}' on PubChem (HTTP {resp.status_code})."
        props_list = resp.json().get("PropertyTable", {}).get("Properties", [])
        if not props_list:
            return False, None, f"No chemical structure returned for '{clean_name}'."
        props = props_list[0]
        smiles = (
            props.get("ConnectivitySMILES")
            or props.get("CanonicalSMILES")
            or props.get("IsomericSMILES")
        )
        if not smiles or Chem.MolFromSmiles(smiles) is None:
            return False, None, f"PubChem returned an unparseable SMILES for '{clean_name}'."
        resolved_title = props.get("Title") or clean_name
        return True, smiles, f"Resolved '{clean_name}' → {resolved_title}"
    except Exception as exc:
        return False, None, f"Name lookup error: {exc}"


@st.cache_resource
def _get_compiled_fg_patterns() -> list[tuple[str, Chem.Mol]]:
    compiled: list[tuple[str, Chem.Mol]] = []
    for label, smarts in FUNCTIONAL_GROUP_PATTERNS:
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None:
            compiled.append((label, patt))
    return compiled


@st.cache_resource
def _get_brenk_pains_catalog() -> FilterCatalog:
    params = FilterCatalogParams()
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog(params)


@st.cache_data(show_spinner=False)
def profile_molecule_chemistry(smiles: str | None) -> dict[str, Any]:
    """Extract functional groups, bond counts, and RDKit Brenk/PAINS alerts from SMILES."""
    if not smiles:
        return {
            "valid": False,
            "groups": [],
            "alerts": [],
            "bond_summary": "",
            "summary": "No SMILES structure available.",
        }

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {
            "valid": False,
            "groups": [],
            "alerts": [],
            "bond_summary": "",
            "summary": "Invalid SMILES string.",
        }

    single_b = sum(1 for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.SINGLE)
    double_b = sum(1 for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE)
    triple_b = sum(1 for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.TRIPLE)
    arom_b = sum(1 for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.AROMATIC)
    bond_summary = (
        f"{mol.GetNumHeavyAtoms()} heavy atoms, {mol.GetNumBonds()} bonds "
        f"(single:{single_b}, double:{double_b}, triple:{triple_b}, aromatic:{arom_b})"
    )

    matched_groups: list[str] = []
    for label, patt in _get_compiled_fg_patterns():
        if mol.HasSubstructMatch(patt):
            matched_groups.append(label)

    catalog = _get_brenk_pains_catalog()
    matches = catalog.GetMatches(mol)
    alert_names: list[str] = []
    for entry in matches:
        desc = entry.GetDescription()
        if desc and desc not in alert_names:
            alert_names.append(desc)

    groups_text = ", ".join(matched_groups) if matched_groups else "No major listed functional groups detected"
    alerts_text = (
        f"Flagged ({', '.join(alert_names[:4])})"
        if alert_names
        else "None flagged by RDKit Brenk/PAINS"
    )
    return {
        "valid": True,
        "groups": matched_groups,
        "alerts": alert_names,
        "bond_summary": bond_summary,
        "summary": f"{bond_summary} · Groups: {groups_text} | Alerts: {alerts_text}",
    }


def extract_context_metadata(drug_info: dict[str, Any], catalog_lookup: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Surface only genuine catalog/KG/API metadata present for a drug without fabricating facts."""
    merged: dict[str, Any] = dict(drug_info)
    raw_idx = drug_info.get("index")
    if not isinstance(raw_idx, int):
        raw_idx = drug_info.get("drug_index")
    if isinstance(raw_idx, int) and raw_idx in catalog_lookup:
        for k, v in catalog_lookup[raw_idx].items():
            merged.setdefault(k, v)

    source = str(merged.get("source", "catalog"))
    is_cold = bool(merged.get("is_cold_drug", False))
    drug_id = merged.get("drug_id")

    known_targets: list[str] = []
    for field in ("targets", "enzymes", "kg_neighbors", "kg_relations", "associated_entities"):
        val = merged.get(field)
        if isinstance(val, list):
            known_targets.extend(str(x) for x in val if x)
        elif isinstance(val, str) and val.strip():
            known_targets.append(val.strip())

    if source == "unseen_smiles_rdkit" or is_cold:
        context_note = (
            "Unseen / cold-start molecule: SMILES parsed & featurized live via RDKit; no pre-indexed KG "
            "target/enzyme neighborhood is attached in this prototype."
        )
    else:
        context_note = f"Indexed BioSNAP entry ({drug_id or 'catalog'}) with cached graph + KG embedding."

    return {
        "source": source,
        "is_cold": is_cold,
        "drug_id": drug_id,
        "known_targets": known_targets,
        "context_note": context_note,
    }


@st.cache_data(ttl=30)
def fetch_health(api_url: str) -> tuple[bool, dict[str, Any] | str]:
    try:
        resp = requests.get(f"{api_url.rstrip('/')}/health", timeout=5)
        resp.raise_for_status()
        return True, resp.json()
    except Exception as exc:
        return False, str(exc)


@st.cache_data(ttl=60)
def fetch_catalog_drugs(api_url: str, limit: int = 1000) -> list[dict[str, Any]]:
    try:
        resp = requests.get(f"{api_url.rstrip('/')}/drugs", params={"limit": limit}, timeout=10)
        resp.raise_for_status()
        return resp.json().get("drugs", [])
    except Exception:
        return []


def call_predict_regimen(api_url: str, payload: dict[str, Any]) -> tuple[bool, dict[str, Any] | str]:
    try:
        resp = requests.post(
            f"{api_url.rstrip('/')}/predict-regimen",
            json=payload,
            timeout=30,
        )
        if resp.status_code >= 400:
            detail = resp.json().get("detail", resp.text) if resp.content else resp.text
            return False, f"HTTP {resp.status_code}: {detail}"
        return True, resp.json()
    except Exception as exc:
        return False, str(exc)


def load_ablation_report() -> dict[str, Any] | None:
    if not RESULTS_PATH.exists():
        return None
    try:
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def build_probability_matrix(drugs: list[dict[str, Any]], interactions: list[dict[str, Any]]) -> pd.DataFrame:
    labels = [f"Drug {d['slot'] + 1} · {d['name']}" for d in drugs]
    mat = np.eye(len(labels), dtype=float)
    label_to_slot = {d["slot"]: idx for idx, d in enumerate(drugs)}

    for item in interactions:
        sa = item["drug_a"]["slot"]
        sb = item["drug_b"]["slot"]
        if sa in label_to_slot and sb in label_to_slot:
            ia, ib = label_to_slot[sa], label_to_slot[sb]
            prob = float(item["probability"])
            mat[ia, ib] = prob
            mat[ib, ia] = prob

    return pd.DataFrame(mat, index=labels, columns=labels)


def _get_shared_r2_atoms(mol_a: Chem.Mol, mol_b: Chem.Mol) -> tuple[list[int], list[int], int]:
    gen2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    ao_a, ao_b = rdFingerprintGenerator.AdditionalOutput(), rdFingerprintGenerator.AdditionalOutput()
    ao_a.CollectBitInfoMap()
    ao_b.CollectBitInfoMap()

    gen2.GetFingerprint(mol_a, additionalOutput=ao_a)
    gen2.GetFingerprint(mol_b, additionalOutput=ao_b)

    shared_bits = set(ao_a.GetBitInfoMap().keys()) & set(ao_b.GetBitInfoMap().keys())

    def collect_atoms(mol: Chem.Mol, bit_map: dict) -> set[int]:
        idxs: set[int] = set()
        for b_id in shared_bits:
            for center_atom, radius in bit_map.get(b_id, []):
                env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, center_atom)
                idxs.add(center_atom)
                for b_idx in env:
                    bond = mol.GetBondWithIdx(b_idx)
                    idxs.add(bond.GetBeginAtomIdx())
                    idxs.add(bond.GetEndAtomIdx())
        return idxs

    atoms_a = sorted(collect_atoms(mol_a, ao_a.GetBitInfoMap()))
    atoms_b = sorted(collect_atoms(mol_b, ao_b.GetBitInfoMap()))
    return atoms_a, atoms_b, len(shared_bits)


@st.cache_data(show_spinner=False)
def render_pair_structure_images(
    smiles_a: str | None,
    smiles_b: str | None,
    size: tuple[int, int] = (340, 230),
) -> tuple[Image.Image | None, Image.Image | None, int]:
    mol_a = Chem.MolFromSmiles(smiles_a) if smiles_a else None
    mol_b = Chem.MolFromSmiles(smiles_b) if smiles_b else None
    if mol_a is None or mol_b is None:
        img_a = Draw.MolToImage(mol_a, size=size) if mol_a is not None else None
        img_b = Draw.MolToImage(mol_b, size=size) if mol_b is not None else None
        return img_a, img_b, 0

    atoms_a, atoms_b, n_shared = _get_shared_r2_atoms(mol_a, mol_b)
    img_a = Draw.MolToImage(mol_a, size=size, highlightAtoms=atoms_a)
    img_b = Draw.MolToImage(mol_b, size=size, highlightAtoms=atoms_b)
    return img_a, img_b, n_shared


@st.cache_data(show_spinner=False)
def _mol_to_3d_molblock(smiles: str | None) -> str | None:
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    mol_3d = Chem.AddHs(mol)
    status = AllChem.EmbedMolecule(mol_3d, randomSeed=42)
    if status != 0:
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol_3d, params) != 0:
            return None

    try:
        AllChem.MMFFOptimizeMolecule(mol_3d, maxIters=200)
    except Exception:
        pass

    mol_heavy = Chem.RemoveHs(mol_3d)
    return Chem.MolToMolBlock(mol_heavy)


def render_3d_viewer_component(
    title: str,
    smiles: str | None,
    highlight_heavy_atoms: list[int] | None = None,
    height: int = 300,
) -> None:
    mol_block = _mol_to_3d_molblock(smiles)
    if not mol_block:
        st.info(f"3D conformer unavailable for {_escape_caption(title)}.")
        return

    hl_list = [int(i) for i in (highlight_heavy_atoms or [])]
    digest = hashlib.md5(f"{title}:{smiles}:{len(hl_list)}".encode("utf-8")).hexdigest()[:10]
    container_id = f"mol3d_{digest}"
    serials_json = json.dumps(hl_list)
    block_json = json.dumps(mol_block)
    safe_title = html.escape(title)

    viewer_html = f"""
    <div style="border:1px solid #CBD5E1;border-radius:12px;padding:10px;background:#FFFFFF;">
      <div style="color:#0F172A;font-size:12px;margin-bottom:6px;font-family:system-ui,-apple-system,'Segoe UI','IBM Plex Sans',sans-serif;">
        <strong>{safe_title}</strong> · <span style="color:#475569;">Drag to rotate 360°, scroll to zoom</span>
      </div>
      <div id="{container_id}" style="width:100%;height:{height - 46}px;position:relative;border-radius:8px;overflow:hidden;"></div>
    </div>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <script>
      (function() {{
        const el = document.getElementById("{container_id}");
        if (!el || typeof $3Dmol === "undefined") return;
        const viewer = $3Dmol.createViewer(el, {{ backgroundColor: "#F8FAFC" }});
        viewer.addModel({block_json}, "sdf");
        viewer.setStyle({{}}, {{
          stick: {{ radius: 0.16, colorscheme: "Jmol" }},
          sphere: {{ scale: 0.28, colorscheme: "Jmol" }}
        }});
        const hlAtoms = {serials_json};
        if (hlAtoms.length > 0) {{
          viewer.setStyle(
            {{ serial: hlAtoms }},
            {{
              stick: {{ radius: 0.23, color: "#EF4444" }},
              sphere: {{ scale: 0.44, color: "#EF4444" }}
            }}
          );
        }}
        viewer.zoomTo();
        viewer.render();
      }})();
    </script>
    """
    components.html(viewer_html, height=height)


def render_all_regimen_3d_viewers(drugs_resolved: list[dict[str, Any]]) -> None:
    """Render side-by-side 3D conformers for ALL drugs in the active regimen (e.g., Drug 1, 2, 3)."""
    valid_drugs = [d for d in drugs_resolved if d.get("smiles") and Chem.MolFromSmiles(str(d["smiles"])) is not None]
    if not valid_drugs:
        return

    st.markdown('<div class="section-card-title">All Active Medications — 3D Conformer Gallery</div>', unsafe_allow_html=True)
    st.caption(
        "Spin every drug in the regimen (Drug 1, Drug 2, Drug 3...) independently with your cursor. "
        "3D coordinates are generated via RDKit MMFF conformer embedding from SMILES."
    )
    cols = st.columns(min(len(valid_drugs), 3))
    for idx, d in enumerate(valid_drugs):
        slot_num = int(d.get("slot", idx)) + 1
        d_name = str(d.get("name") or f"Drug {slot_num}")
        smi = str(d["smiles"])
        prof = profile_molecule_chemistry(smi)
        with cols[idx % len(cols)]:
            render_3d_viewer_component(f"Drug {slot_num} · {d_name}", smi, highlight_heavy_atoms=None, height=290)
            st.caption(f"`{smi}` · {prof.get('bond_summary', '')}")


def render_doctor_conclusion(prediction: dict[str, Any], threshold_used: float) -> None:
    """Render a plain-English takeaway card summarizing the screening result for clinicians."""
    drugs_resolved = prediction.get("drugs", [])
    interactions = prediction.get("interactions", [])
    alerts = [row for row in interactions if row.get("alert")]

    drug_names = [f"Drug {int(d['slot']) + 1} ({d['name']})" for d in drugs_resolved]
    regimen_text = html.escape(", ".join(drug_names))

    if alerts:
        top_pair = max(alerts, key=lambda r: float(r.get("probability", 0.0)))
        pa = top_pair["drug_a"]
        pb = top_pair["drug_b"]
        top_prob = float(top_pair.get("probability", 0.0))

        flagged_descriptions = [
            f"<strong>Drug {int(r['drug_a']['slot']) + 1} ({html.escape(r['drug_a']['name'])}) + "
            f"Drug {int(r['drug_b']['slot']) + 1} ({html.escape(r['drug_b']['name'])})</strong> "
            f"(score: {float(r['probability']):.2f})"
            for r in alerts
        ]
        flagged_list_html = ", ".join(flagged_descriptions)

        card_cls = "doctor-conclusion-card has-alerts"
        title_txt = "Plain-English Takeaway for the Clinician — Attention Needed"
        body_html = (
            f"Out of <strong>{len(interactions)}</strong> medication pairs checked across {regimen_text}, "
            f"<strong>{len(alerts)}</strong> pair(s) crossed the screening alert cutoff ({threshold_used:.2f}): "
            f"{flagged_list_html}.<br/><br/>"
            f"<strong>What this means in simple terms:</strong> The strongest interaction signal is between "
            f"<strong>Drug {int(pa['slot']) + 1} ({html.escape(pa['name'])})</strong> and "
            f"<strong>Drug {int(pb['slot']) + 1} ({html.escape(pb['name'])})</strong> (probability {top_prob:.2f}). "
            f"Consider reviewing whether both medications need to be taken together, checking standard pharmacology "
            f"interaction references, or monitoring the patient closely if co-prescribed."
        )
    else:
        highest = max(interactions, key=lambda r: float(r.get("probability", 0.0))) if interactions else None
        high_note = ""
        if highest:
            high_note = (
                f" The highest pair score was <strong>{html.escape(highest['drug_a']['name'])} + "
                f"{html.escape(highest['drug_b']['name'])}</strong> at <strong>{float(highest['probability']):.2f}</strong>, "
                f"which remains below the {threshold_used:.2f} cutoff."
            )
        card_cls = "doctor-conclusion-card clear-alerts"
        title_txt = "Plain-English Takeaway for the Clinician — No High-Risk Signal Flagged"
        body_html = (
            f"Across all <strong>{len(interactions)}</strong> pairs checked for {regimen_text}, "
            f"<strong>no pair crossed the alert threshold ({threshold_used:.2f})</strong>.{high_note}<br/><br/>"
            f"<strong>What this means in simple terms:</strong> Based on chemical structure and available graph "
            f"patterns, this combination did not trigger a high-risk interaction flag in our screening model."
        )

    checklist_items = build_regimen_side_effect_checklist(alerts)
    if checklist_items:
        checklist_html = (
            '<ul class="plain-list">'
            + "".join(f"<li>{item}</li>" for item in checklist_items)
            + "</ul>"
            '<div class="checklist-scope">Scope: only pairs flagged above the alert cutoff are listed. '
            "Cues are general educational notes from an offline structural/class dictionary — not verified "
            "BioSNAP/DrugBank pair labels or patient-specific medical advice.</div>"
        )
    else:
        checklist_html = (
            '<ul class="plain-list"><li>No regimen pairs were flagged above the alert cutoff, so there are no '
            "flagged-pair side-effect cues to list. Continue routine medication review and monitoring.</li></ul>"
        )

    st.markdown(
        f"""
        <div class="{card_cls}">
          <div class="doctor-conclusion-title">{title_txt}</div>
          <div class="doctor-conclusion-body">{body_html}</div>
          <div class="doctor-conclusion-checklist">
            <div class="doctor-conclusion-checklist-title">Plain-English Side Effects &amp; Monitoring Checklist</div>
            {checklist_html}
          </div>
          <div class="doctor-conclusion-note">
            <strong>Reminder:</strong> NEXUSDDI is an early-stage research screening tool (TRL 4), not a substitute for
            clinical judgment. Always verify dosing, kidney/liver function, and established clinical drug-interaction databases
            before making prescription changes.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_regimen_drug_cards(items: list[dict[str, Any]], catalog_lookup: dict[int, dict[str, Any]]) -> None:
    if not items:
        st.info("Click a regimen template above or add medications below (at least 2 required).")
        return

    cols_per_row = min(len(items), 3)
    for start in range(0, len(items), cols_per_row):
        row_items = items[start : start + cols_per_row]
        cols = st.columns(cols_per_row)
        for offset, item in enumerate(row_items):
            idx = start + offset
            is_smiles = "smiles" in item and bool(item.get("smiles"))
            label = html.escape(str(item.get("label") or f"Drug {idx + 1}"))

            if is_smiles:
                badge_html = '<span class="badge-blue">LIVE SMILES</span>'
                detail_text = html.escape(str(item["smiles"]))
                card_cls = "drug-slot-card cold-card"
            else:
                raw_id = item.get("drug_id")
                cat_info = catalog_lookup.get(int(raw_id)) if isinstance(raw_id, int) else None
                if cat_info and cat_info.get("is_cold_drug"):
                    badge_html = '<span class="badge-amber">CATALOG · COLD</span>'
                    card_cls = "drug-slot-card cold-card"
                else:
                    badge_html = '<span class="badge-green">CATALOG · WARM</span>'
                    card_cls = "drug-slot-card"
                cid_str = cat_info["drug_id"] if cat_info else f"ID #{raw_id}"
                smi_preview = cat_info.get("smiles", "") if cat_info else ""
                detail_text = html.escape(f"{cid_str}" + (f" · {smi_preview}" if smi_preview else ""))

            with cols[offset]:
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                      <div class="drug-slot-top">
                        <span class="drug-slot-num">Drug {idx + 1}</span>
                        {badge_html}
                      </div>
                      <div class="drug-slot-name">{label}</div>
                      <div class="drug-slot-meta">{detail_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"Remove Drug {idx + 1}", key=f"rm_drug_{idx}", width="stretch"):
                    st.session_state.regimen_items.pop(idx)
                    st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="NEXUSDDI — Clinical Regimen & DDI Decision Support",
        page_icon="🩺",
        layout="wide",
    )
    inject_clinical_theme()

    with st.sidebar:
        st.markdown("### 🩺 NEXUSDDI Clinical")
        st.caption("Polypharmacy & Cold-Start Screening")
        st.divider()

        api_url = st.text_input("Inference Service URL", value=DEFAULT_API_URL)
        healthy, health_data = fetch_health(api_url)

        if healthy and isinstance(health_data, dict):
            st.success(
                f"Engine Online · {health_data.get('cached_drugs', 0)} drugs ({health_data.get('device', 'cpu')})"
            )
            default_thresh = float(health_data.get("default_threshold", 0.36))
        else:
            st.error(f"Engine Offline: {health_data}")
            default_thresh = 0.36

        st.markdown("#### Screening Sensitivity")
        threshold = st.slider(
            "Alert Probability Threshold",
            min_value=0.05,
            max_value=0.95,
            value=round(default_thresh, 2),
            step=0.01,
        )
        top_k_explain = st.slider("Top Latent Features (`explain_gate`)", min_value=1, max_value=16, value=5)

    st.markdown(
        """
        <div class="clinical-topbar">
          <div>
            <h1 class="clinical-title">Regimen Interaction Screening</h1>
            <p class="clinical-subtitle">Multi-drug polypharmacy risk assessment &amp; cold-start molecular screening</p>
          </div>
          <div class="clinical-pill">● TRL 4 Research Decision-Support</div>
        </div>
        <div class="clinical-notice">
          <strong>Clinical &amp; Research Notice:</strong> Output is generated by an experimental computational model
          trained on BioSNAP + Knowledge Graph data and is <strong>not standalone medical advice</strong>.
          3-tier severity estimates (~0.32 evaluation accuracy) are <strong>exploratory</strong>. Functional-group / Brenk / PAINS
          checks are structural rule heuristics—not quantum reaction or enzyme-docking simulations.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "regimen_items" not in st.session_state:
        st.session_state.regimen_items = [dict(d) for d in PRESETS["3-Drug Regimen (Drug 1 · 2 · 3)"]]

    catalog_drugs = fetch_catalog_drugs(api_url, limit=1000)
    catalog_lookup = {int(d["index"]): d for d in catalog_drugs if "index" in d}

    tab_screen, tab_bench = st.tabs(["💊 Active Regimen Screening", "📊 Model Validation & Ablation"])

    with tab_screen:
        st.markdown('<div class="section-card-title">Quick Regimen Templates</div>', unsafe_allow_html=True)
        preset_cols = st.columns(len(PRESETS) + 1)
        for idx, (preset_name, preset_drugs) in enumerate(PRESETS.items()):
            if preset_cols[idx].button(preset_name, width="stretch"):
                st.session_state.regimen_items = [dict(d) for d in preset_drugs]
                st.rerun()
        if preset_cols[-1].button("Clear All Drugs", width="stretch"):
            st.session_state.regimen_items = []
            st.rerun()

        st.markdown("")
        st.markdown(
            f'<div class="section-card-title">Active Prescription Regimen ({len(st.session_state.regimen_items)} Medications)</div>',
            unsafe_allow_html=True,
        )
        render_regimen_drug_cards(st.session_state.regimen_items, catalog_lookup)

        st.markdown("")
        with st.container(border=True):
            st.markdown("**Add Medication to Regimen**")
            add_col1, add_col2, add_col3 = st.columns(3)

            with add_col1:
                st.caption("1. Indexed BioSNAP Medication")
                if catalog_drugs:
                    options = {
                        f"#{d['index']} · {d['drug_id']} ({'Cold' if d.get('is_cold_drug') else 'Warm'})": d
                        for d in catalog_drugs
                    }
                    selected_key = st.selectbox("Select catalog drug", list(options.keys()), key="cat_select")
                    cat_label = st.text_input("Display name (optional)", value="", key="cat_label")
                    if st.button("+ Add Catalog Drug", key="btn_add_cat", width="stretch"):
                        chosen = options[selected_key]
                        st.session_state.regimen_items.append(
                            {
                                "drug_id": chosen["index"],
                                "label": cat_label.strip() or chosen["drug_id"],
                            }
                        )
                        st.rerun()
                else:
                    manual_id = st.text_input("Drug ID or catalog index", value="0", key="manual_id")
                    if st.button("+ Add Drug ID", key="btn_add_id", width="stretch"):
                        st.session_state.regimen_items.append({"drug_id": manual_id.strip(), "label": manual_id.strip()})
                        st.rerun()

            with add_col2:
                st.caption("2. By Medicine Name (PubChem → RDKit Bonds)")
                med_name_input = st.text_input(
                    "Medicine name",
                    placeholder="e.g. Ibuprofen, Aspirin, Metformin",
                    key="med_name_input",
                )
                st.caption("Auto-looks up SMILES via PubChem and builds RDKit bonds/3D.")
                if st.button("+ Lookup Name & Add", key="btn_add_by_name", width="stretch"):
                    ok_lookup, resolved_smi, msg = resolve_medicine_name_to_smiles(med_name_input)
                    if ok_lookup and resolved_smi:
                        st.session_state.regimen_items.append(
                            {
                                "smiles": resolved_smi,
                                "label": med_name_input.strip(),
                            }
                        )
                        st.rerun()
                    else:
                        st.warning(msg)

            with add_col3:
                st.caption("3. Direct SMILES String (Live RDKit)")
                smiles_input = st.text_input(
                    "Chemical SMILES string",
                    placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O",
                    key="smiles_input",
                )
                smiles_label = st.text_input("Medication name", placeholder="e.g. Aspirin", key="smiles_label")
                if st.button("+ Add SMILES Drug", key="btn_add_smiles", width="stretch"):
                    if smiles_input.strip():
                        st.session_state.regimen_items.append(
                            {
                                "smiles": smiles_input.strip(),
                                "label": smiles_label.strip() or f"Molecule {len(st.session_state.regimen_items) + 1}",
                            }
                        )
                        st.rerun()
                    else:
                        st.warning("Enter a valid SMILES string first.")

        st.markdown("")
        run_clicked = st.button(
            "Run Regimen Interaction Screen",
            type="primary",
            disabled=len(st.session_state.regimen_items) < 2,
            width="stretch",
        )

        if run_clicked and len(st.session_state.regimen_items) >= 2:
            payload = {
                "drugs": st.session_state.regimen_items,
                "threshold": threshold,
                "top_k_explain": top_k_explain,
            }
            ok, result = call_predict_regimen(api_url, payload)
            if not ok or not isinstance(result, dict):
                st.error(f"Screening request failed: {result}")
            else:
                st.session_state["last_prediction"] = result

        prediction = st.session_state.get("last_prediction")
        if isinstance(prediction, dict):
            st.markdown("---")
            st.markdown('<div class="section-card-title">Interaction Screening Summary</div>', unsafe_allow_html=True)

            reg_size = int(prediction.get("regimen_size", 0))
            pairs_eval = int(prediction.get("total_pairs_evaluated", 0))
            alerts_cnt = int(prediction.get("alerts_triggered", 0))
            thresh_used = float(prediction.get("threshold", threshold))

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                      <div class="kpi-header"><span>Regimen Medications</span><span class="badge-blue">Active</span></div>
                      <div class="kpi-value">{reg_size}</div>
                      <div class="kpi-sub">Checked simultaneously</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                      <div class="kpi-header"><span>Pairwise Checks</span><span class="badge-blue">C(n,2)</span></div>
                      <div class="kpi-value">{pairs_eval}</div>
                      <div class="kpi-sub">Symmetric pair evaluations</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k3:
                alert_badge = "badge-red" if alerts_cnt > 0 else "badge-green"
                alert_label = "Review needed" if alerts_cnt > 0 else "No alerts"
                st.markdown(
                    f"""
                    <div class="kpi-card">
                      <div class="kpi-header"><span>Interaction Alerts</span><span class="{alert_badge}">{alert_label}</span></div>
                      <div class="kpi-value" style="color:{'#DC2626' if alerts_cnt > 0 else '#059669'};">{alerts_cnt}</div>
                      <div class="kpi-sub">Above {thresh_used:.2f} threshold</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k4:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                      <div class="kpi-header"><span>Alert Sensitivity</span><span class="badge-amber">Calibrated</span></div>
                      <div class="kpi-value">{thresh_used:.2f}</div>
                      <div class="kpi-sub">Probability cutoff</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("")
            drugs_resolved = prediction.get("drugs", [])
            interactions = prediction.get("interactions", [])

            if drugs_resolved:
                render_all_regimen_3d_viewers(drugs_resolved)
                st.markdown("")

            if drugs_resolved and interactions:
                with st.container(border=True):
                    st.markdown("**Pairwise Interaction Probability Matrix**")
                    prob_df = build_probability_matrix(drugs_resolved, interactions)
                    st.dataframe(
                        prob_df.style.background_gradient(cmap="Blues", vmin=0.0, vmax=1.0).format("{:.4f}"),
                        width="stretch",
                    )

            pair_title_col, pair_toggle_col = st.columns([4, 1.2])
            with pair_title_col:
                st.markdown(
                    '<div class="section-card-title">Pairwise Clinical Review &amp; Molecular View</div>',
                    unsafe_allow_html=True,
                )
            with pair_toggle_col:
                expand_all_pairs = st.toggle(
                    "Expand all pairs",
                    value=False,
                    key="expand_all_pairs",
                    help="Open every C(n,2) interaction at once; alert pairs are expanded by default.",
                )
            st.caption(
                f"All {len(interactions)} pairwise interaction(s) are listed below. Alert pairs open by default; "
                "use the toggle to inspect every pair at once."
            )
            for row in interactions:
                slot_a = int(row["drug_a"]["slot"]) + 1
                slot_b = int(row["drug_b"]["slot"]) + 1
                da = row["drug_a"]["name"]
                db = row["drug_b"]["name"]
                prob = float(row["probability"])
                is_alert = bool(row["alert"])
                threshold_used = float(row.get("threshold_used", thresh_used))
                tanimoto = float(row.get("tanimoto_similarity", 0.0))
                sev = row.get("severity", {})
                expl = row.get("explanation", {})
                status_tag = "🔴 HIGH RISK ALERT" if is_alert else "🟢 BELOW THRESHOLD"

                with st.expander(
                    f"{status_tag} · Drug {slot_a} ({_escape_caption(da)}) + Drug {slot_b} ({_escape_caption(db)}) — "
                    f"Risk Score: {prob:.4f}",
                    expanded=bool(is_alert or expand_all_pairs),
                ):
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Interaction Probability", f"{prob:.4f}")
                    m2.metric("Structural Tanimoto", f"{tanimoto:.4f}")
                    m3.metric("Severity Estimate", sev.get("label", "Exploratory"))

                    sev_probs = sev.get("probabilities", [])
                    if len(sev_probs) == 3:
                        st.caption(
                            f"Exploratory severity distribution [Low/Mild, Moderate, Severe]: "
                            f"{sev_probs[0]:.4f} / {sev_probs[1]:.4f} / {sev_probs[2]:.4f}"
                        )

                    smi_a = row.get("drug_a", {}).get("smiles")
                    smi_b = row.get("drug_b", {}).get("smiles")
                    prof_a = profile_molecule_chemistry(smi_a)
                    prof_b = profile_molecule_chemistry(smi_b)
                    ctx_a = extract_context_metadata(row.get("drug_a", {}), catalog_lookup)
                    ctx_b = extract_context_metadata(row.get("drug_b", {}), catalog_lookup)

                    shared_groups = sorted(set(prof_a.get("groups", [])) & set(prof_b.get("groups", [])))
                    shared_group_txt = ", ".join(shared_groups) if shared_groups else "None"

                    targets_a = ", ".join(ctx_a["known_targets"]) if ctx_a["known_targets"] else "None exposed in payload/catalog"
                    targets_b = ", ".join(ctx_b["known_targets"]) if ctx_b["known_targets"] else "None exposed in payload/catalog"
                    shared_targets = sorted(set(ctx_a["known_targets"]) & set(ctx_b["known_targets"]))
                    shared_target_txt = ", ".join(shared_targets) if shared_targets else "None exposed in current records"

                    st.markdown(
                        build_plain_english_summary_html(
                            prob=prob,
                            threshold_used=threshold_used,
                            is_alert=is_alert,
                            tanimoto=tanimoto,
                            severity=sev,
                        ),
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        build_mechanism_explanation_html(
                            slot_a=slot_a,
                            name_a=da,
                            slot_b=slot_b,
                            name_b=db,
                            prof_a=prof_a,
                            prof_b=prof_b,
                            ctx_a=ctx_a,
                            ctx_b=ctx_b,
                            shared_groups=shared_groups,
                            expl=expl,
                        ),
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        f"""
                        <div class="chem-box">
                          <div class="chem-box-title">Bonds, Functional Groups &amp; Structural Alert Profile (RDKit Rule Heuristic)</div>
                          <div class="chem-line"><strong>Drug {slot_a} ({html.escape(da)}):</strong> {html.escape(prof_a["summary"])}</div>
                          <div class="chem-line"><strong>Drug {slot_b} ({html.escape(db)}):</strong> {html.escape(prof_b["summary"])}</div>
                          <div class="chem-line"><strong>Shared functional groups:</strong> {html.escape(shared_group_txt)}</div>
                          <hr style="border:none;border-top:1px solid #E2E8F0;margin:0.55rem 0;"/>
                          <div class="chem-box-title">Dataset / KG &amp; Target Context (Verified Fields Only)</div>
                          <div class="chem-line"><strong>Drug {slot_a} context:</strong> {html.escape(ctx_a["context_note"])} · <em>Targets/KG fields:</em> {html.escape(targets_a)}</div>
                          <div class="chem-line"><strong>Drug {slot_b} context:</strong> {html.escape(ctx_b["context_note"])} · <em>Targets/KG fields:</em> {html.escape(targets_b)}</div>
                          <div class="chem-line"><strong>Shared target/KG fields:</strong> {html.escape(shared_target_txt)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        build_side_effects_html(da, db, shared_groups),
                        unsafe_allow_html=True,
                    )

                    img_a, img_b, n_shared_bits = render_pair_structure_images(smi_a, smi_b)
                    st.markdown("**2D Molecular Diagrams & Shared Substructure Overlap**")
                    st.markdown(
                        '<div class="structure-legend">Red highlights mark atoms in shared structural motifs '
                        "(Morgan radius-2 fingerprint overlap) — this is a visual similarity cue, not a chemical bond, "
                        "reaction, or confirmed binding site.</div>",
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"Shared radius-2 Morgan motifs detected: **{n_shared_bits}**. "
                        "Both diagrams are shown for every pair so structure overlap is visible even when similarity is low."
                    )
                    sc1, sc2 = st.columns(2)
                    with sc1:
                        if img_a is not None:
                            st.image(
                                img_a,
                                caption=f"Drug {slot_a}: {_escape_caption(da)} (`{smi_a or ''}`)",
                                width="stretch",
                            )
                        else:
                            st.info(f"2D structure unavailable for Drug {slot_a}: {_escape_caption(da)}.")
                    with sc2:
                        if img_b is not None:
                            st.image(
                                img_b,
                                caption=f"Drug {slot_b}: {_escape_caption(db)} (`{smi_b or ''}`)",
                                width="stretch",
                            )
                        else:
                            st.info(f"2D structure unavailable for Drug {slot_b}: {_escape_caption(db)}.")

                    mol_a_obj = Chem.MolFromSmiles(smi_a) if smi_a else None
                    mol_b_obj = Chem.MolFromSmiles(smi_b) if smi_b else None
                    if mol_a_obj is not None and mol_b_obj is not None:
                        hl_a, hl_b, n_shared_3d = _get_shared_r2_atoms(mol_a_obj, mol_b_obj)
                    else:
                        hl_a, hl_b, n_shared_3d = [], [], 0
                    st.markdown("**Pairwise 3D Conformers With Shared Motif Highlight**")
                    st.markdown(
                        '<div class="structure-legend">Red-highlighted atoms on the RDKit MMFF 3D conformers show '
                        "shared structural motif overlap, not a chemical bond, reaction, or confirmed binding site.</div>",
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"Shared radius-2 Morgan motifs highlighted: **{n_shared_3d}** · "
                        "Drag each viewer to rotate 360° and scroll to zoom."
                    )
                    c3d_1, c3d_2 = st.columns(2)
                    with c3d_1:
                        render_3d_viewer_component(f"Drug {slot_a} · {da}", smi_a, hl_a)
                    with c3d_2:
                        render_3d_viewer_component(f"Drug {slot_b} · {db}", smi_b, hl_b)

                    top_dims = expl.get("top_embedding_dims", [])
                    if top_dims:
                        st.markdown("**Top Latent Feature Gates (`PairDecoder.explain_gate`)**")
                        st.dataframe(pd.DataFrame(top_dims), width="stretch", hide_index=True)

            render_doctor_conclusion(prediction, thresh_used)

    with tab_bench:
        with st.container(border=True):
            st.subheader("Offline Cold-Start & Warm-Start Evaluation (`results/ablation.json`)")
            report = load_ablation_report()
            if not report:
                st.info("No `results/ablation.json` found yet. Run `python evaluate.py` to generate benchmark metrics.")
            else:
                st.caption(
                    f"Generated at: `{report.get('generated_at', 'N/A')}` · Device: `{report.get('device', 'N/A')}`"
                )
                ablations = report.get("ablations", {})
                summary_rows = []
                for mode, data in ablations.items():
                    cold_ov = data.get("cold_start", {}).get("overall", {})
                    cold_sev = data.get("cold_start", {}).get("severity", {})
                    warm_ov = data.get("warm_start", {}).get("overall", {})
                    slices = data.get("cold_start", {}).get("slices", {})
                    summary_rows.append(
                        {
                            "Architecture Mode": mode,
                            "Cold AUC": round(float(cold_ov.get("auc", 0.0)), 4),
                            "Cold AUPRC": round(float(cold_ov.get("auprc", 0.0)), 4),
                            "1-Cold AUC": round(float(slices.get("1_cold", {}).get("auc", 0.0)), 4),
                            "2-Cold AUC": round(float(slices.get("2_cold", {}).get("auc", 0.0)), 4),
                            "Warm AUC": round(float(warm_ov.get("auc", 0.0)), 4),
                            "Warm AUPRC": round(float(warm_ov.get("auprc", 0.0)), 4),
                            "Severity Acc (Exploratory)": round(float(cold_sev.get("accuracy", 0.0)), 4),
                        }
                    )
                if summary_rows:
                    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()