"""Streamlit dashboard for NEXUSDDI multi-drug regimen screening and evaluation."""

from __future__ import annotations

import hashlib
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

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "results" / "ablation.json"
DEFAULT_API_URL = "http://127.0.0.1:8000"

PRESETS: dict[str, list[dict[str, Any]]] = {
    "Catalog Drug 0 + Aspirin (Cold SMILES)": [
        {"drug_id": 0, "label": "Catalog Drug 0 (cid000000085)"},
        {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "label": "Aspirin (SMILES)"},
    ],
    "Multi-Drug Mixed Regimen (3 Drugs)": [
        {"drug_id": 0, "label": "Catalog Drug 0"},
        {"drug_id": 1, "label": "Catalog Drug 1"},
        {"smiles": "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "label": "Ibuprofen (SMILES)"},
    ],
    "Dual Unseen SMILES (Aspirin + Acetaminophen)": [
        {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "label": "Aspirin (SMILES)"},
        {"smiles": "CC(=O)Nc1ccc(O)cc1", "label": "Acetaminophen (SMILES)"},
    ],
}


def _escape_caption(text: str) -> str:
    return text.replace("$", r"\$").replace("*", r"\*").replace("_", r"\_")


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
    labels = [f"[{d['slot']}] {d['name']}" for d in drugs]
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
    size: tuple[int, int] = (340, 240),
) -> tuple[Image.Image | None, Image.Image | None, int]:
    """Return (img_a, img_b, shared_r2_bit_count) highlighting shared radius-2 bits."""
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
    """Generate an RDKit 3D conformer MOL block aligned to heavy-atom indices."""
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
    highlight_heavy_atoms: list[int],
    height: int = 330,
) -> None:
    """Render an interactive 3Dmol.js molecule viewer controlled via cursor drag/scroll."""
    mol_block = _mol_to_3d_molblock(smiles)
    if not mol_block:
        st.info(f"3D conformer unavailable for {_escape_caption(title)}.")
        return

    digest = hashlib.md5(f"{title}:{smiles}:{len(highlight_heavy_atoms)}".encode("utf-8")).hexdigest()[:10]
    container_id = f"mol3d_{digest}"
    serials_json = json.dumps([int(i) for i in highlight_heavy_atoms])
    block_json = json.dumps(mol_block)

    html = f"""
    <div style="border:1px solid #2d3748;border-radius:8px;padding:8px;background:#0e1117;">
      <div style="color:#cbd5e1;font-size:12px;margin-bottom:6px;">
        <strong>{title}</strong> · Drag left-click to spin front/back/360°, scroll to zoom, right-click to pan
      </div>
      <div id="{container_id}" style="width:100%;height:{height - 42}px;position:relative;"></div>
    </div>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <script>
      (function() {{
        const el = document.getElementById("{container_id}");
        if (!el || typeof $3Dmol === "undefined") return;
        const viewer = $3Dmol.createViewer(el, {{ backgroundColor: "#0e1117" }});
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
              stick: {{ radius: 0.23, color: "#ff4d4f" }},
              sphere: {{ scale: 0.44, color: "#ff4d4f" }}
            }}
          );
        }}
        viewer.zoomTo();
        viewer.render();
      }})();
    </script>
    """
    components.html(html, height=height)


def main() -> None:
    st.set_page_config(
        page_title="NEXUSDDI — Multi-Drug Regimen & DDI Screening",
        page_icon="💊",
        layout="wide",
    )

    st.title("NEXUSDDI — Multi-Drug Regimen & Cold-Start DDI Screening")
    st.caption(
        "Hybrid MolGATEncoder + KGRGCNEncoder + PairDecoder prototype (TRL 3–4 research decision-support)"
    )

    st.warning(
        "**Research & Decision-Support Notice (TRL 3–4):** Predictions are generated by an experimental "
        "computational screening model on BioSNAP + KG data and are **not standalone clinical or medical advice**. "
        "3-tier severity outputs (~0.32 accuracy in evaluation) are **exploratory**."
    )

    with st.sidebar:
        st.header("Backend & Threshold")
        api_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL)
        healthy, health_data = fetch_health(api_url)

        if healthy and isinstance(health_data, dict):
            st.success(f"API Online · {health_data.get('device', 'cpu')} · {health_data.get('cached_drugs', 0)} drugs")
            default_thresh = float(health_data.get("default_threshold", 0.36))
        else:
            st.error(f"API Offline: {health_data}")
            default_thresh = 0.36

        threshold = st.slider(
            "Interaction Alert Threshold",
            min_value=0.05,
            max_value=0.95,
            value=round(default_thresh, 2),
            step=0.01,
        )
        top_k_explain = st.slider("Top Gated Embedding Dims", min_value=1, max_value=16, value=5)

    if "regimen_items" not in st.session_state:
        st.session_state.regimen_items = list(PRESETS["Catalog Drug 0 + Aspirin (Cold SMILES)"])

    tab_screen, tab_bench = st.tabs(["Regimen Screening", "Ablation & Cold-Start Benchmarks"])

    with tab_screen:
        st.subheader("1. Build Regimen (Catalog Drugs + Unseen SMILES)")

        preset_cols = st.columns(len(PRESETS) + 1)
        for idx, (preset_name, preset_drugs) in enumerate(PRESETS.items()):
            if preset_cols[idx].button(preset_name, width="stretch"):
                st.session_state.regimen_items = [dict(d) for d in preset_drugs]
                st.rerun()

        if preset_cols[-1].button("Clear Regimen", width="stretch"):
            st.session_state.regimen_items = []
            st.rerun()

        catalog_drugs = fetch_catalog_drugs(api_url, limit=1000)
        add_col1, add_col2 = st.columns(2)

        with add_col1:
            st.markdown("**Add Catalogued Drug**")
            if catalog_drugs:
                options = {
                    f"#{d['index']} · {d['drug_id']} {'[COLD]' if d.get('is_cold_drug') else '[WARM]'}": d
                    for d in catalog_drugs
                }
                selected_key = st.selectbox("Select BioSNAP drug", list(options.keys()), key="cat_select")
                cat_label = st.text_input("Optional display label", value="", key="cat_label")
                if st.button("Add Catalog Drug", key="btn_add_cat"):
                    chosen = options[selected_key]
                    st.session_state.regimen_items.append(
                        {
                            "drug_id": chosen["index"],
                            "label": cat_label.strip() or chosen["drug_id"],
                        }
                    )
                    st.rerun()
            else:
                st.info("Start FastAPI or enter a numeric/STITCH drug_id manually below.")
                manual_id = st.text_input("Drug ID or index", value="0", key="manual_id")
                if st.button("Add Drug ID", key="btn_add_id"):
                    st.session_state.regimen_items.append({"drug_id": manual_id.strip(), "label": manual_id.strip()})
                    st.rerun()

        with add_col2:
            st.markdown("**Add Unseen Molecule via SMILES (Live RDKit)**")
            smiles_input = st.text_input(
                "SMILES string",
                placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O",
                key="smiles_input",
            )
            smiles_label = st.text_input("Molecule name / label", value="", key="smiles_label")
            if st.button("Add SMILES Molecule", key="btn_add_smiles"):
                if smiles_input.strip():
                    st.session_state.regimen_items.append(
                        {
                            "smiles": smiles_input.strip(),
                            "label": smiles_label.strip() or f"SMILES_{len(st.session_state.regimen_items) + 1}",
                        }
                    )
                    st.rerun()
                else:
                    st.warning("Enter a SMILES string first.")

        st.markdown("**Current Regimen Queue**")
        current_items = st.session_state.regimen_items
        if not current_items:
            st.info("Add at least 2 drugs or SMILES molecules above to evaluate pairwise interactions.")
        else:
            st.dataframe(pd.DataFrame(current_items), width="stretch", hide_index=True)
            rem_col1, _ = st.columns([1, 4])
            if rem_col1.button("Remove Last Item"):
                st.session_state.regimen_items.pop()
                st.rerun()

        run_clicked = st.button(
            "Evaluate Regimen Interactions",
            type="primary",
            disabled=len(current_items) < 2,
        )

        if run_clicked and len(current_items) >= 2:
            payload = {
                "drugs": current_items,
                "threshold": threshold,
                "top_k_explain": top_k_explain,
            }
            ok, result = call_predict_regimen(api_url, payload)
            if not ok or not isinstance(result, dict):
                st.error(f"Prediction failed: {result}")
            else:
                st.session_state["last_prediction"] = result

        prediction = st.session_state.get("last_prediction")
        if isinstance(prediction, dict):
            st.divider()
            st.subheader("2. Regimen Screening Results")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Regimen Size", prediction.get("regimen_size", 0))
            m2.metric("Pairs Evaluated", prediction.get("total_pairs_evaluated", 0))
            m3.metric("Alerts Triggered", prediction.get("alerts_triggered", 0))
            m4.metric("Threshold Used", f"{prediction.get('threshold', threshold):.2f}")

            drugs_resolved = prediction.get("drugs", [])
            interactions = prediction.get("interactions", [])

            if drugs_resolved and interactions:
                st.markdown("**Pairwise Interaction Probability Matrix**")
                prob_df = build_probability_matrix(drugs_resolved, interactions)
                st.dataframe(
                    prob_df.style.background_gradient(cmap="YlOrRd", vmin=0.0, vmax=1.0).format("{:.4f}"),
                    width="stretch",
                )

            st.markdown("**Ranked Pairwise Interactions & Explainability**")
            for row in interactions:
                da = row["drug_a"]["name"]
                db = row["drug_b"]["name"]
                prob = float(row["probability"])
                is_alert = bool(row["alert"])
                sev = row.get("severity", {})
                expl = row.get("explanation", {})
                status_badge = "ALERT" if is_alert else "Below Threshold"

                with st.expander(
                    f"{status_badge} · {_escape_caption(da)} + {_escape_caption(db)} — "
                    f"p = {prob:.4f} (Tanimoto: {row.get('tanimoto_similarity', 0.0):.4f})",
                    expanded=is_alert,
                ):
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Interaction Probability", f"{prob:.4f}")
                    c2.metric("Tanimoto Similarity", f"{float(row.get('tanimoto_similarity', 0.0)):.4f}")
                    c3.metric("Exploratory Severity", sev.get("label", "Exploratory"))

                    sev_probs = sev.get("probabilities", [])
                    if len(sev_probs) == 3:
                        st.caption(
                            f"Exploratory severity class probs [Low/Mild, Moderate, Severe]: "
                            f"{sev_probs[0]:.4f}, {sev_probs[1]:.4f}, {sev_probs[2]:.4f}"
                        )

                    smi_a = row.get("drug_a", {}).get("smiles")
                    smi_b = row.get("drug_b", {}).get("smiles")
                    img_a, img_b, n_shared_bits = render_pair_structure_images(smi_a, smi_b)
                    if img_a is not None or img_b is not None:
                        st.markdown("**2D Structures & Shared Radius-2 Substructure Highlight**")
                        st.caption(
                            f"Shared radius-2 Morgan bits: **{n_shared_bits}** "
                            "(structural motif overlap heuristic—not a proven biological binding site)."
                        )
                        sc1, sc2 = st.columns(2)
                        if img_a is not None:
                            sc1.image(
                                img_a,
                                caption=f"{_escape_caption(da)} (`{smi_a or ''}`)",
                                width="stretch",
                            )
                        if img_b is not None:
                            sc2.image(
                                img_b,
                                caption=f"{_escape_caption(db)} (`{smi_b or ''}`)",
                                width="stretch",
                            )

                    mol_a_obj = Chem.MolFromSmiles(smi_a) if smi_a else None
                    mol_b_obj = Chem.MolFromSmiles(smi_b) if smi_b else None
                    if mol_a_obj is not None and mol_b_obj is not None:
                        hl_a, hl_b, n_shared_3d = _get_shared_r2_atoms(mol_a_obj, mol_b_obj)
                        st.markdown("**Interactive 3D Conformers (Cursor Rotation)**")
                        st.caption(
                            f"Red atoms = {n_shared_3d} shared radius-2 Morgan motif bit(s) on RDKit MMFF 3D "
                            "conformers (structural overlap heuristic; PairDecoder does not run 3D reaction/docking simulation)."
                        )
                        c3d_1, c3d_2 = st.columns(2)
                        with c3d_1:
                            render_3d_viewer_component(da, smi_a, hl_a)
                        with c3d_2:
                            render_3d_viewer_component(db, smi_b, hl_b)

                    top_dims = expl.get("top_embedding_dims", [])
                    if top_dims:
                        st.markdown("**Top Gated Embedding Dimensions (`explain_gate`)**")
                        st.dataframe(pd.DataFrame(top_dims), width="stretch", hide_index=True)

                    st.caption(
                        f"Sources: `{row['drug_a'].get('source')}` (cold={row['drug_a'].get('is_cold_drug')}) "
                        f"× `{row['drug_b'].get('source')}` (cold={row['drug_b'].get('is_cold_drug')})"
                    )

    with tab_bench:
        st.subheader("Saved Evaluation & Ablation Benchmarks (`results/ablation.json`)")
        report = load_ablation_report()
        if not report:
            st.info("No `results/ablation.json` found yet. Run `python evaluate.py` to generate benchmark metrics.")
        else:
            st.caption(f"Generated at: `{report.get('generated_at', 'N/A')}` · Device: `{report.get('device', 'N/A')}`")
            ablations = report.get("ablations", {})
            summary_rows = []
            for mode, data in ablations.items():
                cold_ov = data.get("cold_start", {}).get("overall", {})
                cold_sev = data.get("cold_start", {}).get("severity", {})
                warm_ov = data.get("warm_start", {}).get("overall", {})
                slices = data.get("cold_start", {}).get("slices", {})
                summary_rows.append(
                    {
                        "Mode": mode,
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