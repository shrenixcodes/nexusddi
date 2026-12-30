"""Explainability (XAI) analysis for NEXUSDDI.

Produces:
  - Top Logistic Regression feature / projected fingerprint-bit attributions
  - Pairwise structural XAI (shared radius-2 Morgan motifs) for an alert pair
    (Aspirin + Ibuprofen) and a clear control pair (cid000000158 + cid000000298)
  - Model-level attribution from PairDecoder (input-gradient x input, explain_gate)
  - 2D RDKit highlight PNGs when RDKit drawing works

Saves results/sir_review_suite/xai_summary.json and highlight PNGs.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

from scripts.suite_common import (
    CKPT_DIR,
    OUT_DIR,
    SplitBundle,
    compute_encoder_parts,
    device,
    load_models_from_checkpoint,
    make_mode_embedding,
    pair_extra_features,
    save_json,
    set_seed,
)

try:
    from PIL import Image
    _HAS_PIL = True
except Exception:  # pragma: no cover
    _HAS_PIL = False


def safe_float(x) -> float:
    x = float(x)
    return x if np.isfinite(x) else 0.0


def load_pair_dataset_info():
    pairs = torch.load(ROOT / "data" / "processed" / "pairs.pt", map_location="cpu", weights_only=False)
    smiles_map = json.loads((ROOT / "data" / "processed" / "smiles_map.json").read_text(encoding="utf-8"))
    drug_ids = list(pairs["drug_ids"])
    pos = {tuple(sorted((int(a), int(b)))) for a, b in pairs["pos"]}
    neg = {tuple(sorted((int(a), int(b)))) for a, b in pairs["neg"]}
    return pairs, smiles_map, drug_ids, pos, neg


def lr_attribution():
    art = joblib.load(OUT_DIR / "lr_baseline_artifacts.joblib")
    model = art["model"]
    scaler = art["scaler"]
    names = art["feature_names"]
    coef = model.coef_[0]
    components = art["svd_components"]  # [64, 2221]
    n_svd = int(art["n_svd"])
    desc_names = art["desc_names"]

    # SHAP-style linear attribution on cold test pairs (mean |coef * standardised x|)
    from baselines.lr_baseline import build_lr_pair_features

    bundle = SplitBundle(seed=0, warm_seed=42)
    X, _ = build_lr_pair_features(bundle, components, bundle.test_cold_pairs)
    Xs = scaler.transform(X)
    contributions = Xs * coef[None, :]
    mean_abs = np.mean(np.abs(contributions), axis=0)

    order = np.argsort(np.abs(coef))[::-1][:20]
    top_coef = [
        {
            "feature": names[i],
            "standardized_coef": safe_float(coef[i]),
            "std_scale": safe_float(scaler.scale_[i]),
            "mean_abs_linear_attribution_cold_test": safe_float(mean_abs[i]),
        }
        for i in order
    ]

    # Named non-SVD features (descriptors + pairwise chemistry terms)
    non_svd_idx = [i for i, n in enumerate(names) if not n.startswith("svd_")]
    non_svd_order = sorted(non_svd_idx, key=lambda i: abs(coef[i]), reverse=True)
    top_named = [
        {
            "feature": names[i],
            "standardized_coef": safe_float(coef[i]),
            "coef_per_raw_unit": safe_float(coef[i] / scaler.scale_[i]),
            "mean_abs_linear_attribution_cold_test": safe_float(mean_abs[i]),
        }
        for i in non_svd_order[:20]
    ]

    # Project additive SVD branch coefficients back to original RDKit feature bits
    scale = scaler.scale_
    eff_sum = coef[:n_svd] / scale[:n_svd]
    orig_weight = eff_sum @ components  # [2221]
    base_dim = int(art["base_dim"])

    def bit_name(idx: int) -> str:
        if idx < 1024:
            return f"Morgan_r2_bit_{idx}"
        if idx < 2048:
            return f"Morgan_r3_bit_{idx - 1024}"
        if idx < 2215:
            return f"MACCS_bit_{idx - 2048}"
        if idx - 2215 < len(desc_names):
            return f"Descriptor_{desc_names[idx - 2215]}"
        return f"Feature_{idx}"

    bit_order = np.argsort(np.abs(orig_weight))[::-1][:20]
    top_bits = [
        {
            "feature": bit_name(int(i)),
            "source_index": int(i),
            "projected_weight_additive_svd_branch": safe_float(orig_weight[i]),
        }
        for i in bit_order
    ]

    return {
        "n_features": int(len(names)),
        "top_standardized_coefficients": top_coef,
        "top_named_non_svd_coefficients": top_named,
        "top_projected_original_fingerprint_descriptor_weights": top_bits,
        "caveat": (
            "LR features use 64-D TruncatedSVD of 2221-D RDKit features plus descriptor/pairwise terms. "
            "Original-bit weights are exact for the additive SVD branch (z_a + z_b); absdiff/product branches "
            "are non-linear and are represented via their linear feature importance above."
        ),
    }


def motif_smiles(mol, bit_info, bit):
    frags = []
    for atom_idx, radius in bit_info[bit]:
        if radius == 0:
            frags.append(mol.GetAtomWithIdx(atom_idx).GetSymbol())
        else:
            env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom_idx)
            if env:
                try:
                    submol = Chem.PathToSubmol(mol, env)
                    frags.append(Chem.MolToSmiles(submol))
                except Exception:
                    frags.append(f"env_radius{radius}_atom{atom_idx}")
    seen = []
    for f in frags:
        if f not in seen:
            seen.append(f)
    return seen


def motif_atoms(mol, bit_info, bit):
    atoms = set()
    max_r = 0
    for atom_idx, radius in bit_info[bit]:
        max_r = max(max_r, int(radius))
        atoms.add(int(atom_idx))
        if radius > 0:
            env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom_idx)
            for b_idx in env:
                bond = mol.GetBondWithIdx(int(b_idx))
                atoms.add(int(bond.GetBeginAtomIdx()))
                atoms.add(int(bond.GetEndAtomIdx()))
    return atoms, max_r


def draw_highlighted_pair(mol_a, mol_b, hi_a, hi_b, label_a, label_b, out_path: Path):
    if not _HAS_PIL:
        return False
    try:
        def draw_one(mol, hi, label):
            d = rdMolDraw2D.MolDraw2DCairo(560, 430)
            d.drawOptions().clearBackground = True
            rdMolDraw2D.PrepareAndDrawMolecule(
                d, mol,
                highlightAtoms=sorted(hi),
                highlightAtomColors={a: (1.0, 0.45, 0.0) for a in hi},
                highlightBonds=[],
                legend=label,
            )
            d.FinishDrawing()
            return Image.open(io.BytesIO(d.GetDrawingText())).convert("RGB")

        im_a = draw_one(mol_a, hi_a, label_a)
        im_b = draw_one(mol_b, hi_b, label_b)
        canvas = Image.new("RGB", (im_a.width + im_b.width, max(im_a.height, im_b.height)), "white")
        canvas.paste(im_a, (0, 0))
        canvas.paste(im_b, (im_a.width, 0))
        canvas.save(out_path)
        return True
    except Exception as exc:  # pragma: no cover
        print(f"[xai] RDKit drawing failed for {out_path}: {exc}")
        return False


def structural_xai_for_pair(cid_a, cid_b, name, pair_label_note, drug_ids, smiles_map, out_path):
    idx_a = drug_ids.index(cid_a)
    idx_b = drug_ids.index(cid_b)
    smi_a, smi_b = smiles_map[cid_a], smiles_map[cid_b]
    mol_a, mol_b = Chem.MolFromSmiles(smi_a), Chem.MolFromSmiles(smi_b)
    gen = rdFingerprintGenerator_GetMorgan()

    bit_info_a, bit_info_b = {}, {}
    fp_a = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol_a, 2, nBits=2048, bitInfo=bit_info_a)
    fp_b = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol_b, 2, nBits=2048, bitInfo=bit_info_b)
    shared = sorted(set(bit_info_a.keys()) & set(bit_info_b.keys()))
    tanimoto = float(DataStructs.TanimotoSimilarity(fp_a, fp_b))

    motif_rows = []
    hi_a, hi_b = set(), set()
    for bit in shared:
        smiles_list_a = motif_smiles(mol_a, bit_info_a, bit)
        smiles_list_b = motif_smiles(mol_b, bit_info_b, bit)
        atoms_a, max_r_a = motif_atoms(mol_a, bit_info_a, bit)
        atoms_b, max_r_b = motif_atoms(mol_b, bit_info_b, bit)
        motif_rows.append(
            {
                "bit": int(bit),
                "max_radius": int(max(max_r_a, max_r_b)),
                "motif_smiles_drug_a": smiles_list_a[:3],
                "motif_smiles_drug_b": smiles_list_b[:3],
                "n_atoms_a": int(len(atoms_a)),
                "n_atoms_b": int(len(atoms_b)),
            }
        )
        # highlight union of all shared motif atoms
        hi_a |= atoms_a
        hi_b |= atoms_b
    motif_rows.sort(key=lambda r: (r["max_radius"], len(r["motif_smiles_drug_a"])), reverse=True)
    top_motifs = motif_rows[:12]

    drew = draw_highlighted_pair(
        mol_a, mol_b, hi_a, hi_b,
        f"{cid_a} ({name.split(' + ')[0]})",
        f"{cid_b} ({name.split(' + ')[1]})",
        out_path,
    )

    return {
        "pair_name": name,
        "drug_ids": [cid_a, cid_b],
        "graph_indices": [int(idx_a), int(idx_b)],
        "smiles": [smi_a, smi_b],
        "dataset_label_note": pair_label_note,
        "tanimoto_morgan_r2_2048": tanimoto,
        "n_shared_radius2_bits": int(len(shared)),
        "shared_radius2_motifs_top": top_motifs,
        "highlight_atoms": {"drug_a": sorted(hi_a), "drug_b": sorted(hi_b)},
        "highlight_png": str(out_path.relative_to(ROOT)),
        "png_generated": bool(drew),
    }


def rdFingerprintGenerator_GetMorgan():
    # Placeholder kept for clarity; we use GetMorganFingerprintAsBitVect directly.
    return None


def model_level_attribution(bundle, dev, pairs_to_explain, drug_ids):
    mol_enc, kg_enc, decoder, ckpt = load_models_from_checkpoint(
        CKPT_DIR / "model.pt", bundle.kg, bundle.n_drugs, bundle.chem_dim, dev
    )
    zg, zk = compute_encoder_parts(mol_enc, kg_enc, bundle, dev)
    emb = make_mode_embedding(zg, zk, "hybrid_fusion")
    tan = bundle.tanimoto_cpu.to(dev)
    mw = bundle.max_warm_cpu.to(dev)
    t5 = bundle.top5_warm_cpu.to(dev)

    out_all = {}
    for item in pairs_to_explain:
        cid_a, cid_b = item["drug_ids"]
        a, b = drug_ids.index(cid_a), drug_ids.index(cid_b)
        pair_t = torch.tensor([[a, b]], dtype=torch.long)
        extra = pair_extra_features(pair_t, tan, mw, t5, dev)
        za = emb[a].detach().clone().unsqueeze(0).requires_grad_(True)
        zb = emb[b].detach().clone().unsqueeze(0).requires_grad_(True)
        decoder.zero_grad(set_to_none=True)
        out = decoder(za, zb, extra_feat=extra)
        logit = out["logit"]
        grad_logit_za, grad_logit_zb = torch.autograd.grad(logit.sum(), [za, zb])
        prob = float(out["prob"].detach().cpu().item())
        logit_val = float(logit.detach().cpu().item())
        p_deriv = prob * (1.0 - prob)
        grad_prob_za = p_deriv * grad_logit_za.detach()
        grad_prob_zb = p_deriv * grad_logit_zb.detach()
        attr_za = grad_prob_za * za.detach()
        attr_zb = grad_prob_zb * zb.detach()
        gate = out["explain_gate"].detach().cpu().numpy().reshape(-1)  # [512]
        dim = emb.shape[1]
        half = dim // 2

        def l2(t):
            return float(t.detach().norm(2).cpu().item())

        attr_sum = (attr_za + attr_zb).detach().cpu().numpy().reshape(-1)
        attr_abs = np.abs(attr_sum)
        top_dims = np.argsort(attr_abs)[::-1][:10]
        gate_gated = gate * attr_abs
        top_gated = np.argsort(gate_gated)[::-1][:10]

        out_all[item["pair_name"]] = {
            "drug_ids": [cid_a, cid_b],
            "graph_indices": [int(a), int(b)],
            "is_positive_label_from_dataset": item.get("is_positive"),
            "predicted_prob": safe_float(prob),
            "predicted_logit": safe_float(logit_val),
            "grad_logit_l2": {
                "drug_a": safe_float(l2(grad_logit_za)),
                "drug_b": safe_float(l2(grad_logit_zb)),
                "combined": safe_float((grad_logit_za.detach() ** 2).sum().add((grad_logit_zb.detach() ** 2).sum()).sqrt().cpu().item()),
            },
            "grad_prob_l2_dy_dz": {
                "drug_a": safe_float(l2(grad_prob_za)),
                "drug_b": safe_float(l2(grad_prob_zb)),
                "combined": safe_float(
                    ((grad_prob_za ** 2).sum() + (grad_prob_zb ** 2).sum()).sqrt().cpu().item()
                ),
            },
            "grad_x_input_attribution_l2": {
                "drug_a_gat": safe_float(attr_za[0, :half].detach().norm(2).cpu().item()),
                "drug_a_rgcn": safe_float(attr_za[0, half:].detach().norm(2).cpu().item()),
                "drug_b_gat": safe_float(attr_zb[0, :half].detach().norm(2).cpu().item()),
                "drug_b_rgcn": safe_float(attr_zb[0, half:].detach().norm(2).cpu().item()),
                "combined": safe_float(
                    ((attr_za ** 2).sum() + (attr_zb ** 2).sum()).sqrt().cpu().item()
                ),
            },
            "explain_gate": {
                "mean": safe_float(gate.mean()),
                "std": safe_float(gate.std()),
                "min": safe_float(gate.min()),
                "max": safe_float(gate.max()),
                "l2": safe_float(np.linalg.norm(gate)),
                "gat_half_mean": safe_float(gate[:half].mean()),
                "rgcn_half_mean": safe_float(gate[half:].mean()),
                "top_dims": [
                    {"dim": int(d), "gate_value": safe_float(gate[d])}
                    for d in np.argsort(gate)[::-1][:10]
                ],
            },
            "top_attribution_dims": [
                {
                    "dim": int(d),
                    "attribution": safe_float(attr_sum[d]),
                    "gate_value": safe_float(gate[d]),
                    "modality": "GAT" if d < half else "RGCN",
                    "gated_importance": safe_float(gate_gated[d]),
                }
                for d in top_dims
            ],
            "top_gated_dims": [
                {
                    "dim": int(d),
                    "gated_importance": safe_float(gate_gated[d]),
                    "attribution": safe_float(attr_sum[d]),
                    "gate_value": safe_float(gate[d]),
                    "modality": "GAT" if d < half else "RGCN",
                }
                for d in top_gated
            ],
        }
    return out_all


def main():
    set_seed(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = device()
    pairs, smiles_map, drug_ids, pos, neg = load_pair_dataset_info()

    # Identify pairs
    cid_asp, cid_ibu = "cid000002244", "cid000003672"
    cid_a, cid_b = "cid000000158", "cid000000298"

    def label_info(cid_x, cid_y):
        a, b = drug_ids.index(cid_x), drug_ids.index(cid_y)
        key = (min(a, b), max(a, b))
        if key in pos:
            return "positive DDI (in pairs['pos'])", True
        if key in neg:
            return "negative pair (in pairs['neg'])", False
        return "not listed in pairs['pos']/pairs['neg'] (clear/unlabelled negative control; absent from sampled pairs)", False

    alert_note, alert_label = label_info(cid_asp, cid_ibu)
    clear_note, clear_label = label_info(cid_a, cid_b)

    # Split membership note
    import random
    cold_sorted = sorted(int(d) for d in pairs["cold_drugs"])
    rng = random.Random(0)
    cs = cold_sorted.copy()
    rng.shuffle(cs)
    n_val = max(1, int(round(len(cs) * 0.25)))
    val_cold, test_cold = set(cs[:n_val]), set(cs[n_val:])

    def split_note(idx):
        if idx in val_cold:
            return "val_cold"
        if idx in test_cold:
            return "test_cold"
        return "warm"

    alert_struct = structural_xai_for_pair(
        cid_asp, cid_ibu, "Aspirin + Ibuprofen", alert_note,
        drug_ids, smiles_map, OUT_DIR / "xai_aspirin_ibuprofen.png",
    )
    alert_struct["split_membership"] = [split_note(drug_ids.index(cid_asp)), split_note(drug_ids.index(cid_ibu))]
    clear_struct = structural_xai_for_pair(
        cid_a, cid_b, "cid000000158 + cid000000298", clear_note,
        drug_ids, smiles_map, OUT_DIR / "xai_cid000000158_cid000000298.png",
    )
    clear_struct["split_membership"] = [split_note(drug_ids.index(cid_a)), split_note(drug_ids.index(cid_b))]

    print(f"[xai] alert pair shared radius-2 bits: {alert_struct['n_shared_radius2_bits']} tanimoto={alert_struct['tanimoto_morgan_r2_2048']:.4f}")
    print(f"[xai] clear pair shared radius-2 bits: {clear_struct['n_shared_radius2_bits']} tanimoto={clear_struct['tanimoto_morgan_r2_2048']:.4f}")

    bundle = SplitBundle(seed=0, warm_seed=42)
    model_attr = model_level_attribution(
        bundle, dev,
        [
            {"pair_name": "Aspirin + Ibuprofen", "drug_ids": [cid_asp, cid_ibu], "is_positive": alert_label},
            {"pair_name": "cid000000158 + cid000000298", "drug_ids": [cid_a, cid_b], "is_positive": clear_label},
        ],
        drug_ids,
    )
    for k, v in model_attr.items():
        print(f"[xai] model attribution {k}: prob={v['predicted_prob']:.4f} gate_mean={v['explain_gate']['mean']:.4f}")

    ckpt_path = CKPT_DIR / "model.pt"
    ckpt_raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_config = ckpt_raw.get("config", {}) or {}
    ckpt_metrics = ckpt_raw.get("metrics", {}) or {}
    mixed_path = CKPT_DIR / "model_mixed_crossdb.pt"

    def _sha256(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    provenance = {
        "path": "checkpoints/model.pt",
        "sha256": _sha256(ckpt_path),
        "size_bytes": int(ckpt_path.stat().st_size),
        "config": {
            "drug_dim": ckpt_config.get("drug_dim"),
            "chem_dim": ckpt_config.get("chem_dim"),
            "n_drugs": ckpt_config.get("n_drugs"),
            "n_relations": ckpt_config.get("n_relations"),
            "threshold": ckpt_config.get("threshold"),
        },
        "metrics": {
            "best_epoch": ckpt_metrics.get("best_epoch"),
            "test_cold_auc": ckpt_metrics.get("test_cold_auc"),
            "test_cold_auprc": ckpt_metrics.get("test_cold_auprc"),
            "val_selected_threshold": ckpt_metrics.get("val_selected_threshold"),
        },
        "model_level_attribution_loaded_from_this_checkpoint": True,
        "mixed_checkpoint_separate": (
            {
                "path": "checkpoints/model_mixed_crossdb.pt",
                "sha256": _sha256(mixed_path),
                "used_by_xai": False,
            }
            if mixed_path.exists()
            else None
        ),
    }

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": "checkpoints/model.pt",
        "checkpoint_provenance": provenance,
        "logistic_regression": lr_attribution(),
        "pairwise_structural_xai": {
            "alert_pair": alert_struct,
            "clear_pair": clear_struct,
        },
        "model_level_attribution": model_attr,
        "notes": [
            "Alert pair Aspirin+Ibuprofen is a positive BioSNAP DDI pair; clear pair cid000000158+cid000000298 is not in the positive set and absent from sampled neg list.",
            "Structural motifs are shared radius-2 Morgan fingerprint bits (2048-bit folded) with fragment SMILES decoded from RDKit bitInfo.",
            "2D highlight PNGs show shared radius-2 Morgan substructures only (structure-only visual similarity cue), not model saliency or a confirmed binding site.",
            "Model-level attribution uses gradient of predicted probability wrt drug embeddings (gradient x input) and the PairDecoder explain_gate on the frozen hybrid checkpoint checkpoints/model.pt (SHA256 above).",
            "The separate mixed cross-DB checkpoint checkpoints/model_mixed_crossdb.pt is not used for these XAI explanations.",
            "3D RDKit conformers shown in the dashboard are structure-only visualizations (MMFF embedding); they are not model inputs or attributions.",
        ],
    }
    save_json(OUT_DIR / "xai_summary.json", summary)
    print(f"[saved] {OUT_DIR / 'xai_summary.json'}")


if __name__ == "__main__":
    main()
