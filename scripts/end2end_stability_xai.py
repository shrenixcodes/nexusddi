"""True end-to-end Jacobian stability and input-attribution XAI for Phase 2 variants.

Unlike the earlier decoder/embedding-space surrogate proxies, this script loads
the real Phase 2 ``mol_encoder`` / ``kg_encoder`` / ``decoder`` weights and
backpropagates through the complete forward pipeline:

    pair chemistry features + molecular graphs + KG initial embeddings
        -> MolGATEncoder / KGRGCNEncoder -> PairDecoder -> logit/probability

Outputs (written under ``results/phase2/sir_checklist/`` by default):
  - ``jacobian_stability_end2end.csv``
  - ``xai_attribution_end2end.csv``
  - ``xai_attribution_end2end.png``
  - ``stability_xai_end2end_details.json`` (metadata + raw summaries)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data

from scripts.phase2_common import (
    SIR_DIR,
    encode_all_drugs,
    load_ablation_data,
    load_cache,
    load_variant_bundle,
    predict_pairs,
    sample_stratified_indices,
)

DIAG_BASIS = "end_to_end_true_model_autograd_through_mol_and_kg_encoders_and_decoder"

# Proxy modality (from existing xai_attribution.csv) that is conceptually closest
# to each end-to-end input space. Used only for provenance/comparison text.
PROXY_MAP = {
    "mol_graph_input_feat": "mol_graph_h_s",
    "chem_rdkit_feat_total": "chem_rdkit_feat",
    "mol_chem_rdkit_feat": "chem_rdkit_feat",
    "kg_chem_rdkit_prior": "kg_embed_h_kg",
    "kg_embedding_init_drug_rows": "kg_embed_h_kg",
    "kg_embedding_init_table_all_nodes": "kg_embed_h_kg",
    "pair_extra_features": None,
}


def _summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)) if arr.size else float("nan"),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)) if arr.size else float("nan"),
        "p95": float(np.percentile(arr, 95)) if arr.size else float("nan"),
        "max": float(np.max(arr)) if arr.size else float("nan"),
        "min": float(np.min(arr)) if arr.size else float("nan"),
    }


def _stripped_graph(g: Data) -> Data:
    return Data(
        x=g.x.detach().float().clone(),
        edge_index=g.edge_index.detach().long().clone(),
        edge_attr=g.edge_attr.detach().float().clone(),
        has_structure=g.has_structure.detach().clone(),
    )


def analyze_variant(
    variant: str,
    data: dict[str, Any],
    graphs_full: list[Data],
    feat: dict[str, np.ndarray],
    dev: torch.device,
    n_probes: int,
    probe_seed: int,
    fd_eps: float,
    n_fd: int | None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    bundle = load_variant_bundle(variant, data, graphs_full, feat, dev)
    n_drugs = bundle["n_drugs"]
    use_gating = bundle["use_gating"]
    mol_enc = bundle["mol_enc"]
    kg_enc = bundle["kg_enc"]
    decoder = bundle["decoder"]
    kg = bundle["kg"]

    cold_pairs = data["cold_test_pairs"].clone().long()
    cold_y = np.asarray(data["cold_test_y"]).astype(np.int64)
    sel = sample_stratified_indices(cold_y, n_probes, seed=probe_seed)
    # Deterministic pair list (same for all variants since splits are shared).
    pair_indices = sel.tolist()

    base_chem = torch.from_numpy(bundle["features"]).float().to(dev)
    kg_ei = kg["edge_index"].long().to(dev)
    kg_et = kg["edge_type"].long().to(dev)
    has_structure_t = bundle["has_structure_t"] if use_gating else None
    all_cold_mask = bundle["all_cold_mask"]

    per_pair: list[dict[str, Any]] = []
    fd_rel_errors: list[float] = []
    fd_abs_errors: list[float] = []

    for probe_rank, pair_idx in enumerate(pair_indices):
        a = int(cold_pairs[pair_idx, 0].item())
        b = int(cold_pairs[pair_idx, 1].item())
        y_true = int(cold_y[pair_idx])
        if a >= n_drugs or b >= n_drugs:
            raise RuntimeError(f"Pair index out of range for variant {variant}: {(a, b)} vs n_drugs={n_drugs}")

        g_a = _stripped_graph(bundle["graphs"][a])
        g_b = _stripped_graph(bundle["graphs"][b])
        batch = Batch.from_data_list([g_a, g_b])
        x_base = batch.x.detach().float().to(dev)
        ei = batch.edge_index.long().to(dev)
        ea = batch.edge_attr.float().to(dev)
        batch_vec = batch.batch.long().to(dev)
        has_st_pair = batch.has_structure.view(-1).to(dev) if use_gating else None
        idx_pair = torch.tensor([a, b], dtype=torch.long, device=dev)

        chem_input = torch.from_numpy(bundle["features"][[a, b]]).float().to(dev)
        extra_input = torch.stack(
            [
                bundle["tan_dev"][a, b],
                torch.minimum(bundle["mw_dev"][a], bundle["mw_dev"][b]),
                torch.maximum(bundle["mw_dev"][a], bundle["mw_dev"][b]),
                torch.minimum(bundle["t5_dev"][a], bundle["t5_dev"][b]),
                torch.maximum(bundle["t5_dev"][a], bundle["t5_dev"][b]),
            ]
        )

        def forward_pair(
            x_val: torch.Tensor,
            chem_mol_val: torch.Tensor,
            chem_kg_val: torch.Tensor,
            extra_val: torch.Tensor,
            need_emb_grad: bool = False,
        ):
            chem_kg_full = base_chem.index_copy(0, idx_pair, chem_kg_val)
            zg = mol_enc(
                x_val,
                ei,
                ea,
                batch_vec,
                chem_feat=chem_mol_val,
                has_structure=has_st_pair,
            )
            zk_all = kg_enc(
                kg_ei,
                kg_et,
                drug_chem_feat=chem_kg_full,
                id_dropout=0.0,
                cold_mask=all_cold_mask,
                has_structure=has_structure_t,
            )
            zk = zk_all.index_select(0, idx_pair)
            emb = torch.cat([zg, zk], dim=-1)
            out = decoder(emb[0:1], emb[1:2], extra_feat=extra_val.unsqueeze(0))
            return out["logit"].squeeze(), out["prob"].squeeze()

        x_leaf = x_base.detach().clone().requires_grad_(True)
        chem_mol_leaf = chem_input.detach().clone().requires_grad_(True)
        chem_kg_leaf = chem_input.detach().clone().requires_grad_(True)
        extra_leaf = extra_input.detach().clone().requires_grad_(True)

        logit, prob = forward_pair(x_leaf, chem_mol_leaf, chem_kg_leaf, extra_leaf)
        grads = torch.autograd.grad(
            logit,
            [
                x_leaf,
                chem_mol_leaf,
                chem_kg_leaf,
                extra_leaf,
                kg_enc.emb.weight,
            ],
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )
        g_x, g_chem_mol, g_chem_kg, g_extra, g_emb = grads
        g_chem_total = g_chem_mol + g_chem_kg  # chain rule for shared chemistry input
        p_val = float(prob.detach().cpu().item())
        logit_val = float(logit.detach().cpu().item())

        # Jacobian spectral norm for scalar output = L2 norm of gradient.
        norm_chem = float(torch.linalg.vector_norm(g_chem_total.detach()).item())
        norm_graph = float(torch.linalg.vector_norm(g_x.detach()).item())
        norm_extra = float(torch.linalg.vector_norm(g_extra.detach()).item())
        norm_full = float(np.sqrt(norm_chem**2 + norm_graph**2 + norm_extra**2))
        norm_prob = abs(p_val * (1.0 - p_val)) * norm_full

        # Gradient x input attributions (mean absolute elementwise over the modality tensor).
        attr_x = (g_x.detach() * x_base)
        attr_chem_mol = (g_chem_mol.detach() * chem_input)
        attr_chem_kg = (g_chem_kg.detach() * chem_input)
        attr_chem_total = (g_chem_total.detach() * chem_input)
        attr_extra = (g_extra.detach() * extra_input)

        emb_weight_val = kg_enc.emb.weight.detach()
        emb_input_eff = emb_weight_val.clone()
        cold_pair = all_cold_mask.index_select(0, idx_pair)
        emb_input_eff[idx_pair] = torch.where(
            cold_pair.unsqueeze(-1), torch.zeros_like(emb_input_eff[idx_pair]), emb_input_eff[idx_pair]
        )
        g_emb_detached = g_emb.detach()
        attr_emb_rows = g_emb_detached.index_select(0, idx_pair) * emb_input_eff.index_select(0, idx_pair)
        attr_emb_table = g_emb_detached * emb_weight_val

        rec: dict[str, Any] = {
            "probe_rank": probe_rank,
            "pair_idx": int(pair_idx),
            "drug_a": a,
            "drug_b": b,
            "y_true": y_true,
            "prob": p_val,
            "logit": logit_val,
            "jac_spectral_logit_chem": norm_chem,
            "jac_spectral_logit_graph": norm_graph,
            "jac_spectral_logit_extra": norm_extra,
            "jac_spectral_logit_full": norm_full,
            "jac_spectral_prob_full": norm_prob,
            "xai_mol_graph_input_feat": float(attr_x.abs().mean().item()),
            "xai_mol_chem_rdkit_feat": float(attr_chem_mol.abs().mean().item()),
            "xai_kg_chem_rdkit_prior": float(attr_chem_kg.abs().mean().item()),
            "xai_chem_rdkit_feat_total": float(attr_chem_total.abs().mean().item()),
            "xai_kg_embedding_init_drug_rows": float(attr_emb_rows.abs().mean().item()),
            "xai_kg_embedding_init_table_all_nodes": float(attr_emb_table.abs().mean().item()),
            "xai_pair_extra_features": float(attr_extra.abs().mean().item()),
        }

        # Finite-difference directional derivative check in pair chemistry input space.
        if n_fd is None or probe_rank < n_fd:
            rng = np.random.default_rng(probe_seed + 1000 + probe_rank)
            d_np = rng.standard_normal(chem_input.numel()).astype(np.float32)
            d_np = d_np / max(float(np.linalg.norm(d_np)), 1e-12)
            d = torch.from_numpy(d_np.reshape(chem_input.shape)).to(dev)
            with torch.no_grad():
                logit_p, _ = forward_pair(
                    x_base,
                    chem_input + fd_eps * d,
                    chem_input + fd_eps * d,
                    extra_input,
                )
                logit_m, _ = forward_pair(
                    x_base,
                    chem_input - fd_eps * d,
                    chem_input - fd_eps * d,
                    extra_input,
                )
            fd_val = float((logit_p - logit_m).item() / (2.0 * float(fd_eps)))
            analytic_val = float(torch.sum(g_chem_total.detach() * d).item())
            abs_err = abs(fd_val - analytic_val)
            rel_err = abs_err / max(abs(analytic_val), 1e-8)
            fd_rel_errors.append(rel_err)
            fd_abs_errors.append(abs_err)
            rec["fd_analytic"] = analytic_val
            rec["fd_numeric"] = fd_val
            rec["fd_abs_error"] = abs_err
            rec["fd_rel_error"] = rel_err
        per_pair.append(rec)

    # Aggregate summaries
    jac_cols = [
        "jac_spectral_logit_chem",
        "jac_spectral_logit_graph",
        "jac_spectral_logit_extra",
        "jac_spectral_logit_full",
        "jac_spectral_prob_full",
    ]
    jac_summary = {c: _summarize([r[c] for r in per_pair]) for c in jac_cols}
    xai_cols = [c for c in per_pair[0].keys() if c.startswith("xai_")]
    xai_summary = {c: _summarize([r[c] for r in per_pair]) for c in xai_cols}
    fd_summary = {
        "n_evaluated": len(fd_rel_errors),
        "eps": float(fd_eps),
        "rel_error": _summarize(fd_rel_errors),
        "abs_error": _summarize(fd_abs_errors),
    }

    details = {
        "variant": variant,
        "variant_full": bundle["variant_full"],
        "checkpoint": str(bundle["ckpt_path"].relative_to(ROOT)),
        "n_drugs": n_drugs,
        "n_relations": int(kg["num_relations"]),
        "use_missing_modality": use_gating,
        "reverse_relation_ids": bundle["reverse_map"],
        "probe_protocol": {
            "split": "biosnap_cold_test",
            "evaluation_cold_mask": "all_cold_mask (val_cold + test_cold BioSNAP drugs)",
            "n_probes": len(per_pair),
            "pos_probes": int(sum(r["y_true"] == 1 for r in per_pair)),
            "neg_probes": int(sum(r["y_true"] == 0 for r in per_pair)),
            "selection": "deterministic stratified by label",
            "selection_seed": int(probe_seed),
        },
        "input_spaces": {
            "chem_pair": {"shape": [2, int(bundle["features"].shape[1])], "meaning": "shared RDKit+similarity feature rows for drug a,b, routed to both encoders"},
            "graph_node_feat": {"meaning": "flattened molecular graph node feature tensor for drug a,b through MolGATEncoder"},
            "kg_initial_embedding_table": {"shape": [int(kg["num_nodes"]), int(kg_enc.emb.weight.shape[1])], "meaning": "KG encoder initial node embedding table; cold BioSNAP drug rows zeroed per cold-mask protocol"},
            "extra_pair_features": {"shape": [5], "meaning": "[tanimoto(a,b), min/max max_warm, min/max top5_warm] into PairDecoder"},
        },
        "jacobian_definition": (
            "For scalar output s, the Jacobian spectral norm equals ||ds/dinput||_2. "
            "jac_spectral_logit_chem is ||d(logit)/d[chem_a,chem_b]||_2 via chain rule through both "
            "MolGATEncoder and KGRGCNEncoder chemistry paths; jac_spectral_logit_graph is for flattened "
            "pair molecular graph node features; jac_spectral_logit_full includes chem + graph + pair-extra "
            "inputs; jac_spectral_prob_full multiplies by p(1-p) for the probability output."
        ),
        "xai_definition": (
            "mean_abs_grad_x_input is mean |gradient_of_logit_wrt_input * input_value| over the modality "
            "tensor elements for each probe pair, then averaged across probes. "
            "chem_rdkit_feat_total uses the summed chemistry gradient across BOTH encoder branches "
            "(chain rule for the shared 2,223-d input); mol_chem_rdkit_feat and kg_chem_rdkit_prior are "
            "the branch-wise path decompositions."
        ),
        "jacobian": jac_summary,
        "xai": xai_summary,
        "finite_difference": fd_summary,
        "per_pair": per_pair,
    }
    xai_rows = []
    for c in xai_cols:
        modality = c[len("xai_"):]
        xai_rows.append(
            {
                "variant": variant,
                "modality": modality,
                "mean_abs_grad_x_input": xai_summary[c]["mean"],
                "std_across_probes": xai_summary[c]["std"],
                "p95_across_probes": xai_summary[c]["p95"],
                "max_across_probes": xai_summary[c]["max"],
                "n_pairs": len(per_pair),
                "aggregation": "mean_abs_elementwise_grad_x_input_then_mean_across_pairs",
                "diagnostic_basis": DIAG_BASIS,
            }
        )
    return details, pd.DataFrame(xai_rows)


def load_proxy_reference(sir_dir: Path) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    jac_path = sir_dir / "jacobian_stability.csv"
    xai_path = sir_dir / "xai_attribution.csv"
    jac_proxy = pd.read_csv(jac_path) if jac_path.exists() else None
    xai_proxy = pd.read_csv(xai_path) if xai_path.exists() else None
    return jac_proxy, xai_proxy


def plot_xai(xai_df: pd.DataFrame, out_png: Path, jac_df: pd.DataFrame | None = None) -> None:
    plot_modalities = [
        ("mol_graph_input_feat", "Mol graph node features"),
        ("mol_chem_rdkit_feat", "Mol RDKit chem branch"),
        ("kg_chem_rdkit_prior", "KG RDKit chem prior"),
        ("kg_embedding_init_drug_rows", "KG initial drug rows"),
        ("pair_extra_features", "Pair extra features"),
    ]
    variants = [v for v in ["a", "b", "c"] if v in set(xai_df["variant"])]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax = axes[0]
    x = np.arange(len(plot_modalities))
    width = 0.8 / max(len(variants), 1)
    colors = {"a": "#1f77b4", "b": "#ff7f0e", "c": "#2ca02c"}
    for vi, v in enumerate(variants):
        sub = xai_df[xai_df["variant"] == v].set_index("modality")
        vals = [float(sub.loc[m, "mean_abs_grad_x_input"]) if m in sub.index else np.nan for m, _ in plot_modalities]
        bars = ax.bar(x + (vi - (len(variants) - 1) / 2) * width, vals, width, label=f"variant {v}", color=colors[v])
        for bar, val in zip(bars, vals):
            if np.isfinite(val):
                ax.annotate(
                    f"{val:.2e}",
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    rotation=90,
                )
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in plot_modalities], rotation=15, ha="right")
    ax.set_ylabel("mean |grad(logit) x input|")
    ax.set_title("End-to-end input attribution (real encoders + decoder)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_ylim(bottom=0)

    ax2 = axes[1]
    if jac_df is not None and len(jac_df):
        xx = np.arange(len(jac_df))
        w = 0.36
        chem_vals = jac_df["jacobian_spectral_logit_chem_mean"].to_numpy()
        graph_vals = jac_df["jacobian_spectral_logit_graph_mean"].to_numpy()
        ax2.bar(xx - w / 2, chem_vals, w, label="chem path", color="#4C78A8")
        ax2.bar(xx + w / 2, graph_vals, w, label="graph path", color="#F58518")
        for xi, (cv, gv) in enumerate(zip(chem_vals, graph_vals)):
            ax2.annotate(f"{cv:.3f}", (xi - w / 2, cv), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
            ax2.annotate(f"{gv:.3f}", (xi + w / 2, gv), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
        ax2.set_xticks(xx)
        ax2.set_xticklabels([f"variant {v}" for v in jac_df["variant"]])
        ax2.set_ylabel("||d logit / d input||_2")
        ax2.set_title("End-to-end Jacobian spectral norm by input path")
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(fontsize=8)
        ax2.set_ylim(bottom=0)
    fig.suptitle("Phase 2 true end-to-end XAI and Jacobian stability (fixed BioSNAP cold-test probe batch)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end Jacobian stability & XAI for Phase 2 variants.")
    parser.add_argument("--variants", nargs="+", default=["a", "b", "c"], choices=["a", "b", "c"])
    parser.add_argument("--n-probes", type=int, default=50)
    parser.add_argument("--probe-seed", type=int, default=11)
    parser.add_argument("--n-fd", type=int, default=None, help="Number of probes for finite-difference check (default: all).")
    parser.add_argument("--fd-eps", type=float, default=1e-3)
    parser.add_argument("--out-dir", type=Path, default=SIR_DIR)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")

    graphs_full, feat = load_cache()
    data = load_ablation_data()
    jac_proxy, xai_proxy = load_proxy_reference(out_dir if (out_dir / "jacobian_stability.csv").exists() else SIR_DIR)

    all_details: dict[str, Any] = {}
    jac_rows: list[dict[str, Any]] = []
    xai_frames: list[pd.DataFrame] = []

    for variant in args.variants:
        print(f"[end2end] analyzing variant {variant} (n_probes={args.n_probes}) ...", flush=True)
        details, xai_variant = analyze_variant(
            variant,
            data,
            graphs_full,
            feat,
            dev,
            n_probes=int(args.n_probes),
            probe_seed=int(args.probe_seed),
            fd_eps=float(args.fd_eps),
            n_fd=args.n_fd,
        )
        all_details[variant] = {k: v for k, v in details.items() if k != "per_pair"}
        all_details[variant]["per_pair"] = details["per_pair"]
        xai_frames.append(xai_variant)
        jac = details["jacobian"]
        fd = details["finite_difference"]
        row: dict[str, Any] = {
            "variant": variant,
            "variant_full": details["variant_full"],
            "checkpoint": Path(details["checkpoint"]).name,
            "n_drugs": details["n_drugs"],
            "n_relations": details["n_relations"],
            "use_missing_modality": details["use_missing_modality"],
            "probe_split": "biosnap_cold_test",
            "n_probes": details["probe_protocol"]["n_probes"],
            "pos_probes": details["probe_protocol"]["pos_probes"],
            "neg_probes": details["probe_protocol"]["neg_probes"],
            "probe_seed": details["probe_protocol"]["selection_seed"],
            "jacobian_spectral_mean": jac["jac_spectral_logit_full"]["mean"],
            "jacobian_spectral_p95": jac["jac_spectral_logit_full"]["p95"],
            "jacobian_spectral_max": jac["jac_spectral_logit_full"]["max"],
            "jacobian_spectral_logit_chem_mean": jac["jac_spectral_logit_chem"]["mean"],
            "jacobian_spectral_logit_chem_p95": jac["jac_spectral_logit_chem"]["p95"],
            "jacobian_spectral_logit_chem_max": jac["jac_spectral_logit_chem"]["max"],
            "jacobian_spectral_logit_graph_mean": jac["jac_spectral_logit_graph"]["mean"],
            "jacobian_spectral_logit_graph_p95": jac["jac_spectral_logit_graph"]["p95"],
            "jacobian_spectral_logit_graph_max": jac["jac_spectral_logit_graph"]["max"],
            "jacobian_spectral_logit_extra_mean": jac["jac_spectral_logit_extra"]["mean"],
            "jacobian_spectral_prob_full_mean": jac["jac_spectral_prob_full"]["mean"],
            "jacobian_spectral_prob_full_p95": jac["jac_spectral_prob_full"]["p95"],
            "jacobian_spectral_prob_full_max": jac["jac_spectral_prob_full"]["max"],
            "finite_diff_eps": fd["eps"],
            "finite_diff_n": fd["n_evaluated"],
            "finite_diff_rel_error_mean": fd["rel_error"]["mean"],
            "finite_diff_rel_error_max": fd["rel_error"]["max"],
            "diagnostic_basis": DIAG_BASIS,
        }
        if jac_proxy is not None and "variant" in jac_proxy.columns:
            pr = jac_proxy[jac_proxy["variant"].astype(str) == variant]
            if len(pr):
                pr = pr.iloc[0]
                for src_col, dst_col in [
                    ("jacobian_spectral_mean", "proxy_jacobian_spectral_mean"),
                    ("jacobian_spectral_p95", "proxy_jacobian_spectral_p95"),
                    ("jacobian_spectral_max", "proxy_jacobian_spectral_max"),
                    ("diagnostic_basis", "proxy_diagnostic_basis"),
                    ("probe_dim", "proxy_probe_dim"),
                    ("tensor_count", "proxy_tensor_count"),
                ]:
                    if src_col in pr.index:
                        row[dst_col] = pr[src_col]
        jac_rows.append(row)
        print(
            f"[end2end] variant {variant}: full logit spectral={row['jacobian_spectral_mean']:.4f}, "
            f"chem={row['jacobian_spectral_logit_chem_mean']:.4f}, "
            f"graph={row['jacobian_spectral_logit_graph_mean']:.4f}, "
            f"FD rel err mean={row['finite_diff_rel_error_mean']:.2e}",
            flush=True,
        )

    jac_df = pd.DataFrame(jac_rows)
    xai_df = pd.concat(xai_frames, ignore_index=True)

    # Attach proxy comparison values for XAI rows.
    xai_df["proxy_modality"] = xai_df["modality"].map(PROXY_MAP)
    xai_df["proxy_mean_abs_grad_x_input"] = np.nan
    if xai_proxy is not None and {"variant", "modality", "mean_abs_grad_x_input"}.issubset(xai_proxy.columns):
        for row_i in xai_df.index:
            v = str(xai_df.at[row_i, "variant"])
            pm = xai_df.at[row_i, "proxy_modality"]
            if isinstance(pm, str):
                hit = xai_proxy[
                    (xai_proxy["variant"].astype(str) == v) & (xai_proxy["modality"].astype(str) == pm)
                ]
                if len(hit):
                    xai_df.at[row_i, "proxy_mean_abs_grad_x_input"] = float(hit.iloc[0]["mean_abs_grad_x_input"])
    xai_df["note"] = (
        "True end-to-end gradient x input. Proxy columns are retained only for provenance; the proxy "
        "operated on a decoder/embedding surrogate basis, so magnitudes are not directly comparable."
    )

    jac_path = out_dir / "jacobian_stability_end2end.csv"
    xai_path = out_dir / "xai_attribution_end2end.csv"
    png_path = out_dir / "xai_attribution_end2end.png"
    details_path = out_dir / "stability_xai_end2end_details.json"

    jac_df.to_csv(jac_path, index=False)
    xai_df.to_csv(xai_path, index=False)
    plot_xai(xai_df, png_path, jac_df)
    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(ROOT.resolve()))
        except Exception:
            return str(p)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnostic_basis": DIAG_BASIS,
        "probe_protocol": {
            "split": "biosnap_cold_test",
            "n_probes": int(args.n_probes),
            "seed": int(args.probe_seed),
            "fd_eps": float(args.fd_eps),
        },
        "variants": all_details,
        "files": {
            "jacobian_stability_end2end_csv": _rel(jac_path),
            "xai_attribution_end2end_csv": _rel(xai_path),
            "xai_attribution_end2end_png": _rel(png_path),
        },
    }
    details_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"[end2end] saved {jac_path}")
    print(f"[end2end] saved {xai_path}")
    print(f"[end2end] saved {png_path}")
    print(f"[end2end] saved {details_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
