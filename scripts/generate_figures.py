import argparse
import gc
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.classical import DISFlow, FarnebackFlow
from src.deep import RAFTFlow
from src.gmflow_wrapper import GMFlowModel
from src.kpis import forward_backward_error
from src.sintel import iter_sintel_pairs
from src.vis import flow_to_rgb


def main():
    parser = argparse.ArgumentParser(description="Generate 300-DPI figures for the LaTeX report.")
    parser.add_argument("--sintel-root", default="data/sintel/training")
    parser.add_argument("--gmflow-dir", default="third_party/gmflow")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    fig_dir = os.path.join(args.results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )

    df_sum = pd.read_csv(os.path.join(args.results_dir, "sintel_full_summary.csv"))
    df_scene = pd.read_csv(os.path.join(args.results_dir, "sintel_per_scene.csv"))
    df_pareto = pd.read_csv(os.path.join(args.results_dir, "exp1_deployment_pareto.csv"))
    df_stress = pd.read_csv(os.path.join(args.results_dir, "exp2_corruption_stress.csv"))
    df_fb = pd.read_csv(os.path.join(args.results_dir, "exp3_fb_confidence.csv"))

    # Fig 1: Qualitative grid on cave_2 (final)
    pairs_hard = list(iter_sintel_pairs(root=args.sintel_root, split="final", scenes=["cave_2"]))
    _, _, img1, img2, flow_gt, occ, inv = pairs_hard[20]

    models_vis = [
        FarnebackFlow(),
        DISFlow(),
        RAFTFlow("small", num_flow_updates=12, fp16=False, device=args.device),
        RAFTFlow("large", num_flow_updates=12, fp16=False, device=args.device),
        GMFlowModel(gmflow_dir=args.gmflow_dir, fp16=False, device=args.device),
    ]
    preds = {m.name: m.predict(img1, img2) for m in models_vis}
    max_mag = np.percentile(np.linalg.norm(flow_gt, axis=-1), 99) + 1e-5

    fig, axes = plt.subplots(2, 6, figsize=(18, 4.2), dpi=300)
    axes[0, 0].imshow(img1)
    axes[0, 0].set_title("Frame 1 (cave_2, Final)")
    axes[0, 0].axis("off")
    axes[1, 0].imshow(flow_to_rgb(flow_gt, max_mag))
    axes[1, 0].set_title("Ground Truth Flow")
    axes[1, 0].axis("off")

    for i, (name, pred) in enumerate(preds.items(), start=1):
        epe = np.linalg.norm(pred - flow_gt, axis=-1)
        axes[0, i].imshow(flow_to_rgb(pred, max_mag))
        axes[0, i].set_title(f"{name}\n(EPE: {np.mean(epe[~inv]):.2f} px)")
        axes[0, i].axis("off")
        axes[1, i].imshow(np.clip(epe, 0, 20), cmap="inferno")
        axes[1, i].set_title("EPE Heatmap (0-20 px)")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig1_qualitative_grid.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Accuracy-Speed Pareto Frontier
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=300)
    styles = {
        ("small", "FP32"): ("o--", "#1f77b4", "RAFT-Small (FP32)"),
        ("small", "FP16"): ("o-", "#00a8e8", "RAFT-Small (FP16)"),
        ("large", "FP32"): ("s--", "#d62728", "RAFT-Large (FP32)"),
        ("large", "FP16"): ("s-", "#ff7f0e", "RAFT-Large (FP16)"),
    }
    for (var, prec), (sty, col, lbl) in styles.items():
        sub = df_pareto[(df_pareto["variant"] == var) & (df_pareto["precision"] == prec)].sort_values("fps")
        ax.plot(sub["fps"], sub["epe_mean"], sty, color=col, linewidth=2, markersize=6, label=lbl)
        for _, r in sub.iterrows():
            if int(r["iters"]) in [2, 4, 12]:
                ax.annotate(
                    f"{int(r['iters'])}it",
                    (r["fps"], r["epe_mean"]),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=7.5,
                    color=col,
                )

    dis_fps = df_sum[(df_sum["split"] == "final") & (df_sum["model"] == "DIS-Medium")]["fps"].iloc[0]
    dis_epe = df_fb[(df_fb["model"] == "DIS-Medium") & (df_fb["tau_px"] == "All")]["epe_retained"].iloc[0]
    ax.scatter([dis_fps], [dis_epe], marker="^", s=110, color="#2ca02c", zorder=5, label=f"DIS-Medium (CPU, {dis_fps:.0f} FPS)")
    ax.axvline(30.0, color="black", linestyle=":", linewidth=1.4, label="30 FPS Real-Time Target")
    ax.set_xlabel("Throughput (FPS) - Higher is Better")
    ax.set_ylabel("Mean EPE on Sintel Final (px) - Lower is Better")
    ax.set_title("Accuracy-Speed Pareto Frontier (NVIDIA L4 GPU vs. CPU)")
    ax.set_ylim(1.4, 5.2)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig2_pareto_frontier.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Corruption Stress Test
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), dpi=300)
    panels = [
        ("motion_blur", "Motion Blur (Kernel Size px)"),
        ("low_light_noise", "Low-Light Gaussian Noise (sigma)"),
        ("exposure_flicker", "Frame-2 Exposure Gain Multiplier"),
        ("low_res", "Sensor Resolution Scale"),
    ]
    colors = {"Farneback": "#7f7f7f", "DIS-Medium": "#2ca02c", "RAFT-Small-FP16": "#1f77b4", "RAFT-Large-FP16": "#d62728"}
    markers = {"Farneback": "v", "DIS-Medium": "^", "RAFT-Small-FP16": "o", "RAFT-Large-FP16": "s"}
    base_df = df_stress[df_stress["corruption"] == "none"].set_index("model")["epe_mean"]

    for ax, (ctype, xlabel) in zip(axes.flat, panels):
        sub = df_stress[df_stress["corruption"] == ctype]
        for mname in ["Farneback", "DIS-Medium", "RAFT-Small-FP16", "RAFT-Large-FP16"]:
            ms = sub[sub["model"] == mname]
            base_x = 1.0 if ctype in ["exposure_flicker", "low_res"] else 0.0
            xs = [base_x] + list(ms["level"])
            ys = [base_df[mname]] + list(ms["epe_mean"])
            order = np.argsort(xs)
            if ctype == "low_res":
                order = order[::-1]
            ax.plot(np.array(xs)[order], np.array(ys)[order], marker=markers[mname], color=colors[mname], linewidth=2, markersize=6, label=mname)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean EPE (px)")
        ax.set_title(ctype.replace("_", " ").title())
        if ctype == "low_res":
            ax.invert_xaxis()

    axes[0, 0].legend(loc="upper left", frameon=True)
    fig.suptitle("Camera Corruption Stress Test (MPI-Sintel Validation Subset)", fontsize=12.5, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig3_corruption_stress.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Forward-Backward Confidence Filtering
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=300)
    for mname in ["Farneback", "DIS-Medium", "RAFT-Small-FP16", "RAFT-Large-FP16"]:
        sub = df_fb[df_fb["model"] == mname].sort_values("coverage_pct")
        f1 = sub["occ_f1_at_1.5"].iloc[0]
        axes[0].plot(sub["coverage_pct"], sub["epe_retained"], marker=markers[mname], color=colors[mname], linewidth=2, markersize=6, label=f"{mname} (Occ F1={f1:.2f})")
    axes[0].set_xlabel("Pixel Coverage Retained (%)")
    axes[0].set_ylabel("Mean EPE on Retained Pixels (px)")
    axes[0].set_title("Forward-Backward Consistency Filtering (Sintel Final)")
    axes[0].legend(loc="upper left", frameon=True)

    raft_l = models_vis[3]
    f_fwd = preds["RAFT-Large"]
    f_bwd = raft_l.predict(img2, img1)
    fb_err = forward_backward_error(f_fwd, f_bwd)
    overlay = np.zeros((*occ.shape, 3), dtype=np.uint8)
    pred_occ = fb_err > 1.5
    overlay[occ & pred_occ] = [0, 220, 80]
    overlay[(~occ) & pred_occ] = [255, 165, 0]
    overlay[occ & (~pred_occ)] = [220, 40, 40]
    axes[1].imshow(overlay)
    axes[1].set_title("Unsupervised FB Mask (tau=1.5 px) vs. GT Occlusions\nGreen=TP Occ | Orange=Filtered Outliers | Red=Missed")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig4_fb_confidence.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 5: Per-Scene Breakdown
    hard_scenes = (
        df_scene[(df_scene["split"] == "final") & (df_scene["model"] == "RAFT-Large")]
        .sort_values("epe_mean", ascending=False)["scene"]
        .head(8)
        .tolist()
    )
    piv = (
        df_scene[(df_scene["split"] == "final") & (df_scene["scene"].isin(hard_scenes))]
        .pivot(index="scene", columns="model", values="epe_mean")
        .loc[hard_scenes, ["Farneback", "DIS-Medium", "RAFT-Small", "GMFlow", "RAFT-Large"]]
    )

    fig, ax = plt.subplots(figsize=(10.5, 4.3), dpi=300)
    piv.plot(kind="bar", ax=ax, width=0.78, color=["#7f7f7f", "#2ca02c", "#1f77b4", "#9467bd", "#d62728"])
    ax.set_ylabel("Mean EPE on Sintel Final (px)")
    ax.set_xlabel("Scene (Top 8 Hardest Scenes)")
    ax.set_title("Per-Scene EPE Breakdown (Sintel Final)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="Model", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig5_per_scene_epe.png"), bbox_inches="tight")
    plt.close(fig)

    del models_vis
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("Saved all 5 figures to", fig_dir)


if __name__ == "__main__":
    main()
