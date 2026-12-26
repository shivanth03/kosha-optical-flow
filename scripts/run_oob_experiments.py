import argparse
import gc
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.classical import DISFlow, FarnebackFlow
from src.deep import RAFTFlow
from src.kpis import benchmark_systems, compute_flow_kpis, forward_backward_error
from src.sintel import iter_sintel_pairs

VAL_SCENES = ["alley_1", "bamboo_1", "cave_2", "market_2", "temple_2"]


def apply_corruption(img1, img2, ctype, level):
    rng = np.random.default_rng(42)
    if ctype == "none":
        return img1, img2
    if ctype == "motion_blur":
        k = int(level)
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        return cv2.filter2D(img1, -1, kernel), cv2.filter2D(img2, -1, kernel)
    if ctype == "low_light_noise":
        n1 = np.clip(img1.astype(np.float32) + rng.normal(0, level, img1.shape), 0, 255).astype(np.uint8)
        n2 = np.clip(img2.astype(np.float32) + rng.normal(0, level, img2.shape), 0, 255).astype(np.uint8)
        return n1, n2
    if ctype == "exposure_flicker":
        i2 = np.clip(img2.astype(np.float32) * level, 0, 255).astype(np.uint8)
        return img1, i2
    if ctype == "low_res":
        h, w = img1.shape[:2]
        nh, nw = int(h * level), int(w * level)
        i1 = cv2.resize(cv2.resize(img1, (nw, nh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        i2 = cv2.resize(cv2.resize(img2, (nw, nh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        return i1, i2
    raise ValueError(f"Unknown corruption type: {ctype}")


def run_pareto(sintel_root, results_dir, device):
    val_pairs = list(iter_sintel_pairs(root=sintel_root, split="final", scenes=VAL_SCENES))
    sample_img1, sample_img2 = val_pairs[0][2], val_pairs[0][3]

    rows = []
    for variant in ["small", "large"]:
        for fp16 in [False, True]:
            for iters in [2, 4, 8, 12, 20]:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()

                m = RAFTFlow(variant=variant, num_flow_updates=iters, fp16=fp16, device=device)
                sys_kpis = benchmark_systems(m, sample_img1, sample_img2, warmup=10, runs=40)
                metrics = [
                    compute_flow_kpis(m.predict(img1, img2), flow_gt, occ, inv)
                    for _, _, img1, img2, flow_gt, occ, inv in tqdm(val_pairs, desc=f"{m.name} it={iters}", leave=False)
                ]
                avg = pd.DataFrame(metrics).mean(numeric_only=True).to_dict()
                rows.append(
                    {
                        "variant": variant,
                        "precision": "FP16" if fp16 else "FP32",
                        "iters": iters,
                        "model": m.name,
                        **avg,
                        **sys_kpis,
                    }
                )
                del m

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "exp1_deployment_pareto.csv"), index=False)
    return df


def run_corruptions(sintel_root, results_dir, device):
    clean_pairs = list(iter_sintel_pairs(root=sintel_root, split="clean", scenes=VAL_SCENES))[::2]
    corruptions = [
        ("none", 0),
        ("motion_blur", 7),
        ("motion_blur", 15),
        ("motion_blur", 25),
        ("low_light_noise", 10),
        ("low_light_noise", 25),
        ("low_light_noise", 45),
        ("exposure_flicker", 0.75),
        ("exposure_flicker", 1.30),
        ("exposure_flicker", 1.60),
        ("low_res", 0.5),
        ("low_res", 0.25),
    ]
    models = [
        FarnebackFlow(),
        DISFlow(),
        RAFTFlow("small", num_flow_updates=12, fp16=True, device=device),
        RAFTFlow("large", num_flow_updates=12, fp16=True, device=device),
    ]

    rows = []
    for ctype, level in tqdm(corruptions, desc="Corruptions"):
        for m in models:
            k_list = []
            for _, _, img1, img2, flow_gt, occ, inv in clean_pairs:
                c1, c2 = apply_corruption(img1, img2, ctype, level)
                k_list.append(compute_flow_kpis(m.predict(c1, c2), flow_gt, occ, inv))
            avg = pd.DataFrame(k_list).mean(numeric_only=True).to_dict()
            rows.append({"corruption": ctype, "level": level, "model": m.name, **avg})

    del models
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "exp2_corruption_stress.csv"), index=False)
    return df


def run_fb_filtering(sintel_root, results_dir, device):
    final_pairs = list(iter_sintel_pairs(root=sintel_root, split="final", scenes=VAL_SCENES))[::2]
    models = [
        FarnebackFlow(),
        DISFlow(),
        RAFTFlow("small", num_flow_updates=12, fp16=True, device=device),
        RAFTFlow("large", num_flow_updates=12, fp16=True, device=device),
    ]
    thresholds = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 1e9]
    rows = []

    for m in models:
        stats = {t: {"epe_sum": 0.0, "kept_px": 0, "total_px": 0} for t in thresholds}
        occ_tp, occ_fp, occ_fn = 0, 0, 0

        for _, _, img1, img2, flow_gt, occ, inv in tqdm(final_pairs, desc=f"FB | {m.name}"):
            f_fwd = m.predict(img1, img2)
            f_bwd = m.predict(img2, img1)
            fb_err = forward_backward_error(f_fwd, f_bwd)

            valid = (~inv) & np.isfinite(flow_gt[..., 0]) & (np.abs(flow_gt[..., 0]) < 1e5)
            epe = np.linalg.norm(f_fwd - flow_gt, axis=-1)

            pred_occ = (fb_err > 1.5) & valid
            true_occ = occ & valid
            occ_tp += int(np.sum(pred_occ & true_occ))
            occ_fp += int(np.sum(pred_occ & (~true_occ)))
            occ_fn += int(np.sum((~pred_occ) & true_occ))

            n_valid = int(np.sum(valid))
            for t in thresholds:
                keep = valid & (fb_err <= t)
                stats[t]["epe_sum"] += float(np.sum(epe[keep]))
                stats[t]["kept_px"] += int(np.sum(keep))
                stats[t]["total_px"] += n_valid

        occ_f1 = 2 * occ_tp / (2 * occ_tp + occ_fp + occ_fn + 1e-8)
        for t in thresholds:
            cov = 100.0 * stats[t]["kept_px"] / (stats[t]["total_px"] + 1e-8)
            epe_kept = stats[t]["epe_sum"] / (stats[t]["kept_px"] + 1e-8)
            rows.append(
                {
                    "model": m.name,
                    "tau_px": "All" if t > 1e6 else t,
                    "coverage_pct": cov,
                    "epe_retained": epe_kept,
                    "occ_f1_at_1.5": occ_f1,
                }
            )

    del models
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "exp3_fb_confidence.csv"), index=False)
    return df


def main():
    parser = argparse.ArgumentParser(description="Run robotics ablation experiments (Pareto, Corruptions, FB Filtering).")
    parser.add_argument("--sintel-root", default="data/sintel/training")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    run_pareto(args.sintel_root, args.results_dir, args.device)
    run_corruptions(args.sintel_root, args.results_dir, args.device)
    run_fb_filtering(args.sintel_root, args.results_dir, args.device)
    print("All 3 experiments completed and saved to", args.results_dir)


if __name__ == "__main__":
    main()
