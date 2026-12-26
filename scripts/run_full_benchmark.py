import argparse
import gc
import os
import sys

import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.classical import DISFlow, FarnebackFlow
from src.deep import RAFTFlow
from src.gmflow_wrapper import GMFlowModel
from src.kpis import benchmark_systems, compute_flow_kpis
from src.sintel import iter_sintel_pairs


def main():
    parser = argparse.ArgumentParser(description="Run full 23-scene MPI-Sintel zero-shot benchmark.")
    parser.add_argument("--sintel-root", default="data/sintel/training", help="Path to MPI-Sintel training folder.")
    parser.add_argument("--gmflow-dir", default="third_party/gmflow", help="Path to cloned GMFlow repo.")
    parser.add_argument("--results-dir", default="results", help="Output directory for CSVs.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    model_factories = [
        ("Farneback", lambda: FarnebackFlow()),
        ("DIS-Medium", lambda: DISFlow()),
        ("RAFT-Small", lambda: RAFTFlow("small", num_flow_updates=12, fp16=False, device=args.device)),
        ("RAFT-Large", lambda: RAFTFlow("large", num_flow_updates=12, fp16=False, device=args.device)),
        ("GMFlow", lambda: GMFlowModel(gmflow_dir=args.gmflow_dir, fp16=False, device=args.device)),
    ]

    all_frame_rows = []
    sys_rows = []

    sample_pair = next(iter_sintel_pairs(root=args.sintel_root, split="clean", scenes=["alley_1"]))
    sample_img1, sample_img2 = sample_pair[2], sample_pair[3]

    for _, factory in model_factories:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        m = factory()
        params_m = m.num_params_m() if hasattr(m, "num_params_m") else 0.0
        sys_kpis = benchmark_systems(m, sample_img1, sample_img2, warmup=10, runs=50)
        sys_rows.append({"model": m.name, "params_m": params_m, **sys_kpis})
        print(
            f"[Systems] {m.name}: {sys_kpis['latency_ms']:.2f} ms | "
            f"{sys_kpis['fps']:.1f} FPS | {sys_kpis['peak_vram_mb']:.1f} MB VRAM | {params_m:.2f}M params"
        )

        for split in ["clean", "final"]:
            for scene, fname, img1, img2, flow_gt, occ, inv in tqdm(
                iter_sintel_pairs(root=args.sintel_root, split=split), total=1041, desc=f"{split} | {m.name}"
            ):
                kpis = compute_flow_kpis(m.predict(img1, img2), flow_gt, occ, inv)
                all_frame_rows.append({"split": split, "scene": scene, "frame": fname, "model": m.name, **kpis})

        pd.DataFrame(all_frame_rows).to_csv(os.path.join(args.results_dir, "sintel_full_per_frame.csv"), index=False)
        pd.DataFrame(sys_rows).to_csv(os.path.join(args.results_dir, "systems_benchmark.csv"), index=False)

        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_all = pd.DataFrame(all_frame_rows)
    df_sys = pd.DataFrame(sys_rows)

    df_summary = df_all.groupby(["split", "model"], sort=False).mean(numeric_only=True).reset_index()
    df_summary = df_summary.merge(df_sys, on="model", how="left")
    df_summary.to_csv(os.path.join(args.results_dir, "sintel_full_summary.csv"), index=False)

    df_per_scene = df_all.groupby(["split", "scene", "model"], sort=False).mean(numeric_only=True).reset_index()
    df_per_scene.to_csv(os.path.join(args.results_dir, "sintel_per_scene.csv"), index=False)

    print(df_summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
