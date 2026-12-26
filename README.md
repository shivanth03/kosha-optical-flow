# Classical vs. Deep Optical Flow Benchmark (MPI-Sintel)

This repo contains the code, benchmark scripts, notebook, and LaTeX report for comparing classical and deep learning optical flow models on the full **MPI-Sintel** dataset (`clean` and `final` passes, 23 scenes / 2,082 frame pairs total).

All experiments were run on an **NVIDIA L4 GPU (24 GB)** and 12 vCPUs. To avoid data leakage on Sintel, every deep model is evaluated strictly **zero-shot** using weights trained only on FlyingChairs and FlyingThings3D (`C_T_V2` for RAFT and `gmflow-scale1-things` for GMFlow).

## Models Compared
- **Classical (CPU):** Farneback (polynomial expansion), DIS-Medium (dense inverse search)
- **Deep Learning (GPU, zero-shot):** RAFT-Small, RAFT-Large, and GMFlow (Transformer global matching)

## Main Results (Full 23-Scene MPI-Sintel)

| Pass | Model | Mean EPE (px) | Med EPE (px) | Fl-all (%) | AAE (deg) | s40+ (px) | Occ EPE (px) | Params (M) | FPS | Peak VRAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean | Farneback | 10.315 | 7.241 | 31.12 | 25.14 | 60.28 | 17.64 | - | 7.6 | 0 |
| Clean | DIS-Medium | 4.919 | 0.749 | 11.99 | 9.16 | 36.13 | 15.15 | - | **42.9** | **0** |
| Clean | RAFT-Small | 2.050 | 0.402 | 6.89 | 6.14 | 20.21 | 6.76 | 0.99 | 19.1 | 659.8 |
| Clean | GMFlow | 1.500 | 0.440 | 5.62 | 5.84 | 14.74 | **4.88** | 4.68 | 9.4 | 461.8 |
| Clean | RAFT-Large | **1.395** | **0.217** | **4.08** | **3.90** | **14.30** | 4.92 | 5.26 | 11.2 | 683.9 |
| Final | Farneback | 11.337 | 8.376 | 36.86 | 32.77 | 62.09 | 18.43 | - | 7.6 | 0 |
| Final | DIS-Medium | 5.786 | 1.914 | 16.67 | 12.36 | 37.26 | 16.69 | - | **42.9** | **0** |
| Final | RAFT-Small | 3.306 | 0.840 | 10.30 | 7.92 | 24.31 | 8.74 | 0.99 | 19.1 | 659.8 |
| Final | GMFlow | 2.862 | 0.928 | 9.45 | 7.70 | **19.94** | **7.14** | 4.68 | 9.4 | 461.8 |
| Final | RAFT-Large | **2.830** | **0.655** | **7.75** | **5.78** | 20.55 | 7.35 | 5.26 | 11.2 | 683.9 |

## Main Takeaways
- **VRAM vs. parameter count:** `RAFT-Small` (0.99M params) uses almost the same VRAM as `RAFT-Large` (659.8 vs. 683.9 MB) because RAFT's 4D all-pairs correlation volume dominates memory. `GMFlow` (4.68M params) uses **32.5% less VRAM** (461.8 MB) and beats RAFT-Large on occluded pixels and large `final` motions (`s40+`).
- **FP16 + iteration sweep on L4:** Switching to FP16 cuts VRAM by **36-44%** with virtually zero accuracy drop. `RAFT-Large-FP16 (4 iters)` runs at **27.3 FPS** (2.03 px EPE) and `RAFT-Small-FP16 (4 iters)` reaches **40.5 FPS** (2.97 px EPE).
- **Camera corruption stress test:** RAFT is unaffected by 1.6x exposure flicker between frames, while classical DIS degrades by +26%. However, under heavy low-light Gaussian noise (sigma = 45), `DIS-Medium` (4.98 px) actually beats both `RAFT-Large` (5.73 px) and `RAFT-Small` (6.45 px).
- **Forward-backward consistency filtering (no GT needed):** Dropping ~9-12% of inconsistent pixels (threshold 1.5 px) lowers EPE by **83.6%** for `DIS-Medium` (4.10 -> 0.67 px) and **78.3%** for `RAFT-Large` (2.08 -> 0.45 px, occlusion F1 = 0.620).

## Folder Structure
```text
kosha-optical-flow/
├── README.md
├── requirements.txt
├── src/
│   ├── sintel.py              # .flo binary reader and MPI-Sintel pair loader
│   ├── classical.py           # Farneback and DIS-Medium wrappers
│   ├── deep.py                # RAFT-Small and RAFT-Large (zero-shot C_T_V2, FP16, iter control)
│   ├── gmflow_wrapper.py      # GMFlow (gmflow_things) wrapper
│   ├── kpis.py                # EPE, Fl-all, AAE, stratified bins, latency/VRAM, FB error
│   └── vis.py                 # HSV flow wheel and EPE heatmap plotting
├── scripts/
│   ├── run_full_benchmark.py  # Full 23-scene Sintel benchmark (all 5 models)
│   ├── run_oob_experiments.py # FP16/iter Pareto, corruption stress test, FB filtering
│   └── generate_figures.py    # Exports all 5 300-DPI figures for the report
├── notebooks/
│   └── optical_flow_benchmark.ipynb  # Complete Colab notebook with outputs
└── report/
    └── main.tex               # 4-page IEEE LaTeX report source
```

## How to Run

### Option 1: Google Colab (Recommended)
Open `notebooks/optical_flow_benchmark.ipynb` in Google Colab with an **L4 GPU** runtime and run all cells. It downloads MPI-Sintel and the GMFlow checkpoint automatically on the first run.

### Option 2: Local / CLI
```bash
pip install -r requirements.txt

# 1. Download MPI-Sintel into data/sintel/ and clone haofeixu/gmflow into third_party/gmflow/
# 2. Run the full 23-scene benchmark
python scripts/run_full_benchmark.py --sintel-root data/sintel/training

# 3. Run the 3 extra experiments (FP16 Pareto, Corruptions, FB Consistency)
python scripts/run_oob_experiments.py --sintel-root data/sintel/training

# 4. Generate report figures
python scripts/generate_figures.py --sintel-root data/sintel/training
```
