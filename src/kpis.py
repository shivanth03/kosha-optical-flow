import time
import cv2
import numpy as np
import torch


def compute_flow_kpis(flow_pred: np.ndarray, flow_gt: np.ndarray, occ: np.ndarray, inv: np.ndarray) -> dict:
    valid = (
        (~inv)
        & np.isfinite(flow_gt[..., 0])
        & np.isfinite(flow_gt[..., 1])
        & (np.abs(flow_gt[..., 0]) < 1e5)
        & (np.abs(flow_gt[..., 1]) < 1e5)
    )
    diff = flow_pred - flow_gt
    epe_map = np.sqrt(diff[..., 0] ** 2 + diff[..., 1] ** 2)
    mag_gt = np.sqrt(flow_gt[..., 0] ** 2 + flow_gt[..., 1] ** 2)

    epe_v = epe_map[valid]
    mag_v = mag_gt[valid]

    fl_all = np.mean((epe_v > 3.0) & (epe_v / (mag_v + 1e-6) > 0.05)) * 100.0

    u, v = flow_pred[..., 0][valid], flow_pred[..., 1][valid]
    ug, vg = flow_gt[..., 0][valid], flow_gt[..., 1][valid]
    cos_a = (u * ug + v * vg + 1.0) / (
        np.sqrt(u**2 + v**2 + 1.0) * np.sqrt(ug**2 + vg**2 + 1.0) + 1e-8
    )
    aae = float(np.mean(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))))

    def masked_mean(mask):
        m = valid & mask
        return float(np.mean(epe_map[m])) if np.any(m) else np.nan

    return {
        "epe_mean": float(np.mean(epe_v)),
        "epe_median": float(np.median(epe_v)),
        "fl_all_pct": float(fl_all),
        "aae_deg": aae,
        "s0_10": masked_mean(mag_gt < 10.0),
        "s10_40": masked_mean((mag_gt >= 10.0) & (mag_gt < 40.0)),
        "s40_plus": masked_mean(mag_gt >= 40.0),
        "epe_occ": masked_mean(occ),
        "epe_noc": masked_mean(~occ),
    }


def forward_backward_error(flow_fwd: np.ndarray, flow_bwd: np.ndarray) -> np.ndarray:
    """Per-pixel ||F_fwd(x) + F_bwd(x + F_fwd(x))||_2."""
    h, w = flow_fwd.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow_fwd[..., 0]
    map_y = grid_y + flow_fwd[..., 1]
    bwd_warped = cv2.remap(
        flow_bwd,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    err = flow_fwd + bwd_warped
    return np.sqrt(err[..., 0] ** 2 + err[..., 1] ** 2)


def benchmark_systems(model, img1: np.ndarray, img2: np.ndarray, warmup=5, runs=30) -> dict:
    is_cuda = getattr(model, "device", "cpu") == "cuda"
    for _ in range(warmup):
        model.predict(img1, img2)
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(img1, img2)
    if is_cuda:
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / runs
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if is_cuda else 0.0
    return {"latency_ms": dt_ms, "fps": 1000.0 / dt_ms, "peak_vram_mb": peak_vram_mb}
