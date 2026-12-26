import cv2
import numpy as np
import matplotlib.pyplot as plt


def flow_to_rgb(flow: np.ndarray, max_mag: float = None) -> np.ndarray:
    u, v = flow[..., 0], flow[..., 1]
    mag, ang = cv2.cartToPolar(u, v, angleInDegrees=True)
    if max_mag is None:
        max_mag = np.percentile(mag, 99) + 1e-5
    hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
    hsv[..., 0] = (ang / 2.0).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip((mag / max_mag) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def save_comparison_grid(img1, flow_gt, preds: dict, save_path: str):
    n = len(preds)
    fig, axes = plt.subplots(2, n + 1, figsize=(4.0 * (n + 1), 4.4), dpi=200)
    max_mag = np.percentile(np.linalg.norm(flow_gt, axis=-1), 99) + 1e-5

    axes[0, 0].imshow(img1)
    axes[0, 0].set_title("Frame 1")
    axes[0, 0].axis("off")

    axes[1, 0].imshow(flow_to_rgb(flow_gt, max_mag))
    axes[1, 0].set_title("Ground Truth Flow")
    axes[1, 0].axis("off")

    for i, (name, pred) in enumerate(preds.items(), start=1):
        epe = np.linalg.norm(pred - flow_gt, axis=-1)
        axes[0, i].imshow(flow_to_rgb(pred, max_mag))
        axes[0, i].set_title(f"{name} (EPE: {np.mean(epe):.2f}px)")
        axes[0, i].axis("off")

        axes[1, i].imshow(np.clip(epe, 0, 15), cmap="inferno")
        axes[1, i].set_title(f"{name} Error Heatmap")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
