import os
import glob
import cv2
import numpy as np


def read_flo(path: str) -> np.ndarray:
    """Read Middlebury .flo file -> (H, W, 2) float32 array (u, v)."""
    with open(path, "rb") as f:
        magic = np.frombuffer(f.read(4), dtype=np.float32)[0]
        assert magic == 202021.25, f"Invalid .flo magic number: {magic} in {path}"
        w = np.frombuffer(f.read(4), dtype=np.int32)[0]
        h = np.frombuffer(f.read(4), dtype=np.int32)[0]
        data = np.frombuffer(f.read(), dtype=np.float32)
    return data.reshape((h, w, 2))


def iter_sintel_pairs(root: str = "data/sintel/training", split: str = "clean", scenes=None):
    """Yield (scene, frame_name, img1_rgb, img2_rgb, flow_gt, occ_mask, invalid_mask)."""
    img_root = os.path.join(root, split)
    flow_root = os.path.join(root, "flow")
    occ_root = os.path.join(root, "occlusions")
    inv_root = os.path.join(root, "invalid")

    all_scenes = sorted(os.listdir(img_root))
    target_scenes = scenes if scenes is not None else all_scenes

    for scene in target_scenes:
        img_paths = sorted(glob.glob(os.path.join(img_root, scene, "*.png")))
        flow_paths = sorted(glob.glob(os.path.join(flow_root, scene, "*.flo")))
        assert len(img_paths) == len(flow_paths) + 1, f"Mismatch in {scene}"

        for i, fpath in enumerate(flow_paths):
            fname = os.path.splitext(os.path.basename(fpath))[0]
            img1 = cv2.cvtColor(cv2.imread(img_paths[i]), cv2.COLOR_BGR2RGB)
            img2 = cv2.cvtColor(cv2.imread(img_paths[i + 1]), cv2.COLOR_BGR2RGB)
            flow_gt = read_flo(fpath)

            occ_path = os.path.join(occ_root, scene, f"{fname}.png")
            inv_path = os.path.join(inv_root, scene, f"{fname}.png")
            occ = (
                (cv2.imread(occ_path, cv2.IMREAD_GRAYSCALE) > 127)
                if os.path.exists(occ_path)
                else np.zeros(flow_gt.shape[:2], dtype=bool)
            )
            inv = (
                (cv2.imread(inv_path, cv2.IMREAD_GRAYSCALE) > 127)
                if os.path.exists(inv_path)
                else np.zeros(flow_gt.shape[:2], dtype=bool)
            )

            yield scene, fname, img1, img2, flow_gt, occ, inv
