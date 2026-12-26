import cv2
import numpy as np


class FarnebackFlow:
    name = "Farneback"
    device = "cpu"

    def __init__(self, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2):
        self.params = dict(
            pyr_scale=pyr_scale,
            levels=levels,
            winsize=winsize,
            iterations=iterations,
            poly_n=poly_n,
            poly_sigma=poly_sigma,
            flags=0,
        )

    def predict(self, img1_rgb: np.ndarray, img2_rgb: np.ndarray) -> np.ndarray:
        g1 = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2GRAY)
        g2 = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(g1, g2, None, **self.params)
        return flow.astype(np.float32)


class DISFlow:
    name = "DIS-Medium"
    device = "cpu"

    def __init__(self, preset=cv2.DISOPTICAL_FLOW_PRESET_MEDIUM):
        self.dis = cv2.DISOpticalFlow_create(preset)

    def predict(self, img1_rgb: np.ndarray, img2_rgb: np.ndarray) -> np.ndarray:
        g1 = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2GRAY)
        g2 = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2GRAY)
        flow = self.dis.calc(g1, g2, None)
        return flow.astype(np.float32)
