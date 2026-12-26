import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import (
    raft_large,
    raft_small,
    Raft_Large_Weights,
    Raft_Small_Weights,
)


class RAFTFlow:
    def __init__(self, variant="large", num_flow_updates=12, fp16=False, device="cuda"):
        self.device = device
        self.num_flow_updates = num_flow_updates
        self.fp16 = fp16
        if variant == "large":
            self.model = raft_large(weights=Raft_Large_Weights.C_T_V2).to(device).eval()
            self.name = f"RAFT-Large{'-FP16' if fp16 else ''}"
        elif variant == "small":
            self.model = raft_small(weights=Raft_Small_Weights.C_T_V2).to(device).eval()
            self.name = f"RAFT-Small{'-FP16' if fp16 else ''}"
        else:
            raise ValueError(f"Unknown variant: {variant}")

    def num_params_m(self) -> float:
        return sum(p.numel() for p in self.model.parameters()) / 1e6

    @staticmethod
    def _prep(img_rgb: np.ndarray, device: str):
        t = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device)
        t = (t / 255.0) * 2.0 - 1.0  # [-1, 1]
        _, _, h, w = t.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h or pad_w:
            t = F.pad(t, (0, pad_w, 0, pad_h), mode="replicate")
        return t, h, w

    @torch.inference_mode()
    def predict(self, img1_rgb: np.ndarray, img2_rgb: np.ndarray) -> np.ndarray:
        t1, h, w = self._prep(img1_rgb, self.device)
        t2, _, _ = self._prep(img2_rgb, self.device)
        with torch.amp.autocast("cuda", enabled=self.fp16, dtype=torch.float16):
            flow = self.model(t1, t2, num_flow_updates=self.num_flow_updates)[-1]
        return flow[0, :, :h, :w].permute(1, 2, 0).float().cpu().numpy()
