import os
import sys
import numpy as np
import torch
import torch.nn.functional as F


class GMFlowModel:
    def __init__(
        self,
        gmflow_dir: str = "third_party/gmflow",
        ckpt_path: str = None,
        fp16: bool = False,
        device: str = "cuda",
    ):
        if gmflow_dir not in sys.path:
            sys.path.insert(0, gmflow_dir)
        from gmflow.gmflow import GMFlow

        if ckpt_path is None:
            ckpt_path = os.path.join(gmflow_dir, "pretrained", "gmflow_things.pth")

        self.device = device
        self.fp16 = fp16
        self.name = f"GMFlow{'-FP16' if fp16 else ''}"

        self.model = GMFlow(
            feature_channels=128,
            num_scales=1,
            upsample_factor=8,
            num_head=1,
            attention_type="swin",
            ffn_dim_expansion=4,
            num_transformer_layers=6,
        ).to(device).eval()

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        weights = ckpt["model"] if "model" in ckpt else ckpt
        self.model.load_state_dict(weights, strict=True)

    def num_params_m(self) -> float:
        return sum(p.numel() for p in self.model.parameters()) / 1e6

    @staticmethod
    def _prep(img_rgb: np.ndarray, device: str):
        # GMFlow expects float32 in [0, 255] RGB and normalizes internally
        t = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device)
        _, _, h, w = t.shape
        pad_h = (16 - h % 16) % 16
        pad_w = (16 - w % 16) % 16
        if pad_h or pad_w:
            t = F.pad(t, (0, pad_w, 0, pad_h), mode="replicate")
        return t, h, w

    @torch.inference_mode()
    def predict(self, img1_rgb: np.ndarray, img2_rgb: np.ndarray) -> np.ndarray:
        t1, h, w = self._prep(img1_rgb, self.device)
        t2, _, _ = self._prep(img2_rgb, self.device)
        with torch.amp.autocast("cuda", enabled=self.fp16, dtype=torch.float16):
            out = self.model(
                t1,
                t2,
                attn_splits_list=[2],
                corr_radius_list=[-1],
                prop_radius_list=[-1],
            )["flow_preds"][-1]
        return out[0, :, :h, :w].permute(1, 2, 0).float().cpu().numpy()
