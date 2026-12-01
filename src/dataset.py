import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class EmitMultiViewDataset(Dataset):
    """
    Loads frozen spatial-cluster splits for EMIT multi-view segmentation.
    view_specs: list of (view_name, channel_indices_or_None), e.g.:
      [("view_rgb", None), ("view_swir", None), ("view_physics", [0, 1, 2])]
    """

    def __init__(self, split_json_path: str, split: str, view_specs: list, augment: bool = False):
        meta = json.loads(Path(split_json_path).read_text())
        self.data_root = Path(meta["data_root"])
        self.patches_dir = self.data_root / "patches"
        self.norm_stats = meta["norm_stats"]
        self.view_specs = view_specs
        self.augment = augment

        self.samples = []
        for rec in meta["splits"][split]:
            self.samples.append({
                "id": rec["id"],
                "scene_ts": rec["scene_ts"],
                "is_pos": True,
                "plume_pixels": int(rec["plume_pixels"]),
                "path": self.patches_dir / f"{rec['id']}_pos.npz",
            })
            if rec.get("has_neg", False):
                self.samples.append({
                    "id": rec["id"],
                    "scene_ts": rec["scene_ts"],
                    "is_pos": False,
                    "plume_pixels": 0,
                    "path": self.patches_dir / f"{rec['id']}_neg.npz",
                })

        self.view_stats = []
        for vname, ch_idx in self.view_specs:
            mean = np.array(self.norm_stats[vname]["mean"], dtype=np.float32)
            std = np.array(self.norm_stats[vname]["std"], dtype=np.float32)
            if ch_idx is not None:
                mean = mean[ch_idx]
                std = std[ch_idx]
            self.view_stats.append((mean[:, None, None], np.maximum(std[:, None, None], 1e-6)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        with np.load(item["path"]) as d:
            valid_mask = (d["valid_mask"] > 0).astype(np.float32)
            qa_mask = d["qa_mask"].astype(np.uint8)
            label = (d["label"] > 0).astype(np.float32)

            views = []
            for (vname, ch_idx), (mean, std) in zip(self.view_specs, self.view_stats):
                arr = d[vname].astype(np.float32)
                if ch_idx is not None:
                    arr = arr[ch_idx]
                arr = np.where(np.isfinite(arr), arr, mean)
                arr = np.clip((arr - mean) / std, -10.0, 10.0)
                arr = arr * valid_mask[None, :, :]
                views.append(arr)

        if self.augment:
            if np.random.rand() < 0.5:
                views = [v[:, :, ::-1].copy() for v in views]
                valid_mask = valid_mask[:, ::-1].copy()
                qa_mask = qa_mask[:, ::-1].copy()
                label = label[:, ::-1].copy()
            if np.random.rand() < 0.5:
                views = [v[:, ::-1, :].copy() for v in views]
                valid_mask = valid_mask[::-1, :].copy()
                qa_mask = qa_mask[::-1, :].copy()
                label = label[::-1, :].copy()
            k = np.random.randint(0, 4)
            if k > 0:
                views = [np.rot90(v, k, axes=(1, 2)).copy() for v in views]
                valid_mask = np.rot90(valid_mask, k).copy()
                qa_mask = np.rot90(qa_mask, k).copy()
                label = np.rot90(label, k).copy()

        return {
            "views": [torch.from_numpy(v) for v in views],
            "valid_mask": torch.from_numpy(valid_mask),
            "qa_mask": torch.from_numpy(qa_mask.astype(np.int32)),
            "label": torch.from_numpy(label),
            "is_pos": torch.tensor(1 if item["is_pos"] else 0, dtype=torch.long),
            "plume_pixels": torch.tensor(item["plume_pixels"], dtype=torch.long),
        }
