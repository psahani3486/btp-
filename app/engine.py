"""Inference engine for the live OmniSight Person Re-ID web demo."""

import os
import time
import base64
from io import BytesIO
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image, ImageDraw

from models import build_model
from utils.config import load_config
from data.dukemtmc import DukeMTMC

def parse_duke_filename(filename):
    """Extract `(person_id, camera_id)` from a DukeMTMC-reID image filename."""
    if not filename:
        return None, None
    base = os.path.basename(filename)
    m = DukeMTMC._pattern.search(base)
    if not m:
        return None, None
    pid, camid = int(m.group(1)), int(m.group(2))
    if pid <= 0:
        return None, None
    return pid, camid

_MODEL_SPECS = [
    ("phase8_option2", "configs/phase8_option2_mixstyle_gem.yaml", "checkpoints/phase8_option2_mixstyle_gem.pth", "Phase 8: IBN-a + MixStyle + GeM + CosFace"),
    ("phase7b_scaled", "configs/phase7b_ibn_scaled_dg.yaml", "checkpoints/phase7b_ibn_scaled_dg.pth", "Phase 7B: IBN-a + Scaled + ColorJitter"),
    ("phase7_ibn", "configs/phase7_ibn_unfrozen_dg.yaml", "checkpoints/phase7_ibn_unfrozen_dg.pth", "Phase 7: ResNet50-IBN-a + Unfrozen GRL"),
    ("phase6_domain", "configs/phase6_domain.yaml", "checkpoints/phase6_domain_generalizable.pth", "Phase 6: Frozen ResNet-50 + GRL"),
    ("phase5_adaptive", "configs/phase5_reliability.yaml", "checkpoints/phase5_reliability_sup.pth", "Phase 5: Adaptive Reliability (Frozen)"),
]

class ReIDEngine:
    """Loads trained checkpoints, caches DukeMTMC gallery vectors, and runs occluded search."""

    def __init__(self, duke_root="DukeMTMC-reID", device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.duke_root = duke_root

        self.models = {}
        self.model_transforms = {}
        self.model_labels = {}
        self._load_models()
        self._setup_gallery()

    def _load_models(self):
        print(f"[Engine] Loading Re-ID models on {self.device}...")
        for key, cfg_path, ckpt_path, label in _MODEL_SPECS:
            if not (os.path.exists(cfg_path) and os.path.exists(ckpt_path)):
                continue
            cfg = load_config(cfg_path)
            model = build_model(cfg, num_classes=751).to(self.device)
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            sd = ckpt["model"] if "model" in ckpt else ckpt
            model.load_state_dict(sd, strict=True)
            model.eval()
            self.models[key] = model
            self.model_labels[key] = label
            h = cfg["input"]["height"]
            w = cfg["input"]["width"]
            self.model_transforms[key] = T.Compose([
                T.Resize((h, w)),
                T.ToTensor(),
                T.Normalize(mean=cfg["input"]["pixel_mean"], std=cfg["input"]["pixel_std"]),
            ])
            print(f"  -> Loaded {label} ({h}x{w})")

        if "phase7b_scaled" in self.models and "phase8_option2" in self.models:
            self.model_labels["ensemble_7b_8"] = "Ensemble: Phase 7B + Phase 8 (59.8% R1)"
            print("  -> Enabled Multi-Scale Ensemble (Phase 7B 256x128 + Phase 8 384x128)")

        for pref in ("ensemble_7b_8", "phase8_option2", "phase7b_scaled", "phase7_ibn", "phase6_domain", "phase5_adaptive"):
            if pref in self.model_labels:
                self.current_model_key = pref
                break
        else:
            raise RuntimeError("[Engine] No Re-ID checkpoints found to load.")

    def _setup_gallery(self):
        print("[Engine] Setting up full DukeMTMC gallery index...")
        self.dm = DukeMTMC(self.duke_root, verbose=False)
        self.gallery_items = list(self.dm.gallery)
        self.gallery_pids = np.array([item[1] for item in self.gallery_items], dtype=np.int64)
        self.gallery_cams = np.array([item[2] for item in self.gallery_items], dtype=np.int64)
        self.gallery_names = [os.path.basename(item[0]) for item in self.gallery_items]

        num_pids = len(set(self.gallery_pids.tolist()))
        print(f"[Engine] Indexed full gallery: {len(self.gallery_items)} images across {num_pids} IDs.")

        self.gallery_cache = {}
        self._index_gallery_for_model(self.current_model_key)

    @torch.no_grad()
    def _index_gallery_for_model(self, model_key):
        if model_key in self.gallery_cache:
            return

        if model_key == "ensemble_7b_8":
            self._index_gallery_for_model("phase7b_scaled")
            self._index_gallery_for_model("phase8_option2")
            g7b = self.gallery_cache["phase7b_scaled"]
            g8 = self.gallery_cache["phase8_option2"]
            ens_g = torch.cat([np.sqrt(0.40) * g7b, np.sqrt(0.60) * g8], dim=1)
            self.gallery_cache[model_key] = F.normalize(ens_g, p=2, dim=1)
            return

        cache_dir = "cache"
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, f"gallery_{model_key}_full_{len(self.gallery_items)}.pt")

        if os.path.exists(cache_file):
            print(f"[Engine] Loading cached gallery features for {model_key} from {cache_file}...")
            self.gallery_cache[model_key] = torch.load(cache_file, map_location="cpu", weights_only=False)
            print(f"[Engine] Loaded {self.gallery_cache[model_key].shape[0]} gallery vectors.")
            return

        print(f"[Engine] Extracting full gallery features in batches for {model_key}...")
        model = self.models[model_key]
        tfm = self.model_transforms[model_key]
        model.eval()

        feats = []
        batch_size = 64
        use_amp = (self.device.type == "cuda")
        for i in range(0, len(self.gallery_items), batch_size):
            batch_items = self.gallery_items[i : i + batch_size]
            imgs = [tfm(Image.open(p).convert("RGB")) for p, _, _ in batch_items]
            t_imgs = torch.stack(imgs, dim=0).to(self.device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(t_imgs)
                fused = F.normalize(out["fused"].float(), p=2, dim=1)
            feats.append(fused.cpu())

        cat_feats = torch.cat(feats, dim=0)
        self.gallery_cache[model_key] = cat_feats
        torch.save(cat_feats, cache_file)
        print(f"[Engine] Gallery indexed & cached successfully: {cat_feats.shape}")

    def get_sample_queries(self, count=16):
        """Return up to `count` distinct pedestrian sample queries for the UI."""
        samples = []
        seen_pids = set()
        for path, pid, camid in self.dm.query:
            if pid not in seen_pids and len(samples) < count:
                seen_pids.add(pid)
                fname = os.path.basename(path)
                samples.append({
                    "filename": fname,
                    "path": path,
                    "person_id": pid,
                    "camera_id": camid,
                    "url": f"/api/image/query/{fname}",
                })
        return samples

    def apply_synthetic_occlusion(self, pil_img, severity_pct=0.0):
        """Overlay a centered gray occlusion box covering `severity_pct`% of the image."""
        if severity_pct <= 0:
            return pil_img

        w, h = pil_img.size
        occ_img = pil_img.copy()
        draw = ImageDraw.Draw(occ_img)

        area_ratio = severity_pct / 100.0

        box_w = int(w * np.sqrt(area_ratio) * 1.2)
        box_h = int(h * np.sqrt(area_ratio) * 0.8)
        box_w = min(w - 2, max(10, box_w))
        box_h = min(h - 2, max(10, box_h))

        x0 = (w - box_w) // 2
        y0 = int(h * 0.25)
        x1 = x0 + box_w
        y1 = min(h - 2, y0 + box_h)

        draw.rectangle([x0, y0, x1, y1], fill=(128, 128, 128), outline=(60, 60, 60), width=2)
        return occ_img

    @torch.no_grad()
    def _extract_query(self, key, proc_img):
        model = self.models[key]
        model.eval()
        t_img = self.model_transforms[key](proc_img).unsqueeze(0).to(self.device)
        out = model(t_img)
        weights = out["weights"].squeeze(0).cpu().numpy()
        fused = F.normalize(out["fused"], p=2, dim=1).cpu()
        embs = out["embs"]
        normed = [F.normalize(embs[b], p=2, dim=1).cpu() for b in ("global", "local", "fine")]
        fixed = F.normalize((normed[0] + normed[1] + normed[2]) / 3.0, p=2, dim=1)
        return fused, fixed, weights

    @torch.no_grad()
    def search(
        self,
        pil_image,
        severity_pct=0.0,
        model_key="ensemble_7b_8",
        top_k=10,
        ground_truth_pid=None,
        query_camid=None,
        query_filename=None,
    ):
        """Run adaptive and fixed-fusion gallery retrieval and return top-k matches + weights."""
        if model_key not in self.model_labels:
            model_key = self.current_model_key

        self._index_gallery_for_model(model_key)

        proc_img = self.apply_synthetic_occlusion(pil_image, severity_pct)

        buffered = BytesIO()
        proc_img.save(buffered, format="JPEG")
        proc_b64 = f"data:image/jpeg;base64,{base64.b64encode(buffered.getvalue()).decode('utf-8')}"

        t_start = time.perf_counter()
        if model_key == "ensemble_7b_8":
            f7b, fx7b, w7b = self._extract_query("phase7b_scaled", proc_img)
            f8, fx8, w8 = self._extract_query("phase8_option2", proc_img)
            fused = F.normalize(torch.cat([np.sqrt(0.40) * f7b, np.sqrt(0.60) * f8], dim=1), p=2, dim=1)
            fixed_fused = F.normalize(torch.cat([np.sqrt(0.40) * fx7b, np.sqrt(0.60) * fx8], dim=1), p=2, dim=1)
            weights = (0.40 * w7b + 0.60 * w8).tolist()
        else:
            fused, fixed_fused, w_arr = self._extract_query(model_key, proc_img)
            weights = w_arr.tolist()

        g_feats = self.gallery_cache[model_key]

        sims_adaptive = (fused @ g_feats.T).squeeze(0).numpy()
        sims_fixed = (fixed_fused @ g_feats.T).squeeze(0).numpy()

        valid_mask = np.ones(len(self.gallery_items), dtype=bool)
        if query_filename:
            q_base = os.path.basename(query_filename)
            valid_mask &= np.array([name != q_base for name in self.gallery_names], dtype=bool)
        if ground_truth_pid is not None and query_camid is not None:
            same_pid = self.gallery_pids == ground_truth_pid
            has_cross_cam = np.any(same_pid & (self.gallery_cams != query_camid) & valid_mask)
            if has_cross_cam:
                valid_mask &= ~(same_pid & (self.gallery_cams == query_camid))

        sims_adaptive = np.where(valid_mask, sims_adaptive, -np.inf)
        sims_fixed = np.where(valid_mask, sims_fixed, -np.inf)

        top_indices_adaptive = np.argsort(-sims_adaptive)[:top_k]
        top_indices_fixed = np.argsort(-sims_fixed)[:top_k]
        latency_ms = (time.perf_counter() - t_start) * 1000.0

        results_adaptive = []
        for rank, idx in enumerate(top_indices_adaptive):
            g_path, g_pid, g_camid = self.gallery_items[idx]
            fname = os.path.basename(g_path)
            is_match = (ground_truth_pid is not None) and (g_pid == ground_truth_pid)
            results_adaptive.append({
                "rank": rank + 1,
                "filename": fname,
                "person_id": g_pid,
                "camera_id": g_camid,
                "similarity": float(np.clip(sims_adaptive[idx] * 100, 0, 100)),
                "is_match": is_match,
                "url": f"/api/image/gallery/{fname}",
            })

        idx_f0 = top_indices_fixed[0]
        f0_path, f0_pid, f0_camid = self.gallery_items[idx_f0]
        fixed_top1 = {
            "filename": os.path.basename(f0_path),
            "person_id": f0_pid,
            "camera_id": f0_camid,
            "similarity": float(np.clip(sims_fixed[idx_f0] * 100, 0, 100)),
            "is_match": (ground_truth_pid is not None) and (f0_pid == ground_truth_pid),
            "url": f"/api/image/gallery/{os.path.basename(f0_path)}",
        }

        return {
            "processed_image_b64": proc_b64,
            "occlusion_applied": severity_pct > 0,
            "severity_pct": severity_pct,
            "reliability_weights": {
                "global": float(weights[0]),
                "local": float(weights[1]),
                "fine": float(weights[2]),
            },
            "top_matches": results_adaptive,
            "fixed_top1_comparison": fixed_top1,
            "model_used": model_key,
            "ground_truth_pid": ground_truth_pid,
            "query_camera_id": query_camid,
            "latency_ms": round(latency_ms, 1),
            "gallery_size": len(self.gallery_items),
            "device": str(self.device).upper(),
        }
