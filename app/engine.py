"""
Re-ID Inference Engine for Web Demo.
Handles model loading, gallery feature extraction & caching, and real-time query matching.
"""

import os
import glob
import time
import base64
from io import BytesIO
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image, ImageDraw

from models.reliability import build_reliability
from models.domain import DomainGeneralizableModel
from utils.config import load_config
from data.dukemtmc import DukeMTMC


class ReIDEngine:
    def __init__(self, duke_root="DukeMTMC-reID", device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.duke_root = duke_root
        self.cfg = load_config("configs/phase5_reliability.yaml")
        
        # Preprocessing transforms (256x128 standard Re-ID size)
        self.transform = T.Compose([
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(mean=self.cfg["input"]["pixel_mean"], std=self.cfg["input"]["pixel_std"]),
        ])
        
        self.models = {}
        self._load_models()
        self._setup_gallery()

    def _load_models(self):
        print(f"[Engine] Loading Re-ID models on {self.device}...")
        
        # 1. Phase 5 Adaptive Reliability Model
        p5_path = "checkpoints/phase5_reliability_sup.pth"
        if os.path.exists(p5_path):
            m5 = build_reliability(self.cfg, num_classes=751).to(self.device)
            ckpt = torch.load(p5_path, map_location=self.device, weights_only=False)
            sd = ckpt["model"] if "model" in ckpt else ckpt
            m5.load_state_dict(sd, strict=False)
            m5.eval()
            self.models["phase5_adaptive"] = m5
            print("  -> Phase 5 Adaptive Reliability model loaded.")

        # 2. Phase 6 Domain Generalizable Model
        p6_path = "checkpoints/phase6_domain_generalizable.pth"
        if os.path.exists(p6_path):
            m5_base = build_reliability(self.cfg, num_classes=751)
            m6 = DomainGeneralizableModel(m5_base, num_domains=6).to(self.device)
            ckpt = torch.load(p6_path, map_location=self.device, weights_only=False)
            sd = ckpt["model"] if "model" in ckpt else ckpt
            m6.load_state_dict(sd, strict=False)
            m6.eval()
            self.models["phase6_domain"] = m6
            print("  -> Phase 6 Domain Generalizable model loaded.")

        self.current_model_key = "phase6_domain" if "phase6_domain" in self.models else "phase5_adaptive"

    def _setup_gallery(self):
        print("[Engine] Setting up gallery index...")
        self.dm = DukeMTMC(self.duke_root, verbose=False)

        # Ensure EVERY sample query PID shown in the UI has matching gallery images
        sample_q_pids = {s["person_id"] for s in self.get_sample_queries(count=16)}

        selected_set = set()
        selected_gallery = []
        per_pid_counts = {}

        # Add up to 15 gallery images for each of the 16 sample PIDs
        for item in self.dm.gallery:
            pid = item[1]
            if pid in sample_q_pids and per_pid_counts.get(pid, 0) < 15:
                selected_gallery.append(item)
                selected_set.add(item[0])
                per_pid_counts[pid] = per_pid_counts.get(pid, 0) + 1

        # Fill up to 600 with diverse gallery distractors
        for item in self.dm.gallery:
            if len(selected_gallery) >= 600:
                break
            if item[0] not in selected_set:
                selected_gallery.append(item)
                selected_set.add(item[0])

        self.gallery_items = selected_gallery
        print(f"[Engine] Selected {len(self.gallery_items)} gallery candidates across {len(per_pid_counts)} sample PIDs.")

        # Extract features for current model
        self.gallery_cache = {}
        self._index_gallery_for_model(self.current_model_key)

    @torch.no_grad()
    def _index_gallery_for_model(self, model_key):
        if model_key in self.gallery_cache:
            return

        cache_dir = "cache"
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, f"gallery_{model_key}_v2_{len(self.gallery_items)}.pt")
        
        if os.path.exists(cache_file):
            print(f"[Engine] Loading cached gallery features for {model_key} from {cache_file}...")
            self.gallery_cache[model_key] = torch.load(cache_file, map_location="cpu", weights_only=False)
            print(f"[Engine] Loaded {self.gallery_cache[model_key].shape[0]} gallery vectors.")
            return

        print(f"[Engine] Extracting gallery features in batches for {model_key}...")
        model = self.models[model_key]
        model.eval()

        feats = []
        batch_size = 32
        for i in range(0, len(self.gallery_items), batch_size):
            batch_items = self.gallery_items[i : i + batch_size]
            imgs = [self.transform(Image.open(p).convert("RGB")) for p, _, _ in batch_items]
            t_imgs = torch.stack(imgs, dim=0).to(self.device)
            out = model(t_imgs)
            fused = out["fused"]
            fused = F.normalize(fused, p=2, dim=1)
            feats.append(fused.cpu())

        cat_feats = torch.cat(feats, dim=0) # [N, 512]
        self.gallery_cache[model_key] = cat_feats
        torch.save(cat_feats, cache_file)
        print(f"[Engine] Gallery indexed & cached successfully: {cat_feats.shape}")

    def get_sample_queries(self, count=16):
        """Return a curated list of diverse sample queries with metadata & preview URL."""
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
        """
        severity_pct: 0 to 70 (%)
        Draws a gray occlusion obstacle covering the specified fraction of the image.
        """
        if severity_pct <= 0:
            return pil_img, None

        w, h = pil_img.size
        occ_img = pil_img.copy()
        draw = ImageDraw.Draw(occ_img)

        # Calculate occlusion box area = w * h * (severity_pct / 100)
        area_ratio = severity_pct / 100.0
        # Aspect ratio between 0.5 and 2.0
        box_w = int(w * np.sqrt(area_ratio) * 1.2)
        box_h = int(h * np.sqrt(area_ratio) * 0.8)
        box_w = min(w - 2, max(10, box_w))
        box_h = min(h - 2, max(10, box_h))

        # Position box in the middle or upper torso
        x0 = (w - box_w) // 2
        y0 = int(h * 0.25)
        x1 = x0 + box_w
        y1 = min(h - 2, y0 + box_h)

        # Fill with obstacle color (neutral surveillance obstacle)
        draw.rectangle([x0, y0, x1, y1], fill=(128, 128, 128), outline=(60, 60, 60), width=2)
        box_coords = [x0, y0, x1, y1]
        return occ_img, box_coords

    @torch.no_grad()
    def search(self, pil_image, severity_pct=0.0, model_key="phase6_domain", top_k=10, ground_truth_pid=None):
        if model_key not in self.models:
            model_key = self.current_model_key

        self._index_gallery_for_model(model_key)
        model = self.models[model_key]
        model.eval()

        # Apply synthetic occlusion if requested
        proc_img, box_coords = self.apply_synthetic_occlusion(pil_image, severity_pct)

        # Convert processed image to base64 for frontend display
        buffered = BytesIO()
        proc_img.save(buffered, format="JPEG")
        proc_b64 = f"data:image/jpeg;base64,{base64.b64encode(buffered.getvalue()).decode('utf-8')}"

        # Tensor transform
        t_start = time.perf_counter()
        t_img = self.transform(proc_img).unsqueeze(0).to(self.device)

        # Forward pass
        out = model(t_img)
        weights = out["weights"].squeeze(0).cpu().numpy().tolist() # [Rg, Rl, Rf]
        fused = out["fused"]
        fused = F.normalize(fused, p=2, dim=1).cpu() # [1, 512]

        # Also compute Fixed Equal Fusion feature (1/3, 1/3, 1/3) for comparison
        embs = out["embs"]
        normed = [F.normalize(embs[b], p=2, dim=1).cpu() for b in ["global", "local", "fine"]]
        fixed_fused = (normed[0] + normed[1] + normed[2]) / 3.0
        fixed_fused = F.normalize(fixed_fused, p=2, dim=1)

        # Cosine similarity against gallery
        g_feats = self.gallery_cache[model_key] # [N, 512]
        
        sims_adaptive = (fused @ g_feats.T).squeeze(0).numpy() # [N]
        sims_fixed = (fixed_fused @ g_feats.T).squeeze(0).numpy() # [N]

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

        # Fixed top-1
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
            "latency_ms": round(latency_ms, 1),
            "gallery_size": len(self.gallery_items),
            "device": str(self.device).upper(),
        }
