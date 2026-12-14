"""Experiment directory logger writing text logs and JSON epoch metrics."""

import json
import os
import time
from datetime import datetime

import yaml

class ExperimentLogger:
    """Manages experiment run directories (`config.yaml`, `train_log.txt`, `metrics.json`)."""

    def __init__(self, root, exp_name, cfg, resume_dir=None):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        resuming = resume_dir is not None and os.path.isdir(resume_dir)
        self.exp_dir = resume_dir if resuming else os.path.join(root, f"{exp_name}_{ts}")
        os.makedirs(self.exp_dir, exist_ok=True)

        self.txt_path = os.path.join(self.exp_dir, "train_log.txt")
        self.json_path = os.path.join(self.exp_dir, "metrics.json")

        if resuming:

            self.record = {"exp_name": exp_name, "timestamp": ts, "config": cfg,
                           "epochs": [], "final": {}, "checkpoint": None}
            if os.path.exists(self.json_path):
                try:
                    with open(self.json_path, encoding="utf-8") as f:
                        self.record = json.load(f)
                except (json.JSONDecodeError, OSError):
                    pass

            self._base_elapsed = float(self.record.get("elapsed_sec") or 0.0)
            self._t0 = time.time()
            self.log(f"RESUMED logging into existing dir: {self.exp_dir}")
        else:

            with open(os.path.join(self.exp_dir, "config.yaml"), "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            self.record = {
                "exp_name": exp_name,
                "timestamp": ts,
                "config": cfg,
                "epochs": [],
                "final": {},
                "checkpoint": None,
            }
            self._base_elapsed = 0.0
            self._t0 = time.time()
            self.log(f"Experiment dir: {self.exp_dir}")

    def log(self, msg):
        """Print a timestamped message and append it to `train_log.txt`."""
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line)
        with open(self.txt_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _elapsed(self):

        return round(self._base_elapsed + (time.time() - self._t0), 1)

    def log_epoch(self, epoch, **kv):
        """Record per-epoch metrics and flush `metrics.json`."""
        entry = {"epoch": epoch, **kv}
        self.record["epochs"].append(entry)

        self.record["elapsed_sec"] = self._elapsed()
        self._flush()

    def set_final(self, metrics, checkpoint_path):
        self.record["final"] = {k: v for k, v in metrics.items() if k != "cmc"}
        self.record["checkpoint"] = checkpoint_path
        self.record["elapsed_sec"] = self._elapsed()
        self._flush()

    def _flush(self):
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self.record, f, indent=2)
