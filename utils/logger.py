"""
Experiment logging for reproducibility.

Every training run creates a timestamped experiment folder under experiments/
containing:
  - config.yaml      : an exact copy of the resolved config used.
  - train_log.txt    : human-readable per-epoch log (also echoed to console).
  - metrics.json     : structured record (config summary, per-epoch losses,
                       final Rank-1/5/10 + mAP, checkpoint path, timing).

This is what makes results traceable: given metrics.json you can see exactly how
a number was produced.
"""

import json
import os
import time
from datetime import datetime

import yaml


class ExperimentLogger:
    def __init__(self, root, exp_name, cfg, resume_dir=None):
        """
        Args:
            root, exp_name : a new run logs to <root>/<exp_name>_<timestamp>/.
            resume_dir     : if given (and it exists), REUSE that experiment dir
                             instead of creating a new one -- so a --resume run
                             continues the ORIGINAL train_log.txt / metrics.json
                             rather than scattering its epochs into a fresh dir.
                             The original config.yaml is kept untouched.
        """
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        resuming = resume_dir is not None and os.path.isdir(resume_dir)
        self.exp_dir = resume_dir if resuming else os.path.join(root, f"{exp_name}_{ts}")
        os.makedirs(self.exp_dir, exist_ok=True)

        self.txt_path = os.path.join(self.exp_dir, "train_log.txt")
        self.json_path = os.path.join(self.exp_dir, "metrics.json")

        if resuming:
            # Continue the existing record so the completed run has all epochs.
            self.record = {"exp_name": exp_name, "timestamp": ts, "config": cfg,
                           "epochs": [], "final": {}, "checkpoint": None}
            if os.path.exists(self.json_path):
                try:
                    with open(self.json_path, encoding="utf-8") as f:
                        self.record = json.load(f)
                except (json.JSONDecodeError, OSError):
                    pass   # start fresh record if the old json is unreadable
            # Carry the prior run's elapsed time forward so elapsed_sec is the
            # cumulative training time across the resume, not just this segment.
            self._base_elapsed = float(self.record.get("elapsed_sec") or 0.0)
            self._t0 = time.time()
            self.log(f"RESUMED logging into existing dir: {self.exp_dir}")
        else:
            # Save an exact copy of the config that produced this run.
            with open(os.path.join(self.exp_dir, "config.yaml"), "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            self.record = {
                "exp_name": exp_name,
                "timestamp": ts,
                "config": cfg,
                "epochs": [],       # list of per-epoch dicts
                "final": {},        # final metrics
                "checkpoint": None,
            }
            self._base_elapsed = 0.0
            self._t0 = time.time()
            self.log(f"Experiment dir: {self.exp_dir}")

    def log(self, msg):
        """Print to console and append to the text log."""
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line)
        with open(self.txt_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _elapsed(self):
        """Cumulative training seconds (prior segments + this one)."""
        return round(self._base_elapsed + (time.time() - self._t0), 1)

    def log_epoch(self, epoch, **kv):
        """Record one epoch's scalars (loss, acc, lr, ...) to the json record."""
        entry = {"epoch": epoch, **kv}
        self.record["epochs"].append(entry)
        # Keep elapsed current each epoch so even a killed run records its time
        # (and a later resume can carry it forward).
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
