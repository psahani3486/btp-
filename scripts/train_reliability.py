"""
Phase 5 training: adaptive reliability estimator (the MAIN contribution).

Loads the FROZEN Phase-4 multi-granular backbone+branches
(checkpoints/phase4_mgn.pth) and trains ONLY a small reliability MLP + a
fused-feature identity classifier. The MLP reads the three branch embeddings and
predicts per-image softmax weights R=[Rg,Rl,Rf]; the retrieval feature is
F = Rg*g + Rl*l + Rf*f.

Because training runs on a MIX of clean and synthetically-occluded images
(occlusion_aug in the config), the only way to lower the Re-ID loss on the
occluded ones is to route weight away from the corrupted granularity -> the MLP
learns reliability. Only the MLP trains (backbone frozen) -> tiny VRAM, fast.

Same robust infrastructure as scripts/train_mgn.py (AMP, warmup+step LR,
sleep-prevention, --resume, per-epoch recovery checkpoint). Periodic eval scores
FIXED (equal 1/1/1) vs ADAPTIVE (learned weights) on the CLEAN split; the full
occlusion sweep (the headline experiment) lives in scripts/eval_reliability.py.

Usage:
    python scripts/train_reliability.py --config configs/phase5_reliability.yaml
    # smoke: python scripts/train_reliability.py --config configs/phase5_reliability.yaml \
    #        --epochs 1 --max-iters 15 --exp-name phase5_smoke
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (set_seed, load_config, PROJECT_ROOT, ExperimentLogger,
                   keep_awake)
from data import build_dataloaders
from models import build_model
from losses import build_id_loss, build_triplet_loss
from trainers import ReliabilityTrainer, build_scheduler
from evaluation import extract_reliability_features, score_fixed_vs_adaptive


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/phase5_reliability.yaml")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-iters", type=int, default=None)
    p.add_argument("--exp-name", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--resume-dir", type=str, default=None,
                   help="continue logging into this existing experiment dir "
                        "(so a resumed run completes the original train_log.txt)")
    return p.parse_args()


def build_trainable_optimizer(cfg, model):
    """Adam over ONLY the trainable params (MLP + fused classifier).

    build_optimizer would sweep model.parameters(), dragging the frozen backbone
    into the optimizer state for no reason; here we optimize just what trains.
    """
    o = cfg.get("optim", {})
    lr = o.get("base_lr", 3.5e-4)
    wd = o.get("weight_decay", 5e-4)
    name = o.get("name", "adam").lower()
    params = model.trainable_parameters()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=wd,
                               momentum=o.get("momentum", 0.9))
    raise ValueError(f"[optim] Unknown optimizer '{name}' (use 'adam' or 'sgd').")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["max_epochs"] = args.epochs
    if args.exp_name is not None:
        cfg["exp_name"] = args.exp_name

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger = ExperimentLogger(os.path.join(PROJECT_ROOT, "experiments"),
                              cfg["exp_name"], cfg, resume_dir=args.resume_dir)
    awake = keep_awake()
    logger.log(f"device={device} amp={cfg['train']['use_amp']} sleep_prevented={awake}")

    dm, loaders = build_dataloaders(cfg, verbose=True)
    num_classes = dm.num_train_pids
    occ = cfg.get("occlusion_aug", {}) or {}
    logger.log(f"num_train_pids = {num_classes} | occlusion_aug enabled={occ.get('enabled', False)} "
               f"p={occ.get('p')} area=[{occ.get('min_area')},{occ.get('max_area')}] fill={occ.get('fill')}")

    # Build the reliability model and load the FROZEN Phase-4 weights into its MGN.
    model = build_model(cfg, num_classes).to(device)
    p4_path = os.path.join(PROJECT_ROOT, cfg["phase4_checkpoint"])
    p4 = torch.load(p4_path, map_location=device, weights_only=False)
    model.mgn.load_state_dict(p4["model"], strict=True)   # raises if any key mismatches
    logger.log(f"loaded frozen Phase-4 backbone from {cfg['phase4_checkpoint']} "
               f"(epoch {p4.get('epoch')})")

    id_loss = build_id_loss(cfg, num_classes)
    tw = cfg.get("loss", {}).get("triplet_weight", 0.0)
    bw = cfg.get("loss", {}).get("balance_weight", 0.0)
    sw = cfg.get("loss", {}).get("sup_weight", 0.0)
    triplet_loss = build_triplet_loss(cfg) if tw > 0 else None
    optimizer = build_trainable_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)

    total = sum(p.numel() for p in model.parameters()) / 1e6
    train_n = sum(p.numel() for p in model.trainable_parameters()) / 1e6
    logger.log(f"model=reliability total={total:.1f}M trainable={train_n:.3f}M "
               f"(backbone frozen) rel_hidden={cfg['model']['rel_hidden']} "
               f"triplet_weight={tw} balance_weight={bw} sup_weight={sw}")

    trainer = ReliabilityTrainer(model, id_loss, triplet_loss, optimizer, scheduler,
                                 device, use_amp=cfg["train"]["use_amp"],
                                 triplet_weight=tw, balance_weight=bw,
                                 sup_weight=sw, logger=logger)

    max_epochs = cfg["train"]["max_epochs"]
    eval_period = cfg["train"]["eval_period"]
    best_rank1 = -1.0
    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{cfg['exp_name']}.pth")
    last_path = os.path.join(ckpt_dir, f"{cfg['exp_name']}_last.pth")

    start_epoch = 1
    if args.resume is not None:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        start_epoch = ck.get("epoch", 0) + 1
        for _ in range(start_epoch - 1):
            scheduler.step()
        best_rank1 = ck.get("best_rank1", -1.0)
        logger.log(f"RESUMED from {args.resume} at epoch {ck.get('epoch')} "
                   f"-> continue at {start_epoch} (lr {optimizer.param_groups[0]['lr']:.2e})")

    def run_eval(epoch):
        """FIXED vs ADAPTIVE on the CLEAN split; also report mean learned weights."""
        qf, qw, q_pids, q_camids = extract_reliability_features(
            model, loaders["query"], device, use_amp=cfg["train"]["use_amp"], desc="query")
        gf, gw, g_pids, g_camids = extract_reliability_features(
            model, loaders["gallery"], device, use_amp=cfg["train"]["use_amp"], desc="gallery")
        res = score_fixed_vs_adaptive(model.branch_names,
                                      qf, qw, q_pids, q_camids,
                                      gf, gw, g_pids, g_camids)
        wmean = qw.mean(dim=0)   # mean learned weights over the query set
        wstr = "/".join(f"{model.branch_names[i]} {wmean[i]:.3f}" for i in range(len(model.branch_names)))
        for rule in ("fixed", "adaptive"):
            r = res[rule]
            logger.log(f"    [{rule:8s}] Rank-1 {r['rank1']*100:.2f}  Rank-5 {r['rank5']*100:.2f}  "
                       f"Rank-10 {r['rank10']*100:.2f}  mAP {r['mAP']*100:.2f}")
        logger.log(f"    mean query weights: {wstr}")
        return res

    for epoch in range(start_epoch, max_epochs + 1):
        stats = trainer.train_one_epoch(loaders["train"], epoch, max_iters=args.max_iters)
        w = stats["weights"]
        logger.log(f"epoch {epoch:3d}/{max_epochs} | loss {stats['loss']:.4f} "
                   f"(id {stats['id_loss']:.4f} tri {stats['tri_loss']:.4f} "
                   f"bal {stats['bal_loss']:.4f} sup {stats['sup_loss']:.4f}) | "
                   f"acc {stats['acc']:.4f} | lr {stats['lr']:.2e} | "
                   f"w g/l/f {w['global']:.3f}/{w['local']:.3f}/{w['fine']:.3f}")
        logger.log_epoch(epoch, **{k: v for k, v in stats.items() if k != "weights"})

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "num_classes": num_classes, "config": cfg,
                    "best_rank1": best_rank1}, last_path)

        if epoch == max_epochs or (eval_period > 0 and epoch % eval_period == 0):
            res = run_eval(epoch)
            a_rank1 = res["adaptive"]["rank1"]
            if a_rank1 > best_rank1:
                best_rank1 = a_rank1
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "num_classes": num_classes, "config": cfg,
                            "metrics": res, "best_rank1": best_rank1}, ckpt_path)
                logger.log(f"  saved best checkpoint (adaptive clean Rank-1 {a_rank1*100:.2f}) -> {ckpt_path}")

    logger.log("Done. Run scripts/eval_reliability.py for the occlusion sweep (fixed vs adaptive).")
    logger.set_final({"best_adaptive_clean_rank1": best_rank1}, ckpt_path)


if __name__ == "__main__":
    main()
