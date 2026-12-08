"""
Train Phase 7: ResNet50-IBN-a + Unfrozen Differential-LR + Progressive GRL + Occlusion Supervision.
Supports evaluation with Flip-TTA and k-Reciprocal Re-Ranking.

Usage:
    python scripts/train_phase7_dg.py --config configs/phase7_ibn_unfrozen_dg.yaml
    python scripts/train_phase7_dg.py --config configs/phase7_ibn_unfrozen_dg.yaml --max-epochs 2 --max-iters 5
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import set_seed, load_config, PROJECT_ROOT
from data import build_dataloaders
from models import build_model
from losses import build_id_loss, build_triplet_loss
from trainers import (DomainDGTrainer, build_differential_optimizer,
                      build_scheduler)
from evaluation import extract_features_tta, k_reciprocal_rerank, eval_market1501


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/phase7_ibn_unfrozen_dg.yaml")
    p.add_argument("--init-checkpoint", default=None, help="Optional Phase 4/5/6 checkpoint to warm-start")
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--max-iters", type=int, default=None)
    p.add_argument("--eval-period", type=int, default=None)
    p.add_argument("--flip-tta", action="store_true", default=True)
    p.add_argument("--use-rerank", action="store_true", default=True)
    args = p.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dm, loaders = build_dataloaders(cfg, verbose=True)
    model = build_model(cfg, dm.num_train_pids).to(device)

    if args.init_checkpoint and os.path.exists(args.init_checkpoint):
        ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        sd = ckpt.get("model", ckpt)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[init] Warm-started from {args.init_checkpoint} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")

    id_loss = build_id_loss(cfg, dm.num_train_pids).to(device)
    triplet_loss = build_triplet_loss(cfg)
    optimizer = build_differential_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)

    tr = cfg["train"]
    lo = cfg["loss"]
    max_epochs = args.max_epochs or tr["max_epochs"]
    eval_period = args.eval_period if args.eval_period is not None else tr.get("eval_period", 10)

    trainer = DomainDGTrainer(
        model=model,
        id_loss=id_loss,
        triplet_loss=triplet_loss,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        max_epochs=max_epochs,
        use_amp=tr.get("use_amp", True),
        triplet_weight=lo.get("triplet_weight", 1.0),
        sup_weight=lo.get("sup_weight", 1.0),
        domain_weight=lo.get("domain_weight", 0.2),
        branch_aux_weight=lo.get("branch_aux_weight", 0.5),
        progressive_grl=tr.get("progressive_grl", True),
        max_grl_alpha=cfg.get("domain_model", {}).get("alpha", 1.0),
        grad_clip=tr.get("grad_clip", 5.0),
    )

    best_rank1 = -1.0
    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{cfg['exp_name']}.pth")

    for epoch in range(1, max_epochs + 1):
        stats = trainer.train_one_epoch(loaders["train"], epoch, max_iters=args.max_iters)
        w = stats["weights"]
        print(f"Epoch {epoch:2d}/{max_epochs} | loss={stats['loss']:.4f} "
              f"id_acc={stats['id_acc']*100:.1f}% cam_acc={stats['cam_acc']*100:.1f}% "
              f"R={w['global']:.2f}/{w['local']:.2f}/{w['fine']:.2f}")

        if (eval_period > 0 and epoch % eval_period == 0) or (eval_period > 0 and epoch == max_epochs):
            qf, qp, qc = extract_features_tta(
                model, loaders["query"], device, kind="domain",
                use_amp=tr.get("use_amp", True), flip_tta=args.flip_tta
            )
            gf, gp, gc = extract_features_tta(
                model, loaders["gallery"], device, kind="domain",
                use_amp=tr.get("use_amp", True), flip_tta=args.flip_tta
            )
            if args.use_rerank:
                distmat = k_reciprocal_rerank(qf, gf, device=device)
            else:
                qf_n = torch.nn.functional.normalize(qf, p=2, dim=1)
                gf_n = torch.nn.functional.normalize(gf, p=2, dim=1)
                distmat = (2.0 - 2.0 * (qf_n @ gf_n.t())).clamp(min=0.0).numpy()

            cmc, m_ap = eval_market1501(distmat, qp, gp, qc, gc, max_rank=10)
            print(f"  [Eval] Rank-1={cmc[0]*100:.2f}% | Rank-5={cmc[4]*100:.2f}% | "
                  f"Rank-10={cmc[9]*100:.2f}% | mAP={m_ap*100:.2f}%")

            if float(cmc[0]) >= best_rank1:
                best_rank1 = float(cmc[0])
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "metrics": {
                        "rank1": float(cmc[0]),
                        "rank5": float(cmc[4]),
                        "rank10": float(cmc[9]),
                        "mAP": float(m_ap),
                        "cam_acc": float(stats["cam_acc"] * 100),
                    },
                }, ckpt_path)
                print(f"  -> Saved best checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
