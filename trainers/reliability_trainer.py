"""Training loop for Phase 5 Adaptive Reliability Estimator."""

import torch
from tqdm import tqdm

from utils.meters import AverageMeter, accuracy

class ReliabilityTrainer:
    """Trains `ReliabilityMGN` with ID, triplet, balance, and occlusion supervision losses."""

    def __init__(self, model, id_loss, triplet_loss, optimizer, scheduler,
                 device, use_amp=True, triplet_weight=1.0, balance_weight=0.0,
                 sup_weight=0.0, logger=None):
        self.model = model
        self.id_loss = id_loss
        self.triplet_loss = triplet_loss
        self.triplet_weight = triplet_weight
        self.balance_weight = balance_weight
        self.sup_weight = sup_weight
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.use_amp = use_amp and device.type == "cuda"
        self.logger = logger
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.branch_names = list(model.branch_names)
        self.n_branches = len(self.branch_names)

    def train_one_epoch(self, loader, epoch, max_iters=None):
        """Run one training epoch and log mean predicted branch reliability weights."""
        self.model.train()
        loss_m, id_m, tri_m, bal_m, sup_m, acc_m = (AverageMeter() for _ in range(6))
        w_m = [AverageMeter() for _ in self.branch_names]

        lr = self.optimizer.param_groups[0]["lr"]
        pbar = tqdm(loader, desc=f"epoch {epoch}", leave=False)
        for it, batch in enumerate(pbar):
            imgs = batch["image"].to(self.device, non_blocking=True)
            pids = batch["person_id"].to(self.device, non_blocking=True)
            target_r = batch.get("target_r")
            if target_r is not None:
                target_r = target_r.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=self.use_amp):
                fused_logits, fused, weights = self.model(imgs)
                l_id = self.id_loss(fused_logits, pids)
                if self.triplet_loss is not None:
                    l_tri = self.triplet_loss(fused.float(), pids)
                else:
                    l_tri = torch.zeros((), device=imgs.device)

                if self.balance_weight > 0:
                    batch_mean = weights.float().mean(dim=0)
                    l_bal = ((batch_mean - 1.0 / self.n_branches) ** 2).sum()
                else:
                    l_bal = torch.zeros((), device=imgs.device)

                if self.sup_weight > 0 and target_r is not None:
                    logr = torch.log(weights.float().clamp_min(1e-8))
                    l_sup = -(target_r * logr).sum(dim=1).mean()
                else:
                    l_sup = torch.zeros((), device=imgs.device)
                loss = (l_id + self.triplet_weight * l_tri
                        + self.balance_weight * l_bal + self.sup_weight * l_sup)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            bs = imgs.size(0)
            loss_m.update(loss.item(), bs)
            id_m.update(float(l_id.item()), bs)
            tri_m.update(float(l_tri.item()), bs)
            bal_m.update(float(l_bal.item()), bs)
            sup_m.update(float(l_sup.item()), bs)
            acc_m.update(accuracy(fused_logits.detach(), pids), bs)
            wmean = weights.detach().float().mean(dim=0)
            for i in range(len(self.branch_names)):
                w_m[i].update(float(wmean[i].item()), bs)
            pbar.set_postfix(loss=f"{loss_m.avg:.3f}", acc=f"{acc_m.avg:.3f}",
                             w=f"{w_m[0].avg:.2f}/{w_m[1].avg:.2f}/{w_m[2].avg:.2f}")

            if max_iters is not None and (it + 1) >= max_iters:
                break

        self.scheduler.step()
        weights_avg = {b: w_m[i].avg for i, b in enumerate(self.branch_names)}
        return {"loss": loss_m.avg, "id_loss": id_m.avg, "tri_loss": tri_m.avg,
                "bal_loss": bal_m.avg, "sup_loss": sup_m.avg, "acc": acc_m.avg,
                "lr": lr, "weights": weights_avg}
