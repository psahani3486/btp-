"""
Multi-granular trainer (Phase 4).

Each of the three branches (global / local / fine) is supervised independently:

    L = sum_b CE(logits_b, y)  +  triplet_weight * sum_b triplet(emb_b, y)

Supervising every branch on its own keeps each granularity individually
discriminative, which is what makes the test-time A/B/C fusion ablation fair and
what the later reliability estimator (Phase 5) will weight.
"""

import torch
from tqdm import tqdm

from utils.meters import AverageMeter, accuracy


class MGNTrainer:
    def __init__(self, model, id_loss, triplet_loss, optimizer, scheduler,
                 device, use_amp=True, triplet_weight=1.0, logger=None):
        self.model = model
        self.id_loss = id_loss
        self.triplet_loss = triplet_loss
        self.triplet_weight = triplet_weight
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.use_amp = use_amp and device.type == "cuda"
        self.logger = logger
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def train_one_epoch(self, loader, epoch, max_iters=None):
        self.model.train()
        loss_m, id_m, tri_m, acc_m = (AverageMeter() for _ in range(4))

        lr = self.optimizer.param_groups[0]["lr"]
        pbar = tqdm(loader, desc=f"epoch {epoch}", leave=False)
        for it, batch in enumerate(pbar):
            imgs = batch["image"].to(self.device, non_blocking=True)
            pids = batch["person_id"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=self.use_amp):
                logits, embs = self.model(imgs)
                l_id = sum(self.id_loss(logits[b], pids) for b in logits)
                if self.triplet_loss is not None:
                    l_tri = sum(self.triplet_loss(embs[b].float(), pids) for b in embs)
                else:
                    l_tri = torch.zeros((), device=imgs.device)
                loss = l_id + self.triplet_weight * l_tri

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            bs = imgs.size(0)
            loss_m.update(loss.item(), bs)
            id_m.update(float(l_id.item()), bs)
            tri_m.update(float(l_tri.item()), bs)
            acc_m.update(accuracy(logits["global"].detach(), pids), bs)  # global-branch acc
            pbar.set_postfix(loss=f"{loss_m.avg:.3f}", acc=f"{acc_m.avg:.3f}")

            if max_iters is not None and (it + 1) >= max_iters:
                break

        self.scheduler.step()
        return {"loss": loss_m.avg, "id_loss": id_m.avg,
                "tri_loss": tri_m.avg, "acc": acc_m.avg, "lr": lr}
