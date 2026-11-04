"""
PK identity sampler for triplet training.

Batch-hard triplet loss needs each mini-batch to contain several images of the
same identity, otherwise there may be no positive pair to form a triplet. The
standard solution (Hermans et al., "In Defense of the Triplet Loss") is PK
sampling:

    each batch = P identities x K images each   (batch_size = P * K)

so every identity in the batch has K-1 positives and (P-1)*K negatives to mine
hard triplets from.

This sampler yields a flat stream of dataset indices already arranged into such
batches; use it as the DataLoader's `sampler` with `batch_size = P*K` and
`drop_last=True`.
"""

import copy
import random
from collections import defaultdict

import numpy as np
from torch.utils.data import Sampler


class RandomIdentitySampler(Sampler):
    def __init__(self, data_source, batch_size, num_instances):
        """
        Args:
            data_source   : list[(img_path, pid, camid)] (the train split).
            batch_size    : P * K. Must be divisible by num_instances.
            num_instances : K, images per identity per batch.
        """
        if batch_size % num_instances != 0:
            raise ValueError(
                f"[RandomIdentitySampler] batch_size ({batch_size}) must be "
                f"divisible by num_instances ({num_instances})."
            )
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = batch_size // num_instances

        # Map each pid -> list of dataset indices with that identity.
        self.index_dic = defaultdict(list)
        for index, (_, pid, _) in enumerate(data_source):
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())

        # Estimate the epoch length (number of sampled indices).
        self.length = 0
        for pid in self.pids:
            num = len(self.index_dic[pid])
            num = max(num, self.num_instances)   # short ids are padded to K
            self.length += num - num % self.num_instances

    def __iter__(self):
        # For each pid, chop its (optionally padded) images into K-sized chunks.
        batch_idxs_dict = defaultdict(list)
        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                # pad by sampling with replacement so every id can supply K
                idxs = np.random.choice(idxs, size=self.num_instances,
                                        replace=True).tolist()
            random.shuffle(idxs)
            batch = []
            for idx in idxs:
                batch.append(idx)
                if len(batch) == self.num_instances:
                    batch_idxs_dict[pid].append(batch)
                    batch = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []
        # Repeatedly pick P identities and emit one K-chunk from each.
        while len(avai_pids) >= self.num_pids_per_batch:
            selected = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected:
                chunk = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(chunk)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)

        self.length = len(final_idxs)
        return iter(final_idxs)

    def __len__(self):
        return self.length
