"""PK-sampler yielding `P` identities with `K` instances per batch for triplet loss."""

import copy
import random
from collections import defaultdict

import numpy as np
from torch.utils.data import Sampler

class RandomIdentitySampler(Sampler):
    """Samples `batch_size // num_instances` PIDs per batch, `num_instances` images each."""

    def __init__(self, data_source, batch_size, num_instances):
        if batch_size % num_instances != 0:
            raise ValueError(
                f"[RandomIdentitySampler] batch_size ({batch_size}) must be "
                f"divisible by num_instances ({num_instances})."
            )
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = batch_size // num_instances

        self.index_dic = defaultdict(list)
        for index, (_, pid, _) in enumerate(data_source):
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())

        self.length = 0
        for pid in self.pids:
            num = len(self.index_dic[pid])
            num = max(num, self.num_instances)
            self.length += num - num % self.num_instances

    def __iter__(self):
        """Shuffle per-PID chunks and yield flattened batch indices."""
        batch_idxs_dict = defaultdict(list)
        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:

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
