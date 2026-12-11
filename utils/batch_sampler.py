"""Class-aware batch sampling for SID-Set experiments.

The sampler preserves the original class-homogeneous batching policy used by
TASK-LVLM adaptation and DAEDALUS training. Each yielded item is a list of
sample indices and can therefore be passed directly as ``batch_sampler`` to a
PyTorch ``DataLoader``.
"""

import random

from torch.utils.data import Sampler


class BatchSampler(Sampler):
    """Yield shuffled, class-homogeneous batches.

    Samples are grouped by the three SID-Set labels, shuffled within each
    class, converted into complete batches, and finally partitioned across
    distributed ranks. Incomplete class-specific batches are intentionally
    dropped to preserve the behavior of the original experiments.
    """

    def __init__(self, dataset, batch_size, world_size=1, rank=0):
        super().__init__(dataset)
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size}")
        if not 0 <= rank < world_size:
            raise ValueError(
                f"rank must satisfy 0 <= rank < world_size, got "
                f"rank={rank}, world_size={world_size}"
            )
        if not hasattr(dataset, "cls_labels"):
            raise AttributeError(
                "The dataset must expose a 'cls_labels' sequence."
            )

        self.dataset = dataset
        self.batch_size = batch_size
        self.world_size = world_size
        self.rank = rank
        self.indices_by_class = {0: [], 1: [], 2: []}

        for index in range(len(dataset)):
            class_id = int(dataset.cls_labels[index])
            if class_id not in self.indices_by_class:
                raise ValueError(
                    f"Unexpected class label {class_id} at dataset index {index}."
                )
            self.indices_by_class[class_id].append(index)

        print(f"\nRank {self.rank} - SID-Set sampler statistics:")
        for class_id, indices in self.indices_by_class.items():
            print(f"Class {class_id}: {len(indices)} images")

        self.original_indices = {
            class_id: indices.copy()
            for class_id, indices in self.indices_by_class.items()
        }

    def __iter__(self):
        indices_by_class = {
            class_id: indices.copy()
            for class_id, indices in self.original_indices.items()
        }

        all_batches = []
        for class_id in indices_by_class:
            class_indices = list(indices_by_class[class_id])
            random.shuffle(class_indices)

            for start in range(
                0,
                len(class_indices) - self.batch_size + 1,
                self.batch_size,
            ):
                all_batches.append(
                    class_indices[start : start + self.batch_size]
                )

        random.shuffle(all_batches)

        if self.world_size > 1:
            batches_per_rank = len(all_batches) // self.world_size
            start = self.rank * batches_per_rank
            end = (self.rank + 1) * batches_per_rank
            all_batches = all_batches[start:end]

        return iter(all_batches)

    def __len__(self):
        total_batches = sum(
            len(indices) // self.batch_size
            for indices in self.original_indices.values()
        )
        if self.world_size > 1:
            return total_batches // self.world_size
        return total_batches
