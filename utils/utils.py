"""Shared constants and lightweight runtime utilities for DAEDALUS."""

from enum import Enum

import numpy as np
import torch
import torch.distributed as dist


IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_IMAGE_PATCH_TOKEN = "<im_patch>"
DEFAULT_IM_START_TOKEN = "<im_start>"
DEFAULT_IM_END_TOKEN = "<im_end>"


class Summary(Enum):
    """Aggregation mode used when formatting metric summaries."""

    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3


class AverageMeter:
    """Track the current value, running sum, count, and average."""

    def __init__(self, name, fmt=":f", summary_type=Summary.AVERAGE):
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def all_reduce(self):
        """Aggregate the accumulated statistics across distributed ranks."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if isinstance(self.sum, np.ndarray):
            total = torch.tensor(
                self.sum.tolist() + [self.count],
                dtype=torch.float32,
                device=device,
            )
        else:
            total = torch.tensor(
                [self.sum, self.count],
                dtype=torch.float32,
                device=device,
            )

        dist.all_reduce(total, dist.ReduceOp.SUM, async_op=False)
        if total.shape[0] > 2:
            self.sum = total[:-1].cpu().numpy()
            self.count = total[-1].cpu().item()
        else:
            self.sum, self.count = total.tolist()
        self.avg = self.sum / (self.count + 1e-5)

    def __str__(self):
        format_string = "{name} {val" + self.fmt + "} ({avg" + self.fmt + "})"
        return format_string.format(**self.__dict__)

    def summary(self):
        if self.summary_type is Summary.NONE:
            format_string = ""
        elif self.summary_type is Summary.AVERAGE:
            format_string = "{name} {avg:.3f}"
        elif self.summary_type is Summary.SUM:
            format_string = "{name} {sum:.3f}"
        elif self.summary_type is Summary.COUNT:
            format_string = "{name} {count:.3f}"
        else:
            raise ValueError(
                f"Invalid summary type: {self.summary_type!r}"
            )
        return format_string.format(**self.__dict__)


def intersectionAndUnionGPU(output, target, K, ignore_index=255):
    """Compute class-wise intersection, union, and target area on GPU."""
    if output.dim() not in (1, 2, 3):
        raise ValueError(
            f"Expected a 1D, 2D, or 3D output tensor, got {output.dim()}D."
        )
    if output.shape != target.shape:
        raise ValueError(
            f"Output and target shapes must match: "
            f"{tuple(output.shape)} vs. {tuple(target.shape)}"
        )

    output = output.view(-1)
    target = target.view(-1)
    output[target == ignore_index] = ignore_index
    intersection = output[output == target]

    area_intersection = torch.histc(
        intersection,
        bins=K,
        min=0,
        max=K - 1,
    )
    area_output = torch.histc(output, bins=K, min=0, max=K - 1)
    area_target = torch.histc(target, bins=K, min=0, max=K - 1)
    area_union = area_output + area_target - area_intersection
    return area_intersection, area_union, area_target


class ProgressMeter:
    """Format and display a collection of ``AverageMeter`` objects."""

    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries.extend(str(meter) for meter in self.meters)
        print("\t".join(entries))

    def display_summary(self):
        entries = [" *"]
        entries.extend(meter.summary() for meter in self.meters)
        print(" ".join(entries))

    @staticmethod
    def _get_batch_fmtstr(num_batches):
        num_digits = len(str(num_batches // 1))
        format_string = "{:" + str(num_digits) + "d}"
        return "[" + format_string + "/" + format_string.format(num_batches) + "]"


def dict_to_cuda(input_dict):
    """Move tensor values in a batch dictionary to the current CUDA device."""
    for key, value in input_dict.items():
        if isinstance(value, torch.Tensor):
            input_dict[key] = value.cuda(non_blocking=True)
        elif (
            isinstance(value, list)
            and len(value) > 0
            and isinstance(value[0], torch.Tensor)
        ):
            input_dict[key] = [
                tensor.cuda(non_blocking=True) for tensor in value
            ]
    return input_dict
