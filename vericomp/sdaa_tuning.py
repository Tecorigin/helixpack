"""SDAA 数值适配：只留实测有效的一条路径。

背景：Mamba2/SSD 在 SDAA 上以 bf16 跑，组蛋白家族 / GB 三个长序列任务会系统性偏低。
实测唯一有效的做法是 **把 encoder/compressor 主干单独走 fp32**（这两段没有 attention，
可以安全转）；attention 段仍留 bf16，因为 flash 只接受半精度。

其余曾经试过的开关（压缩器 fp32、精确 cumsum、SDPA 固定 MATH、GradScaler 提 scale 等）
在端到端上要么无效、要么只是替代路线，已全部移除，结论记在 sdaa/SDAA_ADAPTATION.md。
"""
from __future__ import annotations

import contextlib
import functools
import os

import torch

# 主干（encoder + compressor）走 fp32；默认关，CUDA 路径零变化。
BB_FP32 = os.environ.get("VERICOMP_BB_FP32", "0") == "1"
# 主干转 fp32 后，attention 的 q/k/v 也是 fp32，flash 只吃 fp16/bf16，必须在这里降回来。
ATTN_BF16 = os.environ.get("VERICOMP_ATTN_BF16", "0") == "1"


def _first_tensor(args, kwargs):
    for value in args:
        if isinstance(value, torch.Tensor):
            return value
    for value in kwargs.values():
        if isinstance(value, torch.Tensor):
            return value
    return None


def bb_fp32_section(fn):
    """把整个方法体放进 autocast(enabled=False)；关闭时直接返回原函数（零开销）。"""
    if not BB_FP32:
        return fn

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        tensor = _first_tensor(args, kwargs)
        ctx = (torch.autocast(device_type=tensor.device.type, enabled=False)
               if tensor is not None else contextlib.nullcontext())
        with ctx:
            return fn(self, *args, **kwargs)

    return wrapper


def attn_dtype(q, k, v):
    """ATTN_BF16：主干 fp32 时把 attention 段单独降为 bf16（flash 的硬要求）。"""
    if ATTN_BF16:
        return q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
    return q, k, v