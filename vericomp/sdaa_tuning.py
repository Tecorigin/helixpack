"""SDAA 数值调优开关（全部 env 控制，默认关；CUDA 路径零变化）。

背景：Mamba2/SSD 在 SDAA 上以 bf16 跑会出现数值漂移甚至 NaN；把敏感段局部
降回 fp32 能稳住，但这些开关都会显著变慢，因此只在定位/兜底时打开。

| env | 默认 | 作用 |
|---|---|---|
| VERICOMP_BB_FP32        | 0 | encoder / compressor 段禁用 autocast（走 fp32） |
| VERICOMP_ATTN_BF16      | 0 | attention 前把 q/k/v 转 bf16（全局 fp32 时 flash 需要半精度） |
| VERICOMP_ALLOC_FP32     | 0 | allocation scores / quota 归一化段走 fp32 |
| VERICOMP_SDPA_MATH      | 0 | SDPA 强制走 MATH backend（绕开 flash / mem-efficient） |
| VERICOMP_GRAD_SCALER    | 0 | SDAA 上启用 GradScaler |
| VERICOMP_GS_INIT_SCALE  | 0 | GradScaler 初始 scale（0=PyTorch 默认） |
| VERICOMP_GS_KEEP_SCALE  | 0 | 每步 update 后把 scale 抬回初值 |
| VERICOMP_GS_FLOOR       | 0 | scale 下限，低于则抬回 |
| VERICOMP_ADAMW_NO_FOREACH | 0 | AdamW foreach=False |

为什么需要「提高初始 scale + 防止下降」：mean-pooling 最多压 4096 个 token，把
上游梯度除 ~4096 倍压到 ~1e-6，大部分 backbone 直接拿到 0 梯度；GradScaler 若
从默认值起步会一路 underflow 下降且不再回升。
"""
from __future__ import annotations

import contextlib
import functools
import os

import torch

BB_FP32 = os.environ.get("VERICOMP_BB_FP32", "0") == "1"
ATTN_BF16 = os.environ.get("VERICOMP_ATTN_BF16", "0") == "1"
ALLOC_FP32 = os.environ.get("VERICOMP_ALLOC_FP32", "0") == "1"
SDPA_MATH = os.environ.get("VERICOMP_SDPA_MATH", "0") == "1"
GRAD_SCALER = os.environ.get("VERICOMP_GRAD_SCALER", "0") == "1"
GS_INIT_SCALE = int(os.environ.get("VERICOMP_GS_INIT_SCALE", "0") or 0)
GS_KEEP_SCALE = os.environ.get("VERICOMP_GS_KEEP_SCALE", "0") == "1"
GS_FLOOR = float(os.environ.get("VERICOMP_GS_FLOOR", "0") or 0)
ADAMW_NO_FOREACH = os.environ.get("VERICOMP_ADAMW_NO_FOREACH", "0") == "1"


def _first_tensor(args, kwargs):
    for value in args:
        if isinstance(value, torch.Tensor):
            return value
    for value in kwargs.values():
        if isinstance(value, torch.Tensor):
            return value
    return None


def _fp32_ctx(tensor):
    if tensor is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=tensor.device.type, enabled=False)


def _section(enabled: bool):
    """把整个方法体放进 autocast(enabled=False) 的装饰器。"""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            if enabled:
                with _fp32_ctx(_first_tensor(args, kwargs)):
                    return fn(self, *args, **kwargs)
            return fn(self, *args, **kwargs)

        return wrapper

    return decorator


bb_fp32_section = _section(BB_FP32)
alloc_fp32_section = _section(ALLOC_FP32)


def attn_dtype(q, k, v):
    """VERICOMP_ATTN_BF16：全局 fp32 时把 attention 段单独降为 bf16。"""
    if ATTN_BF16:
        return q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
    return q, k, v


def make_grad_scaler(device):
    """SDAA 专用 GradScaler；非 sdaa 或未开启时返回 None（调用方走原路径）。"""
    if not (GRAD_SCALER and device.type == "sdaa"):
        return None
    extra = {"init_scale": GS_INIT_SCALE} if GS_INIT_SCALE > 0 else {}
    scaler = torch.amp.GradScaler("sdaa", enabled=True, **extra)
    if GS_KEEP_SCALE:
        init_value = scaler.get_scale()
        original_update = scaler.update

        def _update(new_scale=None, _s=scaler, _o=original_update, _i=init_value):
            _o(new_scale)
            target = max(_i, GS_FLOOR)
            if _s.get_scale() < target:
                try:
                    _s._scale = _s._scale.new_full((), target)
                except Exception:
                    _s._scale = target

        scaler.update = _update
    elif GS_FLOOR > 0:
        original_update = scaler.update

        def _update(new_scale=None, _s=scaler, _o=original_update, _f=GS_FLOOR):
            _o(new_scale)
            if _s.get_scale() < _f:
                try:
                    _s._scale = _s._scale.new_full((), _f)
                except Exception:
                    _s._scale = _f

        scaler.update = _update
    return scaler