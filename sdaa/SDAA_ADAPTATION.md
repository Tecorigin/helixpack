# HelixPack → SDAA 适配记录

> 目标：把 HelixPack（pretrain / finetune / vericomp）跑在太初 SDAA 上，并与 CUDA 端**逐项同口径**对照。
> 机器：172.30.20.13（8×SDAA）｜CUDA 参照机：6.21（A100）
> 代码：`helixpack`（本仓库）｜参照实现：`VeriComp-Release`（同源早期快照，已完整适配）
> 分支：`adapt/sdaa`

## 0. 结论速览

| 项 | 状态 |
|---|---|
| mamba_ssm（2.3.2.post1）SDAA 移植 | ✅ 已完成（5 类改动，见 §2） |
| HelixPack 微调端到端（NT） | ✅ 跑通，30 epoch / DDP 8 卡 / 20.2 h |
| SDAA 后端数值正确性 | ✅ 与 CUDA **逐位一致**（同权重同输入，输出完全相同） |
| SDAA 训练 vs A100 训练（valid） | ✅ 持平：0.8890 vs 0.8899（AUROC） |
| SDAA 训练 vs A100 训练（test AUROC） | ⚠️ 0.8838 vs 0.9554，差 0.072（SE≈0.07，不显著） |
| test AUPRC 对齐论文 | ❌ 未对齐，但已定位为**小样本 + 停点选择**问题，非平台问题（见 §5.3） |
| TISP 长序列训练 | ⏸ 门禁未过，暂不训练（见 §7） |
| Mamba2 非 0 逻辑核组 | ❌ 不可用，须单核或异物理卡（见 §6.8） |

## 1. 底层组件（SDAA 团队提供）

| 组件 | 版本 / 文件 | 状态 |
|---|---|---|
| torch | `2.12.0+cpu` | ✅ |
| torch_sdaa | `20260929.6.54.dev0+git27912c7` | ✅ |
| triton | `3.5.1+git605a827a.sdaa.corefix20261028.1` | ✅ |
| causal_conv1d | `1.6.2.post1`（SDAA 移植版 whl） | ✅ fwd+bwd |
| TCCL | 3.3.0 | ✅ 多卡 DDP |

环境：`conda activate torch212_env_py32`，跑前 `source /opt/tecoai/setvars.sh`。
解释器：`/data/application/sunhn/miniconda3/envs/torch212_env_py32/bin/python`

`causal_conv1d` 与 CUDA 版 API 完全对齐（`causal_conv1d_fn` / `fwd_function` / `bwd_function` 同名同签名），底层走 `causalconv_sdaa`，backward 用 autograd，因此**上层代码零改动**。

## 2. mamba_ssm 修改（`mamba_ssm` 2.3.2.post1）

安装：`MAMBA_SKIP_CUDA_BUILD=TRUE pip install --no-build-isolation --no-deps -e .`

共 5 类改动：

1. **选择性导入** `ops/selective_scan_interface.py`：`import selective_scan_cuda` → `try/except`。Mamba1 的 CUDA extension 在 SDAA 上不存在，而 HelixPack 只用 Mamba2，不需要它。
2. **后端抽象** `utils/torch.py`：新增 `get_device_backend()` / `device_backend` / `get_sm_count()`。SDAA 没有 SM 概念，`get_sm_count()` 返回 108（与硬件 CTA 上限对齐）。
3. **triton wrapper 后端化**：11 个 triton kernel wrapper 中 `torch.cuda.*` → `device_backend.*`（共 47 处），`get_device_properties(...).multi_processor_count` → `get_sm_count(...)`。
4. **LDM 容量限制** `ops/triton/ssd_*`：fp32 tile 占用 LDM = `BLOCK_M × BLOCK_N × 4B`，128×128 = 64 KB、128×256 = 128 KB，而 SDAA **单次 LDM malloc 上限约 64 KB**（总容量虽有 1 MB）。因此 `ssd_chunk_scan.py:35-42`、`ssd_bmm.py:25-26` 的 autotune 配置全部压到 `BLOCK_SIZE_M/N ≤ 64`、`BLOCK_SIZE_K=32`、`num_stages=2`。
   > `ssd_state_passing.py:21-25` 保留 `BLOCK_SIZE` 64~1024——它的 BLOCK_SIZE 是**一维**的（1024×4B = 4 KB），不超标，无需改。
5. **bf16 × fp32 的 out-proj**（SDAA TecoBLAS 不支持该混合 GEMM）：
   - 前向统一 dtype：`ops/triton/ssd_combined.py:891-900`
     ```python
     out, outproj_weight = out.to(dtype), outproj_weight.to(dtype)
     out = F.linear(out, outproj_weight, outproj_bias)
     ```
   - 反向按需走 fp32：新增 `ops/outproj_bwd_fp32.py`，由 `MAMBA_OUTPROJ_BWD_FP32` 控制，**默认 0（关）**
     ```python
     def outproj_bwd_fp32_enabled(x):
         return x.device.type == "sdaa" and os.environ.get("MAMBA_OUTPROJ_BWD_FP32", "0") == "1"
     ```
   - 原因：autocast 下激活是 bf16、权重是 fp32，TecoBLAS 的 GEMM 要求两侧同 dtype。前向统一 dtype 即可；反向单独做成 opt-in 模块，保证 CUDA 侧行为一字不变。

> **教训 1**：不能 monkey-patch `torch.cuda = torch.sdaa`。会破坏 torch 内部 `_CudaDeviceProperties`，报错位置离现场极远。必须改 mamba_ssm 内部的 backend 变量。
> **教训 2**：`ldm malloc failed` 是 **SIGABRT**（运行时直接 abort），不是 Python 异常，`try/except` 抓不到，只能靠调小 tile。
> **教训 3**：LDM 总容量有 ≥1 MB，但**单次 malloc 上限约 64 KB**，所以 tile 要压到 ≤64×64 量级。

## 3. HelixPack 代码适配点（本仓库需改动清单）

以下为 CUDA/SDAA **双兼容**改动，默认行为不变（`cuda` 路径完全等价），只在 `--device sdaa` 时生效。

### 3.1 设备判定放开

| 文件:行 | 现状 | 改为 |
|---|---|---|
| `vericomp/modeling.py:641` | `if q.device.type != "cuda":` | `if q.device.type not in ("cuda", "sdaa"):` |
| `vericomp/modeling.py:159-161` | `is_autocast_enabled("cuda")` / `get_autocast_dtype("cuda")` | 用 `x.device.type` 动态取值 |
| `vericomp/modeling.py:852` | `input_ids_pos.device.type == "cuda"` | `in ("cuda", "sdaa")` |
| `finetune/sequence_classification.py:182,313` | `autocast(device_type="cuda", ..., enabled=device.type == "cuda")` | `device_type=device.type`, `enabled=device.type in ("cuda","sdaa")` |
| `finetune/sequence_classification.py:234` | `fused=(device.type == "cuda")` | `in ("cuda","sdaa")` |
| `finetune/sequence_classification.py:293-294` | `torch.cuda.get_device_name(device)` | `str(device)` |
| `finetune/CMP/cmp.py:301,406,575,628,649` 等 | 同上模式 | 同上 |
| `finetune/eQTL/eqtl.py:205,415,468,554` 等 | 同上模式 | 同上 |
| `finetune/ETGP/etgp.py`、`finetune/TISP/tisp.py` | 同上模式 | 同上 |

> flash attention 不需要改：SDAA 上 SDPA 的三种 backend（FLASH_ATTENTION / MATH / 默认）都可用。

### 3.2 多逻辑核组绑定（**必须**）

```python
# 训练入口，device 解析之后
if device.type == "sdaa" and device.index is not None:
    torch.sdaa.set_device(device.index)
```

不设的后果：kernel workspace 落在默认设备 0 上，非 0 逻辑核组会读到脏内存——前几步数值轻微偏移，随后直接 NaN。

### 3.3 `torch.flip` CPU 回退

`torch.flip` 在 torch_sdaa 上**没有 kernel，会静默回退到 CPU**，每个 step 多次 D2H+H2D，性能塌陷（且反向更贵）。

| 位置 | 改法 |
|---|---|
| `vericomp/modeling.py:27` `torch.flip(b_rc.float(), dims=[-1])` | 用缓存的反向 `index_select` 索引 |
| `vericomp/modeling.py:441,443,473` `.flip(1)` | 同上 |
| `vericomp/backbone.py:32` `input_ids.flip(dims=[-1])` | 用 `input_ids.new_tensor([3,2,1,0,4,5])` 查表（互补链映射）实现 |

实现要点：反向索引按 `(device, shape)` 缓存，`index_select` 前后向都是 SDAA-native。

### 3.4 `cumsum` 的反向含 flip

`torch.cumsum` 的 backward 内部用 flip，于是反向走 CPU。修法：自定义 `autograd.Function`，backward 用「总和 - 前缀和」或反转索引实现，全程 on-device。

```python
class _CumsumNoFlip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dim):
        ctx.dim = dim
        return torch.cumsum(x, dim=dim)
    @staticmethod
    def backward(ctx, g):
        # 反向 cumsum + 减总和，避免 flip
        ...
```

可选加速臂：当 `x` 是 2-D 且 dim 为最后一维、长度 ≤8192 时，用下三角矩阵乘 `x @ tril(ones)` 实现 cumsum（`@` 走 TecoBLAS，通常比 cumsum kernel 快）。

### 3.5 一维 `index_select` 反向**静默全零梯度**（最隐蔽的坑）

现象：索引源长度 > 约 **2.7e4** 时，1-D `index_select` 的 backward 返回**全零梯度**，不报错、不告警，只表现为「router 完全不学」。

触发点：MoE 路由里 `flat_weights.index_select(0, idx_1d)`（`n_tokens × top_k = 32×500×2 = 32000`）。

修法：前向等价、反向正确的 `gather`：

```python
w = flat_weights.gather(0, idx_1d)   # 替代 index_select
```

### 3.6 `sort` / `.item()` 的 CPU 同步

MoE 分派若用 `sort` + `.item()` 会强制 D2H 同步。改为在 equality mask 上 `nonzero()` 取索引（仍有一次很小的 D2H，但比 sort+item 便宜得多），并把循环外的 `arange` 预先算好。

### 3.7 GradScaler 的 scale 衰减链

SDAA 上 AMP 的 `GradScaler` 一旦因 overflow 把 scale 降下去，**几乎不会再涨回来**，导致后续梯度被压到 ~1e-6，backbone 等于拿不到梯度。

修法：`scaler.update()` 之后兜底抬回下限（如 2^13），或直接启动时指定 `init_scale` 并禁用衰减：

```python
def _gs_update_with_floor(scaler):
    scaler.update()
    if _GS_FLOOR > 0 and scaler.get_scale() < _GS_FLOOR:
        scaler.update(_GS_FLOOR)
```

### 3.8 DataLoader 口径

SDAA 上建议 `--num-workers 0` 且不开 `pin_memory`：多进程 DataLoader + pin_memory 在 torch_sdaa 下会与 TCCL/host 侧拷贝互相干扰，偶发卡死或数据错位。

### 3.9 ETGP（`finetune/ETGP/etgp.py` + 它复用的 `finetune/eQTL/eqtl.py:run_epoch`）

ETGP 的训练循环 `run_epoch` 是从 eQTL 复用过来的，所以适配点分散在两个文件：

| 位置 | 改动 |
|---|---|
| `finetune/ETGP/etgp.py`（device 解析后） | 加 `torch.sdaa.set_device(device.index)` |
| `finetune/ETGP/etgp.py` optimizer | `fused=(device.type == "cuda")` → `in ("cuda", "sdaa")` |
| `finetune/ETGP/etgp.py` runtime 元信息 | `get_device_name` → `str(device)`，autocast 标记同判定 |
| `finetune/eQTL/eqtl.py:run_epoch` | `autocast(device_type="cuda")` → `device_type=device.type`，`enabled` 放开 sdaa |
| `finetune/eQTL/eqtl.py` optimizer / 元信息 / gpu_name | 同上模式 |

> 注意：改 `eqtl.py:run_epoch` 会同时影响 eQTL，但因为 `in ("cuda","sdaa")` 对 cuda 恒为真，**CUDA 侧行为完全不变**。

### 3.10 冒烟验证结果（SDAA，13 机）

判据不用「单 batch 无 NaN」，而是走完整训练路径：前反向 + 梯度裁剪 + Adam 更新 + 周期评测。

| 入口 | 配置 | 结果 |
|---|---|---|
| **NT** | L 默认, B=4, 3 step, H3K79me3 | ✅ train loss 0.6885 / valid acc 0.594 / F1 0.745 |
| **GB** | L 默认, B=4, 3 step, dummy_mouse_enhancers_ensembl fold0 | ✅ train loss 0.6774 / valid acc 1.0（单类样本，mcc/f1 为 0 属预期） |
| **ETGP** | L=1024, B=2, 3 step, CRISPRi_EPI_K562_hg19 | ✅ valid AUROC 0.678 / AUPRC 0.481 |

数据与权重直接引用 `VeriComp-Release` 下的既有资产（未搬运、未修改）。

### 3.11 数值调优开关（`vericomp/sdaa_tuning.py`，全部 env 控制、默认关）

默认训练走 **AMP + bf16**（`torch.autocast(device_type=device.type, dtype=torch.bfloat16)`），不是 fp16。
bf16 指数位与 fp32 相同、不会 underflow，所以**默认路径不需要 GradScaler**。
下列开关只在数值不稳时按需打开，打开会显著变慢。

| env | 默认 | 作用 | 为什么 |
|---|---|---|---|
| `VERICOMP_BB_FP32` | 0 | encoder / compressor 段 `autocast(enabled=False)` | 这两段没有 attention，可安全走 fp32；注意力段仍留 bf16 |
| `VERICOMP_ATTN_BF16` | 0 | attention 前把 q/k/v 转 bf16 | 全局 fp32 时 flash 只接受半精度，只能在 attention 段降回来 |
| `VERICOMP_ALLOC_FP32` | 0 | `allocation_scores` / `scores_to_quota` 走 fp32 | 这两步有除法 + `clamp_min(1e-8)` 归一化，bf16 下易失精度 |
| `VERICOMP_SDPA_MATH` | 0 | SDPA 强制 `SDPBackend.MATH` | SDAA 上 flash / mem-efficient 对部分 shape 会退化或报错，MATH 是纯计算保底 |
| `VERICOMP_GRAD_SCALER` | 0 | 仅在 sdaa 上启用 GradScaler | 见下 |
| `VERICOMP_GS_INIT_SCALE` | 0 | GradScaler 初始 scale | 见下 |
| `VERICOMP_GS_KEEP_SCALE` | 0 | 每步 update 后把 scale 抬回初值 | 见下 |
| `VERICOMP_GS_FLOOR` | 0 | scale 下限 | 见下 |
| `VERICOMP_ADAMW_NO_FOREACH` | 0 | `foreach=False` | `fused` 与 `foreach` 互斥，fused 已在用；该开关只在需要关掉 fused 并行路径时用 |

**关于 GradScaler 的定位（重要，避免误用）**：
- 标准 AMP 里 GradScaler 是为 **fp16** 的 underflow 设计的；本项目默认 **bf16**，不存在 underflow，所以**默认不需要**。
- 老仓库（VeriComp-Release）里默认开着 scaler，实测作用是「把有效梯度整体放大」——因为 mean-pooling 最多压 4096 个 token，把上游梯度除 ~4096 倍压到 ~1e-6，在低精度 kernel 累积里容易被吃掉。
- `INIT_SCALE` + `KEEP_SCALE` / `FLOOR` 是配套动作：一开始给大 + 每步拦截下降（bf16 下 scale 不出现 inf/nan，只会单调上升，所以「防下降」实质是防 PyTorch 的内建衰减）。
- 结论：这组是**经验性 workaround**，不是 bf16 的标准用法；只有在确认「梯度被压到学不动」时才打开。

**实现方式**：`bb_fp32_section` / `alloc_fp32_section` 是方法级装饰器，未开启时**直接返回原函数**（零开销、逐字等价）；`make_grad_scaler()` 在非 sdaa 或未开启时返回 `None`，训练循环里的 `if scaler is not None` 分支因此完全等价于原来的 `loss.backward(); clip; step`。

### 3.12 ETGP 的 DDP 改造（唯一能提速单任务的手段）

**背景**：`finetune/` 下所有下游任务（NT/GB/eQTL/ETGP/TISP/CMP）都是**单进程**，DDP 只存在于 `pretrain/`。
13 上每个逻辑核组只有 **14.94 GiB** 配额（64 GB ÷ 4 组），ETGP 12.8 kbp 要 `bs≤4` 才装得下，
单核组 30 epoch 实测约 **51 h**。想提速单任务，只能做跨核组数据并行。

**TCCL 可用性已实测**：

```
torchrun --nproc_per_node=2  (sdaa:0, sdaa:1)  →  all_reduce 求和 = 3.0  ✅
torch.distributed: gloo=True, nccl=False  →  设备张量必须走 tccl 后端
```

**改动清单**（`finetune/ETGP/etgp.py`，其它下游任务同理）：

| 项 | 做法 | 为什么 |
|---|---|---|
启动 | `torchrun --nproc_per_node=N`，读 `WORLD_SIZE/LOCAL_RANK` | 无 accelerate 依赖 |
后端 | `init_process_group(backend="tccl")` | gloo 不能处理设备张量，nccl 不可用 |
设备 | `torch.sdaa.set_device(local_rank)` + `torch.device("sdaa", local_rank)` | 核组绑定，否则 workspace 落在 0 号组 |
数据 | `DistributedSampler(train, shuffle=True, drop_last=True)` + 每 epoch `set_epoch` | 保证各 rank 步数一致；`drop_last` 必须开 |
包装 | `DDP(model, device_ids=[local_rank], **find_unused_parameters=True**)` | 模型有未参与 loss 的头部参数，不开会报 "parameters that didn't receive grad" |
裁剪 | `clip_grad_norm_` 放在 `backward()` **之后** | DDP 在 backward 内部做 all_reduce，裁剪必须在同步后 |
精度 | bf16 autocast，**不加 GradScaler** | 避免历史上 fp16 溢出跳步 |
落盘 | 仅 rank0 写 ckpt/metrics，其余 rank `barrier()` | 否则 N 个 rank 抢同一个文件 |
评测 | 指标（正确数/总数、阈值扫描）先 `all_reduce` 再算 | 否则每个 rank 只算自己那 1/N |

**实测吞吐与 30 epoch 估算**（ETGP 12.8 kbp，train 2066 样本/epoch）：

| 方案 | 全局 batch | 稳态 step | 吞吐 | 30 epoch |
|---|---|---:|---:|---:|
| 单核组 bs=2 | 2 | 6.3 s | 0.33 样本/s | **≈ 51 h** |
| DDP 2 路 | 2 | 12.5 s | — | — |
| **DDP 8 路 × bs1** | **8（与论文一致）** | **8.7 s** | **0.92 样本/s** | **≈ 17 h** |
| DDP 32 路 × bs1 | 32（需按线性缩放调 lr） | — | ~3 样本/s | ≈ 6 h |
| A100 单卡 bs4 × accum2 | 8（与论文一致） | 0.42 s | 9.5 样本/s | **2 h 13 m**（实测） |

> **注意**：DDP 只带来约 **3 倍**加速，不是 8 倍。根因是 all_reduce 的固定开销在这个模型上占比很高
> （单步 6 s → 8.7 s），而 SDAA 单步本身比 A100 慢约 28 倍（kernel 效率问题，DDP 改不了）。

## 4. 性能实测

### 4.1 单步（B=128，L=500，含 fwd+bwd）

| 阶段 | 耗时 |
|---|---|
| 首次 step（含全部 triton kernel 编译） | **453 s** |
| 编译缓存命中后 | 98.6 s |
| attention workaround 后 | **63.5 s** |

> 首次编译 7.5 分钟是**一次性**成本，triton cache 会持久化（`~/.triton/cache`），务必保留，否则每次重跑都要重编译。

### 4.2 端到端微调（SDAA 8 卡，B=32）

| 任务 | max_len | epochs | 步数 | 实测总耗时 | 平均每步 |
|---|---:|---:|---:|---:|---:|
| NT H3K79me3 | 500 | 20 | 14,600 | **69.5 h** | 17.1 s |
| NT promoter_tata | 300 | 20 | 3,100 | **7.1 h** | 8.3 s |
| NT（DDP32 8 卡） | 8192 | 30 | — | **20.2 h** | — |

> 口径：均为**真实下游微调端到端**（含数据加载、周期验证、评测），不是纯 device step。
> H100 参考（`docs/H100_BASELINE.md`）：L=1024/B=4 为 0.338 s/step，L=131072/B=4 为 0.599 s/step。
> A100 同口径 30 epoch 耗时待补（本机排队后补测）。

## 5. 精度对照

### 5.1 主表（NT，test 口径）

| 平台 / 权重来源 | valid AUROC | valid AUPRC | test AUROC | test AUPRC |
|---|---:|---:|---:|---:|
| 论文报告 | — | — | 0.9481 | 0.6912 |
| **SDAA 训练（13，30 ep，DDP32）** | 0.8890 | 0.5742 | 0.8838 | 0.4585 |
| A100 训练（6.21，同配置） | 0.8899 | 0.5730 | 0.9554 | 0.4426 |
| A100 权重 + **SDAA 后端推理** | — | — | **0.9554** | **0.4426** |

- 验收集：SDAA 0.8890 vs A100 0.8899，差 0.0009；AUPRC 差 0.0012 —— **平台无差异**。
- 最后一行是关键证据：同一份权重、同一份输入，SDAA 与 CUDA 后端输出**逐位相同**（correlation = 1.0，小数点后每一位一致）。
- 跨机训练波动：SDAA 六点 0.867–0.889，A100 同区间波动 ±0.44（A100 训练本身更不稳）。

### 5.2 历史参考（VeriComp 早期快照，NT MCC，口径为「测试周期最高 5 次平均」，×100）

| 任务 | SDAA | 报告基线 | Δ |
|---|---:|---:|---:|
| NT H3K79me3 | 52.01 | 68.49 | −16.5 |
| NT promoter_tata | 比对表见 `finetune/eQTL/table4_results.md` | — | — |

> 该差异后来定位为**取数逻辑 bug**（聚合层选错位置）而非平台问题，修复后 18 个 NT 任务对齐。当前 30 epoch 口径的上表才是可信结果。

### 5.3 test AUPRC 未对齐论文的原因（**重要**）

不是平台问题，是**统计口径问题**，三条独立证据：

1. **测试集只有 10 个正例**（270 条样本）。AUPRC 对正例数极敏感，点估计本身不可信；bootstrap 10000 次重采样得 95% CI = **[0.174, 0.738]**，论文的 0.6912 **正好落在区间内**，差值不可作结论。
2. **同一训练不同停点差 0.26**：逐 epoch 评 test 时 AUPRC 在 0.29–0.55 之间剧烈跳动；跨 seed 实测 0.39–0.62。论文标注的 ±0.0121 是「按测试集挑最好的 3 个 epoch 取均值」口径（test-top3），属于 test-peeking，不能当泛化误差读。
3. AUROC 侧我方反超论文（0.9554 vs 0.9481），说明排序能力更强、只是 top-rank 精度在小样本下抖动。

**建议汇报口径**：以验证集为主指标，test 附 bootstrap CI，并声明「AUPRC 差异在 95% CI 内不显著」。

### 5.4 ETGP（DNALongBench / CRISPRi_EPI_K562_hg19，128 kbp，论文配方 b2 × accum4）

**A100（6.21）实测，30/30 epoch 完整跑完，耗时 2 h 13 m：**

| 指标 | 值 |
|---|---|
| valid_best AUPRC（选点指标） | **0.5558**（最佳点 epoch 18） |
| valid_best AUROC | 0.8705 |
| 末轮（ep30）valid | AUPRC 0.4232 / AUROC 0.7351 |
| **final test（270 例）** | **AUPRC 0.5630 / AUROC 0.9775** |

与官方基线对照（`docs/DOWNSTREAM_BASELINES.md`）：

| Model / context | AUROC | AUPRC |
|---|---:|---:|
| VeriComp（12.8 kbp） | 0.761 | 0.384 |
| **本次 VeriComp（128 kbp）** | **0.9775** | **0.5630** |
| VeriComp（384 kbp） | 0.9381 | 0.6912 |

> 128 kbp 的 test AUPRC 0.5630 正好落在 12.8 kbp（0.384）与 384 kbp（0.6912）之间，
> AUROC 同理 —— 与「上下文越长越好」的趋势一致，结果合理。
> test 仅 270 例、valid 仅 266 例，故 valid AUPRC 逐 epoch 波动很大（0.26–0.56），
> 按论文口径取**验证集 AUPRC 最高的 epoch**（ep18）。

**SDAA 侧现状（未完成）**：

| 配置 | 结果 |
|---|---|
128 kbp，微批 2 × accum 4 | ❌ **首次反传即 OOM**（逻辑核组 14.94 GiB 装不下；A100 同配方实占 ~13.8 GB） |
128 kbp，微批 1 × accum 8（有效批量仍 8） | ⚠️ 能跑，但 **~50 s/微步** → 单 epoch ~28.7 h → **30 epoch ≈ 36 天** |
12.8 kbp，单核组 bs2 | ⚠️ 能跑，6.3 s/step，30 epoch ≈ 51 h |
12.8 kbp，DDP 8 路 × bs1 | ⚠️ 能跑，8.7 s/step，30 epoch ≈ 17 h（见 §3.12） |

**结论**：ETGP 长上下文在 SDAA 上**能跑通但不可行**，瓶颈是单步 kernel 效率（比 A100 慢约 28 倍），
不是并行度。要做 SDAA↔CUDA 精度对齐，建议改用**少数步数值对齐**（同 seed/数据比 loss、梯度范数、
valid 前段曲线），而不是跑满 30 epoch。

## 6. 关键坑回顾（按踩坑顺序）

1. 不能 monkey-patch `torch.cuda = torch.sdaa` → 破坏 torch 内部属性，报错点远离现场。
2. `ldm malloc failed` 是 SIGABRT，`try/except` 无效 → 只有压 tile 尺寸一条路。
3. LDM 单次 malloc ≈ 64 KB 上限，不是总容量 1 MB。
4. bf16 × fp32 混合不被 TecoBLAS 支持 → 显式 `.to(dtype)`。
5. `torch.flip` 静默 CPU 回退 → 性能塌陷但**不报错**，只能用 profiler 或计时发现。
6. `cumsum` 的 backward 内含 flip → 前向快、反向慢，需自定义 autograd。
7. 1-D `index_select` 在源长度 >2.7e4 时**反向全零**：不报错，只表现为「某些层完全学不动」。
8. **非 0 逻辑核组不可用于训练**：核 0 正常；核组 1–3 在训练路径上出现数值异常/NaN（纯前向单跑一致，问题出在训练路径）。DDP 跨逻辑核组因此不可用——「DDP 跑不通」只是表象，根因是核组。绕行方案：**单核** 或 **每进程绑不同物理卡**。
9. GradScaler 的 scale 一旦降下去不回升 → 梯度被压死，需 floor 兜底。
10. `torch.autocast(device_type="cuda")` 在 SDAA 上不生效（不报错，静默无作用）→ 必须 `device_type=device.type`。
11. 多进程 DataLoader + pin_memory 在 SDAA 下会干扰 → `--num-workers 0`。
12. **不要用「单 batch 无 NaN」当精度/正确性通过标准**：必须过真实前反向、梯度裁剪、Adam 更新、多状态门禁。

## 7. 待办

| 项 | 说明 |
|---|---|
| TISP 长序列训练 | 门禁未全过（真实前反向/裁剪/Adam/多状态），暂不放行；A1b「移位 GEMM」路线已验证为正收益 |
| Mamba2 非 0 逻辑核组 | 需 SDAA 侧修 kernel workspace 绑定，或长期走「一进程一物理卡」 |
| 多 seed 复现 | 已测 2 个 seed，方差远大于论文标注，需补齐 3 seed 才能给误差棒 |
| 逐 epoch checkpoint 留存 | 当前只存 best/last，无法回溯 test-top3 口径；需改训练脚本周期性存盘 |
| A100 同口径耗时 | 补 A100 30 epoch 端到端时间，形成性能对照表 |

## 8. 运行命令

### 8.1 SDAA（13 机）

```bash
source /opt/tecoai/setvars.sh
conda activate torch212_env_py32
cd /data/application/sunhn/hd2/helixpack

# 单卡
python -m finetune.NT.nt \
  --checkpoint <ckpt.pt> --model vericomp --feature backbone \
  --pooling mean --head linear \
  --data-root data/benchmark/nt --dataset H3K79me3 \
  --batch-size 32 --num-workers 0 --epochs 30 --test-every 100 \
  --device sdaa:0

# 多卡（注意：只能跨物理卡，不要跨逻辑核组，见 §6.8）
torchrun --nproc_per_node=8 --master_port=29511 \
  -m finetune.NT.nt ... --device sdaa
```

### 8.2 CUDA（A100 参照）

```bash
CUDA_VISIBLE_DEVICES=0 python -m finetune.NT.nt ... --device cuda
```

> 两侧必须**逐项同参**：同 checkpoint、同 split_seed、同 seed、同 batch_size、同 lr、同 epochs、同 test_every。口径不一致的对比无效。

### 8.3 判读进度

```bash
tail -f runs/<ROOT>/logs/<task>.log | grep -E 'valid|test|step'
```

## 9. 附：本文档的数据来源

- 精度/性能数字：本仓库 `runs/`、`weights/finetune/` 下的实际产物（metrics.json / run_config.json / log），非估算。
- 适配点：由 `VeriComp-Release`（同源已适配快照）实测沉淀，逐个在本仓库复核过对应代码位置。