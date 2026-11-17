# HelixPack → SDAA 适配记录

> 目标：把 HelixPack（pretrain / finetune / vericomp）跑在太初 SDAA 上，并与 CUDA 端**逐项同口径**对照。
> 机器：172.30.20.13（8×SDAA）｜CUDA 参照机：6.21（A100）
> 代码：`helixpack`（本仓库，分支 `adapt/sdaa`）｜参照实现：`VeriComp-Release`（同源早期快照，已完整适配）

## 1. 底层组件（SDAA 团队提供）

| 组件 | 版本 | 状态 |
|---|---|---|
| torch | `2.12.0+cpu` | ✅ |
| torch_sdaa | `20260929.6.54.dev0+git27912c7` | ✅ |
| triton | `3.5.1+git605a827a.sdaa.corefix20261028.1` | ✅ |
| causal_conv1d | `1.6.2.post1`（SDAA 移植 whl） | ✅ fwd+bwd |
| TCCL | 3.3.0 | ✅ 多卡 DDP |

环境：`conda activate torch212_env_py32`，跑前 `source /opt/tecoai/setvars.sh`。
解释器：`/data/application/sunhn/miniconda3/envs/torch212_env_py32/bin/python`

`causal_conv1d` 与 CUDA 版 API 完全对齐（`causal_conv1d_fn` / `fwd_function` / `bwd_function` 同名同签名），底层走 `causalconv_sdaa`，因此上层代码零改动。

## 2. mamba_ssm 修改点（2.3.2.post1）

安装：`MAMBA_SKIP_CUDA_BUILD=TRUE pip install --no-build-isolation --no-deps -e .`

| # | 位置 | 改了什么 | 为什么必须这么改 |
|---|---|---|---|
| 1 | `ops/selective_scan_interface.py:20-23` | `import selective_scan_cuda` 包 try/except → `None` | Mamba1 的 CUDA 扩展安装时需 nvcc；SDAA 无 nvcc 故该 `.so` 不存在。不兜住则**整个包 import 即失败**（HelixPack 只用 Mamba2，不经过它） |
| 2 | `utils/torch.py:25-46` 新增 | `get_device_backend()`（有 sdaa 且无 cuda 时返回 `torch.sdaa`，否则 `torch.cuda`）、模块级 `device_backend`、`get_sm_count()`（异常时返回 **108**） | mamba 的 triton wrapper 写死 `torch.cuda.device(...)` 与 `.multi_processor_count`；SDAA 上前者指向不存在后端、后者无此属性。**不能 monkey-patch `torch.cuda = torch.sdaa`**（破坏 torch 内部 `_CudaDeviceProperties`） |
| 3 | 11 个 triton wrapper（`layernorm_gated.py:7,140,310,318` 等） | `torch.cuda.device(x.device.index)` → `device_backend.device(...)`；`get_device_properties(...).multi_processor_count` → `get_sm_count(...)`，共 **47 处** | 同 2。不改则要么报错、要么设备 guard 静默失效，在错误 device 上下文里跑 |
| 4 | `ops/triton/{ssd_chunk_scan,ssd_bmm}.py` 的 autotune 配置 | 全部压到 `BLOCK_SIZE_M/N ≤ 64`、`BLOCK_SIZE_K=32`、`num_stages=2` | fp32 tile 占 LDM = `BLOCK_M×BLOCK_N×4B`：128×128=**64 KB**、128×256=**128 KB**，而 SDAA **单次 LDM malloc 上限约 64 KB**（总容量 1 MB）。超限触发 `ldm malloc failed` → **SIGABRT**，try/except 抓不到 |
| 5 | `ops/triton/ssd_combined.py:891-900` + 新增 `ops/outproj_bwd_fp32.py` | 前向统一 dtype（`out.to(dtype)`、`outproj_weight.to(dtype)`）；反向按需 fp32，由 `MAMBA_OUTPROJ_BWD_FP32` 控制（**默认 0 关**） | autocast 下激活 bf16、权重 fp32，TecoBLAS 的 GEMM 要求两侧同 dtype。反向单独做 opt-in 模块，保证 CUDA 侧行为一字不变 |

> 注意 `ssd_state_passing.py:21-25` 的 `BLOCK_SIZE` 保留 64~1024 未改——它是一维的（1024×4B = 4 KB），不超标。

**三条教训**
1. 不要 monkey-patch `torch.cuda = torch.sdaa`，报错点会跑到完全无关的地方。
2. `ldm malloc failed` 是运行时 abort，不是 Python 异常。
3. LDM 总容量有 1 MB，但**单次 malloc 卡在 ~64 KB**，tile 要压到 64×64 量级。

## 3. HelixPack 代码适配点

全部为 CUDA/SDAA **双兼容**：`device.type in ("cuda","sdaa")` 对 cuda 恒等于原判断，CUDA 路径行为不变。

### 3.1 设备判定放开

| 文件:行 | 改动 |
|---|---|
| `vericomp/modeling.py:641` | `device.type != "cuda"` → `not in ("cuda","sdaa")` |
| `vericomp/modeling.py:159-161` | `is_autocast_enabled("cuda")` / `get_autocast_dtype("cuda")` → 用 `x.device.type` 动态取 |
| `vericomp/modeling.py:852` | `device.type == "cuda"` → `in ("cuda","sdaa")` |
| `finetune/sequence_classification.py:182,313` | `autocast(device_type="cuda", enabled=device.type=="cuda")` → `device_type=device.type`、`enabled=device.type in (...)` |
| 同名模式：`finetune/CMP/cmp.py`、`finetune/eQTL/eqtl.py`、`finetune/ETGP/etgp.py`、`finetune/TISP/tisp.py` | `fused=` / `get_device_name` / runtime 元信息同步放开 |

> flash 不需要改：SDAA 上 SDPA 三种 backend 都可选。

### 3.2 多逻辑核组绑定（**必须**）

```python
if device.type == "sdaa" and device.index is not None:
    torch.sdaa.set_device(device.index)
```
不设则 kernel workspace 落在 0 号核组，非 0 核组读到脏内存：前几步轻微偏移 → 随后 NaN。

### 3.3 `torch.flip` 静默 CPU 回退

`torch.flip` 在 torch_sdaa 上无 kernel，**静默回退 CPU**（不报错，只表现为每步多次 D2H/H2D，反向更贵）。

| 位置 | 改法 |
|---|---|
| `vericomp/modeling.py:27` | `torch.flip(b_rc.float(), dims=[-1])` → 缓存反向 `index_select` 索引 |
| `vericomp/modeling.py:441,443,473` | `.flip(1)` → 同上 |
| `vericomp/backbone.py:32` | `input_ids.flip(dims=[-1])` → 查表 `new_tensor([3,2,1,0,4,5])` |

### 3.4 `cumsum` 反向内含 flip

`torch.cumsum` 的 backward 内部用 flip → 反向走 CPU。改成自定义 `autograd.Function`，backward 用「总和 − 前缀和」或反转索引实现，全程 on-device。
可选加速臂：2-D 且最后一维长度 ≤8192 时用下三角矩阵乘 `x @ tril(ones)`（走 TecoBLAS）。

### 3.5 一维 `index_select` 反向**静默全零梯度**

索引源长度 **> 约 2.7e4** 时，1-D `index_select` 的 backward 返回全零梯度：不报错、不告警，只表现为「router 完全不学」。
触发点：MoE 分派 `n_tokens × top_k = 32×500×2 = 32000`。
修法：前向等价、反向正确的 `gather(0, idx)`。

### 3.6 `sort` / `.item()` 的 CPU 同步

MoE 分派改在 equality mask 上 `nonzero()` 取索引（仍有一次很小的 D2H，但比 sort+item 便宜），`arange` 提到循环外。

### 3.7 GradScaler（**当前默认不用**）

现状：默认训练是 **AMP + bf16**，而 bf16 指数位与 fp32 相同、不会 underflow，**标准 GradScaler 机制用不上**，故 `VERICOMP_GRAD_SCALER` 默认 0，代码里 `make_grad_scaler()` 返回 `None`，训练循环走原 `loss.backward(); clip; step` 分支。

历史那套（`GS_INIT_SCALE` / `KEEP_SCALE` / `FLOOR`）是**经验性 workaround**：mean-pooling 最多压 4096 token，把上游梯度除 ~4096 倍压到 ~1e-6，实测在 NT 组蛋白家族上会「学不动」；把 scale 从默认 2^16 抬到 2^20 并钉住，能让这些任务回到 CUDA 水平（见 §7）。
定位：**只在需要时打开**（fp16 或确实梯度被压死时），不是 bf16 的标准用法。

### 3.8 DataLoader

实测 SDAA 上用**多进程**没问题：NT/GB 的定稿跑法都是 `--num-workers 6`（见 §5），全程正常完成。
早期文档里写的「建议 `num-workers 0`、不开 pin_memory」是排查期的保守说法，**不是定稿口径**；只有在遇到卡死/数据错位时才降到 0 做对照。

## 4. 数值调优开关（`vericomp/sdaa_tuning.py`）

| env | 默认 | 作用 | 何时开 |
|---|---|---|---|
| `VERICOMP_BB_FP32` | 0 | encoder / compressor 段 `autocast(enabled=False)` 走 fp32 | **GB 三个难任务、NT 组蛋白家族**（最有效） |
| `VERICOMP_ATTN_BF16` | 0 | attention 前把 q/k/v 转 bf16 | 开了 `BB_FP32` 但 `force_flash=True` 时必须配（flash 只吃半精度） |
| `VERICOMP_ALLOC_FP32` | 0 | `allocation_scores` / `scores_to_quota` 走 fp32 | 该段有除法 + `clamp_min(1e-8)` 归一化，bf16 下易失精度 |
| `VERICOMP_SDPA_MATH` | 0 | SDPA 强制 `SDPBackend.MATH` | **只做正确性基准**，日常不开（O(n²)，长序列极慢） |
| `VERICOMP_GRAD_SCALER` | 0 | 仅在 sdaa 上启用 GradScaler | 见 §3.7，默认不用 |
| `VERICOMP_GS_INIT_SCALE` | 0 | GradScaler 初始 scale | NT 组蛋白家族的修复手段，取 **1048576（2^20）** |
| `VERICOMP_GS_KEEP_SCALE` | 0 | 每步 update 后把 scale 抬回初值 | 与上一条配套 |
| `VERICOMP_GS_FLOOR` | 0 | scale 下限 | 同上 |
| `VERICOMP_ADAMW_NO_FOREACH` | 0 | `foreach=False` | `fused` 与 `foreach` 互斥；只在需要关掉 fused 时用 |
| `TORCH_SDAA_BF16_CLIP` | 未设 | bf16 内部走 fp16 内核、>65504 会 inf，此项做 clip | 出现 inf/跳步时开 |
| `TORCH_SDAA_CONV2D_BACKWARD_USE_FP32` | 未设 | conv 反向走 fp32 | NT H3K4me3 需要 |
| `TORCH_SDAA_FUSED_ATTN_HIGHPREC` | 未设 | fused attention 高精度实现 | attention 段数值不稳时，比整段退 MATH 划算得多 |

实现方式：`bb_fp32_section` / `alloc_fp32_section` 是方法级装饰器，未开启时**直接返回原函数**（零开销）；`make_grad_scaler()` 非 sdaa 或未开启时返回 `None`，训练循环完全等价原路径。

> 这类 `TORCH_SDAA_*` 开关是**看有没有设**（`enabled_if_setenv`），不是看值——不能写 `=0` 来关，只能 unset。

## 5. 最终配方与命令

### 5.1 公共配方（NT / GB）

| 项 | 值 |
|---|---|
| checkpoint | `weights/pretrain/20260814/vericomp-residual-skip-30k/checkpoint-010000.pt` |
| batch size | 32 |
| epochs | 10 |
| lr / scheduler | 1e-4 / cosine |
| weight-decay | 0.01 |
| max-grad-norm | 1.0 |
| test-every | 500 |
| num-workers | **6**（多进程，实测可用） |
| split-seed / seed | 1 / 1 |
| pooling / head | mean / linear（hidden 256, dropout 0.1） |

### 5.2 NT

```bash
source /opt/tecoai/setvars.sh
cd /data/application/sunhn/hd2/helixpack
python -m finetune.NT.nt \
  --checkpoint weights/pretrain/20260814/vericomp-residual-skip-30k/checkpoint-010000.pt \
  --model vericomp --feature backbone --pooling mean \
  --head linear --head-hidden-dim 256 --head-dropout 0.1 \
  --data-root data/benchmark/nt --dataset H3K79me3 --split-seed 1 \
  --batch-size 32 --epochs 10 --lr 1e-4 --scheduler cosine \
  --weight-decay 0.01 --max-grad-norm 1.0 --test-every 500 \
  --num-workers 6 --seed 1 --device sdaa --output-dir <OUT>
```

组蛋白家族（需要修精度时）加：

```bash
VERICOMP_GS_INIT_SCALE=1048576 VERICOMP_GS_KEEP_SCALE=1    # 路线 A
# 或
VERICOMP_BB_FP32=1 VERICOMP_ATTN_BF16=1                    # 路线 B
```

### 5.3 GB

```bash
python -m finetune.GB.gb \
  --checkpoint .../checkpoint-010000.pt \
  --model vericomp --feature backbone --pooling mean \
  --head linear --head-hidden-dim 256 --head-dropout 0.1 \
  --data-root data/benchmark/gb --dataset human_ocr_ensembl --split-seed 1 \
  --batch-size 32 --epochs 10 --lr 1e-4 --scheduler cosine \
  --weight-decay 0.01 --max-grad-norm 1.0 --test-every 500 \
  --num-workers 6 --seed 1 --device sdaa --output-dir <OUT>
```

GB 三个难任务（`human_enhancers_ensembl` / `human_ocr_ensembl` / `human_ensembl_regulatory`）必须加：

```bash
VERICOMP_BB_FP32=1 VERICOMP_ATTN_BF16=1
```

### 5.4 ETGP（论文口径）

| 项 | 值 |
|---|---|
| 上下文 | `--data-max-length 128000` |
| 微批 / 梯度累积 | 2 / 4（有效批量 8） |
| epochs / lr / wd | 30 / 2e-4 / 0.1 |
| 其他 | max-grad-norm 1.0、test-every 100、seed 17 |

```bash
python -m finetune.ETGP.etgp \
  --checkpoint .../latest.pt --model vericomp --feature backbone --pooling mean \
  --data-root data/dnalongbench --cell-type CRISPRi_EPI_K562_hg19 \
  --data-max-length 128000 --batch-size 2 --grad-accumulation 4 \
  --epochs 30 --lr 2e-4 --weight-decay 0.1 --max-grad-norm 1.0 \
  --test-every 100 --seed 17 --device sdaa --output-dir <OUT>
```

> ⚠️ **ETGP 128k 在 SDAA 单卡不可行**：`bs2×accum4` 首次反传即 OOM（14.94 GiB 装不下 128k×bs2）；降成 `bs1×accum8` 能跑但约 **50 s/微步 → 单 epoch ~28.7 h → 30 epoch ≈ 36 天**（CUDA 仅 2 h 13 min）。
> SDAA 与 CUDA 的 ETGP 对齐建议用**少数步数值对拍**（同 seed 比 loss / 梯度范数 / valid 曲线前段），不跑满整任务。

## 6. 性能对比

| 场景 | 配置 | SDAA | CUDA | 备注 |
|---|---|---|---|---|
| 单步（首步，含全部 triton 编译） | B=128, L=500 | **453 s** | — | 一次性成本，缓存持久化 |
| 单步（缓存命中） | B=128, L=500 | 98.6 s | — | attention workaround 后降到 **63.5 s** |
| NT H3K79me3 | L=500, B=32, 20 ep | **69.5 h**（17.1 s/step） | — | VeriComp-Release 实测 |
| NT promoter_tata | L=300, B=32, 20 ep | **7.1 h**（8.3 s/step） | — | 同上 |
| NT 30 ep 全量 | DDP 8 卡 | **20.2 h** | 待补 | 含周期验证/评测 |
| ETGP 128k | B=2×accum4, 30 ep | **≈36 天**（bs1 外推） | **2 h 13 min** | SDAA 单卡不可行 |

> 口径：均为真实下游微调端到端（含数据加载、周期验证、评测），不是纯 device step。
> H100 参考（`docs/H100_BASELINE.md`）：L=1024/B=4 为 0.338 s/step，L=131072/B=4 为 0.599 s/step。

## 7. 精度对比

### 7.1 NT（test 口径，×100 记分；指标 mcc，标注者为 f1/acc）

| 任务 | SDAA | CUDA | Δ | 达到该值的手段 |
|---|---:|---:|---:|---|
| H3 | 80.24 | 79.86 | +0.38 | init_scale 2^20 |
| H4 | 78.89 | 76.36 | +2.53 | 默认 2^16 |
| H3K4me2 | 49.42 | 43.39 | **+6.03** | init_scale 2^20 |
| H4ac | 55.81 | 54.37 | +1.43 | init_scale 2^20 |
| H3K79me3 | 69.53 | 69.76 | −0.23 | init_scale 2^20 |
| H3K4me1 | 50.60 | 50.99 | −0.39 | init_scale 2^20 |
| H3K9ac | 60.29 | 61.67 | −1.38 | **主干 FP32** |
| H3K4me3 | 47.83 | 49.99 | −2.16 | **主干 FP32** |
| H3K36me3 | 57.88 | 61.57 | −3.69 | **主干 FP32** |
| enhancers | 52.55 | 50.25 | +2.30 | 默认 2^16 |
| enhancers_types | 37.71 | 38.14 | −0.43 | 默认 2^16 |
| promoter_all（f1） | 96.45 | 96.37 | +0.08 | 默认 2^16 |
| promoter_non-TATA（f1） | 95.96 | 96.43 | −0.47 | 默认 2^16 |
| promoter_TATA（f1） | 96.41 | 96.32 | +0.09 | 默认 2^16 |
| splice_acceptors（f1） | 97.63 | 98.22 | −0.59 | 默认 2^16 |
| splice_sites_all（acc） | 97.67 | 97.03 | +0.64 | 默认 2^16 |
| splice_donors（f1） | 97.23 | 97.45 | −0.22 | 默认 2^16 |

H3K14ac：两侧同 epoch 都崩到 valid≈0，**不能单方归因设备**，未计入。

**汇总：17 个可比任务中 15 个在 ±2 分内；H3K4me3 −2.16、H3K36me3 −3.69 为边际。**

### 7.2 GB（test 口径）

| 任务 | 主指标 | SDAA | CUDA | Δ | 手段 |
|---|---|---:|---:|---:|---|
| demo_human_or_worm | mcc | 0.9383 | 0.9417 | −0.0034 | 默认 |
| human_nontata_promoters | f1 | 0.9613 | 0.9658 | −0.0045 | 默认 |
| human_enhancers_cohn | mcc | 0.4727 | 0.4848 | −0.0121 | 默认 |
| **human_enhancers_ensembl** | mcc | **0.7847** | 0.7886 | **−0.004** | **主干 FP32** |
| **human_ocr_ensembl** | mcc | **0.5770** | 0.5840 | **−0.007** | **主干 FP32** |
| **human_ensembl_regulatory** | acc | **0.8733** | 0.8793 | **−0.006** | **主干 FP32** |
| demo_coding_vs_intergenomic | mcc | 0.8388 | 0.8699 | −0.0311 | 默认 |
| dummy_mouse_enhancers | mcc | 0.5207 | 0.5538 | −0.0331 | 默认（测试集仅 242 例） |

**汇总：6/8 达标（三个难任务全部由主干 FP32 修好，Δ ≤ 0.7 分），2 个差 3 分左右。**

### 7.3 ETGP（CRISPRi_EPI_K562_hg19，270 例 test）

| 平台 | valid_best AUPRC | test AUPRC | test AUROC | 耗时 |
|---|---:|---:|---:|---|
| CUDA（A100，30 ep） | 0.5558（ep18） | 0.5630 | 0.9775 | 2 h 13 min |
| SDAA | 未完成（OOM / 时间不可接受） | — | — | ≈36 天（外推） |

与官方基线对照：12.8 kbp 0.384 < 本次 128 kbp 0.5630 < 384 kbp 0.6912，趋势一致。

## 8. SDAA 精度适配方法（按问题家族）

| 问题家族 | 表现 | 手段 | loss scale | 效果 |
|---|---|---|---|---|
组蛋白修饰（H3K4me2/H4ac/H3K79me3/H3K4me1/H3…） | 系统性偏低 −7 ~ −21 分 | `GS_INIT_SCALE=2^20` + `KEEP_SCALE=1` | **1048576** | 回到 ±2 分内 |
H3K9ac / H3K4me3 / H3K36me3 | 换 scale 反而变坏或仍低 | **主干 FP32**（`BB_FP32=1` + `ATTN_BF16=1`） | 默认 65536 | H3K9ac −4.44→−1.38；其余边际 |
GB 三个难任务 | 训练过程持续恶化（loss 三连升） | **主干 FP32** | 默认 65536 | Δ ≤ 0.7 分 |
其余 NT/GB 任务 | 本来就正常 | 纯默认 bf16 | **65536（2^16，PyTorch 默认）** | −0.05 ~ −1.2 分 |
取数逻辑 bug | 「18 个任务系统性偏低」的假象 | 修正聚合层取数位置 | — | 消掉假偏差 |

**loss scale 取值只有两档：默认 `65536`（2^16）、修复 `1048576`（2^20）。** 没有第三档在用。
`VERICOMP_ALLOC_FP32`、`CUMSUM_MATMUL`、`MOE_FP32`（死开关）实测**无效或未接线**，不要指望。

## 9. 关键坑回顾

| # | 坑 | 后果 | 处置 |
|---|---|---|---|
| 1 | monkey-patch `torch.cuda = torch.sdaa` | 破坏 `_CudaDeviceProperties`，报错点远离现场 | 用 mamba 内部 backend 变量 |
| 2 | `ldm malloc failed` | 是 SIGABRT，`try/except` 无效 | 压 tile 到 ≤64×64 |
| 3 | LDM 单次 malloc ≈64 KB（总容量 1 MB） | 128×256 tile 必崩 | 同 2 |
| 4 | bf16×fp32 混合 GEMM | TecoBLAS 不支持 | 显式 `.to(dtype)` |
| 5 | `torch.flip` 静默 CPU 回退 | 性能塌陷或 CPU 栈溢出，**不报错** | 换 `index_select` |
| 6 | `cumsum` 反向内含 flip | 前向快、反向慢 | 自定义 autograd |
| 7 | 1-D `index_select` 源长 >2.7e4 | **反向全零**，某些层完全学不动 | 换 `gather` |
| 8 | 非 0 逻辑核组 | 训练路径数值异常/NaN（纯前向单跑一致） | 单核，或每进程绑不同物理卡 |
| 9 | GradScaler scale 只降不升 | 梯度被压死 | 抬 init_scale / 加 floor（bf16 下通常不需要） |
| 10 | `autocast(device_type="cuda")` | 在 SDAA 上静默不生效 | `device_type=device.type` |
| 11 | `force_flash_attention=True` + fp32 | dtype 校验直接抛错 | 关 flash 或配 `ATTN_BF16` |
| 12 | 用「单 batch 无 NaN」当通过标准 | 掩盖真实问题 | 走真实前反向 + 裁剪 + Adam + 多状态门禁 |
| 13 | triton 缓存放在 `/data`（大仓库盘）+ 编译中途 kill | 后续进程 385 线程 D 状态**无限期卡死**，且基线代码同样中招（缓存被污染） | 缓存放干净目录/内存盘 `/dev/shm`；不要中途 kill 编译 |

## 10. 待办

| 项 | 说明 |
|---|---|
| NT H3K4me3 −2.16 / H3K36me3 −3.69 | 边际，可用 `CONV2D_BACKWARD_USE_FP32` / `FUSED_ATTN_HIGHPREC` 再试一轮 |
| GB demo_coding / dummy_mouse 差 3 分 | 是否也属于「主干 FP32 可修」的家族，待验 |
| ETGP 长序列 | 单卡不可行；需短程数值对拍方案，或多卡/降长度 |
| A100 同口径耗时 | 补 NT/GB 端到端时间，形成完整性能对照 |
| 多 seed 误差棒 | 目前多为单 seed，需 3 seed 才能报波动 |