# HelixPack → SDAA 适配记录

> 目标：把 HelixPack（pretrain / finetune / vericomp）跑在太初 SDAA 上，并与 CUDA 端**逐项同口径**对照。
> 机器：172.30.20.13（8×SDAA）｜CUDA 参照机：6.21（A100）
> 代码：`helixpack`（本仓库，分支 `adapt/sdaa`）｜参照实现：`VeriComp-Release`（同源早期快照，已完整适配）

## 更新记录
20261125：
1. 提供torch_sdaa(20261125.7.41.dev0+git6807523) 修复了 `torch.flip` 静默 CPU 回退 ，index_select反向在被索引维 >10240时全零，index_add_前向在末维 ≥22k 时值错误的问题
2. **flip 回原生**：`vericomp/modeling.py:_flip_align` / `_CumsumNoFlip.backward`、`vericomp/backbone.py:reverse_complement_ids`
   改回 `torch.flip`（新 runtime 已有 `flip_dma_row*` 内核，不再 cpufallback）。
   单次 0.06–0.95 ms → **0.010–0.019 ms**（旧 index_select 绕法比原生慢 17–530×）；保留 `VERICOMP_LEGACY_FLIP=1` 回退。
3. **RoPE 提速**：新增 `_RoPEApply`，前向物化 `x`、反向入口连续化梯度并输出连续 `dx`。
   fwd+bwd **240.65 → 7.35 ms（32.7×）**，`copy_stride_dma_ND` 消失、写回变 1D copy ≈0.41 ms。
4. **MoE 恢复上游**：`SparseMoE` 稀疏分支回到 `flat[token_idx]` + `routing_weights[token_idx, slot]`
   （旧 gather 绕法丢了 `slot`，输出相对误差 60%；且慢 45–93×）。
5. **清理**：`.gitignore` 加 `*.bak` / `*.bak_*`，删除 3 个误提交的备份文件。




## 1. 底层组件（SDAA 团队提供）

| 组件 | 版本 | 状态 |
|---|---|---|
| torch | `2.12.0+cpu` | ✅ |
| torch_sdaa | `20260929.6.54.dev0+git27912c7` | ✅ |
| tecocc | http://jfrog.tecorigin.net:80/artifactory/tecobs-teco-triton/tecocc_triton/deb/20260630/t2llvm_1.0.0-1.ubuntu2204_amd64.deb | ✅ |
| triton | `3.5.1+git605a827a.sdaa.corefix20261028.1`（SDAA 适配 whl） | ✅ |
| causal_conv1d | `1.6.2.post1`（SDAA 适配 whl） | ✅ fwd+bwd |
| mamba_ssm | 2.3.2.post1（SDAA 适配 whl） | ✅ |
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
| 4 | `ops/triton/{ssd_chunk_scan,ssd_bmm}.py` 的 autotune 配置 | 全部压到 `BLOCK_SIZE_M/N ≤ 64`、`BLOCK_SIZE_K=32`、`num_stages=2` | fp32 tile 占 LDM = `BLOCK_M×BLOCK_N×4B`：128×128=**64 KB**、128×256=**128 KB**，而 LDM 是**从核私有 scratchpad、每从核 256 KB**（一张卡 1 主核 + 4 核组 × 32 从核；HBM 每核组 16 GB），一个 GEMM 要同时放 A/B/C 三块 → **单次 malloc 实测卡在 ≈64 KB（256 KB 的 1/4）**。超限触发 `ldm malloc failed` → **SIGABRT**，try/except 抓不到 |
| 5 | `ops/triton/ssd_combined.py:891-900` + 新增 `ops/outproj_bwd_fp32.py` | 前向统一 dtype（`out.to(dtype)`、`outproj_weight.to(dtype)`）；反向按需 fp32，由 `MAMBA_OUTPROJ_BWD_FP32` 控制（**默认 0 关**） | autocast 下激活 bf16、权重 fp32，TecoBLAS 的 GEMM 要求两侧同 dtype。反向单独做 opt-in 模块，保证 CUDA 侧行为一字不变 |

> 注意 `ssd_state_passing.py:21-25` 的 `BLOCK_SIZE` 保留 64~1024 未改——它是一维的（1024×4B = 4 KB），不超标。

**三条教训**
1. 不要 monkey-patch `torch.cuda = torch.sdaa`，报错点会跑到完全无关的地方。
2. `ldm malloc failed` 是运行时 abort，不是 Python 异常。
3. LDM 是**从核私有**内存（每从核 256 KB，非 HBM、也非核组共享），**单次 malloc 卡在 ~64 KB**（三块 tile + 余量），tile 要压到 64×64 量级；`num_stages` 多一档就多一份缓冲，等同于把 tile 变大。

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
不设则 workspace/上下文落在 0 号核组，进程虽在 `sdaa:N` 上算，实际跨核组执行：**前向 logits 被抹平到 0.5、随后 NaN**（6.21 SDAA 推理上实证：只设 `torch.device("sdaa:N")` 未调 `set_device` 时整批分数坏掉；补上后 sdaa:1 前 4 条分数与 sdaa:0 逐位一致）。**注意这是「绑定遗漏」，不是「非 0 核组本身算错」**——核组独占时数值与 cg0 逐位一致，详见 §9 第 8 条。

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

### 5.0 配置对比表：论文口径 vs SDAA 实际训练口径

#### 5.0.1 下游微调（NT / GB，共用 `finetune/sequence_classification.py`）

| 项 | 论文口径（A100 正式批） | SDAA 实际（NT） | SDAA 实际（GB） | 说明 |
|---|---|---|---|---|
| `--batch-size` | **64** | 32 | 16 / 32 / 64（按 L 与显存） | 论文统一 64；SDAA 卡 14.94 GiB 装不下，NT 降 32，GB 按长度取：L=512→32、L=200/251→64、L=1024→16 |
| `--epochs` | 10 | 10 | 10 | 相同 |
| `--lr` | 1e-4 | 1e-4 | 1e-4 | 相同 |
| `--scheduler` | cosine | cosine | cosine | 相同；`T_max = epochs × len(train_loader)`，按 update 步进，换批量会改变余弦形状 |
| `--weight-decay` | 0.01 | 0.01 | 0.01 | 相同 |
| `--test-every` | **100 步**（每 100 步一次全量 test） | 500 | 2000 | SDAA 单次全量 test 很贵（GB 大测试集 3–5 万条），故稀疏化；**SDAA 与 A100 复跑两侧必须同值**，否则 best 选点粒度不同 |
| 预训练检查点 | `vericomp-residual-skip-30k/checkpoint-010000.pt`（第 10k 步） | 同 | 同 | 与论文同权重 |
| `--seed` / `--split-seed` | 1 / 1 | 1 / 1 | 1 / 1 | 相同 |
| `--head` / `--head-hidden-dim` / `--head-dropout` | linear / 256 / 0.1 | 同 | 同 | 相同 |
| `--model` / `--feature` / `--pooling` | vericomp / backbone / mean | 同 | 同 | 相同 |
| `--freeze-encoder` | False（全参数微调） | False | False | 相同 |
| `--activation-checkpointing` / `--dual-strand` / `--tune-threshold` | False | False | False | 相同 |
| 结果取法 | 周期测试的**最高单次**分值（`test` 口径） | 同 | 同 | 论文曾称「五折均值」，2026-10-19 用日志证伪：每任务仅一篇日志、单 split-seed；按「周期测试前 5 名均值」重算可复现论文 18 个值（最大偏差 0.05） |
| `--device` | cuda（A100） | `sdaa` + `SDAA_VISIBLE_DEVICES` 绑单逻辑核组 | 同 | **适配本体，唯一必然不同的项** |

不暴露成参数、但两侧一致的行为：autocast 均为 `bf16`（`enabled = device.type in ("cuda","sdaa")`）；`AdamW(foreach=True)`（`VERICOMP_ADAMW_NO_FOREACH=1` 可关）；**GradScaler 默认开**（初值 2¹⁶，SDAA 侧卷积内部走 FP16、非规格化被 flush 成 0，官方要求必须开）；clip 在 `scaler.unscale_()` 之后；无梯度累积。

> 论文附录的 forward-only 消融批用的是另一套超参（bs128 / 20ep / 1e-3 / wd0.1 / linear），与正文主表不可混用；本文所有对比只用主表口径。

⚠️ 两个 ⚠️ 任务的复核臂在此之上还额外改了：demo_coding `bs 64→8`（1/8）、dummy_mouse `num-workers 8→4`，并加三个精度开关 `VERICOMP_BB_FP32=1`、`VERICOMP_GS_INIT_SCALE=1048576`（2²⁰）、`VERICOMP_GS_KEEP_SCALE=1`、`FORCE_FLASH=0`。这三个开关未开启时是直接返回原函数的方法级装饰器（零开销），因此上表口径跑出的数就是「纯 bf16 + 默认 scaler」。

#### 5.0.2 ETGP 长序列（`finetune/ETGP/etgp.py`，独立 parser，口径与微调不同）

| 项 | 论文口径（A100，单卡） | SDAA 实际（13 机，DDP 32 逻辑核组） | 说明 |
|---|---|---|---|
| `--data-max-length` | **128000** | **128000** | DNA LongBench 长上下文设定，两侧一致 |
| 批 / 梯度累积 | bs 2 × accum 4（**有效 8**） | **每核组 bs 1 × 32 核组（全局 32）、无累积** | 128k×bs2 单卡 14.94 GiB 必 OOM，故摊到 32 个逻辑核组 |
| `--epochs` | 30 | 30 | 相同（ETGP 默认就是 30，不是微调的 10） |
| `--lr` | 2e-4 | **8e-4** | 全局批量 32/8 = 4×，按线性缩放 2e-4→8e-4 |
| warmup | 论文未写入 | **64 step** | DDP 脚本新增，压大批量起步不稳 |
| `--weight-decay` | 0.1 | 0.1 | 相同 |
| `--max-grad-norm` | 1.0 | 1.0 | 相同 |
| `--test-every` | 100 步 | 每 epoch 一次（64 step/ep） | SDAA 单 epoch 仅 64 step，按 step 评过密；best 仍取 valid 最优 epoch |
| `--num-workers`（训练） / eval batch | 1 / 4 | 1 / 4 | 相同 |
| `--seed` | 17 | 17 | 相同 |
| `--device` | cuda（A100） | `sdaa` + DDP 32 核组 | 适配本体 |
| 端到端耗时 | ≈3.5 h | **≈20.2 h** | 6.21 与 13 实测 wall time |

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

> ✅ **ETGP 128k 在 13 上用 DDP（32 个逻辑核组）已跑通：单卡 bs2×accum4 才 OOM（14.94 GiB 装不下 128k×bs2）；把批量摊到 32 个核组后显存与吞吐都成立，**代价是配置不同（批量/梯度累积按卡数等分）

## 6. 初步探测性能对比

| 场景 | 配置 | SDAA | CUDA | 备注 |
|---|---|---|---|---|
| 单步（首步，含全部 triton 编译） | B=128, L=500 | **453 s** | — | 一次性成本，缓存持久化 |
| 单步（缓存命中） | B=128, L=500 | 98.6 s | — | attention workaround 后降到 **63.5 s** |
| NT H3K79me3 | L=500, B=32, 20 ep | **69.5 h**（17.1 s/step） | — | VeriComp-Release 实测 |
| NT promoter_tata | L=300, B=32, 20 ep | **7.1 h**（8.3 s/step） | — | 同上 |
| NT 30 ep 全量 | DDP 8 卡 | **20.2 h** | 待补 | 含周期验证/评测 |
| ETGP 128k | B=2×accum4, 30 ep | **≈36 天**（bs1 外推） | **2 h 13 min** | SDAA 单卡不可行 |

## 7. 性能对比-SDAA/A100端到端耗时

### 7.1 NT（18 个任务，test 口径 ×100；权重 `vericomp-residual-skip-30k`，bs32/10ep/1e-4/cosine/wd0.01/test_every500）

| 任务 | 精度指标 | SDAA初始scale | SDAA精度适配方法 | SDAA耗时(h) | A100耗时(h) |
| --- | --- | --- | --- | ---: | ---: |
| H3 | mcc | 2²⁰（1048576） | 提高初始scale | 3.86 | 0.22 |
| H4 | mcc | 2¹⁶（默认） | 默认配置 | 3.72 | 0.21 |
| H3K4me1 | mcc | 2²⁰ | 提高初始scale | 8.50 | 0.45 |
| H3K4me2 | mcc | 2²⁰ | 提高初始scale | 8.19 | 0.45 |
| H3K4me3 | mcc | 2¹⁶（默认） | 主干FP32 | 18.68 | 0.52 |
| H3K9ac | mcc | 2¹⁶（默认） | 主干FP32 | 13.71 | 0.39 |
| H3K14ac | mcc | 2¹⁶（默认） | 默认配置 | 8.73 | 0.47 |
| H3K36me3 | mcc | 2¹⁶（默认） | 主干FP32 | 18.50 | 0.49 |
| H3K79me3 | mcc | 2²⁰ | 提高初始scale | 7.72 | 0.41 |
| H4ac | mcc | 2²⁰ | 提高初始scale | 9.20 | 0.49 |
| enhancers | mcc | 2¹⁶（默认） | 默认配置 | 1.98 | 0.22 |
| enhancers_types | mcc | 2¹⁶（默认） | 默认配置 | 1.94 | 0.22 |
| promoter_all | f1_binary | 2¹⁶（默认） | 默认配置 | 13.12 | 0.80 |
| promoter_no_tata | f1_binary | 2¹⁶（默认） | 默认配置 | 11.73 | 0.72 |
| promoter_tata | f1_binary | 2¹⁶（默认） | 默认配置 | 1.34 | 0.10 |
| splice_sites_acceptors | f1_binary | 2¹⁶（默认） | 默认配置 | 7.72 | 0.34 |
| splice_sites_all | accuracy | 2¹⁶（默认） | 默认配置 | 7.23 | 0.43 |
| splice_sites_donors | f1_binary | 2¹⁶（默认） | 默认配置 | 7.56 | 0.34 |

### 7.2 GB（8 个任务，test 口径 ×100；bs 按显存定，10ep，其余同 NT）

| 任务 | 精度指标 | SDAA初始scale | SDAA精度适配方法 | SDAA耗时(h) | A100耗时(h) |
| --- | --- | --- | --- | ---: | ---: |
| demo_human_or_worm | mcc | 2¹⁶（默认） | 默认配置 | 9.37 | 0.55 |
| human_nontata_promoters | f1_binary | 2¹⁶（默认） | 默认配置 | 3.66 | 0.22 |
| human_enhancers_cohn | mcc | 2¹⁶（默认） | 默认配置 | 6.00 | 0.38 |
| demo_coding_vs_intergenomic_seqs | mcc | 2¹⁶（默认） | 默认配置 | 9.39 | 0.63 |
| dummy_mouse_enhancers_ensembl | mcc | 2¹⁶（默认） | 默认配置 | 0.59 | 0.05 |
| human_enhancers_ensembl | mcc | 2¹⁶（默认） | 主干FP32 | 75.81 | 2.24 |
| human_ocr_ensembl | mcc | 2¹⁶（默认） | 主干FP32 | 125.32 | 2.40 |
| human_ensembl_regulatory | accuracy | 2¹⁶（默认） | 主干FP32 | 149.51 | 4.39 |

结论：**主干 FP32 不是 GB 的通用解**——它对 L=512 的三个难任务有效，对短序列/大批量家族（dummy_mouse、demo_coding）反而更差或跑不动。

### 7.3 ETGP（CRISPRi_EPI_K562_hg19，270 例 test）

| 平台 | 配置 | 耗时 |
|---|---|---|
| CUDA（A100，128k，30 ep） | bs4×accum2 | ≈3.5 h |
| **SDAA（13，128k，30 ep，DDP 32 核组）** | `runs/ETGP_ddp32_128k_30ep` | **≈20.2 h** |

## 8. 精度对比-SDAA/论文H100

为了保持论文得干净整洁和统一性，全文采用SDAA对比H100，不添加A100数据。

Table 4: NT 任务上搭载 SDAA 的太初 T100 与搭载 CUDA 的 NVIDIA H100 的性能对比。MCC 以 0–100 计，所有数值单位为 %。误差为 SDAA 相对 CUDA 的无符号偏差，单位为百分点，按 \(|{\rm SDAA}-{\rm CUDA}|\) 计算。

| 任务                   | 指标     | 搭载 SDAA 的太初 T100 | 搭载 CUDA 的 NVIDIA H100 | 误差  |
| ---------------------- | -------- | --------------------- | ------------------------ | ----- |
| H3                     | MCC      | 80.24                 | 80.3                     | 0.06% |
| H4                     | MCC      | 78.89                 | 79.3                     | 0.41% |
| H3K4me1                | MCC      | 50.60                 | 53.7                     | 3.10% |
| H3K4me2                | MCC      | 49.42                 | 47.2                     | 2.22% |
| H3K4me3                | MCC      | 47.60                 | 51.2                     | 3.60% |
| H3K9ac                 | MCC      | 60.68                 | 61.4                     | 0.72% |
| H3K14ac                | MCC      | 58.30                 | 60.2                     | 1.90% |
| H3K36me3               | MCC      | 58.35                 | 60.7                     | 2.35% |
| H3K79me3               | MCC      | 69.53                 | 68.5                     | 1.03% |
| H4ac                   | MCC      | 55.81                 | 58.5                     | 2.69% |
| enhancers              | MCC      | 48.29                 | 52.4                     | 4.11% |
| enhancers_types        | MCC      | 37.71                 | 41.3                     | 3.59% |
| promoter_all           | F1       | 96.45                 | 96.7                     | 0.25% |
| promoter_no_tata       | F1       | 95.96                 | 96.5                     | 0.54% |
| promoter_tata          | F1       | 96.41                 | 95.4                     | 1.01% |
| splice_sites_acceptors | F1       | 97.63                 | 97.7                     | 0.07% |
| splice_sites_all       | accuracy | 97.67                 | 97.9                     | 0.23% |
| splice_sites_donors    | F1       | 97.23                 | 97.9                     | 0.67% |

Table 5: GB 任务上搭载 SDAA 的太初 T100 与搭载 CUDA 的 NVIDIA H100 的准确率对比。两者准确率单位均为 %。误差为 SDAA 相对 CUDA 的无符号偏差，单位为百分点，按 \(|{\rm SDAA}-{\rm CUDA}|\) 计算。

| 任务                             | 搭载 SDAA 的太初 T100 | 搭载 CUDA 的 NVIDIA H100 | 误差  |
| -------------------------------- | --------------------- | ------------------------ | ----- |
| demo_human_or_worm               | 96.91                 | 97.1                     | 0.19% |
| demo_coding_vs_intergenomic_seqs | 91.93                 | 94.0                     | 2.07% |
| dummy_mouse_enhancers_ensembl    | 76.03                 | 77.3                     | 1.27% |
| human_enhancers_cohn             | 73.63                 | 73.1                     | 0.53% |
| human_nontata_promoters          | 95.84                 | 95.9                     | 0.06% |
| human_enhancers_ensembl          | 89.24                 | 89.0                     | 0.24% |
| human_ocr_ensembl                | 78.55                 | 79.2                     | 0.65% |
| human_ensembl_regulatory         | 86.64                 | 88.1                     | 1.46% |

Table 6: K562 上 SDAA 适配的 ETGP 评估，采用与表 9 相同的 CRISPRi-EPI hg19 划分。两列对比移植到太初 SDAA 软件栈的 HelixPack 与 NVIDIA H100 上的 CUDA 运行。(（test 270 例 / 10 正例，SE≈0.07 → 不显著）)

| 指标         | 搭载 SDAA 的太初 T100 | 搭载 CUDA 的 NVIDIA H100 | 误差  |
| ------------ | --------------------- | ------------------------ | ----- |
| 验证集 AUROC | 0.8890                | 0.9017                   | 1.27% |
| 验证集 AUPRC | 0.5742                | 0.5995                   | 2.53% |
| 测试集 AUROC | 0.9617                | 0.9481                   | 1.36% |
| 测试集 AUPRC | 0.6205                | 0.6912                   | 7.07% |



## 8. SDAA 精度适配方法（按问题家族）

| 问题家族 | 表现 | 手段 | loss scale | 与A100对比效果 |
|---|---|---|---|---|
|组蛋白修饰（H3K4me2/H4ac/H3K79me3/H3K4me1/H3…） | 系统性偏低 −7 ~ −21 分 | `GS_INIT_SCALE=2^20` + `KEEP_SCALE=1` | **1048576** | 回到 ±2 分内 |
|H3K9ac / H3K4me3 / H3K36me3 | 换 scale 反而变坏或仍低 | **主干 FP32**（`BB_FP32=1` + `ATTN_BF16=1`） | 默认 65536 | H3K9ac −4.44→−1.38；其余边际 |
|GB 三个难任务（L=512） | 训练过程持续恶化（loss 三连升） | **主干 FP32** | 默认 65536 | Δ ≤ 0.7 分|
|GB dummy_mouse（短序列/大批量） | 差 3.3 分 | 试过**主干 FP32 → 更差**（mcc 52.07 → 47.30） | — | **不可用，勿再用** |
|其余 NT/GB 任务 | 本来就正常 | 纯默认 bf16 | **65536（2^16，PyTorch 默认）** | −0.05 ~ −1.2 分 |
|取数逻辑 bug | 「18 个任务系统性偏低」的假象 | 修正聚合层取数位置 | — | 消掉假偏差 |

**loss scale 取值只有两档：默认 `65536`（2^16）、修复 `1048576`（2^20）。** 没有第三档在用。
`VERICOMP_ALLOC_FP32`、`CUMSUM_MATMUL`、`MOE_FP32`（死开关）实测**无效或未接线**，不要指望。

## 9. 关键坑回顾

| # | 坑 | 后果 | 处置 |
|---|---|---|---|
| 1 | monkey-patch `torch.cuda = torch.sdaa` | 破坏 `_CudaDeviceProperties`，报错点远离现场 | 用 mamba 内部 backend 变量 |
| 2 | `ldm malloc failed` | 是 SIGABRT，`try/except` 无效 | 压 tile 到 ≤64×64 |
| 3 | LDM 是从核私有 scratchpad，**每从核 256 KB**（1 主核 + 4 核组 × 32 从核/卡；HBM 16 GB/核组）；单次 malloc ≈**64 KB** | 128×256 tile 必崩（SIGABRT 不可捕获） | 同 2 |
| 4 | bf16×fp32 混合 GEMM | TecoBLAS 不支持 | 显式 `.to(dtype)` |
| 5 | `torch.flip` 静默 CPU 回退 | 性能塌陷或 CPU 栈溢出，**不报错** | 换 `index_select` |
| 6 | `cumsum` 反向内含 flip | 前向快、反向慢 | 自定义 autograd |
| 7 | 1-D `index_select` 源长 >2.7e4 | **反向全零**，某些层完全学不动 | 换 `gather` |
| 8 | 非 0 逻辑核组（**曾误判为「数值错误/NaN」，2026-11-10 已撤回**） | 非 0 核组（cg1/2/3）在**被独占**时与 cg0 **逐位一致**：L=512 纯前向 0.70703125、前向+反向+AdamW、+GradScaler 全对上；L=12800 及 `etgp.py` 原命令在 cg3 得 train 0.622802734375（= cg0）。曾经的 NaN 真凶是三类**环境/方法学伪影**：①逐模块 `isnan().sum().item()` hook（强制同步+额外分配，连 cg0 的 loss 都会从 0.707 变 0.705）；②张量经 `torch.save/load` 磁盘往返；③**同一核组被多个进程共用**——显存被占满后运行时**静默产出 NaN 而不报 OOM** | 不必退回单核：**每进程独占一个逻辑核组**即可多路并行（ETGP DDP 32 核组已跑通 30 epoch）；每个逻辑核组上限 **14.94 GiB**（`teco-smi` 显示的 65536 MB 是整卡），派单前必须按核组查占用，不能只看整卡 0% |
| 9 | GradScaler scale 只降不升 | 梯度被压死 | 抬 init_scale / 加 floor（bf16 下通常不需要） |
| 10 | `autocast(device_type="cuda")` | 在 SDAA 上静默不生效 | `device_type=device.type` |
| 11 | `force_flash_attention=True` + fp32 | dtype 校验直接抛错 | 关 flash 或配 `ATTN_BF16` |
| 12 | 用「单 batch 无 NaN」当通过标准 | 掩盖真实问题 | 走真实前反向 + 裁剪 + Adam + 多状态门禁 |
| 13 | triton 缓存放在 `/data`（大仓库盘）+ 编译中途 kill | 后续进程 385 线程 D 状态**无限期卡死**，且基线代码同样中招（缓存被污染） | 缓存放干净目录/内存盘 `/dev/shm`；不要中途 kill 编译 |

## 10. 待办

| 项 | 说明 |
|---|---|
| 多 seed 误差棒 | 目前多为单 seed，需 3 seed 才能报波动 |
