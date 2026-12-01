# 手动 CUDA 解码器显存泄漏：排查过程与调试方法

日期：2026-07-31
对象：`air_llm/airllm/airllm_llama_cuda.py`（手写 Llama 解码器，Qwen2-0.5B 测试）

## 1. 现象

用 `scripts/probe_leak_cuda_manual.py` 每步采样 RSS / VRAM alloc / reserved / peak：

```text
[ after init   ] RSS=  0.989 GB | VRAM alloc= 0.000 reserved= 0.000 peak= 0.000 GB
[ prefill done ] RSS=  1.749 GB | VRAM alloc= 0.936 reserved= 1.008 peak= 0.967 GB
[decode step   1] RSS=  1.777 GB | VRAM alloc= 1.584 reserved= 1.672 peak= 1.846 GB
[ total 5 steps] RSS=  1.786 GB | VRAM alloc= 4.180 reserved= 4.420 peak= 4.442 GB
```

**判据**：VRAM alloc 每 decode 步 +0.65GB，而 RSS 平稳。KV cache 的理论增长只有
~20KB/步（24 层 × 2 × 2 kv heads × 64 head_dim × 2B），排除合法增长 → 真泄漏。

## 2. 排查流程

```mermaid
flowchart TD
    A["每步采样 RSS / alloc / peak"] --> B{"alloc 是否随步数线性增长"}
    B -->|是| C["用理论值排除合法增长 KV cache"]
    C --> D["开启 CUDA memory history 并抓快照"]
    D --> E["回放 alloc / free_completed，按分配栈分组"]
    E --> F["锁定泄漏点：nn.Module.to() 的参数张量 2.59GB"]
    F --> G["gc.get_objects 检查存活模块：0 个 TransformerBlock"]
    G --> H["推论：存活的是裸权重张量，被 autograd 图 pin 住"]
    H --> I["修复：整体包 torch.inference_mode"]
    I --> J["复测：alloc 恒定 0.254GB，零增长"]
```

### Step 1：每步采样，确认泄漏

`probe_leak_cuda_manual.py` 在每个 decode 步后打印
`psutil RSS` + `torch.cuda.memory_allocated / reserved / max_memory_allocated`。
alloc 线性增长 = 泄漏；只有 reserved 增长 = 碎片化（本例 alloc 增长，排除碎片化）。

### Step 2：用理论计算交叉核对实测

| 项 | 理论值 |
|----|--------|
| KV cache 增量 / 步 | 24 层 × 2 × 2 kv × 64 × 2B ≈ 20KB |
| 一层 block 权重 | ≈ 31MB（0.5B 模型） |
| 实测增长 / 步 | ≈ 0.65GB ≈ 21 层的量级 |

增长量与"每一步 pin 住一次 forward 的全部层权重"吻合（cat 链跨步累积，
平均摊到每步约一半），与"KV cache 合法增长"差 4 个数量级。

### Step 3：显存分配快照定位分配点

```python
torch.cuda.memory._record_memory_history(max_entries=100_000)
# ... 跑 prefill + 3 个 decode 步 ...
snap = torch.cuda.memory._snapshot()   # 必须在 disable 之前！
torch.cuda.memory._record_memory_history(enabled=None)
```

按 Python 分配帧分组 live 字节：

```text
total live: 2.853 GB across 3700 blocks
  2.5865 GB  x1499 module.py:1374 convert          ← 泄漏：nn.Module.to() 参数
  0.2536 GB  x1    airllm_llama_cuda.py:267 _embed_weight   ← tied embed，设计内常驻
  0.0034 GB  x186 linear.py:134 forward             ← KB 级激活，正常
  ...
```

`module.py:1374` 是 `torch/nn/modules/module.py` 的 `_apply.convert`，即
`block.to(device, dtype)` 创建参数张量的位置 → **每层 block 的参数在 `del block`
后仍被持有**。

### Step 4：确认"是谁持有"——排除模块对象存活

```python
blocks = [o for o in gc.get_objects() if type(o).__name__ == "TransformerBlock"]
# 结果：0 个存活，但 alloc 仍 1.584GB
```

模块对象已释放，存活的是**裸权重张量** → 持有者不是 Python 对象图，
而是 C++ 侧的 autograd 计算图（`gc.get_referrers` 看不到 C++ 持有者，
这一步是关键的排除法）。

最小复现对照实验（单独 `del block` + `gc.collect()` 后 alloc 归零）证明：
泄漏只在**真实 forward 之后**出现 → 指向 autograd。

### Step 5：根因

`model_generate` 在 grad 开启状态下做推理：

```mermaid
flowchart LR
    C1["decode 第 n 步 KV cache：torch.cat 旧 cache 与 k"] --> C2["旧 cache 张量及其 autograd 图"]
    C1 --> C3["k 的 LinearBackward 持有 k_proj 权重"]
    C3 --> C4["k 的输入 x 是上一层输出"]
    C4 --> C5["递归回溯：本步全部 24 层的 o_proj 与 mlp 权重"]
```

1. KV cache 张量带 grad_fn，沿残差流回溯 pin 住**当步 forward 所有层权重**（~744MB）
2. `torch.cat([old_cache, k])` 的 grad_fn 同时持有旧 cache → 上一步的图被链进来
3. 每个 decode 步净增约一步 forward 的全部权重，永不释放

数字完全吻合：prefill 后 0.94GB（24 层 + embed）→ 每步 +0.65GB → 5 步 4.18GB。

### Step 6：修复

`airllm_llama_cuda.py` 的 `model_generate` 主体整体包进 `torch.inference_mode()`：
推理专用路径本就不该建计算图，顺带略快。

### Step 7：验证（baseline → change → benchmark）

| 阶段 | 修复前 alloc | 修复后 alloc |
|------|-------------|-------------|
| prefill 后 | 0.936 GB | **0.254 GB** |
| decode 1 步 | 1.584 GB | **0.254 GB** |
| decode 5 步 | 4.180 GB | **0.254 GB** |

0.254GB 恰好是 tied embedding 表（lm_head 复用，设计内常驻），零增长。
输出仍正确（`Paris`，argmax token 序列不变）。

## 3. 踩过的坑（本会话实录）

1. **`_record_memory_history(enabled=None)` 会清空历史**——`_snapshot()` 必须在
   disable **之前**调用，否则快照为空（action counts 为 0）。
2. **快照记录格式是 dict**（`action` / `addr` / `size` / `frames` 内联），不是
   文档示例里的 tuple；action 名是 `alloc` / `free_completed`（还有
   `free_requested`、`segment_alloc/free` 不参与张量级回放）。
3. 回放算法：`alloc` 按 `addr` 记录，`free_completed` 按 `addr` 删除；
   剩余即 live 张量。
4. `gc.get_referrers` / `gc.get_objects` 只能看到 **Python 侧**持有者；
   C++ autograd 图的 pin 看不到——"模块已释放但显存不降"本身就是强信号。
5. 包名陷阱：`airllm.airllm` 是模块 `airllm/airllm.py` 而不是子包，
   导入手写类要用 `airllm.airllm_llama_cuda`。

## 4. 可复用的显存泄漏排查清单

```text
1. 每步采样：RSS + memory_allocated + reserved + peak
     alloc 增长=泄漏；仅 reserved 增长=碎片化（empty_cache 可解）
2. 理论值交叉核对：KV cache / 激活 / 权重的理论字节数 vs 实测增长
3. memory history 快照：_record_memory_history → _snapshot（disable 前！）
     回放 alloc/free_completed，按 Python 分配帧分组，找 top holder
4. 二分定位持有层：
     gc.get_objects 找存活模块实例
     gc.get_referrers 找 Python 持有者
     模块没了但显存不降 → 怀疑 autograd / C++ 持有
5. 最小复现：脱离完整流程单测 del + gc + memory_allocated
6. 修复后按 baseline → change → benchmark 复测，确认曲线平直且输出不变
```

相关脚本：

| 脚本 | 用途 |
|------|------|
| `scripts/probe_leak_cuda_manual.py` | 每步 RSS/VRAM 采样（可配 PROBE_TOKENS） |
| `scripts/probe_vram_holders.py` | memory history 快照 + 按分配帧分组 top holder |
| `scripts/verify_steps_cuda_manual.py` | 分步 logits 对拍 transformers |
