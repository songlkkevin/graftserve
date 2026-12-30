# GraftServe 交接 · Direct12 Base + 4bit ULP Delta

更新于 2026-12-30 · 分支 `direct12-delta4` · 目标平台 NVIDIA H20（`sm_90`）

**当前 P0 是让多个微调模型共享一份 Direct12 基座，在 Decode 内核中逐个恢复目标 BF16 片段并直接做 MMA。** 首个用例建议用 Qwen3-8B 的 `model.layers.18.mlp`，沿输出维依次拼接 `gate_proj.weight`、`up_proj.weight`，得到 `[24576,4096]`。变体 S02、S04 各处理 1 个 token。

**开发起点**为父仓库 `f1a88a9` 和代码子模块 `2bc23a6`。该版本已验证原版独立 Direct12（未做 warp specialization），每个模型各存一份完整编码。共享基座、Delta4 打包、CUDA 差分恢复和端到端对照计时均待实现。[研究背景](docs/PROJECT_CONTEXT.md)与[路线图](docs/ROADMAP_NSDI28.md)中的 T2 + C4 是早期方案，本分支按第 4 节的 4bit 格式开发。

## 1. 接手先跑基线

从父仓库根目录工作。新克隆先切到 `direct12-delta4`，按父仓库记录的提交初始化子模块。`.gitmodules` 的跟踪分支仍为 `main`，不要用 `--remote` 更新到另一版算子。已有工作区先检查两处未提交改动。

```bash
git status -sb
git submodule update --init --recursive
git submodule status
git -C graftserve-code status -sb
make -C graftserve-code/kernels test-cpu
```

CPU 需要 Python 3.9+、NumPy、C++17 和 Make。GPU 另需 CUDA 版 PyTorch 与 nvcc。可通过 WeTERM 的 `H20_1_graftserve` 会话进入项目容器，在含相同源码的根目录运行。先选空闲卡，下面以卡 0 为例。

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 make -C graftserve-code/kernels -j2 ARCH=sm_90 test-gpu
```

基线在 H20、CUDA 12.8.61 上通过 **5 项 CPU 测试、168 项 GPU 检查**。两条命令使用合成数据，无需模型下载。子模块若处于 detached HEAD，开发前从当前提交创建工作分支。提交时先提交子模块，再更新父仓库指针。

## 2. 待办与验收顺序

### P0 · 无损 Decode 融合

- [ ] **CPU 编解码**。复用现有 MMA 排列，按第 4 节实现 Delta4 打包和参考解码。先通过示例向量和边界测试，再逐模型核对第 5 节的字节数。
- [ ] **GPU 逐位恢复**。增加共享基座的打包与调度入口，保留 `Engine.pack_independent` 作对照。先允许测试路径导出完整权重，逐位对比原始 BF16。
- [ ] **融合计算**。先做 `M=1` 的 Grouped GEMV，再做各模型 `M=2..8` 和混合行数的 Grouped GEMM，最后覆盖路线图的 `M=9..32`。在线路径复用 Base 片段，只在寄存器或共享内存中恢复目标片段，避免整张目标矩阵写回显存。
- [ ] **H20 对照**。补齐真实权重读取和计时入口。以相同权重、输入和模型顺序对比 cuBLAS、独立 Direct12、共享 Direct12 + Delta4，按第 6 节报告正确性与性能。

多位开发者共用同一格式、测试向量和基线，可以独立探索 CTA 与 warp 分工、Split-K、预取深度、跨变体复用方式、ESC 前缀计数和寄存器布局。若改变格式，另标版本并单独统计字节数。

### P1 / P2 · 后续系统工作

- [ ] **P1** 扩展 Prefill、混合批次与统一调度，接入单卡 vLLM、按层物化缓存和同基座批处理。
- [ ] **P2** 评估多卡放置、只迁移 Delta 的热迁移、请求合批路由及端到端消融。NSDI ’28 Spring 排期见[路线图](docs/ROADMAP_NSDI28.md)。

## 3. 代码入口与现有执行路径

令 `Wᵢ[N,D]` 为目标权重，`Xᵢ[Mᵢ,D]` 为激活，`Yᵢ = Xᵢ Wᵢᵀ`。本文用 `K` 表示同批活跃变体数，Split-K 切分的是归约维 `D`。同一批的 `N,D` 相同，每个变体可以有不同的 `Mᵢ`。

| 入口 | 接手要点 |
| --- | --- |
| [dispatch.py](graftserve-code/kernels/decode/dispatch.py) · [reference.py](graftserve-code/kernels/baselines/reference.py) | `Engine(build, order=1).pack_independent(base, variants)` → `select(ids)` → `prepare_decode(xs)` → 调用返回的命令。`-1` 选基座，`0` 选传入的第一个变体。样本 S 编号与运行时下标分开记录。 |
| [packing.py](graftserve-code/kernels/codec/packing.py) · [pack.cpp](graftserve-code/kernels/codec/pack.cpp) | 输入为行主序连续 NumPy `<u2` 原始位。`N,D` 均为 16 的倍数，`N×D ≤ 2²⁹`。`permute<false>` 将权重排成 `mma.m16n8k16` 的 A 操作数顺序。当前 `gs_pack` 只接受独立权重。 |
| [direct12.hpp](graftserve-code/kernels/codec/direct12.hpp) · [direct12.cuh](graftserve-code/kernels/codec/direct12.cuh) | CPU 编码和解码、GPU `expand_r12`。先还原 Base 的 BF16 位，再施加 Delta。 |
| [direct12.cu](graftserve-code/kernels/baselines/direct12.cu) · [operand.cuh](graftserve-code/kernels/common/operand.cuh) | 原版预取、激活加载、MMA 与归约。一个 CTA 当前只算一个模型的 16 个输出通道，跨模型复用要另行实现。 |
| [problem.cuh](graftserve-code/kernels/common/problem.cuh) · [abi.py](graftserve-code/kernels/common/abi.py) | CUDA 与 Python ctypes 的字段顺序、类型必须一致。独立路径的 `Item.delta` 实际指向完整 Direct12 流，`Problem.root` 还未用于共享。 |
| [verify_gpu.py](graftserve-code/kernels/tests/verify_gpu.py) · [reference.cuh](graftserve-code/kernels/baselines/reference.cuh) · [dense.cu](graftserve-code/kernels/baselines/dense.cu) | GPU 逐位校验、通用回退和相同累加顺序的 Dense MMA 参考。 |

原版预取路径用 4 个 warp 沿 `D` 均分，分别做 FP32 累加，最后在 CTA 内按 warp 顺序归约。`D` 为 512 的倍数且满足网格限制时，`M=1` 走 `prefetched<1,8>`，直接读取 X。最大行数为 2–8 时先转置 X，再走 `prefetched<8,8>`。两条路径都先预取 8 步低位和高位，再跟随转义指针。已有基线支持到 32 行，本轮真实权重实验每模型最多 8 行。

## 4. 编码约定与最小测试向量

Base 和每个目标先做**相同的 MMA 排列**。按矩阵独立编码，每个 `16×16` tile 有 32 个 lane，每 lane 连续 8 个 BF16。以下 `P=N×D`，`t` 为矩阵内 tile 序号，`i=32t+lane`，多字节字段均为小端。

**Direct12 Base** 复用现有格式。前 `P` 字节保存低字节，随后 `P/2` 字节保存压紧的高位，尾部按需存原始片段。第 `i` 组读取字节偏移 `8i` 的 8 字节和 `P+4i` 的 4 字节。

- **普通组**。每个 BF16 省略恒定的第 11–14 位。复用 `expand_r12` 从高位字解出符号和第 8–10 位，补回 `0x3800` 并拼入低字节。
- **整组转义**。若组内任一值不满足 `(b & 0x7800) == 0x3800`，或前四个低字节全为零，低位区前 32 位写零，后 32 位写从流起点算起的 16 字节块号，指向 8 个原始 BF16。

**Delta4** 逐权重计算有序 BF16 位模式的整数距离。用至少 32 位有符号整数做减法，保留 `±0`、跨符号和 NaN 的原始位模式。

```python
def ordered(b):
    return b ^ (0xffff if b & 0x8000 else 0x8000)

def inverse(u):
    return u ^ (0x8000 if u & 0x8000 else 0xffff)

def encode(base, target):
    d = ordered(int(target)) - ordered(int(base))
    return d + 8 if -7 <= d <= 7 else 0

def decode(base, code, literals, esc_index):
    if code == 0:
        return int(literals[esc_index])  # literals 是 uint16 数组
    return inverse(ordered(int(base)) + int(code) - 8)
```

- **主码流**。每 lane 一个 `uint32`，第 `j` 个主码占位 `[4j,4j+3]`，`j=0..7`。码 `1..15` 对应 `−7..+7`，`8` 表示不变。非零码恢复为 `inverse(ordered(base) + code - 8)`。
- **转义流**。码 `0` 表示 ESC，按 tile、lane、lane 内元素的顺序保存单个目标的 `uint16` 原始位。即使 Base 整组转义，Delta 仍按单个权重解释。
- **偏移表**。每 tile 一个 `uint32`，末尾再加一个。`offset[0]=0`，单位是转义值个数。某个 ESC 的索引等于 `offset[t]` 加上同 tile 内排在它之前的 ESC 数，最后一项等于本矩阵 ESC 总数。

**自测**。一个 tile 的前 8 个 Base 都取 `0xbf80`，令有序差为 `[0,+1,−1,+7,−7,+12,−20,0]`，其余 248 个权重不变。第一个主码字应为 `0x8001f798`，其余 31 个字均为 `0x88888888`，偏移表为 `[0,2]`，转义字节依次为 `74 bf 94 bf`，合计 **140 字节**。

## 5. 当前评测集与容量

只用同尺寸官方 `Qwen/Qwen3-{8,14,32}B` 作为共享参考，每个变体直接相对官方权重编码。以下样本保留原编号，版本和分片校验值可点击各行清单查看。

| 参考模型 | 入选样本 | 层数 | Gate/Up 的 `[N,D]` | ESC 率 | Delta bpw | 相对 BF16 |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| [Qwen3-8B](https://github.com/songlkkevin/graftserve/blob/a4b89a02d38aa52e9e663a9d1dab775a384a4a3b/results/q8_survey/models.json) | S02、S04–S08、S10（7 个） | 36 | `[24576,4096]` | 8.3533% | 5.4615 | 2.930× |
| [Qwen3-14B](https://github.com/songlkkevin/graftserve/blob/a4b89a02d38aa52e9e663a9d1dab775a384a4a3b/results/qscale/14/shards.json) | S01–S10（10 个） | 40 | `[34816,5120]` | 6.8235% | 5.2168 | 3.067× |
| [Qwen3-32B](https://github.com/songlkkevin/graftserve/blob/a4b89a02d38aa52e9e663a9d1dab775a384a4a3b/results/qscale/32/shards.json) | S01、S02、S04、S05、S07、S10（6 个） | 64 | `[51200,5120]` | 6.5709% | 5.1764 | 3.091× |
| **筛选后合计** | **23 个** | | | **6.8971%** | **5.2285** | **3.060×** |

**统计范围**。每层按输出行依次拼接 Q/K/V 和 Gate/Up，另计 O、Down，共 4,144 张组合矩阵。对 `P` 个权重、`T` 张矩阵、`E` 个 ESC，预期 Delta 字节数为 `P/2 + 4×(P/256 + T) + 2E`。按总元素数加权，`bpw = 8 × 总字节 / P`。共享 Base、额外对齐、描述符、嵌入、输出头和归一化均另计。这是按真实权重统计推算的容量，实际打包和性能仍需验证。

**样本来源**。原抽样排除线性权重全为 NaN 的 32B/S08，备选 S11 未补位。查看压缩率后又移除 8B/S01、S03、S09 和 32B/S03、S06、S09。原 29 个有效变体为 6.6337 bpw。报告 23 个变体的结果时注明筛选条件，不能直接套用[原表](https://github.com/songlkkevin/graftserve/blob/a4b89a02d38aa52e9e663a9d1dab775a384a4a3b/results/qscale/fixed_ulp.csv)的 `original_valid` 或未含偏移表的 `fixed4_bpw`。

<details>
<summary>从父仓库的固定历史快照列出模型版本并复算逐模型字节数</summary>

在父仓库根目录执行。若单分支克隆缺少该快照，先执行 `git fetch origin main`。无需切换分支。仓库只提供清单和计数，真实实验需按对应 revision 准备 BF16 权重并核验分片。

```bash
python3 - <<'PY'
import csv, io, json, subprocess
rev = 'a4b89a02d38aa52e9e663a9d1dab775a384a4a3b'
def read(path):
    return subprocess.check_output(['git', 'show', f'{rev}:results/{path}']).decode()

rows = csv.DictReader(io.StringIO(read('qscale/fixed_ulp.csv')))
stats = {(int(r['size']), r['group']): r for r in rows}
total = count = 0
for size, depth, ids in [(8, 36, [2,4,5,6,7,8,10]), (14, 40, range(1,11)), (32, 64, [1,2,4,5,7,10])]:
    models = json.loads(read('q8_survey/models.json' if size == 8 else f'qscale/{size}/shards.json'))
    print(size, 'base', models['base']['repo'], models['base']['revision'])
    for i in ids:
        key = f's{i:02d}'
        row = stats[size, key]
        n, e = int(row['elements']), int(row['escapes4'])
        length = n//2 + 4*(n//256 + 4*depth) + 2*e
        print(size, key, models[key]['repo'], models[key]['revision'], length, f'{8*length/n:.4f} bpw')
        total += length
        count += n
assert (total, count) == (240496371470, 367974678528)
PY
```

</details>

## 6. 正确性和性能验收

1. **无损性**。CPU 和 GPU 导出权重均按原始 16 位逐元素比较。覆盖 ±0、符号翻转、指数边界、±7/±8、Base 保留标记冲突、全转义、无转义与跨 tile 偏移。用实际权重复核主码、偏移、转义三项的字节数。
2. **计算结果**。按相同 Split-K 和归约顺序与 Dense MMA 逐位比较，另用 FP32 参考检查相对 L2 ≤ 0.004、最大绝对误差 ≤ `0.01 × max(abs(ref)) + 1e-6`。覆盖变体子集、混合行数和更换输入后的 CUDA Graph 回放。
3. **计时**。建议先测 `K=1,2,4`、每模型 `M=1,4,8`，再在 14B 测 `K=8`。按不同变体组成同尺寸批次。每种方法预热 15 次，随机交替回放至少 31 次，记录 P50、P95、加速比、设备和版本。计入每次必需的输入转置和归约，离线打包单列。先看共享路径相对独立 Direct12 的收益。路线图 Gate 1 的目标仍是 `K=2,4,8` 时均快于 `cuBLAS × K` 和 `ZipServ × K`，ZipServ 需另行准备。
4. **带宽**。逻辑有效带宽按一份共享 Base、所有活跃 Delta 和 BF16 输入输出的字节总数除以耗时计算。用 Nsight Compute 另测 DRAM 实际读写，检查 Base 是否重复加载。当前分支没有 cuBLAS 基准或 NCU 采集脚本。

**为什么先做 Gate/Up**。[H20 单卡 vLLM 首轮采集](docs/EXPERIMENTS.md#2-h20-单卡-vllm-首轮采集)使用 Qwen3-8B 形状、随机 BF16 权重和 eager 模式。在 `B=1,S=512` 时，四组投影占 Decode GPU kernel 累计时间的 71.32%，其中 Gate/Up 占总时间的 33.33%。

**历史参照**。下表为早期 Qwen3-8B 第 18 层 Gate/Up、4 个旧变体的 H20 单卡 CUDA Graph P50。需在当前样本上重测。另一次 `M=8` 同轮对比中，原版为 197.504 µs，warp specialization 为 268.096 µs。

| 每模型 M | cuBLAS × 4 | 独立 Direct12 | 加速比 |
| ---: | ---: | ---: | ---: |
| 1 | 253.184 µs | 189.152 µs | 1.339× |
| 8 | 257.184 µs | 201.568 µs | 1.276× |
