# Split-Plane C4 编码与 Shared-Base Kernel 规范

> 状态：**压缩算法已冻结（Freeze）**，当前聚焦 P0 CUDA 实现与带宽/吞吐验收。

## 1. T2 变换：单调 ULP 模减 + ZigZag（100% Bit-Exact）

```cpp
__device__ __host__ inline uint16_t bf16_to_ordered(uint16_t x) {
    return (x & 0x8000u) ? static_cast<uint16_t>(~x) : static_cast<uint16_t>(x ^ 0x8000u);
}
__device__ __host__ inline uint16_t ordered_to_bf16(uint16_t o) {
    return (o & 0x8000u) ? static_cast<uint16_t>(o ^ 0x8000u) : static_cast<uint16_t>(~o);
}
__device__ __host__ inline uint16_t encode_ulp_zigzag(uint16_t base_b, uint16_t ft_b) {
    int16_t d = static_cast<int16_t>(bf16_to_ordered(ft_b) - bf16_to_ordered(base_b));
    return static_cast<uint16_t>((static_cast<uint16_t>(d) << 1) ^ static_cast<uint16_t>(d >> 15));
}
__device__ __host__ inline uint16_t decode_ulp_zigzag(uint16_t base_b, uint16_t zz) {
    uint16_t d = static_cast<uint16_t>((zz >> 1) ^ static_cast<uint16_t>(-(zz & 1u)));
    return ordered_to_bf16(static_cast<uint16_t>(bf16_to_ordered(base_b) + d));
}
```

---

## 2. Split-Plane C4 内存布局（按 256 元素 Tile 划分）

离线按 Tensor 粒度从 4 个模板中择优（存 2-bit 元数据），全部满足高比特对齐 `HI_BITS = B2 - B1 ∈ {4, 8}`：
- **`(0, 4)`**（高稀疏 RLVR，如 `qwen-orz`）｜ **`(0, 8)`**（如 `llama-openscholar`）
- **`(2, 6)`**（中度 SFT，如 `qwen-huatuo`, `llama-guard`）｜ **`(4, 8)`**（重度 SFT，如 `instruct`, `openthinker`, `hermes`）

对 `zz = encode_ulp_zigzag(base, ft)`：`zz < (1<<B1)` 归 Tier-1；`(1<<B1) <= zz < (1<<B2)` 归 Tier-2；`zz >= (1<<B2)` 归 COO 异常值。纵向切分为 3 个定长对齐平面（零比特浪费、零变长移位）：

1. **Plane 1 (`lo_stream`)**：所有元素的低 `B1` 位密集打包（`B1 ∈ {0,2,4}`），静态偏移 `uint4` 128-bit 满带宽读取。
2. **Plane 2 (`bitmap32[]` + `hi_stream` + `tile_hi_offsets[]`)**：每 32 元素 1 个 `uint32_t` 位图，每 256 元素 Tile 预存起始偏移（消除跨 Tile 串行依赖）；仅 `is_t2 == 1` 的元素存固定 `4-bit` 或 `8-bit` 高位，Warp 内用单周期 `__popc` 并行定位：
   ```cpp
   uint32_t is_t2 = (bm >> lane) & 1u;
   int hi_idx = warp_hi_base + __popc(bm & ((1u << lane) - 1u));
   uint32_t zz = lo | ((is_t2 ? load_hi<HI_BITS>(hi_stream, hi_idx) : 0u) << B1);
   ```
3. **Plane 3 (`coo_idx_u8[]` + `coo_val_u16[]` + `tile_coo_offsets[]`)**：每异常值 24 bit（占比 `0.1%–2.6%`，严格优于 Bitmap），在 Tile 还原阶段原地覆写，保证 100% Bit-Exact。

---

## 3. Shared-Base Grouped GEMV/GEMM 架构约束

针对首版 V100 `K≥2` 带宽崩塌，强制遵循：
1. **Base 常驻 SMEM，只读一次 HBM**：每步沿 `K_dim` 将 `W_base` Tile（`16–32 KB`）用 `uint4` 读入 SMEM，被当前 Batch 内全部 $K$ 个模型共享。
2. **外层按模型 `m = 0..K-1` 串行循环（$O(1)$ 寄存器）+ Block 内零分歧分发**：
   ```cpp
   load_base_tile_to_smem(W_base, smem_base);
   __syncthreads();
   for (int m = 0; m < K; ++m) {
       switch (model_tpl[m]) { // Block 内统一标量 -> 零 Warp 分歧，内部编译期全展开
           case T_BASE: run_base(smem_base, x[m], acc[m]); break;
           case T_0_4:  run_c4<0, 4>(smem_base, delta[m], x[m], acc[m]); break;
           case T_0_8:  run_c4<0, 8>(smem_base, delta[m], x[m], acc[m]); break;
           case T_2_6:  run_c4<2, 6>(smem_base, delta[m], x[m], acc[m]); break;
           case T_4_8:  run_c4<4, 8>(smem_base, delta[m], x[m], acc[m]); break;
       }
   }
   ```
3. **Decode + Prefill 全覆盖 Dispatch**：统一入口按每模型 Token 数 $M_m$ 路由至 `M=1` Decode GEMV、`M_m ∈ [2,32]` Small-M Batched Decode GEMM、以及 Large-M Prefill / 混合 Batch Grouped GEMM。
4. **P0 两阶段推进**：
   * **Stage A**：Uncompressed Base（16 bpw）+ C4（5.68 bpw），`K=2,4,8` 流量 `21.68 / 33.04 / 55.76 bpw` 已全面低于 `ZipServ×K`，优先验证 C4 有效带宽与加速比。
   * **Stage B**：叠加 ZipServ Base（11.26 bpw）+ C4，进一步压缩单卡显存并拉大 `K=2,4,8` 相对 `ZipServ×K` 的流量优势（`24.8% / 37.2% / 43.4%`）。
5. **Gate 1 验收线**：解压单测 `max_abs_uint16_diff == 0`；GEMV FP32 误差 `< 1e-6`；V100 `K=2,4,8` 有效带宽 `≥ 650 GB/s`；Stage A 实测相对 `cuBLAS×K` 达 `>1.3× / >1.7× / >2.0×`，Stage B 相对 `ZipServ×K` 达 `>1.25× / >1.45× / >1.65×`。
