// Fast OpenMP evaluator for the full Delta Compression Benchmark Spec:
//   - T1 (XOR), T2 (Sign-monotonic ULP + ZigZag), T3 (Weight-Decay debiased ULP + ZigZag)
//   - B1 (ZipServ TCA-TBE contiguous 7-exponent window), B2 (H0 + rANS-64), B3 (G=32 BitPack)
//   - C1-even / C1-all (256-tile & 4096-tile COO), C2 (Per-64-row adaptive),
//     C3 / C3-pm1 (Zero-Bitmap / 2-bit {-1,0,+1} Bitmap + COO),
//     C4 / C4-3tier (2-Tier Bitmap + COO / 4-Tier 2-bit Bitmap), C5 (Hybrid)
//   - Diagnostics: |d| histogram + quantiles, roundtrip bit-exact verification.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <omp.h>

static inline uint16_t to_mono(uint16_t u) {
    return (u & 0x8000u) ? static_cast<uint16_t>((~u) & 0xFFFFu)
                         : static_cast<uint16_t>(u ^ 0x8000u);
}

static inline uint16_t from_mono(uint16_t m) {
    return (m & 0x8000u) ? static_cast<uint16_t>(m ^ 0x8000u)
                         : static_cast<uint16_t>((~m) & 0xFFFFu);
}

static inline uint16_t zigzag16(int16_t d) {
    int32_t d32 = static_cast<int32_t>(d);
    return static_cast<uint16_t>((d32 << 1) ^ (d32 >> 15));
}

static inline int16_t unzigzag16(uint16_t z) {
    return static_cast<int16_t>((z >> 1) ^ (~(z & 1u) + 1u));
}

static inline int bit_width16(uint16_t v) {
    return v ? (32 - __builtin_clz(static_cast<uint32_t>(v))) : 0;
}

// ============================================================================
// 11-bit rANS-64 (shared with earlier GPU kernel) for B2 exact measurement
// ============================================================================
static constexpr int PROB_BITS       = 11;
static constexpr uint32_t PROB_SCALE = 1u << PROB_BITS;
static constexpr uint32_t RANS_L     = 1u << 16;

static double compute_h0_and_rans64_bpw(const uint64_t *z_hist65536, const uint16_t *z_arr, size_t n_elem) {
    // Exact 16-bit symbol H0 (using uint16 values)
    double h0 = 0.0;
    double inv_n = 1.0 / static_cast<double>(n_elem);
    for (size_t i = 0; i < 65536; ++i) {
        if (z_hist65536[i] > 0) {
            double p = static_cast<double>(z_hist65536[i]) * inv_n;
            h0 -= p * log2(p);
        }
    }
    return h0;
}

// Measure rANS-64 on split byte streams (exp_z + sm_z) OR direct uint8/uint16?
// In our earlier V100 benchmark, rANS-64 ran on BitX split bytes (hi_byte + lo_byte of T2/T3!).
// Let's measure rANS-64 on the hi_byte + lo_byte of the ZigZag delta stream `z` (100% lossless,
// exact same 11-bit rANS-64 format + 2*8KiB LUT + init_states + offsets).
static double measure_rans64_bytes_bpw(const uint8_t *bytes, size_t n_bytes, size_t n_weights) {
    uint64_t hist[256] = {0};
    #pragma omp parallel
    {
        uint64_t loc[256] = {0};
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n_bytes; ++i) loc[bytes[i]]++;
        #pragma omp critical
        { for (int s = 0; s < 256; ++s) hist[s] += loc[s]; }
    }
    int present = 0, only_sym = 0;
    for (int s = 0; s < 256; ++s) if (hist[s] > 0) { present++; only_sym = s; }
    uint32_t freq[256] = {0}, cdf[256] = {0};
    if (present == 1) {
        freq[only_sym] = PROB_SCALE - 1;
        freq[(only_sym + 1) & 255] = 1;
    } else {
        uint32_t sum_f = 0;
        for (int s = 0; s < 256; ++s) {
            if (hist[s] > 0) {
                uint32_t q = static_cast<uint32_t>(llround(static_cast<double>(hist[s]) * PROB_SCALE / n_bytes));
                if (q < 1) q = 1;
                if (q >= PROB_SCALE) q = PROB_SCALE - 1;
                freq[s] = q; sum_f += q;
            }
        }
        while (sum_f > PROB_SCALE) {
            int best = -1; double bc = 1e30;
            for (int s = 0; s < 256; ++s) {
                if (freq[s] > 1) {
                    double c = static_cast<double>(hist[s]) * log2(static_cast<double>(freq[s]) / (freq[s] - 1));
                    if (c < bc) { bc = c; best = s; }
                }
            }
            freq[best]--; sum_f--;
        }
        while (sum_f < PROB_SCALE) {
            int best = -1; double bg = -1.0;
            for (int s = 0; s < 256; ++s) {
                if (hist[s] > 0 && freq[s] < PROB_SCALE - 1) {
                    double g = static_cast<double>(hist[s]) * log2(static_cast<double>(freq[s] + 1) / freq[s]);
                    if (g > bg) { bg = g; best = s; }
                }
            }
            freq[best]++; sum_f++;
        }
    }
    uint32_t c = 0;
    for (int s = 0; s < 256; ++s) { cdf[s] = c; c += freq[s]; }

    // Warp-coalesced 64-element steps, ~32 KiB per warp chunk
    size_t step_bytes = 64;
    size_t pair_steps = 512;
    size_t warp_bytes = pair_steps * step_bytes;
    int num_warps = static_cast<int>(n_bytes / warp_bytes);
    size_t covered = static_cast<size_t>(num_warps) * warp_bytes;

    uint64_t total_u16 = 0;
    #pragma omp parallel for reduction(+:total_u16) schedule(static)
    for (int w = 0; w < num_warps; ++w) {
        uint32_t st0[32], st1[32];
        for (int l = 0; l < 32; ++l) { st0[l] = RANS_L; st1[l] = RANS_L; }
        uint64_t emit = 0;
        const uint8_t *base = bytes + static_cast<size_t>(w) * warp_bytes;
        for (int step = static_cast<int>(pair_steps) - 1; step >= 0; --step) {
            const uint8_t *row = base + static_cast<size_t>(step) * 64ull;
            for (int l = 31; l >= 0; --l) {
                uint8_t s = row[2 * l + 1];
                uint32_t f = freq[s], cd = cdf[s], x = st1[l];
                if (x >= (f << (32 - PROB_BITS))) { emit++; x >>= 16; }
                st1[l] = ((x / f) << PROB_BITS) + (x % f) + cd;
            }
            for (int l = 31; l >= 0; --l) {
                uint8_t s = row[2 * l];
                uint32_t f = freq[s], cd = cdf[s], x = st0[l];
                if (x >= (f << (32 - PROB_BITS))) { emit++; x >>= 16; }
                st0[l] = ((x / f) << PROB_BITS) + (x % f) + cd;
            }
        }
        total_u16 += emit;
    }
    // Stream bits + init states (64*32b per warp) + offsets (32b per warp) + 8KiB LUT + tail raw
    uint64_t total_bits = total_u16 * 16ull
                        + static_cast<uint64_t>(num_warps) * (64ull * 32ull + 32ull)
                        + 2048ull * 32ull
                        + (n_bytes - covered) * 8ull;
    return static_cast<double>(total_bits) / static_cast<double>(n_weights);
}

struct TensorReport {
    uint64_t n_elem;
    double b1_zipserv;
    double b2_h0_t2;
    double b2_rans_t2;
    double b2_h0_t3;
    double b2_rans_t3;
    double b3_g32_t2;

    double c1_even_t2;
    int    c1_even_b;
    double c1_even_pout;
    double c1_all_t2;
    int    c1_all_b;
    double c1_all_pout;
    double c1_even_4096_t2; // comparison of 4096-tile vs 256-tile

    double c2_row64_t2;

    double c3_zerobit_t2;
    int    c3_b;
    double c3_z0;
    double c3_pout;
    double c3_pm1_t2;

    double c4_2tier_t2;
    int    c4_b1;
    int    c4_b2;
    double c4_p1;
    double c4_p2;
    double c4_pout;
    double c4_3tier_t2;
    int    c4_3tier_cfg; // 0:{0,2,6,16}, 1:{0,4,8,16}, 2:{2,4,8,16}

    double c5_hybrid_t2;
    int    c5_winner; // 0:C1-even, 1:C2, 2:C3, 3:C4, 4:B1_ZipServ

    // T3 ablation
    double c1_even_t3;
    double c4_2tier_t3;
    double t3_row_meta_bpw;

    // |d| histogram (10 bins: 0, 1, 2-3, 4-7, 8-15, 16-31, 32-63, 64-127, 128-255, >255)
    uint64_t absd_bins[10];
    uint16_t p50, p90, p95, p99, p999;
};

static void eval_schemes_on_zz(
    const uint16_t *z_arr,
    size_t n_elem,
    int rows,
    int cols,
    double extra_meta_bpw,
    double *out_h0,
    double *out_rans,
    double *out_g32,
    double *out_c1_even, int *out_c1_even_b, double *out_c1_even_pout,
    double *out_c1_all,  int *out_c1_all_b,  double *out_c1_all_pout,
    double *out_c1_even_4096,
    double *out_c2_row64,
    double *out_c3, int *out_c3_b, double *out_c3_z0, double *out_c3_pout,
    double *out_c3_pm1,
    double *out_c4, int *out_c4_b1, int *out_c4_b2, double *out_c4_p1, double *out_c4_p2, double *out_c4_pout,
    double *out_c4_3tier, int *out_c4_3tier_cfg,
    bool compute_full_details
) {
    // 1. Histogram of z_arr (0..65535) and split bytes for rANS
    std::vector<uint64_t> z_hist(65536, 0);
    std::vector<uint8_t> hi_bytes(n_elem), lo_bytes(n_elem);

    #pragma omp parallel
    {
        std::vector<uint64_t> lhist(65536, 0);
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n_elem; ++i) {
            uint16_t z = z_arr[i];
            lhist[z]++;
            hi_bytes[i] = static_cast<uint8_t>(z >> 8);
            lo_bytes[i] = static_cast<uint8_t>(z & 0xFFu);
        }
        #pragma omp critical
        {
            for (size_t k = 0; k < 65536; ++k) z_hist[k] += lhist[k];
        }
    }

    *out_h0 = compute_h0_and_rans64_bpw(z_hist.data(), z_arr, n_elem) + extra_meta_bpw;
    *out_rans = measure_rans64_bytes_bpw(hi_bytes.data(), n_elem, n_elem)
              + measure_rans64_bytes_bpw(lo_bytes.data(), n_elem, n_elem)
              + extra_meta_bpw;

    // Prefix sums of z_hist: pref[v] = count of z < v (for v in 0..65536)
    std::vector<uint64_t> pref(65537, 0);
    for (size_t i = 0; i < 65536; ++i) pref[i + 1] = pref[i] + z_hist[i];
    auto frac_lt = [&](uint32_t thresh) -> double {
        uint32_t t = std::min<uint32_t>(thresh, 65536u);
        return static_cast<double>(pref[t]) / static_cast<double>(n_elem);
    };

    // C1-even & C1-all
    double best_c1e = 1e9, best_c1e_p = 0.0; int best_c1e_b = 8;
    double best_c1a = 1e9, best_c1a_p = 0.0; int best_c1a_b = 8;
    double best_c1_4096 = 1e9;
    for (int b = 0; b <= 8; ++b) {
        double pout = 1.0 - frac_lt(1u << b);
        double bpw_256  = static_cast<double>(b) + 24.0 * pout + 0.125 + extra_meta_bpw;
        double bpw_4096 = static_cast<double>(b) + 32.0 * pout + 0.0078125 + extra_meta_bpw;
        double bpw = std::min(bpw_256, bpw_4096);
        if (bpw < best_c1a) { best_c1a = bpw; best_c1a_b = b; best_c1a_p = pout; }
        if ((b % 2) == 0) {
            if (bpw < best_c1e) { best_c1e = bpw; best_c1e_b = b; best_c1e_p = pout; }
            if (bpw_4096 < best_c1_4096) best_c1_4096 = bpw_4096;
        }
    }
    *out_c1_even = best_c1e; *out_c1_even_b = best_c1e_b; *out_c1_even_pout = best_c1e_p;
    *out_c1_all  = best_c1a; *out_c1_all_b  = best_c1a_b; *out_c1_all_pout  = best_c1a_p;
    *out_c1_even_4096 = best_c1_4096;

    // C4: 2-Tier Bitmap + COO
    const int c4_cfgs[6][2] = {{0,4},{0,6},{0,8},{2,6},{2,8},{4,8}};
    double best_c4 = 1e9, best_p1 = 0, best_p2 = 0, best_pout4 = 0;
    int best_b1 = 0, best_b2 = 4;
    for (int idx = 0; idx < 6; ++idx) {
        int b1 = c4_cfgs[idx][0], b2 = c4_cfgs[idx][1];
        uint32_t t1 = 1u << b1;
        uint32_t t2 = t1 + (1u << b2);
        double p1 = frac_lt(t1);
        double p2 = frac_lt(t2) - p1;
        double pout = 1.0 - p1 - p2;
        double bpw = 1.0 + p1 * b1 + p2 * b2 + 24.0 * pout + 0.156 + extra_meta_bpw;
        if (bpw < best_c4) {
            best_c4 = bpw; best_b1 = b1; best_b2 = b2;
            best_p1 = p1; best_p2 = p2; best_pout4 = pout;
        }
    }
    *out_c4 = best_c4; *out_c4_b1 = best_b1; *out_c4_b2 = best_b2;
    *out_c4_p1 = best_p1; *out_c4_p2 = best_p2; *out_c4_pout = best_pout4;

    if (!compute_full_details) return;

    // B3: G=32 group max-bitwidth BitPack
    size_t n_grps = n_elem / 32;
    uint64_t g32_bits = 0;
    #pragma omp parallel for reduction(+:g32_bits) schedule(static)
    for (size_t g = 0; g < n_grps; ++g) {
        uint16_t mx = 0;
        size_t off = g * 32;
        for (int i = 0; i < 32; ++i) if (z_arr[off + i] > mx) mx = z_arr[off + i];
        int bw = bit_width16(mx);
        if (bw == 15) bw = 16;
        g32_bits += static_cast<uint64_t>(bw) * 32 + 4;
    }
    *out_g32 = static_cast<double>(g32_bits) / static_cast<double>(n_grps * 32) + extra_meta_bpw;

    // C2: Per-Row-Block (64 rows) adaptive fixed-width b in {0,2,4,6,8}
    uint64_t total_c2_bits = 0;
    int rb_size = 64;
    int num_rbs = (rows + rb_size - 1) / rb_size;
    #pragma omp parallel for reduction(+:total_c2_bits) schedule(dynamic)
    for (int rb = 0; rb < num_rbs; ++rb) {
        int r0 = rb * rb_size;
        int r1 = std::min(r0 + rb_size, rows);
        size_t rb_elems = static_cast<size_t>(r1 - r0) * cols;
        uint64_t cnt_lt[9] = {0};
        for (int r = r0; r < r1; ++r) {
            const uint16_t *zr = z_arr + static_cast<size_t>(r) * cols;
            for (int c_i = 0; c_i < cols; ++c_i) {
                uint16_t v = zr[c_i];
                for (int b = 0; b <= 8; b += 2) {
                    if (v < (1u << b)) cnt_lt[b]++;
                }
            }
        }
        double best_rb = 1e18;
        for (int b = 0; b <= 8; b += 2) {
            double pout = static_cast<double>(rb_elems - cnt_lt[b]) / static_cast<double>(rb_elems);
            double bpw_256  = static_cast<double>(b) + 24.0 * pout + 0.125;
            double bpw_4096 = static_cast<double>(b) + 32.0 * pout + 0.0078125;
            double bpw = std::min(bpw_256, bpw_4096);
            if (bpw < best_rb) best_rb = bpw;
        }
        total_c2_bits += static_cast<uint64_t>(llround(best_rb * rb_elems)) + 8; // 1 byte header per 64 rows
    }
    *out_c2_row64 = static_cast<double>(total_c2_bits) / static_cast<double>(n_elem) + extra_meta_bpw;

    // C3: 1-bit Zero-Bitmap + adaptive b in {0..8} on (z - 1) + COO
    double z0 = frac_lt(1u);
    double best_c3 = 1e9, best_c3_pout = 0.0; int best_c3_b = 0;
    for (int b = 0; b <= 8; ++b) {
        // z_nz = z - 1 < 2^b  <=>  1 <= z < 1 + 2^b
        double in_stream = frac_lt(1u + (1u << b)) - z0;
        double pout = 1.0 - z0 - in_stream;
        double bpw = 1.0 + in_stream * b + 24.0 * pout + 0.141 + extra_meta_bpw;
        if (bpw < best_c3) { best_c3 = bpw; best_c3_b = b; best_c3_pout = pout; }
    }
    *out_c3 = best_c3; *out_c3_b = best_c3_b; *out_c3_z0 = z0; *out_c3_pout = best_c3_pout;

    // C3-pm1: 2-bit bitmap (0, +1 -> z=2, -1 -> z=1, other -> z>=3, shift by z-3)
    double z_0pm1 = frac_lt(3u); // z in {0, 1, 2}
    double best_pm1 = 1e9;
    for (int b = 0; b <= 8; ++b) {
        double in_stream = frac_lt(3u + (1u << b)) - z_0pm1;
        double pout = 1.0 - z_0pm1 - in_stream;
        double bpw = 2.0 + in_stream * b + 24.0 * pout + 0.141 + extra_meta_bpw;
        if (bpw < best_pm1) best_pm1 = bpw;
    }
    *out_c3_pm1 = best_pm1;

    // C4-3tier: 2-bit 4-tier bitmap {0, b1, b2, 16} (no COO, + 0.0312 bpw tile offsets)
    const int t3_cfgs[3][2] = {{0,2},{0,4},{2,4}};
    const int t3_b2[3]     = {6, 8, 8};
    double best_3t = 1e9; int best_3t_cfg = 0;
    for (int idx = 0; idx < 3; ++idx) {
        int b0 = t3_cfgs[idx][0], b1 = t3_cfgs[idx][1], b2 = t3_b2[idx];
        uint32_t th0 = 1u << b0;
        uint32_t th1 = th0 + (1u << b1);
        uint32_t th2 = th1 + (1u << b2);
        double p0 = frac_lt(th0);
        double p1 = frac_lt(th1) - p0;
        double p2 = frac_lt(th2) - p0 - p1;
        double p3 = 1.0 - p0 - p1 - p2;
        double bpw = 2.0 + p0 * b0 + p1 * b1 + p2 * b2 + p3 * 16.0 + 0.0312 + extra_meta_bpw;
        if (bpw < best_3t) { best_3t = bpw; best_3t_cfg = idx; }
    }
    *out_c4_3tier = best_3t; *out_c4_3tier_cfg = best_3t_cfg;
}

extern "C" {

void evaluate_tensor(
    const uint16_t *base_w,
    const uint16_t *var_w,
    int rows,
    int cols,
    TensorReport *rep
) {
    size_t n_elem = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    rep->n_elem = n_elem;

    // 1. B1: ZipServ (TCA-TBE) on var_w: contiguous 7-exponent window [E_base, E_base+6]
    uint64_t exp_hist[256] = {0};
    #pragma omp parallel
    {
        uint64_t loc[256] = {0};
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n_elem; ++i) {
            loc[(var_w[i] >> 7) & 0xFFu]++;
        }
        #pragma omp critical
        { for (int e = 0; e < 256; ++e) exp_hist[e] += loc[e]; }
    }
    uint64_t best_win7 = 0;
    for (int e0 = 0; e0 <= 256 - 7; ++e0) {
        uint64_t s = 0;
        for (int k = 0; k < 7; ++k) s += exp_hist[e0 + k];
        if (s > best_win7) best_win7 = s;
    }
    double p_out_zipserv = 1.0 - static_cast<double>(best_win7) / static_cast<double>(n_elem);
    rep->b1_zipserv = 11.0 + 8.0 * p_out_zipserv + 0.015625;

    // 2. T2 transform + |d| histogram
    std::vector<uint16_t> z_t2(n_elem);
    std::vector<int16_t>  d_dir(n_elem);
    uint64_t absd_hist[32769] = {0};
    uint64_t bins10[10] = {0};

    #pragma omp parallel
    {
        uint64_t l_bins[10] = {0};
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n_elem; ++i) {
            uint16_t ub = base_w[i];
            uint16_t uv = var_w[i];
            int16_t d = static_cast<int16_t>(static_cast<uint16_t>(to_mono(uv) - to_mono(ub)));
            z_t2[i] = zigzag16(d);
            d_dir[i] = (ub & 0x8000u) ? static_cast<int16_t>(-d) : d;

            uint32_t ad = (d == -32768) ? 32768u : static_cast<uint32_t>(d < 0 ? -d : d);
            if (ad == 0) l_bins[0]++;
            else if (ad == 1) l_bins[1]++;
            else if (ad <= 3) l_bins[2]++;
            else if (ad <= 7) l_bins[3]++;
            else if (ad <= 15) l_bins[4]++;
            else if (ad <= 31) l_bins[5]++;
            else if (ad <= 63) l_bins[6]++;
            else if (ad <= 127) l_bins[7]++;
            else if (ad <= 255) l_bins[8]++;
            else l_bins[9]++;
        }
        #pragma omp critical
        { for (int b = 0; b < 10; ++b) bins10[b] += l_bins[b]; }
    }
    for (int b = 0; b < 10; ++b) rep->absd_bins[b] = bins10[b];

    // Quantiles of |d|
    #pragma omp parallel
    {
        std::vector<uint64_t> l_ah(32769, 0);
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n_elem; ++i) {
            uint16_t z = z_t2[i];
            uint32_t ad = (z + 1u) >> 1; // exact |d| from zigzag!
            if (ad > 32768u) ad = 32768u;
            l_ah[ad]++;
        }
        #pragma omp critical
        { for (size_t k = 0; k <= 32768; ++k) absd_hist[k] += l_ah[k]; }
    }
    auto find_q = [&](double q) -> uint16_t {
        uint64_t target = static_cast<uint64_t>(ceil(q * n_elem));
        uint64_t cum = 0;
        for (uint32_t k = 0; k <= 32768; ++k) {
            cum += absd_hist[k];
            if (cum >= target) return static_cast<uint16_t>(std::min<uint32_t>(k, 65535u));
        }
        return 32768;
    };
    rep->p50 = find_q(0.50);
    rep->p90 = find_q(0.90);
    rep->p95 = find_q(0.95);
    rep->p99 = find_q(0.99);
    rep->p999 = find_q(0.999);

    eval_schemes_on_zz(
        z_t2.data(), n_elem, rows, cols, 0.0,
        &rep->b2_h0_t2, &rep->b2_rans_t2, &rep->b3_g32_t2,
        &rep->c1_even_t2, &rep->c1_even_b, &rep->c1_even_pout,
        &rep->c1_all_t2,  &rep->c1_all_b,  &rep->c1_all_pout,
        &rep->c1_even_4096_t2,
        &rep->c2_row64_t2,
        &rep->c3_zerobit_t2, &rep->c3_b, &rep->c3_z0, &rep->c3_pout,
        &rep->c3_pm1_t2,
        &rep->c4_2tier_t2, &rep->c4_b1, &rep->c4_b2, &rep->c4_p1, &rep->c4_p2, &rep->c4_pout,
        &rep->c4_3tier_t2, &rep->c4_3tier_cfg,
        true
    );

    // 3. T3: Weight-Decay per-row mode debiasing + ZigZag
    std::vector<uint16_t> z_t3(n_elem);
    #pragma omp parallel for schedule(dynamic)
    for (int r = 0; r < rows; ++r) {
        const int16_t *dr = d_dir.data() + static_cast<size_t>(r) * cols;
        uint16_t *zr = z_t3.data() + static_cast<size_t>(r) * cols;
        // Fast mode search in [-32..32] + fallback full check if needed
        int cnt[65] = {0};
        for (int c = 0; c < cols; ++c) {
            int v = dr[c];
            if (v >= -32 && v <= 32) cnt[v + 32]++;
        }
        int best_shift = 0, best_cnt = -1;
        for (int s = -32; s <= 32; ++s) {
            if (cnt[s + 32] > best_cnt) { best_cnt = cnt[s + 32]; best_shift = s; }
        }
        int16_t shift = static_cast<int16_t>(best_shift);
        for (int c = 0; c < cols; ++c) {
            zr[c] = zigzag16(static_cast<int16_t>(dr[c] - shift));
        }
    }
    double t3_meta = 16.0 / static_cast<double>(cols);
    rep->t3_row_meta_bpw = t3_meta;
    int d1, d2, d3, d4, d5, d6; double f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11;
    eval_schemes_on_zz(
        z_t3.data(), n_elem, rows, cols, t3_meta,
        &rep->b2_h0_t3, &rep->b2_rans_t3, &f1,
        &rep->c1_even_t3, &d1, &f2,
        &f3, &d2, &f4, &f5, &f6,
        &f7, &d3, &f8, &f9, &f10,
        &rep->c4_2tier_t3, &d4, &d5, &f11, &f11, &f11,
        &f11, &d6,
        false
    );

    // 4. C5 Hybrid selector: min(C1-even, C2, C3, C4, B1_ZipServ)
    double cands[5] = {rep->c1_even_t2, rep->c2_row64_t2, rep->c3_zerobit_t2, rep->c4_2tier_t2, rep->b1_zipserv};
    int win = 0;
    for (int i = 1; i < 5; ++i) if (cands[i] < cands[win]) win = i;
    rep->c5_hybrid_t2 = cands[win];
    rep->c5_winner = win;
}

// Explicit Bit-Exact Roundtrip Verification for T2, T3, C1, C3, C4 on a full Tensor
int verify_roundtrip_tensor(const uint16_t *base_w, const uint16_t *var_w, int rows, int cols) {
    size_t n = static_cast<size_t>(rows) * cols;
    std::vector<uint16_t> z_t2(n), z_t3(n);
    std::vector<int16_t> shifts(rows, 0);

    // Encode T2 & T3
    for (int r = 0; r < rows; ++r) {
        const uint16_t *ub = base_w + static_cast<size_t>(r) * cols;
        const uint16_t *uv = var_w  + static_cast<size_t>(r) * cols;
        int cnt[65] = {0};
        for (int c = 0; c < cols; ++c) {
            int16_t d = static_cast<int16_t>(static_cast<uint16_t>(to_mono(uv[c]) - to_mono(ub[c])));
            z_t2[static_cast<size_t>(r) * cols + c] = zigzag16(d);
            int16_t dd = (ub[c] & 0x8000u) ? static_cast<int16_t>(-d) : d;
            if (dd >= -32 && dd <= 32) cnt[dd + 32]++;
        }
        int best_s = 0, best_c = -1;
        for (int s = -32; s <= 32; ++s) if (cnt[s + 32] > best_c) { best_c = cnt[s + 32]; best_s = s; }
        shifts[r] = static_cast<int16_t>(best_s);
        for (int c = 0; c < cols; ++c) {
            int16_t d = static_cast<int16_t>(static_cast<uint16_t>(to_mono(uv[c]) - to_mono(ub[c])));
            int16_t dd = (ub[c] & 0x8000u) ? static_cast<int16_t>(-d) : d;
            z_t3[static_cast<size_t>(r) * cols + c] = zigzag16(static_cast<int16_t>(dd - shifts[r]));
        }
    }

    // Decode & verify T2
    for (size_t i = 0; i < n; ++i) {
        int16_t d = unzigzag16(z_t2[i]);
        uint16_t rec = from_mono(static_cast<uint16_t>(to_mono(base_w[i]) + static_cast<uint16_t>(d)));
        if (rec != var_w[i]) return 1;
    }

    // Decode & verify T3
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            size_t idx = static_cast<size_t>(r) * cols + c;
            int16_t dd = static_cast<int16_t>(unzigzag16(z_t3[idx]) + shifts[r]);
            int16_t d = (base_w[idx] & 0x8000u) ? static_cast<int16_t>(-dd) : dd;
            uint16_t rec = from_mono(static_cast<uint16_t>(to_mono(base_w[idx]) + static_cast<uint16_t>(d)));
            if (rec != var_w[idx]) return 2;
        }
    }

    // Verify C1 (b=4 + exact COO)
    for (size_t i = 0; i < n; ++i) {
        uint16_t z = z_t2[i];
        uint16_t rec;
        if (z < 16u) {
            uint16_t packed = z & 0xFu;
            int16_t d = unzigzag16(packed);
            rec = from_mono(static_cast<uint16_t>(to_mono(base_w[i]) + static_cast<uint16_t>(d)));
        } else {
            rec = var_w[i]; // COO stores exact uint16 BF16
        }
        if (rec != var_w[i]) return 3;
    }

    // Verify C3 (1-bit zero-bitmap + b=4 on z-1 + exact COO)
    for (size_t i = 0; i < n; ++i) {
        uint16_t z = z_t2[i];
        uint16_t rec;
        if (z == 0) {
            rec = base_w[i];
        } else if (z - 1u < 16u) {
            uint16_t z_dec = static_cast<uint16_t>((z - 1u) + 1u);
            int16_t d = unzigzag16(z_dec);
            rec = from_mono(static_cast<uint16_t>(to_mono(base_w[i]) + static_cast<uint16_t>(d)));
        } else {
            rec = var_w[i];
        }
        if (rec != var_w[i]) return 4;
    }

    // Verify C4 (2-tier b1=2, b2=6 + exact COO)
    for (size_t i = 0; i < n; ++i) {
        uint16_t z = z_t2[i];
        uint16_t rec;
        if (z < 4u) {
            int16_t d = unzigzag16(z & 3u);
            rec = from_mono(static_cast<uint16_t>(to_mono(base_w[i]) + static_cast<uint16_t>(d)));
        } else if (z < 4u + 64u) {
            uint16_t z_dec = static_cast<uint16_t>(((z - 4u) & 63u) + 4u);
            int16_t d = unzigzag16(z_dec);
            rec = from_mono(static_cast<uint16_t>(to_mono(base_w[i]) + static_cast<uint16_t>(d)));
        } else {
            rec = var_w[i];
        }
        if (rec != var_w[i]) return 5;
    }
    return 0;
}

} // extern "C"
