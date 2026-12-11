#!/usr/bin/env python3
"""Run the complete Delta Compression Benchmark Spec across Qwen2.5-7B and Llama-3.1-8B."""
import ctypes as ct
import json
import sys
from pathlib import Path
import numpy as np

REPO = Path("/home/linkai/mfs/zipllm-gksm-20261203")
sys.path.insert(0, str(REPO))
import measure

SCRATCH = Path("/home/linkai/.gemini/antigravity-cli/brain/9666c693-0cd9-4818-84cf-8e3b9e0647c3/scratch")
lib = ct.CDLL(str(SCRATCH / "libeval_spec.so"))


class TensorReport(ct.Structure):
    _fields_ = [
        ("n_elem", ct.c_uint64),
        ("b1_zipserv", ct.c_double),
        ("b2_h0_t2", ct.c_double),
        ("b2_rans_t2", ct.c_double),
        ("b2_h0_t3", ct.c_double),
        ("b2_rans_t3", ct.c_double),
        ("b3_g32_t2", ct.c_double),
        ("c1_even_t2", ct.c_double),
        ("c1_even_b", ct.c_int),
        ("c1_even_pout", ct.c_double),
        ("c1_all_t2", ct.c_double),
        ("c1_all_b", ct.c_int),
        ("c1_all_pout", ct.c_double),
        ("c1_even_4096_t2", ct.c_double),
        ("c2_row64_t2", ct.c_double),
        ("c3_zerobit_t2", ct.c_double),
        ("c3_b", ct.c_int),
        ("c3_z0", ct.c_double),
        ("c3_pout", ct.c_double),
        ("c3_pm1_t2", ct.c_double),
        ("c4_2tier_t2", ct.c_double),
        ("c4_b1", ct.c_int),
        ("c4_b2", ct.c_int),
        ("c4_p1", ct.c_double),
        ("c4_p2", ct.c_double),
        ("c4_pout", ct.c_double),
        ("c4_3tier_t2", ct.c_double),
        ("c4_3tier_cfg", ct.c_int),
        ("c5_hybrid_t2", ct.c_double),
        ("c5_winner", ct.c_int),
        ("c1_even_t3", ct.c_double),
        ("c4_2tier_t3", ct.c_double),
        ("t3_row_meta_bpw", ct.c_double),
        ("absd_bins", ct.c_uint64 * 10),
        ("p50", ct.c_uint16),
        ("p90", ct.c_uint16),
        ("p95", ct.c_uint16),
        ("p99", ct.c_uint16),
        ("p999", ct.c_uint16),
    ]


lib.evaluate_tensor.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.POINTER(TensorReport)]
lib.verify_roundtrip_tensor.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
lib.verify_roundtrip_tensor.restype = ct.c_int


def read_tensor_u16(t) -> np.ndarray:
    shape = tuple(t.shape)
    return np.ascontiguousarray(np.frombuffer(measure.read_at(t.data, 0, t.data.size), dtype="<u2").reshape(shape))


def eval_pair(base_name: str, var_name: str, layer_ids: list[int], include_special: bool = True):
    base_ts, _ = measure.load_model(REPO / "weights" / base_name, set())
    var_ts, _ = measure.load_model(REPO / "weights" / var_name, set())

    projs = [
        "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    ]

    tensor_recs = []
    for lid in layer_ids:
        for p in projs:
            k = f"model.layers.{lid}.{p}"
            if k in base_ts and k in var_ts and base_ts[k].dtype == var_ts[k].dtype == "BF16":
                b_arr = read_tensor_u16(base_ts[k])
                v_arr = read_tensor_u16(var_ts[k])
                rows, cols = b_arr.shape
                rep = TensorReport()
                lib.evaluate_tensor(b_arr.ctypes.data, v_arr.ctypes.data, rows, cols, ct.byref(rep))
                tensor_recs.append((lid, p, rep))

    special_recs = {}
    if include_special:
        for sk in ("model.embed_tokens.weight", "lm_head.weight"):
            if sk in base_ts and sk in var_ts and base_ts[sk].dtype == var_ts[sk].dtype == "BF16":
                b_arr = read_tensor_u16(base_ts[sk])
                v_arr = read_tensor_u16(var_ts[sk])
                rows, cols = b_arr.shape
                rep = TensorReport()
                lib.evaluate_tensor(b_arr.ctypes.data, v_arr.ctypes.data, rows, cols, ct.byref(rep))
                special_recs[sk] = rep

    return tensor_recs, special_recs


def agg_reports(reps: list[TensorReport]) -> dict:
    tot_n = sum(r.n_elem for r in reps)
    def wavg(attr):
        return sum(getattr(r, attr) * r.n_elem for r in reps) / tot_n

    bins = [sum(r.absd_bins[i] for r in reps) for i in range(10)]
    winners = [0] * 5
    for r in reps:
        winners[r.c5_winner] += 1

    # Element-weighted mean of b* / b1 / b2 / quantiles (plus modal config)
    c1e_bs = [r.c1_even_b for r in reps]
    c4_cfgs = [(r.c4_b1, r.c4_b2) for r in reps]
    c3_bs = [r.c3_b for r in reps]
    from collections import Counter
    mode_c1b = Counter(c1e_bs).most_common(1)[0][0]
    mode_c4 = Counter(c4_cfgs).most_common(1)[0][0]
    mode_c3b = Counter(c3_bs).most_common(1)[0][0]

    return {
        "n_elem": tot_n,
        "b1_zipserv": wavg("b1_zipserv"),
        "b2_h0_t2": wavg("b2_h0_t2"),
        "b2_rans_t2": wavg("b2_rans_t2"),
        "b2_h0_t3": wavg("b2_h0_t3"),
        "b2_rans_t3": wavg("b2_rans_t3"),
        "b3_g32_t2": wavg("b3_g32_t2"),
        "c1_even_t2": wavg("c1_even_t2"),
        "c1_even_b_mode": mode_c1b,
        "c1_even_pout": wavg("c1_even_pout"),
        "c1_all_t2": wavg("c1_all_t2"),
        "c1_even_4096_t2": wavg("c1_even_4096_t2"),
        "c2_row64_t2": wavg("c2_row64_t2"),
        "c3_zerobit_t2": wavg("c3_zerobit_t2"),
        "c3_b_mode": mode_c3b,
        "c3_z0": wavg("c3_z0"),
        "c3_pout": wavg("c3_pout"),
        "c3_pm1_t2": wavg("c3_pm1_t2"),
        "c4_2tier_t2": wavg("c4_2tier_t2"),
        "c4_cfg_mode": mode_c4,
        "c4_pout": wavg("c4_pout"),
        "c4_3tier_t2": wavg("c4_3tier_t2"),
        "c5_hybrid_t2": wavg("c5_hybrid_t2"),
        "c5_winners": winners,
        "c1_even_t3": wavg("c1_even_t3"),
        "c4_2tier_t3": wavg("c4_2tier_t3"),
        "t3_row_meta_bpw": wavg("t3_row_meta_bpw"),
        "absd_pct": [100.0 * b / tot_n for b in bins],
        # Weighted median/percentiles across tensors (for exact quantiles, we'll also report min-max or weighted avg)
        "p50": float(np.median([r.p50 for r in reps])),
        "p90": float(np.median([r.p90 for r in reps])),
        "p95": float(np.median([r.p95 for r in reps])),
        "p99": float(np.median([r.p99 for r in reps])),
        "p999": float(np.median([r.p999 for r in reps])),
    }


def main():
    # 0. Bit-Exact Roundtrip Verification
    print("=== 0. BIT-EXACT ROUNDTRIP VERIFICATION ===", flush=True)
    rng = np.random.default_rng(2026)
    rb = rng.integers(0, 65536, size=(256, 512), dtype=np.uint16)
    rv = rng.integers(0, 65536, size=(256, 512), dtype=np.uint16)
    rc_rand = lib.verify_roundtrip_tensor(rb.ctypes.data, rv.ctypes.data, 256, 512)
    assert rc_rand == 0, f"Random tensor roundtrip failed with code {rc_rand}"

    q_inst, _ = measure.load_model(REPO / "weights" / "qwen-instruct", set())
    q_huat, _ = measure.load_model(REPO / "weights" / "qwen-huatuo", set())
    tkey = "model.layers.0.mlp.gate_proj.weight"
    tb = read_tensor_u16(q_inst[tkey])
    tv = read_tensor_u16(q_huat[tkey])
    rc_real = lib.verify_roundtrip_tensor(tb.ctypes.data, tv.ctypes.data, tb.shape[0], tb.shape[1])
    assert rc_real == 0, f"Real tensor roundtrip failed with code {rc_real}"
    print(f"ASSERT PASS: T2 / T3 / C1 / C3 / C4 max_abs_uint16_diff == 0 on random [256,512] AND real {tkey} {tb.shape}!", flush=True)

    qwen_layers = [0, 4, 8, 12, 16, 20, 24, 27]
    llama_layers = [0, 4, 8, 12, 16, 20, 25, 31]

    main_pairs = [
        ("Qwen", "qwen-base", "qwen-instruct", qwen_layers),
        ("Qwen", "qwen-base", "qwen-orz", qwen_layers),
        ("Qwen", "qwen-instruct", "qwen-huatuo", qwen_layers),
        ("Qwen", "qwen-instruct", "qwen-openthinker", qwen_layers),
        ("Qwen", "qwen-instruct", "qwen-shisa", qwen_layers),
        ("Llama", "llama-base", "llama-instruct", llama_layers),
        ("Llama", "llama-base", "llama-guard", llama_layers),
        ("Llama", "llama-base", "llama-hermes", llama_layers),
        ("Llama", "llama-base", "llama-twin", llama_layers),
        ("Llama", "llama-instruct", "llama-openscholar", llama_layers),
    ]

    appendix_pairs = [
        ("Qwen", "qwen-base", "qwen-huatuo", qwen_layers),
        ("Qwen", "qwen-base", "qwen-openthinker", qwen_layers),
        ("Qwen", "qwen-base", "qwen-shisa", qwen_layers),
        ("Llama", "llama-base", "llama-openscholar", llama_layers),
    ]

    all_results = {"main": [], "appendix": []}

    for fam, base_m, var_m, lids in main_pairs:
        trecs, srecs = eval_pair(base_m, var_m, lids, include_special=True)
        agg = agg_reports([r for _, _, r in trecs])
        agg["family"] = fam
        agg["base"] = base_m
        agg["variant"] = var_m

        # Module breakdown
        attn_reps = [r for _, p, r in trecs if p.startswith("self_attn.")]
        mlp_reps = [r for _, p, r in trecs if p.startswith("mlp.")]
        agg["attn"] = agg_reports(attn_reps)
        agg["mlp"] = agg_reports(mlp_reps)

        # Layer depth breakdown (shallow=first 2, mid=middle 4, deep=last 2)
        s_lids = set(lids[:2])
        m_lids = set(lids[2:6])
        d_lids = set(lids[6:])
        agg["depth_shallow"] = agg_reports([r for l, _, r in trecs if l in s_lids])
        agg["depth_mid"] = agg_reports([r for l, _, r in trecs if l in m_lids])
        agg["depth_deep"] = agg_reports([r for l, _, r in trecs if l in d_lids])

        agg["special"] = {}
        for sk, sr in srecs.items():
            agg["special"][sk] = agg_reports([sr])
        all_results["main"].append(agg)
        print(f"Done main: {base_m} -> {var_m} | B1={agg['b1_zipserv']:.2f}, rANS={agg['b2_rans_t2']:.2f}, C1e={agg['c1_even_t2']:.2f}, C3={agg['c3_zerobit_t2']:.2f}, C4={agg['c4_2tier_t2']:.2f}, C5={agg['c5_hybrid_t2']:.2f}", flush=True)

    for fam, base_m, var_m, lids in appendix_pairs:
        trecs, _ = eval_pair(base_m, var_m, lids, include_special=False)
        agg = agg_reports([r for _, _, r in trecs])
        agg["family"] = fam
        agg["base"] = base_m
        agg["variant"] = var_m
        all_results["appendix"].append(agg)
        print(f"Done appendix: {base_m} -> {var_m} | rANS={agg['b2_rans_t2']:.2f}, C5={agg['c5_hybrid_t2']:.2f}", flush=True)

    out_json = SCRATCH / "spec_results.json"
    out_json.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved raw results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
