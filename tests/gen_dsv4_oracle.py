#!/usr/bin/env python3
"""
Synthetic DeepSeek-V4-Flash-0731 safetensors checkpoint + pure-Python/NumPy FP32 reference oracle.

Generates a tiny (~2 MB) checkpoint using the EXACT safetensors tensor names, shapes, and native
dtypes of `deepseek-ai/DeepSeek-V4-Flash-0731`:
  - F8_E4M3 + F8_E8M0 (128x128 blocks) for dense projections, shared experts, indexer.wq_b
  - MXFP4 (I8 packed E2M1 + F8_E8M0 per-32 K) for routed MoE experts
  - BF16 for embed, head, norms, gate, compressor, indexer.weights_proj
  - F32 for mHC (hc_*), compressor.ape, gate.bias, attn_sink
  - I64 for tid2eid (leading num_hash_layers)

Computes exact reference logits for prefill (crossing sliding_window and compress_ratio=4)
plus 3 incremental decode steps, writing `oracle_expected.json` for `tests/test_deepseek_v4`.
Zero GPU / TileLang / PyTorch required (pure NumPy + stdlib).
"""
import argparse
import json
import math
import os
import struct
import numpy as np


E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + bias) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(b: np.ndarray) -> np.ndarray:
    u = b.astype(np.uint32) << np.uint32(16)
    return u.view(np.float32)


def round_bf16(x: np.ndarray) -> np.ndarray:
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def e8m0_to_f32(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.uint8)
    out = np.empty_like(s, dtype=np.float32)
    zero = (s == 0)
    out[zero] = np.ldexp(np.float32(1.0), -127)
    nz = ~zero
    out[nz] = (s[nz].astype(np.uint32) << np.uint32(23)).view(np.float32)
    return out


def build_fp8_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = (b >> 7) & 1
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0xF and man == 0x7:
            lut[b] = np.nan
        elif exp == 0:
            v = math.ldexp(man / 8.0, -6)
            lut[b] = -v if sign else v
        else:
            v = math.ldexp(1.0 + man / 8.0, exp - 7)
            lut[b] = -v if sign else v
    return lut


FP8_E4M3_LUT = build_fp8_e4m3_lut()


def make_fp8_block_weight(rng: np.random.Generator, rows: int, cols: int, bm: int = 128, bk: int = 128):
    # Pick random valid non-NaN FP8 bytes (small exponent range for stable magnitudes)
    valid_bytes = np.array([b for b in range(256) if not np.isnan(FP8_E4M3_LUT[b]) and abs(FP8_E4M3_LUT[b]) <= 4.0], dtype=np.uint8)
    w_u8 = rng.choice(valid_bytes, size=(rows, cols))
    sm = (rows + bm - 1) // bm
    sk = (cols + bk - 1) // bk
    # E8M0 scales around 2^-6 .. 2^-4 (exponent bytes 121..123)
    sc_u8 = rng.integers(121, 124, size=(sm, sk), dtype=np.uint8)
    # Reconstruct exact FP32 matrix
    w_f32 = FP8_E4M3_LUT[w_u8]
    sc_f32 = e8m0_to_f32(sc_u8)
    full = np.empty((rows, cols), dtype=np.float32)
    for r0 in range(0, rows, bm):
        r1 = min(rows, r0 + bm)
        for c0 in range(0, cols, bk):
            c1 = min(cols, c0 + bk)
            full[r0:r1, c0:c1] = w_f32[r0:r1, c0:c1] * sc_f32[r0 // bm, c0 // bk]
    return w_u8, sc_u8, full


def make_mxfp4_weight(rng: np.random.Generator, rows: int, cols: int, blk: int = 32):
    assert cols % blk == 0
    lo = rng.integers(0, 16, size=(rows, cols // 2), dtype=np.uint8)
    hi = rng.integers(0, 16, size=(rows, cols // 2), dtype=np.uint8)
    packed_i8 = ((hi << 4) | lo).astype(np.uint8).view(np.int8)
    sc_u8 = rng.integers(120, 123, size=(rows, cols // blk), dtype=np.uint8)
    # Reconstruct exact FP32 matrix
    w_even = E2M1_LUT[lo]
    w_odd = E2M1_LUT[hi]
    w_f32 = np.empty((rows, cols), dtype=np.float32)
    w_f32[:, 0::2] = w_even
    w_f32[:, 1::2] = w_odd
    sc_f32 = e8m0_to_f32(sc_u8)
    w_f32 = (w_f32.reshape(rows, cols // blk, blk) * sc_f32[:, :, None]).reshape(rows, cols)
    return packed_i8, sc_u8, w_f32


def write_safetensors(path: str, tensors: dict):
    """Write safetensors supporting F32, BF16, F8_E4M3, F8_E8M0, I8, I64."""
    header = {}
    chunks = []
    offset = 0
    for name, (dtype_str, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def hadamard_1d(x: np.ndarray) -> np.ndarray:
    y = x.astype(np.float32).copy()
    d = y.shape[-1]
    h = 1
    while h < d:
        y = y.reshape(-1, 2, h)
        u = y[:, 0, :].copy()
        v = y[:, 1, :].copy()
        y[:, 0, :] = u + v
        y[:, 1, :] = u - v
        y = y.reshape(d)
        h <<= 1
    return y / math.sqrt(d)


def rmsnorm(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    inv = 1.0 / math.sqrt(float(np.mean(x64 * x64)) + eps)
    y = (x64 * inv).astype(np.float32)
    return y * w if w is not None else y


def precompute_rope(dim: int, max_seq: int, orig_seq: int, base: float, factor: float, beta_fast: float, beta_slow: float):
    half = dim // 2
    freqs = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    if orig_seq > 0:
        def corr(n_rot):
            return dim * math.log(orig_seq / (n_rot * 2.0 * math.pi)) / (2.0 * math.log(base))
        low = max(0, math.floor(corr(beta_fast)))
        high = min(half - 1, math.ceil(corr(beta_slow)))
        fmin = float(low)
        fmax = float(high) + (0.001 if low == high else 0.0)
        ramp = np.clip((np.arange(half, dtype=np.float64) - fmin) / (fmax - fmin), 0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    t = np.arange(max_seq, dtype=np.float64)
    ang = np.outer(t, freqs)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def apply_rope(vec: np.ndarray, cos_t: np.ndarray, sin_t: np.ndarray, inverse: bool = False) -> np.ndarray:
    out = vec.copy()
    a = out[0::2].copy()
    b = out[1::2].copy()
    s = -sin_t if inverse else sin_t
    out[0::2] = a * cos_t - b * s
    out[1::2] = a * s + b * cos_t
    return out


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc, iters, eps):
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    pre = sig(mixes[:hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2.0 * sig(mixes[hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (mixes[2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).reshape(hc, hc).astype(np.float32)
    comb = comb - comb.max(axis=1, keepdims=True)
    comb = np.exp(comb)
    comb = comb / comb.sum(axis=1, keepdims=True) + eps
    comb = comb / (comb.sum(axis=0, keepdims=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(axis=1, keepdims=True) + eps)
        comb = comb / (comb.sum(axis=0, keepdims=True) + eps)
    return pre.astype(np.float32), post.astype(np.float32), comb.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    cfg = {
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "vocab_size": 64,
        "hidden_size": 256,
        "num_hidden_layers": 4,
        "num_hash_layers": 1,
        "num_nextn_predict_layers": 0,
        "max_position_embeddings": 256,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 128,
        "o_lora_rank": 64,
        "o_groups": 2,
        "sliding_window": 8,
        "compress_ratios": [0, 4, 4, 0],
        "rope_theta": 10000.0,
        "compress_rope_theta": 160000.0,
        "rope_scaling": {
            "type": "yarn",
            "factor": 16.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 64,
        },
        "index_n_heads": 4,
        "index_head_dim": 64,
        "index_topk": 4,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "expert_dtype": "fp4",
        "quantization_config": {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [128, 128],
        },
        "dspark_block_size": 0,
    }

    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    V = cfg["vocab_size"]
    D = cfg["hidden_size"]
    L = cfg["num_hidden_layers"]
    H = cfg["num_attention_heads"]
    HD = cfg["head_dim"]
    RD = cfg["qk_rope_head_dim"]
    QL = cfg["q_lora_rank"]
    OL = cfg["o_lora_rank"]
    OG = cfg["o_groups"]
    E = cfg["n_routed_experts"]
    TOPK = cfg["num_experts_per_tok"]
    I = cfg["moe_intermediate_size"]
    HC = cfg["hc_mult"]
    MIX = (2 + HC) * HC
    WIN = cfg["sliding_window"]

    tensors = {}
    ref = {"layers": []}

    def add_bf16(name, shape, scale=0.05):
        arr = (rng.standard_normal(shape).astype(np.float32) * scale)
        u16 = f32_to_bf16_u16(arr)
        tensors[name] = ("BF16", u16)
        return bf16_u16_to_f32(u16)

    def add_norm(name, dim):
        arr = (1.0 + rng.standard_normal(dim).astype(np.float32) * 0.05)
        u16 = f32_to_bf16_u16(arr)
        tensors[name] = ("BF16", u16)
        return bf16_u16_to_f32(u16)

    def add_f32(name, shape, scale=0.05):
        arr = (rng.standard_normal(shape).astype(np.float32) * scale)
        tensors[name] = ("F32", arr)
        return arr

    def add_fp8(prefix, rows, cols):
        w_u8, sc_u8, w_f32 = make_fp8_block_weight(rng, rows, cols)
        tensors[prefix + ".weight"] = ("F8_E4M3", w_u8)
        tensors[prefix + ".scale"] = ("F8_E8M0", sc_u8)
        return w_f32

    def add_mxfp4(prefix, rows, cols):
        w_i8, sc_u8, w_f32 = make_mxfp4_weight(rng, rows, cols)
        tensors[prefix + ".weight"] = ("I8", w_i8)
        tensors[prefix + ".scale"] = ("F8_E8M0", sc_u8)
        return w_f32

    ref["embed"] = add_bf16("embed.weight", (V, D), 0.1)
    ref["head"] = add_bf16("head.weight", (V, D), 0.1)
    ref["norm"] = add_norm("norm.weight", D)
    ref["hc_head_fn"] = add_f32("hc_head_fn", (HC, HC * D), 0.02)
    ref["hc_head_base"] = add_f32("hc_head_base", (HC,), 0.1)
    ref["hc_head_scale"] = add_f32("hc_head_scale", (1,), 0.1)

    for il in range(L):
        p = f"layers.{il}."
        ratio = cfg["compress_ratios"][il]
        is_hash = il < cfg["num_hash_layers"]
        ld = {"ratio": ratio, "is_hash": is_hash}
        ld["hc_attn_fn"] = add_f32(p + "hc_attn_fn", (MIX, HC * D), 0.02)
        ld["hc_attn_base"] = add_f32(p + "hc_attn_base", (MIX,), 0.1)
        ld["hc_attn_scale"] = add_f32(p + "hc_attn_scale", (3,), 0.1)
        ld["hc_ffn_fn"] = add_f32(p + "hc_ffn_fn", (MIX, HC * D), 0.02)
        ld["hc_ffn_base"] = add_f32(p + "hc_ffn_base", (MIX,), 0.1)
        ld["hc_ffn_scale"] = add_f32(p + "hc_ffn_scale", (3,), 0.1)
        ld["attn_norm"] = add_norm(p + "attn_norm.weight", D)
        ld["ffn_norm"] = add_norm(p + "ffn_norm.weight", D)
        ld["q_norm"] = add_norm(p + "attn.q_norm.weight", QL)
        ld["kv_norm"] = add_norm(p + "attn.kv_norm.weight", HD)
        ld["attn_sink"] = add_f32(p + "attn.attn_sink", (H,), 0.2)
        ld["wq_a"] = add_fp8(p + "attn.wq_a", QL, D)
        ld["wq_b"] = add_fp8(p + "attn.wq_b", H * HD, QL)
        ld["wkv"] = add_fp8(p + "attn.wkv", HD, D)
        ld["wo_a"] = add_fp8(p + "attn.wo_a", OG * OL, (H // OG) * HD)
        ld["wo_b"] = add_fp8(p + "attn.wo_b", D, OG * OL)

        if ratio > 0:
            coff = 2 if ratio == 4 else 1
            ld["comp_wkv"] = add_bf16(p + "attn.compressor.wkv.weight", (coff * HD, D), 0.05)
            ld["comp_wgate"] = add_bf16(p + "attn.compressor.wgate.weight", (coff * HD, D), 0.05)
            ld["comp_ape"] = add_f32(p + "attn.compressor.ape", (ratio, coff * HD), 0.05)
            ld["comp_norm"] = add_norm(p + "attn.compressor.norm.weight", HD)
            if ratio == 4:
                IH = cfg["index_n_heads"]
                ID = cfg["index_head_dim"]
                ld["idx_wq_b"] = add_fp8(p + "attn.indexer.wq_b", IH * ID, QL)
                ld["idx_wproj"] = add_bf16(p + "attn.indexer.weights_proj.weight", (IH, D), 0.05)
                ld["idx_comp_wkv"] = add_bf16(p + "attn.indexer.compressor.wkv.weight", (2 * ID, D), 0.05)
                ld["idx_comp_wgate"] = add_bf16(p + "attn.indexer.compressor.wgate.weight", (2 * ID, D), 0.05)
                ld["idx_comp_ape"] = add_f32(p + "attn.indexer.compressor.ape", (ratio, 2 * ID), 0.05)
                ld["idx_comp_norm"] = add_norm(p + "attn.indexer.compressor.norm.weight", ID)

        ld["gate_w"] = add_bf16(p + "ffn.gate.weight", (E, D), 0.05)
        if is_hash:
            tid2eid = np.stack([rng.permutation(E)[:TOPK] for _ in range(V)], axis=0).astype(np.int64)
            tensors[p + "ffn.gate.tid2eid"] = ("I64", tid2eid)
            ld["tid2eid"] = tid2eid
        else:
            ld["gate_bias"] = add_f32(p + "ffn.gate.bias", (E,), 0.05)

        ld["sh_w1"] = add_fp8(p + "ffn.shared_experts.w1", I, D)
        ld["sh_w2"] = add_fp8(p + "ffn.shared_experts.w2", D, I)
        ld["sh_w3"] = add_fp8(p + "ffn.shared_experts.w3", I, D)

        ld["experts"] = []
        for e in range(E):
            ep = p + f"ffn.experts.{e}."
            ld["experts"].append({
                "w1": add_mxfp4(ep + "w1", I, D),
                "w2": add_mxfp4(ep + "w2", D, I),
                "w3": add_mxfp4(ep + "w3", I, D),
            })
        ref["layers"].append(ld)

    write_safetensors(os.path.join(args.out_dir, "model.safetensors"), tensors)

    # Independent reference forward pass (apply_qat_kv=False, simulate_act_fp8=False for exact FP32 math check)
    max_seq = 64
    rc_win = precompute_rope(RD, max_seq, 0, cfg["rope_theta"], cfg["rope_scaling"]["factor"], 32.0, 1.0)
    rc_cmp = precompute_rope(RD, max_seq, cfg["rope_scaling"]["original_max_position_embeddings"],
                             cfg["compress_rope_theta"], cfg["rope_scaling"]["factor"], 32.0, 1.0)

    kv_caches = []
    comp_states = []
    idx_kv_caches = []
    idx_comp_states = []
    for il in range(L):
        ratio = cfg["compress_ratios"][il]
        kv_caches.append(np.zeros((WIN + (max_seq // ratio if ratio else 0), HD), dtype=np.float32))
        if ratio > 0:
            coff = 2 if ratio == 4 else 1
            comp_states.append([
                np.zeros((coff * ratio, coff * HD), dtype=np.float32),
                np.full((coff * ratio, coff * HD), -np.inf, dtype=np.float32),
            ])
        else:
            comp_states.append(None)
        if ratio == 4:
            ID = cfg["index_head_dim"]
            idx_kv_caches.append(np.zeros((max_seq // 4, ID), dtype=np.float32))
            idx_comp_states.append([
                np.zeros((8, 2 * ID), dtype=np.float32),
                np.full((8, 2 * ID), -np.inf, dtype=np.float32),
            ])
        else:
            idx_kv_caches.append(None)
            idx_comp_states.append(None)

    def step_comp(x, pos, ratio, hd, wkv, wgate, ape, norm_w, state, cache, rope_pair, rotate):
        coff = 2 if ratio == 4 else 1
        kv = wkv @ x
        sc = (wgate @ x) + ape[pos % ratio]
        dst = (ratio if coff == 2 else 0) + (pos % ratio)
        state[0][dst] = kv
        state[1][dst] = sc
        if (pos + 1) % ratio != 0:
            return
        if coff == 2:
            ks = np.concatenate([state[0][:ratio, :hd], state[0][ratio:, hd:]], axis=0)
            ss = np.concatenate([state[1][:ratio, :hd], state[1][ratio:, hd:]], axis=0)
        else:
            ks, ss = state[0], state[1]
        sm = ss.max(axis=0, keepdims=True)
        w = np.where(np.isfinite(ss), np.exp(ss - sm), 0.0)
        pooled = (ks * (w / w.sum(axis=0, keepdims=True))).sum(axis=0).astype(np.float32)
        if coff == 2:
            state[0][:ratio] = state[0][ratio:]
            state[1][:ratio] = state[1][ratio:]
        pooled = round_bf16(rmsnorm(round_bf16(pooled), norm_w, cfg["rms_norm_eps"]))
        rp = pos + 1 - ratio
        pooled[-RD:] = apply_rope(pooled[-RD:], rope_pair[0][rp], rope_pair[1][rp], False)
        if rotate:
            pooled = hadamard_1d(pooled)
        cache[pos // ratio] = round_bf16(pooled)

    def run_token(tid: int, pos: int):
        h = np.repeat(ref["embed"][tid][None, :], HC, axis=0).astype(np.float32)
        for il, ld in enumerate(ref["layers"]):
            ratio = ld["ratio"]
            rp = rc_cmp if ratio > 0 else rc_win

            # Attn HC pre
            res = h.copy()
            flat = h.reshape(-1).astype(np.float64)
            rsq = 1.0 / math.sqrt(float(np.mean(flat * flat)) + cfg["rms_norm_eps"])
            mix = (ld["hc_attn_fn"] @ flat.astype(np.float32)) * rsq
            pre, post, comb = hc_split_sinkhorn(mix, ld["hc_attn_scale"], ld["hc_attn_base"], HC, 20, cfg["hc_eps"])
            x = round_bf16((pre[:, None] * h).sum(axis=0))
            xn = round_bf16(rmsnorm(x, ld["attn_norm"], cfg["rms_norm_eps"]))

            qr = round_bf16(rmsnorm(ld["wq_a"] @ xn, ld["q_norm"], cfg["rms_norm_eps"]))
            q = (ld["wq_b"] @ qr).reshape(H, HD)
            for hh in range(H):
                q[hh] = rmsnorm(q[hh], None, cfg["rms_norm_eps"])
                q[hh, -RD:] = apply_rope(q[hh, -RD:], rp[0][pos], rp[1][pos], False)
                q[hh] = round_bf16(q[hh])

            kv = rmsnorm(ld["wkv"] @ xn, ld["kv_norm"], cfg["rms_norm_eps"])
            kv[-RD:] = apply_rope(kv[-RD:], rp[0][pos], rp[1][pos], False)
            kv_caches[il][pos % WIN] = round_bf16(kv)

            if pos >= WIN - 1:
                sp = pos % WIN
                idxs = list(range(sp + 1, WIN)) + list(range(0, sp + 1))
            else:
                idxs = list(range(0, pos + 1))

            if ratio > 0:
                step_comp(xn, pos, ratio, HD, ld["comp_wkv"], ld["comp_wgate"], ld["comp_ape"],
                          ld["comp_norm"], comp_states[il], kv_caches[il][WIN:], rp, False)
                if ratio == 4:
                    IH, ID = cfg["index_n_heads"], cfg["index_head_dim"]
                    iq = (ld["idx_wq_b"] @ qr).reshape(IH, ID)
                    for hh in range(IH):
                        iq[hh, -RD:] = apply_rope(iq[hh, -RD:], rp[0][pos], rp[1][pos], False)
                        iq[hh] = hadamard_1d(iq[hh])
                    step_comp(xn, pos, 4, ID, ld["idx_comp_wkv"], ld["idx_comp_wgate"], ld["idx_comp_ape"],
                              ld["idx_comp_norm"], idx_comp_states[il], idx_kv_caches[il], rp, True)
                    nc = (pos + 1) // 4
                    if nc > 0:
                        iw = (ld["idx_wproj"] @ xn) * ((ID ** -0.5) * (IH ** -0.5))
                        sc_mat = np.maximum(0.0, np.einsum("hd,td->ht", iq, idx_kv_caches[il][:nc]))
                        tot = (sc_mat * iw[:, None]).sum(axis=0)
                        k = min(cfg["index_topk"], nc)
                        top = sorted(range(nc), key=lambda t: (-float(tot[t]), t))[:k]
                        idxs.extend([WIN + t for t in top])
                else:
                    idxs.extend([WIN + c for c in range((pos + 1) // ratio)])

            kmat = kv_caches[il][idxs]
            ao = np.zeros((H, HD), dtype=np.float32)
            for hh in range(H):
                sc = (kmat @ q[hh]) * (HD ** -0.5)
                sm = float(sc.max())
                ex = np.exp(sc - sm)
                denom = float(ex.sum()) + math.exp(float(ld["attn_sink"][hh]) - sm)
                oh = (ex[:, None] * kmat).sum(axis=0) / denom
                oh[-RD:] = apply_rope(oh[-RD:], rp[0][pos], rp[1][pos], True)
                ao[hh] = round_bf16(oh)

            om = np.zeros((OG, OL), dtype=np.float32)
            woa = ld["wo_a"].reshape(OG, OL, -1)
            aog = ao.reshape(OG, -1)
            for g in range(OG):
                om[g] = round_bf16(woa[g] @ aog[g])
            so = round_bf16(ld["wo_b"] @ om.reshape(-1))
            h = round_bf16(post[:, None] * so[None, :] + np.einsum("ij,id->jd", comb, res))

            # MoE HC pre
            res = h.copy()
            flat = h.reshape(-1).astype(np.float64)
            rsq = 1.0 / math.sqrt(float(np.mean(flat * flat)) + cfg["rms_norm_eps"])
            mix = (ld["hc_ffn_fn"] @ flat.astype(np.float32)) * rsq
            pre, post, comb = hc_split_sinkhorn(mix, ld["hc_ffn_scale"], ld["hc_ffn_base"], HC, 20, cfg["hc_eps"])
            x = round_bf16((pre[:, None] * h).sum(axis=0))
            xn = round_bf16(rmsnorm(x, ld["ffn_norm"], cfg["rms_norm_eps"]))

            raw_s = ld["gate_w"] @ xn
            scores = np.sqrt(np.where(raw_s > 20.0, raw_s, np.log1p(np.exp(raw_s)))).astype(np.float32)
            if ld["is_hash"]:
                eids = ld["tid2eid"][tid].tolist()
            else:
                biased = scores + ld["gate_bias"]
                eids = sorted(range(E), key=lambda e: (-float(biased[e]), e))[:TOPK]
            wts = np.array([scores[e] for e in eids], dtype=np.float32)
            wts = (wts / wts.sum()) * cfg["routed_scaling_factor"]

            def run_ex(w1, w2, w3, w):
                g = np.minimum(w1 @ xn, cfg["swiglu_limit"])
                u = np.clip(w3 @ xn, -cfg["swiglu_limit"], cfg["swiglu_limit"])
                act = round_bf16((g / (1.0 + np.exp(-g))) * u * w)
                return (w2 @ act).astype(np.float32)

            y = np.zeros(D, dtype=np.float32)
            for e, w in zip(eids, wts):
                ex = ld["experts"][e]
                y += run_ex(ex["w1"], ex["w2"], ex["w3"], float(w))
            y += run_ex(ld["sh_w1"], ld["sh_w2"], ld["sh_w3"], 1.0)
            so = round_bf16(y)
            h = round_bf16(post[:, None] * so[None, :] + np.einsum("ij,id->jd", comb, res))

        flat = h.reshape(-1).astype(np.float64)
        rsq = 1.0 / math.sqrt(float(np.mean(flat * flat)) + cfg["rms_norm_eps"])
        mix = (ref["hc_head_fn"] @ flat.astype(np.float32)) * rsq
        p = 1.0 / (1.0 + np.exp(-(mix * ref["hc_head_scale"][0] + ref["hc_head_base"]))) + cfg["hc_eps"]
        hf = round_bf16((p[:, None] * h).sum(axis=0))
        hf = round_bf16(rmsnorm(hf, ref["norm"], cfg["rms_norm_eps"]))
        return (ref["head"] @ hf).astype(np.float32)

    prompt = [3, 17, 5, 42, 11, 29, 8, 61, 14, 2]  # len=10 (> sliding_window=8, > 2*ratio=8)
    logits = None
    for pos, tid in enumerate(prompt):
        logits = run_token(tid, pos)
    steps = [{"pos": len(prompt) - 1, "token": prompt[-1], "argmax": int(np.argmax(logits)), "logits": logits.tolist()}]
    cur = int(np.argmax(logits))
    for s in range(3):
        pos = len(prompt) + s
        logits = run_token(cur, pos)
        nxt = int(np.argmax(logits))
        steps.append({"pos": pos, "token": cur, "argmax": nxt, "logits": logits.tolist()})
        cur = nxt

    with open(os.path.join(args.out_dir, "oracle_expected.json"), "w") as f:
        json.dump({"prompt": prompt, "steps": steps}, f, indent=2)
    print(f"Generated DeepSeek-V4 synthetic oracle at {args.out_dir} ({len(tensors)} tensors, {len(steps)} eval steps)")


if __name__ == "__main__":
    main()
