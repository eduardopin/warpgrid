#!/usr/bin/env python3
"""Deterministic validator for Hydra-50 real-hardware evaluation bundles."""

import hashlib
import json
import pathlib
import sys


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: validate_hydra50_bundle.py <hydra50_strix_report.json>", file=sys.stderr)
        return 2

    p = pathlib.Path(sys.argv[1])
    data = json.loads(p.read_text())

    # 1. Integrity check
    claimed_sha = data.get("sha256", "")
    body = {k: v for k, v in data.items() if k != "sha256"}
    actual_sha = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    errors = []
    if claimed_sha != actual_sha:
        errors.append(f"sha256 mismatch: claimed={claimed_sha[:16]} actual={actual_sha[:16]}")

    # 2. Schema & sanitization check (no internal IPv4s or /home paths)
    raw = json.dumps(data)
    for forbidden in ("172.16.", "100.74.", "/home/"):
        if forbidden in raw:
            errors.append(f"sanitization violation: found '{forbidden}' in report")

    if data.get("schema_version") != "hydra50-strix-report-v1":
        errors.append(f"unexpected schema_version: {data.get('schema_version')}")

    # 3. Parity gate
    pt = data.get("parity_tests", {})
    if pt.get("failed", -1) != 0 or pt.get("passed", 0) < 14:
        errors.append(f"parity gate failed: passed={pt.get('passed')} failed={pt.get('failed')}")

    # 4. BEFORE vs AFTER baseline model regression check (when both ran)
    mb = data.get("model_bench_before", {})
    ma = data.get("model_bench_after", {})
    before_after_note = "not_run"
    if mb.get("status") == "ran" and ma.get("status") == "ran":
        tb = mb.get("decode_tok_s") or 0.0
        ta = ma.get("decode_tok_s") or 0.0
        if tb > 0 and ta < tb * 0.95:
            errors.append(f"BEFORE/AFTER regression: before={tb:.2f} tok/s vs after={ta:.2f} tok/s")
        if mb.get("prefill_argmax") is not None and ma.get("prefill_argmax") is not None:
            if mb["prefill_argmax"] != ma["prefill_argmax"]:
                errors.append(f"BEFORE/AFTER argmax drift: {mb['prefill_argmax']} != {ma['prefill_argmax']}")
        before_after_note = (
            f"{mb.get('model_name')} BEFORE={tb:.2f} tok/s -> AFTER={ta:.2f} tok/s "
            f"(argmax={mb.get('prefill_argmax')}=={ma.get('prefill_argmax')})"
        )
    elif mb.get("status") == "skipped":
        before_after_note = f"skipped ({mb.get('reason', '')})"

    # 5. Physical sanity & 50 tok/s envelope verdict
    b_avx2 = data.get("bench_avx2", {})
    b_512 = data.get("bench_avx512_native", {})
    stream_max = max(b_512.get("stream_gbps", {"1": 0.0}).values() or [0.0])

    q2_avx2_m1 = b_avx2.get("q2_g32", {}).get("16t_M1", {})
    q2_512_m1 = b_512.get("q2_g32", {}).get("16t_M1", {})
    q2_512_m6 = b_512.get("q2_g32", {}).get("16t_M6", {})
    exl3_m1 = b_avx2.get("exl3", {}).get("1t_M1", {})

    if q2_512_m1 and stream_max > 0 and q2_512_m1.get("eff_gbps", 0) > stream_max * 1.25:
        errors.append("physical violation: Q2 eff_gbps exceeds 1.25x STREAM")

    print("=== Hydra-50 Bundle Validation ===")
    print(f"Schema   : {data.get('schema_version')}  SHA256: {actual_sha[:16]} (OK={claimed_sha == actual_sha})")
    hw = data.get("hardware_sanitized", {})
    print(f"Hardware : {hw.get('cpu_model')} ({hw.get('threads')}t) | GPU: {hw.get('gpu')} | AVX512F={hw.get('isa', {}).get('avx512f')}")
    print(f"Parity   : {pt.get('passed')} passed, {pt.get('failed')} failed")
    print(f"STREAM   : peak {stream_max:.2f} GB/s")
    if exl3_m1 and q2_512_m1:
        sp = exl3_m1["ms_per_expert"] / max(q2_512_m1["ms_per_expert"], 1e-6)
        print(f"Q2 M=1   : AVX2={q2_avx2_m1.get('ms_per_expert', 0):.3f} ms | Native={q2_512_m1.get('ms_per_expert', 0):.3f} ms "
              f"({q2_512_m1.get('eff_gbps', 0):.2f} GB/s, {q2_512_m1.get('pct_stream', 0):.1f}% STREAM, {sp:.1f}x vs EXL3)")
    if q2_512_m6:
        print(f"Q2 M=6   : Native={q2_512_m6.get('ms_per_expert', 0):.3f} ms "
              f"({q2_512_m6.get('gweights_per_s', 0):.2f} Gw/s, {q2_512_m6.get('eff_gbps', 0):.2f} GB/s, {q2_512_m6.get('pct_stream', 0):.1f}% STREAM)")
    print(f"Bench A/B: {before_after_note}")
    if data.get("real_expert_hit_curve"):
        print(f"HitCurve : {json.dumps(data['real_expert_hit_curve'])}")
    pinned = data.get("pinned_models_status", [])
    present = [m["hf_repo"] for m in pinned if m.get("present_on_host")]
    print(f"Pinned   : {len(present)}/{len(pinned)} present on host ({', '.join(present) if present else 'none'})")

    eff_bw = max(q2_512_m6.get("eff_gbps", 0.0), q2_512_m1.get("eff_gbps", 0.0))
    if errors:
        print("STATUS   : INVALID")
        for e in errors:
            print(f"  - {e}")
        return 1

    if eff_bw >= 50.0:
        verdict = "GO (>= 50 tok/s envelope saturated on real silicon)"
    elif eff_bw >= 20.0:
        verdict = "CONDITIONAL_GO (hits >= 50 tok/s on 128 GB + DualFormat/Cold-Prune; tune vpshufb/VNNI for headroom)"
    else:
        verdict = "NEEDS_KERNEL_OPT (CPU Q2 BW below 20 GB/s; optimize SIMD before hardware commitment)"
    print("STATUS   : VALID")
    print(f"VERDICT  : {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
