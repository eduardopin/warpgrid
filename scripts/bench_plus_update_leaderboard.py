#!/usr/bin/env python3
"""
Aggregates verified Bench++ v4 score JSON files in `bench_scores/` and renders
`docs/BENCH_PLUS_LEADERBOARD.md` sorted by Overall Score (0–1000) with full hardware specs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (s or "unknown").lower()).strip("-")[:48] or "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-env", default="", help="Environment variable holding client_payload JSON")
    ap.add_argument("--scores-dir", default="bench_scores")
    ap.add_argument("--out-md", default="docs/BENCH_PLUS_LEADERBOARD.md")
    args = ap.parse_args()

    scores_dir = Path(args.scores_dir)
    scores_dir.mkdir(parents=True, exist_ok=True)

    if args.from_env and os.environ.get(args.from_env):
        raw = os.environ[args.from_env]
        payload = json.loads(raw)
        score = payload.get("score") or payload
        if isinstance(score, dict) and "overall_score" in score:
            hs = score.get("hardware_summary") or {}
            ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            h8 = hashlib.sha256(json.dumps(score, sort_keys=True).encode()).hexdigest()[:8]
            fname = f"{ts}_{_slug(hs.get('os'))}_{_slug(hs.get('gpu_vendor'))}_{_slug(hs.get('gpu_name'))}_{h8}.json"
            record = {
                "score": score,
                "drive_url": payload.get("drive_url", ""),
                "meta_url": payload.get("meta_url", ""),
                "issue_url": payload.get("issue_url", ""),
                "sha256": payload.get("sha256", ""),
            }
            (scores_dir / fname).write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    entries: list[dict[str, Any]] = []
    for p in sorted(scores_dir.glob("*.json")):
        try:
            entries.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue

    entries.sort(key=lambda e: float((e.get("score") or {}).get("overall_score") or 0.0), reverse=True)

    lines = [
        "# Bench++ v4 — Community Hardware Leaderboard (WarpGrid + MAKO)",
        "",
        f"_Atualizado automaticamente em `{dt.datetime.now(dt.timezone.utc).isoformat()}` · Total de submissões verificadas: **{len(entries)}**_",
        "",
        "| # | Score | Grade | OS | Vendor | GPU & VRAM | CPU & RAM | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Fidelity | Tool Call | Unlock | Evidências |",
        "|---:|---:|:---:|---|---|---|---|---:|---:|---:|:---:|:---:|:---:|---|",
    ]
    for idx, e in enumerate(entries, start=1):
        sc = e.get("score") or {}
        hs = sc.get("hardware_summary") or {}
        m = sc.get("metrics") or {}
        links = []
        if e.get("drive_url"):
            links.append(f"[Drive]({e['drive_url']})")
        if e.get("issue_url"):
            links.append(f"[Issue]({e['issue_url']})")
        gpu_txt = f"{hs.get('gpu_name', 'CPU')} ({hs.get('gpu_vram_mib', 0)} MiB, {hs.get('gpu_driver', 'n/a')})"
        cpu_txt = f"{hs.get('cpu_model', 'n/a')} ({hs.get('cpu_cores', 0)}C/{hs.get('cpu_threads', 0)}T, {hs.get('ram_total_gb', 0)} GiB)"
        fid = f"{m.get('fidelity_pass', 0)}/{m.get('fidelity_total', 0)}"
        tc = "PASS" if m.get("tool_calling_ok") else "N/A"
        unlk = "ON" if m.get("unlock_applied") else "OFF"
        lines.append(
            f"| {idx} | **{sc.get('overall_score', 0):.1f}** | **{sc.get('grade', 'D')}** | "
            f"`{hs.get('os', 'n/a')}` | `{hs.get('gpu_vendor', 'cpu')}` | {gpu_txt} | {cpu_txt} | "
            f"{m.get('eff_decode_tps', 0)} | {m.get('eff_prefill_tps', 0)} | {m.get('ttft_ms_mean', 0)} | "
            f"{fid} | {tc} | {unlk} | {' · '.join(links) or 'n/a'} |"
        )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
