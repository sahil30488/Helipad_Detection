#!/usr/bin/env python3
"""Compare detection_log CSVs between a baseline exp dir and a candidate exp dir."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def load_by_video(root: Path) -> dict:
    out = {}
    for p in sorted(root.glob("**/detection_log_*.csv")):
        rows = list(csv.DictReader(p.open()))
        if not rows:
            continue
        out[rows[0]["video"]] = rows
    return out


def published_seq(rows):
    seq = []
    for r in rows:
        if not seq or seq[-1] != r["state"]:
            seq.append(r["state"])
    return seq


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    base = load_by_video(Path(args.baseline))
    cand = load_by_video(Path(args.candidate))
    common = sorted(set(base) & set(cand))

    total = state_diff = cand_diff = pad_diff = heli_diff = 0
    labelled_same = 0
    labelled_total = 0
    per = []
    for video in common:
        a, b = base[video], cand[video]
        n = min(len(a), len(b))
        total += n
        sd = cd = pd = hd = 0
        for i in range(n):
            ra, rb = a[i], b[i]
            if ra.get("state") != rb.get("state"):
                sd += 1
            if ra.get("candidate_state") != rb.get("candidate_state"):
                cd += 1
            if (ra.get("helipad_bbox") or "") != (rb.get("helipad_bbox") or ""):
                pd += 1
            if (ra.get("heli_bbox") or ra.get("helicopter_bbox") or "") != (
                rb.get("heli_bbox") or rb.get("helicopter_bbox") or ""
            ):
                hd += 1
        state_diff += sd
        cand_diff += cd
        pad_diff += pd
        heli_diff += hd
        sa, sb = published_seq(a), published_seq(b)
        is_labelled = "(" in video
        if is_labelled:
            labelled_total += 1
            if sa == sb:
                labelled_same += 1
        per.append(
            {
                "video": video,
                "frames": n,
                "state_diff": sd,
                "state_diff_pct": round(100.0 * sd / n, 2) if n else 0.0,
                "cand_diff": cd,
                "pad_bbox_diff": pd,
                "heli_bbox_diff": hd,
                "seq_baseline": " -> ".join(sa),
                "seq_candidate": " -> ".join(sb),
                "seq_same": sa == sb,
                "labelled": is_labelled,
            }
        )

    summary = {
        "baseline": str(args.baseline),
        "candidate": str(args.candidate),
        "videos": len(common),
        "frames": total,
        "state_diff_frames": state_diff,
        "state_diff_pct": round(100.0 * state_diff / total, 2) if total else 0.0,
        "cand_diff_frames": cand_diff,
        "pad_bbox_diff_frames": pad_diff,
        "heli_bbox_diff_frames": heli_diff,
        "videos_state_changed": sum(1 for p in per if p["state_diff"]),
        "labelled_seq_same": labelled_same,
        "labelled_total": labelled_total,
        "per_video": sorted(per, key=lambda x: (-x["state_diff"], x["video"])),
    }
    # Heuristic: satisfactory if labelled sequences mostly match and overall state diff < 8%
    summary["satisfactory"] = (
        labelled_total == 0 or labelled_same >= max(1, labelled_total - 1)
    ) and summary["state_diff_pct"] <= 8.0

    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0 if summary["satisfactory"] else 1


if __name__ == "__main__":
    sys.exit(main())
