#!/usr/bin/env python3
"""Run labeled suites into an experiment folder and write a summary."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: run_experiment.py <result_dir_name> <change_description>")
        sys.exit(2)
    name = sys.argv[1]
    desc = sys.argv[2]
    out = ROOT / "outputs" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "CHANGE.txt").write_text(desc.strip() + "\n", encoding="utf-8")

    # Suites live under data/videos/ (repo-root real_test/test_videos are absent).
    video_root = ROOT / "data" / "videos"
    suites = [
        ("real_test", video_root / "real_test", out / "real_test"),
        ("test_videos", video_root / "test_videos", out / "test_videos"),
    ]
    t0 = time.perf_counter()
    for name, source, dest in suites:
        if not source.is_dir():
            raise FileNotFoundError(f"Suite dir missing: {source}")
        dest.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(ROOT / "src" / "main.py"),
            "--source",
            str(source),
            "--output-dir",
            str(dest),
            "--device",
            "auto",
        ]
        print("RUN", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=str(ROOT), check=True)
    wall = time.perf_counter() - t0

    eval_cmd = [sys.executable, str(ROOT / "scripts" / "evaluate_states.py"), str(out)]
    eval_proc = subprocess.run(eval_cmd, cwd=str(ROOT), capture_output=True, text=True)
    eval_text = eval_proc.stdout + eval_proc.stderr
    (out / "EVAL.txt").write_text(eval_text, encoding="utf-8")

    # Aggregate FPS / det rate from CSVs
    import csv
    from collections import defaultdict

    stats = []
    for csv_path in sorted(out.glob("**/detection_log_*.csv")):
        rows = list(csv.DictReader(csv_path.open()))
        if not rows:
            continue
        fps = [float(r["fps"]) for r in rows if r.get("fps")]
        det = sum(r["detection_ran"] == "1" for r in rows)
        stats.append(
            {
                "video": rows[0]["video"],
                "frames": len(rows),
                "det_frac": det / len(rows),
                "avg_fps": sum(fps) / len(fps) if fps else 0.0,
            }
        )
    summary = {
        "experiment": name,
        "change": desc,
        "wall_s": wall,
        "eval_exit": eval_proc.returncode,
        "videos": stats,
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(eval_text)
    print(json.dumps(summary, indent=2))
    sys.exit(eval_proc.returncode)


if __name__ == "__main__":
    main()
