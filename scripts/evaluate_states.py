"""Score pipeline output against expected states encoded in video filenames.

Videos are labelled as ``name(landing,landed).mp4`` — the parenthesised list is
the ordered sequence of states the clip should report. A run passes when those
states appear in order in the published sequence.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]

ALIASES = {
    "landing": "LANDING",
    "landed": "LANDED",
    "taking off": "TAKING_OFF",
    "takingoff": "TAKING_OFF",
    "taking_off": "TAKING_OFF",
    "takeoff": "TAKING_OFF",
    "take off": "TAKING_OFF",
    "empty": "EMPTY",
}

# Not real manoeuvres — ignored when comparing against expectations.
FILLER = {"UNKNOWN", "EMPTY"}


def expected_states(video_name: str) -> Optional[List[str]]:
    """Pull the ordered expected states out of a labelled filename."""
    match = re.search(r"\(([^)]*)\)?\s*(?:\.mp4)?$", Path(video_name).stem + ".mp4")
    if not match:
        return None
    states = []
    for part in match.group(1).split(","):
        key = part.strip().lower()
        if not key:
            continue
        if key not in ALIASES:
            return None
        states.append(ALIASES[key])
    return states or None


def published_sequence(rows: List[Dict[str, str]]) -> List[str]:
    sequence = []
    for row in rows:
        state = row["state"]
        if not sequence or sequence[-1] != state:
            sequence.append(state)
    return sequence


def is_ordered_subsequence(needle: List[str], haystack: List[str]) -> bool:
    it = iter(haystack)
    return all(state in it for state in needle)


def evaluate(csv_paths: List[Path]) -> int:
    passed = 0
    total = 0
    for path in csv_paths:
        rows = list(csv.DictReader(path.open()))
        if not rows:
            continue
        video = rows[0]["video"]
        want = expected_states(video)
        if want is None:
            print(f"SKIP  {video[:60]}  (no label in filename)")
            continue

        total += 1
        got_full = published_sequence(rows)
        got = [s for s in got_full if s not in FILLER]
        exact = got == want
        ordered = is_ordered_subsequence(want, got)
        status = "PASS" if exact else ("PARTIAL" if ordered else "FAIL")
        if exact:
            passed += 1

        print(f"{status:7s} {video[:58]}")
        print(f"        want : {' -> '.join(want)}")
        print(f"        got  : {' -> '.join(got_full)}")
        if not exact:
            missing = [s for s in want if s not in got]
            extra = [s for s in got if s not in want]
            if missing:
                print(f"        missing: {', '.join(missing)}")
            if extra:
                print(f"        unexpected: {', '.join(dict.fromkeys(extra))}")

    print(f"\nEXACT {passed}/{total}")
    return 0 if passed == total else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "outputs",
        nargs="*",
        default=[str(ROOT / "outputs")],
        help="Directories containing detection_log_*.csv files",
    )
    args = parser.parse_args()

    csv_paths: List[Path] = []
    for entry in args.outputs:
        path = Path(entry)
        if path.is_file():
            csv_paths.append(path)
        else:
            csv_paths.extend(sorted(path.glob("**/detection_log_*.csv")))

    if not csv_paths:
        print("No detection logs found")
        sys.exit(1)
    sys.exit(evaluate(csv_paths))


if __name__ == "__main__":
    main()
