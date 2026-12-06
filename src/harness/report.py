"""Summarise harness results and show the real error of each failing build.

    python -m src.harness.report            # latest result per project
    python -m src.harness.report --errors   # plus error excerpts of failures
"""
from __future__ import annotations

import argparse
import json
import re

from src.data.swe_refactor import EXCLUDED_PROJECTS
from src.harness.build import RESULTS

# Lines that carry the cause of a failure (not "Failures: 0" summary lines).
ERROR_RX = re.compile(
    r"\[ERROR\]|BUILD FAILURE|BUILD FAILED|What went wrong|^> |error:|Exception:|"
    r"Tests run:.*(Failures: [1-9]|Errors: [1-9])|FAILED$|<<< (FAILURE|ERROR)"
)
NOISE_RX = re.compile(r"^> Task |Re-run Maven|-X switch|cwiki\.apache|Help 1|^\[ERROR\] *$|For more information")


def latest() -> dict[str, dict]:
    rows = [json.loads(line) for line in RESULTS.open()]
    return {r["project"]: r for r in rows if r["project"] not in EXCLUDED_PROJECTS}


def error_excerpt(log_path: str, n: int = 15) -> list[str]:
    lines = open(log_path, errors="ignore").read().splitlines()
    hits = [ln for ln in lines if ERROR_RX.search(ln) and not NOISE_RX.search(ln)]
    return (hits[:n] if hits else lines[-n:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", action="store_true")
    a = ap.parse_args()
    last = latest()
    for p, r in sorted(last.items()):
        nf = len(r.get("failed_tests") or [])
        print(f"{'PASS' if r['ok'] else 'FAIL'}  {p:28s} JDK {r['jdk']:>2}  {r['seconds']:>7}s  "
              f"tests={r.get('tests_total', 0):>6} failed={nf:>3}")
    print(f"\n{sum(r['ok'] for r in last.values())}/{len(last)} projects compile and run tests")
    if a.errors:
        for p, r in sorted(last.items()):
            if r["ok"] and r.get("failed_tests"):
                print(f"\n----- {p}: {len(r['failed_tests'])} failing test(s) at reference -----")
                for t in r["failed_tests"][:10]:
                    print("  ", t)
    if a.errors:
        for p, r in sorted(last.items()):
            if r["ok"]:
                continue
            print(f"\n===== {p} (exit {r['exit_code']}) =====")
            for ln in error_excerpt(r["log"]):
                print("  ", ln[:240])


if __name__ == "__main__":
    main()
