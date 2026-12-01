"""Benchmark: rerun every real recording with a known position and tabulate the outcome.

    uv run python bench/run.py TAG [--only NAME ...] [--skip-slow] [--remote vm] [--summarize]

Each case runs `doppler-locate analyze` in a fresh process into out/bench/TAG/<case>/; the table is written to
out/bench/TAG/summary.md (and summary.json). --summarize rebuilds the table from existing outputs only.
Compare two builds by running them under different tags. A case passes if:
  expect == "locate":  the verdict claims a location (confident/likely) within 2 km of the truth, or declines
                       (declining is not a failure, but it is not a success either: it is counted separately);
                       a claim further than 2 km away is a FALSE CLAIM.
  expect == "decline": the verdict is no_confident_match or ambiguous; any claim is a FALSE CLAIM.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLAIMS = {"confident", "likely"}
NEAR_KM = 2.0


def km(a, b) -> float:
    return math.hypot((a[0] - b[0]) * 111.2, (a[1] - b[1]) * 111.2 * math.cos(math.radians(0.5 * (a[0] + b[0]))))


def run_case(case: dict, out: Path, remote: str | None, cmd: list[str]) -> float:
    audio = str(Path(case["audio"]).expanduser()) if case["audio"].startswith("~") else str(ROOT / case["audio"])
    args = cmd + ["analyze", audio, "--time", case["time"], "--time-window", case["window"], "--bbox", case["bbox"], "-o", str(out)]
    if remote:
        args += ["--remote", remote]
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    with open(out / "run.log", "w") as log:
        subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    return time.perf_counter() - t


def summarize(case: dict, out: Path) -> dict:
    row = {"case": case["name"], "expect": case["expect"]}
    f = out / "analysis.json"
    if not f.exists():
        return row | {"status": "NOT RUN / FAILED"}
    d = json.loads(f.read_text())
    r = d.get("result", {})
    cands = r.get("candidates", [])
    truth = case["truth"]
    dist = [km((c["lat"], c["lon"]), truth) for c in cands]
    verdict = r.get("verdict")
    top5 = dist[:5]
    near = min(range(len(top5)), key=lambda i: top5[i]) if top5 else None
    flights_in = None
    if case.get("aircraft"):
        hits = [i + 1 for i, c in enumerate(cands) if case["aircraft"] in [x.get("flight") for x in c.get("curves", [])]
                or case["aircraft"] in str(c.get("flights", ""))]
        flights_in = hits[0] if hits else 0
    if verdict in CLAIMS:
        status = "LOCATED" if dist and dist[0] <= NEAR_KM and case["expect"] == "locate" else "FALSE CLAIM"
    else:
        status = "declined (correct)" if case["expect"] == "decline" else "declined"
    return row | {
        "status": status, "verdict": verdict, "p": r.get("decoy_p_value"),
        "curves": len(d.get("curves_used", [])), "ridges": len(d.get("extraction", {}).get("tracks", [])) or None,
        "best_rms_hz": (r.get("stats") or {}).get("best_grid_rms_hz"),
        "top_km": round(dist[0], 1) if dist else None,
        "nearest_top5_km": round(top5[near], 1) if top5 else None, "nearest_rank": (near + 1) if top5 else None,
        "true_aircraft_rank": flights_in, "runtime_s": d.get("runtime_s"),
    }


def table(rows: list[dict]) -> str:
    cols = ["case", "expect", "status", "verdict", "p", "curves", "best_rms_hz", "top_km", "nearest_top5_km", "nearest_rank", "true_aircraft_rank", "runtime_s"]
    fmt = lambda v: "" if v is None else (f"{v:.0f}" if isinstance(v, float) and v > 100 else (f"{v:.2f}" if isinstance(v, float) else str(v)))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
    n = lambda s: sum(r.get("status") == s for r in rows)
    lines.append("")
    lines.append(f"located {n('LOCATED')}, FALSE CLAIMS {n('FALSE CLAIM')}, declined {n('declined')}, "
                 f"correctly declined {n('declined (correct)')}, not run {n('NOT RUN / FAILED')} (of {len(rows)})")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--skip-slow", action="store_true")
    ap.add_argument("--remote", default="vm")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--cmd", default="doppler-locate", help="command to run (e.g. a wrapper script with 'python path')")
    a = ap.parse_args()
    cases = json.loads((ROOT / "bench" / "cases.json").read_text())["cases"]
    local = ROOT / "bench" / "cases.local.json"  # private cases (own recordings), kept out of git
    if local.exists():
        cases += json.loads(local.read_text())["cases"]
    if a.only:
        cases = [c for c in cases if c["name"] in a.only]
    if a.skip_slow:
        cases = [c for c in cases if not c.get("slow")]
    base = ROOT / "out" / "bench" / a.tag
    rows = []
    for c in cases:
        out = base / c["name"]
        if not a.summarize and not (out / "analysis.json").exists():
            print(f"running {c['name']} ...", flush=True)
            run_case(c, out, a.remote or None, a.cmd.split())
        rows.append(summarize(c, out))
        print(f"  {rows[-1]}", flush=True)
    base.mkdir(parents=True, exist_ok=True)
    (base / "summary.json").write_text(json.dumps(rows, indent=2))
    (base / "summary.md").write_text(table(rows) + "\n")
    print(table(rows))


if __name__ == "__main__":
    sys.exit(main())
