#!/usr/bin/env python3
"""Rerun every row of grid.jsonl and check its result.

    python3 analysis/rerun_grid.py grid.jsonl [--only TAG]

Each row: {"tag": ..., "cmd": "python3 rb.py --task ... --tag x", "metric": "acc", "expected": 0.97, "tol": 0.03}.
The command runs inside testbed/ with nice 10 and one thread; the script appends one JSON line to
testbed/results.jsonl, and this checker reads the new line's metric. Exit 1 if any row is off by more than tol.
"""
import json, os, shlex, subprocess, sys, time

pack = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
grid = sys.argv[1] if len(sys.argv) > 1 else "grid.jsonl"
only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
tb = os.path.join(pack, "testbed")
res_path = os.path.join(tb, "results.jsonl")
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
bad = 0; n = 0
for line in open(os.path.join(pack, grid)):
    if not line.strip():
        continue
    row = json.loads(line)
    if only and row["tag"] != only:
        continue
    before = sum(1 for _ in open(res_path)) if os.path.exists(res_path) else 0
    t0 = time.time()
    r = subprocess.run(["nice", "-n", "10"] + shlex.split(row["cmd"]), cwd=tb, env=env, capture_output=True, text=True)
    wall = time.time() - t0
    lines = open(res_path).read().splitlines() if os.path.exists(res_path) else []
    if r.returncode != 0 or len(lines) <= before:
        print(f"FAIL {row['tag']}: run failed\n{r.stderr[-600:]}"); bad += 1; continue
    got = json.loads(lines[-1])
    for k in row["metric"].split("."):
        got = got[k]
    ok = abs(got - row["expected"]) <= row.get("tol", 0.02)
    n += 1; bad += not ok
    print(f"{'ok  ' if ok else 'OFF '} {row['tag']:<40} {row['metric']} {got:.4f} expected {row['expected']:.4f} (tol {row.get('tol', 0.02)})  {wall:.1f} s")
print(f"\n{n - bad}/{n} within tolerance")
sys.exit(1 if bad else 0)
