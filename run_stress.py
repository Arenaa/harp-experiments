#!/usr/bin/env python3
"""Stress tests that reuse the trained HARP checkpoint.

Sizes are the ones that fit before the Dec 1 presentation:
  uniform demand scale 1.5x and 2x on the full intact test
  hotspots (top 5% of demands x10) on 200 test matrices
  40 random double-link failures x 100 test matrices
  every node failure x 100 test matrices
"""
import itertools
import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT / "HARP"
LOG = PROJECT / "logs" / "stress"
LOG.mkdir(parents=True, exist_ok=True)

SLICES = {
    "abilene": {"start": 14112, "nodes": 12, "edges": 15},
    "geant": {"start": 9425, "nodes": 22, "edges": 36},
}
LOOPS = "3"


def clean_env():
    env = os.environ.copy()
    for key in ("HARP_FAIL_EDGES", "HARP_FAIL_NODE", "HARP_HOTSPOT", "HARP_TM_SCALE", "HARP_OUT_TAG"):
        env.pop(key, None)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def nlines(path):
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with path.open() as handle:
        return sum(1 for line in handle if line.strip())


def run(cmd, env, log_name):
    log_path = LOG / log_name
    print("RUN", " ".join(cmd), flush=True)
    with log_path.open("a") as handle:
        handle.write("\n$ " + " ".join(cmd) + "\n")
        handle.flush()
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}  log={log_path}")


def opt_and_test(topo, start, end, failure_id, env, tag):
    opt_path = ROOT / f"results/{topo}/8sp/0/optimal_values_failure_id_{failure_id}.txt"
    stats_path = ROOT / f"results/{topo}/8sp/0/harp_stats_0_failure_id_{failure_id}.txt"
    if stats_path.exists() and stats_path.stat().st_size > 0:
        print(f"skip {tag}: {stats_path.name} exists", flush=True)
        return "done"
    run(
        [
            "python3", "frameworks/highs_mlu.py",
            "--num_paths_per_pair", "8",
            "--opt_start_idx", str(start),
            "--opt_end_idx", str(end),
            "--topo", topo,
            "--framework", "gurobi",
            "--failure_id", str(failure_id),
        ],
        env,
        f"{tag}_opt.log",
    )
    got = nlines(opt_path)
    need = end - start
    if got != need:
        note = LOG / f"{tag}_skipped.txt"
        note.write_text(f"optimal lines {got} != requested {need}; scenario left out\n")
        print(f"skip model {tag}: optimal {got}/{need}", flush=True)
        return "infeasible"
    run(
        [
            "python3", "run_harp.py",
            "--topo", topo, "--mode", "test",
            "--num_paths_per_pair", "8", "--num_for_loops", LOOPS,
            "--test_cluster", "0",
            "--test_start_idx", str(start), "--test_end_idx", str(end),
            "--framework", "harp", "--pred", "0", "--dynamic", "0",
            "--failure_id", str(failure_id),
        ],
        env,
        f"{tag}_harp.log",
    )
    return "done"


def scale_tests():
    for topo, spec in SLICES.items():
        end = 16128 if topo == "abilene" else 10772
        for scale, tag in (("1.5", "scale15"), ("2.0", "scale20")):
            stats = ROOT / f"results/{topo}/8sp/0/harp_stats_0_failure_id_None_{tag}.txt"
            if stats.exists() and stats.stat().st_size > 0:
                print(f"skip {topo} {tag}", flush=True)
                continue
            env = clean_env()
            env["HARP_TM_SCALE"] = scale
            env["HARP_OUT_TAG"] = tag
            run(
                [
                    "python3", "run_harp.py",
                    "--topo", topo, "--mode", "test",
                    "--num_paths_per_pair", "8", "--num_for_loops", LOOPS,
                    "--test_cluster", "0",
                    "--test_start_idx", str(spec["start"]), "--test_end_idx", str(end),
                    "--framework", "harp", "--pred", "0", "--dynamic", "0",
                ],
                env,
                f"{topo}_{tag}.log",
            )


def hotspot_tests():
    for topo, spec in SLICES.items():
        start = spec["start"]
        end = start + 200
        fid = 4100 if topo == "abilene" else 4101
        env = clean_env()
        env["HARP_HOTSPOT"] = "0.05,10"
        opt_and_test(topo, start, end, fid, env, f"{topo}_hotspot")


def double_link_tests():
    import numpy as np
    rng = np.random.default_rng(0)
    for topo, spec in SLICES.items():
        pairs = list(itertools.combinations(range(spec["edges"]), 2))
        order = rng.permutation(len(pairs))
        chosen = [pairs[i] for i in order[:40]]
        start = spec["start"]
        end = start + 100
        base = 5000 if topo == "abilene" else 6000
        for i, (a, b) in enumerate(chosen):
            env = clean_env()
            env["HARP_FAIL_EDGES"] = f"{a},{b}"
            opt_and_test(topo, start, end, base + i, env, f"{topo}_double_{a}_{b}")


def node_tests():
    for topo, spec in SLICES.items():
        start = spec["start"]
        end = start + 100
        base = 7000 if topo == "abilene" else 8000
        for node in range(spec["nodes"]):
            env = clean_env()
            env["HARP_FAIL_NODE"] = str(node)
            opt_and_test(topo, start, end, base + node, env, f"{topo}_node_{node}")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = {
        "scale": scale_tests,
        "hotspot": hotspot_tests,
        "double": double_link_tests,
        "node": node_tests,
    }
    order = ["scale", "hotspot", "double", "node"] if which == "all" else [which]
    for name in order:
        print(f"=== stress: {name} ===", flush=True)
        steps[name]()
    print("stress stages finished", flush=True)


if __name__ == "__main__":
    main()
