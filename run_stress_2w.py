#!/usr/bin/env python3
"""Stress tests for the two-week GEANT model (HARP_geant_2w).

Same suite as run_stress.py, adapted to the 2-week holdout:
  train/val/test window uses test matrices 1176–1344 (168).
  scale 1.5x / 2x on all 168 intact matrices
  hotspot (top 5% demands ×10) on all 168
  40 random double-link failures × 100 matrices
  every node failure × 100 matrices

All optima/HARP outputs are tagged *_2wstress so full-model stress
files are not overwritten. Checkpoint: checkpoints/HARP_geant_2w.pkl.
"""
from __future__ import annotations

import csv
import itertools
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "HARP"
CKPT = ROOT / "checkpoints" / "HARP_geant_2w.pkl"
LOG = ROOT / "logs" / "stress_2w"
LOG.mkdir(parents=True, exist_ok=True)

TAG = "2wstress"
START = 1176
END = 1344  # 168 matrices
DOUBLE_N = 100
NODE_N = 100
NODES = 22
EDGES = 36
LOOPS = "3"

# Synthetic failure ids (do not collide with original stress ids).
HOTSPOT_FID = 9101
DOUBLE_BASE = 9200
NODE_BASE = 9300


def clean_env(**extra):
    env = os.environ.copy()
    for key in (
        "HARP_FAIL_EDGES", "HARP_FAIL_NODE", "HARP_HOTSPOT", "HARP_TM_SCALE",
        "HARP_OUT_TAG", "HARP_OPT_TAG", "HARP_RESCALE", "HARP_SEED", "HARP_CKPT_TAG",
    ):
        env.pop(key, None)
    env["PYTHONUNBUFFERED"] = "1"
    env.update({k: str(v) for k, v in extra.items() if v is not None})
    return env


def nlines(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with path.open() as handle:
        return sum(1 for line in handle if line.strip())


def mark(name: str):
    (LOG / f"{name}.done").write_text(os.popen("date -Is").read())


def done(name: str) -> bool:
    return (LOG / f"{name}.done").exists()


def run(cmd, env, log_name):
    log_path = LOG / log_name
    print("RUN", " ".join(cmd), "log=", log_path, flush=True)
    with log_path.open("a") as handle:
        handle.write("\n$ " + " ".join(cmd) + "\n")
        handle.flush()
        proc = subprocess.run(cmd, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise SystemExit(f"failed ({proc.returncode}): {' '.join(cmd)}  see {log_path}")


def install_ckpt():
    if not CKPT.exists():
        raise SystemExit(f"missing {CKPT}")
    dst = REPO / f"HARP_geant_pred_0_8sp_{TAG}.pkl"
    dst.write_bytes(CKPT.read_bytes())
    return dst


def stats_path(failure_id, out_tag: str) -> Path:
    return REPO / f"results/geant/8sp/0/harp_stats_0_failure_id_{failure_id}_{out_tag}.txt"


def values_path(failure_id, out_tag: str) -> Path:
    return REPO / f"results/geant/8sp/0/harp_values_0_failure_id_{failure_id}_{out_tag}.txt"


def opt_path(failure_id) -> Path:
    return REPO / f"results/geant/8sp/0/optimal_values_failure_id_{failure_id}_{TAG}.txt"


def opt_and_test(start, end, failure_id, env, label):
    need = end - start
    s_path = stats_path(failure_id, env.get("HARP_OUT_TAG", TAG))
    if s_path.exists() and s_path.stat().st_size > 0 and nlines(opt_path(failure_id)) == need:
        print(f"skip {label}: stats exist", flush=True)
        return "done"

    env = dict(env)
    env.setdefault("HARP_OPT_TAG", TAG)
    env.setdefault("HARP_OUT_TAG", TAG)
    env.setdefault("HARP_CKPT_TAG", TAG)
    env.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))

    run(
        [
            "python3", "frameworks/highs_mlu.py",
            "--num_paths_per_pair", "8",
            "--opt_start_idx", str(start), "--opt_end_idx", str(end),
            "--topo", "geant", "--framework", "gurobi",
            "--failure_id", str(failure_id),
        ],
        env,
        f"{label}_opt.log",
    )
    got = nlines(opt_path(failure_id))
    if got != need:
        note = LOG / f"{label}_skipped.txt"
        note.write_text(f"optimal lines {got} != requested {need}; scenario left out\n")
        print(f"skip model {label}: optimal {got}/{need}", flush=True)
        return "infeasible"

    run(
        [
            "python3", "run_harp.py",
            "--topo", "geant", "--mode", "test",
            "--num_paths_per_pair", "8", "--num_for_loops", LOOPS,
            "--test_cluster", "0",
            "--test_start_idx", str(start), "--test_end_idx", str(end),
            "--framework", "harp", "--pred", "0", "--dynamic", "0",
            "--failure_id", str(failure_id),
        ],
        env,
        f"{label}_harp.log",
    )
    return "done"


def summarize_values(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    xs = [float(x) for x in path.read_text().split() if x.strip()]
    if not xs:
        return None
    xs.sort()
    return {
        "n": len(xs),
        "average": statistics.mean(xs),
        "median": xs[len(xs) // 2],
        "p95": xs[min(len(xs) - 1, int(len(xs) * 0.95))],
        "worst": xs[-1],
    }


def scale_tests():
    install_ckpt()
    for scale, tag in (("1.5", "scale15_2w"), ("2.0", "scale20_2w")):
        s_path = stats_path("None", tag)
        if s_path.exists() and s_path.stat().st_size > 0:
            print(f"skip geant {tag}", flush=True)
            continue
        env = clean_env(
            HARP_TM_SCALE=scale,
            HARP_OUT_TAG=tag,
            HARP_CKPT_TAG=TAG,
            CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        )
        # Intact: optima come from untagged optimal_values.txt[START:END], then scaled in dataset.
        run(
            [
                "python3", "run_harp.py",
                "--topo", "geant", "--mode", "test",
                "--num_paths_per_pair", "8", "--num_for_loops", LOOPS,
                "--test_cluster", "0",
                "--test_start_idx", str(START), "--test_end_idx", str(END),
                "--framework", "harp", "--pred", "0", "--dynamic", "0",
            ],
            env,
            f"geant_{tag}.log",
        )


def hotspot_tests():
    install_ckpt()
    env = clean_env(
        HARP_HOTSPOT="0.05,10",
        HARP_OPT_TAG=TAG,
        HARP_OUT_TAG=TAG,
        HARP_CKPT_TAG=TAG,
        CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    )
    opt_and_test(START, END, HOTSPOT_FID, env, "geant_2w_hotspot")


def double_link_tests():
    import numpy as np

    install_ckpt()
    rng = np.random.default_rng(0)
    pairs = list(itertools.combinations(range(EDGES), 2))
    order = rng.permutation(len(pairs))
    chosen = [pairs[i] for i in order[:40]]
    start, end = START, START + DOUBLE_N
    for i, (a, b) in enumerate(chosen):
        env = clean_env(
            HARP_FAIL_EDGES=f"{a},{b}",
            HARP_OPT_TAG=TAG,
            HARP_OUT_TAG=TAG,
            HARP_CKPT_TAG=TAG,
            CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        )
        opt_and_test(start, end, DOUBLE_BASE + i, env, f"geant_2w_double_{a}_{b}")


def node_tests():
    install_ckpt()
    start, end = START, START + NODE_N
    for node in range(NODES):
        env = clean_env(
            HARP_FAIL_NODE=str(node),
            HARP_OPT_TAG=TAG,
            HARP_OUT_TAG=TAG,
            HARP_CKPT_TAG=TAG,
            CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        )
        opt_and_test(start, end, NODE_BASE + node, env, f"geant_2w_node_{node}")


def write_summary():
    rows = []

    for scale, tag in (("1.5", "scale15_2w"), ("2.0", "scale20_2w")):
        stats = summarize_values(values_path("None", tag))
        rows.append({
            "scenario": f"scale_{scale}",
            "detail": tag,
            "status": "ok" if stats else "missing",
            **(stats or {}),
        })

    hot = summarize_values(values_path(HOTSPOT_FID, TAG))
    rows.append({
        "scenario": "hotspot",
        "detail": "top5pct_x10",
        "status": "ok" if hot else ("skipped" if (LOG / "geant_2w_hotspot_skipped.txt").exists() else "missing"),
        **(hot or {}),
    })

    # Double-link aggregate
    double_avgs, double_worsts, double_ok, double_skip = [], [], 0, 0
    import numpy as np
    rng = np.random.default_rng(0)
    pairs = list(itertools.combinations(range(EDGES), 2))
    order = rng.permutation(len(pairs))
    chosen = [pairs[i] for i in order[:40]]
    for i, (a, b) in enumerate(chosen):
        label = f"geant_2w_double_{a}_{b}"
        if (LOG / f"{label}_skipped.txt").exists():
            double_skip += 1
            continue
        st = summarize_values(values_path(DOUBLE_BASE + i, TAG))
        if not st:
            continue
        double_ok += 1
        double_avgs.append(st["average"])
        double_worsts.append(st["worst"])
    rows.append({
        "scenario": "double_link",
        "detail": f"ok={double_ok}/40 skipped={double_skip}",
        "status": "ok" if double_ok else "missing",
        "n": DOUBLE_N if double_ok else "",
        "average": statistics.mean(double_avgs) if double_avgs else "",
        "median": statistics.median(double_avgs) if double_avgs else "",
        "p95": "",
        "worst": max(double_worsts) if double_worsts else "",
    })

    node_avgs, node_worsts, node_ok, node_skip = [], [], 0, 0
    hardest = None
    for node in range(NODES):
        label = f"geant_2w_node_{node}"
        if (LOG / f"{label}_skipped.txt").exists():
            node_skip += 1
            continue
        st = summarize_values(values_path(NODE_BASE + node, TAG))
        if not st:
            continue
        node_ok += 1
        node_avgs.append(st["average"])
        node_worsts.append(st["worst"])
        if hardest is None or st["average"] > hardest[1]:
            hardest = (node, st["average"])
    rows.append({
        "scenario": "node_failure",
        "detail": f"ok={node_ok}/{NODES} skipped={node_skip}"
                  + (f"; hardest_node={hardest[0]} avg={hardest[1]}" if hardest else ""),
        "status": "ok" if node_ok else "missing",
        "n": NODE_N if node_ok else "",
        "average": statistics.mean(node_avgs) if node_avgs else "",
        "median": statistics.median(node_avgs) if node_avgs else "",
        "p95": "",
        "worst": max(node_worsts) if node_worsts else "",
    })

    out_csv = LOG / "summary_stress_2w.csv"
    keys = ["scenario", "detail", "status", "n", "average", "median", "p95", "worst"]
    with out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    out_txt = LOG / "summary_stress_2w.txt"
    lines = ["GEANT 2-week model stress summary", f"checkpoint: {CKPT}", f"test window: {START}-{END}", ""]
    for row in rows:
        lines.append(f"{row['scenario']} ({row['detail']}): status={row['status']}")
        for k in ("n", "average", "median", "p95", "worst"):
            if row.get(k) not in ("", None):
                lines.append(f"  {k}: {row[k]}")
        lines.append("")
    out_txt.write_text("\n".join(lines) + "\n")
    print("wrote", out_csv, flush=True)
    print("wrote", out_txt, flush=True)
    print(out_txt.read_text())


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "summary":
        write_summary()
        return
    if done("stress_2w") and which == "all" and "--force" not in sys.argv:
        print("stress_2w already done; writing summary", flush=True)
        write_summary()
        return

    steps = {
        "scale": scale_tests,
        "hotspot": hotspot_tests,
        "double": double_link_tests,
        "node": node_tests,
    }
    order = ["scale", "hotspot", "double", "node"] if which == "all" else [which]
    for name in order:
        print(f"=== stress_2w: {name} ===", flush=True)
        steps[name]()
    write_summary()
    if which == "all":
        mark("stress_2w")
    print("stress_2w finished", flush=True)


if __name__ == "__main__":
    main()
