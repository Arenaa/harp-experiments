#!/usr/bin/env python3
"""Follow-up experiments from the results report (Gurobi skipped).

1) Retrain GEANT on a 2-week window (1344 = 14 days * 96 fifteen-min slots),
   then intact + single-link failure test on that window's test split.
2) RAU ablation under failures with paper-style tunnel rescaling.
3) Extra Abilene seeds (intact test; failure optional via --full).
4) Extend single-link failure tests to the full original test splits.

Usage:
  python3 run_followups.py all
  python3 run_followups.py geant2w|norau_fail|seeds|full_fail|status
"""
from __future__ import annotations

import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "HARP"
LOG = ROOT / "logs" / "followups"
CKPT = ROOT / "checkpoints"
LOG.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)

HP = [
    "--epochs", "100", "--lr", "0.007", "--batch_size", "32",
    "--num_paths_per_pair", "8",
    "--num_transformer_layers", "2", "--num_gnn_layers", "3",
    "--num_mlp1_hidden_layers", "1", "--num_mlp2_hidden_layers", "1",
]

# Classic GEANT is 15-minute matrices; 2 weeks = 1344 snapshots.
GE2W = 1344
GE2W_TRAIN, GE2W_VAL, GE2W_TEST = 1008, 1176, 1344  # 75 / 12.5 / 12.5

AB_TRAIN, AB_VAL, AB_TEST = 12096, 14112, 16128
GE_TRAIN, GE_VAL, GE_TEST = 8079, 9425, 10772

EDGES = {"abilene": 15, "geant": 36}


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


def run(cmd, env, log_name, cwd=REPO):
    log_path = LOG / log_name
    print("RUN", " ".join(cmd), "log=", log_path, flush=True)
    with log_path.open("a") as handle:
        handle.write("\n$ " + " ".join(cmd) + "\n")
        handle.flush()
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise SystemExit(f"failed ({proc.returncode}): {' '.join(cmd)}  see {log_path}")


def summarize_failure_stats(topo: str, tag: str, num_edges: int) -> Path:
    """Write a compact CSV of per-edge averages from harp_stats files."""
    out = LOG / f"summary_{topo}_{tag}.csv"
    rows = ["edge,average,median,p95,worst"]
    for i in range(num_edges):
        stats = REPO / f"results/{topo}/8sp/0/harp_stats_0_failure_id_{i}_{tag}.txt"
        # Also accept untagged if tag empty
        if not stats.exists() and tag:
            stats = REPO / f"results/{topo}/8sp/0/harp_stats_0_failure_id_{i}.txt"
        if not stats.exists() or stats.stat().st_size == 0:
            continue
        vals = {}
        for line in stats.read_text().splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            vals[k.strip().lower()] = float(v.strip())
        rows.append(
            f"{i},{vals.get('average','')},{vals.get('median','')},"
            f"{vals.get('95th', vals.get('95th',''))},{vals.get('100th','')}"
        )
    # Prefer reading values files for reliable stats when present
    better = ["edge,n,average,median,p95,worst"]
    for i in range(num_edges):
        values = REPO / f"results/{topo}/8sp/0/harp_values_0_failure_id_{i}_{tag}.txt"
        if not values.exists() and not tag:
            values = REPO / f"results/{topo}/8sp/0/harp_values_0_failure_id_{i}.txt"
        if not values.exists() or values.stat().st_size == 0:
            continue
        xs = [float(x) for x in values.read_text().split() if x.strip()]
        if not xs:
            continue
        xs.sort()
        better.append(
            f"{i},{len(xs)},{statistics.mean(xs)},{xs[len(xs)//2]},"
            f"{xs[int(len(xs)*0.95)]},{xs[-1]}"
        )
    out.write_text("\n".join(better if len(better) > 1 else rows) + "\n")
    print("wrote", out, flush=True)
    return out


def failure_pass(topo, start, end, loops, tag, ckpt_src, rescale=False, skip_existing=True):
    """Compute optima + HARP test for every undirected edge failure."""
    env_base = {"HARP_CKPT_TAG": tag} if tag else {}
    # Ensure working checkpoint name matches HARP_CKPT_TAG for test loads.
    if tag:
        dst = REPO / f"HARP_{topo}_pred_0_8sp_{tag}.pkl"
    else:
        dst = REPO / f"HARP_{topo}_pred_0_8sp.pkl"
    if ckpt_src and Path(ckpt_src).exists():
        dst.write_bytes(Path(ckpt_src).read_bytes())

    for i in range(EDGES[topo]):
        opt_tag = tag
        out_tag = tag
        opt_suffix = f"_{opt_tag}" if opt_tag else ""
        out_suffix = f"_{out_tag}" if out_tag else ""
        opt_path = REPO / f"results/{topo}/8sp/0/optimal_values_failure_id_{i}{opt_suffix}.txt"
        stats_path = REPO / f"results/{topo}/8sp/0/harp_stats_0_failure_id_{i}{out_suffix}.txt"
        need = end - start
        if skip_existing and stats_path.exists() and nlines(stats_path) > 0 and nlines(opt_path) == need:
            print(f"skip {topo} fail {i} tag={tag}", flush=True)
            continue

        env = clean_env(
            HARP_OPT_TAG=opt_tag or None,
            HARP_OUT_TAG=out_tag or None,
            HARP_CKPT_TAG=tag or None,
            HARP_RESCALE=("1" if rescale else None),
            CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        )
        run(
            [
                "python3", "frameworks/highs_mlu.py",
                "--num_paths_per_pair", "8",
                "--opt_start_idx", str(start), "--opt_end_idx", str(end),
                "--topo", topo, "--framework", "gurobi",
                "--failure_id", str(i),
            ],
            env,
            f"{topo}_{tag or 'base'}_fail{i}_opt.log",
        )
        if nlines(opt_path) != need:
            note = LOG / f"{topo}_{tag or 'base'}_fail{i}_skipped.txt"
            note.write_text(f"opt lines {nlines(opt_path)} != {need}\n")
            print(f"skip model {topo} fail {i}: optima incomplete", flush=True)
            continue
        run(
            [
                "python3", "run_harp.py",
                "--topo", topo, "--mode", "test",
                "--num_paths_per_pair", "8", "--num_for_loops", str(loops),
                "--test_cluster", "0",
                "--test_start_idx", str(start), "--test_end_idx", str(end),
                "--framework", "harp", "--pred", "0", "--dynamic", "0",
                "--failure_id", str(i),
            ],
            env,
            f"{topo}_{tag or 'base'}_fail{i}_harp.log",
        )
    summarize_failure_stats(topo, tag or "base", EDGES[topo])


def geant_2week():
    if done("geant2w"):
        print("geant2w already done", flush=True)
        return
    tag = "2w"
    ckpt = CKPT / "HARP_geant_2w.pkl"
    repo_ckpt = REPO / f"HARP_geant_pred_0_8sp_{tag}.pkl"
    if not ckpt.exists():
        env = clean_env(
            HARP_CKPT_TAG=tag,
            HARP_SEED="2",
            CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        )
        run(
            [
                "python3", "run_harp.py", "--topo", "geant", "--mode", "train",
                *HP, "--num_for_loops", "3",
                "--train_clusters", "0", "--train_start_indices", "0", "--train_end_indices", str(GE2W_TRAIN),
                "--val_clusters", "0", "--val_start_indices", str(GE2W_TRAIN), "--val_end_indices", str(GE2W_VAL),
                "--framework", "harp", "--pred", "0", "--dynamic", "0",
            ],
            env,
            "train_geant_2w.log",
        )
        ckpt.write_bytes(repo_ckpt.read_bytes())
    else:
        print("reusing existing GEANT 2w checkpoint", flush=True)
        repo_ckpt.write_bytes(ckpt.read_bytes())

    intact_stats = REPO / f"results/geant/8sp/0/harp_stats_0_failure_id_None_{tag}.txt"
    intact_values = REPO / f"results/geant/8sp/0/harp_values_0_failure_id_None_{tag}.txt"
    if not (intact_values.exists() and nlines(intact_values) > 0):
        # Intact test on 2-week holdout
        env = clean_env(HARP_CKPT_TAG=tag, HARP_OUT_TAG=tag, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
        run(
            [
                "python3", "run_harp.py", "--topo", "geant", "--mode", "test",
                "--num_paths_per_pair", "8", "--num_for_loops", "3",
                "--test_cluster", "0",
                "--test_start_idx", str(GE2W_VAL), "--test_end_idx", str(GE2W_TEST),
                "--framework", "harp", "--pred", "0", "--dynamic", "0",
            ],
            env,
            "test_geant_2w_intact.log",
        )
    else:
        print("reusing existing GEANT 2w intact test", flush=True)

    failure_pass(
        "geant", GE2W_VAL, GE2W_TEST, loops=3, tag=tag,
        ckpt_src=ckpt, rescale=False,
    )
    mark("geant2w")


def norau_failures():
    if done("norau_fail"):
        print("norau_fail already done", flush=True)
        return
    tag = "norau_rescale"
    ckpt = CKPT / "HARP_geant_norau.pkl"
    if not ckpt.exists():
        raise SystemExit(f"missing {ckpt}")
    # Reuse existing 200-matrix optima (untagged) by not setting HARP_OPT_TAG,
    # but tag HARP outputs so we do not overwrite the full-model failure files.
    # For that, optima must be readable without tag while outputs use tag.
    # Simplest: copy untagged optima into tagged names for this slice.
    start, end = GE_VAL, GE_VAL + 200
    for i in range(EDGES["geant"]):
        src = REPO / f"results/geant/8sp/0/optimal_values_failure_id_{i}.txt"
        # Prefer backup if current file was already extended
        bak = ROOT / "backups" / "results_before_followups_20261128" / "geant" / f"optimal_values_failure_id_{i}.txt"
        pick = bak if bak.exists() and nlines(bak) == 200 else src
        if nlines(pick) != 200:
            # recompute for this slice under a tag
            env = clean_env(HARP_OPT_TAG=tag)
            run(
                [
                    "python3", "frameworks/highs_mlu.py",
                    "--num_paths_per_pair", "8",
                    "--opt_start_idx", str(start), "--opt_end_idx", str(end),
                    "--topo", "geant", "--framework", "gurobi",
                    "--failure_id", str(i),
                ],
                env,
                f"geant_{tag}_fail{i}_opt.log",
            )
        else:
            dst = REPO / f"results/geant/8sp/0/optimal_values_failure_id_{i}_{tag}.txt"
            dst.write_text(pick.read_text())

    dst_ckpt = REPO / f"HARP_geant_pred_0_8sp_{tag}.pkl"
    dst_ckpt.write_bytes(ckpt.read_bytes())
    for i in range(EDGES["geant"]):
        opt_path = REPO / f"results/geant/8sp/0/optimal_values_failure_id_{i}_{tag}.txt"
        stats_path = REPO / f"results/geant/8sp/0/harp_stats_0_failure_id_{i}_{tag}.txt"
        if stats_path.exists() and stats_path.stat().st_size > 0:
            print(f"skip norau fail {i}", flush=True)
            continue
        if nlines(opt_path) != 200:
            note = LOG / f"geant_{tag}_fail{i}_skipped.txt"
            note.write_text(f"opt lines {nlines(opt_path)} != 200\n")
            continue
        env = clean_env(
            HARP_OPT_TAG=tag,
            HARP_OUT_TAG=tag,
            HARP_CKPT_TAG=tag,
            HARP_RESCALE="1",
            CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        )
        run(
            [
                "python3", "run_harp.py", "--topo", "geant", "--mode", "test",
                "--num_paths_per_pair", "8", "--num_for_loops", "0",
                "--test_cluster", "0",
                "--test_start_idx", str(start), "--test_end_idx", str(end),
                "--framework", "harp", "--pred", "0", "--dynamic", "0",
                "--failure_id", str(i),
            ],
            env,
            f"geant_{tag}_fail{i}_harp.log",
        )
    summarize_failure_stats("geant", tag, EDGES["geant"])
    mark("norau_fail")


SEED_JOBS = {
    "abilene_seed1": ("abilene", "seed1", "11", AB_TRAIN, AB_VAL, AB_TEST),
    "abilene_seed2": ("abilene", "seed2", "22", AB_TRAIN, AB_VAL, AB_TEST),
    "geant_seed1": ("geant", "seed1", "11", GE_TRAIN, GE_VAL, GE_TEST),
}


def train_one_seed(job_key: str):
    topo, tag, seed, tr, va, te = SEED_JOBS[job_key]
    marker = f"seed_{topo}_{tag}"
    if done(marker):
        print(f"skip seed {topo} {tag}", flush=True)
        return
    env = clean_env(
        HARP_SEED=seed,
        HARP_CKPT_TAG=tag,
        CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    )
    run(
        [
            "python3", "run_harp.py", "--topo", topo, "--mode", "train",
            *HP, "--num_for_loops", "3",
            "--train_clusters", "0", "--train_start_indices", "0", "--train_end_indices", str(tr),
            "--val_clusters", "0", "--val_start_indices", str(tr), "--val_end_indices", str(va),
            "--framework", "harp", "--pred", "0", "--dynamic", "0",
        ],
        env,
        f"train_{topo}_{tag}.log",
    )
    ckpt = REPO / f"HARP_{topo}_pred_0_8sp_{tag}.pkl"
    (CKPT / f"HARP_{topo}_{tag}.pkl").write_bytes(ckpt.read_bytes())
    env = clean_env(
        HARP_CKPT_TAG=tag,
        HARP_OUT_TAG=tag,
        CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    )
    run(
        [
            "python3", "run_harp.py", "--topo", topo, "--mode", "test",
            "--num_paths_per_pair", "8", "--num_for_loops", "3",
            "--test_cluster", "0",
            "--test_start_idx", str(va), "--test_end_idx", str(te),
            "--framework", "harp", "--pred", "0", "--dynamic", "0",
        ],
        env,
        f"test_{topo}_{tag}_intact.log",
    )
    mark(marker)


def train_seeds():
    if done("seeds"):
        print("seeds already done", flush=True)
        return
    for key in SEED_JOBS:
        train_one_seed(key)
    mark("seeds")


def full_failures():
    if done("full_fail"):
        print("full_fail already done", flush=True)
        return
    # Restore/use the original full-model checkpoints (untagged names).
    (REPO / "HARP_abilene_pred_0_8sp.pkl").write_bytes((CKPT / "HARP_abilene_full.pkl").read_bytes())
    (REPO / "HARP_geant_pred_0_8sp.pkl").write_bytes((CKPT / "HARP_geant_full.pkl").read_bytes())
    # Tag outputs so we do not clobber the report's 200-matrix files; recompute optima under tag.
    for topo, start, end in (
        ("abilene", AB_VAL, AB_TEST),
        ("geant", GE_VAL, GE_TEST),
    ):
        failure_pass(
            topo, start, end, loops=3, tag="fulltest",
            ckpt_src=CKPT / f"HARP_{topo}_full.pkl",
            rescale=False,
        )
    mark("full_fail")


def status():
    for name in ("geant2w", "norau_fail", "seeds", "full_fail"):
        print(f"{name}: {'DONE' if done(name) else 'pending'}")
    for p in sorted(LOG.glob("summary_*.csv")):
        print("summary", p)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    # Ensure base env has conda python first when launched from bash wrapper.
    if stage == "status":
        status()
        return
    if stage in SEED_JOBS:
        train_one_seed(stage)
        if all(done(f"seed_{t}_{tag}") for t, tag, *_ in SEED_JOBS.values()):
            mark("seeds")
        return
    if stage in ("geant2w", "all"):
        geant_2week()
    if stage in ("norau_fail", "all"):
        norau_failures()
    if stage in ("seeds", "all"):
        train_seeds()
    if stage in ("full_fail", "all"):
        full_failures()
    status()


if __name__ == "__main__":
    main()
