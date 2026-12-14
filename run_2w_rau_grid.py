#!/usr/bin/env python3
"""2x2 GEANT two-week comparison: RAU vs No-RAU, rescale vs no-rescale.

Only one new training run (No-RAU, 2 weeks). Failure optima reuse the existing
_2w HiGHS files. Tags:
  A/B  -> 2w_norau
  C    -> 2w_norau_rescale
  D    -> 2w_rescale
Existing full-HARP / no-rescale failures remain under tag 2w.
"""
from __future__ import annotations

import csv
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
GE2W_TRAIN, GE2W_VAL, GE2W_TEST = 1008, 1176, 1344
N_EDGES = 36
SKIP_EDGES = {2, 4}
OPT_TAG = "2w"  # reuse existing HiGHS optima for the 168-matrix window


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


def install_ckpt(src: Path, tag: str):
    dst = REPO / f"HARP_geant_pred_0_8sp_{tag}.pkl"
    dst.write_bytes(src.read_bytes())
    return dst


def train_norau_2w():
    marker = "geant2w_norau_train"
    ckpt = CKPT / "HARP_geant_2w_norau.pkl"
    tag = "2w_norau"
    repo_ckpt = REPO / f"HARP_geant_pred_0_8sp_{tag}.pkl"
    if ckpt.exists() and done(marker):
        print("reusing existing GEANT 2w No-RAU checkpoint", flush=True)
        install_ckpt(ckpt, tag)
        return ckpt
    if ckpt.exists():
        print("checkpoint present; marking train done", flush=True)
        install_ckpt(ckpt, tag)
        mark(marker)
        return ckpt

    env = clean_env(
        HARP_CKPT_TAG=tag,
        HARP_SEED="2",
        CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    )
    run(
        [
            "python3", "run_harp.py", "--topo", "geant", "--mode", "train",
            *HP, "--num_for_loops", "0",
            "--train_clusters", "0", "--train_start_indices", "0",
            "--train_end_indices", str(GE2W_TRAIN),
            "--val_clusters", "0", "--val_start_indices", str(GE2W_TRAIN),
            "--val_end_indices", str(GE2W_VAL),
            "--framework", "harp", "--pred", "0", "--dynamic", "0",
        ],
        env,
        "train_geant_2w_norau.log",
    )
    if not repo_ckpt.exists():
        raise SystemExit(f"missing trained checkpoint {repo_ckpt}")
    ckpt.write_bytes(repo_ckpt.read_bytes())
    mark(marker)
    return ckpt


def intact_test(ckpt: Path, tag: str, loops: int):
    install_ckpt(ckpt, tag)
    values = REPO / f"results/geant/8sp/0/harp_values_0_failure_id_None_{tag}.txt"
    if values.exists() and nlines(values) > 0:
        print(f"skip intact tag={tag}", flush=True)
        return
    env = clean_env(
        HARP_CKPT_TAG=tag,
        HARP_OUT_TAG=tag,
        # Intact optima: slice untagged optimal_values.txt[1176:1344], same as HARP_geant_2w.
        CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    )
    run(
        [
            "python3", "run_harp.py", "--topo", "geant", "--mode", "test",
            "--num_paths_per_pair", "8", "--num_for_loops", str(loops),
            "--test_cluster", "0",
            "--test_start_idx", str(GE2W_VAL), "--test_end_idx", str(GE2W_TEST),
            "--framework", "harp", "--pred", "0", "--dynamic", "0",
        ],
        env,
        f"test_geant_{tag}_intact.log",
    )


def failure_tests(ckpt: Path, tag: str, loops: int, rescale: bool):
    install_ckpt(ckpt, tag)
    need = GE2W_TEST - GE2W_VAL
    for i in range(N_EDGES):
        if i in SKIP_EDGES:
            note = LOG / f"geant_{tag}_fail{i}_skipped.txt"
            if not note.exists():
                note.write_text("infeasible edge (same as 2w)\n")
            print(f"skip infeasible edge {i} tag={tag}", flush=True)
            continue
        opt_path = REPO / f"results/geant/8sp/0/optimal_values_failure_id_{i}_{OPT_TAG}.txt"
        stats_path = REPO / f"results/geant/8sp/0/harp_stats_0_failure_id_{i}_{tag}.txt"
        if nlines(opt_path) != need:
            raise SystemExit(f"missing/incomplete optima for edge {i}: {opt_path}")
        if stats_path.exists() and nlines(stats_path) > 0:
            print(f"skip {tag} fail {i}", flush=True)
            continue
        env = clean_env(
            HARP_OPT_TAG=OPT_TAG,
            HARP_OUT_TAG=tag,
            HARP_CKPT_TAG=tag,
            HARP_RESCALE=("1" if rescale else None),
            CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        )
        run(
            [
                "python3", "run_harp.py", "--topo", "geant", "--mode", "test",
                "--num_paths_per_pair", "8", "--num_for_loops", str(loops),
                "--test_cluster", "0",
                "--test_start_idx", str(GE2W_VAL), "--test_end_idx", str(GE2W_TEST),
                "--framework", "harp", "--pred", "0", "--dynamic", "0",
                "--failure_id", str(i),
            ],
            env,
            f"geant_{tag}_fail{i}_harp.log",
        )


def summarize_failure_stats(tag: str) -> Path:
    out = LOG / f"summary_geant_{tag}.csv"
    better = ["edge,n,average,median,p95,worst"]
    for i in range(N_EDGES):
        if i in SKIP_EDGES:
            continue
        values = REPO / f"results/geant/8sp/0/harp_values_0_failure_id_{i}_{tag}.txt"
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
    out.write_text("\n".join(better) + "\n")
    print("wrote", out, flush=True)
    return out


def read_summary_csv(path: Path):
    rows = []
    with path.open() as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append({
                "edge": int(row["edge"]),
                "n": int(row["n"]),
                "average": float(row["average"]),
                "median": float(row["median"]),
                "p95": float(row["p95"]),
                "worst": float(row["worst"]),
            })
    return rows


def intact_record(tag: str):
    values = REPO / f"results/geant/8sp/0/harp_values_0_failure_id_None_{tag}.txt"
    stats = REPO / f"results/geant/8sp/0/harp_stats_0_failure_id_None_{tag}.txt"
    xs = []
    if values.exists():
        xs = [float(x) for x in values.read_text().split() if x.strip()]
    if not xs and stats.exists():
        vals = {}
        for line in stats.read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                vals[k.strip().lower()] = float(v.strip())
        return {
            "run": "A",
            "tag": tag,
            "kind": "intact",
            "mean_of_edge_avgs": vals.get("average"),
            "median_of_edge_medians": vals.get("median"),
            "worst_matrix": vals.get("100th"),
            "hardest_edge": None,
            "hardest_edge_avg": None,
            "n_matrices": None,
        }
    if not xs:
        return {"run": "A", "tag": tag, "kind": "intact", "error": "missing values"}
    xs.sort()
    return {
        "run": "A",
        "tag": tag,
        "kind": "intact",
        "mean_of_edge_avgs": statistics.mean(xs),
        "median_of_edge_medians": xs[len(xs) // 2],
        "worst_matrix": xs[-1],
        "hardest_edge": None,
        "hardest_edge_avg": None,
        "n_matrices": len(xs),
    }


def failure_record(run_id: str, tag: str):
    path = LOG / f"summary_geant_{tag}.csv"
    rows = read_summary_csv(path)
    if not rows:
        return {"run": run_id, "tag": tag, "kind": "failure", "error": "empty summary"}
    hardest = max(rows, key=lambda r: r["average"])
    return {
        "run": run_id,
        "tag": tag,
        "kind": "failure",
        "mean_of_edge_avgs": statistics.mean(r["average"] for r in rows),
        "median_of_edge_medians": statistics.median(r["median"] for r in rows),
        "worst_matrix": max(r["worst"] for r in rows),
        "hardest_edge": hardest["edge"],
        "hardest_edge_avg": hardest["average"],
        "n_edges": len(rows),
        "n_matrices": rows[0]["n"],
    }


def diagnose_frac_on_failed(ckpt: Path, tag: str, loops: int) -> Path:
    """Share of demand left on the failed link for No-RAU / no-rescale (run B)."""
    out = LOG / f"failure_diagnosis_geant_{tag}.csv"
    script = LOG / f"_diag_tmp_{tag}.py"
    script.write_text(
        f"""#!/usr/bin/env python3
import csv, os, statistics, sys
import torch
from torch.utils.data import DataLoader
sys.path.insert(0, "{REPO}")
os.chdir("{REPO}")
os.environ["HARP_CKPT_TAG"] = "{tag}"
os.environ["HARP_OUT_TAG"] = "{tag}"
os.environ["HARP_OPT_TAG"] = "{OPT_TAG}"
from utils.args_parser import parse_args
from utils.build_dataset_within_cluster import DM_Dataset_within_Cluster
from utils.training_utils import move_to_device

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SKIP = {{{", ".join(str(x) for x in sorted(SKIP_EDGES))}}}
START, END = {GE2W_VAL}, {GE2W_TEST}

def make_props(edge):
    argv = [
        "--topo", "geant", "--mode", "test",
        "--num_paths_per_pair", "8", "--num_for_loops", "{loops}",
        "--test_cluster", "0",
        "--test_start_idx", str(START), "--test_end_idx", str(END),
        "--framework", "harp", "--pred", "0", "--dynamic", "0",
        "--failure_id", str(edge),
    ]
    props = parse_args(argv)
    props.dtype = torch.float32
    props.device = DEVICE
    return props

ckpt_path = "HARP_geant_pred_0_8sp_{tag}.pkl"
model = torch.load(ckpt_path, map_location=DEVICE)
model = model.to(device=DEVICE, dtype=torch.float32)
model.eval()
rows = []
for edge in range(36):
    if edge in SKIP:
        continue
    opt = f"results/geant/8sp/0/optimal_values_failure_id_{{edge}}_{OPT_TAG}.txt"
    if not os.path.exists(opt) or os.path.getsize(opt) == 0:
        continue
    props = make_props(edge)
    if hasattr(model, "transformer_output"):
        del model.transformer_output
    ds = DM_Dataset_within_Cluster(props, 0, START, END)
    ds.pte = ds.pte.to(DEVICE, dtype=props.dtype)
    ds.padded_edge_ids_per_path = ds.padded_edge_ids_per_path.to(DEVICE)
    move_to_device(ds.edge_ids_dict_tensor, DEVICE)
    move_to_device(ds.original_pos_edge_ids_dict_tensor, DEVICE)
    dl = DataLoader(ds, batch_size=1, shuffle=False)
    fracs = []
    with torch.no_grad():
        for batch in dl:
            node_features, capacities, tms, _tms_dup, optv = batch
            node_features = node_features.to(device=DEVICE, dtype=props.dtype)
            capacities = capacities.to(device=DEVICE, dtype=props.dtype)
            tms = tms.to(device=DEVICE, dtype=props.dtype)
            _ = model(
                props, node_features, ds.edge_index, capacities,
                ds.padded_edge_ids_per_path, tms, tms, ds.pte,
                ds.edge_ids_dict_tensor, ds.original_pos_edge_ids_dict_tensor,
            )
            cap = capacities.reshape(-1).float()
            load = model.last_link_loads.reshape(-1).float()
            alive = cap > 1e-3
            demand = float(tms.reshape(-1)[::8].sum())
            failed_load = float(load[~alive].sum()) if bool((~alive).any()) else 0.0
            fracs.append(failed_load / demand if demand > 0 else 0.0)
    rows.append({{
        "edge": edge,
        "n": len(fracs),
        "mean_frac_on_failed": statistics.fmean(fracs) if fracs else "",
        "max_frac_on_failed": max(fracs) if fracs else "",
    }})
    print(f"diag edge {{edge}}: mean_frac={{rows[-1]['mean_frac_on_failed']}} max={{rows[-1]['max_frac_on_failed']}}", flush=True)

with open("{out}", "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["edge","n","mean_frac_on_failed","max_frac_on_failed"])
    writer.writeheader()
    writer.writerows(rows)
print("wrote {out}", flush=True)
"""
    )
    env = clean_env(
        HARP_CKPT_TAG=tag,
        HARP_OUT_TAG=tag,
        HARP_OPT_TAG=OPT_TAG,
        CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    )
    install_ckpt(ckpt, tag)
    run(["python3", str(script)], env, f"diagnose_geant_{tag}.log", cwd=ROOT)
    return out


def write_report(records, diag_path: Path | None):
    out = LOG / "summary_geant_2w_rau_grid.txt"
    lines = ["GEANT 2-week RAU x rescale grid", ""]
    for rec in records:
        lines.append(f"Run {rec.get('run')}  tag={rec.get('tag')}  ({rec.get('kind')})")
        for key in (
            "mean_of_edge_avgs", "median_of_edge_medians", "worst_matrix",
            "hardest_edge", "hardest_edge_avg", "n_edges", "n_matrices", "error",
        ):
            if key in rec and rec[key] is not None:
                lines.append(f"  {key}: {rec[key]}")
        lines.append("")
    if diag_path and diag_path.exists():
        rows = list(csv.DictReader(diag_path.open()))
        means = [float(r["mean_frac_on_failed"]) for r in rows if r["mean_frac_on_failed"] != ""]
        maxes = [float(r["max_frac_on_failed"]) for r in rows if r["max_frac_on_failed"] != ""]
        lines.append("Run B failure-diagnosis (demand share on failed link)")
        lines.append(f"  overall mean of per-edge mean_frac: {statistics.mean(means) if means else 'n/a'}")
        lines.append(f"  overall max of per-edge max_frac: {max(maxes) if maxes else 'n/a'}")
        worst = max(rows, key=lambda r: float(r["mean_frac_on_failed"] or 0))
        lines.append(
            f"  highest mean_frac edge={worst['edge']} "
            f"mean={worst['mean_frac_on_failed']} max={worst['max_frac_on_failed']}"
        )
        lines.append(f"  details: {diag_path}")
        lines.append("")
    # Include existing full-HARP / no-rescale cell for the 2x2.
    legacy = LOG / "summary_geant_2w.csv"
    if legacy.exists():
        rec = failure_record("E(existing)", "2w")
        # failure_record looks up summary_geant_2w.csv via tag 2w -> summary_geant_2w.csv
        lines.append("Existing cell: Full HARP, 2w, no rescale (tag=2w)")
        for key in (
            "mean_of_edge_avgs", "median_of_edge_medians", "worst_matrix",
            "hardest_edge", "hardest_edge_avg",
        ):
            lines.append(f"  {key}: {rec.get(key)}")
        lines.append("")
    out.write_text("\n".join(lines) + "\n")
    print("wrote", out, flush=True)
    print(out.read_text())


def main():
    if done("geant2w_rau_grid") and "--force" not in sys.argv:
        print("geant2w_rau_grid already done; pass --force to rerun missing pieces only via deletes", flush=True)
        # Still reprint report if present
        report = LOG / "summary_geant_2w_rau_grid.txt"
        if report.exists():
            print(report.read_text())
        return

    norau_ckpt = train_norau_2w()
    full_ckpt = CKPT / "HARP_geant_2w.pkl"
    if not full_ckpt.exists():
        raise SystemExit(f"missing {full_ckpt}")

    # A: No-RAU intact
    intact_test(norau_ckpt, "2w_norau", loops=0)
    # B: No-RAU failures, authors' script (no rescale)
    failure_tests(norau_ckpt, "2w_norau", loops=0, rescale=False)
    summarize_failure_stats("2w_norau")
    # C: No-RAU failures + rescale
    failure_tests(norau_ckpt, "2w_norau_rescale", loops=0, rescale=True)
    summarize_failure_stats("2w_norau_rescale")
    # D: Full HARP failures + rescale
    failure_tests(full_ckpt, "2w_rescale", loops=3, rescale=True)
    summarize_failure_stats("2w_rescale")

    diag = diagnose_frac_on_failed(norau_ckpt, "2w_norau", loops=0)

    records = [
        intact_record("2w_norau"),
        failure_record("B", "2w_norau"),
        failure_record("C", "2w_norau_rescale"),
        failure_record("D", "2w_rescale"),
    ]
    write_report(records, diag)
    mark("geant2w_rau_grid")


if __name__ == "__main__":
    main()
