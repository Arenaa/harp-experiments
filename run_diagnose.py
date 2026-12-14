#!/usr/bin/env python3
"""Per-link failure diagnosis and the extra metrics from the proposal.

Failure rows report the script's NormMLU (failed link kept at capacity 1e-4)
and the same score with that link dropped, plus the share of demand still
placed on the failed link. Intact rows add path stretch, the share of links
above 80% utilization, and split-ratio churn.
"""
import csv
import os
import pickle
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parent
REPO = PROJECT / "HARP"
sys.path.insert(0, str(REPO))
os.chdir(REPO)

from utils.args_parser import parse_args
from utils.build_dataset_within_cluster import DM_Dataset_within_Cluster
from utils.training_utils import move_to_device

OUT = str(PROJECT / "logs" / "stress")
os.makedirs(OUT, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOOPS = 3
EDGES = {"abilene": 15, "geant": 36}
TEST_START = {"abilene": 14112, "geant": 9425}
FAIL_N = 200


def make_props(topo, start, end, failure_id):
    argv = [
        "--topo", topo, "--mode", "test",
        "--num_paths_per_pair", "8", "--num_for_loops", str(LOOPS),
        "--test_cluster", "0",
        "--test_start_idx", str(start), "--test_end_idx", str(end),
        "--framework", "harp", "--pred", "0", "--dynamic", "0",
    ]
    if failure_id is not None:
        argv.extend(["--failure_id", str(failure_id)])
    props = parse_args(argv)
    props.dtype = torch.float32
    props.device = DEVICE
    return props


def load_model(topo):
    model = torch.load(f"HARP_{topo}_pred_0_8sp.pkl", map_location=DEVICE)
    model = model.to(device=DEVICE, dtype=torch.float32)
    model.eval()
    return model


def dataset_for(props, start, end):
    ds = DM_Dataset_within_Cluster(props, 0, start, end)
    ds.pte = ds.pte.to(DEVICE, dtype=props.dtype)
    ds.padded_edge_ids_per_path = ds.padded_edge_ids_per_path.to(DEVICE)
    move_to_device(ds.edge_ids_dict_tensor, DEVICE)
    move_to_device(ds.original_pos_edge_ids_dict_tensor, DEVICE)
    return ds


def forward(model, props, ds, batch):
    node_features, capacities, tms, _tms_dup, opt = batch
    node_features = node_features.to(device=DEVICE, dtype=props.dtype)
    capacities = capacities.to(device=DEVICE, dtype=props.dtype)
    tms = tms.to(device=DEVICE, dtype=props.dtype)
    opt = opt.to(device=DEVICE, dtype=props.dtype)
    pred = model(
        props, node_features, ds.edge_index, capacities,
        ds.padded_edge_ids_per_path, tms, tms, ds.pte,
        ds.edge_ids_dict_tensor, ds.original_pos_edge_ids_dict_tensor,
    )
    return pred, capacities, tms, opt


def hop_table(topo):
    pij = pickle.load(open(f"topologies/paths_dict/{topo}_8_paths_dict_cluster_0.pkl", "rb"))
    hops = [[len(path) for path in pij[key]] for key in pij.keys()]
    return np.asarray(hops, dtype=np.float64)


def pct(values, q):
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * q))]


def diagnose_failures(topo):
    start = TEST_START[topo]
    end = start + FAIL_N
    model = load_model(topo)
    rows = []
    for edge in range(EDGES[topo]):
        opt_path = f"results/{topo}/8sp/0/optimal_values_failure_id_{edge}.txt"
        if not os.path.exists(opt_path) or os.path.getsize(opt_path) == 0:
            rows.append({"topo": topo, "edge": edge, "n": 0, "status": "missing"})
            continue
        props = make_props(topo, start, end, edge)
        if hasattr(model, "transformer_output"):
            del model.transformer_output
        ds = dataset_for(props, start, end)
        dl = DataLoader(ds, batch_size=1, shuffle=False)
        norms, excl, fracs = [], [], []
        with torch.no_grad():
            for batch in dl:
                pred, caps, tms, opt = forward(model, props, ds, batch)
                util = pred.reshape(-1).float()
                cap = caps.reshape(-1).float()
                load = model.last_link_loads.reshape(-1).float()
                alive = cap > 1e-3
                opt_v = float(opt.reshape(-1)[0])
                if opt_v == 0:
                    continue
                norms.append(float(util.max()) / opt_v)
                if bool(alive.any()):
                    excl.append(float(util[alive].max()) / opt_v)
                demand = float(tms.reshape(-1)[::8].sum())
                failed_load = float(load[~alive].sum()) if bool((~alive).any()) else 0.0
                fracs.append(failed_load / demand if demand > 0 else 0.0)
        rows.append({
            "topo": topo,
            "edge": edge,
            "n": len(norms),
            "status": "ok",
            "mean_norm": statistics.fmean(norms) if norms else "",
            "median_norm": pct(norms, 0.5) if norms else "",
            "max_norm": max(norms) if norms else "",
            "mean_norm_excl": statistics.fmean(excl) if excl else "",
            "median_norm_excl": pct(excl, 0.5) if excl else "",
            "mean_frac_on_failed": statistics.fmean(fracs) if fracs else "",
            "max_frac_on_failed": max(fracs) if fracs else "",
        })
        print(
            f"{topo} edge {edge}: n={len(norms)} "
            f"mean={rows[-1]['mean_norm']} excl={rows[-1]['mean_norm_excl']} "
            f"frac={rows[-1]['mean_frac_on_failed']}",
            flush=True,
        )
    return rows


def intact_metrics(topo):
    start = TEST_START[topo]
    end = 16128 if topo == "abilene" else 10772
    model = load_model(topo)
    if hasattr(model, "transformer_output"):
        del model.transformer_output
    props = make_props(topo, start, end, None)
    ds = dataset_for(props, start, end)
    dl = DataLoader(ds, batch_size=1, shuffle=False)
    hops = hop_table(topo)
    norms, stretches, busy, churns = [], [], [], []
    prev = None
    with torch.no_grad():
        for batch in dl:
            pred, caps, tms, opt = forward(model, props, ds, batch)
            util = pred.reshape(-1).float()
            cap = caps.reshape(-1).float()
            load = model.last_link_loads.reshape(-1).float()
            splits = model.last_split_ratios.reshape(-1).float().cpu().numpy()
            opt_v = float(opt.reshape(-1)[0])
            if opt_v != 0:
                norms.append(float(util.max()) / opt_v)
            alive = cap > 1e-3
            alive_util = (load[alive] / cap[alive]).detach().cpu().numpy()
            busy.append(float((alive_util > 0.8).mean()) if alive_util.size else 0.0)
            demand = tms.reshape(-1)[::8].detach().float().cpu().numpy()
            split_m = splits.reshape(-1, 8)
            weighted = (split_m * hops[: split_m.shape[0]]).sum(axis=1)
            shortest = hops[: split_m.shape[0]].min(axis=1)
            stretch = weighted / np.maximum(shortest, 1e-9)
            weight = demand[: stretch.shape[0]]
            if weight.sum() > 0:
                stretches.append(float(np.average(stretch, weights=weight)))
            if prev is not None and prev.shape == splits.shape:
                churns.append(float(np.mean(np.abs(splits - prev))))
            prev = splits
    row = {
        "topo": topo,
        "n": len(norms),
        "mean_norm": statistics.fmean(norms) if norms else "",
        "median_norm": pct(norms, 0.5) if norms else "",
        "p95_norm": pct(norms, 0.95) if norms else "",
        "worst_norm": max(norms) if norms else "",
        "mean_stretch": statistics.fmean(stretches) if stretches else "",
        "mean_frac_links_gt_80": statistics.fmean(busy) if busy else "",
        "mean_split_churn": statistics.fmean(churns) if churns else "",
    }
    print(f"intact {topo}: {row}", flush=True)
    return row


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", path, flush=True)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "fail"):
        rows = []
        for topo in ("abilene", "geant"):
            rows.extend(diagnose_failures(topo))
        write_csv(os.path.join(OUT, "failure_diagnosis.csv"), rows)
    if which in ("all", "metrics"):
        rows = [intact_metrics(topo) for topo in ("abilene", "geant")]
        write_csv(os.path.join(OUT, "intact_metrics.csv"), rows)


if __name__ == "__main__":
    main()
