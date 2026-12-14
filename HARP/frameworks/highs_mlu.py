import sys
import os

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)

from utils.snapshot_utils import Read_Snapshot
from utils.cluster_utils import Cluster_Info
from utils.args_parser import parse_args

import numpy as np
import copy
import tqdm
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


def _dense_paths(paths_to_edges):
    if hasattr(paths_to_edges, "toarray"):
        return np.asarray(paths_to_edges.toarray(), dtype=np.float64)
    return np.asarray(paths_to_edges, dtype=np.float64)


def solve_mlu(path_edge, tm, capacities, num_demands, num_paths_per_pair, cached):
    """Minimize max link utilization. path_edge rows are paths, columns are edges."""
    tm = np.asarray(tm, dtype=np.float64).reshape(-1)
    cap = np.asarray(capacities, dtype=np.float64).reshape(-1)
    num_paths = tm.shape[0]
    num_edges = cap.shape[0]

    key = (num_paths, num_edges, num_demands, num_paths_per_pair)
    if cached.get("key") != key:
        A_eq = np.zeros((num_demands, num_paths + 1), dtype=np.float64)
        for k in range(num_demands):
            A_eq[k, k * num_paths_per_pair:(k + 1) * num_paths_per_pair] = 1.0
        c = np.zeros(num_paths + 1, dtype=np.float64)
        c[-1] = 1.0
        cached["key"] = key
        cached["A_eq"] = A_eq
        cached["b_eq"] = np.ones(num_demands, dtype=np.float64)
        cached["c"] = c
        cached["bounds"] = [(0, None)] * (num_paths + 1)

    # link_load[e] = sum_p path_edge[p, e] * tm[p] * x[p] <= u * cap[e]
    coeff = path_edge.T * tm
    A_ub = np.concatenate((coeff, (-cap).reshape(-1, 1)), axis=1)
    b_ub = np.zeros(num_edges, dtype=np.float64)

    return linprog(
        cached["c"],
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=cached["A_eq"],
        b_eq=cached["b_eq"],
        bounds=cached["bounds"],
        method="highs",
        options={"disp": False},
    )


try:
    os.mkdir(f"{parent_dir}/results")
except OSError:
    pass

args = sys.argv[1:]
props = parse_args(args)
topo = props.topo
num_paths_per_pair = props.num_paths_per_pair
start_index = props.opt_start_idx
end_index = props.opt_end_idx

results_path = f"{parent_dir}/results/{topo}/{num_paths_per_pair}sp"
try:
    os.makedirs(results_path)
except OSError:
    pass

file_manifest = f"{parent_dir}/manifest/{props.topo}_manifest.txt"
manifest = np.loadtxt(file_manifest, dtype="U", delimiter=",")

num_cluster = 0

try:
    os.mkdir(f"{results_path}/{num_cluster}")
except OSError:
    pass

topology_filename, pairs_filename, tm_filename = manifest[start_index]
topology_filename = topology_filename.strip()
pairs_filename = pairs_filename.strip()
tm_filename = tm_filename.strip()

previous_sp = Read_Snapshot(props, topology_filename, pairs_filename, tm_filename)
current_sp = Read_Snapshot(props, topology_filename, pairs_filename, tm_filename)

cluster_info = Cluster_Info(current_sp, props, num_cluster)
cluster_info.pij = cluster_info.compute_ksp_paths(num_paths_per_pair, cluster_info.sp.pairs)
cluster_info.paths_to_edges = csr_matrix(cluster_info.get_paths_to_edges_matrix(cluster_info.pij).to_dense().numpy())
path_edge = _dense_paths(cluster_info.paths_to_edges)

num_snapshots_in_cluster = 0
solver_cache = {}
n_failed = 0

_opt_tag = os.environ.get("HARP_OPT_TAG", "").strip()
_opt_tag_s = f"_{_opt_tag}" if _opt_tag else ""
if props.failure_id is None:
    optimal_path = f"{results_path}/{num_cluster}/optimal_values{_opt_tag_s}.txt"
    optimal_values = open(optimal_path, "w")
    filenames_path = f"{results_path}/{num_cluster}/filenames.txt"
    filenames = open(filenames_path, "w")
else:
    optimal_path = f"{results_path}/{num_cluster}/optimal_values_failure_id_{props.failure_id}{_opt_tag_s}.txt"
    optimal_values = open(optimal_path, "w")

for i, snapshot in tqdm.tqdm(enumerate(manifest[start_index:end_index]), total=len(manifest[start_index:end_index])):
    topology_filename, pairs_filename, tm_filename = snapshot
    topology_filename = topology_filename.strip()
    pairs_filename = pairs_filename.strip()
    tm_filename = tm_filename.strip()

    previous_sp = copy.deepcopy(current_sp)
    current_sp = Read_Snapshot(props, topology_filename, pairs_filename, tm_filename)

    if (len(previous_sp.graph.nodes()) != len(current_sp.graph.nodes())) \
            or (set(previous_sp.graph.nodes()) != set(current_sp.graph.nodes())) \
            or (not np.array_equal(previous_sp.pairs, current_sp.pairs)) \
            or (len(previous_sp.graph.edges()) != len(current_sp.graph.edges())):
        optimal_values.close()
        filenames.close()

        if num_snapshots_in_cluster > 0:
            num_cluster += 1
            num_snapshots_in_cluster = 0
        elif num_snapshots_in_cluster == 0:
            path1 = f"{parent_dir}/topologies/paths"
            path2 = f"{parent_dir}/topologies/paths_dict"
            os.remove(f"{path1}/{props.topo}_{props.num_paths_per_pair}_paths_cluster_{num_cluster}.pkl")
            os.remove(f"{path2}/{props.topo}_{props.num_paths_per_pair}_paths_dict_cluster_{num_cluster}.pkl")

        try:
            os.mkdir(f"{results_path}/{num_cluster}")
        except OSError:
            pass

        optimal_path = f"{results_path}/{num_cluster}/optimal_values.txt"
        optimal_values = open(optimal_path, "w")
        filenames_path = f"{results_path}/{num_cluster}/filenames.txt"
        filenames = open(filenames_path, "w")
        cluster_info = Cluster_Info(current_sp, props, num_cluster)
        cluster_info.pij = cluster_info.compute_ksp_paths(num_paths_per_pair, cluster_info.sp.pairs)
        cluster_info.paths_to_edges = csr_matrix(cluster_info.get_paths_to_edges_matrix(cluster_info.pij).to_dense().numpy())
        path_edge = _dense_paths(cluster_info.paths_to_edges)
        solver_cache = {}

    res = solve_mlu(
        path_edge,
        current_sp.tm,
        current_sp.capacities.numpy(),
        current_sp.num_demands,
        num_paths_per_pair,
        solver_cache,
    )

    if res.success:
        if res.fun < 0.01:
            continue
        optimal_values.write(str(round(float(res.fun), 9)) + "\n")
        num_snapshots_in_cluster += 1
        if props.failure_id is None:
            filenames.write(str(topology_filename) + "," + str(pairs_filename) + "," + str(tm_filename) + "\n")
    else:
        n_failed += 1

optimal_values.close()
if props.failure_id is None:
    filenames.close()

if n_failed:
    print(f"HiGHS failed on {n_failed} snapshots", file=sys.stderr)
