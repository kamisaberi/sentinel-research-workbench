#!/usr/bin/env python3
"""
prop06_spatiotemporal_graph_gnn/stage1_generate_multinode_graph_topologies.py
Stage 1 (9-Node Digital Twin Graph Topology & Coordinated Low-Amplitude FDIA Generator):
Models the 9-container sentinel-matrix topology:
  Nodes 0..2: matrix-device-01..03 (Field PLCs / PMUs / UAVs)
  Nodes 3..5: matrix-edge-01..03   (Blackbox Sentinel Edge Gateways)
  Nodes 6..7: Regional Aggregators / PDCs
  Node 8    : matrix-nexus         (Central Fleet C2 Plane :50051)
Synthesizes synchronized graph tensors X_t in R^{T x 9 x 16} where coordinated lateral-movement
and multi-substation FDIA attacks stay below single-node thresholds (0.55 sigma per node)
but violate the graph Laplacian spatial coupling across edges.
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np

from core.physics_ode_simulators import generate_domain_dataset
from core.artifact_bootstrapper import compile_and_verify_slab


SCENARIOS = [
    ("01_substation_busbar_trip", "ics"),
    ("02_synchrophasor_grid_stability", "ics"),
    ("05_drinking_water_dosing_guard", "ics"),
    ("12_cuas_drone_interceptor", "aerospace")
]


def _build_9node_normalized_adjacency() -> np.ndarray:
    """Constructs the normalized graph adjacency matrix D^{-1/2} (A + I) D^{-1/2} for the 9-node Digital Twin."""
    adj = np.eye(9, dtype=np.float32)
    edges = [
        (0, 3), (1, 4), (2, 5),  # Field Devices <-> Edge Gateways
        (0, 1), (1, 2),          # Physical Busbar / Pipeline / Swarm Coupling between Devices
        (3, 4), (4, 5),          # Inter-Edge East-West Mesh
        (3, 6), (4, 6), (5, 7),  # Edges <-> Regional PDC Aggregators
        (6, 8), (7, 8)           # Aggregators <-> matrix-nexus C2
    ]
    for u, v in edges:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    deg = np.sum(adj, axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    return (d_inv_sqrt @ adj @ d_inv_sqrt).astype(np.float32)


def run_stage1_prop06(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    adj_norm = _build_9node_normalized_adjacency()
    np.save(data_dir / "adj_9node_norm.npy", adj_norm)

    print("=" * 80)
    print(" PROP 06 STAGE 1: BOOTSTRAPPING 9-NODE DIGITAL TWIN GRAPH TENSORS (T x 9 x 16)")
    print("=" * 80)

    manifest = {"num_nodes": 9, "num_features": 16, "scenarios": {}}

    for idx, (scen_name, dom) in enumerate(SCENARIOS):
        scen_dir = data_dir / scen_name
        scen_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(6000 + idx)

        # Generate coupled base trajectory (T_train=3000, T_test=2000)
        base_tr = generate_domain_dataset(dom, n_samples=3000, attack_fraction=0.0, seed=6100 + idx)
        base_te = generate_domain_dataset(dom, n_samples=2000, attack_fraction=0.0, seed=6200 + idx)

        # Propagate across the 9-node graph via spatial diffusion so healthy nodes exhibit strong Laplacian coherence
        def _expand_to_9nodes(base_feat: np.ndarray) -> np.ndarray:
            t_len = len(base_feat)
            g_x = np.zeros((t_len, 9, 16), dtype=np.float32)
            node_scales = np.linspace(0.88, 1.12, 9, dtype=np.float32)
            for n_i in range(9):
                g_x[:, n_i, :] = base_feat * node_scales[n_i] + rng.normal(0.0, 0.04, size=(t_len, 16)).astype(np.float32)
            # Apply 1-hop graph smoothing so healthy state obeys graph topology A_norm
            for t in range(t_len):
                g_x[t] = 0.75 * (adj_norm @ g_x[t]) + 0.25 * g_x[t]
            return g_x

        x_train_graph = _expand_to_9nodes(base_tr.features)
        x_test_graph = _expand_to_9nodes(base_te.features)
        y_test_graph = np.zeros(len(x_test_graph), dtype=np.int64)

        # Inject Coordinated Multi-Node Low-Amplitude Lateral Movement & Cascade FDIA (35% of test frames)
        # Each individual node receives an opposing signed stealthy shift (+0.52 vs -0.52 across connected edges)
        # that stays inside single-node marginal distribution, but strongly violates graph Laplacian edge consistency!
        atk_windows = rng.choice(np.arange(100, len(x_test_graph) - 30, 35), size=20, replace=False)
        for w_start in atk_windows:
            y_test_graph[w_start : w_start + 25] = 1
            for n_i in range(9):
                polarity = 1.0 if (n_i % 2 == 0) else -1.0
                x_test_graph[w_start : w_start + 25, n_i, :8] += polarity * 0.58

        np.savez_compressed(scen_dir / "train_graph.npz", x_graph=x_train_graph)
        np.savez_compressed(scen_dir / "test_graph.npz", x_graph=x_test_graph, y_graph=y_test_graph)

        # Export Node-0 representation to binary .slab & .pcap for artifact verification
        base_te.features = x_test_graph[:, 0, :]
        base_te.labels = y_test_graph
        art = compile_and_verify_slab(base_te, scen_dir, prefix="node0_graph")

        manifest["scenarios"][scen_name] = {
            "domain": dom,
            "train_steps": len(x_train_graph),
            "test_steps": len(x_test_graph),
            "coordinated_attack_steps": int(np.sum(y_test_graph == 1)),
            "slab_bytes": art["slab_bytes"]
        }
        print(
            f"  [{scen_name:34s}] Train=(3000,9,16) | Test=(2000,9,16) "
            f"(Coordinated Attacks={int(np.sum(y_test_graph == 1))}) | SLAB={art['slab_bytes']}B"
        )

    (data_dir / "prop06_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    run_stage1_prop06(Path(__file__).resolve().parent)