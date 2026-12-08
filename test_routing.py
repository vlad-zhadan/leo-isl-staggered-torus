"""Tests for routing.py."""

from __future__ import annotations

import ast
import random
import sys
import unittest
from pathlib import Path

import networkx as nx

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from routing import (
    _polar_slot_nodes,
    coord_parent,
    route_all_to_all,
    route_one_to_all,
    route_one_to_one,
)
from topology import (
    apply_polar_shutoff,
    build_deg5_staggered,
    build_deg5_uni,
    build_torus,
)


def _assert_valid_path(tc: unittest.TestCase, G: nx.Graph, path: list[tuple[int, int]], src, dst) -> None:
    tc.assertEqual(path[0], src)
    tc.assertEqual(path[-1], dst)
    for u, v in zip(path[:-1], path[1:]):
        tc.assertTrue(G.has_edge(u, v), f"Illegal hop {u} -> {v} not in active graph")


class TestRoutingAuditAndCorrectness(unittest.TestCase):
    def test_static_audit_zero_dijkstra_in_routing_functions(self) -> None:
        """Routing functions must not call shortest-path solvers."""
        src_path = SRC_DIR / "routing.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        forbidden = {"shortest_path", "dijkstra_path", "dijkstra_path_length", "shortest_path_length", "bfs_tree", "astar_path"}
        target_funcs = {"route_one_to_one", "route_one_to_all", "route_all_to_all"}

        checked = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in target_funcs:
                checked.add(node.name)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute):
                        self.assertNotIn(sub.attr, forbidden, f"Forbidden solver '{sub.attr}' inside {node.name}")
                    if isinstance(sub, ast.Name):
                        self.assertNotIn(sub.id, forbidden, f"Forbidden solver '{sub.id}' inside {node.name}")

        self.assertEqual(checked, target_funcs)

    def test_fault_free_one_to_one_validity_and_stretch(self) -> None:
        for side in (4, 6, 8):
            for topo, builder in [("torus", build_torus), ("uni", build_deg5_uni), ("staggered", build_deg5_staggered)]:
                G = builder(side, side)
                coord_sum = 0
                opt_sum = 0
                for src in [(0, 0), (0, 1), (1, 0), (1, 1)]:
                    sp = nx.single_source_shortest_path_length(G, src)
                    for dst in G.nodes():
                        if dst == src:
                            continue
                        path, ok = route_one_to_one(src, dst, side, side, topology=topo)
                        self.assertTrue(ok, f"Failed fault-free {topo} {side}x{side}: {src}->{dst}")
                        _assert_valid_path(self, G, path, src, dst)
                        # No repeated nodes on fault-free graphs
                        self.assertEqual(len(path), len(set(path)))
                        coord_sum += len(path) - 1
                        opt_sum += sp[dst]

                if topo == "torus":
                    self.assertEqual(coord_sum, opt_sum)
                if topo == "staggered":
                    self.assertLessEqual(coord_sum / opt_sum, 1.05)

    def test_polar_zone_src_and_dst_both_inside_polar_cap(self) -> None:
        """src and dst in the same polar cap, different planes."""
        P, S = 12, 12
        polar_nodes = _polar_slot_nodes(P, S, slots_per_pole=2)  # slots {2, 3, 8, 9}
        G_act = apply_polar_shutoff(build_deg5_staggered(P, S), polar_slots={s for _, s in polar_nodes}, remove_edges=True)

        for src, dst in [((0, 3), (6, 3)), ((1, 2), (7, 9)), ((2, 8), (10, 2))]:
            self.assertIn(src, polar_nodes)
            self.assertIn(dst, polar_nodes)
            path, ok = route_one_to_one(src, dst, P, S, topology="staggered", polar_nodes=polar_nodes)
            self.assertTrue(ok, f"Polar-to-polar failed for {src}->{dst}")
            _assert_valid_path(self, G_act, path, src, dst)

    def test_dead_end_backtracking_and_isolation(self) -> None:
        P, S = 8, 8
        G = build_deg5_staggered(P, S)
        # Create a 3-sided dead-end pocket blocking direct route from (0,0) to (3,3)
        failed = {(1, 0), (1, 1), (0, 1)}
        G_act = G.copy()
        G_act.remove_nodes_from(failed)

        path, ok = route_one_to_one((0, 0), (3, 3), P, S, topology="staggered", failed_nodes=failed)
        self.assertTrue(ok)
        _assert_valid_path(self, G_act, path, (0, 0), (3, 3))

        # Completely isolate (0, 0) by failing all 5 of its neighbours
        iso_failed = set(G.neighbors((0, 0)))
        path_iso, ok_iso = route_one_to_one((0, 0), (4, 4), P, S, topology="staggered", failed_nodes=iso_failed)
        self.assertFalse(ok_iso)
        self.assertEqual(path_iso, [(0, 0)])

    def test_default_ttl_delivers_all_reachable_pairs_under_heavy_damage(self) -> None:
        """12x12, polar caps and 12.5% node failures: no reachable pair may be dropped."""
        P, S = 12, 12
        polar = _polar_slot_nodes(P, S, slots_per_pole=2)
        G_pol = apply_polar_shutoff(build_deg5_staggered(P, S), polar_slots={s for _, s in polar}, remove_edges=True)
        undelivered = 0
        reachable = 0
        for trial in range(20):
            rng = random.Random(trial)
            failed = {u for u in G_pol.nodes() if rng.random() < 0.125}
            G_act = G_pol.copy()
            G_act.remove_nodes_from(failed)
            alive = list(G_act.nodes())
            for _ in range(200):
                u, v = rng.sample(alive, 2)
                if not nx.has_path(G_act, u, v):
                    continue
                reachable += 1
                path, ok = route_one_to_one(u, v, P, S, topology="staggered", failed_nodes=failed, polar_nodes=polar)
                if not ok:
                    undelivered += 1
                else:
                    _assert_valid_path(self, G_act, path, u, v)
        self.assertGreater(reachable, 3000)
        self.assertEqual(undelivered, 0)

    def test_coord_parent_is_router_first_hop_and_one_hop_closer(self) -> None:
        for side in (4, 8, 12):
            for topo, builder in [("torus", build_torus), ("staggered", build_deg5_staggered)]:
                G = builder(side, side)
                src = (0, 0)
                dist = nx.single_source_shortest_path_length(G, src)
                for v in G.nodes():
                    if v == src:
                        self.assertIsNone(coord_parent(v, src, side, side, topo))
                        continue
                    par = coord_parent(v, src, side, side, topo)
                    self.assertTrue(G.has_edge(v, par))
                    self.assertEqual(dist[par], dist[v] - 1, f"{topo} {side}x{side}: parent of {v} is not closer")
                    path, _ = route_one_to_one(v, src, side, side, topology=topo)
                    self.assertEqual(par, path[1])

    def test_one_to_all_spanning_tree_exact_n_minus_1_messages(self) -> None:
        for side in (4, 6, 8, 12, 16):
            N = side * side
            for topo, builder in [("torus", build_torus), ("staggered", build_deg5_staggered)]:
                G = builder(side, side)
                r = route_one_to_all((0, 0), side, side, topology=topo)
                self.assertEqual(r["delivery_ratio"], 1.0)
                self.assertEqual(r["reached_count"], N)
                self.assertEqual(r["messages_sent"], N - 1)
                self.assertEqual(r["tree_messages"], N - 1)
                self.assertEqual(r["repair_messages"], 0)
                self.assertEqual(r["duplicate_messages"], 0)
                self.assertEqual(r["steps"], nx.eccentricity(G, (0, 0)))
            r_t = route_one_to_all((0, 0), side, side, topology="torus")
            r_s = route_one_to_all((0, 0), side, side, topology="staggered")
            self.assertLess(r_s["steps"], r_t["steps"])

    def test_one_to_all_faulty_and_polar_reaches_component_without_duplicates(self) -> None:
        P, S = 8, 8
        polar = _polar_slot_nodes(P, S, slots_per_pole=1)
        rng = random.Random(7)
        failed = set(rng.sample([(p, s) for p in range(P) for s in range(S) if (p, s) != (0, 0)], 5))
        r_f = route_one_to_all((0, 0), P, S, topology="staggered", failed_nodes=failed, polar_nodes=polar)
        G_act = apply_polar_shutoff(build_deg5_staggered(P, S), polar_slots={s for _, s in polar}, remove_edges=True)
        G_act.remove_nodes_from(failed)
        expected_reachable = len(nx.node_connected_component(G_act, (0, 0)))
        self.assertEqual(r_f["reached_count"], expected_reachable)
        self.assertEqual(r_f["messages_sent"], r_f["reached_count"] - 1)
        self.assertEqual(r_f["duplicate_messages"], 0)
        self.assertGreater(r_f["repair_messages"], 0)

        # Polar-only (no failures): whole constellation reached, exactly N - 1 messages
        polar12 = _polar_slot_nodes(12, 12, slots_per_pole=2)
        r_p = route_one_to_all((0, 0), 12, 12, topology="staggered", polar_nodes=polar12)
        self.assertEqual(r_p["reached_count"], 144)
        self.assertEqual(r_p["messages_sent"], 143)

    def test_all_to_all_round_by_round_allgather_completes(self) -> None:
        for side in (4, 8, 12):
            N = side * side
            res = {}
            for topo in ("torus", "staggered"):
                a = route_all_to_all(side, side, topology=topo, personalized=False)
                self.assertEqual(a["allgather_completion"], 1.0)
                self.assertEqual(a["allgather_transmissions"], N * (N - 1))  # every packet delivered once, no duplicates
                self.assertEqual(a["allgather_stage1_rounds"], side // 2)   # bidirectional ring gather
                self.assertEqual(a["allgather_stage3_rounds"], 0)           # nothing left for fill-in without faults
                self.assertGreaterEqual(a["allgather_rounds"], a["allgather_lower_bound"])
                res[topo] = a
            self.assertLess(res["staggered"]["allgather_rounds"], res["torus"]["allgather_rounds"])

        # Polar zones and node failures: every satellite still ends with every packet of its component
        polar = _polar_slot_nodes(12, 12, slots_per_pole=2)
        for topo in ("torus", "staggered"):
            a = route_all_to_all(12, 12, topology=topo, polar_nodes=polar, personalized=False)
            self.assertEqual(a["allgather_completion"], 1.0)
            self.assertEqual(a["allgather_transmissions"], 144 * 143)
        a_f = route_all_to_all(8, 8, topology="staggered", failed_nodes={(3, 3), (5, 6)}, personalized=False)
        self.assertEqual(a_f["allgather_completion"], 1.0)
        self.assertEqual(a_f["allgather_transmissions"], 62 * 61)

    def test_all_to_all_personalized_unicast_metrics(self) -> None:
        a_t = route_all_to_all(8, 8, topology="torus")
        a_s = route_all_to_all(8, 8, topology="staggered")

        self.assertEqual(a_t["personalized_delivery"], 1.0)
        self.assertEqual(a_s["personalized_delivery"], 1.0)
        self.assertLess(a_s["personalized_avg_hops"], a_t["personalized_avg_hops"])
        self.assertLess(a_s["personalized_max_link_load"], a_t["personalized_max_link_load"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
