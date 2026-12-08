"""Tests for topology.py and metrics.py."""

from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path

import networkx as nx

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from metrics import (
    compute_gray_mapping_metrics,
    compute_hops_saved_distribution,
    compute_metrics,
    compute_polar_degradation,
)
from topology import (
    active_subgraph,
    apply_polar_shutoff,
    build_deg5_staggered,
    build_deg5_uni,
    build_deg6_alt,
    build_hypercube,
    build_torus,
    diagonal_partner_staggered,
)


def _exact_bisection_width(G: nx.Graph) -> int:
    """Exact bisection width by brute force (small graphs only)."""
    nodes = list(G.nodes())
    half = len(nodes) // 2
    first = nodes[0]
    best = 10**9
    for comb in itertools.combinations(nodes[1:], half - 1):
        side_a = {first, *comb}
        cut = sum(1 for u, v in G.edges() if (u in side_a) != (v in side_a))
        if cut < best:
            best = cut
    return best


class TestTopologyBuilders(unittest.TestCase):
    def test_torus_regularity_and_edge_types(self) -> None:
        for P, S in [(4, 4), (6, 8), (12, 12)]:
            G = build_torus(P, S)
            self.assertEqual(G.number_of_nodes(), P * S)
            self.assertEqual(G.number_of_edges(), 2 * P * S)
            self.assertEqual(set(dict(G.degree()).values()), {4})
            types = {d["link_type"] for _, _, d in G.edges(data=True)}
            self.assertEqual(types, {"intra", "inter"})

    def test_deg5_staggered_regularity_and_involution(self) -> None:
        for P, S in [(4, 4), (6, 6), (8, 12), (16, 16)]:
            G = build_deg5_staggered(P, S)
            self.assertEqual(G.number_of_nodes(), P * S)
            self.assertEqual(G.number_of_edges(), 5 * P * S // 2)
            self.assertEqual(set(dict(G.degree()).values()), {5})

            # partner lookup is an involution and matches every diagonal edge
            diag_edges = {frozenset((u, v)) for u, v, d in G.edges(data=True) if d["link_type"] == "diag"}
            self.assertEqual(len(diag_edges), (P * S) // 2)
            for p in range(P):
                for s in range(S):
                    partner = diagonal_partner_staggered(p, s, P, S)
                    self.assertEqual(diagonal_partner_staggered(partner[0], partner[1], P, S), (p, s))
                    self.assertIn(frozenset(((p, s), partner)), diag_edges)

    def test_deg5_staggered_twisted_seam_involution(self) -> None:
        G = build_deg5_staggered(6, 6, phase_F=2)
        self.assertEqual(set(dict(G.degree()).values()), {5})
        for p in range(6):
            for s in range(6):
                q = diagonal_partner_staggered(p, s, 6, 6, phase_F=2)
                self.assertEqual(diagonal_partner_staggered(q[0], q[1], 6, 6, phase_F=2), (p, s))
                self.assertTrue(G.has_edge((p, s), q))

    def test_deg5_uni_and_deg6_alt_regularity(self) -> None:
        G_uni = build_deg5_uni(8, 8)
        self.assertEqual(set(dict(G_uni.degree()).values()), {5})
        self.assertEqual(G_uni.number_of_edges(), 5 * 64 // 2)

        G_6 = build_deg6_alt(8, 8)
        self.assertEqual(set(dict(G_6.degree()).values()), {6})
        self.assertEqual(G_6.number_of_edges(), 6 * 64 // 2)

    def test_polar_shutoff_preserves_intra_links(self) -> None:
        G = build_deg5_staggered(8, 8)
        Gp = apply_polar_shutoff(G, polar_slots={2, 6}, remove_edges=False)
        for u, v, data in Gp.edges(data=True):
            if data["link_type"] == "intra":
                self.assertTrue(data["active"])
            else:
                touches_polar = (u[1] in {2, 6}) or (v[1] in {2, 6})
                self.assertEqual(data["active"], not touches_polar)

        H = active_subgraph(Gp)
        self.assertTrue(nx.is_connected(H))
        self.assertEqual(min(dict(H.degree()).values()), 2)  # Polar satellites retain 2 intra-plane links


class TestMetricsAndMapping(unittest.TestCase):
    def test_symmetry_shortcut_matches_full_apsp(self) -> None:
        for fn in (build_torus, build_deg5_uni, build_deg5_staggered, build_deg6_alt):
            G = fn(8, 8)
            m = compute_metrics(G)
            exact_d = nx.diameter(G)
            exact_avg = nx.average_shortest_path_length(G)
            self.assertEqual(m["D"], exact_d)
            self.assertAlmostEqual(m["D_avg"], exact_avg, places=4)
            # formulas from Lecture 3
            self.assertAlmostEqual(m["Q"], exact_avg * m["N"] / m["E"], places=4)
            self.assertEqual(m["C3"], m["N"] * m["S"] * m["D"])
            self.assertEqual(m["C2"], m["N"] * m["S"])
            self.assertEqual(m["C1"], m["E"])

    def test_exact_bisection_width_n16_and_uni_parity(self) -> None:
        for fn in (build_torus, build_deg5_uni, build_deg5_staggered, build_deg6_alt):
            G = fn(4, 4)
            m = compute_metrics(G)
            self.assertEqual(m["G_bisection"], _exact_bisection_width(G))

        # uni-dir: no straight diagonal-free cut when P % 4 != 0 (found with MILP)
        self.assertIsNone(compute_metrics(build_deg5_uni(6, 6))["G_bisection"])
        self.assertIsNone(compute_metrics(build_deg5_uni(30, 30))["G_bisection"])
        self.assertEqual(compute_metrics(build_deg5_uni(8, 8))["G_bisection"], 16)
        self.assertEqual(compute_metrics(build_deg5_staggered(6, 6))["G_bisection"], 18)

    def test_hops_saved_distribution_900(self) -> None:
        df = compute_hops_saved_distribution(30, 30)
        self.assertEqual(int(df["satellite_pairs"].sum()), 900 * 899 // 2)
        self.assertTrue((df["hops_saved"] >= 0).all())
        improved_pct = df[df["hops_saved"] > 0]["share_pct"].sum()
        self.assertAlmostEqual(improved_pct, 87.4, delta=0.1)

    def test_staggered_beats_torus_and_uni(self) -> None:
        for side in (4, 8, 12, 16, 30):
            m_torus = compute_metrics(build_torus(side, side))
            m_uni = compute_metrics(build_deg5_uni(side, side))
            m_stag = compute_metrics(build_deg5_staggered(side, side))

            self.assertLess(m_stag["D"], m_torus["D"])
            self.assertLess(m_stag["D_avg"], m_torus["D_avg"])
            self.assertLess(m_stag["D_avg"], m_uni["D_avg"])
            self.assertLess(m_stag["Q"], m_torus["Q"])
            self.assertLess(m_stag["SD"], m_torus["SD"])
            self.assertLess(m_stag["C3"], m_torus["C3"])
            self.assertGreater(m_stag["G_bisection"], m_torus["G_bisection"])
            if m_uni["G_bisection"] is not None:
                self.assertGreater(m_stag["G_bisection"], m_uni["G_bisection"])

    def test_hypercube_metrics(self) -> None:
        for k in (4, 6):
            G = build_hypercube(k)
            m = compute_metrics(G)
            self.assertEqual(m["N"], 1 << k)
            self.assertEqual(m["S"], k)
            self.assertEqual(m["D"], k)
            self.assertAlmostEqual(m["D_avg"], nx.average_shortest_path_length(G), places=4)
            self.assertEqual(m["G_bisection"], 1 << (k - 1))

    def test_gray_code_mapping_dilations(self) -> None:
        for side in (4, 8):
            m_t = compute_gray_mapping_metrics(build_torus(side, side))
            self.assertEqual(m_t["expansion"], 1.0)
            self.assertEqual(m_t["base_dilation"], 1)
            self.assertEqual(m_t["max_dilation"], 1)
            self.assertEqual(m_t["max_congestion"], 1)

            m_s = compute_gray_mapping_metrics(build_deg5_staggered(side, side))
            self.assertEqual(m_s["expansion"], 1.0)
            self.assertEqual(m_s["base_dilation"], 1)
            self.assertEqual(m_s["diag_dilation"], 2)
            self.assertEqual(m_s["max_dilation"], 2)
            self.assertLessEqual(m_s["max_congestion"], 2)

    def test_polar_degradation_dataframe(self) -> None:
        df = compute_polar_degradation(8, 8)
        self.assertFalse(df.empty)
        # Network stays connected even with 3 polar slots per pole (intra-plane rings bridge the poles)
        self.assertTrue((df["components"] == 1).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
