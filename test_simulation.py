"""Physics and sanity tests for simulation.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from simulation import (
    GROUND_STATIONS,
    STATION_BY_KEY,
    PoissonFaultProcess,
    chord_min_altitude_km,
    classify_direction,
    constellation_ecef_at_time,
    fiber_latency_ms,
    geodetic_to_ecef,
    great_circle_km,
    orbital_period_s,
    select_access_satellite,
)
from topology import build_deg5_staggered, build_torus


class TestSimulationPhysicsAndSanity(unittest.TestCase):
    def test_orbital_period_and_high_latitude_shutoff_triggers(self) -> None:
        T = orbital_period_s(570.0)
        self.assertGreater(T, 5700.0)
        self.assertLess(T, 5850.0)

        fracs = []
        for t_s in (0.0, 120.0, 240.0, 900.0, 2400.0, 4500.0):
            _, latlon = constellation_ecef_at_time(t_s, P=16, S=16, altitude_km=570.0, inc_deg=70.0)
            polar = [u for u, (lat, _) in latlon.items() if abs(lat) > 60.0]
            frac = len(polar) / 256.0
            fracs.append(frac)
            self.assertGreaterEqual(frac, 0.15, f"Too few polar satellites at t={t_s}: {frac:.2%}")
            self.assertLessEqual(frac, 0.40, f"Too many polar satellites at t={t_s}: {frac:.2%}")
        mean_frac = sum(fracs) / len(fracs)
        self.assertGreater(mean_frac, 0.20)
        self.assertLess(mean_frac, 0.32)

    def test_zero_earth_occlusion_all_active_isls_full_orbit(self) -> None:
        """No active link may pass below 100 km during a full orbit (16x16, 570 km)."""
        G = build_deg5_staggered(16, 16)
        min_clearance = 1e9
        max_diag_km = 0.0
        for step in range(0, 192, 6):
            t_s = step * 30.0
            ecef, latlon = constellation_ecef_at_time(t_s, P=16, S=16, altitude_km=570.0, inc_deg=70.0)
            polar = {u for u, (lat, _) in latlon.items() if abs(lat) > 60.0}
            for u, v, data in G.edges(data=True):
                if data["link_type"] != "intra" and (u in polar or v in polar):
                    continue
                alt = chord_min_altitude_km(ecef[u], ecef[v], altitude_km=570.0)
                min_clearance = min(min_clearance, alt)
                if data["link_type"] == "diag":
                    d = float(((ecef[u] - ecef[v]) ** 2).sum() ** 0.5)
                    max_diag_km = max(max_diag_km, d)
        self.assertGreater(min_clearance, 200.0, f"ISL chord clearance below 200 km: {min_clearance:.1f} km")
        self.assertLess(max_diag_km, 4450.0, f"Max diagonal ISL unexpectedly long: {max_diag_km:.1f} km")

    def test_ground_stations_direction_and_cape_town_coverage(self) -> None:
        self.assertEqual(len(GROUND_STATIONS), 8)
        self.assertIn("Singapore", STATION_BY_KEY)
        self.assertIn("CapeTown", STATION_BY_KEY)

        kyiv = STATION_BY_KEY["Kyiv"]
        ny = STATION_BY_KEY["NewYork"]
        tokyo = STATION_BY_KEY["Tokyo"]
        sg = STATION_BY_KEY["Singapore"]
        ct = STATION_BY_KEY["CapeTown"]

        self.assertEqual(classify_direction(kyiv, ny), "east-west")
        self.assertEqual(classify_direction(kyiv, ct), "north-south")
        self.assertEqual(classify_direction(kyiv, sg), "oblique")
        self.assertEqual(classify_direction(tokyo, sg), "oblique")

        self.assertAlmostEqual(great_circle_km(kyiv, ny), 7520.0, delta=150.0)
        self.assertAlmostEqual(great_circle_km(kyiv, tokyo), 8200.0, delta=150.0)
        self.assertAlmostEqual(great_circle_km(kyiv, sg), 8850.0, delta=250.0)
        self.assertAlmostEqual(great_circle_km(kyiv, ct), 9450.0, delta=250.0)

        fib_ny = fiber_latency_ms(kyiv, ny)
        self.assertGreater(fib_ny, 42.0)
        self.assertLess(fib_ny, 58.0)

        # every station, Cape Town included, always sees a satellite
        for step in range(0, 192, 16):
            ecef, _ = constellation_ecef_at_time(step * 30.0, P=16, S=16, altitude_km=570.0, inc_deg=70.0)
            for gs in GROUND_STATIONS:
                sat, dist, met_mask = select_access_satellite(
                    geodetic_to_ecef(gs.lat_deg, gs.lon_deg), ecef, set(), min_elev_deg=15.0
                )
                self.assertIsNotNone(sat, f"No visible satellite for {gs.key} at step={step}")
                self.assertTrue(met_mask, f"{gs.key} missed 15 deg elevation mask at step={step}")
                self.assertGreater(dist, 570.0)
                self.assertLess(dist, 2600.0)

    def test_poisson_process_steady_state_rate(self) -> None:
        G_t = build_torus(8, 8)
        G_s = build_deg5_staggered(8, 8)
        nodes = list(G_t.nodes())
        base_e = [frozenset((u, v)) for u, v in G_t.edges()]
        diag_e = [frozenset((u, v)) for u, v, d in G_s.edges(data=True) if d["link_type"] == "diag"]

        fp = PoissonFaultProcess(nodes, base_e, diag_e, rho_total=0.10, dt_s=30.0, mttr_s=300.0, seed=42)
        node_fracs = []
        for _ in range(300):
            node_fracs.append(len(fp.failed_nodes) / len(nodes))
            fp.step()
        mean_frac = sum(node_fracs) / len(node_fracs)
        self.assertAlmostEqual(mean_frac, 0.05, delta=0.025)


if __name__ == "__main__":
    unittest.main(verbosity=2)
