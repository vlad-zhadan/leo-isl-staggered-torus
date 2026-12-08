"""Chapter 3: moving constellation, ground stations and random failures.

Default shell: Walker Delta 16 x 16, h = 570 km, i = 70 deg, F = 0. Inter-plane and
diagonal links are off above 60 deg latitude. One orbit is simulated in 30 s steps.
Failures follow a two-state Markov process (MTTR 300 s); both topologies get the
same random failures in each run.
"""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from routing import cyclic_delta, route_one_to_one, torus_manhattan
from topology import build_deg5_staggered, build_torus

# results go next to the code folder if it exists (coursework layout), otherwise into ./results
_HERE = Path(__file__).resolve().parent
RESULTS_DIR = str(_HERE.parent / "results" if (_HERE.parent / "results").is_dir() else _HERE / "results")

# Physical constants
R_EARTH_KM = 6371.0
MU_EARTH = 398600.4418        # km^3 / s^2
OMEGA_EARTH = 7.2921159e-5    # rad / s
C_LIGHT_KM_S = 299792.458     # km / s
FIBER_N_REFR = 1.47           # optical fiber refractive index
FIBER_TORTUOSITY = 1.30       # terrestrial cable stretch vs great-circle distance
PER_HOP_PROC_MS = 0.5         # switching / processing delay per satellite hop (ms)

Node = tuple[int, int]
EdgeKey = frozenset[Node]


@dataclass(frozen=True)
class GroundStation:
    key: str
    label_ua: str
    lat_deg: float
    lon_deg: float


GROUND_STATIONS: list[GroundStation] = [
    GroundStation("Kyiv", "Київ", 50.45, 30.52),
    GroundStation("Lviv", "Львів", 49.84, 24.03),
    GroundStation("Warsaw", "Варшава", 52.23, 21.01),
    GroundStation("London", "Лондон", 51.51, -0.13),
    GroundStation("NewYork", "Нью-Йорк", 40.71, -74.01),
    GroundStation("Tokyo", "Токіо", 35.68, 139.65),
    GroundStation("Singapore", "Сінгапур", 1.35, 103.82),
    GroundStation("CapeTown", "Кейптаун", -33.92, 18.42),
]

STATION_BY_KEY = {gs.key: gs for gs in GROUND_STATIONS}


def orbital_period_s(altitude_km: float = 570.0) -> float:
    """Period of a circular orbit, s."""
    r = R_EARTH_KM + altitude_km
    return 2.0 * math.pi * math.sqrt((r ** 3) / MU_EARTH)


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_km: float = 0.0) -> np.ndarray:
    """(lat, lon, alt) on a spherical Earth -> ECEF, km."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    r = R_EARTH_KM + alt_km
    return np.array(
        [r * math.cos(lat) * math.cos(lon), r * math.cos(lat) * math.sin(lon), r * math.sin(lat)],
        dtype=float,
    )


def great_circle_km(gs1: GroundStation, gs2: GroundStation) -> float:
    """Great-circle distance between two stations, km."""
    p1 = geodetic_to_ecef(gs1.lat_deg, gs1.lon_deg, 0.0) / R_EARTH_KM
    p2 = geodetic_to_ecef(gs2.lat_deg, gs2.lon_deg, 0.0) / R_EARTH_KM
    cos_ang = max(-1.0, min(1.0, float(np.dot(p1, p2))))
    return R_EARTH_KM * math.acos(cos_ang)


def classify_direction(gs1: GroundStation, gs2: GroundStation) -> str:
    """'east-west' (< 20 deg), 'north-south' (> 70 deg) or 'oblique', by bearing angle."""
    dlat = abs(gs1.lat_deg - gs2.lat_deg)
    dlon = abs(gs1.lon_deg - gs2.lon_deg)
    if dlon > 180.0:
        dlon = 360.0 - dlon
    mean_lat = math.radians(0.5 * (gs1.lat_deg + gs2.lat_deg))
    dlon_eff = max(1e-9, dlon * math.cos(mean_lat))
    angle_deg = math.degrees(math.atan2(dlat, dlon_eff))
    if angle_deg < 20.0:
        return "east-west"
    if angle_deg > 70.0:
        return "north-south"
    return "oblique"


def fiber_latency_ms(gs1: GroundStation, gs2: GroundStation) -> float:
    """One-way latency of the fiber model, ms."""
    d_gc = great_circle_km(gs1, gs2)
    v_fiber = C_LIGHT_KM_S / FIBER_N_REFR
    return (FIBER_TORTUOSITY * d_gc / v_fiber) * 1000.0


def constellation_ecef_at_time(
    t_s: float,
    P: int = 16,
    S: int = 16,
    altitude_km: float = 570.0,
    inc_deg: float = 70.0,
) -> tuple[dict[Node, np.ndarray], dict[Node, tuple[float, float]]]:
    """ECEF positions (km) and (lat, lon) of all satellites at time t_s."""
    r = R_EARTH_KM + altitude_km
    inc = math.radians(inc_deg)
    cos_i = math.cos(inc)
    sin_i = math.sin(inc)

    T = orbital_period_s(altitude_km)
    mean_motion = 2.0 * math.pi / T
    theta_earth = OMEGA_EARTH * t_s
    cos_e = math.cos(theta_earth)
    sin_e = math.sin(theta_earth)

    ecef: dict[Node, np.ndarray] = {}
    latlon: dict[Node, tuple[float, float]] = {}

    for p in range(P):
        raan = 2.0 * math.pi * p / P
        cos_o = math.cos(raan)
        sin_o = math.sin(raan)
        for s in range(S):
            u = 2.0 * math.pi * s / S + mean_motion * t_s
            cos_u = math.cos(u)
            sin_u = math.sin(u)

            # ECI coordinates
            x_eci = r * (cos_o * cos_u - sin_o * sin_u * cos_i)
            y_eci = r * (sin_o * cos_u + cos_o * sin_u * cos_i)
            z_eci = r * (sin_u * sin_i)

            # Rotate ECI -> ECEF by -omega_E * t
            x = x_eci * cos_e + y_eci * sin_e
            y = -x_eci * sin_e + y_eci * cos_e
            z = z_eci

            ecef[(p, s)] = np.array([x, y, z], dtype=float)
            lat = math.degrees(math.asin(max(-1.0, min(1.0, z / r))))
            lon = math.degrees(math.atan2(y, x))
            latlon[(p, s)] = (lat, lon)

    return ecef, latlon


def chord_min_altitude_km(pos_a: np.ndarray, pos_b: np.ndarray, altitude_km: float = 570.0) -> float:
    """Lowest altitude of the straight line between two satellites."""
    r = R_EARTH_KM + altitude_km
    d = float(np.linalg.norm(pos_a - pos_b))
    mid_r_sq = max(0.0, r * r - (0.5 * d) ** 2)
    return math.sqrt(mid_r_sq) - R_EARTH_KM


def _all_above_horizon_satellites(
    gs_ecef: np.ndarray,
    sat_ecef: dict[Node, np.ndarray],
    min_fallback_elev_deg: float = 5.0,
) -> list[tuple[Node, float, float]]:
    """Satellites above the fallback elevation (computed once per snapshot)."""
    g_hat = gs_ecef / np.linalg.norm(gs_ecef)
    out: list[tuple[Node, float, float]] = []
    for node, s_pos in sat_ecef.items():
        vec = s_pos - gs_ecef
        dist = float(np.linalg.norm(vec))
        sin_el = max(-1.0, min(1.0, float(np.dot(vec, g_hat)) / dist))
        elev = math.degrees(math.asin(sin_el))
        if elev > min_fallback_elev_deg:
            out.append((node, dist, elev))
    out.sort(key=lambda x: x[1])
    return out


def select_visible_satellites(
    gs_ecef: np.ndarray,
    sat_ecef: dict[Node, np.ndarray],
    failed_nodes: set[Node],
    min_elev_deg: float = 15.0,
    precomputed: list[tuple[Node, float, float]] | None = None,
) -> list[tuple[Node, float, float]]:
    """Working satellites seen at >= min_elev_deg, as (node, range_km, elev_deg).

    If all of them have failed, up to two of the highest ones above 5 deg are used.
    """
    candidates = precomputed if precomputed is not None else _all_above_horizon_satellites(gs_ecef, sat_ecef, 5.0)
    visible: list[tuple[Node, float, float]] = []
    fallback: list[tuple[Node, float, float]] = []

    for node, dist, elev in candidates:
        if node in failed_nodes:
            continue
        if elev >= min_elev_deg:
            visible.append((node, dist, elev))
        else:
            fallback.append((node, dist, elev))

    if visible:
        return visible
    fallback.sort(key=lambda x: -x[2])
    return fallback[:2]


def select_codirectional_pair(
    vis1: list[tuple[Node, float, float]],
    vis2: list[tuple[Node, float, float]],
    P: int,
    S: int,
) -> tuple[Node | None, float, Node | None, float]:
    """Entry and exit satellites with the smallest torus distance.

    Avoids pairing an ascending plane with a descending one.
    """
    if not vis1 or not vis2:
        return None, 0.0, None, 0.0

    best = min(
        ((u1, d1, u2, d2) for u1, d1, _ in vis1 for u2, d2, _ in vis2),
        key=lambda x: (torus_manhattan(x[0], x[2], P, S), x[1] + x[3]),
    )
    return best


def select_access_satellite(
    gs_ecef: np.ndarray,
    sat_ecef: dict[Node, np.ndarray],
    failed_nodes: set[Node],
    min_elev_deg: float = 15.0,
) -> tuple[Node | None, float, bool]:
    """Nearest working visible satellite (used in tests)."""
    vis = select_visible_satellites(gs_ecef, sat_ecef, failed_nodes, min_elev_deg=min_elev_deg)
    if not vis:
        return None, float("inf"), False
    u, d, el = vis[0]
    return u, d, (el >= min_elev_deg)


def path_latency_ms(
    path: list[Node],
    sat_ecef: dict[Node, np.ndarray],
    d_up_km: float,
    d_down_km: float,
) -> tuple[float, float]:
    """(latency_ms, distance_km) of a route, including up- and downlink."""
    isl_km = 0.0
    for u, v in zip(path[:-1], path[1:]):
        isl_km += float(np.linalg.norm(sat_ecef[u] - sat_ecef[v]))
    total_km = d_up_km + isl_km + d_down_km
    hops = len(path) - 1
    latency = (total_km / C_LIGHT_KM_S) * 1000.0 + hops * PER_HOP_PROC_MS
    return latency, total_km


def _ci95_halfwidth(values: list[float]) -> float:
    """Half-width of the 95% Student-t confidence interval."""
    n = len(values)
    if n < 2:
        return 0.0
    arr = np.array(values, dtype=float)
    sd = float(np.std(arr, ddof=1))
    if sd == 0.0:
        return 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return t_crit * sd / math.sqrt(n)


class PoissonFaultProcess:
    """Random failures and repairs of nodes and links (two-state Markov chain)."""

    def __init__(
        self,
        nodes: list[Node],
        base_edges: list[EdgeKey],
        diag_edges: list[EdgeKey],
        rho_total: float,
        dt_s: float = 30.0,
        mttr_s: float = 300.0,
        seed: int = 42,
    ) -> None:
        self.rng = random.Random(seed)
        self.nodes = list(nodes)
        self.base_edges = list(base_edges)
        self.diag_edges = list(diag_edges)

        # half of the outage goes to nodes, half to links
        rho_elem = min(0.45, max(0.0, rho_total * 0.5))
        self.rho_elem = rho_elem

        if rho_elem <= 0.0:
            self.p_up_to_down = 0.0
            self.p_down_to_up = 1.0
        else:
            mu = 1.0 / mttr_s
            lam = mu * rho_elem / (1.0 - rho_elem)
            factor = 1.0 - math.exp(-(lam + mu) * dt_s)
            self.p_up_to_down = (lam / (lam + mu)) * factor
            self.p_down_to_up = (mu / (lam + mu)) * factor

        # start in the steady state
        self.failed_nodes: set[Node] = {u for u in self.nodes if self.rng.random() < rho_elem}
        self.failed_base_edges: set[EdgeKey] = {e for e in self.base_edges if self.rng.random() < rho_elem}
        self.failed_diag_edges: set[EdgeKey] = {e for e in self.diag_edges if self.rng.random() < rho_elem}

    def step(self) -> None:
        """Advance one time step."""
        if self.rho_elem <= 0.0:
            return
        p_down = self.p_up_to_down
        p_up = self.p_down_to_up
        rnd = self.rng.random
        for item_list, state_set in (
            (self.nodes, self.failed_nodes),
            (self.base_edges, self.failed_base_edges),
            (self.diag_edges, self.failed_diag_edges),
        ):
            for x in item_list:
                if x in state_set:
                    if rnd() < p_up:
                        state_set.remove(x)
                else:
                    if rnd() < p_down:
                        state_set.add(x)


def run_chapter3_simulation(
    out_dir: str = RESULTS_DIR,
    P: int = 16,
    S: int = 16,
    altitude_km: float = 570.0,
    inc_deg: float = 70.0,
    polar_lat_deg: float = 60.0,
    dt_s: float = 30.0,
    n_mc_runs: int = 30,
    skip_poisson: bool = False,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Chapter 3: CSV tables and figures 6-9."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    T_orb = orbital_period_s(altitude_km)
    n_steps = int(round(T_orb / dt_s))
    times_s = [step * dt_s for step in range(n_steps)]

    gs_ecef = {gs.key: geodetic_to_ecef(gs.lat_deg, gs.lon_deg, 0.0) for gs in GROUND_STATIONS}
    city_pairs = [
        (GROUND_STATIONS[i], GROUND_STATIONS[j])
        for i in range(len(GROUND_STATIONS))
        for j in range(i + 1, len(GROUND_STATIONS))
    ]

    G_torus = build_torus(P, S)
    G_stag = build_deg5_staggered(P, S)
    all_nodes = list(G_torus.nodes())
    base_edges = [frozenset((u, v)) for u, v in G_torus.edges()]
    diag_edges = [frozenset((u, v)) for u, v, d in G_stag.edges(data=True) if d["link_type"] == "diag"]

    # orbit snapshots and visibility, computed once
    snapshots = []
    for t_s in times_s:
        ecef, latlon = constellation_ecef_at_time(t_s, P=P, S=S, altitude_km=altitude_km, inc_deg=inc_deg)
        polar_nodes = {u for u, (lat, _) in latlon.items() if abs(lat) > polar_lat_deg}
        pre_vis = {gs.key: _all_above_horizon_satellites(gs_ecef[gs.key], ecef, 5.0) for gs in GROUND_STATIONS}
        snapshots.append((t_s, ecef, latlon, polar_nodes, pre_vis))

    # 1. no random failures
    pair_records: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    both_axes_flags: dict[tuple[str, str], list[float]] = {(g1.key, g2.key): [] for g1, g2 in city_pairs}
    for gs1, gs2 in city_pairs:
        for topo in ("torus", "staggered"):
            pair_records[(gs1.key, gs2.key, topo)] = {"lat": [], "hops": [], "dist": [], "ok": []}

    ts_rows = []
    tracked_pairs = [("Kyiv", "NewYork"), ("Kyiv", "Singapore")]

    for t_s, ecef, latlon, polar_nodes, pre_vis in snapshots:
        vis_map = {
            gs.key: select_visible_satellites(gs_ecef[gs.key], ecef, set(), precomputed=pre_vis[gs.key])
            for gs in GROUND_STATIONS
        }
        for gs1, gs2 in city_pairs:
            s1, d1, s2, d2 = select_codirectional_pair(vis_map[gs1.key], vis_map[gs2.key], P, S)
            if s1 is not None and s2 is not None:
                dp = cyclic_delta(s1[0], s2[0], P)
                ds = cyclic_delta(s1[1], s2[1], S)
                both_axes_flags[(gs1.key, gs2.key)].append(1.0 if (dp != 0 and ds != 0) else 0.0)
            for topo in ("torus", "staggered"):
                rec = pair_records[(gs1.key, gs2.key, topo)]
                if s1 is None or s2 is None:
                    rec["ok"].append(0.0)
                    continue
                path, ok = route_one_to_one(s1, s2, P, S, topology=topo, polar_nodes=polar_nodes)
                rec["ok"].append(1.0 if ok else 0.0)
                if ok:
                    lat_ms, dist_km = path_latency_ms(path, ecef, d1, d2)
                    rec["lat"].append(lat_ms)
                    rec["hops"].append(float(len(path) - 1))
                    rec["dist"].append(dist_km)
                    if (gs1.key, gs2.key) in tracked_pairs:
                        ts_rows.append(
                            {
                                "time_min": round(t_s / 60.0, 2),
                                "pair": f"{gs1.key}-{gs2.key}",
                                "pair_ua": f"{gs1.label_ua} → {gs2.label_ua}",
                                "topology": topo,
                                "latency_ms": round(lat_ms, 3),
                                "hops": len(path) - 1,
                                "fiber_ms": round(fiber_latency_ms(gs1, gs2), 3),
                            }
                        )

    city_rows = []
    for gs1, gs2 in city_pairs:
        gc_km = great_circle_km(gs1, gs2)
        fib_ms = fiber_latency_ms(gs1, gs2)
        direction = classify_direction(gs1, gs2)
        ba_share = float(np.mean(both_axes_flags[(gs1.key, gs2.key)])) if both_axes_flags[(gs1.key, gs2.key)] else 0.0
        for topo in ("torus", "staggered"):
            rec = pair_records[(gs1.key, gs2.key, topo)]
            lats = np.array(rec["lat"], dtype=float)
            hops = np.array(rec["hops"], dtype=float)
            city_rows.append(
                {
                    "pair": f"{gs1.key}-{gs2.key}",
                    "pair_ua": f"{gs1.label_ua} - {gs2.label_ua}",
                    "direction": direction,
                    "great_circle_km": round(gc_km, 1),
                    "both_axes_share": round(ba_share, 4),
                    "topology": topo,
                    "delivery_ratio": round(float(np.mean(rec["ok"])), 4),
                    "mean_hops": round(float(np.mean(hops)), 3) if len(hops) else float("nan"),
                    "p95_hops": round(float(np.percentile(hops, 95)), 2) if len(hops) else float("nan"),
                    "mean_latency_ms": round(float(np.mean(lats)), 2) if len(lats) else float("nan"),
                    "p95_latency_ms": round(float(np.percentile(lats, 95)), 2) if len(lats) else float("nan"),
                    "fiber_latency_ms": round(fib_ms, 2),
                    "gain_vs_fiber_pct": round(100.0 * (fib_ms - float(np.mean(lats))) / fib_ms, 2) if len(lats) else float("nan"),
                }
            )

    df_city = pd.DataFrame(city_rows)
    df_city.to_csv(out / "ch3_city_pairs.csv", index=False)
    df_ts = pd.DataFrame(ts_rows)

    # summary by direction
    dir_rows = []
    for direction in ("oblique", "north-south", "east-west"):
        sub_t = df_city[(df_city["direction"] == direction) & (df_city["topology"] == "torus")]
        sub_s = df_city[(df_city["direction"] == direction) & (df_city["topology"] == "staggered")]
        if sub_t.empty:
            continue
        t_hops = float(sub_t["mean_hops"].mean())
        s_hops = float(sub_s["mean_hops"].mean())
        t_lat = float(sub_t["mean_latency_ms"].mean())
        s_lat = float(sub_s["mean_latency_ms"].mean())
        dir_rows.append(
            {
                "N": P * S,
                "direction": direction,
                "n_pairs": len(sub_t),
                "mean_both_axes_share": round(float(sub_t["both_axes_share"].mean()), 4),
                "torus_mean_hops": round(t_hops, 3),
                "staggered_mean_hops": round(s_hops, 3),
                "hop_gain_pct": round(100.0 * (t_hops - s_hops) / t_hops, 2) if t_hops > 0 else 0.0,
                "torus_mean_latency_ms": round(t_lat, 2),
                "staggered_mean_latency_ms": round(s_lat, 2),
                "latency_gain_pct": round(100.0 * (t_lat - s_lat) / t_lat, 2) if t_lat > 0 else 0.0,
            }
        )
    df_dir = pd.DataFrame(dir_rows)
    df_dir.to_csv(out / "ch3_direction_summary.csv", index=False)

    # 2. random failures, 30+ runs per level
    df_poisson = pd.DataFrame()
    if not skip_poisson:
        rho_levels = [0.0, 0.02, 0.05, 0.10, 0.15]
        poisson_rows = []

        for rho in rho_levels:
            runs_for_rho = 1 if rho == 0.0 else n_mc_runs
            run_metrics: dict[str, dict[str, list[float]]] = {
                "torus": {"deliv": [], "mean_hops": [], "mean_lat": [], "p95_lat": [], "cum_max_uses": []},
                "staggered": {"deliv": [], "mean_hops": [], "mean_lat": [], "p95_lat": [], "cum_max_uses": []},
            }

            for run_idx in range(runs_for_rho):
                fp = PoissonFaultProcess(
                    all_nodes, base_edges, diag_edges,
                    rho_total=rho, dt_s=dt_s, mttr_s=300.0,
                    seed=seed * 1000 + int(rho * 1000) * 100 + run_idx,
                )
                per_run = {
                    "torus": {"deliv": 0, "total": 0, "lats": [], "hops": [], "uses": Counter()},
                    "staggered": {"deliv": 0, "total": 0, "lats": [], "hops": [], "uses": Counter()},
                }

                for _, ecef, _, polar_nodes, pre_vis in snapshots:
                    vis_map = {
                        gs.key: select_visible_satellites(
                            gs_ecef[gs.key], ecef, fp.failed_nodes, precomputed=pre_vis[gs.key]
                        )
                        for gs in GROUND_STATIONS
                    }
                    for gs1, gs2 in city_pairs:
                        s1, d1, s2, d2 = select_codirectional_pair(vis_map[gs1.key], vis_map[gs2.key], P, S)
                        for topo, dis_edges in [
                            ("torus", fp.failed_base_edges),
                            ("staggered", fp.failed_base_edges | fp.failed_diag_edges),
                        ]:
                            st = per_run[topo]
                            st["total"] += 1
                            if s1 is None or s2 is None:
                                continue
                            path, ok = route_one_to_one(
                                s1, s2, P, S,
                                topology=topo,
                                failed_nodes=fp.failed_nodes,
                                disabled_edges=dis_edges,
                                polar_nodes=polar_nodes,
                            )
                            if ok:
                                st["deliv"] += 1
                                lat_ms, _ = path_latency_ms(path, ecef, d1, d2)
                                st["lats"].append(lat_ms)
                                st["hops"].append(len(path) - 1)
                                for a, b in zip(path[:-1], path[1:]):
                                    st["uses"][frozenset((a, b))] += 1

                    fp.step()

                for topo in ("torus", "staggered"):
                    st = per_run[topo]
                    lats_arr = np.array(st["lats"], dtype=float)
                    hops_arr = np.array(st["hops"], dtype=float)
                    rm = run_metrics[topo]
                    rm["deliv"].append(st["deliv"] / st["total"] if st["total"] else 0.0)
                    rm["mean_hops"].append(float(np.mean(hops_arr)) if len(hops_arr) else float("nan"))
                    rm["mean_lat"].append(float(np.mean(lats_arr)) if len(lats_arr) else float("nan"))
                    rm["p95_lat"].append(float(np.percentile(lats_arr, 95)) if len(lats_arr) else float("nan"))
                    rm["cum_max_uses"].append(float(max(st["uses"].values())) if st["uses"] else 0.0)

            for topo in ("torus", "staggered"):
                rm = run_metrics[topo]
                poisson_rows.append(
                    {
                        "N": P * S,
                        "topology": topo,
                        "outage_rho": rho,
                        "outage_pct": round(rho * 100.0, 1),
                        "n_runs": runs_for_rho,
                        "delivery_ratio": round(float(np.mean(rm["deliv"])), 5),
                        "delivery_ci95": round(_ci95_halfwidth(rm["deliv"]), 5),
                        "mean_hops": round(float(np.mean(rm["mean_hops"])), 3),
                        "mean_hops_ci95": round(_ci95_halfwidth(rm["mean_hops"]), 3),
                        "mean_latency_ms": round(float(np.mean(rm["mean_lat"])), 2),
                        "mean_latency_ci95": round(_ci95_halfwidth(rm["mean_lat"]), 2),
                        "p95_latency_ms": round(float(np.mean(rm["p95_lat"])), 2),
                        "p95_latency_ci95": round(_ci95_halfwidth(rm["p95_lat"]), 2),
                        "cumulative_max_link_uses": round(float(np.mean(rm["cum_max_uses"])), 1),
                    }
                )

        df_poisson = pd.DataFrame(poisson_rows)
        df_poisson.to_csv(out / "ch3_poisson_sweep.csv", index=False)

    # 3. figures
    _plot_latency_timeseries(df_ts, P, S, out / "fig6_latency_timeseries.png")
    if not df_poisson.empty:
        _plot_poisson_sweep(df_poisson, P, S, out / "fig7_poisson_delivery.png")

    # for the map: a snapshot where the two routes differ
    chosen_snap = snapshots[0]
    best_gain_ms = -1e9
    for snap in snapshots:
        _, ecef_i, _, pol_i, pre_i = snap
        v1 = select_visible_satellites(gs_ecef["Kyiv"], ecef_i, set(), precomputed=pre_i["Kyiv"])
        v2 = select_visible_satellites(gs_ecef["Singapore"], ecef_i, set(), precomputed=pre_i["Singapore"])
        s1, d1, s2, d2 = select_codirectional_pair(v1, v2, P, S)
        if s1 and s2:
            pt_i, ok1 = route_one_to_one(s1, s2, P, S, topology="torus", polar_nodes=pol_i)
            ps_i, ok2 = route_one_to_one(s1, s2, P, S, topology="staggered", polar_nodes=pol_i)
            if ok1 and ok2 and len(ps_i) < len(pt_i):
                lt_i, _ = path_latency_ms(pt_i, ecef_i, d1, d2)
                ls_i, _ = path_latency_ms(ps_i, ecef_i, d1, d2)
                if (lt_i - ls_i) > best_gain_ms:
                    best_gain_ms = lt_i - ls_i
                    chosen_snap = snap

    _plot_route_map(
        chosen_snap, gs_ecef, P, S, polar_lat_deg,
        out / "fig8_route_map.png",
        src_key="Kyiv",
        dst_key="Singapore",
    )
    _plot_direction_gain(df_city, P, S, out / "fig9_direction_gain.png")

    return {
        "city_pairs": df_city,
        "direction_summary": df_dir,
        "poisson": df_poisson,
        "timeseries": df_ts,
    }


def _plot_latency_timeseries(df_ts: pd.DataFrame, P: int, S: int, out_path: Path) -> None:
    """Fig. 3.2: latency over one orbit, Kyiv-New York and Kyiv-Singapore."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=300)

    for ax, (pair_key, title_ua) in zip(
        axes,
        [
            ("Kyiv-NewYork", "Схід-Захід: Київ → Нью-Йорк"),
            ("Kyiv-Singapore", "Косий напрямок: Київ → Сінгапур"),
        ],
    ):
        sub_t = df_ts[(df_ts["pair"] == pair_key) & (df_ts["topology"] == "torus")].sort_values("time_min")
        sub_s = df_ts[(df_ts["pair"] == pair_key) & (df_ts["topology"] == "staggered")].sort_values("time_min")
        fib = float(sub_t["fiber_ms"].iloc[0])

        ax.plot(sub_t["time_min"], sub_t["latency_ms"], color="#2980b9", lw=1.7, alpha=0.9, label=f"+Grid тор (сер. {sub_t['latency_ms'].mean():.1f} мс)")
        ax.plot(sub_s["time_min"], sub_s["latency_ms"], color="#d35400", lw=2.0, label=f"Staggered Deg-5 (сер. {sub_s['latency_ms'].mean():.1f} мс)")
        ax.axhline(fib, color="#27ae60", ls="--", lw=1.7, label=f"Модель оптоволокна ({fib:.1f} мс)")

        ax.set_title(title_ua)
        ax.set_xlabel("Час моделювання (хв, 1 повний оберт орбіти)")
        ax.set_ylabel("Одностороння затримка (мс)")
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=8.2, loc="upper right")

    fig.suptitle(rf"Динаміка наскрізної затримки ($N = {P*S}$, ${P}\times{S}$, $h = 570$ км, $i = 70^\circ$, $|\varphi| > 60^\circ$)", fontsize=11.5, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_poisson_sweep(df_p: pd.DataFrame, P: int, S: int, out_path: Path) -> None:
    """Fig. 3.4: delivery and latency vs outage probability."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), dpi=300)

    sub_t = df_p[df_p["topology"] == "torus"].sort_values("outage_pct")
    sub_s = df_p[df_p["topology"] == "staggered"].sort_values("outage_pct")
    max_runs = int(df_p["n_runs"].max())

    axes[0].errorbar(
        sub_t["outage_pct"], sub_t["delivery_ratio"] * 100.0, yerr=sub_t["delivery_ci95"] * 100.0,
        fmt="o-", color="#2980b9", lw=2.0, capsize=3.5, label="+Grid тор (S = 4)",
    )
    axes[0].errorbar(
        sub_s["outage_pct"], sub_s["delivery_ratio"] * 100.0, yerr=sub_s["delivery_ci95"] * 100.0,
        fmt="D-", color="#d35400", lw=2.3, capsize=3.5, label="Staggered Deg-5 (запроп., S = 5)",
    )
    axes[0].set_title(f"Частка доставлених пакетів ({max_runs} прогонів, 95% ДІ)")
    axes[0].set_xlabel(r"Ймовірність тимчасової відмови $\rho$ (%)")
    axes[0].set_ylabel("Доставка пакетів (%)")
    low_val = float((df_p["delivery_ratio"] - df_p["delivery_ci95"]).min()) * 100.0
    axes[0].set_ylim(max(0.0, low_val - 1.2), 100.4)
    axes[0].grid(True, alpha=0.35)
    axes[0].legend(fontsize=8.4, loc="lower left")

    axes[1].errorbar(
        sub_t["outage_pct"], sub_t["mean_latency_ms"], yerr=sub_t["mean_latency_ci95"],
        fmt="o-", color="#2980b9", lw=2.0, capsize=3.0, label="+Grid тор (середня)",
    )
    axes[1].errorbar(
        sub_s["outage_pct"], sub_s["mean_latency_ms"], yerr=sub_s["mean_latency_ci95"],
        fmt="D-", color="#d35400", lw=2.3, capsize=3.0, label="Staggered Deg-5 (середня)",
    )
    axes[1].errorbar(
        sub_t["outage_pct"], sub_t["p95_latency_ms"], yerr=sub_t["p95_latency_ci95"],
        fmt="o--", color="#2980b9", lw=1.4, alpha=0.78, capsize=3.0, label="+Grid тор (95-й перцентиль)",
    )
    axes[1].errorbar(
        sub_s["outage_pct"], sub_s["p95_latency_ms"], yerr=sub_s["p95_latency_ci95"],
        fmt="D--", color="#d35400", lw=1.4, alpha=0.78, capsize=3.0, label="Staggered Deg-5 (95-й перцентиль)",
    )
    axes[1].set_title(f"Наскрізна затримка по 28 парах міст ({max_runs} прогонів, 95% ДІ)")
    axes[1].set_xlabel(r"Ймовірність тимчасової відмови $\rho$ (%)")
    axes[1].set_ylabel("Одностороння затримка (мс)")
    axes[1].grid(True, alpha=0.35)
    axes[1].legend(fontsize=8.0, loc="upper left")

    fig.suptitle(rf"Відмовостійкість у пуассонівському потоці тимчасових відмов ($N = {P*S}$, $\mathrm{{MTTR}} = 300$ с)", fontsize=11.5, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_route_map(
    snapshot: tuple,
    gs_ecef: dict[str, np.ndarray],
    P: int,
    S: int,
    polar_lat_deg: float,
    out_path: Path,
    src_key: str = "Kyiv",
    dst_key: str = "Singapore",
) -> None:
    """Fig. 3.3: one snapshot where the two routes differ."""
    t_s, ecef, latlon, polar_nodes, pre_vis = snapshot
    gs_src = STATION_BY_KEY[src_key]
    gs_dst = STATION_BY_KEY[dst_key]

    v_src = select_visible_satellites(gs_ecef[gs_src.key], ecef, set(), precomputed=pre_vis[gs_src.key])
    v_dst = select_visible_satellites(gs_ecef[gs_dst.key], ecef, set(), precomputed=pre_vis[gs_dst.key])
    s_src, d_up, s_dst, d_dn = select_codirectional_pair(v_src, v_dst, P, S)

    path_t, _ = route_one_to_one(s_src, s_dst, P, S, topology="torus", polar_nodes=polar_nodes)
    path_s, _ = route_one_to_one(s_src, s_dst, P, S, topology="staggered", polar_nodes=polar_nodes)
    lat_t, _ = path_latency_ms(path_t, ecef, d_up, d_dn)
    lat_s, _ = path_latency_ms(path_s, ecef, d_up, d_dn)

    fig, ax = plt.subplots(figsize=(11.8, 5.9), dpi=300)

    ax.axhspan(polar_lat_deg, 90, color="#d6eaf8", alpha=0.45, zorder=0, label=f"Високоширотна зона вимкнення ISL (|φ| > {int(polar_lat_deg)}°)")
    ax.axhspan(-90, -polar_lat_deg, color="#d6eaf8", alpha=0.45, zorder=0)
    ax.axhline(polar_lat_deg, color="#5dade2", ls="--", lw=1.0, alpha=0.8)
    ax.axhline(-polar_lat_deg, color="#5dade2", ls="--", lw=1.0, alpha=0.8)
    ax.axhline(0, color="#bdc3c7", ls=":", lw=0.8)

    G_s = build_deg5_staggered(P, S)
    for u, v, data in G_s.edges(data=True):
        if data["link_type"] != "intra" and (u in polar_nodes or v in polar_nodes):
            continue
        lat1, lon1 = latlon[u]
        lat2, lon2 = latlon[v]
        if abs(lon1 - lon2) < 170.0:
            ax.plot([lon1, lon2], [lat1, lat2], color="#ccd1d1", lw=0.35 if P > 16 else 0.45, alpha=0.5, zorder=1)

    norm_lons = [latlon[u][1] for u in latlon if u not in polar_nodes]
    norm_lats = [latlon[u][0] for u in latlon if u not in polar_nodes]
    pol_lons = [latlon[u][1] for u in polar_nodes]
    pol_lats = [latlon[u][0] for u in polar_nodes]
    ms = 9 if P > 16 else 16
    ax.scatter(norm_lons, norm_lats, s=ms, color="#566573", alpha=0.7, zorder=2, label="Активні супутники")
    ax.scatter(pol_lons, pol_lats, s=ms + 2, color="#3498db", marker="^", alpha=0.82, zorder=2, label="Супутники у полярній зоні (лише intra-ISL)")

    def _draw_route(path: list[Node], color: str, lw: float, ls: str, label: str) -> None:
        pts_lon = [gs_src.lon_deg] + [latlon[u][1] for u in path] + [gs_dst.lon_deg]
        pts_lat = [gs_src.lat_deg] + [latlon[u][0] for u in path] + [gs_dst.lat_deg]
        first = True
        for i in range(len(pts_lon) - 1):
            if abs(pts_lon[i] - pts_lon[i + 1]) < 170.0:
                ax.plot(
                    [pts_lon[i], pts_lon[i + 1]],
                    [pts_lat[i], pts_lat[i + 1]],
                    color=color, lw=lw, ls=ls, zorder=4,
                    label=label if first else None,
                )
                first = False
        ax.scatter(pts_lon[1:-1], pts_lat[1:-1], s=42, color=color, edgecolor="white", lw=0.8, zorder=5)

    _draw_route(path_t, "#2980b9", 2.4, "--", f"+Grid маршрут: {len(path_t)-1} перех., {lat_t:.1f} мс")
    _draw_route(path_s, "#d35400", 2.8, "-", f"Staggered Deg-5: {len(path_s)-1} перех., {lat_s:.1f} мс")

    label_offsets = {
        "Kyiv": (4.0, 2.0, "left"),
        "Lviv": (-4.0, -7.5, "right"),
        "Warsaw": (-3.5, 5.0, "right"),
        "London": (-4.5, -5.5, "right"),
        "NewYork": (4.0, -4.5, "left"),
        "Tokyo": (4.0, -4.0, "left"),
        "Singapore": (4.5, -5.5, "left"),
        "CapeTown": (4.5, -4.5, "left"),
    }
    for gs in GROUND_STATIONS:
        is_end = gs.key in (src_key, dst_key)
        dx, dy, ha = label_offsets.get(gs.key, (3.0, -4.5, "left"))
        ax.scatter([gs.lon_deg], [gs.lat_deg], s=100 if is_end else 45, color="#c0392b" if is_end else "#2c3e50", marker="*", zorder=6)
        ax.text(
            gs.lon_deg + dx,
            gs.lat_deg + dy,
            gs.label_ua,
            ha=ha,
            fontsize=8.5,
            fontweight="bold" if is_end else "normal",
            color="#1a252f",
            zorder=7,
        )

    ax.set_xlim(-180, 180)
    ax.set_ylim(-85, 85)
    ax.set_xlabel("Довгота (°)")
    ax.set_ylabel("Широта (°)")
    ax.set_title(
        rf"Приклад зрізу, де маршрути відрізняються ($t = {int(t_s)}$ с, $N = {P*S}$, ${P}\times{S}$): "
        f"{gs_src.label_ua} → {gs_dst.label_ua}",
        fontsize=11.2,
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, loc="lower left", ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_direction_gain(df_city: pd.DataFrame, P: int, S: int, out_path: Path) -> None:
    """Fig. 3.1: gain by route direction."""
    t_df = df_city[df_city["topology"] == "torus"].set_index("pair")
    s_df = df_city[df_city["topology"] == "staggered"].set_index("pair")

    rows = []
    for pair in t_df.index:
        th = float(t_df.loc[pair, "mean_hops"])
        sh = float(s_df.loc[pair, "mean_hops"])
        tl = float(t_df.loc[pair, "mean_latency_ms"])
        sl = float(s_df.loc[pair, "mean_latency_ms"])
        if th < 0.8:
            continue  # skip pairs served by a single satellite
        rows.append(
            {
                "pair_ua": str(t_df.loc[pair, "pair_ua"]),
                "direction": str(t_df.loc[pair, "direction"]),
                "hop_gain_pct": 100.0 * (th - sh) / th,
                "lat_gain_pct": 100.0 * (tl - sl) / tl,
            }
        )

    order_map = {"oblique": 0, "north-south": 1, "east-west": 2}
    plot_df = pd.DataFrame(rows)
    plot_df["dir_ord"] = plot_df["direction"].map(order_map)
    plot_df = plot_df.sort_values(["dir_ord", "hop_gain_pct"], ascending=[False, True]).reset_index(drop=True)

    dir_colors = {
        "oblique": "#d35400",
        "north-south": "#27ae60",
        "east-west": "#2980b9",
    }
    dir_labels_ua = {
        "oblique": "Косі маршрути (Δp ≠ 0, Δs ≠ 0)",
        "north-south": "Північ - Південь",
        "east-west": "Схід - Захід",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.2, max(5.6, 0.34 * len(plot_df) + 1.6)), dpi=300, sharey=True)
    y = np.arange(len(plot_df))
    colors = [dir_colors[d] for d in plot_df["direction"]]

    axes[0].barh(y, plot_df["hop_gain_pct"], color=colors, edgecolor="#2c3e50", linewidth=0.6, height=0.72)
    axes[0].axvline(0, color="#2c3e50", lw=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(plot_df["pair_ua"], fontsize=8.3)
    axes[0].set_xlabel("Зменшення кількості переходів (%)")
    axes[0].set_title("Економія переходів (Staggered проти +Grid)")
    axes[0].grid(True, axis="x", alpha=0.35)

    axes[1].barh(y, plot_df["lat_gain_pct"], color=colors, edgecolor="#2c3e50", linewidth=0.6, height=0.72)
    axes[1].axvline(0, color="#2c3e50", lw=0.9)
    axes[1].set_xlabel("Зменшення затримки (%)")
    axes[1].set_title("Економія фізичної затримки (Staggered проти +Grid)")
    axes[1].grid(True, axis="x", alpha=0.35)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=dir_colors[k], edgecolor="#2c3e50", label=dir_labels_ua[k])
        for k in ("oblique", "north-south", "east-west")
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=True, fontsize=8.8)
    fig.suptitle(rf"Залежність виграшу Staggered Deg-5 від орієнтації маршруту ($N = {P*S}$, ${P}\times{S}$, без відмов)", fontsize=11.5, y=0.99)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chapter 3 LEO orbital & Poisson fault simulation.")
    parser.add_argument("--P", type=int, default=16, help="Number of orbital planes (even, default 16)")
    parser.add_argument("--S", type=int, default=16, help="Satellites per plane (even, default 16)")
    parser.add_argument("--out-dir", type=str, default=RESULTS_DIR, help="Output directory for CSVs and PNGs")
    parser.add_argument("--runs", type=int, default=30, help="Monte Carlo runs per non-zero outage level (default 30)")
    parser.add_argument("--skip-poisson", action="store_true", help="Skip Poisson sweep (run fault-free direction analysis only)")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (default 42)")
    args = parser.parse_args()

    res = run_chapter3_simulation(
        out_dir=args.out_dir,
        P=args.P,
        S=args.S,
        n_mc_runs=args.runs,
        skip_poisson=args.skip_poisson,
        seed=args.seed,
    )
    print(f"=== Chapter 3 Direction Summary ({args.P}x{args.S}, N={args.P*args.S}) ===")
    print(res["direction_summary"].to_string(index=False))

    print(f"\n=== Chapter 3 Highlight City Pairs ({args.P}x{args.S}) ===")
    df_c = res["city_pairs"]
    highlights = [
        "Kyiv-Singapore", "Tokyo-Singapore", "London-Singapore", "NewYork-CapeTown",
        "Kyiv-CapeTown", "London-CapeTown", "Kyiv-NewYork", "Kyiv-Tokyo", "London-Tokyo",
    ]
    print(
        df_c[df_c["pair"].isin(highlights)][
            ["pair", "direction", "both_axes_share", "topology", "mean_hops", "mean_latency_ms", "fiber_latency_ms", "gain_vs_fiber_pct"]
        ].to_string(index=False)
    )

    if not res["poisson"].empty:
        print(f"\n=== Chapter 3 Poisson Outage Sweep ({args.P}x{args.S}, {args.runs} MC runs, 95% CI) ===")
        print(res["poisson"].to_string(index=False))


if __name__ == "__main__":
    main()
