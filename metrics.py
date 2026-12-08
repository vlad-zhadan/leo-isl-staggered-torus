"""Topology metrics (Lecture 3 formulas), Gray-code mapping and Chapter 1 figures.

Cost is reported three ways and never mixed: C1 = E, C2 = N*S, C3 = N*S*D.
Traffic Q = D_avg * N / E.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from topology import (
    active_subgraph,
    apply_polar_shutoff,
    build_deg5_staggered,
    build_deg5_uni,
    build_deg6_alt,
    build_hypercube,
    build_torus,
)

# results go next to the code folder if it exists (coursework layout), otherwise into ./results
_HERE = Path(__file__).resolve().parent
RESULTS_DIR = str(_HERE.parent / "results" if (_HERE.parent / "results").is_dir() else _HERE / "results")


def _bisection_width(G: nx.Graph) -> int | None:
    """Closed-form bisection width for the tori used here and for Q_k."""
    kind = G.graph.get("kind")
    if kind == "hypercube":
        k = G.graph["k"]
        return 1 << (k - 1)

    P = G.graph.get("P")
    S = G.graph.get("S")
    if P is None or S is None:
        return None
    if G.graph.get("polar_nodes"):
        return None  # polar caps break the symmetry, no closed form

    if kind == "torus":
        return 2 * min(P, S)
    if kind == "deg5_uni":
        # a straight cut through two diagonal-free boundaries exists only if P % 4 == 0;
        # otherwise the best cut is a staircase (checked with MILP for 6x6 and 10x10)
        return min(2 * S, 3 * P) if (P % 4 == 0) else None
    if kind == "deg5_staggered":
        # each boundary is crossed by 1.5*S (planes) or 1.5*P (slots) edges
        return 3 * min(P, S)
    if kind == "deg6_alt":
        # 2*S or 2*P edges per boundary
        return 4 * min(P, S)
    return None


def _exact_diameter_and_avg(G: nx.Graph) -> tuple[int, float]:
    """Exact D and average distance; periodic tori need BFS from 4 parity classes only."""
    n = G.number_of_nodes()
    if n <= 1:
        return 0, 0.0
    if not nx.is_connected(G):
        return -1, float("nan")

    kind = G.graph.get("kind")
    phase_F = G.graph.get("phase_F", 0)
    is_polar = bool(G.graph.get("polar_nodes"))

    if kind == "hypercube" and not is_polar:
        k = G.graph["k"]
        # Q_k: D = k, D_avg = k * 2^(k-1) / (2^k - 1)
        return k, (k * (1 << (k - 1))) / ((1 << k) - 1)

    if kind in ("torus", "deg5_uni", "deg5_staggered", "deg6_alt") and phase_F == 0 and not is_polar:
        # shifts by 2 don't change the graph, so 4 parity classes are enough
        reps = [(0, 0)] if kind == "torus" else [(0, 0), (0, 1), (1, 0), (1, 1)]
        max_d = 0
        avg_sum = 0.0
        for r in reps:
            sp = nx.single_source_shortest_path_length(G, r)
            max_d = max(max_d, max(sp.values()))
            avg_sum += sum(sp.values()) / (n - 1)
        return max_d, avg_sum / len(reps)

    max_d = 0
    total_dist = 0
    for u in G.nodes():
        sp = nx.single_source_shortest_path_length(G, u)
        max_d = max(max_d, max(sp.values()))
        total_dist += sum(sp.values())
    return max_d, total_dist / (n * (n - 1))


def compute_metrics(G: nx.Graph) -> dict:
    """S, D, D_avg, Q, SD, C1-C3, L and G for the active part of G."""
    H = active_subgraph(G)
    n = H.number_of_nodes()
    e = H.number_of_edges()
    degs = [d for _, d in H.degree()]
    s_max = max(degs) if degs else 0
    l_min = min(degs) if degs else 0

    connected = nx.is_connected(H)
    if connected:
        d_max, d_avg = _exact_diameter_and_avg(H)
        q_traffic = (d_avg * n / e) if e > 0 else float("nan")
        sd = s_max * d_max
        c3 = n * d_max * s_max
    else:
        d_max, d_avg, q_traffic, sd, c3 = -1, float("nan"), float("nan"), -1, -1

    return {
        "name": G.graph.get("name", "Graph"),
        "kind": G.graph.get("kind", "custom"),
        "N": n,
        "E": e,
        "S": s_max,
        "D": d_max,
        "D_avg": round(d_avg, 4) if not math.isnan(d_avg) else float("nan"),
        "Q": round(q_traffic, 4) if not math.isnan(q_traffic) else float("nan"),
        "SD": sd,
        "C1": e,
        "C2": n * s_max,
        "C3": c3,
        "L": l_min,
        "G_bisection": _bisection_width(H),
        "connected": connected,
    }


def gray_code(x: int) -> int:
    """Binary reflected Gray code."""
    return x ^ (x >> 1)


def compute_gray_mapping_metrics(G: nx.Graph) -> dict:
    """Map a P x S torus (powers of two) to Q_{a+b}: phi(p, s) = gray(p) || gray(s).

    Returns expansion, dilation and edge congestion.
    """
    P = G.graph["P"]
    S = G.graph["S"]
    if (P & (P - 1)) != 0 or (S & (S - 1)) != 0:
        raise ValueError(f"Gray-code hypercube mapping requires powers of two, got P={P}, S={S}")

    a = P.bit_length() - 1
    b = S.bit_length() - 1
    k = a + b
    n_cube = 1 << k

    phi = {(p, s): (gray_code(p) << b) | gray_code(s) for p in range(P) for s in range(S)}
    if len(set(phi.values())) != G.number_of_nodes():
        raise RuntimeError("Gray-code mapping failed bijection check")

    base_dilations: list[int] = []
    diag_dilations: list[int] = []
    edge_load: Counter[tuple[int, int]] = Counter()

    for u, v, data in G.edges(data=True):
        hu, hv = phi[u], phi[v]
        xor_val = hu ^ hv
        dist = xor_val.bit_count()

        if data.get("link_type") == "diag":
            diag_dilations.append(dist)
        else:
            base_dilations.append(dist)

        # walk the hypercube flipping the differing bits, high to low
        curr = hu
        for bit in range(k - 1, -1, -1):
            if (xor_val >> bit) & 1:
                nxt = curr ^ (1 << bit)
                e_key = (curr, nxt) if curr < nxt else (nxt, curr)
                edge_load[e_key] += 1
                curr = nxt

    all_dilations = base_dilations + diag_dilations
    return {
        "name": G.graph.get("name", ""),
        "kind": G.graph.get("kind", ""),
        "P": P,
        "S": S,
        "N": G.number_of_nodes(),
        "hypercube_dim": k,
        "expansion": round(n_cube / G.number_of_nodes(), 4),
        "base_dilation": max(base_dilations) if base_dilations else 0,
        "diag_dilation": max(diag_dilations) if diag_dilations else 0,
        "max_dilation": max(all_dilations) if all_dilations else 0,
        "avg_dilation": round(sum(all_dilations) / len(all_dilations), 4) if all_dilations else 0.0,
        "max_congestion": max(edge_load.values()) if edge_load else 0,
    }


def _polar_slot_set(S: int, slots_per_pole: int) -> set[int]:
    """Slots of the north and south polar caps (centred at S/4 and 3S/4)."""
    if slots_per_pole <= 0:
        return set()
    north_center = S // 4
    south_center = (3 * S) // 4
    half = slots_per_pole // 2
    slots: set[int] = set()
    for center in (north_center, south_center):
        for offset in range(-half, slots_per_pole - half):
            slots.add((center + offset) % S)
    return slots


def compute_polar_degradation(P: int = 12, S: int = 12) -> pd.DataFrame:
    """Metrics while the polar caps grow."""
    rows = []
    builders = [
        ("torus", build_torus),
        ("deg5_uni", build_deg5_uni),
        ("deg5_staggered", build_deg5_staggered),
    ]
    for slots_per_pole in (0, 1, 2, 3):
        polar_slots = _polar_slot_set(S, slots_per_pole)
        polar_pct = round(100.0 * len(polar_slots) / S, 1)
        for kind, fn in builders:
            G = fn(P, S)
            total_edges = G.number_of_edges()
            Gp = apply_polar_shutoff(G, polar_slots=polar_slots, remove_edges=False)
            m = compute_metrics(Gp)
            H = active_subgraph(Gp)
            rows.append(
                {
                    "P": P,
                    "S": S,
                    "N": P * S,
                    "kind": kind,
                    "name": G.graph["name"],
                    "slots_per_pole": slots_per_pole,
                    "polar_slot_pct": polar_pct,
                    "active_edges": m["E"],
                    "disabled_edge_pct": round(100.0 * (total_edges - m["E"]) / total_edges, 1),
                    "L_min_deg": m["L"],
                    "D": m["D"],
                    "D_avg": m["D_avg"],
                    "Q": m["Q"],
                    "components": nx.number_connected_components(H),
                }
            )
    return pd.DataFrame(rows)


def compute_hops_saved_distribution(P: int = 30, S: int = 30) -> pd.DataFrame:
    """Histogram of d_torus - d_staggered over all unordered pairs."""
    G_t = build_torus(P, S)
    G_s = build_deg5_staggered(P, S)
    N = P * S
    reps = [(0, 0), (0, 1), (1, 0), (1, 1)]
    class_size = N // len(reps)

    ordered_counts: Counter[int] = Counter()
    for r in reps:
        sp_t = nx.single_source_shortest_path_length(G_t, r)
        sp_s = nx.single_source_shortest_path_length(G_s, r)
        for v in G_t.nodes():
            if v == r:
                continue
            saved = sp_t[v] - sp_s[v]
            ordered_counts[saved] += class_size

    rows = []
    total_unordered = N * (N - 1) // 2
    for saved in sorted(ordered_counts):
        # ordered pairs -> unordered
        pairs = ordered_counts[saved] // 2
        rows.append(
            {
                "hops_saved": saved,
                "satellite_pairs": pairs,
                "share_pct": round(100.0 * pairs / total_unordered, 2),
            }
        )
    return pd.DataFrame(rows)


def _draw_4x4_panel(
    ax: plt.Axes,
    G: nx.Graph,
    highlight_path: list[tuple[int, int]],
    path_label: str,
    title: str,
) -> None:
    """One 4x4 panel with wrap stubs and a highlighted packet path."""
    P, S = 4, 4
    pos = {(p, s): (s * 1.6, (P - 1 - p) * 1.45) for p in range(P) for s in range(S)}
    hl_edges = {frozenset((u, v)) for u, v in zip(highlight_path[:-1], highlight_path[1:])}
    hl_nodes = set(highlight_path)

    # edges and wrap stubs
    stub_len = 0.42
    for u, v, data in G.edges(data=True):
        (p1, s1), (p2, s2) = u, v
        ltype = data["link_type"]
        ekey = frozenset((u, v))
        is_hl = ekey in hl_edges

        dp = abs(p1 - p2)
        ds = abs(s1 - s2)
        is_wrap = (dp > 1) or (ds > 1)

        if is_hl:
            color, lw, alpha, z = "#c0392b", 3.6, 1.0, 4
        elif ltype == "intra":
            color, lw, alpha, z = "#7f8c8d", 1.3, 0.55, 1
        elif ltype == "inter":
            color, lw, alpha, z = "#5dade2", 1.3, 0.55, 1
        else:
            color, lw, alpha, z = "#e67e22", 1.6, 0.72, 2

        if not is_wrap:
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            ax.plot([x1, x2], [y1, y2], color=color, lw=lw, alpha=alpha, zorder=z)
        else:
            for a, b in ((u, v), (v, u)):
                xa, ya = pos[a]
                # step direction: slot -> +x, plane -> -y
                ddp = (b[0] - a[0]) % P
                if ddp > P // 2:
                    ddp -= P
                dds = (b[1] - a[1]) % S
                if dds > S // 2:
                    dds -= S
                dx, dy = float(dds), float(-ddp)
                norm = math.hypot(dx, dy)
                if norm > 0:
                    dx, dy = dx / norm * stub_len, dy / norm * stub_len
                ax.annotate(
                    "",
                    xy=(xa + dx, ya + dy),
                    xytext=(xa, ya),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, ls="--", alpha=0.55, mutation_scale=8),
                    zorder=1,
                )

    # highlighted path
    for u, v in zip(highlight_path[:-1], highlight_path[1:]):
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=3.2, shrinkA=16, shrinkB=16, mutation_scale=14),
            zorder=5,
        )

    # nodes
    for node, (x, y) in pos.items():
        fc = "#fdebd0" if node in hl_nodes else "#ffffff"
        ec = "#c0392b" if node in hl_nodes else "#2c3e50"
        lw = 2.4 if node in hl_nodes else 1.5
        ax.scatter([x], [y], s=660, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=6)
        ax.text(x, y, f"({node[0]},{node[1]})", ha="center", va="center", fontsize=8.8, fontweight="bold", zorder=7)

    # labels
    for p in range(P):
        ax.text(-0.78, (P - 1 - p) * 1.45, f"p={p}", ha="right", va="center", fontsize=9, color="#34495e")
    for s in range(S):
        ax.text(s * 1.6, (P - 1) * 1.45 + 0.68, f"s={s}", ha="center", va="bottom", fontsize=9, color="#34495e")

    # hop count
    ax.text(
        (S - 1) * 1.6 / 2,
        -0.88,
        path_label,
        ha="center",
        va="top",
        fontsize=9.8,
        fontweight="bold",
        color="#c0392b",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fdedec", edgecolor="#c0392b", lw=1.1),
    )

    ax.set_title(title, fontsize=10.8, pad=18)
    ax.set_xlim(-1.25, (S - 1) * 1.6 + 0.75)
    ax.set_ylim(-1.35, (P - 1) * 1.45 + 1.05)
    ax.axis("off")


def plot_n16_topology(out_path: Path) -> None:
    """Fig. 1.1: +Grid vs Staggered Deg-5 for N = 16."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.8), dpi=300)

    _draw_4x4_panel(
        axes[0],
        build_torus(4, 4),
        [(0, 0), (0, 1), (1, 1)],
        "Маршрут (0,0) → (0,1) → (1,1): 2 переходи",
        "Стандартний +Grid тор (S = 4, D = 4)",
    )
    _draw_4x4_panel(
        axes[1],
        build_deg5_staggered(4, 4),
        [(0, 0), (1, 1)],
        "Маршрут (0,0) → (1,1): 1 перехід (діагональ)",
        "Запропонована Staggered Deg-5 (S = 5, D = 3)",
    )

    legend_handles = [
        plt.Line2D([0], [0], color="#7f8c8d", lw=1.6, label="Внутрішньоплощинний ISL (завжди активний)"),
        plt.Line2D([0], [0], color="#5dade2", lw=1.6, label="Міжплощинний ISL (вимк. у полярній зоні)"),
        plt.Line2D([0], [0], color="#e67e22", lw=2.0, label="Шаховий діагональний ISL (5-й термінал)"),
        plt.Line2D([0], [0], color="#c0392b", lw=3.0, label="Приклад маршруту пакета"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=True, fontsize=9)
    fig.suptitle(r"Порівняння топологій при $N = 16$ ($4 \times 4$) та скорочення шляху по діагоналі", fontsize=12, y=1.01)
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_hops_saved_900(df_saved: pd.DataFrame, out_path: Path) -> None:
    """Fig. 1.4: hops saved over all pairs, N = 900."""
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=300)

    x = df_saved["hops_saved"].to_numpy()
    y = df_saved["satellite_pairs"].to_numpy()
    colors = ["#95a5a6" if h == 0 else "#d35400" for h in x]

    bars = ax.bar(x, y, color=colors, edgecolor="#2c3e50", linewidth=0.8, width=0.72)
    for bar, val, pct in zip(bars, y, df_saved["share_pct"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(y) * 0.015,
            f"{val:,}".replace(",", " ") + f"\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#2c3e50",
        )

    improved_pct = df_saved[df_saved["hops_saved"] > 0]["share_pct"].sum()
    ax.set_title(
        f"Економія переходів у мережі Staggered Deg-5 порівняно з +Grid ($N = 900$, $30 \\times 30$)\n"
        f"Скорочення маршруту для {improved_pct:.1f}% пар (0% погіршень)",
        fontsize=10.8,
        pad=12,
    )
    ax.set_xlabel("Кількість зекономлених переходів")
    ax.set_ylabel("Кількість пар супутників")
    ax.set_xticks(x)
    ax.set_ylim(0, max(y) * 1.18)
    ax.grid(True, axis="y", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_diameter_and_avg(df: pd.DataFrame, out_path: Path) -> None:
    """Fig. 1.2: D(N) and D_avg(N)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), dpi=300)

    styles = {
        "torus": ("+Grid тор (S = 4)", "#2980b9", "o", "-"),
        "deg5_uni": ("Односпрям. Deg-5 (S = 5)", "#8e44ad", "s", "--"),
        "deg5_staggered": ("Staggered Deg-5 (запроп., S = 5)", "#d35400", "D", "-"),
        "deg6_alt": ("Діагональна Deg-6 (S = 6)", "#27ae60", "^", ":"),
        "hypercube": (r"Гіперкуб $Q_k$ (теоретична межа)", "#7f8c8d", "x", "-."),
    }

    handles = []
    for kind, (label, color, marker, ls) in styles.items():
        sub = df[df["kind"] == kind].sort_values("N")
        if sub.empty:
            continue
        lw = 2.4 if kind == "deg5_staggered" else 1.7
        h0, = axes[0].plot(sub["N"], sub["D"], label=label, color=color, marker=marker, ls=ls, lw=lw, ms=5.5)
        axes[1].plot(sub["N"], sub["D_avg"], label=label, color=color, marker=marker, ls=ls, lw=lw, ms=5.5)
        handles.append(h0)

    axes[0].annotate(
        "Криві D(N) для обох Deg-5\nта Deg-6 збігаються (D = 22 при N = 900)",
        xy=(576, 18),
        xytext=(310, 11.2),
        fontsize=8.2,
        color="#2c3e50",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef9e7", edgecolor="#d35400", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#d35400", lw=1.2),
    )

    axes[0].set_title(r"Діаметр мережі $D(N)$")
    axes[0].set_xlabel(r"Кількість супутників $N$")
    axes[0].set_ylabel(r"Діаметр $D$ (переходів)")
    axes[0].grid(True, alpha=0.35)

    axes[1].set_title(r"Середній діаметр $\bar{D}(N)$")
    axes[1].set_xlabel(r"Кількість супутників $N$")
    axes[1].set_ylabel(r"Середня відстань $\bar{D}$ (переходів)")
    axes[1].grid(True, alpha=0.35)

    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=True, fontsize=8.8)
    fig.suptitle(r"Масштабування топологічних характеристик ($N \leq 900$)", fontsize=12, y=0.99)
    fig.tight_layout(rect=[0, 0.11, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_traffic_and_cost(df: pd.DataFrame, out_path: Path) -> None:
    """Fig. 1.3: Q(N) and S*D(N)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), dpi=300)

    styles = {
        "torus": ("+Grid тор (S = 4)", "#2980b9", "o", "-"),
        "deg5_uni": ("Односпрям. Deg-5 (S = 5)", "#8e44ad", "s", "--"),
        "deg5_staggered": ("Staggered Deg-5 (запроп., S = 5)", "#d35400", "D", "-"),
        "deg6_alt": ("Діагональна Deg-6 (S = 6)", "#27ae60", "^", ":"),
        "hypercube": (r"Гіперкуб $Q_k$ (теоретична межа)", "#7f8c8d", "x", "-."),
    }

    for kind, (label, color, marker, ls) in styles.items():
        sub = df[df["kind"] == kind].sort_values("N")
        if sub.empty:
            continue
        lw = 2.4 if kind == "deg5_staggered" else 1.7
        axes[0].plot(sub["N"], sub["Q"], label=label, color=color, marker=marker, ls=ls, lw=lw, ms=5.5)
        axes[1].plot(sub["N"], sub["SD"], label=label, color=color, marker=marker, ls=ls, lw=lw, ms=5.5)

    axes[0].axhline(1.0, color="#2c3e50", ls=":", lw=1.3, alpha=0.85, label=r"$Q = 1$ (ідеал, Лекція 3)")
    axes[0].set_title(r"Топологічний трафік $Q(N) = \bar{D} \cdot N / E$")
    axes[0].set_xlabel(r"Кількість супутників $N$")
    axes[0].set_ylabel(r"Топологічний трафік $Q$")
    axes[0].grid(True, alpha=0.35)
    axes[0].legend(fontsize=8.2, loc="upper left")

    axes[1].set_title(r"Мультиплікативний критерій $S \cdot D(N)$")
    axes[1].set_xlabel(r"Кількість супутників $N$")
    axes[1].set_ylabel(r"Критерій $S \cdot D$ (менше — краще)")
    axes[1].grid(True, alpha=0.35)
    axes[1].legend(fontsize=8.2, loc="upper left")

    fig.suptitle(r"Топологічний трафік та критерій ефективності $S \cdot D$ ($N \leq 900$)", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_chapter1_benchmarks(out_dir: str = RESULTS_DIR) -> dict[str, pd.DataFrame]:
    """Chapter 1: CSV tables and figures."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. metrics for N < 1000
    sizes = [4, 6, 8, 12, 16, 20, 24, 30]
    metric_rows = []
    for k_side in sizes:
        for fn in (build_torus, build_deg5_uni, build_deg5_staggered, build_deg6_alt):
            G = fn(k_side, k_side)
            metric_rows.append(compute_metrics(G))

    # hypercubes, N = 16, 64, 256, 512
    for dim in (4, 6, 8, 9):
        metric_rows.append(compute_metrics(build_hypercube(dim)))

    df_metrics = pd.DataFrame(metric_rows)
    df_metrics.to_csv(out / "ch1_metrics.csv", index=False)

    # 2. polar caps, 12x12 and 16x16
    df_polar = pd.concat(
        [compute_polar_degradation(12, 12), compute_polar_degradation(16, 16)],
        ignore_index=True,
    )
    df_polar.to_csv(out / "ch1_polar_connectivity.csv", index=False)

    # 3. Gray-code mapping
    mapping_rows = []
    for side in (4, 8, 16):
        for fn in (build_torus, build_deg5_uni, build_deg5_staggered):
            mapping_rows.append(compute_gray_mapping_metrics(fn(side, side)))
    df_mapping = pd.DataFrame(mapping_rows)
    df_mapping.to_csv(out / "ch1_gray_mapping.csv", index=False)

    # 4. hops saved, 30x30
    df_saved = compute_hops_saved_distribution(30, 30)
    df_saved.to_csv(out / "ch1_hops_saved_900.csv", index=False)

    # 5. figures
    plot_n16_topology(out / "fig1_n16_topology.png")
    plot_hops_saved_900(df_saved, out / "fig1b_hops_saved.png")
    plot_diameter_and_avg(df_metrics, out / "fig2_diameter_avg.png")
    plot_traffic_and_cost(df_metrics, out / "fig3_traffic_cost.png")

    return {
        "metrics": df_metrics,
        "polar": df_polar,
        "mapping": df_mapping,
        "hops_saved": df_saved,
    }


if __name__ == "__main__":
    results = run_chapter1_benchmarks()
    print("=== Chapter 1 Scaling Metrics (selected N) ===")
    df_m = results["metrics"]
    print(
        df_m[df_m["N"].isin([16, 64, 144, 256, 400, 900])][
            ["N", "kind", "E", "S", "D", "D_avg", "Q", "SD", "C3", "L", "G_bisection"]
        ].to_string(index=False)
    )
    print("\n=== Gray-Code Mapping Metrics ===")
    print(results["mapping"][["N", "kind", "hypercube_dim", "expansion", "base_dilation", "diag_dilation", "avg_dilation", "max_congestion"]].to_string(index=False))
    print("\n=== Polar Shutoff Degradation (12x12) ===")
    df_p = results["polar"]
    print(df_p[df_p["N"] == 144][["kind", "polar_slot_pct", "disabled_edge_pct", "L_min_deg", "D", "D_avg", "components"]].to_string(index=False))
