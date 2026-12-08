"""Coordinate routing for the satellite torus topologies.

The routing functions use only (p, s) arithmetic and the state of nearby links,
no Dijkstra or BFS (checked by a test).
  route_one_to_one - greedy coordinate routing with polar avoidance and backtracking
  route_one_to_all - broadcast over a spanning tree built from coord_parent
  route_all_to_all - round-by-round all-gather, plus personalized unicast stats
"""

from __future__ import annotations

import math
import random
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from topology import (
    active_subgraph,
    apply_polar_shutoff,
    build_deg5_staggered,
    build_deg5_uni,
    build_torus,
    diagonal_partner_staggered,
)

# results go next to the code folder if it exists (coursework layout), otherwise into ./results
_HERE = Path(__file__).resolve().parent
RESULTS_DIR = str(_HERE.parent / "results" if (_HERE.parent / "results").is_dir() else _HERE / "results")

Node = tuple[int, int]
EdgeKey = frozenset[Node]


def cyclic_delta(a: int, b: int, mod: int) -> int:
    """Shortest signed step d in (-mod/2, mod/2] with (a + d) % mod == b."""
    d = (b - a) % mod
    if d > mod // 2:
        d -= mod
    return d


def torus_manhattan(u: Node, v: Node, P: int, S: int) -> int:
    """L1 distance on a P x S torus."""
    return abs(cyclic_delta(u[0], v[0], P)) + abs(cyclic_delta(u[1], v[1], S))


def _diagonal_partner(u: Node, P: int, S: int, topology: str) -> Node | None:
    """Diagonal neighbour of u, or None for the plain torus."""
    p, s = u
    if topology == "staggered":
        return diagonal_partner_staggered(p, s, P, S)
    if topology == "uni":
        if p % 2 == 0:
            return ((p + 1) % P, (s + 1) % S)
        return ((p - 1) % P, (s - 1) % S)
    return None


def _local_active_neighbors(
    u: Node,
    P: int,
    S: int,
    topology: str,
    failed_nodes: set[Node],
    disabled_edges: set[EdgeKey],
    polar_nodes: set[Node],
) -> list[tuple[Node, str]]:
    """Working neighbours of u as (v, link_type); failed and polar-disabled links are skipped."""
    p, s = u
    candidates: list[tuple[Node, str]] = [
        ((p, (s + 1) % S), "intra"),
        ((p, (s - 1) % S), "intra"),
        (((p + 1) % P, s), "inter"),
        (((p - 1) % P, s), "inter"),
    ]
    diag = _diagonal_partner(u, P, S, topology)
    if diag is not None:
        candidates.append((diag, "diag"))

    u_polar = u in polar_nodes
    active: list[tuple[Node, str]] = []
    for v, ltype in candidates:
        if v in failed_nodes:
            continue
        if ltype in ("inter", "diag") and (u_polar or v in polar_nodes):
            continue
        if disabled_edges and frozenset((u, v)) in disabled_edges:
            continue
        active.append((v, ltype))
    return active


def _polar_exit_step_dir(s: int, S: int, p: int, polar_nodes: set[Node]) -> int:
    """+1 or -1: direction along the ring to the nearest slot outside the polar cap."""
    for dist in range(1, S // 2 + 1):
        if (p, (s + dist) % S) not in polar_nodes:
            return 1
        if (p, (s - dist) % S) not in polar_nodes:
            return -1
    return 1


def _has_aligned_diagonal(
    v: Node,
    dst: Node,
    P: int,
    S: int,
    topology: str,
    failed_nodes: set[Node],
    disabled_edges: set[EdgeKey],
    polar_nodes: set[Node],
) -> bool:
    """True if v has a working diagonal that brings it 2 steps closer to dst."""
    diag = _diagonal_partner(v, P, S, topology)
    if diag is None or diag in failed_nodes:
        return False
    if v in polar_nodes or diag in polar_nodes:
        return False
    if disabled_edges and frozenset((v, diag)) in disabled_edges:
        return False
    return torus_manhattan(diag, dst, P, S) == torus_manhattan(v, dst, P, S) - 2


def route_one_to_one(
    src: Node,
    dst: Node,
    P: int,
    S: int,
    topology: str = "staggered",
    failed_nodes: set[Node] | None = None,
    disabled_edges: set[EdgeKey] | None = None,
    polar_nodes: set[Node] | None = None,
    max_ttl: int | None = None,
) -> tuple[list[Node], bool]:
    """Route a packet from src to dst using only coordinates and nearby link states.

    Next hop, in this order:
      1. the diagonal, if it reduces |dp| + |ds| by 2;
      2. a neighbour that reduces it by 1 (stay out of polar caps while dp != 0,
         prefer a neighbour with a useful diagonal next, then the longer axis);
      3. leave the polar cap along the ring, or step around a failure;
      4. if stuck, go back one hop.
    TTL defaults to 4 * (P + S) hops. Returns (path, delivered).
    """
    failed = failed_nodes or set()
    disabled = disabled_edges or set()
    polar = polar_nodes or set()

    if src in failed or dst in failed:
        return [src], False
    if src == dst:
        return [src], True

    # 2*(P+S) was too short for a few long detours in badly damaged networks
    ttl = max_ttl if max_ttl is not None else 4 * (P + S)

    # path = every hop taken, stack = current branch (for backtracking)
    path: list[Node] = [src]
    stack: list[Node] = [src]
    visited: set[Node] = {src}

    steps = 0
    while steps < ttl:
        u = stack[-1]
        if u == dst:
            return path, True

        dp = cyclic_delta(u[0], dst[0], P)
        ds = cyclic_delta(u[1], dst[1], S)
        d0 = abs(dp) + abs(ds)

        neighbors = _local_active_neighbors(u, P, S, topology, failed, disabled, polar)
        unvisited = [(v, lt) for v, lt in neighbors if v not in visited]

        # dst is a neighbour: deliver
        for v, _ in neighbors:
            if v == dst:
                path.append(dst)
                return path, True

        chosen: Node | None = None

        if unvisited:
            # 1) diagonal shortcut
            diag_shortcuts = [
                v for v, lt in unvisited
                if lt == "diag" and torus_manhattan(v, dst, P, S) == d0 - 2
            ]
            if diag_shortcuts:
                chosen = diag_shortcuts[0]
            else:
                # 2) a step that reduces the distance by 1
                productive = [
                    (v, lt) for v, lt in unvisited
                    if torus_manhattan(v, dst, P, S) == d0 - 1
                ]
                if productive:
                    def _prod_key(item: tuple[Node, str]) -> tuple:
                        v, lt = item
                        v_dp = abs(cyclic_delta(v[0], dst[0], P))
                        v_ds = abs(cyclic_delta(v[1], dst[1], S))
                        # don't enter a polar cap while the plane still has to change
                        enters_polar_early = 1 if (v in polar and v_dp > 0) else 0
                        # look one hop ahead for a useful diagonal
                        has_diag = 0 if (
                            topology != "torus"
                            and v_dp > 0
                            and v_ds > 0
                            and _has_aligned_diagonal(v, dst, P, S, topology, failed, disabled, polar)
                        ) else 1
                        # reduce the longer axis first
                        balance = abs(v_dp - v_ds)
                        # dst in a polar cap: change plane first
                        plane_first = 0 if (dst in polar and v_dp < abs(dp)) else 1
                        return (enters_polar_early, plane_first, has_diag, balance, v_dp)

                    productive.sort(key=_prod_key)
                    chosen = productive[0][0]
                else:
                    # 3) leave the polar cap or go around a failure
                    if u in polar and dp != 0:
                        exit_dir = _polar_exit_step_dir(u[1], S, u[0], polar)
                        target_slot = (u[1] + exit_dir) % S
                        for v, lt in unvisited:
                            if lt == "intra" and v[1] == target_slot:
                                chosen = v
                                break

                    if chosen is None:
                        # closest unvisited neighbour, avoiding polar nodes and dead ends
                        def _deflect_key(item: tuple[Node, str]) -> tuple:
                            v, lt = item
                            v_d = torus_manhattan(v, dst, P, S)
                            v_polar = 1 if (v in polar and v[0] != dst[0]) else 0
                            v_exits = sum(
                                1 for w, _ in _local_active_neighbors(v, P, S, topology, failed, disabled, polar)
                                if w not in visited
                            )
                            is_dead = 1 if v_exits == 0 else 0
                            return (is_dead, v_polar, v_d, -v_exits)

                        unvisited.sort(key=_deflect_key)
                        chosen = unvisited[0][0]

            visited.add(chosen)
            stack.append(chosen)
            path.append(chosen)
            steps += 1
        else:
            # 4) dead end: go back one hop
            if len(stack) <= 1:
                return path, False
            stack.pop()
            path.append(stack[-1])
            steps += 1

    return path, (path[-1] == dst)


def coord_parent(v: Node, src: Node, P: int, S: int, topology: str = "staggered") -> Node | None:
    """Broadcast parent of v: the first hop of the fault-free route from v to src.

    The router finds shortest paths on +Grid and Staggered Deg-5, so the parent is one
    hop closer to src and the parent links form a shortest-path tree.
    """
    if v == src:
        return None
    no_fail: set[Node] = set()
    no_edges: set[EdgeKey] = set()
    nbrs = _local_active_neighbors(v, P, S, topology, no_fail, no_edges, no_fail)
    for w, _ in nbrs:
        if w == src:
            return src

    d0 = torus_manhattan(v, src, P, S)
    diag = [w for w, lt in nbrs if lt == "diag" and torus_manhattan(w, src, P, S) == d0 - 2]
    if diag:
        return diag[0]

    productive = [(w, lt) for w, lt in nbrs if torus_manhattan(w, src, P, S) == d0 - 1]

    def _key(item: tuple[Node, str]) -> tuple:
        w, _ = item
        w_dp = abs(cyclic_delta(w[0], src[0], P))
        w_ds = abs(cyclic_delta(w[1], src[1], S))
        has_diag = 0 if (
            topology != "torus"
            and w_dp > 0
            and w_ds > 0
            and _has_aligned_diagonal(w, src, P, S, topology, no_fail, no_edges, no_fail)
        ) else 1
        # same key as in route_one_to_one (no faults here)
        return (0, 1, has_diag, abs(w_dp - w_ds), w_dp)

    productive.sort(key=_key)
    return productive[0][0]


def route_one_to_all(
    src: Node,
    P: int,
    S: int,
    topology: str = "staggered",
    failed_nodes: set[Node] | None = None,
    disabled_edges: set[EdgeKey] | None = None,
    polar_nodes: set[Node] | None = None,
) -> dict:
    """Broadcast from src over the coord_parent tree, in synchronous rounds.

    Each satellite takes the message once: from its tree parent if it can, otherwise
    (failed parent, failed or polar link) from the informed neighbour closest to src.
    Without faults this is N - 1 messages in ecc(src) rounds.
    """
    failed = failed_nodes or set()
    disabled = disabled_edges or set()
    polar = polar_nodes or set()

    total_nodes = P * S - len(failed)
    if src in failed:
        return {
            "steps": 0,
            "reached_count": 0,
            "total_active_nodes": total_nodes,
            "messages_sent": 0,
            "tree_messages": 0,
            "repair_messages": 0,
            "duplicate_messages": 0,
            "delivery_ratio": 0.0,
        }

    informed: set[Node] = {src}
    waiting: set[Node] = {(p, s) for p in range(P) for s in range(S)} - failed - {src}
    steps = 0
    tree_msgs = 0
    repair_msgs = 0

    while waiting:
        received: dict[Node, Node] = {}
        for v in waiting:
            senders = [
                w for w, _ in _local_active_neighbors(v, P, S, topology, failed, disabled, polar)
                if w in informed
            ]
            if not senders:
                continue
            parent = coord_parent(v, src, P, S, topology)
            if parent in senders:
                received[v] = parent
                tree_msgs += 1
            else:
                received[v] = min(senders, key=lambda w: (torus_manhattan(w, src, P, S), w))
                repair_msgs += 1
        if not received:
            break  # the rest is cut off from src
        informed.update(received)
        waiting.difference_update(received)
        steps += 1

    return {
        "steps": steps,
        "reached_count": len(informed),
        "total_active_nodes": total_nodes,
        "messages_sent": tree_msgs + repair_msgs,
        "tree_messages": tree_msgs,
        "repair_messages": repair_msgs,
        "duplicate_messages": 0,
        "delivery_ratio": round(len(informed) / total_nodes, 4) if total_nodes > 0 else 0.0,
    }


def _exchange_round(
    have: dict[Node, int],
    links: dict[Node, list[tuple[Node, str]]],
    allowed_types: set[str],
    shells: dict[Node, list[int]],
    fallback_types: set[str] | None = None,
) -> tuple[dict[Node, int], int]:
    """One all-gather round: at most one packet per link and direction.

    Each satellite asks every neighbour for a different missing packet, nearest origin
    first. A satellite with none of the allowed links (polar cap in stage 2) uses
    fallback_types instead.
    """
    new_have = dict(have)
    transmissions = 0
    for v, nbrs in links.items():
        lacking = ~have[v]
        types = allowed_types
        if fallback_types and not any(lt in allowed_types for _, lt in nbrs):
            types = fallback_types
        offers = []
        for w, lt in nbrs:
            if lt in types:
                cand = have[w] & lacking
                if cand:
                    offers.append(cand)
        if not offers:
            continue
        offers.sort(key=lambda c: c.bit_count())
        picked = 0
        for cand in offers:
            free = cand & ~picked
            if not free:
                continue
            for shell in shells[v]:
                near = free & shell
                if near:
                    picked |= near & -near
                    transmissions += 1
                    break
        new_have[v] = have[v] | picked
    return new_have, transmissions


def _run_stage(
    have: dict[Node, int],
    links: dict[Node, list[tuple[Node, str]]],
    allowed_types: set[str],
    shells: dict[Node, list[int]],
    fallback_types: set[str] | None = None,
) -> tuple[dict[Node, int], int, int]:
    """Repeat rounds until nobody receives anything new."""
    rounds = 0
    transmissions = 0
    while True:
        have, sent = _exchange_round(have, links, allowed_types, shells, fallback_types)
        if sent == 0:
            return have, rounds, transmissions
        rounds += 1
        transmissions += sent


def route_all_to_all(
    P: int,
    S: int,
    topology: str = "staggered",
    failed_nodes: set[Node] | None = None,
    disabled_edges: set[EdgeKey] | None = None,
    polar_nodes: set[Node] | None = None,
    sample_sources: int | None = None,
    seed: int = 42,
    personalized: bool = True,
) -> dict:
    """All-to-all exchange.

    All-gather, simulated round by round:
      stage 1 - gather inside each orbital ring (S/2 rounds without faults),
      stage 2 - exchange between planes over inter (+ diagonal) links,
      stage 3 - fill-in over all links for satellites left incomplete.
    Lower bound: ceil((N - 1) / min degree).

    Personalized unicast: every pair (or a sample of sources) is routed with
    route_one_to_one; these results have the personalized_ prefix.
    """
    failed = failed_nodes or set()
    disabled = disabled_edges or set()
    polar = polar_nodes or set()

    active_nodes = [(p, s) for p in range(P) for s in range(S) if (p, s) not in failed]
    n_active = len(active_nodes)
    index = {u: i for i, u in enumerate(active_nodes)}

    # all-gather
    links = {u: _local_active_neighbors(u, P, S, topology, failed, disabled, polar) for u in active_nodes}
    have = {u: 1 << index[u] for u in active_nodes}
    max_dist = P // 2 + S // 2
    shells: dict[Node, list[int]] = {}
    for v in active_nodes:
        masks = [0] * (max_dist + 1)
        for u in active_nodes:
            masks[torus_manhattan(v, u, P, S)] |= 1 << index[u]
        shells[v] = masks
    total_tx = 0

    have, r1, tx = _run_stage(have, links, {"intra"}, shells)
    total_tx += tx
    cross_types = {"inter", "diag"} if topology != "torus" else {"inter"}
    have, r2, tx = _run_stage(have, links, cross_types, shells, fallback_types={"intra"})
    total_tx += tx
    have, r3, tx = _run_stage(have, links, {"intra", "inter", "diag"}, shells)
    total_tx += tx

    held = sum(have[u].bit_count() for u in active_nodes)
    required = n_active * n_active
    # the satellite with the fewest links needs the most rounds
    min_in_degree = min((len(links[u]) for u in active_nodes), default=0)
    lower_bound = math.ceil((n_active - 1) / min_in_degree) if min_in_degree else 0

    result = {
        "allgather_stage1_rounds": r1,
        "allgather_stage2_rounds": r2,
        "allgather_stage3_rounds": r3,
        "allgather_rounds": r1 + r2 + r3,
        "allgather_lower_bound": lower_bound,
        "allgather_transmissions": total_tx,
        "allgather_completion": round(held / required, 4) if required else 0.0,
    }

    # personalized unicast
    if personalized:
        rng = random.Random(seed)
        if sample_sources is not None and sample_sources < n_active:
            sources = rng.sample(active_nodes, sample_sources)
        else:
            sources = active_nodes

        link_load: Counter[EdgeKey] = Counter()
        pairs_delivered = 0
        total_pairs = 0
        total_hops = 0
        max_hops = 0
        for u in sources:
            for v in active_nodes:
                if u == v:
                    continue
                total_pairs += 1
                path, ok = route_one_to_one(
                    u, v, P, S,
                    topology=topology,
                    failed_nodes=failed,
                    disabled_edges=disabled,
                    polar_nodes=polar,
                )
                if ok:
                    pairs_delivered += 1
                    hops = len(path) - 1
                    total_hops += hops
                    max_hops = max(max_hops, hops)
                    for a, b in zip(path[:-1], path[1:]):
                        link_load[frozenset((a, b))] += 1

        result.update(
            {
                "personalized_sources": len(sources),
                "personalized_pairs": total_pairs,
                "personalized_delivery": round(pairs_delivered / total_pairs, 4) if total_pairs else 0.0,
                "personalized_avg_hops": round(total_hops / pairs_delivered, 4) if pairs_delivered else float("nan"),
                "personalized_max_hops": max_hops,
                "personalized_max_link_load": max(link_load.values()) if link_load else 0,
            }
        )

    return result


# --- Chapter 2 benchmarks ---

def _polar_slot_nodes(P: int, S: int, slots_per_pole: int) -> set[Node]:
    """Nodes of the polar caps centred at s = S/4 and 3S/4."""
    if slots_per_pole <= 0:
        return set()
    half = slots_per_pole // 2
    polar_slots: set[int] = set()
    for center in (S // 4, (3 * S) // 4):
        for off in range(-half, slots_per_pole - half):
            polar_slots.add((center + off) % S)
    return {(p, s) for p in range(P) for s in polar_slots}


def run_chapter2_benchmarks(out_dir: str = RESULTS_DIR, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Chapter 2: CSV tables and figures 4-5."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 1. stretch without faults (BFS only gives the reference)
    stretch_rows = []
    for side in (4, 6, 8, 12, 16, 20):
        P = S = side
        N = P * S
        for topo, builder in [("torus", build_torus), ("uni", build_deg5_uni), ("staggered", build_deg5_staggered)]:
            G = builder(P, S)
            # 4 parity classes are enough without faults
            reps = [(0, 0)] if topo == "torus" else [(0, 0), (0, 1), (1, 0), (1, 1)]
            coord_hops_list = []
            opt_hops_list = []
            delivered = 0
            total = 0
            for src in reps:
                sp = nx.single_source_shortest_path_length(G, src)
                for dst in G.nodes():
                    if dst == src:
                        continue
                    total += 1
                    path, ok = route_one_to_one(src, dst, P, S, topology=topo)
                    if ok:
                        delivered += 1
                        coord_hops_list.append(len(path) - 1)
                        opt_hops_list.append(sp[dst])

            avg_coord = sum(coord_hops_list) / len(coord_hops_list)
            avg_opt = sum(opt_hops_list) / len(opt_hops_list)
            max_coord = max(coord_hops_list)
            max_opt = max(opt_hops_list)
            stretch_rows.append(
                {
                    "N": N,
                    "P": P,
                    "S": S,
                    "topology": topo,
                    "delivery_ratio": round(delivered / total, 4),
                    "coord_avg_hops": round(avg_coord, 4),
                    "opt_avg_hops": round(avg_opt, 4),
                    "avg_stretch": round(avg_coord / avg_opt, 4),
                    "coord_max_hops": max_coord,
                    "opt_max_hops": max_opt,
                }
            )

    df_stretch = pd.DataFrame(stretch_rows)
    df_stretch.to_csv(out / "ch2_routing_stretch.csv", index=False)

    # 2. failures, 12x12
    P_ft, S_ft = 12, 12
    polar_12 = _polar_slot_nodes(P_ft, S_ft, slots_per_pole=2)  # 4 of 12 slots
    fault_rows = []
    failure_rates = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25]
    n_trials = 20
    pairs_per_trial = 200

    G_torus_base = build_torus(P_ft, S_ft)
    G_stag_base = build_deg5_staggered(P_ft, S_ft)
    all_nodes = list(G_torus_base.nodes())
    base_edges = [frozenset((u, v)) for u, v in G_torus_base.edges()]
    diag_edges = [frozenset((u, v)) for u, v, d in G_stag_base.edges(data=True) if d["link_type"] == "diag"]

    for scenario, use_polar in [("no_polar", False), ("with_polar", True)]:
        p_set = polar_12 if use_polar else set()
        polar_slot_set = {s for _, s in p_set} if p_set else None

        for p_fail in failure_rates:
            stats = {
                "torus": {"deliv": 0, "reach": 0, "total": 0, "hops": 0, "opt": 0},
                "staggered": {"deliv": 0, "reach": 0, "total": 0, "hops": 0, "opt": 0},
            }

            for trial in range(n_trials):
                t_rng = random.Random(seed * 1000 + int(p_fail * 1000) * 100 + trial)
                # same failures and pairs for both topologies
                failed_nodes = {u for u in all_nodes if t_rng.random() < p_fail * 0.5}
                failed_base_edges = {e for e in base_edges if t_rng.random() < p_fail * 0.5}
                failed_diag_edges = {e for e in diag_edges if t_rng.random() < p_fail * 0.5}

                healthy_nodes = [u for u in all_nodes if u not in failed_nodes]
                if len(healthy_nodes) < 2:
                    continue
                od_pairs = [tuple(t_rng.sample(healthy_nodes, 2)) for _ in range(pairs_per_trial)]

                for topo, G_base, disabled_edges in [
                    ("torus", G_torus_base, failed_base_edges),
                    ("staggered", G_stag_base, failed_base_edges | failed_diag_edges),
                ]:
                    G_act = apply_polar_shutoff(G_base, polar_slots=polar_slot_set, remove_edges=True)
                    G_act.remove_nodes_from(failed_nodes)
                    G_act.remove_edges_from([tuple(e) for e in disabled_edges if G_act.has_edge(*tuple(e))])

                    st = stats[topo]
                    for u, v in od_pairs:
                        st["total"] += 1
                        if nx.has_path(G_act, u, v):
                            st["reach"] += 1
                            opt_len = nx.shortest_path_length(G_act, u, v)
                        else:
                            opt_len = None

                        path, ok = route_one_to_one(
                            u, v, P_ft, S_ft,
                            topology=topo,
                            failed_nodes=failed_nodes,
                            disabled_edges=disabled_edges,
                            polar_nodes=p_set,
                        )
                        if ok:
                            st["deliv"] += 1
                            st["hops"] += len(path) - 1
                            if opt_len is not None:
                                st["opt"] += opt_len

            for topo in ("torus", "staggered"):
                st = stats[topo]
                fault_rows.append(
                    {
                        "N": P_ft * S_ft,
                        "scenario": scenario,
                        "topology": topo,
                        "failure_rate": p_fail,
                        "delivery_ratio": round(st["deliv"] / st["total"], 4) if st["total"] else 0.0,
                        "reachable_ratio": round(st["reach"] / st["total"], 4) if st["total"] else 0.0,
                        "delivery_given_reachable": round(st["deliv"] / st["reach"], 4) if st["reach"] else 0.0,
                        "avg_hops": round(st["hops"] / st["deliv"], 4) if st["deliv"] else float("nan"),
                        "avg_stretch": round(st["hops"] / st["opt"], 4) if st["opt"] else float("nan"),
                    }
                )

    df_fault = pd.DataFrame(fault_rows)
    df_fault.to_csv(out / "ch2_fault_tolerance.csv", index=False)

    # 3. broadcast and all-to-all, with and without polar caps
    coll_rows = []
    for side in (4, 6, 8, 12, 16):
        P = S = side
        N = P * S
        sample_src = None if N <= 64 else 32
        scenarios = [("fault_free", set())]
        if side >= 8:
            scenarios.append(("polar", _polar_slot_nodes(P, S, max(1, round(S * 0.125)))))
        for scenario, pol in scenarios:
            for topo in ("torus", "staggered"):
                o2a = route_one_to_all((0, 0), P, S, topology=topo, polar_nodes=pol)
                a2a = route_all_to_all(P, S, topology=topo, polar_nodes=pol, sample_sources=sample_src, seed=seed)
                coll_rows.append(
                    {
                        "N": N,
                        "topology": topo,
                        "scenario": scenario,
                        "polar_node_pct": round(100.0 * len(pol) / N, 1),
                        "o2a_steps": o2a["steps"],
                        "o2a_messages": o2a["messages_sent"],
                        "o2a_tree_messages": o2a["tree_messages"],
                        "o2a_repair_messages": o2a["repair_messages"],
                        "o2a_duplicates": o2a["duplicate_messages"],
                        "o2a_delivery": o2a["delivery_ratio"],
                        "a2a_stage1_rounds": a2a["allgather_stage1_rounds"],
                        "a2a_stage2_rounds": a2a["allgather_stage2_rounds"],
                        "a2a_stage3_rounds": a2a["allgather_stage3_rounds"],
                        "a2a_rounds": a2a["allgather_rounds"],
                        "a2a_lower_bound": a2a["allgather_lower_bound"],
                        "a2a_transmissions": a2a["allgather_transmissions"],
                        "a2a_completion": a2a["allgather_completion"],
                        "personalized_sources": a2a["personalized_sources"],
                        "personalized_delivery": a2a["personalized_delivery"],
                        "personalized_avg_hops": a2a["personalized_avg_hops"],
                        "personalized_max_hops": a2a["personalized_max_hops"],
                        "personalized_max_link_load": a2a["personalized_max_link_load"],
                    }
                )

    df_coll = pd.DataFrame(coll_rows)
    df_coll.to_csv(out / "ch2_collective_routing.csv", index=False)

    # 4. figures
    _plot_routing_stretch(df_stretch, out / "fig4_routing_stretch.png")
    _plot_fault_delivery(df_fault, out / "fig5_fault_delivery.png")

    return {
        "stretch": df_stretch,
        "fault": df_fault,
        "collective": df_coll,
    }


def _plot_routing_stretch(df: pd.DataFrame, out_path: Path) -> None:
    """Fig. 2.1: hops of the coordinate router vs the optimum."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), dpi=300)

    t_sub = df[df["topology"] == "torus"].sort_values("N")
    s_sub = df[df["topology"] == "staggered"].sort_values("N")
    u_sub = df[df["topology"] == "uni"].sort_values("N")

    axes[0].plot(t_sub["N"], t_sub["coord_avg_hops"], "o-", color="#2980b9", lw=2.0, label="+Grid (координатний)")
    axes[0].plot(u_sub["N"], u_sub["coord_avg_hops"], "s--", color="#8e44ad", lw=1.7, label="Односпрям. Deg-5 (коорд.)")
    axes[0].plot(s_sub["N"], s_sub["coord_avg_hops"], "D-", color="#d35400", lw=2.4, label="Staggered Deg-5 (коорд.)")
    axes[0].plot(s_sub["N"], s_sub["opt_avg_hops"], "x:", color="#2c3e50", lw=1.6, label="Staggered Deg-5 (оптимум BFS)")

    axes[0].set_title("Середня довжина маршруту ONE-TO-ONE")
    axes[0].set_xlabel(r"Кількість супутників $N$")
    axes[0].set_ylabel("Середня кількість переходів")
    axes[0].grid(True, alpha=0.35)
    axes[0].legend(fontsize=8.3, loc="upper left")

    axes[1].plot(t_sub["N"], t_sub["avg_stretch"], "o-", color="#2980b9", lw=2.0, label="+Grid")
    axes[1].plot(u_sub["N"], u_sub["avg_stretch"], "s--", color="#8e44ad", lw=1.8, label="Односпрям. Deg-5")
    axes[1].plot(s_sub["N"], s_sub["avg_stretch"], "D-", color="#d35400", lw=2.4, label="Staggered Deg-5 (запроп.)")
    axes[1].axhline(1.0, color="#2c3e50", ls=":", lw=1.2)

    axes[1].set_title("Коефіцієнт подовження маршруту (коорд. / оптимум)")
    axes[1].set_xlabel(r"Кількість супутників $N$")
    axes[1].set_ylabel("Коефіцієнт подовження (1,0 = оптимум)")
    axes[1].set_ylim(0.995, max(1.03, float(df["avg_stretch"].max()) + 0.008))
    axes[1].grid(True, alpha=0.35)
    axes[1].legend(fontsize=8.3, loc="upper left")

    fig.suptitle("Ефективність координатної маршрутизації ONE-TO-ONE (без відмов)", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_fault_delivery(df: pd.DataFrame, out_path: Path) -> None:
    """Fig. 2.2: delivery and hops under failures."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), dpi=300)

    specs = [
        ("no_polar", "torus", "+Grid (випадкові відмови)", "#2980b9", "o", "-"),
        ("no_polar", "staggered", "Staggered Deg-5 (випадкові відмови)", "#d35400", "D", "-"),
        ("with_polar", "torus", "+Grid (відмови + полярна зона)", "#2980b9", "o", "--"),
        ("with_polar", "staggered", "Staggered Deg-5 (відмови + полярна зона)", "#d35400", "D", "--"),
    ]

    for scen, topo, label, color, marker, ls in specs:
        sub = df[(df["scenario"] == scen) & (df["topology"] == topo)].sort_values("failure_rate")
        lw = 2.3 if topo == "staggered" else 1.7
        x_pct = sub["failure_rate"] * 100.0
        axes[0].plot(x_pct, sub["delivery_ratio"] * 100.0, label=label, color=color, marker=marker, ls=ls, lw=lw, ms=5)
        axes[1].plot(x_pct, sub["avg_hops"], label=label, color=color, marker=marker, ls=ls, lw=lw, ms=5)

    axes[0].set_title(r"Частка доставлених пакетів ($N = 144$, $12 \times 12$)")
    axes[0].set_xlabel("Сумарна частка відмов вузлів і каналів (%)")
    axes[0].set_ylabel("Доставка пакетів (%)")
    y_min = max(0.0, float(df["delivery_ratio"].min()) * 100.0 - 4.0)
    axes[0].set_ylim(y_min, 101.0)
    axes[0].grid(True, alpha=0.35)
    axes[0].legend(fontsize=8.0, loc="lower left")

    axes[1].set_title(r"Середня довжина маршруту за наявності відмов ($N = 144$)")
    axes[1].set_xlabel("Сумарна частка відмов вузлів і каналів (%)")
    axes[1].set_ylabel("Середня кількість переходів")
    axes[1].grid(True, alpha=0.35)
    axes[1].legend(fontsize=8.0, loc="upper left")

    fig.suptitle("Відмовостійкість координатної маршрутизації при відмовах і полярних розривах", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    res = run_chapter2_benchmarks()
    print("=== Chapter 2: Fault-Free ONE-TO-ONE Stretch ===")
    print(res["stretch"].to_string(index=False))
    print("\n=== Chapter 2: Fault Tolerance (12x12, with_polar) ===")
    df_f = res["fault"]
    print(df_f[df_f["scenario"] == "with_polar"].to_string(index=False))
    print("\n=== Chapter 2: Collective Routing (ONE-TO-ALL & ALL-TO-ALL) ===")
    print(res["collective"].to_string(index=False))
