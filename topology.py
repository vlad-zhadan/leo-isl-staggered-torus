"""Graph builders for the satellite topologies.

Nodes are (p, s): orbital plane p and slot s inside the plane. Every edge has
link_type ("intra", "inter", "diag" or "hypercube") and active (bool).
"""

from __future__ import annotations

import networkx as nx


def _validate_dims(P: int, S: int, require_even_p: bool = False, require_even_s: bool = False) -> None:
    if P < 3 or S < 3:
        raise ValueError(f"P and S must be >= 3 to form a simple torus, got P={P}, S={S}")
    if require_even_p and P % 2 != 0:
        raise ValueError(f"P must be even for this topology, got P={P}")
    if require_even_s and S % 2 != 0:
        raise ValueError(f"S must be even for this topology, got S={S}")


def _inter_neighbor_forward(p: int, s: int, P: int, S: int, phase_F: int = 0) -> tuple[int, int]:
    """Neighbour in plane p + 1 (Walker phase shift F applied at the seam)."""
    if p + 1 < P:
        return (p + 1, s)
    return (0, (s + phase_F) % S)


def build_torus(P: int, S: int, phase_F: int = 0) -> nx.Graph:
    """+Grid torus, degree 4 (twisted torus if phase_F != 0)."""
    _validate_dims(P, S)
    name = f"+Grid Torus ({P}x{S})" if phase_F == 0 else f"Twisted Torus ({P}x{S}, F={phase_F})"
    G = nx.Graph(P=P, S=S, name=name, phase_F=phase_F, kind="torus")

    for p in range(P):
        for s in range(S):
            G.add_node((p, s), plane=p, slot=s)

    for p in range(P):
        for s in range(S):
            G.add_edge((p, s), (p, (s + 1) % S), link_type="intra", active=True)
            v_inter = _inter_neighbor_forward(p, s, P, S, phase_F)
            G.add_edge((p, s), v_inter, link_type="inter", active=True)

    return G


def build_deg5_uni(P: int, S: int, phase_F: int = 0) -> nx.Graph:
    """Degree-5 baseline: diagonals (p, s)-(p+1, s+1) from even planes only."""
    _validate_dims(P, S, require_even_p=True)
    G = build_torus(P, S, phase_F=phase_F)
    G.graph["name"] = f"Uni-dir Deg-5 ({P}x{S})"
    G.graph["kind"] = "deg5_uni"

    for p in range(0, P, 2):
        for s in range(S):
            np_idx, ns_base = _inter_neighbor_forward(p, s, P, S, phase_F)
            G.add_edge((p, s), (np_idx, (ns_base + 1) % S), link_type="diag", active=True)

    return G


def diagonal_partner_staggered(p: int, s: int, P: int, S: int, phase_F: int = 0) -> tuple[int, int]:
    """Diagonal neighbour of (p, s) in the proposed topology, O(1).

    (even p, even s) <-> (p+1, s+1)    (odd p, odd s)  <-> (p-1, s-1)
    (odd p, even s)  <-> (p+1, s-1)    (even p, odd s) <-> (p-1, s+1)
    P and S must be even (phase_F too, if used).
    """
    _validate_dims(P, S, require_even_p=True, require_even_s=True)
    if phase_F % 2 != 0:
        raise ValueError(f"phase_F must be even for Staggered Degree-5 parity matching, got F={phase_F}")

    if s % 2 == 0:
        # Forward across boundary p -> (p + 1) mod P
        ds = 1 if p % 2 == 0 else -1
        np_idx, ns_base = _inter_neighbor_forward(p, s, P, S, phase_F)
        return (np_idx, (ns_base + ds) % S)
    else:
        # Backward across boundary (p - 1) mod P <- p
        prev_p = (p - 1) % P
        ds = 1 if prev_p % 2 == 0 else -1
        if p == 0:
            # Inverse of seam shift: (s_prev + phase_F + ds) % S == s
            return (P - 1, (s - phase_F - ds) % S)
        return (prev_p, (s - ds) % S)


def build_deg5_staggered(P: int, S: int, phase_F: int = 0) -> nx.Graph:
    """Proposed topology: torus plus one diagonal per satellite.

    For even s: even p -> (p+1, s+1), odd p -> (p+1, s-1). Every node has degree 5.
    """
    _validate_dims(P, S, require_even_p=True, require_even_s=True)
    if phase_F % 2 != 0:
        raise ValueError(f"phase_F must be even for Staggered Degree-5, got F={phase_F}")

    G = build_torus(P, S, phase_F=phase_F)
    G.graph["name"] = f"Staggered Deg-5 ({P}x{S})"
    G.graph["kind"] = "deg5_staggered"

    for p in range(P):
        for s in range(0, S, 2):
            partner = diagonal_partner_staggered(p, s, P, S, phase_F=phase_F)
            G.add_edge((p, s), partner, link_type="diag", active=True)

    return G


def build_deg6_alt(P: int, S: int, phase_F: int = 0) -> nx.Graph:
    """Degree-6 baseline: a diagonal from every node, direction alternating by plane."""
    _validate_dims(P, S, require_even_p=True)
    G = build_torus(P, S, phase_F=phase_F)
    G.graph["name"] = f"Deg-6 Alt ({P}x{S})"
    G.graph["kind"] = "deg6_alt"

    for p in range(P):
        ds = 1 if p % 2 == 0 else -1
        for s in range(S):
            np_idx, ns_base = _inter_neighbor_forward(p, s, P, S, phase_F)
            G.add_edge((p, s), (np_idx, (ns_base + ds) % S), link_type="diag", active=True)

    return G


def build_hypercube(k: int) -> nx.Graph:
    """Hypercube Q_k with nodes 0 .. 2^k - 1."""
    if k < 1:
        raise ValueError(f"Hypercube dimension k must be >= 1, got k={k}")
    G = nx.Graph(k=k, name=f"Hypercube Q_{k}", kind="hypercube")
    n = 1 << k
    for u in range(n):
        G.add_node(u)
    for u in range(n):
        for bit in range(k):
            v = u ^ (1 << bit)
            if u < v:
                G.add_edge(u, v, link_type="hypercube", active=True)
    return G


def apply_polar_shutoff(
    G: nx.Graph,
    polar_slots: set[int] | None = None,
    node_lat_deg: dict[tuple[int, int], float] | None = None,
    lat_threshold_deg: float = 60.0,
    remove_edges: bool = False,
) -> nx.Graph:
    """Switch off inter-plane and diagonal links of satellites in the polar caps.

    Caps are given as slot numbers or as latitudes (|lat| > lat_threshold_deg).
    """
    H = G.copy()
    polar_nodes: set[tuple[int, int]] = set()

    if polar_slots is not None:
        for node in H.nodes():
            if isinstance(node, tuple) and node[1] in polar_slots:
                polar_nodes.add(node)

    if node_lat_deg is not None:
        for node, lat in node_lat_deg.items():
            if abs(lat) > lat_threshold_deg:
                polar_nodes.add(node)

    edges_to_remove = []
    for u, v, data in H.edges(data=True):
        if data.get("link_type") in ("inter", "diag") and (u in polar_nodes or v in polar_nodes):
            if remove_edges:
                edges_to_remove.append((u, v))
            else:
                data["active"] = False

    if remove_edges:
        H.remove_edges_from(edges_to_remove)

    H.graph["polar_nodes"] = polar_nodes
    return H


def active_subgraph(G: nx.Graph) -> nx.Graph:
    """Copy of G with only the active edges."""
    H = nx.Graph(**G.graph)
    H.add_nodes_from(G.nodes(data=True))
    for u, v, data in G.edges(data=True):
        if data.get("active", True):
            H.add_edge(u, v, **data)
    return H
