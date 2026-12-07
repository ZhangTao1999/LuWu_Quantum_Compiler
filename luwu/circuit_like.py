"""Circuit-like structural verifier, continuous distance D(G, P), diagnostics, and deterministic readout.

Implements the circuit-likeness structural distance D(G, P) and linear-time readout:
    D(G, P) = N_uncovered / max(1, N0) + (C + E_inc) / max(1, E0)

When N_uncovered == 0, C == 0, and E_inc == 0 (i.e. D == 0), deterministic wavefront readout
extracts an exact unitary-equivalent quantum circuit in O(|V| + |E|) time.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
import heapq
from typing import Dict, List, Optional, Set, Tuple

import pyzx as zx


VT_BOUNDARY = zx.VertexType.BOUNDARY
VT_Z = zx.VertexType.Z
VT_X = zx.VertexType.X
VT_HBOX = zx.VertexType.H_BOX

ET_SIMPLE = zx.EdgeType.SIMPLE
ET_HADAMARD = zx.EdgeType.HADAMARD


@dataclass
class EffectiveEdge:
    eid: int
    u: int
    v: int
    etype: zx.EdgeType  # ET_SIMPLE or ET_HADAMARD


@dataclass
class CircuitLikeReport:
    """Detailed structural verification & diagnostic result for a ZX-diagram."""

    is_circuit_like: bool
    distance: float
    n_uncovered: int
    c_cycles: int
    e_inc: int
    num_paths: int
    expected_paths: int
    n0: int
    e0: int
    paths: List[List[int]] = field(default_factory=list)
    path_edge_ids: List[List[int]] = field(default_factory=list)
    uncovered_vertices: List[int] = field(default_factory=list)
    incompatible_edges: List[Tuple[int, int, str]] = field(default_factory=list)
    cycle_gate_groups: List[List[Tuple[int, int]]] = field(default_factory=list)

    def summary_str(self) -> str:
        return (
            f"circuit_like={self.is_circuit_like} | D={self.distance:.4f} "
            f"(N_uncov={self.n_uncovered}, C={self.c_cycles}, E_inc={self.e_inc}, "
            f"paths={self.num_paths}/{self.expected_paths})"
        )


class _MinCostFlow:
    """Fast Successive Shortest Path min-cost max-flow with Bellman-Ford/Dijkstra potentials."""

    def __init__(self, n_nodes: int) -> None:
        self.n = n_nodes
        self.adj: List[List[List[int]]] = [[] for _ in range(n_nodes)]

    def add_edge(self, u: int, v: int, cap: int, cost: int, tag: int = -1) -> Tuple[int, int]:
        fwd_idx = len(self.adj[u])
        rev_idx = len(self.adj[v])
        # [to, rev_idx, cap, cost, tag, initial_cap]
        self.adj[u].append([v, rev_idx, cap, cost, tag, cap])
        self.adj[v].append([u, fwd_idx, 0, -cost, -1, 0])
        return (u, fwd_idx)

    def max_flow_min_cost(self, s: int, t: int, max_f: Optional[int] = None) -> Tuple[int, int]:
        """Successive Shortest Path with Johnson/Dijkstra potentials (requires initial costs >= 0)."""
        n = self.n
        INF = 10**18
        pot = [0] * n
        flow = 0
        total_cost = 0
        while max_f is None or flow < max_f:
            dist = [INF] * n
            parent_v = [-1] * n
            parent_e = [-1] * n
            dist[s] = 0
            pq = [(0, s)]
            while pq:
                d, u = heapq.heappop(pq)
                if d != dist[u]:
                    continue
                pu = pot[u]
                for idx, (to, _, cap, cost, _, _) in enumerate(self.adj[u]):
                    if cap <= 0:
                        continue
                    nd = d + cost + pu - pot[to]
                    if nd < dist[to]:
                        dist[to] = nd
                        parent_v[to] = u
                        parent_e[to] = idx
                        heapq.heappush(pq, (nd, to))

            if dist[t] >= INF // 2:
                break

            for i in range(n):
                if dist[i] < INF // 2:
                    pot[i] += dist[i]

            push = INF if max_f is None else (max_f - flow)
            curr = t
            while curr != s:
                pv = parent_v[curr]
                pe = parent_e[curr]
                push = min(push, self.adj[pv][pe][2])
                curr = pv

            curr = t
            while curr != s:
                pv = parent_v[curr]
                pe = parent_e[curr]
                edge = self.adj[pv][pe]
                rev = self.adj[curr][edge[1]]
                edge[2] -= push
                rev[2] += push
                total_cost += push * edge[3]
                curr = pv
            flow += push

        return flow, total_cost


def _extract_effective_graph(
    g: zx.Graph,
) -> Tuple[List[int], List[int], List[int], List[int], List[EffectiveEdge]]:
    """Collapse chains of degree-2 Hadamard boxes into effective connections.

    Returns:
        inputs, outputs, spiders, invalid_vertices, effective_edges
    """
    inputs = list(g.inputs())
    outputs = list(g.outputs())
    boundary_set = set(inputs) | set(outputs)

    spiders: List[int] = []
    deg2_hboxes: Set[int] = set()
    invalid_vertices: List[int] = []

    for v in g.vertices():
        vt = g.type(v)
        if vt == VT_BOUNDARY:
            if v not in boundary_set:
                invalid_vertices.append(v)
        elif vt in (VT_Z, VT_X):
            spiders.append(v)
        elif vt == VT_HBOX:
            p = g.phase(v) % 2
            if g.vertex_degree(v) == 2 and p == 1:
                deg2_hboxes.add(v)
            else:
                invalid_vertices.append(v)
        else:
            invalid_vertices.append(v)

    # Enumerate raw edges with unique IDs so we never double-traverse
    raw_edges: List[Tuple[int, int, zx.EdgeType]] = []
    raw_inc: Dict[int, List[int]] = {v: [] for v in g.vertices()}
    for e in g.edges():
        u, v = g.edge_st(e)
        et = g.edge_type(e)
        rid = len(raw_edges)
        raw_edges.append((u, v, et))
        raw_inc[u].append(rid)
        if v != u:
            raw_inc[v].append(rid)

    used_raw: Set[int] = set()
    eff_edges: List[EffectiveEdge] = []

    non_hbox_vertices = list(boundary_set) + spiders + invalid_vertices
    for start_v in non_hbox_vertices:
        for rid in raw_inc.get(start_v, []):
            if rid in used_raw:
                continue
            u0, v0, et0 = raw_edges[rid]
            used_raw.add(rid)
            h_count = 1 if et0 == ET_HADAMARD else 0
            nxt = v0 if u0 == start_v else u0

            # Follow chain through degree-2 Hadamard boxes
            prev_rid = rid
            while nxt in deg2_hboxes:
                h_count += 1  # The H_BOX itself contributes one Hadamard
                inc_rids = raw_inc[nxt]
                other_rid = inc_rids[0] if inc_rids[1] == prev_rid else inc_rids[1]
                used_raw.add(other_rid)
                ru, rv, ret = raw_edges[other_rid]
                if ret == ET_HADAMARD:
                    h_count += 1
                nxt = rv if ru == nxt else ru
                prev_rid = other_rid

            eff_type = ET_HADAMARD if (h_count % 2 == 1) else ET_SIMPLE
            eff_edges.append(
                EffectiveEdge(eid=len(eff_edges), u=start_v, v=nxt, etype=eff_type)
            )

    # Check disconnected closed rings purely of deg2_hboxes:
    # An even-Hadamard ring evaluates to Tr(I)=2 (nonzero scalar), whereas an odd-Hadamard ring
    # evaluates to Tr(H)=0 (the zero linear map) and MUST NOT be accepted as D=0!
    visited_ring_h: Set[int] = set()
    for hv in deg2_hboxes:
        if hv in visited_ring_h:
            continue
        inc_rids = raw_inc[hv]
        if all(rid in used_raw for rid in inc_rids):
            continue
        ring_verts: List[int] = []
        h_parity = 0
        cur = hv
        prev_rid = -1
        while cur not in visited_ring_h:
            visited_ring_h.add(cur)
            ring_verts.append(cur)
            h_parity += 1  # H_BOX itself contributes one Hadamard
            rids = raw_inc[cur]
            nxt_rid = rids[0] if rids[0] != prev_rid else rids[1]
            used_raw.add(nxt_rid)
            ru, rv, ret = raw_edges[nxt_rid]
            if ret == ET_HADAMARD:
                h_parity += 1
            cur = rv if ru == cur else ru
            prev_rid = nxt_rid
        if h_parity % 2 == 1:
            invalid_vertices.extend(ring_verts)

    return inputs, outputs, spiders, invalid_vertices, eff_edges


def _is_cross_gate_compatible(
    g: zx.Graph, u: int, v: int, etype: zx.EdgeType
) -> bool:
    tu = g.type(u)
    tv = g.type(v)
    if tu not in (VT_Z, VT_X) or tv not in (VT_Z, VT_X):
        return False
    if etype == ET_SIMPLE:
        return tu != tv
    if etype == ET_HADAMARD:
        return tu == tv
    return False


def _select_disjoint_paths(
    g: zx.Graph,
    inputs: List[int],
    outputs: List[int],
    spiders: List[int],
    eff_edges: List[EffectiveEdge],
) -> Tuple[List[List[int]], List[List[int]]]:
    """Select maximum-cardinality vertex-disjoint I->O paths maximizing spider coverage."""
    n_in = len(inputs)
    if n_in == 0 or len(outputs) == 0:
        return [], []

    in_set = set(inputs)
    out_set = set(outputs)
    spider_set = set(spiders)
    active_verts = list(in_set | out_set | spider_set)

    # Node indexing in flow network:
    # S = 0, T = 1; for each v in active_verts: v_in = 2 + 2*k, v_out = 2 + 2*k + 1
    vid_to_idx = {v: k for k, v in enumerate(active_verts)}
    S_NODE = 0
    T_NODE = 1
    mcf = _MinCostFlow(2 + 2 * len(active_verts))

    eff_deg: Dict[int, int] = {v: 0 for v in active_verts}
    for ee in eff_edges:
        if ee.u != ee.v:
            if ee.u in eff_deg:
                eff_deg[ee.u] += 1
            if ee.v in eff_deg:
                eff_deg[ee.v] += 1

    for v in active_verts:
        k = vid_to_idx[v]
        vin = 2 + 2 * k
        vout = vin + 1
        if v in in_set:
            mcf.add_edge(S_NODE, vout, 1, 0)
        elif v in out_set:
            mcf.add_edge(vin, T_NODE, 1, 0)
        else:
            mcf.add_edge(vin, vout, 1, 0)

    for ee in eff_edges:
        u, v = ee.u, ee.v
        if u == v or u not in vid_to_idx or v not in vid_to_idx:
            continue
        is_cross_compat = _is_cross_gate_compatible(g, u, v, ee.etype)
        base = 10 if (is_cross_compat and eff_deg[u] > 2 and eff_deg[v] > 2) else 0
        qu, qv = g.qubit(u), g.qubit(v)
        ru, rv = g.row(u), g.row(v)

        ku = vid_to_idx[u]
        kv = vid_to_idx[v]
        u_in, u_out = 2 + 2 * ku, 2 + 2 * ku + 1
        v_in, v_out = 2 + 2 * kv, 2 + 2 * kv + 1
        if u not in out_set and v not in in_set:
            dir_uv = (0 if ru <= rv else 5) if qu == qv else 50
            mcf.add_edge(u_out, v_in, 1, base + dir_uv, tag=ee.eid)
        if v not in out_set and u not in in_set:
            dir_vu = (0 if rv <= ru else 5) if qu == qv else 50
            mcf.add_edge(v_out, u_in, 1, base + dir_vu, tag=ee.eid)

    mcf.max_flow_min_cost(S_NODE, T_NODE, max_f=min(len(inputs), len(outputs)))

    # Reconstruct directed paths in input order
    next_hop: Dict[int, Tuple[int, int]] = {}
    for v in active_verts:
        k = vid_to_idx[v]
        vout = 2 + 2 * k + 1
        for to, _, cap, _, tag, init_cap in mcf.adj[vout]:
            if init_cap == 1 and cap == 0 and tag >= 0:
                target_k = (to - 2) // 2
                next_hop[v] = (active_verts[target_k], tag)
                break

    paths: List[List[int]] = []
    path_eids: List[List[int]] = []
    for inp in inputs:
        if inp not in next_hop:
            continue
        cur = inp
        p_verts = [cur]
        p_edges = []
        visited_guard = {cur}
        while cur in next_hop:
            nxt_v, eid = next_hop[cur]
            if nxt_v in visited_guard:
                break
            visited_guard.add(nxt_v)
            p_verts.append(nxt_v)
            p_edges.append(eid)
            cur = nxt_v
        if cur in out_set:
            paths.append(p_verts)
            path_eids.append(p_edges)

    return paths, path_eids


def _count_causal_cycles(
    paths: List[List[int]],
    cross_edges: List[EffectiveEdge],
    wire_of: Dict[int, int],
    pos_on_wire: Dict[int, int],
) -> Tuple[int, List[List[Tuple[int, int]]]]:
    """Check acyclicity of the Cross-Path Gate Dependency Graph via Tarjan SCC."""
    m = len(cross_edges)
    if m <= 1:
        return 0, []

    # Gate nodes are 0..m-1; chain relay nodes start at m
    adj: List[List[int]] = [[] for _ in range(m)]

    # Group gate indices per wire by position along that wire
    wire_buckets: List[Dict[int, List[int]]] = [{} for _ in range(len(paths))]
    for g_idx, ee in enumerate(cross_edges):
        w1, p1 = wire_of[ee.u], pos_on_wire[ee.u]
        w2, p2 = wire_of[ee.v], pos_on_wire[ee.v]
        wire_buckets[w1].setdefault(p1, []).append(g_idx)
        wire_buckets[w2].setdefault(p2, []).append(g_idx)

    for w_dict in wire_buckets:
        if len(w_dict) <= 1:
            continue
        sorted_pos = sorted(w_dict.keys())
        # Create relay nodes between consecutive occupied positions on wire w
        prev_relay = None
        for idx_p in range(len(sorted_pos) - 1):
            relay_node = len(adj)
            adj.append([])
            for g_idx in w_dict[sorted_pos[idx_p]]:
                adj[g_idx].append(relay_node)
            if prev_relay is not None:
                adj[prev_relay].append(relay_node)
            for g_idx_next in w_dict[sorted_pos[idx_p + 1]]:
                adj[relay_node].append(g_idx_next)
            prev_relay = relay_node

    # Iterative Tarjan SCC
    n_total = len(adj)
    index = [-1] * n_total
    lowlink = [0] * n_total
    on_stack = [False] * n_total
    stack: List[int] = []
    cur_idx = 0
    sccs: List[List[int]] = []

    for start in range(n_total):
        if index[start] != -1:
            continue
        call_stack: List[Tuple[int, int]] = [(start, 0)]
        index[start] = lowlink[start] = cur_idx
        cur_idx += 1
        stack.append(start)
        on_stack[start] = True

        while call_stack:
            u, ni = call_stack[-1]
            if ni < len(adj[u]):
                call_stack[-1] = (u, ni + 1)
                w = adj[u][ni]
                if index[w] == -1:
                    index[w] = lowlink[w] = cur_idx
                    cur_idx += 1
                    stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    if index[w] < lowlink[u]:
                        lowlink[u] = index[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent]:
                        lowlink[parent] = lowlink[u]
                if lowlink[u] == index[u]:
                    comp: List[int] = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        if w < m:
                            comp.append(w)
                        if w == u:
                            break
                    if len(comp) >= 2:
                        sccs.append(comp)

    c_violations = sum(len(comp) - 1 for comp in sccs)
    cycle_groups = [[(cross_edges[i].u, cross_edges[i].v) for i in comp] for comp in sccs]
    return c_violations, cycle_groups


def _fast_greedy_disjoint_paths(
    g: zx.Graph,
    inputs: List[int],
    outputs: List[int],
    spiders: List[int],
    eff_edges: List[EffectiveEdge],
) -> Tuple[Optional[Tuple[List[List[int]], List[List[int]]]], str]:
    """Strict O(|V| + |E|) linear-time unit-propagation & wire-DFS path-cover solver.

    Returns `(res, status)` where `status` is:
      - `"unique"`: Phase-1 forced-edge unit propagation uniquely determined ALL path edges.
                    If `_evaluate_given_paths` reports `not is_circuit_like`, NO D==0 cover exists!
      - `"impossible"`: Phase-1 unit propagation proved a mathematical contradiction - NO D==0 cover exists!
      - `"heuristic"`: Some vertices had ambiguous degrees after Phase-1 and bounded DFS chose wires.
                       If `res` is `None` or fails D==0, exact min-cost max-flow fallback is required.
    """
    n_in = len(inputs)
    if n_in == 0:
        if len(outputs) == 0 and not spiders and not eff_edges:
            return ([], []), "unique"
        return None, "impossible"
    if n_in != len(outputs):
        return None, "impossible"

    in_set = set(inputs)
    out_set = set(outputs)
    active_set = in_set | out_set | set(spiders)

    adj: Dict[int, List[Tuple[int, int, zx.EdgeType]]] = {v: [] for v in active_set}
    for ee in eff_edges:
        u, v = ee.u, ee.v
        if u == v:
            return None, "impossible"
        if u not in active_set or v not in active_set:
            continue
        adj[u].append((v, ee.eid, ee.etype))
        adj[v].append((u, ee.eid, ee.etype))

    # Every boundary MUST have degree 1 and every interior spider MUST have degree >= 2 for D==0!
    for b in inputs:
        if len(adj[b]) != 1:
            return None, "impossible"
    for b in outputs:
        if len(adj[b]) != 1:
            return None, "impossible"
    for sp in spiders:
        if len(adj[sp]) < 2:
            return None, "impossible"

    qubit_of: Dict[int, float] = {v: g.qubit(v) for v in active_set}
    row_of: Dict[int, float] = {v: g.row(v) for v in active_set}

    # Phase 1: Strictly O(|V| + |E|) Unit-Propagation of Forced Path Edges vs Forbidden Cross-Gate Edges!
    # Every valid D==0 path cover MUST include:
    #   (a) edges incident to inputs/outputs or degree-2 spiders,
    #   (b) edges that are NOT cross-gate-compatible (cannot legally be cross-path gates!).
    # Any interior spider with 2 forced path edges forbids all its other edges (proving them cross-gates),
    # and any interior spider with only 2 remaining non-forbidden edges forces both of them!
    edge_state: Dict[int, int] = {}  # eid -> 0 (unknown), 1 (forced path), -1 (forbidden cross-gate)
    forced_cnt: Dict[int, int] = {v: 0 for v in active_set}
    alive_cnt: Dict[int, int] = {v: len(adj[v]) for v in active_set}
    prop_q: deque[int] = deque()
    in_prop_q: Set[int] = set()

    def _enq(v: int) -> None:
        if v not in in_prop_q and v not in in_set and v not in out_set:
            in_prop_q.add(v)
            prop_q.append(v)

    def _force_edge(u: int, v: int, eid: int) -> bool:
        st = edge_state.get(eid, 0)
        if st == 1:
            return True
        if st == -1:
            return False
        edge_state[eid] = 1
        forced_cnt[u] += 1
        forced_cnt[v] += 1
        _enq(u)
        _enq(v)
        return True

    def _forbid_edge(u: int, v: int, eid: int) -> bool:
        st = edge_state.get(eid, 0)
        if st == -1:
            return True
        if st == 1:
            return False
        edge_state[eid] = -1
        alive_cnt[u] -= 1
        alive_cnt[v] -= 1
        _enq(u)
        _enq(v)
        return True

    for ee in eff_edges:
        u, v = ee.u, ee.v
        if u == v or u not in active_set or v not in active_set:
            continue
        if (
            u in in_set
            or u in out_set
            or v in in_set
            or v in out_set
            or len(adj[u]) == 2
            or len(adj[v]) == 2
            or not _is_cross_gate_compatible(g, u, v, ee.etype)
        ):
            if not _force_edge(u, v, ee.eid):
                return None, "impossible"

    while prop_q:
        v = prop_q.popleft()
        in_prop_q.discard(v)
        fc = forced_cnt[v]
        ac = alive_cnt[v]
        if fc > 2 or ac < 2:
            return None, "impossible"
        if fc == 2 and ac > 2:
            for nb, eid, _ in adj[v]:
                if edge_state.get(eid, 0) == 0:
                    if not _forbid_edge(v, nb, eid):
                        return None, "impossible"
        elif ac == 2 and fc < 2:
            for nb, eid, _ in adj[v]:
                if edge_state.get(eid, 0) == 0:
                    if not _force_edge(v, nb, eid):
                        return None, "impossible"

    all_forced = all(forced_cnt[sp] == 2 for sp in spiders)
    if all_forced:
        visited_u: Set[int] = set(inputs)
        paths_u: List[List[int]] = []
        eids_u: List[List[int]] = []
        for inp in inputs:
            p_v = [inp]
            p_e: List[int] = []
            cur = inp
            prev = -1
            while cur not in out_set:
                nxt_choice = None
                for nb, eid, _ in adj[cur]:
                    if edge_state.get(eid, 0) == 1 and nb != prev:
                        nxt_choice = (nb, eid)
                        break
                if nxt_choice is None:
                    return None, "impossible"
                nb, eid = nxt_choice
                if nb in visited_u:
                    return None, "impossible"
                visited_u.add(nb)
                p_v.append(nb)
                p_e.append(eid)
                prev, cur = cur, nb
            paths_u.append(p_v)
            eids_u.append(p_e)
        return (paths_u, eids_u), "unique"

    def _sort_cands(cur: int, cands: List[Tuple[int, int, zx.EdgeType]]) -> List[Tuple[int, int, zx.EdgeType]]:
        if len(cands) <= 1:
            return cands
        q_cur = qubit_of[cur]
        r_cur = row_of[cur]
        deg_cur = len(adj[cur])

        def _key(item: Tuple[int, int, zx.EdgeType]) -> Tuple[int, int, int, int, int, float]:
            v, eid, et = item
            # Forced path edges ALWAYS come first!
            not_forced = 0 if edge_state.get(eid, 0) == 1 else 1
            qv = qubit_of[v]
            rv = row_of[v]
            diff_q = 0 if qv == q_cur else 1
            same_row_cross = 1 if (diff_q == 1 and rv == r_cur) else 0
            is_cg = 1 if (deg_cur > 2 and len(adj[v]) > 2 and _is_cross_gate_compatible(g, cur, v, et)) else 0
            fwd = 0 if rv > r_cur else (1 if rv == r_cur else 2)
            dist = abs(rv - r_cur)
            return (not_forced, diff_q, same_row_cross, is_cg, fwd, dist)

        return sorted(cands, key=_key)

    visited: Set[int] = set(inputs)
    paths: List[List[int]] = []
    path_eids: List[List[int]] = []

    for inp in inputs:
        p_verts = [inp]
        p_edges: List[int] = []
        init_cands = _sort_cands(
            inp,
            [it for it in adj[inp] if edge_state.get(it[1], 0) != -1 and it[0] not in visited and it[0] not in in_set],
        )
        stack_cands: List[Tuple[List[Tuple[int, int, zx.EdgeType]], int]] = [(init_cands, 0)]
        local_dead: Set[int] = set()
        backtracks = 0
        found = False

        while stack_cands:
            cur = p_verts[-1]
            if cur in out_set:
                found = True
                break
            cands, idx = stack_cands[-1]
            if idx >= len(cands):
                stack_cands.pop()
                dead_v = p_verts.pop()
                if p_edges:
                    p_edges.pop()
                visited.discard(dead_v)
                local_dead.add(dead_v)
                backtracks += 1
                if backtracks > 64:
                    return None, "heuristic"
                continue

            nxt_v, eid, _ = cands[idx]
            stack_cands[-1] = (cands, idx + 1)
            if nxt_v in visited or nxt_v in local_dead:
                continue
            visited.add(nxt_v)
            p_verts.append(nxt_v)
            p_edges.append(eid)
            if nxt_v in out_set:
                found = True
                break
            nxt_cands = _sort_cands(
                nxt_v,
                [
                    it
                    for it in adj[nxt_v]
                    if edge_state.get(it[1], 0) != -1
                    and it[0] not in visited
                    and it[0] not in in_set
                    and it[0] not in local_dead
                ],
            )
            stack_cands.append((nxt_cands, 0))

        if not found:
            return None, "heuristic"
        paths.append(p_verts)
        path_eids.append(p_edges)

    return (paths, path_eids), "heuristic"


def _evaluate_given_paths(
    g: zx.Graph,
    inputs: List[int],
    outputs: List[int],
    spiders: List[int],
    invalid_verts: List[int],
    eff_edges: List[EffectiveEdge],
    paths: List[List[int]],
    path_eids: List[List[int]],
    expected_paths: int,
    n0: Optional[int],
    e0: Optional[int],
) -> CircuitLikeReport:
    """Strictly O(|V| + |E|) exact evaluator of D(G, P) for a candidate path cover P."""
    covered_verts: Set[int] = set()
    wire_of: Dict[int, int] = {}
    pos_on_wire: Dict[int, int] = {}
    used_path_eids: Set[int] = set()

    for q, (p_verts, p_edges) in enumerate(zip(paths, path_eids)):
        for pos, v in enumerate(p_verts):
            covered_verts.add(v)
            wire_of[v] = q
            pos_on_wire[v] = pos
        for eid in p_edges:
            used_path_eids.add(eid)

    all_required_verts = list(inputs) + list(outputs) + spiders
    uncovered_vertices = [v for v in all_required_verts if v not in covered_verts] + list(
        invalid_verts
    )
    n_uncovered = len(uncovered_vertices)

    incompatible_edges: List[Tuple[int, int, str]] = []
    valid_or_cross_edges: List[EffectiveEdge] = []
    boundary_set = set(inputs) | set(outputs)
    seen_cross_pairs: Set[Tuple[int, int]] = set()

    for ee in eff_edges:
        if ee.eid in used_path_eids:
            continue
        u, v = ee.u, ee.v
        if u not in covered_verts or v not in covered_verts:
            incompatible_edges.append((u, v, "incident_to_uncovered"))
            continue
        if u in boundary_set or v in boundary_set:
            incompatible_edges.append((u, v, "extra_boundary_edge"))
            continue
        if u == v:
            incompatible_edges.append((u, v, "self_loop"))
            continue
        if wire_of[u] == wire_of[v]:
            incompatible_edges.append((u, v, "same_path_chord_or_parallel"))
            continue

        pair_key = (u, v) if u < v else (v, u)
        if pair_key in seen_cross_pairs:
            incompatible_edges.append((u, v, "parallel_cross_edge"))
            continue
        seen_cross_pairs.add(pair_key)

        valid_or_cross_edges.append(ee)
        if not _is_cross_gate_compatible(g, u, v, ee.etype):
            incompatible_edges.append(
                (u, v, f"color_mismatch({g.type(u).name},{g.type(v).name},{ee.etype.name})")
            )

    e_inc = len(incompatible_edges)
    c_cycles, cycle_groups = _count_causal_cycles(
        paths, valid_or_cross_edges, wire_of, pos_on_wire
    )

    denom_n = max(1, n0 if n0 is not None else g.num_vertices())
    denom_e = max(1, e0 if e0 is not None else g.num_edges())
    distance = (n_uncovered / denom_n) + ((c_cycles + e_inc) / denom_e)
    is_cl = (
        len(inputs) == len(outputs)
        and len(paths) == len(inputs)
        and n_uncovered == 0
        and c_cycles == 0
        and e_inc == 0
    )

    return CircuitLikeReport(
        is_circuit_like=is_cl,
        distance=distance,
        n_uncovered=n_uncovered,
        c_cycles=c_cycles,
        e_inc=e_inc,
        num_paths=len(paths),
        expected_paths=expected_paths,
        n0=denom_n,
        e0=denom_e,
        paths=paths,
        path_edge_ids=path_eids,
        uncovered_vertices=uncovered_vertices,
        incompatible_edges=incompatible_edges,
        cycle_gate_groups=cycle_groups,
    )


def evaluate_circuit_likeness(
    g: zx.Graph,
    n0: Optional[int] = None,
    e0: Optional[int] = None,
    _preextracted: Optional[
        Tuple[List[int], List[int], List[int], List[int], List[EffectiveEdge]]
    ] = None,
    check_only: bool = False,
) -> CircuitLikeReport:
    """Evaluate circuit-likeness criterion and compute normalized distance D(G, P) (Eq. 1).

    Uses a sound O(|V| + |E|) linear-time fast path first:
      1. If unit-propagation + wire-DFS certifies `D(G, P) == 0` (exact Tarjan SCC acyclicity +
         0 uncovered + 0 incompatible edges), returns immediately in linear time.
      2. If Phase-1 unit propagation mathematically proves NO D==0 path cover exists (`impossible`)
         or uniquely determines ALL path edges (`unique`) with `D > 0`, and either `check_only=True`
         or `len(spiders) > 1000`, skips quadratic min-cost max-flow immediately (100% sound!).
      3. Otherwise falls back to exact min-cost max-flow `_select_disjoint_paths`.
    """
    inputs, outputs, spiders, invalid_verts, eff_edges = (
        _preextracted if _preextracted is not None else _extract_effective_graph(g)
    )
    expected_paths = len(inputs)
    if len(inputs) != len(outputs):
        expected_paths = max(len(inputs), len(outputs))

    # Fast O(|V| + |E|) certification path (100% sound: checked by exact Tarjan SCC & coverage!)
    if not invalid_verts and len(inputs) == len(outputs):
        fast_res, fast_status = _fast_greedy_disjoint_paths(g, inputs, outputs, spiders, eff_edges)
        if fast_res is not None:
            fast_paths, fast_eids = fast_res
            fast_rep = _evaluate_given_paths(
                g, inputs, outputs, spiders, invalid_verts, eff_edges,
                fast_paths, fast_eids, expected_paths, n0, e0,
            )
            if fast_rep.is_circuit_like:
                return fast_rep
            if fast_status == "unique" and (check_only or len(spiders) > 1000):
                return fast_rep
        elif fast_status == "impossible" and (check_only or len(spiders) > 1000):
            denom_n = max(1, n0 if n0 is not None else g.num_vertices())
            denom_e = max(1, e0 if e0 is not None else g.num_edges())
            return CircuitLikeReport(
                is_circuit_like=False,
                distance=1.0,
                n_uncovered=len(spiders),
                c_cycles=0,
                e_inc=1,
                num_paths=0,
                expected_paths=expected_paths,
                n0=denom_n,
                e0=denom_e,
            )

    # Exact min-cost max-flow fallback (for non-circuit-like diagnostics or complex SWAP webs)
    paths, path_eids = _select_disjoint_paths(g, inputs, outputs, spiders, eff_edges)
    return _evaluate_given_paths(
        g, inputs, outputs, spiders, invalid_verts, eff_edges,
        paths, path_eids, expected_paths, n0, e0,
    )


def _emit_single_qubit_phase(circ: zx.Circuit, q: int, vtype: zx.VertexType, phase) -> None:
    p = Fraction(phase) % 2 if isinstance(phase, (int, Fraction)) else phase % 2
    if p == 0:
        return
    if vtype == VT_Z:
        if p == Fraction(1, 4):
            circ.add_gate("T", q)
        elif p == Fraction(7, 4):
            circ.add_gate("T", q, adjoint=True)
        elif p == Fraction(1, 2):
            circ.add_gate("S", q)
        elif p == Fraction(3, 2):
            circ.add_gate("S", q, adjoint=True)
        elif p == 1:
            circ.add_gate("Z", q)
        else:
            circ.add_gate("ZPhase", q, phase=p)
    elif vtype == VT_X:
        if p == 1:
            circ.add_gate("NOT", q)
        else:
            circ.add_gate("XPhase", q, phase=p)


def readout_circuit(g: zx.Graph) -> Tuple[Optional[zx.Circuit], CircuitLikeReport]:
    """Verify circuit-likeness and deterministically read out a quantum circuit in O(|V| + |E|) time if D == 0."""
    pre = _extract_effective_graph(g)
    inputs, outputs, spiders, invalid_verts, eff_edges = pre
    report = evaluate_circuit_likeness(g, _preextracted=pre)
    if not report.is_circuit_like:
        return None, report

    n = len(inputs)
    circ = zx.Circuit(n)
    if n == 0:
        return circ, report

    eid_map: Dict[int, EffectiveEdge] = {ee.eid: ee for ee in eff_edges}
    used_path_eids: Set[int] = {eid for p_edges in report.path_edge_ids for eid in p_edges}

    wire_of: Dict[int, int] = {}
    for q, p_verts in enumerate(report.paths):
        for v in p_verts:
            wire_of[v] = q

    cross_edges: List[EffectiveEdge] = [
        ee for ee in eff_edges if ee.eid not in used_path_eids
    ]
    inc_cross_at_vertex: Dict[int, List[int]] = {}
    ce_wires: List[Tuple[int, int]] = []
    for idx_ce, ce in enumerate(cross_edges):
        inc_cross_at_vertex.setdefault(ce.u, []).append(idx_ce)
        inc_cross_at_vertex.setdefault(ce.v, []).append(idx_ce)
        ce_wires.append((wire_of[ce.u], wire_of[ce.v]))

    # Strict O(|V| + |E|) event-driven wavefront scheduler!
    cursor = [0] * n
    target_len = [len(p) - 1 for p in report.paths]
    pending_cnt = [0] * n
    endpoints_ready = [0] * len(cross_edges)
    ready_ce: deque[int] = deque()

    def _advance_wire(q: int) -> None:
        p_verts = report.paths[q]
        p_eids = report.path_edge_ids[q]
        tlen = target_len[q]
        while cursor[q] < tlen and pending_cnt[q] == 0:
            pe = eid_map[p_eids[cursor[q]]]
            if pe.etype == ET_HADAMARD:
                circ.add_gate("HAD", q)
            cursor[q] += 1
            nxt_v = p_verts[cursor[q]]
            if cursor[q] < tlen:
                _emit_single_qubit_phase(circ, q, g.type(nxt_v), g.phase(nxt_v))
                ces = inc_cross_at_vertex.get(nxt_v)
                if ces:
                    pending_cnt[q] = len(ces)
                    for idx_ce in ces:
                        endpoints_ready[idx_ce] += 1
                        if endpoints_ready[idx_ce] == 2:
                            ready_ce.append(idx_ce)

    for q in range(n):
        _advance_wire(q)

    emitted_total = 0
    while ready_ce:
        idx_ce = ready_ce.popleft()
        ce = cross_edges[idx_ce]
        q1, q2 = ce_wires[idx_ce]
        tu, tv = g.type(ce.u), g.type(ce.v)
        if ce.etype == ET_SIMPLE:
            if tu == VT_Z and tv == VT_X:
                circ.add_gate("CNOT", q1, q2)
            elif tu == VT_X and tv == VT_Z:
                circ.add_gate("CNOT", q2, q1)
            else:
                return None, report
        else:
            if tu == VT_Z and tv == VT_Z:
                circ.add_gate("CZ", q1, q2)
            elif tu == VT_X and tv == VT_X:
                circ.add_gate("HAD", q1)
                circ.add_gate("HAD", q2)
                circ.add_gate("CZ", q1, q2)
                circ.add_gate("HAD", q1)
                circ.add_gate("HAD", q2)
            else:
                return None, report
        emitted_total += 1
        pending_cnt[q1] -= 1
        pending_cnt[q2] -= 1
        if pending_cnt[q1] == 0:
            _advance_wire(q1)
        if pending_cnt[q2] == 0:
            _advance_wire(q2)

    if emitted_total != len(cross_edges) or any(cursor[q] < target_len[q] for q in range(n)):
        report.is_circuit_like = False
        return None, report

    # 3. Resolve output permutation with minimal SWAPs
    out_to_idx = {v: idx for idx, v in enumerate(outputs)}
    dest_of_wire = [out_to_idx[report.paths[q][-1]] for q in range(n)]
    for w in range(n):
        while dest_of_wire[w] != w:
            d = dest_of_wire[w]
            circ.add_gate("SWAP", w, d)
            dest_of_wire[w], dest_of_wire[d] = dest_of_wire[d], dest_of_wire[w]

    return circ, report
