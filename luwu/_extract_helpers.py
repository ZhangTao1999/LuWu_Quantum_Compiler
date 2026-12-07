"""Small standalone graph helpers used by the pure-Python unitary fallback engine."""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Set, Tuple

from pyzx.circuit.gates import CNOT
from pyzx.extract import (
    bi_adj,
    column_optimal_swap,
    filter_duplicate_cnots,
    greedy_reduction,
    greedy_two_reduction,
    remove_extra_cnots,
)


def compute_supernode_levels(
    paths: List[List[int]],
    cross_nbs: Dict[int, List[int]],
) -> Dict[int, int]:
    """Compute exact longest-path topological level L[v] for all path vertices in a D == 0
    diagram where cross-edge components form simultaneous supernodes and wire steps add +1.
    """
    all_verts: List[int] = [v for p in paths for v in p]
    comp_of: Dict[int, int] = {}
    comp_members: List[List[int]] = []

    for v in all_verts:
        if v in comp_of:
            continue
        cid = len(comp_members)
        comp_of[v] = cid
        members = [v]
        q = deque([v])
        while q:
            cur = q.popleft()
            for nb in cross_nbs.get(cur, ()):
                if nb not in comp_of:
                    comp_of[nb] = cid
                    members.append(nb)
                    q.append(nb)
        comp_members.append(members)

    n_comp = len(comp_members)
    adj: List[Set[int]] = [set() for _ in range(n_comp)]
    indeg: List[int] = [0] * n_comp

    for p in paths:
        for k in range(len(p) - 1):
            ca = comp_of[p[k]]
            cb = comp_of[p[k + 1]]
            if ca != cb and cb not in adj[ca]:
                adj[ca].add(cb)
                indeg[cb] += 1

    comp_level: List[int] = [0] * n_comp
    ready = deque(c for c in range(n_comp) if indeg[c] == 0)
    visited_comps = 0
    while ready:
        c = ready.popleft()
        visited_comps += 1
        lv = comp_level[c]
        for nxt in adj[c]:
            if lv + 1 > comp_level[nxt]:
                comp_level[nxt] = lv + 1
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)

    if visited_comps < n_comp:
        return {v: k for p in paths for k, v in enumerate(p)}

    return {v: comp_level[comp_of[v]] for v in all_verts}


def _count_extractable_after(m, cnots: List[CNOT]) -> int:
    m_test = m.copy()
    for c in cnots:
        m_test.row_add(c.target, c.control)
    return sum(1 for row in m_test.data if sum(row) == 1)


def select_best_frontier_cnots(g_snap, f_verts: List[int], neighbors_list: List[int]):
    """Evaluate 3 candidate CNOT extraction plans and pick lowest CNOTs-per-extracted-vertex."""
    m_base = bi_adj(g_snap, neighbors_list, f_verts)
    candidates: List[Tuple[float, int, List[CNOT], List[int]]] = []

    g1 = greedy_reduction(m_base)
    if g1 is not None:
        c1 = filter_duplicate_cnots([CNOT(target, control) for control, target in g1])
        ext1 = _count_extractable_after(m_base, c1)
        if ext1 > 0:
            candidates.append((len(c1) / ext1, len(c1), c1, neighbors_list))

    if len(f_verts) >= 2 and len(neighbors_list) >= 2:
        g2 = greedy_two_reduction(m_base)
        if g2 is not None:
            c2 = filter_duplicate_cnots([CNOT(target, control) for control, target in g2])
            c2 = remove_extra_cnots(c2, m_base)
            ext2 = _count_extractable_after(m_base, c2)
            if ext2 > 0:
                candidates.append((len(c2) / ext2 - 0.05, len(c2), c2, neighbors_list))

    perm = column_optimal_swap(m_base)
    perm = {v: k for k, v in perm.items()}
    neighbors_perm = [neighbors_list[perm[i]] for i in range(len(neighbors_list))]
    m_perm = bi_adj(g_snap, neighbors_perm, f_verts)
    c3 = m_perm.to_cnots(optimize=True)
    c3 = filter_duplicate_cnots(c3)
    c3 = remove_extra_cnots(c3, m_perm)
    ext3 = _count_extractable_after(m_perm, c3)
    if ext3 > 0:
        candidates.append((len(c3) / ext3, len(c3), c3, neighbors_perm))

    if not candidates:
        return [], neighbors_list, m_base

    candidates.sort(key=lambda item: (item[0], item[1]))
    _, _, best_cnots, best_neighbors = candidates[0]
    best_m = bi_adj(g_snap, best_neighbors, f_verts)
    return best_cnots, best_neighbors, best_m
