"""Pure-Atomic ZX-Calculus Derived Operations built 100% on top of `AtomicZXDiagram` (axiom-sandbox).

EVERY function in this module mutates diagrams EXCLUSIVELY through `AtomicZXDiagram`'s atomic
actions from the elementary-axiom sandbox. Zero PyZX simplification macros are called anywhere.

Derived Atomic Theorems implemented & unit-tested for exact unitary equivalence:
  1. `atomic_reverse_bialgebra_k22` (5 atomic steps: bialgebra -> 2x fuse_nodes -> 2x remove_node)
  2. `atomic_deleting_lcomp`        (5 atomic steps: unfuse -> lcomp -> change_s_color -> fuse_nodes -> copy)
  3. `atomic_pivot_composation`     (exact axiom-sandbox 3-lcomp decomposition of arbitrary pivots)
  4. `atomic_merge_phase_gadgets`   (O(k) inductive k-leg gadget merger via atomic reverse K_{2,2})
  5. `atomic_frontier_cnot`         (add_cnots + iterative degree-3 bialgebra + color_change + fuse_nodes)
  6. `atomic_phase_teleport_cnot_blocks` (Constructive Atomic Phase Teleportation: unfuse phase leaf,
     push X-hub past CNOTs via bialgebra + Hopf cancellation, merge identical-parity phases in-place!)
  7. `atomic_graph_like_reduce` & `atomic_extract_graph_like` (full pure-atomic graph-like pipeline)
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pyzx as zx

from .atomic_kernel import (
    AtomicZXDiagram,
    ET_HADAMARD,
    ET_SIMPLE,
    VT_BOUNDARY,
    VT_HBOX,
    VT_X,
    VT_Z,
)
from .circuit_like import evaluate_circuit_likeness


# ---------------------------------------------------------------------------
# 1. Basic Atomic Cleanup & Graph-Like Normalization
# ---------------------------------------------------------------------------

def atomic_remove_scalars(diag: AtomicZXDiagram) -> bool:
    changed = False
    for v in list(diag.vertices()):
        if diag.has_vertex(v) and diag.vertex_degree(v) == 0 and diag.type(v) != VT_BOUNDARY:
            if diag.remove_scalar_node(v):
                changed = True
    return changed


def atomic_remove_all_hboxes(diag: AtomicZXDiagram) -> bool:
    changed = False
    for v in list(diag.vertices()):
        if diag.has_vertex(v) and diag.type(v) == VT_HBOX and diag.vertex_degree(v) == 2:
            if diag.remove_hadamard(v):
                changed = True
    return changed


def atomic_remove_all_ids(diag: AtomicZXDiagram) -> bool:
    """Strictly O(|V| + |E|) worklist removal of all degree-2 phase-0 spiders and degree-2 H-boxes."""
    changed = atomic_remove_all_hboxes(diag)
    q = deque(diag.vertices())
    in_q = set(q)

    while q:
        v = q.popleft()
        in_q.discard(v)
        if not diag.has_vertex(v):
            continue
        vt = diag.type(v)
        if vt == VT_HBOX and diag.vertex_degree(v) == 2:
            nbs = diag.neighbors(v)
            if diag.remove_hadamard(v):
                changed = True
                for nb in nbs:
                    if nb not in in_q:
                        q.append(nb)
                        in_q.add(nb)
            continue
        if vt not in (VT_Z, VT_X):
            continue
        deg = diag.vertex_degree(v)
        if deg == 0:
            if diag.remove_scalar_node(v):
                changed = True
            continue
        if deg != 2 or (diag.phase(v) % 2) != 0:
            continue
        nbs = diag.neighbors(v)
        if len(nbs) != 2:
            continue
        if diag.type(nbs[0]) == VT_BOUNDARY and diag.type(nbs[1]) == VT_BOUNDARY and diag.connected(nbs[0], nbs[1]):
            continue
        if diag.remove_node(v):
            changed = True
            for nb in nbs:
                if nb not in in_q:
                    q.append(nb)
                    in_q.add(nb)

    if atomic_remove_scalars(diag):
        changed = True
    return changed


def atomic_to_gh(diag: AtomicZXDiagram) -> bool:
    """Convert all X-spiders to Z-spiders via atomic `color_change`."""
    changed = atomic_remove_all_hboxes(diag)
    for v in list(diag.vertices()):
        if diag.has_vertex(v) and diag.type(v) == VT_X:
            if diag.color_change(v):
                changed = True
    return changed


def atomic_spider_simp_all(diag: AtomicZXDiagram) -> bool:
    """Fuse all same-color SIMPLE-connected spiders to fixpoint."""
    changed = False
    while True:
        fused = False
        for u, v in list(diag.edges()):
            if not (diag.has_vertex(u) and diag.has_vertex(v)):
                continue
            tu = diag.type(u)
            if tu not in (VT_Z, VT_X) or diag.type(v) != tu:
                continue
            if diag.edge_type(u, v) == ET_SIMPLE:
                if diag.fuse_nodes(u, v) is not None:
                    fused = True
                    changed = True
                    break
        if not fused:
            break
    return changed


def atomic_to_graph_like(diag: AtomicZXDiagram) -> None:
    """Convert diagram to strict graph-like form using ONLY atomic axiom-sandbox operations."""
    atomic_to_gh(diag)
    atomic_spider_simp_all(diag)
    atomic_remove_all_ids(diag)
    atomic_spider_simp_all(diag)

    # Ensure every boundary connects to a distinct Z-spider (no spider connected to >=2 boundaries,
    # and no boundary directly connected to another boundary)
    bnds = set(diag.inputs()) | set(diag.outputs())
    for b in list(bnds):
        if not diag.has_vertex(b):
            continue
        nbs = diag.neighbors(b)
        if not nbs:
            continue
        nb = nbs[0]
        if nb in bnds:
            # Split direct boundary-to-boundary edge with a Z(0) spider
            if diag.edge_type(b, nb) == ET_SIMPLE:
                diag.convert_edge_simp2H(b, nb, VT_Z)
            else:
                diag.add_node(b, nb, VT_Z)

    for v in list(diag.vertices()):
        if not diag.has_vertex(v) or diag.type(v) != VT_Z:
            continue
        bnd_nbs = [nb for nb in diag.neighbors(v) if nb in bnds]
        while len(bnd_nbs) > 1:
            b = bnd_nbs.pop()
            if diag.edge_type(v, b) == ET_SIMPLE:
                diag.convert_edge_simp2H(v, b, VT_Z)
            else:
                diag.add_node(v, b, VT_Z)

    # Ensure every boundary connects via a SIMPLE edge to its own dedicated Z-spider,
    # keeping all interior Hadamard-connected Z-spiders strictly separated from boundaries!
    for b in list(bnds):
        if not diag.has_vertex(b):
            continue
        nbs = diag.neighbors(b)
        if not nbs:
            continue
        nb = nbs[0]
        if nb not in bnds and diag.edge_type(b, nb) == ET_HADAMARD:
            # add_node(nb, b, Z) puts HADAMARD on (nb, nv) and SIMPLE on (nv, b)!
            diag.add_node(nb, b, VT_Z)

    atomic_spider_simp_all(diag)


# ---------------------------------------------------------------------------
# 2. Theorem 1: 5-Step Pure-Atomic Reverse Bialgebra K_{2,2}
# ---------------------------------------------------------------------------

def atomic_reverse_bialgebra_k22(
    diag: AtomicZXDiagram, z1: int, z2: int, x1: int, x2: int
) -> Optional[Tuple[int, int]]:
    """Collapse a degree-3 phase-0 K_{2,2} biclique ({z1,z2} of Z(0), {x1,x2} of X(0))
    into `(x_new, z_new)` using STRICTLY 5 atomic axiom-sandbox steps:
      1. `u_i, u_j = bialgebra(z1, x1, a1, b1)`
      2. `surv_x2 = fuse_nodes(x2, z1)`
      3. `surv_z2 = fuse_nodes(z2, x1)`   [Hopf cancels parallel (x2, z2)]
      4. `remove_node(surv_x2)`
      5. `remove_node(surv_z2)`
    """
    quad = (z1, z2, x1, x2)
    if len(set(quad)) != 4:
        return None
    for v in quad:
        if not diag.has_vertex(v) or diag.vertex_degree(v) != 3 or (diag.phase(v) % 2) != 0:
            return None
    if diag.type(z1) != VT_Z or diag.type(z2) != VT_Z:
        return None
    if diag.type(x1) != VT_X or diag.type(x2) != VT_X:
        return None
    if diag.connected(z1, z2) or diag.connected(x1, x2):
        return None
    for zv in (z1, z2):
        for xv in (x1, x2):
            if not diag.connected(zv, xv) or diag.edge_type(zv, xv) != ET_SIMPLE:
                return None

    quad_set = set(quad)
    a1_list = [w for w in diag.neighbors(z1) if w not in quad_set]
    a2_list = [w for w in diag.neighbors(z2) if w not in quad_set]
    b1_list = [w for w in diag.neighbors(x1) if w not in quad_set]
    b2_list = [w for w in diag.neighbors(x2) if w not in quad_set]
    if not (len(a1_list) == 1 and len(a2_list) == 1 and len(b1_list) == 1 and len(b2_list) == 1):
        return None
    a1, a2, b1, b2 = a1_list[0], a2_list[0], b1_list[0], b2_list[0]

    # 1. Forward degree-3 bialgebra on (z1, x1)
    bi = diag.bialgebra(z1, x1, a1, b1)
    if bi is None:
        return None
    u_i, u_j = bi  # u_i is X(0) on a1; u_j is Z(0) on b1; z1 became X(0); x1 became Z(0)

    # 2 & 3. Fuse z1 -> x2 and x1 -> z2 (Hopf cancels edge between x2 and z2!)
    surv_x2 = diag.fuse_nodes(x2, z1)
    if surv_x2 is None:
        return None
    surv_z2 = diag.fuse_nodes(z2, x1)
    if surv_z2 is None:
        return None

    # 4 & 5. Remove degree-2 phase-0 identities surv_x2 and surv_z2
    if diag.has_vertex(surv_x2) and diag.vertex_degree(surv_x2) == 2 and (diag.phase(surv_x2) % 2) == 0:
        diag.remove_node(surv_x2)
    if diag.has_vertex(surv_z2) and diag.vertex_degree(surv_z2) == 2 and (diag.phase(surv_z2) % 2) == 0:
        diag.remove_node(surv_z2)

    return u_i, u_j


# ---------------------------------------------------------------------------
# 3. Theorem 2: 5-Step Pure-Atomic Deleting Local Complementation
# ---------------------------------------------------------------------------

def atomic_deleting_lcomp(diag: AtomicZXDiagram, v: int) -> bool:
    """Delete an interior +-pi/2 Z-spider `v` (with all Hadamard Z-neighbors) via 5 atomic steps:
      1. `v_p = unfuse(v, phase(v), [])`
      2. `new_x = lcomp(v, v_p)`
      3. `change_s_color(v_p)`
      4. `surv_x = fuse_nodes(new_x, v_p)`
      5. `copy(surv_x)`
    """
    if not diag.has_vertex(v) or diag.type(v) != VT_Z:
        return False
    p = diag.phase(v) % 2
    if p not in (Fraction(1, 2), Fraction(3, 2)):
        return False
    nbs = diag.neighbors(v)
    if not nbs:
        return False
    for nb in nbs:
        if diag.type(nb) != VT_Z or diag.edge_type(v, nb) != ET_HADAMARD:
            return False

    v_p = diag.unfuse(v, p, [])
    if v_p is None:
        return False
    new_x = diag.lcomp(v, v_p)
    if new_x is None:
        return False
    if not diag.change_s_color(v_p):
        return False
    surv_x = diag.fuse_nodes(new_x, v_p)
    if surv_x is None:
        return False
    if diag.copy(surv_x) is None:
        return False
    atomic_remove_scalars(diag)
    return True


# ---------------------------------------------------------------------------
# 4. Theorem 3: Exact axiom-sandbox `pivot_composation` (3-lcomp atomic pivot)
# ---------------------------------------------------------------------------

def _atomic_pre_lcomp(diag: AtomicZXDiagram, u: int, u_b: int) -> int:
    """Exact atomic port of `axiom-sandbox:pre_lcomp`."""
    while True:
        u_neighbors = [n for n in diag.neighbors(u) if n != u_b]
        h_neighbors = [n for n in u_neighbors if diag.type(n) == VT_HBOX]
        if not h_neighbors:
            break
        for n in h_neighbors:
            if diag.has_vertex(n):
                diag.remove_hadamard(n)

    for o in list(diag.neighbors(u)):
        if o == u_b or not diag.has_vertex(o) or not diag.connected(u, o):
            continue
        if diag.type(o) == VT_X:
            diag.color_change(o)
        if diag.connected(u, o) and diag.edge_type(u, o) == ET_SIMPLE:
            if diag.type(o) == VT_BOUNDARY:
                new_o = diag.add_node(u, o, VT_Z)
                if new_o is not None and diag.edge_type(u, new_o) == ET_SIMPLE:
                    diag.convert_edge_simp2H(u, new_o, VT_Z)
            else:
                diag.convert_edge_simp2H(u, o, VT_Z)
        elif diag.connected(u, o) and diag.type(o) == VT_BOUNDARY:
            new_o = diag.add_node(u, o, VT_Z)
            if new_o is not None and diag.edge_type(u, new_o) == ET_SIMPLE:
                diag.convert_edge_simp2H(u, new_o, VT_Z)
    return u_b


def atomic_pivot_composation(
    diag: AtomicZXDiagram, u: int, v: int, u_b: int, v_b: int
) -> bool:
    """Exact atomic port of `axiom-sandbox:pivot_composation` (3x `lcomp` + `fuse_to_hadamard`
    + `fuse_nodes` + `color_change` + `pi_commute` + `remove_node` + `copy`).
    """
    if not all(diag.has_vertex(w) for w in (u, v, u_b, v_b)):
        return False
    if diag.type(u) == VT_X:
        diag.color_change(u)
    if diag.type(v) == VT_X:
        diag.color_change(v)
    if not (
        diag.type(u) == VT_Z
        and diag.type(v) == VT_Z
        and diag.connected(u, v)
        and diag.edge_type(u, v) == ET_HADAMARD
    ):
        return False

    # First lcomp on u
    if (diag.phase(u) % 2) != 0:
        new_ub = diag.unfuse(u, diag.phase(u), [u_b])
        if new_ub is None:
            return False
        u_b = new_ub
    u_b = _atomic_pre_lcomp(diag, u, u_b)
    u_1 = diag.lcomp(u, u_b)
    if u_1 is None:
        return False

    # Second lcomp on v
    v_1 = diag.unfuse(v, diag.phase(v), [v_b])
    if v_1 is None:
        return False
    v_1 = _atomic_pre_lcomp(diag, v, v_1)
    v_2 = diag.lcomp(v, v_1)
    if v_2 is None:
        return False

    # Third lcomp on u
    u_2 = diag.unfuse(u, diag.phase(u), [u_1])
    if u_2 is None:
        return False
    u_2 = _atomic_pre_lcomp(diag, u, u_2)
    u_3 = diag.lcomp(u, u_2)
    if u_3 is None:
        return False

    # Fuse +-pi/2 chains to Hadamard edges
    res_u = diag.fuse_to_hadamard(u_2)
    res_v = diag.fuse_to_hadamard(v_2)
    if res_u is None or res_v is None:
        return False
    u_21, u_22 = res_u
    v_21, v_22 = res_v

    if diag.connected(u_1, u_21):
        u_1 = diag.fuse_nodes(u_1, u_21)  # type: ignore[assignment]
        u_3 = diag.fuse_nodes(u_3, u_22)  # type: ignore[assignment]
    else:
        u_1 = diag.fuse_nodes(u_1, u_22)  # type: ignore[assignment]
        u_3 = diag.fuse_nodes(u_3, u_21)  # type: ignore[assignment]

    if diag.connected(v_1, v_22):
        v_1 = diag.fuse_nodes(v_1, v_22)  # type: ignore[assignment]
        v = diag.fuse_nodes(v, v_21)  # type: ignore[assignment]
    else:
        v_1 = diag.fuse_nodes(v_1, v_21)  # type: ignore[assignment]
        v = diag.fuse_nodes(v, v_22)  # type: ignore[assignment]

    if any(x is None for x in (u_1, u_3, v_1, v)):
        return False

    diag.color_change(u_1)
    diag.pi_commute(u)
    if diag.has_vertex(u_3) and (diag.phase(u_3) % 2) == 0 and diag.vertex_degree(u_3) == 2:
        diag.remove_node(u_3)
    u_surv = diag.fuse_nodes(u, u_1)
    if u_surv is None:
        return False
    diag.pi_commute(v)
    if diag.has_vertex(v_1) and (diag.phase(v_1) % 2) == 0 and diag.vertex_degree(v_1) == 2:
        diag.remove_node(v_1)

    for leg in (u_b, v_b):
        if (
            diag.has_vertex(leg)
            and diag.vertex_degree(leg) == 1
            and diag.type(leg) in (VT_Z, VT_X)
            and (diag.phase(leg) % 2) in (0, 1)
        ):
            nb = diag.neighbors(leg)[0]
            if diag.type(nb) in (VT_Z, VT_X):
                et = diag.edge_type(leg, nb)
                if (diag.type(leg) == diag.type(nb) and et == ET_HADAMARD) or (
                    diag.type(leg) != diag.type(nb) and et == ET_SIMPLE
                ):
                    diag.copy(leg)
                elif diag.type(leg) == diag.type(nb) and et == ET_SIMPLE:
                    diag.fuse_nodes(nb, leg)
    atomic_remove_scalars(diag)
    return True


def atomic_interior_pivot(diag: AtomicZXDiagram, u: int, v: int) -> bool:
    """Apply an interior Pauli pivot on two Hadamard-connected Pauli Z-spiders `(u, v)`,
    deleting BOTH `u` and `v` using 100% pure axiom-sandbox steps.
    """
    if not (diag.has_vertex(u) and diag.has_vertex(v)):
        return False
    if diag.type(u) != VT_Z or diag.type(v) != VT_Z:
        return False
    if (diag.phase(u) % 2) not in (0, 1) or (diag.phase(v) % 2) not in (0, 1):
        return False
    if not diag.connected(u, v) or diag.edge_type(u, v) != ET_HADAMARD:
        return False
    # Ensure neither u nor v is adjacent to BOUNDARY (strictly interior pivot)
    for w in (u, v):
        for nb in diag.neighbors(w):
            if diag.type(nb) != VT_Z or diag.edge_type(w, nb) != ET_HADAMARD:
                return False

    u_b = diag.unfuse(u, diag.phase(u), [])
    v_b = diag.unfuse(v, diag.phase(v), [])
    if u_b is None or v_b is None:
        return False
    return atomic_pivot_composation(diag, u, v, u_b, v_b)


def atomic_gadget_or_boundary_pivot(
    diag: AtomicZXDiagram, hub: int, target: int, ext_leg: int
) -> bool:
    """Apply a boundary or gadget pivot on `(hub, target)` where `hub` is an interior Pauli Z-spider
    and `target` is a Pauli Z-spider with external leg `ext_leg` (either a boundary/frontier wire or
    a phase-gadget leaf!).
    """
    if not all(diag.has_vertex(x) for x in (hub, target, ext_leg)):
        return False
    if diag.type(hub) != VT_Z or diag.type(target) != VT_Z:
        return False
    if (diag.phase(hub) % 2) not in (0, 1) or (diag.phase(target) % 2) not in (0, 1):
        return False
    if not diag.connected(hub, target) or diag.edge_type(hub, target) != ET_HADAMARD:
        return False
    if not diag.connected(target, ext_leg) or diag.connected(hub, ext_leg):
        return False

    u_b = diag.unfuse(hub, diag.phase(hub), [])
    if u_b is None:
        return False
    return atomic_pivot_composation(diag, hub, target, u_b, ext_leg)


# ---------------------------------------------------------------------------
# 5. Theorem 4: O(k) Pure-Atomic Phase-Gadget Merger
# ---------------------------------------------------------------------------

def atomic_merge_phase_gadgets(
    diag: AtomicZXDiagram, hub1: int, leaf1: int, hub2: int, leaf2: int
) -> bool:
    """Merge two graph-like phase gadgets `(hub1, leaf1(alpha))` and `(hub2, leaf2(beta))`
    acting on the IDENTICAL Hadamard Z-neighbor set `N` (|N| >= 1) using ONLY atomic axiom-sandbox ops!
    """
    if len({hub1, leaf1, hub2, leaf2}) != 4:
        return False
    for v in (hub1, leaf1, hub2, leaf2):
        if not diag.has_vertex(v) or diag.type(v) != VT_Z:
            return False
    if (diag.phase(hub1) % 2) != 0 or (diag.phase(hub2) % 2) != 0:
        return False
    if diag.vertex_degree(leaf1) != 1 or diag.vertex_degree(leaf2) != 1:
        return False
    if not (diag.connected(hub1, leaf1) and diag.connected(hub2, leaf2)):
        return False
    if diag.edge_type(hub1, leaf1) != ET_HADAMARD or diag.edge_type(hub2, leaf2) != ET_HADAMARD:
        return False

    n1 = [nb for nb in diag.neighbors(hub1) if nb != leaf1]
    n2 = [nb for nb in diag.neighbors(hub2) if nb != leaf2]
    if not n1 or set(n1) != set(n2):
        return False
    for t in n1:
        if (
            diag.type(t) != VT_Z
            or diag.edge_type(hub1, t) != ET_HADAMARD
            or diag.edge_type(hub2, t) != ET_HADAMARD
        ):
            return False

    # Convert both hubs to X(0) so all incident edges (to leaves and targets N) become SIMPLE!
    diag.color_change(hub1)
    diag.color_change(hub2)

    cur_targets = list(n1)
    cur_h1, cur_h2 = hub1, hub2
    created_tree_x: List[int] = []
    created_tree_z: List[int] = []

    # Inductively fold pairs of shared Z-targets using 5-step atomic reverse_bialgebra_k22!
    while len(cur_targets) >= 2:
        t_a = cur_targets.pop()
        t_b = cur_targets.pop()
        za = diag.unfuse(t_a, 0, [cur_h1, cur_h2])
        zb = diag.unfuse(t_b, 0, [cur_h1, cur_h2])
        if za is None or zb is None:
            return False
        rest1 = [nb for nb in diag.neighbors(cur_h1) if nb not in (za, zb)]
        rest2 = [nb for nb in diag.neighbors(cur_h2) if nb not in (za, zb)]
        x1_rest = diag.unfuse(cur_h1, 0, rest1)
        x2_rest = diag.unfuse(cur_h2, 0, rest2)
        if x1_rest is None or x2_rest is None:
            return False

        rb = atomic_reverse_bialgebra_k22(diag, za, zb, cur_h1, cur_h2)
        if rb is None:
            return False
        x_merged, z_merged = rb
        created_tree_x.append(x_merged)
        created_tree_z.append(z_merged)
        cur_targets.append(z_merged)
        cur_h1, cur_h2 = x1_rest, x2_rest

    # Base case: len(cur_targets) == 1 (`z_top`), cur_h1 and cur_h2 are deg-2 X(0) bridges to leaf1, leaf2!
    z_top = cur_targets[0]
    diag.remove_node(cur_h1)
    diag.remove_node(cur_h2)
    z_top = diag.fuse_nodes(z_top, leaf1)  # type: ignore[assignment]
    if z_top is None:
        return False
    z_top = diag.fuse_nodes(z_top, leaf2)  # type: ignore[assignment]
    if z_top is None:
        return False

    # Collapse the temporary Z/X tree back into a single graph-like phase gadget (or delete if phase == 0!)
    if not created_tree_x:
        # Original |N| == 1: phase is already directly fused onto the single target `z_top`!
        return True

    combined_phase = diag.phase(z_top) % 2
    if combined_phase == 0:
        # Phase canceled to 0 mod 2pi! Unfuse phase-0 leaf and copy-annihilate the whole tree!
        # Wait: z_top is degree 1 (connected ONLY to last x_merged!) with phase 0 -> `copy(z_top)`!
        # Check: z_top is Z(0) connected via SIMPLE edge to last x_merged (X(0)) -> `copy(z_top)` deletes z_top & x_merged!
        # And any degree-1 Z(0) children created recursively get copied cleanly!
        for _ in range(len(created_tree_x) + 3):
            progressed = False
            for v in list(diag.vertices()):
                if (
                    diag.has_vertex(v)
                    and diag.vertex_degree(v) == 1
                    and diag.type(v) == VT_Z
                    and (diag.phase(v) % 2) == 0
                    and v in set(created_tree_z + [z_top])
                ):
                    if diag.copy(v) is not None:
                        progressed = True
                elif (
                    diag.has_vertex(v)
                    and diag.vertex_degree(v) == 1
                    and diag.type(v) == VT_Z
                    and (diag.phase(v) % 2) == 0
                ):
                    nb = diag.neighbors(v)[0]
                    if diag.type(nb) == VT_Z and diag.edge_type(v, nb) == ET_SIMPLE:
                        diag.fuse_nodes(nb, v)
                        progressed = True
            if not progressed:
                break
        atomic_remove_all_ids(diag)
        return True

    # Non-zero combined phase: collapse internal tree nodes `created_tree_z` (degree-2 Z(0)) & fuse X tree!
    for zt in created_tree_z:
        if zt != z_top and diag.has_vertex(zt) and diag.vertex_degree(zt) == 2 and (diag.phase(zt) % 2) == 0:
            diag.remove_node(zt)
    # Fuse all connected X(0) vertices in created_tree_x into one single X(0) hub!
    x_hub = None
    for xk in created_tree_x:
        if diag.has_vertex(xk):
            x_hub = xk
            break
    while x_hub is not None and diag.has_vertex(x_hub):
        merged_x = False
        for nb in list(diag.neighbors(x_hub)):
            if diag.type(nb) == VT_X and diag.edge_type(x_hub, nb) == ET_SIMPLE:
                x_hub = diag.fuse_nodes(x_hub, nb)
                merged_x = True
                break
        if not merged_x:
            break

    # Convert merged X(0) hub back to graph-like Z(0) hub (all edges become HADAMARD)!
    if x_hub is not None and diag.has_vertex(x_hub):
        diag.color_change(x_hub)
    return True


# ---------------------------------------------------------------------------
# 6. Theorem 5: Pure-Atomic Frontier CNOT Row-Addition
# ---------------------------------------------------------------------------

def atomic_frontier_cnot(
    diag: AtomicZXDiagram, f_ctrl: int, out_ctrl: int, f_targ: int, out_targ: int
) -> Optional[Tuple[int, int, int, int]]:
    """Apply exact ZX row-addition CNOT across frontier Z-spiders `(f_ctrl, f_targ)` using ONLY
    atomic axiom-sandbox operations (`add_cnots`, `fuse_nodes`, `unfuse`, `bialgebra`, `color_change`,
    `remove_node`).

    Returns `(new_f_ctrl, c_node, new_f_targ, t_node)` where `(c_node, t_node)` is the extracted CNOT!
    """
    if len({f_ctrl, out_ctrl, f_targ, out_targ}) != 4:
        return None
    for x in (f_ctrl, out_ctrl, f_targ, out_targ):
        if not diag.has_vertex(x):
            return None
    if diag.type(f_ctrl) != VT_Z or diag.type(f_targ) != VT_Z:
        return None
    if (diag.phase(f_ctrl) % 2) != 0 or (diag.phase(f_targ) % 2) != 0:
        return None
    if diag.connected(f_ctrl, f_targ):
        return None
    if not (diag.connected(f_ctrl, out_ctrl) and diag.connected(f_targ, out_targ)):
        return None
    if diag.edge_type(f_ctrl, out_ctrl) != ET_SIMPLE or diag.edge_type(f_targ, out_targ) != ET_SIMPLE:
        return None

    targ_had_nbs = [nb for nb in diag.neighbors(f_targ) if nb != out_targ]
    if not targ_had_nbs:
        return None
    for nb in targ_had_nbs:
        if diag.type(nb) != VT_Z or diag.edge_type(f_targ, nb) != ET_HADAMARD:
            return None

    # 1. Insert canceling pair of CNOTs via `actions.add_cnots`
    res = diag.add_cnots(f_ctrl, out_ctrl, f_targ, out_targ)
    if res is None:
        return None
    i1, i2, j1, j2 = res

    # 2. Fuse i1 into f_ctrl
    cur_fc = diag.fuse_nodes(f_ctrl, i1)
    if cur_fc is None:
        return None
    cur_ft = f_targ
    cur_j = j1  # X(0) connected to {cur_fc, cur_ft, j2}

    # 3. Push cur_j (X(0)) through cur_ft (Z(0)) peeling one Hadamard neighbor w at a time!
    remaining = list(targ_had_nbs)
    new_ft_z: Optional[int] = None
    while len(remaining) >= 2:
        w = remaining.pop()
        ft_rest = diag.unfuse(cur_ft, 0, remaining)
        if ft_rest is None:
            return None
        bi = diag.bialgebra(cur_ft, cur_j, w, cur_fc)
        if bi is None:
            return None
        u_x, u_z = bi
        # Fuse u_z (Z) into cur_fc (Z)
        cur_fc = diag.fuse_nodes(cur_fc, u_z)
        if cur_fc is None:
            return None
        # Color-change u_x (X -> Z) so (u_x, w) becomes SIMPLE, then fuse u_x into w!
        # This toggles (w, cur_fc) HADAMARD and keeps (w, cur_j) HADAMARD!
        diag.color_change(u_x)
        w_surv = diag.fuse_nodes(w, u_x)
        if w_surv is None:
            return None
        # Remember cur_j (now Z(0)!) is connected to j2 (or previous cur_ft)!
        if new_ft_z is None:
            new_ft_z = cur_j
        else:
            new_ft_z = diag.fuse_nodes(new_ft_z, cur_j)
            if new_ft_z is None:
                return None
        # Next iteration: cur_ft (now X(0), deg 3: {ft_rest, new_ft_z, cur_fc}) is the new X-pusher,
        # and ft_rest (Z(0)) holds the remaining Hadamard neighbors!
        cur_j = cur_ft
        cur_ft = ft_rest

    # Base case: 1 Hadamard neighbor w_last left on cur_ft (deg 2: {cur_j, w_last})!
    w_last = remaining[0]
    diag.remove_node(cur_ft)  # Connects cur_j (X(0)) directly to w_last via HADAMARD!
    diag.color_change(cur_j)  # cur_j becomes Z(0); (cur_j, w_last) becomes SIMPLE!
    if diag.fuse_nodes(w_last, cur_j) is None:
        return None

    # Note: if `len(targ_had_nbs) == 1`, `new_ft_z` wasn't created yet; cur_j was fused into w_last
    # which connected w_last to j2 via HADAMARD -> insert Z(0) spider on (w_last, j2) if needed!
    if new_ft_z is None:
        # w_last now connects to j2 via HADAMARD; subdivide with Z(0) so frontier spider exists!
        new_ft_z = diag.add_node(w_last, j2, VT_Z)
        if new_ft_z is None:
            return None
    else:
        # Ensure new_ft_z connects to j2 via SIMPLE (it does!)
        pass

    return cur_fc, i2, new_ft_z, j2


# ---------------------------------------------------------------------------
# 7. Theorem 6: Constructive Atomic Phase Teleportation Across CNOT+Rz Blocks!
# ---------------------------------------------------------------------------

def _push_gadget_past_cnot(
    diag: AtomicZXDiagram,
    hub_x: int,
    anchor: Dict[int, int],
    wire_after: Dict[int, int],
    c_q: int,
    t_q: int,
    z_c: int,
    x_t: int,
    next_on_c: int,
    next_on_t: int,
) -> Optional[Tuple[int, int, int]]:
    """Push phase-gadget X(0)-hub `hub_x` forward past `CNOT(c_q, t_q)` (`z_c --(S)-- x_t`)
    using ONLY atomic axiom-sandbox operations (`bialgebra`, `fuse_nodes`, `unfuse`).

    Updates `anchor` in-place (toggling `c_q` in `anchor` whenever `t_q in anchor`!)
    and returns `(hub_x, new_z_c, new_x_t)`.
    """
    in_t = t_q in anchor
    in_c = c_q in anchor

    if not in_t:
        if not in_c:
            return hub_x, z_c, x_t
        # Only control `c_q` is in support: slide `anchor[c_q]` past `z_c`!
        anc_c = anchor[c_q]
        zc_surv = diag.fuse_nodes(z_c, anc_c)
        if zc_surv is None:
            return None
        new_anc_c = diag.unfuse(zc_surv, 0, [next_on_c, hub_x])
        if new_anc_c is None:
            return None
        anchor[c_q] = new_anc_c
        return hub_x, zc_surv, x_t

    # Target `t_q` IS in support: apply 1 atomic `actions.bialgebra` on `(anchor[t_q], x_t)`!
    anc_t = anchor[t_q]
    # Note: if `anc_t` currently sits right before `x_t` (connected to `{prev_t, hub_x, x_t}`),
    # and `x_t` connects to `{anc_t, z_c, next_on_t}`:
    bi = diag.bialgebra(anc_t, x_t, hub_x, z_c)
    if bi is None:
        return None
    u_x, u_z = bi
    # After bialgebra:
    # - `anc_t` flipped to X(0) (connected to `{prev_t, x_t [Z], u_z [Z]}`) -> THIS is the new CNOT target!
    # - `x_t` flipped to Z(0) (connected to `{next_on_t, anc_t [X], u_x [X]}`) -> THIS becomes the new `anchor[t_q]`!
    # - `u_x` is X(0) connected to `{hub_x [X], x_t [Z], u_z [Z]}`
    # - `u_z` is Z(0) connected to `{z_c [Z], anc_t [X], u_x [X]}`
    hub_surv = diag.fuse_nodes(hub_x, u_x)
    if hub_surv is None:
        return None
    zc_surv = diag.fuse_nodes(z_c, u_z)
    if zc_surv is None:
        return None

    anchor[t_q] = x_t  # now Z(0) cleanly AFTER the CNOT on wire `t_q`!
    new_x_t = anc_t    # now X(0), the CNOT target!

    if in_c:
        # Control `c_q` WAS already in support -> fuse `anchor[c_q]` into `zc_surv` to Hopf-cancel `(zc_surv, hub_surv)`!
        anc_c = anchor.pop(c_q)
        zc_surv = diag.fuse_nodes(zc_surv, anc_c)
        if zc_surv is None:
            return None
    else:
        # Control `c_q` was NOT in support -> unfuse `[next_on_c, hub_surv]` from `zc_surv` as new `anchor[c_q]`!
        new_anc_c = diag.unfuse(zc_surv, 0, [next_on_c, hub_surv])
        if new_anc_c is None:
            return None
        anchor[c_q] = new_anc_c

    return hub_surv, zc_surv, new_x_t


def _zobrist_pair(idx: int) -> Tuple[int, int]:
    """Deterministic 128-bit SplitMix64 Zobrist hash pair for O(1) F_2 parity tracking."""
    x = (idx + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    h1 = x ^ (x >> 31)
    y = (idx * 0xD6E8FEB86659FD93 + 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF
    y = ((y ^ (y >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    y = ((y ^ (y >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    h2 = y ^ (y >> 31)
    return (h1, h2)


def atomic_phase_teleport_cnot_blocks(diag: AtomicZXDiagram, max_teleports: int = 500000) -> bool:
    """Fast O(|G|) Constructive Atomic Phase Teleportation across CNOT+Rz subcircuits in a `D == 0` diagram!

    Calls `circuit_likeness()` ONLY ONCE to establish doubly-linked wire pointers `(prev_v, next_v)`
    and topological gate events, then maintains them in O(1) per atomic teleportation!
    Every single mutation is strictly an atomic axiom-sandbox operation (`unfuse`, `add_node`,
    `bialgebra`, `fuse_nodes`, `remove_node`). ZERO `pyzx.simplify` calls and ZERO 2Q blowup!
    """
    rep = diag.circuit_likeness()
    if not rep.is_circuit_like:
        return False

    # Pre-unfuse any non-zero phase attached to a degree>=3 Z-spider (CNOT control / CZ)
    # AND any pi-phase (`NOT`) fused onto a degree>=3 X-spider (CNOT target) so parity tracking
    # & gadget pushing see pure phase-0 CNOTs/CZs plus clean degree-2 ZPhase / NOT events!
    unfused_any = False
    for q, p in enumerate(rep.paths):
        for k in range(1, len(p) - 1):
            v = p[k]
            if not diag.has_vertex(v) or diag.vertex_degree(v) < 3:
                continue
            pv = diag.phase(v) % 2
            if pv == 0:
                continue
            if diag.type(v) == VT_Z or (diag.type(v) == VT_X and pv == 1):
                nxt = p[k + 1]
                if diag.connected(v, nxt):
                    diag.unfuse(v, pv, [nxt])
                    unfused_any = True

    if unfused_any:
        rep = diag.circuit_likeness()
        if not rep.is_circuit_like:
            return False

    n_q = len(rep.paths)
    wire_of: Dict[int, int] = {}
    prev_v: Dict[int, Optional[int]] = {}
    next_v: Dict[int, Optional[int]] = {}
    path_edges: Set[Tuple[int, int]] = set()

    for q, p in enumerate(rep.paths):
        for k, v in enumerate(p):
            wire_of[v] = q
            prev_v[v] = p[k - 1] if k > 0 else None
            next_v[v] = p[k + 1] if k + 1 < len(p) else None
            if k + 1 < len(p):
                a, b = v, p[k + 1]
                path_edges.add((a, b) if a < b else (b, a))

    cross_nbs: Dict[int, List[int]] = {}
    for u, v in diag.edges():
        key = (u, v) if u < v else (v, u)
        if key not in path_edges and u in wire_of and v in wire_of:
            cross_nbs.setdefault(u, []).append(v)
            cross_nbs.setdefault(v, []).append(u)

    def _link(a: Optional[int], b: Optional[int]) -> None:
        if a is not None:
            next_v[a] = b
        if b is not None:
            prev_v[b] = a

    # Strict O(|V| + |E|) event-driven wavefront traversal emitting ordered atomic events:
    #   ["ZPHASE", q, v, phase]
    #   ["NOT", q, v]
    #   ["CNOT", c_q, t_q, z_c, x_t]
    #   ["CZ", q1, q2, v1, v2]
    #   ["ZDIAG", [[q, v], ...]]
    #   ["BARRIER", q]
    cursor = [1] * n_q
    events: List[List] = []

    for q in range(n_q):
        p = rep.paths[q]
        if len(p) >= 2 and diag.edge_type(p[0], p[1]) == ET_HADAMARD:
            events.append(["BARRIER", q])

    ready_q: deque[int] = deque()
    in_ready_q: List[bool] = [False] * n_q

    def _advance_single_wire(q: int) -> None:
        p = rep.paths[q]
        plen_m1 = len(p) - 1
        while cursor[q] < plen_m1:
            v = p[cursor[q]]
            if cross_nbs.get(v):
                if not in_ready_q[q]:
                    in_ready_q[q] = True
                    ready_q.append(q)
                return
            nxt = p[cursor[q] + 1]
            tv = diag.type(v)
            if tv == VT_Z:
                ph = diag.phase(v) % 2
                if ph != 0:
                    events.append(["ZPHASE", q, v, ph])
            elif tv == VT_X:
                ph = diag.phase(v) % 2
                if ph == 1:
                    events.append(["NOT", q, v])
                elif ph != 0:
                    events.append(["BARRIER", q])
            else:
                events.append(["BARRIER", q])
            if diag.edge_type(v, nxt) == ET_HADAMARD:
                events.append(["BARRIER", q])
            cursor[q] += 1

    for q in range(n_q):
        _advance_single_wire(q)

    while ready_q:
        q = ready_q.popleft()
        in_ready_q[q] = False
        p = rep.paths[q]
        if cursor[q] >= len(p) - 1:
            continue
        v = p[cursor[q]]
        cn = cross_nbs.get(v, [])
        if not cn:
            _advance_single_wire(q)
            continue
        if len(cn) == 1:
            w = cn[0]
            q2 = wire_of[w]
            if (
                cursor[q2] < len(rep.paths[q2]) - 1
                and rep.paths[q2][cursor[q2]] == w
                and len(cross_nbs.get(w, [])) == 1
            ):
                et = diag.edge_type(v, w)
                tv, tw = diag.type(v), diag.type(w)
                pv, pw = diag.phase(v) % 2, diag.phase(w) % 2
                if et == ET_SIMPLE and {tv, tw} == {VT_Z, VT_X} and pv == 0 and pw == 0:
                    c_q, t_q, z_c, x_t = (q, q2, v, w) if tv == VT_Z else (q2, q, w, v)
                    events.append(["CNOT", c_q, t_q, z_c, x_t])
                elif et == ET_HADAMARD and tv == VT_Z and tw == VT_Z and pv == 0 and pw == 0:
                    events.append(["CZ", q, q2, v, w])
                else:
                    events.append(["BARRIER", q])
                    events.append(["BARRIER", q2])
                if diag.edge_type(v, p[cursor[q] + 1]) == ET_HADAMARD:
                    events.append(["BARRIER", q])
                if diag.edge_type(w, rep.paths[q2][cursor[q2] + 1]) == ET_HADAMARD:
                    events.append(["BARRIER", q2])
                cursor[q] += 1
                cursor[q2] += 1
                _advance_single_wire(q)
                _advance_single_wire(q2)
        else:
            comp = set()
            stack = [v]
            all_ready = True
            while stack:
                cur = stack.pop()
                if cur in comp:
                    continue
                comp.add(cur)
                cq = wire_of[cur]
                if cursor[cq] >= len(rep.paths[cq]) - 1 or rep.paths[cq][cursor[cq]] != cur:
                    all_ready = False
                    break
                for nb in cross_nbs.get(cur, ()):
                    if nb not in comp:
                        stack.append(nb)
            if all_ready:
                is_zdiag = all(
                    diag.type(cur) == VT_Z and (diag.phase(cur) % 2) == 0
                    for cur in comp
                ) and all(
                    diag.edge_type(cur, nb) == ET_HADAMARD
                    for cur in comp
                    for nb in cross_nbs.get(cur, ())
                )
                affected_qs = []
                if is_zdiag:
                    events.append(["ZDIAG", [[wire_of[cur], cur] for cur in comp]])
                    for cur in comp:
                        cq = wire_of[cur]
                        if diag.edge_type(cur, rep.paths[cq][cursor[cq] + 1]) == ET_HADAMARD:
                            events.append(["BARRIER", cq])
                        cursor[cq] += 1
                        affected_qs.append(cq)
                else:
                    for cur in comp:
                        cq = wire_of[cur]
                        events.append(["BARRIER", cq])
                        cursor[cq] += 1
                        affected_qs.append(cq)
                for cq in affected_qs:
                    _advance_single_wire(cq)

    # Precompute O(1) 128-bit Zobrist parity hashes + per-wire event jump tables!
    # `wire_bc[q]`: sorted indices of BARRIER(q) and CNOT(*, q) (only events that mutate `supp` or block!)
    # `wire_all[q]`: sorted indices of all events touching wire `q` (for O(touched) atomic push jumping!)
    next_bit = n_q
    wire_h1 = [0] * n_q
    wire_h2 = [0] * n_q
    for q in range(n_q):
        wire_h1[q], wire_h2[q] = _zobrist_pair(q)
    groups_by_mask: Dict[Tuple[int, int], List[int]] = {}
    wire_bc: List[List[int]] = [[] for _ in range(n_q)]
    wire_all: List[List[int]] = [[] for _ in range(n_q)]
    for ev_idx, ev in enumerate(events):
        et = ev[0]
        if et == "BARRIER":
            bq = ev[1]
            wire_h1[bq], wire_h2[bq] = _zobrist_pair(next_bit)
            next_bit += 1
            wire_bc[bq].append(ev_idx)
        elif et == "CNOT":
            c_q, t_q = ev[1], ev[2]
            wire_h1[t_q] ^= wire_h1[c_q]
            wire_h2[t_q] ^= wire_h2[c_q]
            wire_bc[t_q].append(ev_idx)
            wire_all[c_q].append(ev_idx)
            wire_all[t_q].append(ev_idx)
        elif et == "ZPHASE":
            zq = ev[1]
            m = (wire_h1[zq], wire_h2[zq])
            groups_by_mask.setdefault(m, []).append(ev_idx)
            wire_all[zq].append(ev_idx)
        elif et == "NOT":
            wire_all[ev[1]].append(ev_idx)
        elif et == "CZ":
            wire_all[ev[1]].append(ev_idx)
            wire_all[ev[2]].append(ev_idx)
        elif et == "ZDIAG":
            for pair in ev[1]:
                wire_all[pair[0]].append(ev_idx)

    # Collect all clean mergeable non-Clifford pairs `(u_ev_idx, v_ev_idx)` inside each parity group!
    any_teleported = False
    teleports_done = 0

    for only_noncliff in (True, False):
        for m, idxs in groups_by_mask.items():
            if len(idxs) < 2:
                continue
            if only_noncliff:
                active_chain: List[int] = [
                    i for i in idxs if events[i][0] == "ZPHASE" and events[i][3].denominator > 2
                ]
            else:
                active_chain = [
                    i for i in idxs if events[i][0] == "ZPHASE" and events[i][3] != 0
                ]
            if len(active_chain) < 2:
                continue

            # Greedily teleport `active_chain[a] -> active_chain[b]` via O(touched) bisect event-jumping!
            for pos_a in range(len(active_chain) - 1):
                if teleports_done >= max_teleports:
                    break
                u_ev_idx = active_chain[pos_a]
                if events[u_ev_idx][0] != "ZPHASE" or events[u_ev_idx][3] == 0:
                    continue
                u_q = events[u_ev_idx][1]
                # Find nearest subsequent alive target in `active_chain` with clean gadget push!
                target_ev_idx: Optional[int] = None
                supp: Set[int] = {u_q}
                cur_k = u_ev_idx
                # Track next index in wire_bc[q] for every q currently in supp
                bc_ptr: Dict[int, int] = {u_q: bisect_right(wire_bc[u_q], u_ev_idx)}
                for pos_b in range(pos_a + 1, len(active_chain)):
                    cand_b = active_chain[pos_b]
                    if events[cand_b][0] != "ZPHASE" or events[cand_b][3] == 0:
                        continue
                    blocked = False
                    while True:
                        # Find smallest event index in (cur_k, cand_b) touching any q in supp
                        nxt_k = cand_b
                        for sq in supp:
                            lst = wire_bc[sq]
                            pi = bc_ptr[sq]
                            if pi < len(lst) and lst[pi] < nxt_k:
                                nxt_k = lst[pi]
                        if nxt_k >= cand_b:
                            cur_k = cand_b
                            break
                        cur_k = nxt_k
                        ek = events[cur_k]
                        if ek[0] == "BARRIER":
                            blocked = True
                            break
                        # ek[0] == "CNOT" with ek[2] in supp
                        ck, tk = ek[1], ek[2]
                        bc_ptr[tk] += 1
                        if ck in supp:
                            supp.remove(ck)
                            del bc_ptr[ck]
                        else:
                            if len(supp) >= 48:
                                blocked = True
                                break
                            supp.add(ck)
                            bc_ptr[ck] = bisect_right(wire_bc[ck], cur_k)
                    if blocked:
                        break
                    if supp == {events[cand_b][1]}:
                        target_ev_idx = cand_b
                        break

                if target_ev_idx is None:
                    continue

                # Execute O(touched) Constructive Atomic Phase Teleportation from `u_ev_idx` to `target_ev_idx`!
                u_v = events[u_ev_idx][2]
                u_ph = events[u_ev_idx][3]
                v_q = events[target_ev_idx][1]
                v_target = events[target_ev_idx][2]
                v_ph = events[target_ev_idx][3]

                if not (diag.has_vertex(u_v) and diag.has_vertex(v_target)):
                    continue

                leaf = diag.unfuse(u_v, u_ph, [])
                if leaf is None:
                    continue
                hub_x = diag.add_node(u_v, leaf, VT_X)
                if hub_x is None:
                    continue

                anchor: Dict[int, int] = {u_q: u_v}
                all_ptr: Dict[int, int] = {u_q: bisect_right(wire_all[u_q], u_ev_idx)}
                events[u_ev_idx] = ["DEAD"]
                leaf_sign = 1
                ok_push = True

                while True:
                    # Jump straight to the next event in (u_ev_idx, target_ev_idx) touching any wire in `anchor`!
                    k = target_ev_idx
                    for aq in anchor:
                        lst = wire_all[aq]
                        pi = all_ptr[aq]
                        if pi < len(lst) and lst[pi] < k:
                            k = lst[pi]
                    if k >= target_ev_idx:
                        break
                    # Advance pointers of all wires in `anchor` sitting at event `k`
                    for aq in anchor:
                        lst = wire_all[aq]
                        pi = all_ptr[aq]
                        if pi < len(lst) and lst[pi] == k:
                            all_ptr[aq] = pi + 1

                    ek = events[k]
                    if ek[0] == "DEAD":
                        continue
                    if ek[0] == "NOT":
                        xq, xv = ek[1], ek[2]
                        if xq in anchor and diag.has_vertex(xv):
                            anc = anchor[xq]
                            prv = prev_v[anc]
                            nxt = next_v[xv]
                            if prv is None or nxt is None or not diag.connected(anc, xv):
                                ok_push = False
                                break
                            et_prv = diag.edge_type(prv, anc)
                            need_buf = (
                                (diag.type(prv) == VT_X and et_prv == ET_SIMPLE)
                                or (diag.type(prv) == VT_Z and et_prv == ET_HADAMARD)
                            )
                            buf_z = None
                            if need_buf:
                                buf_z = diag.add_node(prv, anc, VT_Z)
                                if buf_z is None:
                                    ok_push = False
                                    break
                            before_nbs = set(diag.neighbors(anc))
                            if not diag.pi_commute(anc):
                                ok_push = False
                                break
                            created_vs = set(diag.neighbors(anc)) - before_nbs
                            if len(created_vs) != 1:
                                ok_push = False
                                break
                            new_xpi = next(iter(created_vs))
                            if not diag.remove_node(xv):
                                ok_push = False
                                break
                            if buf_z is not None:
                                diag.remove_node(buf_z)
                            mid_pi = diag.unfuse(hub_x, 1, [leaf])
                            if mid_pi is None or not diag.pi_commute(leaf) or not diag.remove_node(mid_pi):
                                ok_push = False
                                break
                            leaf_sign = -leaf_sign
                            _link(prv, new_xpi)
                            _link(new_xpi, anc)
                            _link(anc, nxt)
                            ek[2] = new_xpi
                    elif ek[0] == "ZPHASE":
                        zq, zv, zph = ek[1], ek[2], ek[3]
                        if zq in anchor and diag.has_vertex(zv):
                            anc = anchor[zq]
                            prv = prev_v[anc]
                            nxt = next_v[zv]
                            if nxt is None or not diag.connected(anc, zv):
                                ok_push = False
                                break
                            zv_surv = diag.fuse_nodes(zv, anc)
                            if zv_surv is None:
                                ok_push = False
                                break
                            new_anc = diag.unfuse(zv_surv, 0, [nxt, hub_x])
                            if new_anc is None:
                                ok_push = False
                                break
                            _link(prv, zv_surv)
                            _link(zv_surv, new_anc)
                            _link(new_anc, nxt)
                            ek[2] = zv_surv
                            anchor[zq] = new_anc
                    elif ek[0] == "CZ":
                        for idx_q, idx_v in ((1, 3), (2, 4)):
                            zq, zv = ek[idx_q], ek[idx_v]
                            if zq in anchor and diag.has_vertex(zv):
                                anc = anchor[zq]
                                prv = prev_v[anc]
                                nxt = next_v[zv]
                                if nxt is None or not diag.connected(anc, zv):
                                    ok_push = False
                                    break
                                zv_surv = diag.fuse_nodes(zv, anc)
                                if zv_surv is None:
                                    ok_push = False
                                    break
                                new_anc = diag.unfuse(zv_surv, 0, [nxt, hub_x])
                                if new_anc is None:
                                    ok_push = False
                                    break
                                _link(prv, zv_surv)
                                _link(zv_surv, new_anc)
                                _link(new_anc, nxt)
                                ek[idx_v] = zv_surv
                                anchor[zq] = new_anc
                        if not ok_push:
                            break
                    elif ek[0] == "ZDIAG":
                        for pair in ek[1]:
                            zq, zv = pair[0], pair[1]
                            if zq in anchor and diag.has_vertex(zv):
                                anc = anchor[zq]
                                prv = prev_v[anc]
                                nxt = next_v[zv]
                                if nxt is None or not diag.connected(anc, zv):
                                    ok_push = False
                                    break
                                zv_surv = diag.fuse_nodes(zv, anc)
                                if zv_surv is None:
                                    ok_push = False
                                    break
                                new_anc = diag.unfuse(zv_surv, 0, [nxt, hub_x])
                                if new_anc is None:
                                    ok_push = False
                                    break
                                _link(prv, zv_surv)
                                _link(zv_surv, new_anc)
                                _link(new_anc, nxt)
                                pair[1] = zv_surv
                                anchor[zq] = new_anc
                        if not ok_push:
                            break
                    elif ek[0] == "CNOT":
                        ck, tk, zc, xt = ek[1], ek[2], ek[3], ek[4]
                        if ck not in anchor and tk not in anchor:
                            continue
                        nxt_c = next_v[zc]
                        nxt_t = next_v[xt]
                        if nxt_c is None or nxt_t is None:
                            ok_push = False
                            break

                        if tk not in anchor:
                            anc_c = anchor[ck]
                            prv_c = prev_v[anc_c]
                            zc_surv = diag.fuse_nodes(zc, anc_c)
                            if zc_surv is None:
                                ok_push = False
                                break
                            new_anc_c = diag.unfuse(zc_surv, 0, [nxt_c, hub_x])
                            if new_anc_c is None:
                                ok_push = False
                                break
                            _link(prv_c, zc_surv)
                            _link(zc_surv, new_anc_c)
                            _link(new_anc_c, nxt_c)
                            ek[3] = zc_surv
                            anchor[ck] = new_anc_c
                        else:
                            anc_t = anchor[tk]
                            prv_t = prev_v[anc_t]
                            bi = diag.bialgebra(anc_t, xt, hub_x, zc)
                            if bi is None:
                                ok_push = False
                                break
                            u_x, u_z = bi
                            hub_surv = diag.fuse_nodes(hub_x, u_x)
                            zc_surv = diag.fuse_nodes(zc, u_z)
                            if hub_surv is None or zc_surv is None:
                                ok_push = False
                                break
                            hub_x = hub_surv
                            _link(prv_t, anc_t)
                            _link(anc_t, xt)
                            _link(xt, nxt_t)
                            anchor[tk] = xt
                            ek[4] = anc_t

                            if ck in anchor:
                                anc_c = anchor.pop(ck)
                                all_ptr.pop(ck, None)
                                prv_c = prev_v[anc_c]
                                zc_surv = diag.fuse_nodes(zc_surv, anc_c)
                                if zc_surv is None:
                                    ok_push = False
                                    break
                                _link(prv_c, zc_surv)
                                _link(zc_surv, nxt_c)
                                ek[3] = zc_surv
                            else:
                                prv_c = prev_v[zc]
                                new_anc_c = diag.unfuse(zc_surv, 0, [nxt_c, hub_x])
                                if new_anc_c is None:
                                    ok_push = False
                                    break
                                _link(prv_c, zc_surv)
                                _link(zc_surv, new_anc_c)
                                _link(new_anc_c, nxt_c)
                                ek[3] = zc_surv
                                anchor[ck] = new_anc_c
                                all_ptr[ck] = bisect_right(wire_all[ck], k)

                if not ok_push or len(anchor) != 1 or diag.vertex_degree(hub_x) != 2:
                    break

                # Merge `leaf` directly into `v_target`!
                anc_final = anchor[v_q]
                prv_f = prev_v[anc_final]
                nxt_v = next_v[v_target]
                diag.remove_node(hub_x)
                anc_final = diag.fuse_nodes(anc_final, leaf)  # type: ignore[assignment]
                v_surv = diag.fuse_nodes(v_target, anc_final)  # type: ignore[assignment]
                if v_surv is None:
                    break
                new_ph = (v_ph + leaf_sign * u_ph) % 2
                if new_ph == 0 and diag.vertex_degree(v_surv) == 2:
                    diag.remove_node(v_surv)
                    _link(prv_f, nxt_v)
                    events[target_ev_idx] = ["DEAD"]
                else:
                    _link(prv_f, v_surv)
                    _link(v_surv, nxt_v)
                    events[target_ev_idx][2] = v_surv
                    events[target_ev_idx][3] = new_ph

                any_teleported = True
                teleports_done += 1

    if any_teleported:
        atomic_remove_all_ids(diag)
    return any_teleported


# ---------------------------------------------------------------------------
# 8. Pure-Atomic Graph-Like Reduction & Multi-Plan Extraction
# ---------------------------------------------------------------------------

def atomic_graph_like_reduce(
    diag: AtomicZXDiagram,
    max_lcomp_deg: Optional[int] = None,
    max_pivot_deg_sum: Optional[int] = None,
    max_rounds: int = 25,
) -> None:
    """Pure-atomic graph-like ZX simplification (deleting lcomp + interior/boundary/gadget pivot +
    Clifford leaf cleanup + O(k) phase-gadget merger), using ZERO PyZX simplification macros!
    """
    atomic_to_graph_like(diag)
    bnds = set(diag.inputs()) | set(diag.outputs())

    for _ in range(max_rounds):
        changed = False
        atomic_spider_simp_all(diag)
        atomic_remove_all_ids(diag)
        atomic_spider_simp_all(diag)

        # 0. Clean Clifford degree-1 leaves (phase 0/pi via copy; phase +-pi/2 via change_s_color+fuse)
        for leaf in list(diag.vertices()):
            if not diag.has_vertex(leaf) or leaf in bnds or diag.vertex_degree(leaf) != 1:
                continue
            if diag.type(leaf) not in (VT_Z, VT_X):
                continue
            nb = diag.neighbors(leaf)[0]
            if nb in bnds or diag.type(nb) not in (VT_Z, VT_X):
                continue
            lp = diag.phase(leaf) % 2
            et = diag.edge_type(leaf, nb)
            if lp in (0, 1):
                if (diag.type(leaf) == diag.type(nb) and et == ET_HADAMARD) or (
                    diag.type(leaf) != diag.type(nb) and et == ET_SIMPLE
                ):
                    if diag.copy(leaf) is not None:
                        changed = True
                elif diag.type(leaf) == diag.type(nb) and et == ET_SIMPLE:
                    if diag.fuse_nodes(nb, leaf) is not None:
                        changed = True
            elif lp in (Fraction(1, 2), Fraction(3, 2)):
                if diag.type(leaf) == diag.type(nb) and et == ET_HADAMARD:
                    if diag.color_change(leaf) and diag.change_s_color(leaf):
                        if diag.fuse_nodes(nb, leaf) is not None:
                            changed = True
                elif diag.type(leaf) != diag.type(nb) and et == ET_SIMPLE:
                    if diag.change_s_color(leaf) and diag.fuse_nodes(nb, leaf) is not None:
                        changed = True
        if changed:
            atomic_remove_scalars(diag)
            atomic_spider_simp_all(diag)
            atomic_remove_all_ids(diag)

        # 1. Atomic deleting lcomp on interior +-pi/2 spiders
        for v in list(diag.vertices()):
            if not diag.has_vertex(v) or diag.type(v) != VT_Z:
                continue
            if (diag.phase(v) % 2) not in (Fraction(1, 2), Fraction(3, 2)):
                continue
            deg = diag.vertex_degree(v)
            if max_lcomp_deg is not None and deg > max_lcomp_deg:
                continue
            nbs = diag.neighbors(v)
            if any(nb in bnds or diag.type(nb) != VT_Z or diag.edge_type(v, nb) != ET_HADAMARD for nb in nbs):
                continue
            if atomic_deleting_lcomp(diag, v):
                changed = True

        # 2. Atomic interior Pauli pivot (drain all interior Pauli edges!)
        piv_budget = 64
        while piv_budget > 0:
            did_piv = False
            for u, v in list(diag.edges()):
                if not (diag.has_vertex(u) and diag.has_vertex(v)):
                    continue
                if diag.type(u) != VT_Z or diag.type(v) != VT_Z or diag.edge_type(u, v) != ET_HADAMARD:
                    continue
                if (diag.phase(u) % 2) not in (0, 1) or (diag.phase(v) % 2) not in (0, 1):
                    continue
                if max_pivot_deg_sum is not None and (diag.vertex_degree(u) + diag.vertex_degree(v) > max_pivot_deg_sum):
                    continue
                if any(nb in bnds or diag.type(nb) != VT_Z or diag.edge_type(u, nb) != ET_HADAMARD for nb in diag.neighbors(u)):
                    continue
                if any(nb in bnds or diag.type(nb) != VT_Z or diag.edge_type(v, nb) != ET_HADAMARD for nb in diag.neighbors(v)):
                    continue
                if atomic_interior_pivot(diag, u, v):
                    changed = True
                    did_piv = True
                    piv_budget -= 1
                    break
            if not did_piv:
                break

        # 3a. Atomic phase-gadget creation (pivot_gadget) BEFORE boundary pivot!
        if not changed and max_pivot_deg_sum is None:
            for u, v in list(diag.edges()):
                if not (diag.has_vertex(u) and diag.has_vertex(v)):
                    continue
                if diag.type(u) != VT_Z or diag.type(v) != VT_Z or diag.edge_type(u, v) != ET_HADAMARD:
                    continue
                pair = None
                for a, b in ((u, v), (v, u)):
                    if (
                        (diag.phase(a) % 2) in (0, 1)
                        and (diag.phase(b) % 2) not in (0, 1)
                        and diag.vertex_degree(b) >= 2
                        and all(nb not in bnds and diag.type(nb) == VT_Z and diag.edge_type(a, nb) == ET_HADAMARD for nb in diag.neighbors(a))
                        and all(nb not in bnds and diag.type(nb) == VT_Z and diag.edge_type(b, nb) == ET_HADAMARD for nb in diag.neighbors(b))
                    ):
                        if not any(diag.vertex_degree(nb) == 1 for nb in diag.neighbors(a)):
                            pair = (a, b)
                            break
                if pair is not None:
                    a, b = pair
                    leaf_b = diag.unfuse(b, diag.phase(b), [])
                    if leaf_b is not None:
                        if atomic_gadget_or_boundary_pivot(diag, a, b, leaf_b):
                            changed = True
                            break

        # 3b. Atomic phase-gadget fusion (merge all identical-target gadget pairs!)
        gadgets_by_targets: Dict[Tuple[int, ...], List[Tuple[int, int]]] = {}
        for leaf in list(diag.vertices()):
            if not diag.has_vertex(leaf) or diag.type(leaf) != VT_Z or diag.vertex_degree(leaf) != 1:
                continue
            hub = diag.neighbors(leaf)[0]
            if (
                hub in bnds
                or diag.type(hub) != VT_Z
                or (diag.phase(hub) % 2) != 0
                or diag.edge_type(leaf, hub) != ET_HADAMARD
            ):
                continue
            targs = tuple(sorted(nb for nb in diag.neighbors(hub) if nb != leaf))
            if targs and all(diag.type(t) == VT_Z and diag.edge_type(hub, t) == ET_HADAMARD for t in targs):
                gadgets_by_targets.setdefault(targs, []).append((hub, leaf))

        for targs, glist in gadgets_by_targets.items():
            if len(glist) >= 2:
                (h1, l1), (h2, l2) = glist[0], glist[1]
                if all(diag.has_vertex(x) for x in (h1, l1, h2, l2)):
                    if atomic_merge_phase_gadgets(diag, h1, l1, h2, l2):
                        changed = True

        # 4. Atomic boundary Pauli pivot (only after interior pivots & phase-gadget fusion!)
        if not changed:
            for u, v in list(diag.edges()):
                if not (diag.has_vertex(u) and diag.has_vertex(v)):
                    continue
                if diag.type(u) != VT_Z or diag.type(v) != VT_Z or diag.edge_type(u, v) != ET_HADAMARD:
                    continue
                if max_pivot_deg_sum is not None and (diag.vertex_degree(u) + diag.vertex_degree(v) > max_pivot_deg_sum):
                    continue
                pair_b = None
                for a, b in ((u, v), (v, u)):
                    if (diag.phase(a) % 2) not in (0, 1):
                        continue
                    nbs_a = diag.neighbors(a)
                    if any(nb in bnds or diag.type(nb) != VT_Z or diag.edge_type(a, nb) != ET_HADAMARD for nb in nbs_a):
                        continue
                    if any(diag.vertex_degree(nb) == 1 for nb in nbs_a):
                        continue
                    nbs_b = diag.neighbors(b)
                    b_bnds = [nb for nb in nbs_b if nb in bnds]
                    if len(b_bnds) != 1:
                        continue
                    bnd = b_bnds[0]
                    if all(
                        diag.type(nb) == VT_Z and diag.edge_type(b, nb) == ET_HADAMARD
                        for nb in nbs_b
                        if nb != bnd
                    ):
                        pair_b = (a, b, bnd)
                        break
                if pair_b is not None:
                    a, b, bnd = pair_b
                    b_ext = diag.unfuse(b, diag.phase(b), [bnd])
                    if b_ext is not None:
                        if atomic_gadget_or_boundary_pivot(diag, a, b, b_ext):
                            changed = True
                            break

        if not changed:
            break

    atomic_spider_simp_all(diag)
    atomic_remove_all_ids(diag)


def atomic_extract_graph_like(diag: AtomicZXDiagram, max_steps: int = 8000) -> bool:
    """Pure-atomic graph-like -> `circuit-like` (D == 0) in-diagram frontier extractor!

    Uses ONLY `AtomicZXDiagram` (axiom-sandbox) primitives (`unfuse`, `add_node`, `color_change`,
    `remove_node`, `convert_edge_simp2H`, `atomic_frontier_cnot`, `atomic_gadget_or_boundary_pivot`)
    and multi-plan CNOT biadjacency row-reduction (`_select_best_frontier_cnots`).
    """
    from ._extract_helpers import select_best_frontier_cnots as _select_best_frontier_cnots

    if diag.circuit_likeness().is_circuit_like:
        return True

    atomic_to_graph_like(diag)

    inputs = list(diag.inputs())
    outputs = list(diag.outputs())
    inputs_set = set(inputs)

    frontier: List[int] = []
    tail_of: Dict[int, int] = {}
    extracted: Set[int] = set(outputs)

    for out_v in outputs:
        nb = diag.neighbors(out_v)[0]
        if nb in inputs_set:
            continue
        if diag.edge_type(out_v, nb) == ET_HADAMARD:
            mid = diag.add_node(out_v, nb, VT_Z)
            if mid is None:
                return False
            extracted.add(mid)
            tail_of[nb] = mid
            frontier.append(nb)
        else:
            tail_of[nb] = out_v
            frontier.append(nb)

    def _clean_frontier() -> None:
        nonlocal frontier
        while True:
            did = False
            for f in list(frontier):
                if not diag.has_vertex(f):
                    continue
                tail = tail_of[f]
                pf = diag.phase(f) % 2
                if pf != 0:
                    new_tail = diag.unfuse(f, pf, [tail])
                    if new_tail is not None:
                        extracted.add(new_tail)
                        tail_of[f] = new_tail
                        tail = new_tail
                        did = True
                f_set = set(frontier)
                f_nbs = [nb for nb in diag.neighbors(f) if nb in f_set and nb != f]
                for other_f in f_nbs:
                    if not diag.connected(f, other_f):
                        continue
                    tail_f = tail_of[f]
                    tail_o = tail_of[other_f]
                    nf = diag.unfuse(f, 0, [tail_f, other_f])
                    if nf is None:
                        continue
                    no = diag.unfuse(other_f, 0, [tail_o, nf])
                    if no is None:
                        continue
                    extracted.add(nf)
                    extracted.add(no)
                    tail_of[f] = nf
                    tail_of[other_f] = no
                    did = True

            next_frontier: List[int] = []
            for f in frontier:
                if not diag.has_vertex(f):
                    continue
                # Ensure all unextracted non-input neighbors are Z-spiders via HADAMARD edges!
                for nb in list(diag.neighbors(f)):
                    if nb in extracted or nb in frontier:
                        continue
                    if nb in inputs_set:
                        continue
                    if diag.type(nb) == VT_X:
                        diag.color_change(nb)
                        did = True
                    if diag.connected(f, nb) and diag.type(nb) == VT_Z and diag.edge_type(f, nb) == ET_SIMPLE:
                        f_surv = diag.fuse_nodes(f, nb)
                        if f_surv is not None and f_surv != f:
                            tail_of[f_surv] = tail_of[f]
                            f = f_surv
                        did = True

                unext = [nb for nb in diag.neighbors(f) if nb not in extracted]
                if len(unext) == 0:
                    extracted.add(f)
                    did = True
                elif len(unext) == 1:
                    w = unext[0]
                    if w in inputs_set:
                        extracted.add(f)
                        did = True
                        continue
                    if diag.edge_type(f, w) == ET_HADAMARD:
                        mid = diag.add_node(f, w, VT_Z)
                        if mid is None:
                            return
                        extracted.add(f)
                        extracted.add(mid)
                        if w not in next_frontier and w not in extracted:
                            tail_of[w] = mid
                            next_frontier.append(w)
                    else:
                        extracted.add(f)
                        if w not in next_frontier and w not in extracted:
                            tail_of[w] = f
                            next_frontier.append(w)
                    did = True
                else:
                    # If f has >= 2 unextracted neighbors and one is an input boundary, buffer the input with a Z(0) spider!
                    for w in list(unext):
                        if w in inputs_set and diag.connected(f, w):
                            if diag.edge_type(f, w) == ET_SIMPLE:
                                diag.convert_edge_simp2H(f, w, VT_Z)
                            else:
                                diag.add_node(f, w, VT_Z)
                            did = True
                    next_frontier.append(f)
            frontier = next_frontier
            if not did:
                break

    best_unext_rem = 1 << 30
    stagnant_steps = 0
    for _step in range(max_steps):
        _clean_frontier()
        if not frontier:
            break

        f_list = list(frontier)
        f_set = set(f_list)
        unext_nbs_set: Set[int] = set()
        for f in f_list:
            for nb in diag.neighbors(f):
                if nb not in extracted and nb not in f_set:
                    unext_nbs_set.add(nb)

        if not unext_nbs_set:
            break

        # Guard against non-gFlow / malformed graphs causing oscillating CNOT/pivot loops
        unext_total = diag.num_vertices() - len(extracted)
        if unext_total < best_unext_rem:
            best_unext_rem = unext_total
            stagnant_steps = 0
        else:
            stagnant_steps += 1
            if stagnant_steps >= 64:
                return False

        # 1. Check for phase-gadget hub adjacent to frontier -> atomic gadget pivot!
        pivoted_gadget = False
        for hub in sorted(unext_nbs_set):
            if hub in inputs_set or diag.type(hub) != VT_Z or (diag.phase(hub) % 2) not in (0, 1):
                continue
            leaves = [
                nb for nb in diag.neighbors(hub)
                if nb not in extracted and nb not in inputs_set and diag.vertex_degree(nb) == 1
            ]
            if not leaves:
                continue
            f_cands = [f for f in diag.neighbors(hub) if f in f_set]
            if f_cands:
                f_sel = f_cands[0]
                tail_f = tail_of[f_sel]
                if atomic_gadget_or_boundary_pivot(diag, hub, f_sel, tail_f):
                    cand_nbs = [nb for nb in diag.neighbors(tail_f) if nb not in extracted]
                    if cand_nbs:
                        new_f = cand_nbs[0]
                        frontier = [new_f if x == f_sel else x for x in frontier]
                        tail_of[new_f] = tail_f
                        if diag.edge_type(new_f, tail_f) == ET_HADAMARD:
                            mid = diag.add_node(tail_f, new_f, VT_Z)
                            if mid is not None:
                                extracted.add(mid)
                                tail_of[new_f] = mid
                    pivoted_gadget = True
                    break
        if pivoted_gadget:
            continue

        # 2. Multi-plan CNOT biadjacency reduction using `_select_best_frontier_cnots`!
        nb_list = sorted(unext_nbs_set)
        best_cnots, _, _ = _select_best_frontier_cnots(diag.peek_graph_copy(), f_list, nb_list)
        if not best_cnots:
            did_fb = False
            for hub in nb_list:
                if hub in inputs_set or (diag.phase(hub) % 2) not in (0, 1):
                    continue
                f_cands = [f for f in diag.neighbors(hub) if f in f_set]
                if f_cands:
                    f_sel = f_cands[0]
                    tail_f = tail_of[f_sel]
                    if atomic_gadget_or_boundary_pivot(diag, hub, f_sel, tail_f):
                        cand_nbs = [nb for nb in diag.neighbors(tail_f) if nb not in extracted]
                        if cand_nbs:
                            new_f = cand_nbs[0]
                            frontier = [new_f if x == f_sel else x for x in frontier]
                            tail_of[new_f] = tail_f
                            if diag.edge_type(new_f, tail_f) == ET_HADAMARD:
                                mid = diag.add_node(tail_f, new_f, VT_Z)
                                if mid is not None:
                                    extracted.add(mid)
                                    tail_of[new_f] = mid
                        did_fb = True
                        break
            if not did_fb:
                return False
            continue

        for cnot_gate in best_cnots:
            fc = f_list[cnot_gate.control]
            ft = f_list[cnot_gate.target]
            oc = tail_of[fc]
            ot = tail_of[ft]
            res_cn = atomic_frontier_cnot(diag, fc, oc, ft, ot)
            if res_cn is None:
                return False
            new_fc, c_node, new_ft, t_node = res_cn
            extracted.add(c_node)
            extracted.add(t_node)
            f_list[cnot_gate.control] = new_fc
            f_list[cnot_gate.target] = new_ft
            tail_of[new_fc] = c_node
            tail_of[new_ft] = t_node
        frontier = f_list

    atomic_remove_all_ids(diag)
    return diag.circuit_likeness().is_circuit_like
