"""Pure-Atomic ZX-Calculus Rewrite Kernel strictly aligned with the elementary-axiom sandbox.

Every single diagram mutation MUST be one of the atomic ZX actions defined in
the elementary-axiom sandbox (with bundled PyZX bugfixes to `pi_commute` and
`GraphS.add_edge`):

  Node Actions (9 + scalar cleanup):
    - `remove_node(v)`
    - `remove_hadamard(v)`
    - `color_change(v)`
    - `pi_commute(v)`
    - `copy(v)`
    - `split_hadamard(v, mode)`
    - `unfuse(v, new_node_phase, new_node_neighbors)`
    - `fuse_to_hadamard(v)`
    - `change_s_color(v)`
    - `remove_scalar_node(v)`   (degree-0 global scalar vertex cleanup, phase != 1)

  Edge / Wire Actions (6 + parallel CNOT identity bridge):
    - `fuse_nodes(v1, v2)`
    - `convert_edge_H2simp(s, t)`
    - `convert_edge_simp2H(s, t, ty)`
    - `add_node(s, t, ty)`
    - `bialgebra(v_i, v_j, t_i, t_j)`
    - `lcomp(v, o)`
    - `add_cnots(s_i, t_i, s_j, t_j)`  (exact CNOT*CNOT = I bridge)

ZERO PyZX composite/black-box simplification macros (`teleport_reduce`, `full_reduce`,
`to_gh`, `to_graph_like`, `spider_simp`, `pivot_NOT_REWORKED`, `gadget_simp`, etc.)
exist anywhere in this kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, List, Optional, Sequence, Tuple, Union

import pyzx as zx
from pyzx.rewrite_rules.color_change_rule import color_change_diagram
from pyzx.utils import (
    EdgeType,
    VertexType,
    get_z_box_label,
    set_z_box_label,
    vertex_is_z_like,
    vertex_is_zx_like,
)

from .circuit_like import CircuitLikeReport, evaluate_circuit_likeness, readout_circuit


VT_BOUNDARY = VertexType.BOUNDARY
VT_Z = VertexType.Z
VT_X = VertexType.X
VT_HBOX = VertexType.H_BOX

ET_SIMPLE = EdgeType.SIMPLE
ET_HADAMARD = EdgeType.HADAMARD

AtomicTraceEntry = Tuple[str, Tuple[Any, ...]]

# Exact allowed atomic action vocabulary from the elementary-axiom sandbox
ALLOWED_ATOMIC_OPS = frozenset(
    {
        "remove_node",
        "remove_hadamard",
        "color_change",
        "pi_commute",
        "copy",
        "split_hadamard",
        "unfuse",
        "fuse_to_hadamard",
        "change_s_color",
        "remove_scalar_node",
        "fuse_nodes",
        "convert_edge_H2simp",
        "convert_edge_simp2H",
        "add_node",
        "bialgebra",
        "lcomp",
        "add_cnots",
    }
)


# ---------------------------------------------------------------------------
# Apply bundled PyZX bugfixes (once)
# ---------------------------------------------------------------------------
_PATCHES_APPLIED = False


def apply_pyzx_patches() -> None:
    """Apply the exact `fixed_pi_commute` and `fixed_add_edge` patches from the bundled PyZX patches."""
    global _PATCHES_APPLIED
    if _PATCHES_APPLIED:
        return

    def fixed_unsafe_pi_commute(g: zx.Graph, v: int) -> bool:
        swap_color = False
        if g.type(v) == VertexType.X:
            swap_color = True
            color_change_diagram(g)

        g.set_phase(v, -g.phase(v))
        ns = g.neighbors(v)
        for w in list(ns):
            e = g.edge(v, w)
            et = g.edge_type(e)
            if (g.type(w) == VertexType.Z and et == EdgeType.HADAMARD) or (
                g.type(w) == VertexType.X and et == EdgeType.SIMPLE
            ):
                g.add_to_phase(w, 1)
            else:
                g.remove_edge(e)
                c = g.add_vertex(
                    VertexType.X,
                    phase=1,
                    qubit=0.5 * (g.qubit(v) + g.qubit(w)),
                    row=0.5 * (g.row(v) + g.row(w)),
                )
                g.add_edge((v, c))
                g.add_edge((c, w), edgetype=et)

        if swap_color:
            color_change_diagram(g)
        return True

    def fixed_pi_commute(g: zx.Graph, v: int) -> bool:
        if zx.check_pi_commute(g, v):
            return fixed_unsafe_pi_commute(g, v)
        return False

    def fixed_add_edge(self, edge_pair, edgetype=EdgeType.SIMPLE):
        s, t = edge_pair
        t1 = self.ty[s]
        t2 = self.ty[t]
        if s == t:
            if not vertex_is_zx_like(t1) or not vertex_is_zx_like(t2):
                raise ValueError(
                    "Unexpected vertex type, it should be either z or x for a self-loop"
                )
            if edgetype == EdgeType.SIMPLE:
                return edge_pair
            elif edgetype == EdgeType.HADAMARD:
                self.add_to_phase(s, 1)
                return edge_pair
            else:
                raise ValueError("The edge you are adding is not an accepted type")

        if t not in self.graph[s]:
            self.nedges += 1
            self.graph[s][t] = edgetype
            self.graph[t][s] = edgetype
        else:
            if vertex_is_zx_like(t1) and vertex_is_zx_like(t2):
                et1 = self.graph[s][t]
                if vertex_is_z_like(t1) == vertex_is_z_like(t2):
                    fuse_t, hopf_t = (EdgeType.SIMPLE, EdgeType.HADAMARD)
                else:
                    fuse_t, hopf_t = (EdgeType.HADAMARD, EdgeType.SIMPLE)

                if edgetype == fuse_t and et1 == fuse_t:
                    pass
                elif (edgetype == fuse_t and et1 == hopf_t) or (
                    edgetype == hopf_t and et1 == fuse_t
                ):
                    self.set_edge_type((s, t), fuse_t)
                    if t1 == VertexType.Z_BOX:
                        set_z_box_label(self, s, get_z_box_label(self, s) * -1)
                    else:
                        self.add_to_phase(s, 1)
                    self.scalar.add_power(-1)
                elif edgetype == hopf_t and et1 == hopf_t:
                    self.remove_edge((s, t))
                    self.scalar.add_power(-2)
                else:
                    raise ValueError(f"Got unexpected edge types: {t1}, {t2}")
            elif t1 == VertexType.H_BOX or t2 == VertexType.H_BOX:
                et1 = self.graph[s][t]
                had, non_had = (s, t) if t1 == VertexType.H_BOX else (t, s)
                if (
                    not vertex_is_zx_like(self.ty[non_had])
                    or self.vertex_degree(had) != 1
                    or (self.phase(had) % 2) != 1
                ):
                    raise ValueError(
                        f"Cannot reduce parallel edge incident to H_BOX {had} and {non_had} "
                        f"(deg={self.vertex_degree(had)}, phase={self.phase(had)}, other_type={self.ty[non_had]})"
                    )
                if et1 == edgetype:
                    self.add_to_phase(non_had, 1)
                else:
                    self.scalar.add_power(1)
                self.remove_edge((had, non_had))
                self.remove_vertex(had)
            else:
                raise ValueError(
                    f"Attempted to add unreducible parallel edge {edge_pair}, types: {t1}, {t2}"
                )
        return edge_pair

    def fast_remove_vertices(self, vertices):
        """Amortized O(1) drop-in replacement for PyZX GraphS.remove_vertices.

        Preserves 100% bit-for-bit identical `self._vindex` to PyZX's
        `max(self.vertices(), default=0) + 1`, avoiding O(|V|) full-graph scan on every deletion!
        """
        for v in vertices:
            vs = list(self.graph[v])
            for v1 in vs:
                if v1 == v:
                    self.nedges -= 1
                    continue
                self.nedges -= 1
                del self.graph[v][v1]
                del self.graph[v1][v]
            del self.graph[v]
            del self.ty[v]
            del self._phase[v]
            if v in self._inputs:
                self._inputs = tuple(u for u in self._inputs if u != v)
            if v in self._outputs:
                self._outputs = tuple(u for u in self._outputs if u != v)
            self._qindex.pop(v, None)
            self._rindex.pop(v, None)
            self.phase_index.pop(v, None)
            self._grounds.discard(v)
            self._vdata.pop(v, None)
        # Amortized O(1) exact update of self._vindex == max(self.graph, default=-1) + 1
        vi = self._vindex
        gmap = self.graph
        if not gmap:
            self._vindex = 1
        else:
            while vi > 0 and (vi - 1) not in gmap:
                vi -= 1
            self._vindex = vi

    zx.pi_commute = fixed_pi_commute
    zx.graph.graph_s.GraphS.add_edge = fixed_add_edge
    zx.graph.graph_s.GraphS.remove_vertices = fast_remove_vertices
    _PATCHES_APPLIED = True


apply_pyzx_patches()


# ---------------------------------------------------------------------------
# Exact atomic action implementations from the elementary-axiom sandbox
# ---------------------------------------------------------------------------

def _act_remove_node(g: zx.Graph, v: int) -> None:
    if len(g.incident_edges(v)) != 2:
        raise ValueError("Node is not degree 2")
    if (g.phase(v) % 2) != 0:
        raise ValueError("Node phase is not 0")
    if g.type(v) not in (VT_Z, VT_X):
        raise ValueError("Node is not Z or X type")
    neigh = list(g.neighbors(v))
    if len(neigh) == 2:
        s, t = neigh[0], neigh[1]
    else:
        s = t = neigh[0]
    e1 = g.edge(v, s)
    e2 = g.edge(v, t)
    et = ET_SIMPLE if g.edge_type(e1) == g.edge_type(e2) else ET_HADAMARD
    if s == t and not vertex_is_zx_like(g.type(s)):
        raise ValueError("Removing node would create self-loop on non-ZX vertex")
    if s != t and g.connected(s, t):
        if g.type(s) == VT_BOUNDARY or g.type(t) == VT_BOUNDARY:
            raise ValueError("Removing node would create unreducible parallel edge incident to a boundary")
        if g.type(s) == VT_HBOX or g.type(t) == VT_HBOX:
            had, non_had = (s, t) if g.type(s) == VT_HBOX else (t, s)
            if (
                not vertex_is_zx_like(g.type(non_had))
                or g.vertex_degree(had) != 2
                or (g.phase(had) % 2) != 1
            ):
                raise ValueError("Removing node would create unreducible parallel edge incident to H_BOX")
    g.remove_vertex(v)
    g.add_edge((s, t), et)


def _act_remove_hadamard(g: zx.Graph, v: int) -> None:
    if g.type(v) != VT_HBOX:
        raise ValueError("Node is not H box")
    if (g.phase(v) % 2) != 1:
        raise ValueError("H box phase is not 1 (not a standard Hadamard)")
    nbrs = list(g.neighbors(v))
    if len(nbrs) != 2:
        raise ValueError("H box does not have 2 neighbors")
    s, t = nbrs[0], nbrs[1]
    e1 = g.edge(v, s)
    e2 = g.edge(v, t)
    et = ET_SIMPLE if g.edge_type(e1) != g.edge_type(e2) else ET_HADAMARD
    if s == t and not vertex_is_zx_like(g.type(s)):
        raise ValueError("Removing Hadamard would create self-loop on non-ZX vertex")
    if s != t and g.connected(s, t):
        if g.type(s) == VT_BOUNDARY or g.type(t) == VT_BOUNDARY:
            raise ValueError("Removing Hadamard would create unreducible parallel edge incident to a boundary")
        if g.type(s) == VT_HBOX or g.type(t) == VT_HBOX:
            had, non_had = (s, t) if g.type(s) == VT_HBOX else (t, s)
            if (
                not vertex_is_zx_like(g.type(non_had))
                or g.vertex_degree(had) != 2
                or (g.phase(had) % 2) != 1
            ):
                raise ValueError("Removing Hadamard would create unreducible parallel edge incident to H_BOX")
    g.remove_vertex(v)
    g.add_edge((s, t), et)


def _act_add_node(g: zx.Graph, s: int, t: int, ty: VertexType = VT_Z) -> int:
    if ty not in (VT_Z, VT_X):
        raise ValueError("Node type must be Z or X")
    e = g.edge(s, t)
    et = g.edge_type(e)
    g.remove_edge(e)
    v = g.add_vertex(ty, qubit=(g.qubit(s) + g.qubit(t)) / 2, row=(g.row(s) + g.row(t)) / 2)
    g.add_edge((s, v), et)
    g.add_edge((v, t), ET_SIMPLE)
    return int(v)


def _act_add_cnots(
    g: zx.Graph, s_i: int, t_i: int, s_j: int, t_j: int
) -> Tuple[int, int, int, int]:
    if s_i not in g.neighbors(t_i):
        raise ValueError("No edge between s_i and t_i")
    if s_j not in g.neighbors(t_j):
        raise ValueError("No edge between s_j and t_j")
    if {s_i, t_i} == {s_j, t_j}:
        raise ValueError("add_cnots requires two distinct edges")
    ty_i = g.edge_type(g.edge(s_i, t_i))
    ty_j = g.edge_type(g.edge(s_j, t_j))

    r_si, r_ti = g.row(s_i), g.row(t_i)
    r_sj, r_tj = g.row(s_j), g.row(t_j)
    i_1 = g.add_vertex(VT_Z, qubit=g.qubit(s_i), row=r_si + (r_ti - r_si) / 3.0, phase=0)
    j_1 = g.add_vertex(VT_X, qubit=g.qubit(s_j), row=r_sj + (r_tj - r_sj) / 3.0, phase=0)
    i_2 = g.add_vertex(VT_Z, qubit=g.qubit(s_i), row=r_si + 2.0 * (r_ti - r_si) / 3.0, phase=0)
    j_2 = g.add_vertex(VT_X, qubit=g.qubit(s_j), row=r_sj + 2.0 * (r_tj - r_sj) / 3.0, phase=0)

    g.add_edge((s_i, i_1), ty_i)
    g.add_edge((s_j, j_1), ty_j)
    g.add_edge((i_1, j_1), ET_SIMPLE)
    g.add_edge((i_1, i_2), ET_SIMPLE)
    g.add_edge((j_1, j_2), ET_SIMPLE)
    g.add_edge((i_2, j_2), ET_SIMPLE)
    g.add_edge((i_2, t_i), ET_SIMPLE)
    g.add_edge((j_2, t_j), ET_SIMPLE)
    g.remove_edge(g.edge(s_i, t_i))
    g.remove_edge(g.edge(s_j, t_j))
    return int(i_1), int(i_2), int(j_1), int(j_2)


def _act_convert_edge_H2simp(g: zx.Graph, s: int, t: int) -> int:
    e = g.edge(s, t)
    if g.edge_type(e) != ET_HADAMARD:
        raise ValueError("Edge is not Hadamard")
    g.remove_edge(e)
    h = g.add_vertex(
        VT_HBOX,
        phase=1,
        qubit=(g.qubit(s) + g.qubit(t)) / 2,
        row=(g.row(s) + g.row(t)) / 2,
    )
    g.add_edge((s, h), ET_SIMPLE)
    g.add_edge((h, t), ET_SIMPLE)
    return int(h)


def _act_convert_edge_simp2H(g: zx.Graph, s: int, t: int, ty: VertexType = VT_Z) -> int:
    if ty not in (VT_Z, VT_X):
        raise ValueError("Node type must be Z or X")
    e = g.edge(s, t)
    if g.edge_type(e) != ET_SIMPLE:
        raise ValueError("Edge is not Simple")
    g.remove_edge(e)
    v = g.add_vertex(ty, qubit=(g.qubit(s) + g.qubit(t)) / 2, row=(g.row(s) + g.row(t)) / 2)
    g.add_edge((s, v), ET_HADAMARD)
    g.add_edge((v, t), ET_HADAMARD)
    return int(v)


def _act_color_change(g: zx.Graph, v: int) -> None:
    if g.type(v) not in (VT_Z, VT_X):
        raise ValueError("Node is not Z or X type")
    zx.color_change(g, v)


def _act_pi_commute(g: zx.Graph, v: int) -> None:
    if not zx.pi_commute(g, v):
        raise ValueError("Node is not Z or X type")


def _act_fuse_nodes(g: zx.Graph, v1: int, v2: int) -> int:
    t1 = g.type(v1)
    t2 = g.type(v2)
    if t1 not in (VT_Z, VT_X) or t1 != t2:
        raise ValueError("Nodes are not same-color Z/X types")
    e = g.edge(v1, v2)
    if g.edge_type(e) != ET_SIMPLE:
        raise ValueError("Nodes are not connected by a simple edge")
    nbs1 = set(g.neighbors(v1))
    shared_hbox = False
    for nb in g.neighbors(v2):
        if nb != v1 and nb in nbs1:
            if g.type(nb) == VT_BOUNDARY:
                raise ValueError("Cannot fuse spiders sharing a boundary neighbor")
            if g.type(nb) == VT_HBOX:
                if g.vertex_degree(nb) != 2 or (g.phase(nb) % 2) != 1:
                    raise ValueError("Cannot fuse spiders sharing a non-standard H_BOX neighbor")
                shared_hbox = True
    if not shared_hbox:
        zx.fuse(g, v1, v2)
        return int(v1) if v1 in g.vertices() else int(v2)
    # Remove v2 BEFORE adding transferred edges so any shared 2-ary H_BOX drops to deg=1
    keep, drop = (v2, v1) if g.row(v1) == 0 else (v1, v2)
    edges_drop = [(nb, g.edge_type(g.edge(drop, nb))) for nb in list(g.neighbors(drop)) if nb != keep and nb != drop]
    g.add_to_phase(keep, g.phase(drop))
    g.remove_vertex(drop)
    for nb, et in edges_drop:
        g.add_edge((keep, nb), et)
    return int(keep)


def _act_bialgebra(g: zx.Graph, v_i: int, v_j: int, t_i: int, t_j: int) -> Tuple[int, int]:
    vt_i = g.type(v_i)
    vt_j = g.type(v_j)
    vp_i = g.phase(v_i) % 2
    vp_j = g.phase(v_j) % 2
    e = g.edge(v_i, v_j)
    et = g.edge_type(e)
    neib0 = list(g.neighbors(v_i))
    neib1 = list(g.neighbors(v_j))
    if (vt_i, vt_j) not in [(VT_Z, VT_X), (VT_X, VT_Z)]:
        raise ValueError("Nodes are not of opposite colors")
    if vp_i != 0 or vp_j != 0:
        raise ValueError("One of the nodes has non-zero phase")
    if et != ET_SIMPLE:
        raise ValueError("Nodes are not connected by a simple edge")
    if len(neib0) != 3 or len(neib1) != 3:
        raise ValueError("One of the nodes has degree not equal to 3")
    if g.num_edges(v_i, v_j) != 1:
        raise ValueError("Nodes are connected by multiple edges")
    if g.num_edges(v_i, v_i) != 0 or g.num_edges(v_j, v_j) != 0:
        raise ValueError("Nodes have self-loops")
    if t_i not in neib0 or t_i == v_j or t_j not in neib1 or t_j == v_i:
        raise ValueError("Invalid external neighbors t_i, t_j for bialgebra")

    e_i2 = g.edge(v_i, t_i)
    e_j2 = g.edge(v_j, t_j)
    et_i2 = g.edge_type(e_i2)
    et_j2 = g.edge_type(e_j2)

    u_i = g.add_vertex(vt_j, qubit=g.qubit(v_i), row=g.row(v_i) + 1, phase=0)
    u_j = g.add_vertex(vt_i, qubit=g.qubit(v_j), row=g.row(v_j) + 1, phase=0)
    g.set_type(v_i, vt_j)
    g.set_type(v_j, vt_i)
    g.remove_edge(e_i2)
    g.remove_edge(e_j2)
    g.add_edge((u_i, t_i), et_i2)
    g.add_edge((u_j, t_j), et_j2)
    g.add_edge((v_i, u_j), ET_SIMPLE)
    g.add_edge((v_j, u_i), ET_SIMPLE)
    g.add_edge((u_i, u_j), ET_SIMPLE)
    return int(u_i), int(u_j)


def _act_unfuse(
    g: zx.Graph, v: int, new_node_phase: Fraction | int, new_node_neighbors: Sequence[int]
) -> int:
    t = g.type(v)
    if t not in (VT_Z, VT_X):
        raise ValueError("Node is not Z or X type")
    original_phase = g.phase(v)
    all_neighbors = set(g.neighbors(v))
    moved = [int(x) for x in new_node_neighbors]
    if len(set(moved)) != len(moved):
        raise ValueError("New node neighbors must not contain duplicates")
    if not set(moved).issubset(all_neighbors):
        raise ValueError("New node neighbors must be a subset of original neighbors")
    np_frac = Fraction(new_node_phase) % 2
    new_v = g.add_vertex(t, qubit=g.qubit(v), row=g.row(v) + 1, phase=np_frac)
    g.set_phase(v, (original_phase - np_frac) % 2)
    for n in moved:
        e = g.edge(v, n)
        et = g.edge_type(e)
        g.remove_edge(e)
        g.add_edge((new_v, n), et)
    g.add_edge((v, new_v), ET_SIMPLE)
    return int(new_v)


def _act_copy(g: zx.Graph, v: int) -> List[int]:
    if g.type(v) not in (VT_Z, VT_X):
        raise ValueError("Node is not Z or X type")
    vp = g.phase(v) % 2
    if vp not in (0, 1):
        raise ValueError("Node phase is not 0 or pi")
    if g.vertex_degree(v) != 1:
        raise ValueError("Node does not have exactly one neighbor")
    w = list(g.neighbors(v))[0]
    if g.type(w) not in (VT_Z, VT_X):
        raise ValueError("Neighbor node is not Z or X type")
    new_nodes: List[int] = []
    ew = g.edge_type(g.edge(v, w))
    if g.type(v) != g.type(w) and ew == ET_SIMPLE:
        vt = g.type(v)
    elif g.type(v) == g.type(w) and ew == ET_HADAMARD:
        vt = VT_Z if g.type(v) == VT_X else VT_X
    else:
        raise ValueError("Nodes do not satisfy copy rule conditions")

    for n in [nb for nb in list(g.neighbors(w)) if nb != v]:
        nt = g.type(n)
        et = g.edge_type(g.edge(w, n))
        if nt in (VT_Z, VT_X) and (
            (nt == vt and et == ET_SIMPLE) or (nt != vt and et == ET_HADAMARD)
        ):
            g.add_to_phase(n, vp)
        else:
            new_node = g.add_vertex(vt, qubit=g.qubit(n) - 1, row=g.row(n), phase=vp)
            g.add_edge((n, new_node), et)
            new_nodes.append(int(new_node))
    g.remove_vertex(v)
    g.remove_vertex(w)
    return new_nodes


def _act_split_hadamard(g: zx.Graph, v: int, mode: int = 0) -> Tuple[int, int, int]:
    if g.type(v) != VT_HBOX:
        raise ValueError("Node is not H box")
    if (g.phase(v) % 2) != 1:
        raise ValueError("H box phase is not 1 (not a standard Hadamard)")
    neighbours = list(g.neighbors(v))
    if len(neighbours) != 2:
        raise ValueError("Hadamard node requires exactly two neighbors")
    if mode == 0:
        u1 = g.add_vertex(ty=VT_X, phase=Fraction(1, 2), qubit=g.qubit(v), row=g.row(v))
        u2 = g.add_vertex(ty=VT_Z, phase=Fraction(1, 2), qubit=g.qubit(v), row=g.row(v) + 1)
        u3 = g.add_vertex(ty=VT_X, phase=Fraction(1, 2), qubit=g.qubit(v), row=g.row(v) + 2)
    elif mode == 1:
        u1 = g.add_vertex(ty=VT_Z, phase=Fraction(1, 2), qubit=g.qubit(v), row=g.row(v))
        u2 = g.add_vertex(ty=VT_X, phase=Fraction(1, 2), qubit=g.qubit(v), row=g.row(v) + 1)
        u3 = g.add_vertex(ty=VT_Z, phase=Fraction(1, 2), qubit=g.qubit(v), row=g.row(v) + 2)
    else:
        raise ValueError("mode must be 0 or 1")
    g.scalar.add_phase(Fraction(7, 4))
    et_1 = g.edge_type(g.edge(v, neighbours[0]))
    et_2 = g.edge_type(g.edge(v, neighbours[1]))
    g.add_edge((neighbours[0], u1), et_1)
    g.add_edge((neighbours[1], u3), et_2)
    g.add_edge((u1, u2), ET_SIMPLE)
    g.add_edge((u2, u3), ET_SIMPLE)
    g.remove_vertex(v)
    return int(u1), int(u2), int(u3)


def _act_lcomp(g: zx.Graph, v: int, o: int) -> int:
    vt = g.type(v)
    va = g.phase(v) % 2
    nbrs = list(g.neighbors(v))
    if o not in nbrs:
        raise ValueError("o is not a neighbor of v")
    nbrs.remove(o)
    if vt != VT_Z:
        raise ValueError("Node is not Z type")
    if va != 0:
        raise ValueError("Node phase is not 0")
    if not all(g.edge_type(g.edge(v, m)) == ET_HADAMARD for m in nbrs):
        raise ValueError("Not all other incident edges are Hadamard")
    if not all(g.type(m) == VT_Z for m in nbrs):
        raise ValueError("Not all other neighbors are Z type")
    n = len(nbrs)
    for i in range(n):
        g.add_to_phase(nbrs[i], -Fraction(1, 2))
        for j in range(i + 1, n):
            g.add_edge((nbrs[i], nbrs[j]), ET_HADAMARD)
    new_node = g.add_vertex(
        VT_X,
        phase=Fraction(1, 2),
        qubit=(g.qubit(v) + g.qubit(o)) / 2,
        row=(g.row(v) + g.row(o)) / 2,
    )
    et = g.edge_type(g.edge(v, o))
    g.add_edge((v, new_node), ET_SIMPLE)
    g.add_edge((o, new_node), et)
    g.remove_edge(g.edge(v, o))
    return int(new_node)


def _act_fuse_to_hadamard(g: zx.Graph, v: int) -> Tuple[int, int]:
    ty = g.type(v)
    phase_v = g.phase(v) % 2
    if ty not in (VT_Z, VT_X):
        raise ValueError("Node is not Z or X type")
    if phase_v not in (Fraction(1, 2), Fraction(3, 2)):
        raise ValueError("Node phase is not 1/2 or 3/2")
    if g.vertex_degree(v) != 2:
        raise ValueError("Node degree is not 2")
    neighbors = list(g.neighbors(v))
    n1, n2 = neighbors[0], neighbors[1]
    et1 = g.edge_type(g.edge(v, n1))
    et2 = g.edge_type(g.edge(v, n2))
    o_ty = VT_Z if ty == VT_X else VT_X
    o_phase = Fraction(3, 2) if phase_v == Fraction(1, 2) else Fraction(1, 2)
    v1 = g.add_vertex(o_ty, phase=o_phase, qubit=g.qubit(n1), row=(g.row(n1) + g.row(v)) / 2)
    v2 = g.add_vertex(o_ty, phase=o_phase, qubit=g.qubit(n2), row=(g.row(n2) + g.row(v)) / 2)
    g.add_edge((n1, v1), et1)
    g.add_edge((n2, v2), et2)
    g.add_edge((v1, v2), ET_HADAMARD)
    g.remove_vertex(v)
    return int(v1), int(v2)


def _act_change_s_color(g: zx.Graph, v: int) -> None:
    if g.type(v) not in (VT_Z, VT_X):
        raise ValueError("Node is not Z or X type")
    if g.vertex_degree(v) != 1:
        raise ValueError("Node does not have exactly one neighbor")
    vp = g.phase(v) % 2
    if vp not in (Fraction(1, 2), Fraction(3, 2)):
        raise ValueError("Node phase is not 1/2 or 3/2")
    new_ty = VT_Z if g.type(v) == VT_X else VT_X
    new_phase = Fraction(3, 2) if vp == Fraction(1, 2) else Fraction(1, 2)
    g.set_type(v, new_ty)
    g.set_phase(v, new_phase)


def _act_remove_scalar_node(g: zx.Graph, v: int) -> None:
    if g.type(v) not in (VT_Z, VT_X):
        raise ValueError("Scalar node must be Z or X spider")
    if g.vertex_degree(v) != 0:
        raise ValueError("Node is not disconnected scalar (degree != 0)")
    if (g.phase(v) % 2) == 1:
        raise ValueError("Scalar node has phase pi (zero scalar!)")
    g.remove_vertex(v)


# ---------------------------------------------------------------------------
# Capability-Safe Pure-Atomic Wrapper & Independent Trace Verifier
# ---------------------------------------------------------------------------

class AtomicZXKernelViolation(RuntimeError):
    """Raised when an atomic trace attempts an illegal or non-atomic operation."""


@dataclass
class AtomicVerificationResult:
    verified: bool
    trace_valid: bool
    trace_length: int
    circuit: Optional[zx.Circuit]
    report: CircuitLikeReport
    error: Optional[str] = None


class AtomicZXDiagram:
    """Capability-safe ZX-diagram exposing ONLY the atomic actions from axiom-sandbox."""

    def __init__(self, graph: Union[zx.Graph, zx.Circuit], record_trace: bool = True) -> None:
        self._g: zx.Graph = graph.to_graph() if isinstance(graph, zx.Circuit) else graph.clone()
        self._n0: int = self._g.num_vertices()
        self._e0: int = self._g.num_edges()
        self._record_trace: bool = record_trace
        self._trace: List[AtomicTraceEntry] = []

    @property
    def trace(self) -> List[AtomicTraceEntry]:
        return list(self._trace)

    @property
    def trace_len(self) -> int:
        return len(self._trace)

    def clone_for_lookahead(self) -> "AtomicZXDiagram":
        clone = AtomicZXDiagram(self._g, record_trace=False)
        clone._n0 = self._n0
        clone._e0 = self._e0
        return clone

    def peek_graph_copy(self) -> zx.Graph:
        return self._g.clone()

    def inputs(self) -> Tuple[int, ...]:
        return tuple(self._g.inputs())

    def outputs(self) -> Tuple[int, ...]:
        return tuple(self._g.outputs())

    def vertices(self) -> List[int]:
        return list(self._g.vertices())

    def edges(self) -> List[Tuple[int, int]]:
        return [self._g.edge_st(e) for e in self._g.edges()]

    def num_vertices(self) -> int:
        return self._g.num_vertices()

    def num_edges(self) -> int:
        return self._g.num_edges()

    def has_vertex(self, v: int) -> bool:
        return v in self._g.vertices()

    def type(self, v: int) -> VertexType:
        return self._g.type(v)

    def phase(self, v: int) -> Fraction:
        return Fraction(self._g.phase(v))

    def vertex_degree(self, v: int) -> int:
        return self._g.vertex_degree(v)

    def neighbors(self, v: int) -> List[int]:
        return list(self._g.neighbors(v))

    def connected(self, u: int, v: int) -> bool:
        return self._g.connected(u, v)

    def edge_type(self, u: int, v: int) -> EdgeType:
        return self._g.edge_type(self._g.edge(u, v))

    def qubit(self, v: int) -> float:
        return float(self._g.qubit(v))

    def row(self, v: int) -> float:
        return float(self._g.row(v))

    def circuit_likeness(self, check_only: bool = False) -> CircuitLikeReport:
        return evaluate_circuit_likeness(self._g, n0=self._n0, e0=self._e0, check_only=check_only)

    def tcount(self) -> int:
        cnt = 0
        for v in self._g.vertices():
            if self._g.type(v) in (VT_Z, VT_X):
                p = Fraction(self._g.phase(v)) % 2
                if p.denominator > 2:
                    cnt += 1
        return cnt

    def _log(self, op: str, *args: Any) -> None:
        if self._record_trace:
            self._trace.append((op, tuple(args)))

    # --- Atomic Actions (1-to-1 with the elementary-axiom sandbox) ---

    def remove_node(self, v: int) -> bool:
        v = int(v)
        if not self.has_vertex(v):
            return False
        try:
            _act_remove_node(self._g, v)
            self._log("remove_node", v)
            return True
        except Exception:
            return False

    def remove_hadamard(self, v: int) -> bool:
        v = int(v)
        if not self.has_vertex(v):
            return False
        try:
            _act_remove_hadamard(self._g, v)
            self._log("remove_hadamard", v)
            return True
        except Exception:
            return False

    def add_node(self, s: int, t: int, ty: VertexType = VT_Z) -> Optional[int]:
        s, t = int(s), int(t)
        if not (self.has_vertex(s) and self.has_vertex(t) and self.connected(s, t)):
            return None
        try:
            nv = _act_add_node(self._g, s, t, ty)
            self._log("add_node", s, t, int(ty))
            return nv
        except Exception:
            return None

    def add_cnots(
        self, s_i: int, t_i: int, s_j: int, t_j: int
    ) -> Optional[Tuple[int, int, int, int]]:
        s_i, t_i, s_j, t_j = int(s_i), int(t_i), int(s_j), int(t_j)
        if not all(self.has_vertex(x) for x in (s_i, t_i, s_j, t_j)):
            return None
        try:
            res = _act_add_cnots(self._g, s_i, t_i, s_j, t_j)
            self._log("add_cnots", s_i, t_i, s_j, t_j)
            return res
        except Exception:
            return None

    def convert_edge_H2simp(self, s: int, t: int) -> Optional[int]:
        s, t = int(s), int(t)
        if not (self.has_vertex(s) and self.has_vertex(t) and self.connected(s, t)):
            return None
        try:
            h = _act_convert_edge_H2simp(self._g, s, t)
            self._log("convert_edge_H2simp", s, t)
            return h
        except Exception:
            return None

    def convert_edge_simp2H(self, s: int, t: int, ty: VertexType = VT_Z) -> Optional[int]:
        s, t = int(s), int(t)
        if not (self.has_vertex(s) and self.has_vertex(t) and self.connected(s, t)):
            return None
        try:
            nv = _act_convert_edge_simp2H(self._g, s, t, ty)
            self._log("convert_edge_simp2H", s, t, int(ty))
            return nv
        except Exception:
            return None

    def color_change(self, v: int) -> bool:
        v = int(v)
        if not self.has_vertex(v):
            return False
        try:
            _act_color_change(self._g, v)
            self._log("color_change", v)
            return True
        except Exception:
            return False

    def pi_commute(self, v: int) -> bool:
        v = int(v)
        if not self.has_vertex(v):
            return False
        try:
            _act_pi_commute(self._g, v)
            self._log("pi_commute", v)
            return True
        except Exception:
            return False

    def fuse_nodes(self, v1: int, v2: int) -> Optional[int]:
        v1, v2 = int(v1), int(v2)
        if v1 == v2 or not (self.has_vertex(v1) and self.has_vertex(v2) and self.connected(v1, v2)):
            return None
        try:
            surv = _act_fuse_nodes(self._g, v1, v2)
            self._log("fuse_nodes", v1, v2)
            return surv
        except Exception:
            return None

    def bialgebra(self, v_i: int, v_j: int, t_i: int, t_j: int) -> Optional[Tuple[int, int]]:
        v_i, v_j, t_i, t_j = int(v_i), int(v_j), int(t_i), int(t_j)
        if not all(self.has_vertex(x) for x in (v_i, v_j, t_i, t_j)):
            return None
        if not self.connected(v_i, v_j):
            return None
        try:
            res = _act_bialgebra(self._g, v_i, v_j, t_i, t_j)
            self._log("bialgebra", v_i, v_j, t_i, t_j)
            return res
        except Exception:
            return None

    def unfuse(
        self, v: int, new_node_phase: Fraction | int, new_node_neighbors: Sequence[int]
    ) -> Optional[int]:
        v = int(v)
        if not self.has_vertex(v):
            return None
        moved_tup = tuple(int(x) for x in new_node_neighbors)
        ph = Fraction(new_node_phase) % 2
        try:
            nv = _act_unfuse(self._g, v, ph, moved_tup)
            self._log("unfuse", v, (ph.numerator, ph.denominator), moved_tup)
            return nv
        except Exception:
            return None

    def copy(self, v: int) -> Optional[List[int]]:
        v = int(v)
        if not self.has_vertex(v):
            return None
        try:
            new_nodes = _act_copy(self._g, v)
            self._log("copy", v)
            return new_nodes
        except Exception:
            return None

    def split_hadamard(self, v: int, mode: int = 0) -> Optional[Tuple[int, int, int]]:
        v, mode = int(v), int(mode)
        if not self.has_vertex(v):
            return None
        try:
            res = _act_split_hadamard(self._g, v, mode)
            self._log("split_hadamard", v, mode)
            return res
        except Exception:
            return None

    def lcomp(self, v: int, o: int) -> Optional[int]:
        v, o = int(v), int(o)
        if not (self.has_vertex(v) and self.has_vertex(o) and self.connected(v, o)):
            return None
        try:
            nv = _act_lcomp(self._g, v, o)
            self._log("lcomp", v, o)
            return nv
        except Exception:
            return None

    def fuse_to_hadamard(self, v: int) -> Optional[Tuple[int, int]]:
        v = int(v)
        if not self.has_vertex(v):
            return None
        try:
            res = _act_fuse_to_hadamard(self._g, v)
            self._log("fuse_to_hadamard", v)
            return res
        except Exception:
            return None

    def change_s_color(self, v: int) -> bool:
        v = int(v)
        if not self.has_vertex(v):
            return False
        try:
            _act_change_s_color(self._g, v)
            self._log("change_s_color", v)
            return True
        except Exception:
            return False

    def remove_scalar_node(self, v: int) -> bool:
        v = int(v)
        if not self.has_vertex(v):
            return False
        try:
            _act_remove_scalar_node(self._g, v)
            self._log("remove_scalar_node", v)
            return True
        except Exception:
            return False

    # --- Strict Deterministic Atomic Trace Replay ---

    def apply_trace_entry(self, entry: AtomicTraceEntry) -> None:
        op, args = entry
        if op not in ALLOWED_ATOMIC_OPS:
            raise AtomicZXKernelViolation(f"Disallowed non-atomic op in trace: {op!r}")

        if op == "remove_node":
            if not self.remove_node(args[0]):
                raise AtomicZXKernelViolation(f"Replay failed on remove_node{args}")
        elif op == "remove_hadamard":
            if not self.remove_hadamard(args[0]):
                raise AtomicZXKernelViolation(f"Replay failed on remove_hadamard{args}")
        elif op == "add_node":
            if self.add_node(args[0], args[1], VertexType(args[2])) is None:
                raise AtomicZXKernelViolation(f"Replay failed on add_node{args}")
        elif op == "add_cnots":
            if self.add_cnots(args[0], args[1], args[2], args[3]) is None:
                raise AtomicZXKernelViolation(f"Replay failed on add_cnots{args}")
        elif op == "convert_edge_H2simp":
            if self.convert_edge_H2simp(args[0], args[1]) is None:
                raise AtomicZXKernelViolation(f"Replay failed on convert_edge_H2simp{args}")
        elif op == "convert_edge_simp2H":
            if self.convert_edge_simp2H(args[0], args[1], VertexType(args[2])) is None:
                raise AtomicZXKernelViolation(f"Replay failed on convert_edge_simp2H{args}")
        elif op == "color_change":
            if not self.color_change(args[0]):
                raise AtomicZXKernelViolation(f"Replay failed on color_change{args}")
        elif op == "pi_commute":
            if not self.pi_commute(args[0]):
                raise AtomicZXKernelViolation(f"Replay failed on pi_commute{args}")
        elif op == "fuse_nodes":
            if self.fuse_nodes(args[0], args[1]) is None:
                raise AtomicZXKernelViolation(f"Replay failed on fuse_nodes{args}")
        elif op == "bialgebra":
            if self.bialgebra(args[0], args[1], args[2], args[3]) is None:
                raise AtomicZXKernelViolation(f"Replay failed on bialgebra{args}")
        elif op == "unfuse":
            num, den = args[1]
            if self.unfuse(args[0], Fraction(num, den), args[2]) is None:
                raise AtomicZXKernelViolation(f"Replay failed on unfuse{args}")
        elif op == "copy":
            if self.copy(args[0]) is None:
                raise AtomicZXKernelViolation(f"Replay failed on copy{args}")
        elif op == "split_hadamard":
            if self.split_hadamard(args[0], args[1]) is None:
                raise AtomicZXKernelViolation(f"Replay failed on split_hadamard{args}")
        elif op == "lcomp":
            if self.lcomp(args[0], args[1]) is None:
                raise AtomicZXKernelViolation(f"Replay failed on lcomp{args}")
        elif op == "fuse_to_hadamard":
            if self.fuse_to_hadamard(args[0]) is None:
                raise AtomicZXKernelViolation(f"Replay failed on fuse_to_hadamard{args}")
        elif op == "change_s_color":
            if not self.change_s_color(args[0]):
                raise AtomicZXKernelViolation(f"Replay failed on change_s_color{args}")
        elif op == "remove_scalar_node":
            if not self.remove_scalar_node(args[0]):
                raise AtomicZXKernelViolation(f"Replay failed on remove_scalar_node{args}")


def verify_atomic_trace_and_readout(
    initial_circuit: zx.Circuit,
    trace: Sequence[AtomicTraceEntry],
) -> AtomicVerificationResult:
    """Independently replay a pure-atomic axiom-sandbox trace on a fresh diagram of `initial_circuit`,
    guaranteeing every single step is strictly in `ALLOWED_ATOMIC_OPS`, verify `circuit-like` (D==0),
    and deterministically read out the optimized circuit.
    """
    fresh_g = initial_circuit.to_graph()
    kernel = AtomicZXDiagram(fresh_g, record_trace=False)
    try:
        for entry in trace:
            kernel.apply_trace_entry(entry)
    except Exception as exc:
        rep = kernel.circuit_likeness()
        return AtomicVerificationResult(
            verified=False,
            trace_valid=False,
            trace_length=len(trace),
            circuit=None,
            report=rep,
            error=f"Atomic trace replay error: {exc}",
        )

    circ_out, rep = readout_circuit(kernel._g)
    if circ_out is None or not rep.is_circuit_like:
        return AtomicVerificationResult(
            verified=False,
            trace_valid=True,
            trace_length=len(trace),
            circuit=None,
            report=rep,
            error=f"Terminal diagram is not circuit-like: {rep.summary_str()}",
        )

    return AtomicVerificationResult(
        verified=True,
        trace_valid=True,
        trace_length=len(trace),
        circuit=circ_out,
        report=rep,
        error=None,
    )
