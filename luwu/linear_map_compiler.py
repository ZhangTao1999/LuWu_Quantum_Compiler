"""Unified LuWu Evolutionary ZX_perp + hybrid Linear-Map Compiler & Proof-Carrying Trace Verifier.

Provides:
  - ``LINEAR_MAP_GENERATIONS``: Canonical metadata for evolutionary generations ``G0`` .. ``G6`` (plus optional ``G7``).
  - ``compile_linear_map``: Unified compilation driver with strict monotonic safety guards across
    ``G0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6``, outer cross-barrier fixed-point loop for ``G6..7``,
    regime-gated active constant-depth dynamic compression for ``G7``, separate wall-clock
    timing for optimization vs. oracle verification, and proof-carrying rewrite traces.
  - ``verify_linear_map_trace``: Proof-carrying trace & structural/semantic auditor combining trace
    validity checks, Tier 3 causal/SSA/signature verification, and Tier 1/2 exact oracle verification.
  - ``extract_verification_error``: Clean extractor for exact numeric verification error across Tiers 1-3.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import math
import time
from typing import Any, Dict, List, Optional, Tuple

from .linear_map_ir import (
    LinearMapCircuit,
    compute_stats,
    validate_linear_map_circuit,
)
from .linear_map_oracle import (
    verify_equivalence,
    verify_structural_and_causal,
)
from .linear_map_passes_core import (
    pass_boundary_copy_and_stateprep,
    pass_global_pauli_frame,
    pass_ground_and_eager_meas,
    pass_seed_norm,
    run_linear_map_g2,
    run_linear_map_g3,
)
from .linear_map_passes_adv import (
    HAS_NATIVE_BACKEND,
    pass_active_constant_depth,
    pass_postselect_lcu_and_teleport,
    pass_unitary_island,
)
from ._evo_f1_isometry import (
    pass_clean_ancilla_and_and_unzip,
    pass_dual_stabilizer_isometry_peel,
    pass_pz_cnot_tree_rebalance,
)
from ._evo_f2_open_qec import (
    pass_commuting_cnot_depth_schedule,
    pass_discard_tail_and_color_euler,
    pass_projective_stabilizer_meas_elim,
)
from ._evo_f3_dynamic import (
    pass_det_meas_and_rzz_boundary,
    pass_generalized_wb_collapse,
    pass_px0_free_shift_and_cond_cz_absorb,
)
from ._evo_f4_lcu_select import (
    pass_control_diag_phase_fuse,
    run_f4_algebraic_factoring,
)
from ._evo_f5_unitary_alg import (
    pass_commuting_pauli_venn_tree,
    pass_greedy_symplectic_clifford_island,
    pass_z_epoch_critical_schedule_and_euler1q,
)
from ._evo_g5_bridge import (
    pass_commuting_2q_reschedule,
    pass_unitary_island_v2,
)

__all__ = [
    "LINEAR_MAP_GENERATIONS",
    "HAS_NATIVE_BACKEND",
    "compile_linear_map",
    "verify_linear_map_trace",
    "extract_verification_error",
]


# ---------------------------------------------------------------------------
# Evolutionary Generation Metadata (G0 .. G6 + optional G7)
# ---------------------------------------------------------------------------

LINEAR_MAP_GENERATIONS: Dict[int, Dict[str, str]] = {
    0: {
        "tag": "G0",
        "name": "Seed Normalization & Reset Lowering",
        "short_name": "SeedNorm",
        "passes": "pass_seed_norm",
        "description": (
            "Canonical RESET_Z/RESET_X lowering, condition and Pauli normalization, "
            "1Q phase fusion, H-conjugation, and commuting 2Q cancellation."
        ),
    },
    1: {
        "tag": "G1",
        "name": "+ Boundary COPY, Clean-Ancilla AND/Unzip, |0>-Tree & Dual-Stabilizer Peeling",
        "short_name": "Boundary+Isometry",
        "passes": "run_linear_map_g1_v2",
        "description": (
            "Exact 3-CX 4-T clean-ancilla AND & inductive Toffoli unzip, bidirectional Pauli-leaf "
            "and state-prep synthesis, dual X+Z CSS/bipartite stabilizer peeling, |0>-rooted "
            "CNOT fanout-tree rebalancing, and full PX(0) free coordinate-shift muxing."
        ),
    },
    2: {
        "tag": "G2",
        "name": "+ Exact ZX_ground Pruning, Discard-Tail Color-Change Euler & Eager Measurement",
        "short_name": "Ground+DiscardEuler",
        "passes": "run_linear_map_g2_v2",
        "description": (
            "Dead private measurement -> DISCARD, backward ZX_ground causal-cone pruning, "
            "Z/X-safe discard-tail absorption with CPTP Hadamard color-change Euler folding, "
            "and no-FF-safe deferred-to-eager measurement commutation."
        ),
    },
    3: {
        "tag": "G3",
        "name": "+ Pauli-Frame Tracking, Projective Stabilizer Idempotence & Rzz Boundary Folding",
        "short_name": "PauliFrame+ProjStab",
        "passes": "run_linear_map_g3_v2",
        "description": (
            "Global O(|ops|) XOR-DAG Pauli-frame tracking, Aaronson-Gottesman F2-RREF projective "
            "stabilizer measurement idempotence (Pi_P^2 = Pi_P), deterministic eigenstate "
            "contraction, and diagonal Rzz commutation/boundary absorption."
        ),
    },
    4: {
        "tag": "G4",
        "name": "+ Post-Selection/LCU Contraction, Commuting Wire-Bend Collapse & MBU",
        "short_name": "PostLCU+MBQC+MBU",
        "passes": "run_linear_map_g4_v2",
        "description": (
            "Closed scalar contraction, bidirectional POST COPY, single-ancilla LCU contraction, "
            "commuting-generalized Boolean-spider MBQC/teleport/Bell-bridge/T-injection collapse, "
            "conditional-CZ absorption, and clean-ancilla Toffoli-to-Gidney-MBU uncomputation."
        ),
    },
    5: {
        "tag": "G5",
        "name": "+ Multi-Controlled Algebraic Factoring (Gray-Toggle, Mobius MUX, Radix-3 RC3X)",
        "short_name": "MultiCtrlFactoring",
        "passes": "run_linear_map_g5_v2",
        "description": (
            "Gray-code dirty-ancilla toggle telescoping, GF(2) Mobius/Reed-Muller commuting "
            "Pauli multiplexer compression, radix-3 relative-phase RC3X/R3/P4 multi-controlled "
            "collapse, and cross-block control-diagonal phase-polynomial fusion."
        ),
    },
    6: {
        "tag": "G6",
        "name": "+ Scalable 2,048q C++11 Unitary Islands, Venn-Atom Pauli Trees & Parity-Safe Scheduling",
        "short_name": "ScalableG33+AlgSched",
        "passes": "run_linear_map_g6_v2",
        "description": (
            "Peak-preserving epoch coalescing and native C++11 LuWu (G33) unitary-island "
            "co-optimization up to 2,048 qubits, Venn-atom symplectic Pauli trees, Bravyi-Latone-Maslov "
            "Clifford island resynthesis, and parity-safe 2-tier/3-tier/Z-epoch depth scheduling."
        ),
    },
    7: {
        "tag": "G7",
        "name": "+ Active Ancilla-Assisted O(1)-Depth Dynamic Compression (Optional Extension)",
        "short_name": "ActiveConstDepth",
        "passes": "run_linear_map_g7_active",
        "description": (
            "Active ancilla-assisted O(n)->O(1) 2Q-depth dynamic compression (GHZ prep, "
            "high-weight phase gadgets, CNOT/CZ star fanout/fanin, CNOT staircase); gated "
            "to dynamic_unitary or explicit opt-in so F1-F4 inherit G6 with zero regressions."
        ),
    },
}


# ---------------------------------------------------------------------------
# Cost Keys, JSON Sanitization & Exact-Oracle Limit Resolution
# ---------------------------------------------------------------------------

def _outer_progress_key(st: Dict[str, Any]) -> Tuple[int, ...]:
    """Primary 7-metric fixed-point convergence tuple for outer G6..7 loop."""
    return (
        int(st["two_qubit"]),
        int(st["t_count"]),
        int(st["depth_2q"]),
        int(st["total_quantum_gates"]),
        int(st["meas_count"]),
        int(st["post_count"]),
        int(st["feedforward_ops"]),
    )


def _monotonic_quality_key(st: Dict[str, Any]) -> Tuple[int, ...]:
    """Full lexicographic quality key enforcing monotonic progress across G0..6.

    Primary 7-tuple strictly preserves quantum + dynamic metrics, followed by hardware
    depth, peak qubits, reset/discard/prep footprint, spacetime volume, and op count so
    eager-measurement and dead-ancilla reductions that tie on primary gate counts are accepted.
    """
    return (
        int(st["two_qubit"]),
        int(st["t_count"]),
        int(st["depth_2q"]),
        int(st["total_quantum_gates"]),
        int(st["meas_count"]),
        int(st["post_count"]),
        int(st["feedforward_ops"]),
        int(st["depth_hw"]),
        int(st["peak_qubits"]),
        int(st["reset_equiv_count"]),
        int(st["discard_count"]),
        int(st["prep_count"]),
        int(st["spacetime_volume"]),
        int(st["num_ops"]),
    )


def _active_dynamic_key(st: Dict[str, Any]) -> Tuple[int, ...]:
    """Lexicographic tie-breaking key for G7 active constant-depth candidates."""
    return (
        int(st["depth_2q"]),
        int(st["t_count"]),
        int(st["two_qubit"]),
        int(st["depth_hw"]),
        int(st["peak_qubits"]),
        int(st["total_quantum_gates"]),
        int(st["meas_count"]),
        int(st["feedforward_ops"]),
    )


def _json_sanitize(obj: Any) -> Any:
    """Recursively coerce values (Fractions, sets, tuples, numpy scalars) to JSON-safe Python objects."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, complex):
        return [float(obj.real), float(obj.imag)]
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_json_sanitize(v) for v in obj)
    # Handle numpy scalar types without importing numpy unconditionally
    item_fn = getattr(obj, "item", None)
    if callable(item_fn):
        try:
            return _json_sanitize(item_fn())
        except Exception:
            pass
    return str(obj)


def _sanitize_trace(trace: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return a clean JSON-serializable list of trace step dicts."""
    out: List[Dict[str, Any]] = []
    for step in trace:
        if isinstance(step, dict):
            rule = str(step.get("rule", "")).strip()
            entry: Dict[str, Any] = {"rule": rule}
            if "detail" in step and step["detail"] is not None:
                entry["detail"] = _json_sanitize(step["detail"])
            out.append(entry)
        else:
            out.append({"rule": str(step)})
    return out


def _resolve_effective_max_exact_qubits(
    orig: LinearMapCircuit,
    compiled: LinearMapCircuit,
    max_exact_qubits: int,
    max_exact_tier1_qubits: Optional[int] = None,
) -> int:
    """Choose a safe OOM-proof ``max_exact_qubits`` limit for ``verify_equivalence``.

    - Pure ``isometry`` / ``postselect`` maps use Tier 1 dense contraction, whose memory is
      ``2^(n_in + peak) * 16`` bytes. When ``max_exact_tier1_qubits`` is provided (or when
      ``max_exact_qubits >= 10`` and ``n_in + peak <= 22``, i.e. <= 64 MB), Tier 1 can safely
      verify up to 15-qubit state/distillation maps (e.g. ``f4_msd_15to1_bk_15q`` with ``n_in=0``).
    - ``dynamic_unitary`` circuits compiled by G7 use 2..4 streaming ancillas; when
      ``n_in <= max_exact_qubits`` and ``n_in + peak <= 22`` with ``n_discards == 0`` and
      ``n_meas <= 12``, branch-Kraus verification runs in milliseconds without materializing Choi.
    - General CPTP circuits always strictly honor ``max_exact_qubits`` (and oracle caps Choi at 12).
    """
    if max_exact_qubits <= 0:
        return max_exact_qubits

    st_o = compute_stats(orig)
    st_c = compute_stats(compiled)
    n_in = len(orig.inputs)
    peak_seq = max(
        int(st_o.get("peak_qubits_sequential", st_o["peak_qubits"])),
        int(st_c.get("peak_qubits_sequential", st_c["peak_qubits"])),
    )

    orig_non_pure = (
        int(st_o["meas_count"]) > 0
        or int(st_o["discard_count"]) > 0
        or len(orig.classical_outputs) > 0
        or any(op.kind in ("RESET_Z", "RESET_X") for op in orig.ops)
    )
    comp_non_pure = (
        int(st_c["meas_count"]) > 0
        or int(st_c["discard_count"]) > 0
        or len(compiled.classical_outputs) > 0
        or any(op.kind in ("RESET_Z", "RESET_X") for op in compiled.ops)
    )

    # Pure Tier 1 (isometry / postselect)
    if not orig_non_pure and not comp_non_pure:
        if max_exact_tier1_qubits is not None:
            t1_cap = max(max_exact_qubits, int(max_exact_tier1_qubits))
        elif max_exact_qubits >= 10:
            t1_cap = 15
        else:
            t1_cap = max_exact_qubits
        if peak_seq <= t1_cap and (n_in + peak_seq) <= 22:
            return max(max_exact_qubits, peak_seq)
        return max_exact_qubits

    # Dynamic Unitary Tier 2 (pure unitary vs streaming-ancilla dynamic circuit)
    if (
        orig.regime == "dynamic_unitary"
        and n_in <= max_exact_qubits
        and not orig_non_pure
        and comp_non_pure
        and int(st_c["discard_count"]) == 0
        and int(st_c["meas_count"]) <= 12
        and not any(op.kind in ("RESET_Z", "RESET_X") for op in compiled.ops)
        and peak_seq <= max_exact_qubits + 4
        and (n_in + peak_seq) <= 22
    ):
        return max(max_exact_qubits, peak_seq)

    return max_exact_qubits


def extract_verification_error(ver: Optional[Dict[str, Any]]) -> Optional[float]:
    """Extract the scalar worst-case numerical error from a ``verify_equivalence`` result dict."""
    if not isinstance(ver, dict):
        return None
    if not ver.get("exact_checked", False):
        return None
    details = ver.get("details")
    if not isinstance(details, dict):
        return None
    tier = ver.get("tier")
    if tier == 1:
        val = details.get("rel_err")
        return float(val) if val is not None else None
    if tier == 2:
        errs: List[float] = []
        for key in ("max_choi_err", "max_branch_err"):
            if key in details and details[key] is not None:
                errs.append(float(details[key]))
        if errs:
            return max(errs)
    return None


# ---------------------------------------------------------------------------
# Unified LuWu Evolutionary Compiler Driver
# ---------------------------------------------------------------------------

def _pre_island_alg_hook(sub_circ: LinearMapCircuit) -> Tuple[LinearMapCircuit, bool]:
    """Purely unitary algebraic pre-pass hook for G6 islands (Venn-atom, Z-epoch, Clifford)."""
    cur = sub_circ
    changed = False
    for fn in (
        pass_commuting_pauli_venn_tree,
        pass_z_epoch_critical_schedule_and_euler1q,
        pass_greedy_symplectic_clifford_island,
    ):
        cand, ch = fn(cur)
        if ch:
            cur = cand
            changed = True
    return cur, changed


def _post_island_alg_hook(sub_circ: LinearMapCircuit) -> Tuple[LinearMapCircuit, bool]:
    """Purely unitary depth/Euler post-pass hook after C++11 G33 island optimization."""
    cur = sub_circ
    changed = False
    for fn in (
        pass_z_epoch_critical_schedule_and_euler1q,
        pass_commuting_cnot_depth_schedule,
    ):
        cand, ch = fn(cur)
        if ch:
            cur = cand
            changed = True
    return cur, changed


def compile_linear_map(
    circ: LinearMapCircuit,
    *,
    gen_id: int = 6,
    verify: bool = True,
    max_exact_qubits: int = 10,
    max_exact_tier1_qubits: Optional[int] = None,
    allow_active_dynamic: Optional[bool] = None,
    allow_active_mbu: bool = True,
    native_gen_id: int = 33,
) -> Dict[str, Any]:
    """Compile a ``LinearMapCircuit`` with LuWu evolutionary generation ``gen_id`` (0..7)."""
    if gen_id not in LINEAR_MAP_GENERATIONS:
        raise ValueError(f"Invalid gen_id={gen_id!r}; expected one of {sorted(LINEAR_MAP_GENERATIONS)}")

    validate_linear_map_circuit(circ)
    init_stats = compute_stats(circ)
    orig_seq_peak = int(init_stats.get("peak_qubits_sequential", init_stats["peak_qubits"]))
    orig_allow_ff = int(init_stats["feedforward_ops"]) > 0
    orig_is_pure_unitary = (
        int(init_stats["meas_count"]) == 0
        and int(init_stats["prep_count"]) == 0
        and int(init_stats["discard_count"]) == 0
        and int(init_stats["post_count"]) == 0
        and int(init_stats["feedforward_ops"]) == 0
        and int(init_stats["reset_equiv_count"]) == 0
        and len(circ.inputs) == len(circ.outputs)
    )

    def _invariants_ok(st: Dict[str, Any]) -> bool:
        if int(st.get("peak_qubits_sequential", st["peak_qubits"])) > orig_seq_peak:
            return False
        if not orig_allow_ff and int(st["feedforward_ops"]) > 0:
            return False
        if orig_is_pure_unitary and (
            int(st["meas_count"]) > 0
            or int(st["prep_count"]) > 0
            or int(st["discard_count"]) > 0
            or int(st["post_count"]) > 0
            or int(st["feedforward_ops"]) > 0
        ):
            return False
        return True

    do_active_dynamic = (
        bool(allow_active_dynamic)
        if allow_active_dynamic is not None
        else (
            circ.regime == "dynamic_unitary"
            or bool(circ.metadata.get("allow_active_dynamic", False))
        )
    )

    def _safe_accept(
        cur_c: LinearMapCircuit,
        cur_st: Dict[str, Any],
        cur_k: Tuple[int, ...],
        cand_c: LinearMapCircuit,
        cand_tr: List[Dict[str, Any]],
        fallback_rule: str,
        tr_acc: List[Dict[str, Any]],
        *,
        allow_tie: bool = False,
    ) -> Tuple[LinearMapCircuit, Dict[str, Any], Tuple[int, ...], bool]:
        if cand_c is cur_c:
            return cur_c, cur_st, cur_k, False
        try:
            validate_linear_map_circuit(cand_c)
        except ValueError:
            return cur_c, cur_st, cur_k, False
        st = compute_stats(cand_c)
        if not _invariants_ok(st):
            return cur_c, cur_st, cur_k, False
        k = _monotonic_quality_key(st)
        better = (k <= cur_k) if allow_tie else (k < cur_k or (k == cur_k and len(cand_c.ops) < len(cur_c.ops)))
        if better:
            if not cand_tr and cand_c.ops != cur_c.ops:
                cand_tr.append({"rule": fallback_rule})
            tr_acc.extend(cand_tr)
            return cand_c, st, k, True
        return cur_c, cur_st, cur_k, False

    def _run_g1_to_g4_stack(
        base_circ: LinearMapCircuit,
        base_stats: Dict[str, Any],
        base_key: Tuple[int, ...],
        base_trace: List[Dict[str, Any]],
        raw_pre_seed: Optional[LinearMapCircuit],
        max_stage: int,
    ) -> Tuple[LinearMapCircuit, Dict[str, Any], Tuple[int, ...], List[Dict[str, Any]]]:
        c, st, k = base_circ, base_stats, base_key
        tr = list(base_trace)

        # --- G1: Boundary COPY, Clean-Ancilla AND/Unzip, |0>-Tree & Dual-Stabilizer Peeling ---
        if max_stage >= 1:
            if raw_pre_seed is not None:
                tr_pre: List[Dict[str, Any]] = []
                c_pre, ch_pre = pass_clean_ancilla_and_and_unzip(raw_pre_seed, tr_pre)
                if ch_pre:
                    c_pre_s, _ = pass_seed_norm(c_pre, tr_pre)
                    c, st, k, _ = _safe_accept(c, st, k, c_pre_s, tr_pre, "g1_pre_clean_ancilla_and", tr)

            tr1: List[Dict[str, Any]] = []
            c1, ch1 = pass_boundary_copy_and_stateprep(c, tr1)
            if ch1:
                c, st, k, _ = _safe_accept(c, st, k, c1, tr1, "g1_boundary_stateprep", tr, allow_tie=True)

            for rule_tag, fn in (
                ("g1_clean_ancilla_and_unzip", pass_clean_ancilla_and_and_unzip),
                ("g1_dual_stabilizer_peel", pass_dual_stabilizer_isometry_peel),
                ("g1_pz_cnot_tree_rebalance", lambda x, t: pass_pz_cnot_tree_rebalance(x, t, schedule_cz=False)),
                ("g1_px0_free_shift", pass_px0_free_shift_and_cond_cz_absorb),
            ):
                tr_sub: List[Dict[str, Any]] = []
                c_sub, ch_sub = fn(c, tr_sub)
                if ch_sub:
                    c, st, k, _ = _safe_accept(c, st, k, c_sub, tr_sub, rule_tag, tr)

        # --- G2: Exact ZX_ground Pruning, Discard-Tail Color-Change Euler & Eager Measurement ---
        if max_stage >= 2:
            tr2: List[Dict[str, Any]] = []
            c2, ch2 = pass_ground_and_eager_meas(c, tr2, allow_feedforward=orig_allow_ff)
            if ch2:
                c2_b, _ = pass_boundary_copy_and_stateprep(c2, tr2)
                c, st, k, _ = _safe_accept(c, st, k, c2_b, tr2, "g2_ground_eager_meas", tr)

            tr2d: List[Dict[str, Any]] = []
            c2d, ch2d = pass_discard_tail_and_color_euler(c, tr2d)
            if ch2d:
                c2d_s, _ = pass_seed_norm(c2d, tr2d)
                c, st, k, _ = _safe_accept(c, st, k, c2d_s, tr2d, "g2_discard_color_euler", tr)

        # --- G3: Pauli-Frame Tracking, Projective Stabilizer Idempotence & Rzz Boundary Folding ---
        if max_stage >= 3:
            g3_changed = False
            tr3: List[Dict[str, Any]] = []
            c3, ch3 = pass_global_pauli_frame(c, tr3)
            if ch3:
                c, st, k, acc = _safe_accept(c, st, k, c3, tr3, "g3_global_pauli_frame", tr)
                g3_changed = g3_changed or acc

            tr3p: List[Dict[str, Any]] = []
            c3p, ch3p = pass_projective_stabilizer_meas_elim(c, tr3p)
            if ch3p:
                c, st, k, acc = _safe_accept(c, st, k, c3p, tr3p, "g3_projective_stabilizer_elim", tr)
                g3_changed = g3_changed or acc

            tr3r: List[Dict[str, Any]] = []
            c3r, ch3r = pass_det_meas_and_rzz_boundary(c, tr3r, allow_feedforward=orig_allow_ff)
            if ch3r:
                c, st, k, acc = _safe_accept(c, st, k, c3r, tr3r, "g3_det_meas_rzz_boundary", tr)
                g3_changed = g3_changed or acc

            if g3_changed:
                for tag_cl, fn_cl in (
                    ("g3_post_ground", lambda x, t: pass_ground_and_eager_meas(x, t, allow_feedforward=orig_allow_ff)),
                    ("g3_post_discard_euler", pass_discard_tail_and_color_euler),
                    ("g3_post_seed_norm", pass_seed_norm),
                ):
                    tr_cl: List[Dict[str, Any]] = []
                    c_cl, ch_cl = fn_cl(c, tr_cl)
                    if ch_cl:
                        c, st, k, _ = _safe_accept(c, st, k, c_cl, tr_cl, tag_cl, tr)

        # --- G4: Post-Selection/LCU, Commuting Wire-Bend Collapse & MBU ---
        if max_stage >= 4:
            g4_changed = False
            tr4: List[Dict[str, Any]] = []
            c4, ch4 = pass_postselect_lcu_and_teleport(c, tr4, allow_active_mbu=allow_active_mbu)
            if ch4:
                c, st, k, acc = _safe_accept(c, st, k, c4, tr4, "g4_postselect_lcu_teleport", tr)
                g4_changed = g4_changed or acc

            tr4w: List[Dict[str, Any]] = []
            c4w, ch4w = pass_generalized_wb_collapse(c, tr4w)
            if ch4w:
                c, st, k, acc = _safe_accept(c, st, k, c4w, tr4w, "g4_generalized_wb_collapse", tr)
                g4_changed = g4_changed or acc

            tr4p: List[Dict[str, Any]] = []
            c4p, ch4p = pass_px0_free_shift_and_cond_cz_absorb(c, tr4p)
            if ch4p:
                c, st, k, acc = _safe_accept(c, st, k, c4p, tr4p, "g4_px0_shift_cond_cz", tr)
                g4_changed = g4_changed or acc

            if g4_changed:
                cur_ff = True if int(st["feedforward_ops"]) > 0 else orig_allow_ff
                for tag_cl, fn_cl in (
                    ("g4_cl_pauli", pass_global_pauli_frame),
                    ("g4_cl_proj_stab", pass_projective_stabilizer_meas_elim),
                    ("g4_cl_det_rzz", lambda x, t: pass_det_meas_and_rzz_boundary(x, t, allow_feedforward=cur_ff)),
                    ("g4_cl_ground", lambda x, t: pass_ground_and_eager_meas(x, t, allow_feedforward=cur_ff)),
                    ("g4_cl_discard", pass_discard_tail_and_color_euler),
                    ("g4_cl_boundary", pass_boundary_copy_and_stateprep),
                    ("g4_cl_tree", pass_pz_cnot_tree_rebalance),
                ):
                    tr_cl: List[Dict[str, Any]] = []
                    c_cl, ch_cl = fn_cl(c, tr_cl)
                    if ch_cl:
                        c, st, k, _ = _safe_accept(c, st, k, c_cl, tr_cl, tag_cl, tr)

        return c, st, k, tr

    t_opt0 = time.perf_counter()

    # --- G0: Canonical Seed Normalization & Reset Lowering ---
    trace: List[Dict[str, Any]] = []
    cur, _ = pass_seed_norm(circ, trace)
    seed_circ = cur
    seed_trace_snapshot: List[Dict[str, Any]] = list(trace) if (gen_id == 7 and do_active_dynamic) else []
    cur_stats = compute_stats(cur)
    cur_key = _monotonic_quality_key(cur_stats)

    # --- G1..G4 (or G5 algebraic multi-controlled factoring BEFORE G1..G4!) ---
    if gen_id >= 5:
        # Try B4 algebraic factoring on post-G0 seed_circ first (avoids slow un-factored G1..G4 on huge LCU circuits!)
        tr_f4: List[Dict[str, Any]] = list(trace)
        f4_base, ch_f4 = run_f4_algebraic_factoring(seed_circ, tr_f4)
        if ch_f4:
            f4_st = compute_stats(f4_base)
            if _invariants_ok(f4_st):
                f4_k = _monotonic_quality_key(f4_st)
                c5, st5, k5, tr5 = _run_g1_to_g4_stack(f4_base, f4_st, f4_k, tr_f4, f4_base, 4)
                tr5_cf: List[Dict[str, Any]] = []
                c5_cf, ch5_cf = pass_control_diag_phase_fuse(c5, tr5_cf)
                if ch5_cf:
                    c5, st5, k5, _ = _safe_accept(c5, st5, k5, c5_cf, tr5_cf, "g5_control_diag_phase_fuse", tr5)

                # Enforce strict G5 <= G4 monotonicity & invariants
                huge_win = (len(f4_base.ops) <= int(0.70 * len(seed_circ.ops))) and (len(seed_circ.ops) > 8000)
                if huge_win and _invariants_ok(st5):
                    cur, cur_stats, cur_key, trace = c5, st5, k5, tr5
                else:
                    c_std, st_std, k_std, tr_std = _run_g1_to_g4_stack(cur, cur_stats, cur_key, trace, circ, 4)
                    if _invariants_ok(st5) and (k5 < k_std or (k5 == k_std and len(c5.ops) < len(c_std.ops))):
                        cur, cur_stats, cur_key, trace = c5, st5, k5, tr5
                    else:
                        cur, cur_stats, cur_key, trace = c_std, st_std, k_std, tr_std
            else:
                cur, cur_stats, cur_key, trace = _run_g1_to_g4_stack(cur, cur_stats, cur_key, trace, circ, 4)
        else:
            cur, cur_stats, cur_key, trace = _run_g1_to_g4_stack(cur, cur_stats, cur_key, trace, circ, 4)
            tr5_cf: List[Dict[str, Any]] = []
            c5_cf, ch5_cf = pass_control_diag_phase_fuse(cur, tr5_cf)
            if ch5_cf:
                cur, cur_stats, cur_key, _ = _safe_accept(cur, cur_stats, cur_key, c5_cf, tr5_cf, "g5_control_diag_phase_fuse", trace)
    elif gen_id >= 1:
        cur, cur_stats, cur_key, trace = _run_g1_to_g4_stack(cur, cur_stats, cur_key, trace, circ, gen_id)

    # --- G6: Scalable 2,048q C++11 Unitary Islands + Venn-Atom/Clifford + Parity-Safe Depth Scheduling ---
    if gen_id >= 6:
        # Initial global parity-safe CNOT & commuting-2Q depth scheduling before island loop
        for tag_s, fn_s in (
            ("g6_commuting_cnot_schedule", pass_commuting_cnot_depth_schedule),
            ("g6_commuting_2q_reschedule", pass_commuting_2q_reschedule),
        ):
            tr_s: List[Dict[str, Any]] = []
            c_s, ch_s = fn_s(cur, tr_s)
            if ch_s:
                cur, cur_stats, cur_key, _ = _safe_accept(cur, cur_stats, cur_key, c_s, tr_s, tag_s, trace)

        tried_island_hashes: set[int] = set()
        max_outer_rounds = 3
        for _round in range(max_outer_rounds):
            # Stage A: Scalable epoch-coalesced 2,048q C++11 G33 unitary islands + B5/B2 hooks
            tr_u: List[Dict[str, Any]] = []
            c_u, ch_u = pass_unitary_island_v2(
                cur,
                tr_u,
                max_island_qubits=2048,
                gen=native_gen_id,
                tried_island_hashes=tried_island_hashes,
                pre_island_hook=_pre_island_alg_hook,
                post_island_hook=_post_island_alg_hook,
            )
            u_accepted = False
            if ch_u:
                cur, cur_stats, cur_key, u_accepted = _safe_accept(
                    cur, cur_stats, cur_key, c_u, tr_u, "g6_unitary_island_v2", trace
                )

            if not u_accepted:
                break

            # Stage B: Cross-barrier follow-up (breaks immediately if Stage B changes nothing!)
            stage_b_accepted = False
            cur_ff = True if int(cur_stats["feedforward_ops"]) > 0 else orig_allow_ff
            for tag_b, fn_b in (
                ("g6_cb_pauli", pass_global_pauli_frame),
                ("g6_cb_proj_stab", pass_projective_stabilizer_meas_elim),
                ("g6_cb_det_rzz", lambda x, t: pass_det_meas_and_rzz_boundary(x, t, allow_feedforward=cur_ff)),
                ("g6_cb_ground", lambda x, t: pass_ground_and_eager_meas(x, t, allow_feedforward=cur_ff)),
                ("g6_cb_discard", pass_discard_tail_and_color_euler),
                ("g6_cb_postlcu", lambda x, t: pass_postselect_lcu_and_teleport(x, t, allow_active_mbu=allow_active_mbu)),
                ("g6_cb_wb", pass_generalized_wb_collapse),
                ("g6_cb_px0", pass_px0_free_shift_and_cond_cz_absorb),
                ("g6_cb_cnot_sched", pass_commuting_cnot_depth_schedule),
                ("g6_cb_2q_sched", pass_commuting_2q_reschedule),
                ("g6_cb_tree", pass_pz_cnot_tree_rebalance),
            ):
                tr_b: List[Dict[str, Any]] = []
                c_b, ch_b = fn_b(cur, tr_b)
                if ch_b:
                    cur, cur_stats, cur_key, acc_b = _safe_accept(cur, cur_stats, cur_key, c_b, tr_b, tag_b, trace)
                    stage_b_accepted = stage_b_accepted or acc_b

            if not stage_b_accepted:
                break

        # Final zero-ancilla depth polish
        for tag_f, fn_f in (
            ("g6_final_cnot_sched", pass_commuting_cnot_depth_schedule),
            ("g6_final_2q_sched", pass_commuting_2q_reschedule),
        ):
            tr_f: List[Dict[str, Any]] = []
            c_f, ch_f = fn_f(cur, tr_f)
            if ch_f:
                cur, cur_stats, cur_key, _ = _safe_accept(cur, cur_stats, cur_key, c_f, tr_f, tag_f, trace)

    # --- G7: Active Ancilla-Assisted O(1)-Depth Dynamic Compression (Optional Extension) ---
    if gen_id == 7 and do_active_dynamic:
        gen6_depth_2q = int(cur_stats["depth_2q"])
        best_dyn_circ: Optional[LinearMapCircuit] = None
        best_dyn_stats: Optional[Dict[str, Any]] = None
        best_dyn_key: Optional[Tuple[int, ...]] = None
        best_dyn_trace: Optional[List[Dict[str, Any]]] = None

        # Path A: Active constant-depth compression on G6 output
        tr_a: List[Dict[str, Any]] = []
        cand_a, ch_a = pass_active_constant_depth(cur, tr_a)
        if ch_a:
            tr_a_pol: List[Dict[str, Any]] = []
            cand_a_p, ch_ap = pass_seed_norm(cand_a, tr_a_pol)
            st_a = compute_stats(cand_a)
            if ch_ap:
                st_ap = compute_stats(cand_a_p)
                if _active_dynamic_key(st_ap) < _active_dynamic_key(st_a):
                    cand_a, st_a = cand_a_p, st_ap
                    tr_a.extend(tr_a_pol)
            if int(st_a["depth_2q"]) < gen6_depth_2q:
                ka = _active_dynamic_key(st_a)
                best_dyn_circ = cand_a
                best_dyn_stats = st_a
                best_dyn_key = ka
                best_dyn_trace = list(trace) + tr_a

        # Path B: Active constant-depth compression on seed-normalized input
        tr_b: List[Dict[str, Any]] = list(seed_trace_snapshot)
        cand_b, ch_b = pass_active_constant_depth(seed_circ, tr_b)
        if ch_b:
            tr_b_pol: List[Dict[str, Any]] = []
            cand_b_p, ch_bp = pass_seed_norm(cand_b, tr_b_pol)
            st_b = compute_stats(cand_b)
            if ch_bp:
                st_bp = compute_stats(cand_b_p)
                if _active_dynamic_key(st_bp) < _active_dynamic_key(st_b):
                    cand_b, st_b = cand_b_p, st_bp
                    tr_b.extend(tr_b_pol)

            tr_b_u: List[Dict[str, Any]] = []
            cand_b_u, ch_bu = pass_unitary_island_v2(cand_b, tr_b_u, max_island_qubits=2048, gen=native_gen_id)
            if ch_bu:
                st_bu = compute_stats(cand_b_u)
                if int(st_bu["depth_2q"]) <= int(st_b["depth_2q"]) and _active_dynamic_key(st_bu) < _active_dynamic_key(st_b):
                    cand_b, st_b = cand_b_u, st_bu
                    tr_b.extend(tr_b_u)

            if int(st_b["depth_2q"]) < gen6_depth_2q:
                kb = _active_dynamic_key(st_b)
                if best_dyn_key is None or kb < best_dyn_key:
                    best_dyn_circ = cand_b
                    best_dyn_stats = st_b
                    best_dyn_key = kb
                    best_dyn_trace = tr_b

        if best_dyn_circ is not None and best_dyn_stats is not None and best_dyn_trace is not None:
            cur = best_dyn_circ
            cur_stats = best_dyn_stats
            trace = best_dyn_trace

    opt_elapsed_ms = (time.perf_counter() - t_opt0) * 1000.0

    clean_trace = _sanitize_trace(trace)
    rule_counts: Counter[str] = Counter(step["rule"] for step in clean_trace if step.get("rule"))

    # --- Oracle Verification (Timed Strictly Separately) ---
    verify_elapsed_ms = 0.0
    verified: Optional[bool] = None
    verification: Optional[Dict[str, Any]] = None
    if verify:
        t_ver0 = time.perf_counter()
        eff_max_exact = _resolve_effective_max_exact_qubits(
            circ, cur, max_exact_qubits, max_exact_tier1_qubits
        )
        ver_raw = verify_equivalence(circ, cur, max_exact_qubits=eff_max_exact)
        verify_elapsed_ms = (time.perf_counter() - t_ver0) * 1000.0
        verification = _json_sanitize(ver_raw)
        verified = bool(ver_raw.get("verified", False))

    gen_meta = LINEAR_MAP_GENERATIONS[gen_id]
    return {
        "gen_id": int(gen_id),
        "gen_tag": gen_meta["tag"],
        "gen_name": gen_meta["name"],
        "regime": circ.regime,
        "active_dynamic_enabled": bool(gen_id == 7 and do_active_dynamic),
        "has_native_backend": bool(HAS_NATIVE_BACKEND),
        "native_gen_id": int(native_gen_id),
        "compiled_circuit": cur,
        "init_stats": _json_sanitize(init_stats),
        "stats": _json_sanitize(cur_stats),
        "trace": clean_trace,
        "trace_length": len(clean_trace),
        "rule_counts": rule_counts,
        "opt_elapsed_ms": float(opt_elapsed_ms),
        "verify_elapsed_ms": float(verify_elapsed_ms),
        "elapsed_ms": float(opt_elapsed_ms + verify_elapsed_ms),
        "verified": verified,
        "verification": verification,
    }


# ---------------------------------------------------------------------------
# Proof-Carrying Trace & Equivalence Auditor
# ---------------------------------------------------------------------------

def verify_linear_map_trace(
    orig: LinearMapCircuit,
    compiled: LinearMapCircuit,
    trace: List[Dict[str, Any]],
    *,
    max_exact_qubits: int = 10,
    max_exact_tier1_qubits: Optional[int] = None,
) -> Dict[str, Any]:
    """Audit a proof-carrying compilation trace plus Tier 3 structural and Tier 1/2 semantic equivalence.

    Verifies:
      1. Trace structural integrity: ``trace`` is a list of dicts, each containing a non-empty
         string ``"rule"`` name.
      2. Tier 3 ``verify_structural_and_causal`` on both ``orig`` and ``compiled``, including
         matching external quantum ``len(inputs)``/``len(outputs)`` and ``classical_outputs`` signatures.
      3. Tier 1/2 exact semantic equivalence via ``verify_equivalence`` whenever within
         ``max_exact_qubits`` (with clean Tier 3 fallback at large scale).
    """
    t0 = time.perf_counter()
    trace_errors: List[str] = []
    rule_counts: Counter[str] = Counter()

    if not isinstance(trace, list):
        trace_errors.append(f"trace must be a list, got {type(trace).__name__}")
    else:
        for idx, step in enumerate(trace):
            if not isinstance(step, dict):
                trace_errors.append(f"trace[{idx}] must be a dict, got {type(step).__name__}")
                continue
            rule = step.get("rule")
            if not isinstance(rule, str) or not rule.strip():
                trace_errors.append(f"trace[{idx}] has missing or empty 'rule' name: {rule!r}")
                continue
            rule_counts[rule.strip()] += 1

    trace_valid = len(trace_errors) == 0

    r3_orig = verify_structural_and_causal(orig)
    r3_comp = verify_structural_and_causal(compiled, reference=orig)

    sig_errors: List[str] = []
    if len(orig.inputs) != len(compiled.inputs):
        sig_errors.append(f"len(inputs) mismatch: {len(orig.inputs)} != {len(compiled.inputs)}")
    if len(orig.outputs) != len(compiled.outputs):
        sig_errors.append(f"len(outputs) mismatch: {len(orig.outputs)} != {len(compiled.outputs)}")
    if tuple(orig.classical_outputs) != tuple(compiled.classical_outputs):
        sig_errors.append(
            f"classical_outputs mismatch: {orig.classical_outputs!r} != {compiled.classical_outputs!r}"
        )

    signature_match = len(sig_errors) == 0
    structural_ok = bool(r3_orig["valid"] and r3_comp["valid"] and signature_match)

    eff_max_exact = _resolve_effective_max_exact_qubits(
        orig, compiled, max_exact_qubits, max_exact_tier1_qubits
    )
    ver_raw = verify_equivalence(orig, compiled, max_exact_qubits=eff_max_exact)
    equiv_verified = bool(ver_raw.get("verified", False))

    all_ok = bool(trace_valid and structural_ok and equiv_verified)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "verified": all_ok,
        "trace_valid": trace_valid,
        "trace_length": len(trace) if isinstance(trace, list) else 0,
        "trace_errors": trace_errors,
        "rule_counts": rule_counts,
        "signature_match": signature_match,
        "signature_errors": sig_errors,
        "structural_ok": structural_ok,
        "exact_checked": bool(ver_raw.get("exact_checked", False)),
        "equivalent": ver_raw.get("equivalent"),
        "tier": int(ver_raw.get("tier", 3)),
        "mode": str(ver_raw.get("mode", "structural")),
        "max_err": extract_verification_error(ver_raw),
        "tier3_orig": _json_sanitize(r3_orig),
        "tier3_compiled": _json_sanitize(r3_comp),
        "verification": _json_sanitize(ver_raw),
        "elapsed_ms": float(elapsed_ms),
    }
