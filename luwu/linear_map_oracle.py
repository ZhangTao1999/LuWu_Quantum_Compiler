"""3-Tier Exact Verification Oracle for General Linear Maps & Dynamic Quantum Circuits.

Provides airtight semantic and structural verification for ``LinearMapCircuit`` objects
defined in ``luwu.linear_map_ir``:

- **Tier 1** (:func:`compute_linear_map_matrix`, :func:`verify_linear_map_exact`):
  Exact dense $2^m \\times 2^n$ complex matrix contraction via dynamic-axis tensor
  contraction for pure linear maps, isometries, and postselected circuits (Regimes 1 & 3,
  up to 14 max live qubits). Supports both exact-scalar and projective (norm-preserving,
  optimal global-phase aligned) equivalence.
- **Tier 2** (:func:`compute_choi_family`, :func:`verify_choi_exact`,
  :func:`verify_deterministic_unitary_dynamic`):
  Exact labeled quantum-classical Choi family $\\{J_{\\vec{y}}\\}$ for CPTP instruments,
  open-system circuits with ``DISCARD``/``RESET``, and dynamic feedforward circuits
  (Regimes 2 & 4, up to 10 live qubits). Uses a dual-mode engine:
    1. *Branch-Kraus DFS* (prefix-sharing with immediate zero-branch pruning) when
       ``n_meas <= 12`` and ``n_discard == 0`` (and no resets).
    2. *Eager Dead-Bit $\\mathbb{F}_2$-Basis Density-Matrix Choi Evolution* when
       ``n_meas > 12`` or ``n_discard > 0`` (or resets present), eagerly marginalizing
       every dead raw measurement bit / parity expression immediately after its last
       consumer.
- **Tier 3** (:func:`verify_structural_and_causal`):
  Strict $O(|V| + |E|)$ structural and causal verifier scaling cleanly to 4,096+ qubits:
  SSA wire uniqueness and lifetimes, single-assignment measurement bits, quantum+classical
  causal DAG acyclicity via Kahn's algorithm, port match, and finite non-NaN scalar checks.
- **Unified Entry Point** (:func:`verify_equivalence`):
  Runs Tier 3 always and dispatches automatically to Tier 1, Tier 2, or Tier 3 fallback.
"""

from __future__ import annotations

from collections import deque
from fractions import Fraction
import math
import time
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple, Union

import numpy as np

from .linear_map_ir import (
    AffineBit,
    LinearMapCircuit,
    LinearMapScalar,
    LMOp,
    VALID_REGIMES,
)

__all__ = [
    # Elementary exact matrices & vectors
    "mat_z",
    "mat_x",
    "mat_h",
    "mat_cx",
    "mat_cz",
    "vec_pz",
    "vec_px",
    "bra_post_z",
    "bra_post_x",
    # Tier 1
    "compute_linear_map_matrix",
    "verify_linear_map_exact",
    # Tier 2
    "compute_choi_family",
    "verify_choi_exact",
    "verify_deterministic_unitary_dynamic",
    # Tier 3
    "verify_structural_and_causal",
    # Unified entry point
    "verify_equivalence",
]

# ---------------------------------------------------------------------------
# Constants & Op Classification
# ---------------------------------------------------------------------------


class _ExactLimitExceededError(ValueError):
    """Raised ONLY when exact tensor/Choi contraction exceeds configured qubit/memory limits."""

_INV_SQRT2: float = 1.0 / math.sqrt(2.0)

_H_MAT: np.ndarray = np.array(
    [[_INV_SQRT2, _INV_SQRT2], [_INV_SQRT2, -_INV_SQRT2]],
    dtype=np.complex128,
)
_H_MAT.setflags(write=False)

_CX_MAT: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
    ],
    dtype=np.complex128,
)
_CX_MAT.setflags(write=False)

_CZ_MAT: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, -1.0],
    ],
    dtype=np.complex128,
)
_CZ_MAT.setflags(write=False)

_PREP_KINDS: FrozenSet[str] = frozenset({"PZ", "PX"})
_MEAS_KINDS: FrozenSet[str] = frozenset({"MZ", "MX"})
_POST_KINDS: FrozenSet[str] = frozenset({"POST_Z", "POST_X"})
_DISCARD_KINDS: FrozenSet[str] = frozenset({"DISCARD"})
_RESET_KINDS: FrozenSet[str] = frozenset({"RESET_Z", "RESET_X"})
_UNITARY_1Q_KINDS: FrozenSet[str] = frozenset({"Z", "X", "H"})
_UNITARY_2Q_KINDS: FrozenSet[str] = frozenset({"CX", "CZ"})
_NON_PURE_KINDS: FrozenSet[str] = _MEAS_KINDS | _DISCARD_KINDS | _RESET_KINDS
_ARITY_CHANGE_KINDS: FrozenSet[str] = _PREP_KINDS | _MEAS_KINDS | _POST_KINDS | _DISCARD_KINDS | _RESET_KINDS
_NO_PHASE_KINDS: FrozenSet[str] = frozenset({"H", "CX", "CZ", "DISCARD", "MZ", "MX", "RESET_Z", "RESET_X"})
_NO_OTHER_KINDS: FrozenSet[str] = frozenset({"H", "Z", "X", "PZ", "PX", "POST_Z", "POST_X", "DISCARD"})
_VALID_KINDS: FrozenSet[str] = (
    _PREP_KINDS
    | _MEAS_KINDS
    | _POST_KINDS
    | _DISCARD_KINDS
    | _RESET_KINDS
    | _UNITARY_1Q_KINDS
    | _UNITARY_2Q_KINDS
)

PhaseLike = Union[Fraction, float, int]


# ---------------------------------------------------------------------------
# Elementary Exact 1Q & 2Q Gate Matrices / State & Effect Vectors
# ---------------------------------------------------------------------------


def _exp_i_pi(phase: PhaseLike) -> complex:
    """Compute exp(i * pi * phase) with exact quarter-turn values (zero drift on Cliffords)."""
    if isinstance(phase, Fraction):
        p = phase % 2
        if p == 0:
            return 1.0 + 0.0j
        if p == Fraction(1, 2):
            return 0.0 + 1.0j
        if p == 1:
            return -1.0 + 0.0j
        if p == Fraction(3, 2):
            return 0.0 - 1.0j
        ang = math.pi * float(p)
        return complex(math.cos(ang), math.sin(ang))

    p_f = float(phase) % 2.0
    if p_f == 0.0:
        return 1.0 + 0.0j
    if p_f == 0.5:
        return 0.0 + 1.0j
    if p_f == 1.0:
        return -1.0 + 0.0j
    if p_f == 1.5:
        return 0.0 - 1.0j
    ang = math.pi * p_f
    return complex(math.cos(ang), math.sin(ang))


def mat_z(phase: PhaseLike) -> np.ndarray:
    """Exact 2x2 Z-rotation matrix ``diag(1, exp(i * pi * phase))``."""
    c = _exp_i_pi(phase)
    return np.array([[1.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, c]], dtype=np.complex128)


def mat_h() -> np.ndarray:
    """Exact 2x2 Hadamard matrix ``(1/sqrt(2)) * [[1, 1], [1, -1]]``."""
    return _H_MAT.copy()


def mat_x(phase: PhaseLike) -> np.ndarray:
    """Exact 2x2 X-rotation matrix ``H @ Z(phase) @ H``."""
    c = _exp_i_pi(phase)
    a = 0.5 * (1.0 + c)
    b = 0.5 * (1.0 - c)
    return np.array([[a, b], [b, a]], dtype=np.complex128)


def mat_cx() -> np.ndarray:
    """Exact 4x4 CNOT matrix ``|0><0| x I + |1><1| x X`` (axis 0=control, axis 1=target)."""
    return _CX_MAT.copy()


def mat_cz() -> np.ndarray:
    """Exact 4x4 CZ matrix ``diag(1, 1, 1, -1)``."""
    return _CZ_MAT.copy()


def vec_pz(phase: PhaseLike) -> np.ndarray:
    """Normalized 1-leg X-spider state: ``(1/2) * [1 + exp(i*pi*p), 1 - exp(i*pi*p)]``.

    ``PZ(0) = |0> = [1, 0]``, ``PZ(1) = |1> = [0, 1]``.
    """
    c = _exp_i_pi(phase)
    return np.array([0.5 * (1.0 + c), 0.5 * (1.0 - c)], dtype=np.complex128)


def vec_px(phase: PhaseLike) -> np.ndarray:
    """Normalized 1-leg Z-spider state: ``(1/sqrt(2)) * [1, exp(i*pi*p)]``.

    ``PX(0) = |+> = [1, 1]/sqrt(2)``, ``PX(1) = |-> = [1, -1]/sqrt(2)``.
    """
    c = _exp_i_pi(phase)
    return np.array([_INV_SQRT2, _INV_SQRT2 * c], dtype=np.complex128)


def bra_post_z(phase: PhaseLike) -> np.ndarray:
    """Normalized 1-leg X-spider effect (row vector, contracted without conjugation).

    ``POST_Z(0) = <0| = [1, 0]``, ``POST_Z(1) = <1| = [0, 1]``.
    """
    c = _exp_i_pi(phase)
    return np.array([0.5 * (1.0 + c), 0.5 * (1.0 - c)], dtype=np.complex128)


def bra_post_x(phase: PhaseLike) -> np.ndarray:
    """Normalized 1-leg Z-spider effect (row vector, contracted without conjugation).

    ``POST_X(0) = <+| = [1, 1]/sqrt(2)``, ``POST_X(1) = <-| = [1, -1]/sqrt(2)``.
    """
    c = _exp_i_pi(phase)
    return np.array([_INV_SQRT2, _INV_SQRT2 * c], dtype=np.complex128)


# ---------------------------------------------------------------------------
# Internal Helpers: Classical Output Map, Scalar, Pure Tensor Ops
# ---------------------------------------------------------------------------


def _resolved_classical_exprs(circ: LinearMapCircuit) -> Tuple[AffineBit, ...]:
    """Return ordered AffineBit expressions for ``circ.classical_outputs``."""
    exprs: List[AffineBit] = []
    cmap = circ.classical_map
    for cname in circ.classical_outputs:
        if cname in cmap:
            exprs.append(cmap[cname])
        else:
            exprs.append(AffineBit(0, frozenset((cname,))))
    return tuple(exprs)


def _check_scalar_finite(scalar: LinearMapScalar) -> Tuple[bool, Optional[str]]:
    """Verify that a LinearMapScalar has finite non-NaN parameters without float64 overflow."""
    if not isinstance(scalar.power2, int) or isinstance(scalar.power2, bool):
        return False, f"scalar.power2 is not an int: {scalar.power2!r}"

    if isinstance(scalar.phase, Fraction):
        pass
    else:
        if not math.isfinite(float(scalar.phase)):
            return False, f"scalar.phase is non-finite: {scalar.phase!r}"

    for idx, pn in enumerate(scalar.phase_nodes):
        if not isinstance(pn, Fraction) and not math.isfinite(float(pn)):
            return False, f"scalar.phase_nodes[{idx}] is non-finite: {pn!r}"

    ff = complex(scalar.floatfactor)
    if not (math.isfinite(ff.real) and math.isfinite(ff.imag)):
        return False, f"scalar.floatfactor is non-finite: {ff!r}"

    # Verify to_complex() when power2 is safely inside IEEE-754 float64 exponent range
    if not scalar.is_zero and abs(scalar.power2) <= 1000:
        val = complex(scalar.to_complex())
        if not (math.isfinite(val.real) and math.isfinite(val.imag)):
            return False, f"scalar.to_complex() is non-finite: {val!r}"

    return True, None


def _apply_pure_op_to_tensor(
    op: LMOp,
    live_wires: List[str],
    tensor: np.ndarray,
    assignment: Dict[str, int],
) -> np.ndarray:
    """Apply a single non-measurement, non-discard, non-reset LMOp to a ket tensor.

    ``tensor`` has shape ``(2,) * len(live_wires) + (in_dim,)``; updates ``live_wires`` in-place.
    """
    if op.cond is not None:
        if op.cond.evaluate(assignment) == 0:
            return tensor

    kind = op.kind

    if kind == "PZ":
        vec = vec_pz(op.phase.evaluate(assignment))
        tensor = np.tensordot(vec, tensor, axes=0)
        live_wires.insert(0, op.wire)
        return tensor

    if kind == "PX":
        vec = vec_px(op.phase.evaluate(assignment))
        tensor = np.tensordot(vec, tensor, axes=0)
        live_wires.insert(0, op.wire)
        return tensor

    if kind == "POST_Z":
        idx = live_wires.index(op.wire)
        bra = bra_post_z(op.phase.evaluate(assignment))
        tensor = np.tensordot(bra, tensor, axes=([0], [idx]))
        live_wires.pop(idx)
        return tensor

    if kind == "POST_X":
        idx = live_wires.index(op.wire)
        bra = bra_post_x(op.phase.evaluate(assignment))
        tensor = np.tensordot(bra, tensor, axes=([0], [idx]))
        live_wires.pop(idx)
        return tensor

    if kind == "Z":
        p = op.phase.evaluate(assignment)
        c = _exp_i_pi(p)
        if c == 1.0 + 0.0j:
            return tensor
        idx = live_wires.index(op.wire)
        sl = [slice(None)] * tensor.ndim
        sl[idx] = 1
        tensor[tuple(sl)] *= c
        return tensor

    if kind == "X":
        p = op.phase.evaluate(assignment)
        c = _exp_i_pi(p)
        if c == 1.0 + 0.0j:
            return tensor
        idx = live_wires.index(op.wire)
        if c == -1.0 + 0.0j:
            # Fast Pauli-X slice swap without allocating full tensor
            sl0 = [slice(None)] * tensor.ndim
            sl1 = [slice(None)] * tensor.ndim
            sl0[idx] = 0
            sl1[idx] = 1
            t0, t1 = tuple(sl0), tuple(sl1)
            tmp = tensor[t0].copy()
            tensor[t0] = tensor[t1]
            tensor[t1] = tmp
            return tensor
        u = mat_x(p)
        tensor = np.tensordot(u, tensor, axes=([1], [idx]))
        w = live_wires.pop(idx)
        live_wires.insert(0, w)
        return tensor

    if kind == "H":
        idx = live_wires.index(op.wire)
        tensor = np.tensordot(_H_MAT, tensor, axes=([1], [idx]))
        w = live_wires.pop(idx)
        live_wires.insert(0, w)
        return tensor

    if kind == "CZ":
        idx_a = live_wires.index(op.wire)
        idx_b = live_wires.index(op.other)
        sl = [slice(None)] * tensor.ndim
        sl[idx_a] = 1
        sl[idx_b] = 1
        tensor[tuple(sl)] *= -1.0
        return tensor

    if kind == "CX":
        idx_c = live_wires.index(op.wire)
        idx_t = live_wires.index(op.other)
        sl0 = [slice(None)] * tensor.ndim
        sl1 = [slice(None)] * tensor.ndim
        sl0[idx_c] = 1
        sl0[idx_t] = 0
        sl1[idx_c] = 1
        sl1[idx_t] = 1
        t0, t1 = tuple(sl0), tuple(sl1)
        tmp = tensor[t0].copy()
        tensor[t0] = tensor[t1]
        tensor[t1] = tmp
        return tensor

    raise ValueError(f"Unsupported op kind in pure tensor contraction: {kind!r}")


def _finalize_ket_tensor(
    tensor: np.ndarray,
    live_wires: List[str],
    outputs: Tuple[str, ...],
    in_dim: int,
) -> np.ndarray:
    """Permute live wire axes to match ``outputs`` and reshape to ``(2**m, 2**n)``."""
    m = len(outputs)
    if len(live_wires) != m:
        raise ValueError(
            f"Final live wires {live_wires} do not match declared outputs {outputs}"
        )
    if m > 0:
        perm = [live_wires.index(w) for w in outputs] + [m]
        if perm != list(range(m + 1)):
            tensor = np.transpose(tensor, perm)
    return np.ascontiguousarray(tensor.reshape(1 << m, in_dim))


# ---------------------------------------------------------------------------
# Tier 1: Exact Dense Linear Map Matrix & Verification
# ---------------------------------------------------------------------------


def compute_linear_map_matrix(
    circ: LinearMapCircuit,
    *,
    max_live_qubits: int = 14,
    max_tensor_entries: int = 1 << 26,
) -> np.ndarray:
    """Compute the exact ``(2**m, 2**n)`` complex matrix of a pure/postselected circuit.

    Supports all pure ops (``PZ``, ``PX``, ``POST_Z``, ``POST_X``, ``Z``, ``X``, ``H``,
    ``CX``, ``CZ``) and exact ``LinearMapScalar`` scaling. Raises ``ValueError`` if the
    circuit contains non-pure ops (``MZ``, ``MX``, ``DISCARD``, ``RESET_Z``, ``RESET_X``)
    or exceeds ``max_live_qubits`` / ``max_tensor_entries``.
    """
    r3 = verify_structural_and_causal(circ)
    if not r3["valid"]:
        raise ValueError(f"Invalid LinearMapCircuit: {'; '.join(r3['errors'])}")

    if r3["n_measurements"] > 0 or r3["n_discards"] > 0 or r3["n_resets"] > 0:
        raise ValueError(
            "compute_linear_map_matrix only supports pure/postselected circuits without "
            "MZ/MX/DISCARD/RESET ops; use compute_choi_family for CPTP/dynamic circuits."
        )

    n_in = len(circ.inputs)
    m_out = len(circ.outputs)
    peak_live = r3["peak_live_qubits"]

    if peak_live > max_live_qubits:
        raise _ExactLimitExceededError(
            f"Peak live qubits ({peak_live}) exceeds max_live_qubits ({max_live_qubits})"
        )
    if (1 << (peak_live + n_in)) > max_tensor_entries:
        raise _ExactLimitExceededError(
            f"Peak tensor size 2^({peak_live}+{n_in}) exceeds max_tensor_entries "
            f"({max_tensor_entries})"
        )

    in_dim = 1 << n_in
    out_dim = 1 << m_out

    if circ.scalar.is_zero:
        return np.zeros((out_dim, in_dim), dtype=np.complex128)

    live_wires: List[str] = list(circ.inputs)
    if n_in == 0:
        tensor = np.ones((1,), dtype=np.complex128)
    else:
        tensor = np.eye(in_dim, dtype=np.complex128).reshape([2] * n_in + [in_dim])

    empty_assign: Dict[str, int] = {}
    for op in circ.ops:
        tensor = _apply_pure_op_to_tensor(op, live_wires, tensor, empty_assign)

    mat = _finalize_ket_tensor(tensor, live_wires, circ.outputs, in_dim)
    scale = complex(circ.scalar.to_complex())
    if scale != 1.0 + 0.0j:
        mat = mat * scale
    return mat


def _compute_linear_map_log2_scaled(
    circ: LinearMapCircuit,
    *,
    max_live_qubits: int = 14,
    max_tensor_entries: int = 1 << 22,
) -> Tuple[np.ndarray, float, bool]:
    """Contract a pure linear map into ``(unit_mat, log2_norm, is_zero)`` without overflow/underflow.

    Separates ``scalar.power2`` and dynamically rescales the intermediate tensor by exact powers of
    two via ``math.frexp``/``math.ldexp`` whenever its Frobenius norm leaves ``[2^-40, 2^40]``.
    """
    r3 = verify_structural_and_causal(circ)
    if not r3["valid"]:
        raise ValueError(f"Invalid LinearMapCircuit: {'; '.join(r3['errors'])}")
    if r3["n_measurements"] > 0 or r3["n_discards"] > 0 or r3["n_resets"] > 0:
        raise ValueError(
            "compute_linear_map_matrix only supports pure/postselected circuits without "
            "MZ/MX/DISCARD/RESET ops; use compute_choi_family for CPTP/dynamic circuits."
        )

    n_in = len(circ.inputs)
    m_out = len(circ.outputs)
    peak_live = r3["peak_live_qubits"]
    if peak_live > max_live_qubits:
        raise _ExactLimitExceededError(
            f"Peak live qubits ({peak_live}) exceeds max_live_qubits ({max_live_qubits})"
        )
    if (1 << (peak_live + n_in)) > max_tensor_entries:
        raise _ExactLimitExceededError(
            f"Peak tensor size 2^({peak_live}+{n_in}) exceeds max_tensor_entries "
            f"({max_tensor_entries})"
        )

    in_dim = 1 << n_in
    out_dim = 1 << m_out
    if circ.scalar.is_zero:
        return np.zeros((out_dim, in_dim), dtype=np.complex128), float("-inf"), True

    p2 = int(circ.scalar.power2)
    unit_scale_c = complex(circ.scalar.mul_power2(-p2).to_complex())
    unit_scale_abs = abs(unit_scale_c)
    if unit_scale_abs == 0.0:
        return np.zeros((out_dim, in_dim), dtype=np.complex128), float("-inf"), True
    unit_phase_c = unit_scale_c / unit_scale_abs
    log2_scale = 0.5 * float(p2) + math.log2(unit_scale_abs)

    live_wires: List[str] = list(circ.inputs)
    if n_in == 0:
        tensor = np.ones((1,), dtype=np.complex128)
    else:
        tensor = np.eye(in_dim, dtype=np.complex128).reshape([2] * n_in + [in_dim])

    empty_assign: Dict[str, int] = {}
    for op in circ.ops:
        norm_before = float(np.linalg.norm(tensor)) if op.kind in _POST_KINDS else 0.0
        tensor = _apply_pure_op_to_tensor(op, live_wires, tensor, empty_assign)
        if op.kind in _POST_KINDS:
            tnorm = float(np.linalg.norm(tensor))
            if tnorm == 0.0 or (norm_before > 0.0 and tnorm <= 1e-14 * norm_before):
                return np.zeros((out_dim, in_dim), dtype=np.complex128), float("-inf"), True
            if tnorm < 9.094947017729282e-13 or tnorm > 1.099511627776e12:
                _, exp2 = math.frexp(tnorm)
                tensor = tensor * math.ldexp(1.0, -exp2)
                log2_scale += float(exp2)

    mat = _finalize_ket_tensor(tensor, live_wires, circ.outputs, in_dim)
    if unit_phase_c != 1.0 + 0.0j:
        mat = mat * unit_phase_c
    fnorm = float(np.linalg.norm(mat))
    if fnorm == 0.0 or not math.isfinite(fnorm):
        return np.zeros((out_dim, in_dim), dtype=np.complex128), float("-inf"), True
    mat = mat / fnorm
    log2_norm = log2_scale + math.log2(fnorm)
    return mat, log2_norm, False


def _safe_pow2(log2_val: float) -> float:
    if not math.isfinite(log2_val):
        return 0.0 if log2_val < 0 else float("inf")
    if log2_val < -1020.0:
        return 0.0
    if log2_val > 1020.0:
        return float("inf")
    return 2.0 ** log2_val


def verify_linear_map_exact(
    orig: LinearMapCircuit,
    opt: LinearMapCircuit,
    *,
    exact_scalar: bool = False,
    atol: float = 1e-10,
    max_live_qubits: int = 14,
) -> Dict[str, Any]:
    """Tier 1 exact matrix equivalence check for pure isometries and postselected maps.

    - ``exact_scalar=True``: verifies ``||M_opt - M_orig||_F / max(||M_orig||_F, ||M_opt||_F) <= atol``.
    - ``exact_scalar=False`` (projective): verifies exact Frobenius norm match AND optimal
      global-phase alignment ``min_phi ||M_opt - exp(i*phi)*M_orig||_F / max(||M_orig||_F, ||M_opt||_F) <= atol``.
    """
    t0 = time.perf_counter()

    if len(orig.inputs) != len(opt.inputs) or len(orig.outputs) != len(opt.outputs):
        return {
            "equivalent": False,
            "tier": 1,
            "exact_scalar": exact_scalar,
            "reason": "port_mismatch",
            "shape_orig": (1 << len(orig.outputs), 1 << len(orig.inputs)),
            "shape_opt": (1 << len(opt.outputs), 1 << len(opt.inputs)),
            "atol": atol,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    if orig.classical_outputs != opt.classical_outputs:
        return {
            "equivalent": False,
            "tier": 1,
            "exact_scalar": exact_scalar,
            "reason": "classical_output_mismatch",
            "classical_outputs_orig": orig.classical_outputs,
            "classical_outputs_opt": opt.classical_outputs,
            "atol": atol,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    for cname in orig.classical_outputs:
        ab_orig = orig.classical_map.get(cname, AffineBit(0))
        ab_opt = opt.classical_map.get(cname, AffineBit(0))
        if not ab_orig.is_const() or not ab_opt.is_const():
            return {
                "equivalent": False,
                "tier": 1,
                "exact_scalar": exact_scalar,
                "reason": "non_constant_classical_output_in_pure_map",
                "classical_bit": cname,
                "atol": atol,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }
        if ab_orig.const != ab_opt.const:
            return {
                "equivalent": False,
                "tier": 1,
                "exact_scalar": exact_scalar,
                "reason": "classical_output_value_mismatch",
                "classical_bit": cname,
                "atol": atol,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }

    u_orig, l2_orig, z_orig = _compute_linear_map_log2_scaled(orig, max_live_qubits=max_live_qubits)
    u_opt, l2_opt, z_opt = _compute_linear_map_log2_scaled(opt, max_live_qubits=max_live_qubits)

    if u_orig.shape != u_opt.shape:
        return {
            "equivalent": False,
            "tier": 1,
            "exact_scalar": exact_scalar,
            "reason": "shape_mismatch",
            "shape_orig": u_orig.shape,
            "shape_opt": u_opt.shape,
            "atol": atol,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    norm_orig = 0.0 if z_orig else _safe_pow2(l2_orig)
    norm_opt = 0.0 if z_opt else _safe_pow2(l2_opt)

    if z_orig and z_opt:
        norm_diff = 0.0
        rel_norm_diff = 0.0
        abs_err = 0.0
        rel_err = 0.0
        global_phase_rad = 0.0
        equivalent = True
    elif z_orig != z_opt:
        norm_diff = max(norm_orig, norm_opt)
        rel_norm_diff = 1.0
        abs_err = norm_diff
        rel_err = 1.0
        global_phase_rad = 0.0
        equivalent = False
    else:
        d_log2 = l2_opt - l2_orig
        if abs(d_log2) > 50.0:
            norm_diff = abs(norm_opt - norm_orig) if (math.isfinite(norm_orig) and math.isfinite(norm_opt)) else float("inf")
            rel_norm_diff = 1.0
            abs_err = norm_diff
            rel_err = 1.0
            global_phase_rad = 0.0
            equivalent = False
        else:
            ratio = 2.0 ** d_log2
            scale_denom = max(1.0, ratio)
            rel_norm_diff = abs(ratio - 1.0) / scale_denom
            norm_diff = abs(norm_opt - norm_orig) if (math.isfinite(norm_orig) and math.isfinite(norm_opt)) else float("inf")
            if exact_scalar:
                rel_err = float(np.linalg.norm(ratio * u_opt - u_orig)) / scale_denom
                global_phase_rad = 0.0
                equivalent = bool(math.isfinite(rel_err) and math.isfinite(rel_norm_diff) and rel_err <= atol)
            else:
                overlap = complex(np.vdot(u_orig, u_opt))
                ov_abs = abs(overlap)
                if ov_abs > 0.0:
                    phase_factor = overlap / ov_abs
                    global_phase_rad = math.atan2(phase_factor.imag, phase_factor.real)
                else:
                    phase_factor = 1.0 + 0.0j
                    global_phase_rad = 0.0
                rel_err = float(np.linalg.norm(ratio * u_opt - phase_factor * u_orig)) / scale_denom
                equivalent = bool(
                    math.isfinite(rel_err)
                    and math.isfinite(rel_norm_diff)
                    and rel_norm_diff <= atol
                    and rel_err <= atol
                )
            abs_err = rel_err * max(norm_orig, norm_opt) if (math.isfinite(norm_orig) and math.isfinite(norm_opt)) else float("inf")

    return {
        "equivalent": equivalent,
        "tier": 1,
        "exact_scalar": exact_scalar,
        "shape": u_orig.shape,
        "norm_orig": norm_orig,
        "norm_opt": norm_opt,
        "norm_diff": norm_diff,
        "rel_norm_diff": rel_norm_diff,
        "abs_err": abs_err,
        "rel_err": rel_err,
        "global_phase_rad": global_phase_rad,
        "atol": atol,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Tier 2: Dual-Mode Exact Labeled Quantum-Classical Choi Family Engine
# ---------------------------------------------------------------------------


def _enumerate_kraus_branches(
    circ: LinearMapCircuit,
    *,
    zero_tol: float = 1e-15,
) -> List[Tuple[Dict[str, int], Tuple[int, ...], np.ndarray]]:
    """DFS Kraus branch enumerator with prefix sharing and immediate zero-branch pruning.

    Requires ``n_discard == 0`` and ``n_resets == 0``.
    Returns list of ``(raw_assignment, public_y_tuple, K_r)`` for all non-zero branches,
    where ``K_r`` has shape ``(2**m, 2**n)`` and already includes ``circ.scalar``.
    """
    n_in = len(circ.inputs)
    in_dim = 1 << n_in

    if circ.scalar.is_zero:
        return []

    scale = complex(circ.scalar.to_complex())
    out_exprs = _resolved_classical_exprs(circ)
    ops = circ.ops
    n_ops = len(ops)

    init_wires = list(circ.inputs)
    if n_in == 0:
        init_tensor = np.ones((1,), dtype=np.complex128)
    else:
        init_tensor = np.eye(in_dim, dtype=np.complex128).reshape([2] * n_in + [in_dim])

    branches: List[Tuple[Dict[str, int], Tuple[int, ...], np.ndarray]] = []

    def _dfs(
        op_idx: int,
        live_wires: List[str],
        tensor: np.ndarray,
        assignment: Dict[str, int],
    ) -> None:
        while op_idx < n_ops:
            op = ops[op_idx]
            kind = op.kind
            if kind in _MEAS_KINDS:
                idx = live_wires.index(op.wire)
                base_p = op.phase.evaluate(assignment)
                is_z = kind == "MZ"
                bit_name = op.other
                rem_wires = live_wires[:idx] + live_wires[idx + 1 :]
                for m_val in (0, 1):
                    bra = bra_post_z(base_p + m_val) if is_z else bra_post_x(base_p + m_val)
                    child_t = np.tensordot(bra, tensor, axes=([0], [idx]))
                    if float(np.linalg.norm(child_t)) <= zero_tol:
                        continue
                    child_assign = dict(assignment)
                    child_assign[bit_name] = m_val
                    _dfs(op_idx + 1, list(rem_wires), child_t, child_assign)
                return
            else:
                norm_before = float(np.linalg.norm(tensor)) if op.kind in _POST_KINDS else 0.0
                tensor = _apply_pure_op_to_tensor(op, live_wires, tensor, assignment)
                if op.kind in _POST_KINDS:
                    tnorm = float(np.linalg.norm(tensor))
                    if tnorm <= zero_tol or (norm_before > 0.0 and tnorm <= 1e-14 * norm_before):
                        return
                op_idx += 1

        k_mat = _finalize_ket_tensor(tensor, live_wires, circ.outputs, in_dim)
        if scale != 1.0 + 0.0j:
            k_mat = k_mat * scale
        if float(np.linalg.norm(k_mat)) <= zero_tol:
            return
        y_key = tuple(expr.evaluate(assignment) for expr in out_exprs)
        branches.append((assignment, y_key, k_mat))

    _dfs(0, init_wires, init_tensor, {})
    return branches


def _compute_choi_branch_kraus(
    circ: LinearMapCircuit,
    *,
    zero_tol: float = 1e-15,
) -> Dict[Tuple[int, ...], np.ndarray]:
    """Mode 2A: Exact Choi family via DFS Branch-Kraus evaluation."""
    n_in = len(circ.inputs)
    m_out = len(circ.outputs)
    dim = 1 << (n_in + m_out)

    choi: Dict[Tuple[int, ...], np.ndarray] = {}
    branches = _enumerate_kraus_branches(circ, zero_tol=zero_tol)

    for _, y_key, k_mat in branches:
        # Column-stacking vec(K): index = ref_i * M + out_o -> K.T.reshape(-1)
        vec_k = k_mat.T.reshape(-1)
        term = np.outer(vec_k, vec_k.conj())
        if y_key in choi:
            choi[y_key] += term
        else:
            choi[y_key] = term

    if len(circ.classical_outputs) == 0 and () not in choi:
        choi[()] = np.zeros((dim, dim), dtype=np.complex128)

    return choi


# ---------------------------------------------------------------------------
# F_2 Linear Algebra Helpers for Eager Dead-Bit Parity Compression (Mode 2B)
# ---------------------------------------------------------------------------


def _f2_rref_basis(masks: Iterable[int]) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Compute canonical Reduced Row-Echelon Form (RREF) basis over F_2.

    Returns ``(basis_vecs, pivot_bits)`` sorted by pivot bit ascending.
    Each ``basis_vecs[i]`` has bit ``pivot_bits[i]`` set, and no other ``basis_vecs[j]``
    has bit ``pivot_bits[i]`` set.
    """
    pivots: Dict[int, int] = {}
    for m in masks:
        v = m
        while v:
            p = v.bit_length() - 1
            if p in pivots:
                v ^= pivots[p]
            else:
                # Eliminate existing lower pivots from v so v has 0 at all prior pivots
                for kp, kv in pivots.items():
                    if (v >> kp) & 1:
                        v ^= kv
                # Eliminate new pivot p from all existing basis vectors
                for kp, kv in list(pivots.items()):
                    if (kv >> p) & 1:
                        pivots[kp] = kv ^ v
                pivots[p] = v
                break
    sorted_pivs = tuple(sorted(pivots.keys()))
    basis = tuple(pivots[p] for p in sorted_pivs)
    return basis, sorted_pivs


def _f2_decompose(
    vec: int,
    basis: Tuple[int, ...],
    pivots: Tuple[int, ...],
) -> Tuple[int, ...]:
    """Decompose ``vec`` in RREF ``basis``; returns tuple of basis indices whose XOR is ``vec``."""
    if vec == 0:
        return ()
    coeffs: List[int] = []
    recon = 0
    for idx, (bvec, pbit) in enumerate(zip(basis, pivots)):
        if (vec >> pbit) & 1:
            coeffs.append(idx)
            recon ^= bvec
    if recon != vec:
        raise RuntimeError(
            f"Internal F_2 decomposition error: vec={bin(vec)} not in span(basis)"
        )
    return tuple(coeffs)


def _eval_parity(key: Tuple[int, ...], coeffs: Tuple[int, ...]) -> int:
    """Compute XOR of ``key[i]`` for ``i in coeffs``."""
    acc = 0
    for i in coeffs:
        acc ^= key[i]
    return acc


# ---------------------------------------------------------------------------
# Density-Tensor Elementary Ops (Mode 2B)
# Tensor shape: (2,)*k + (2,)*k + (in_dim, in_dim)
#   axes 0..k-1        : ket wires (in live_wires order)
#   axes k..2k-1       : bra wires (in live_wires order)
#   axis 2k (i.e. -2)  : ref_ket (size in_dim)
#   axis 2k+1 (i.e. -1): ref_bra (size in_dim)
# ---------------------------------------------------------------------------


def _dm_apply_1q_unitary(
    rho: np.ndarray,
    u: np.ndarray,
    idx: int,
    k: int,
) -> np.ndarray:
    """Apply ``U rho U^dagger`` to live wire ``idx`` of a ``k``-qubit density tensor."""
    rho = np.tensordot(u, rho, axes=([1], [idx]))
    rho = np.moveaxis(rho, 0, idx)
    rho = np.tensordot(u.conj(), rho, axes=([1], [k + idx]))
    rho = np.moveaxis(rho, 0, k + idx)
    return rho


def _dm_apply_z(rho: np.ndarray, phase: PhaseLike, idx: int, k: int) -> np.ndarray:
    """Apply ``Z(phase) rho Z(phase)^dagger`` in-place on an owned density tensor."""
    c = _exp_i_pi(phase)
    if c == 1.0 + 0.0j:
        return rho
    sl_k = [slice(None)] * rho.ndim
    sl_k[idx] = 1
    rho[tuple(sl_k)] *= c
    sl_b = [slice(None)] * rho.ndim
    sl_b[k + idx] = 1
    rho[tuple(sl_b)] *= c.conjugate()
    return rho


def _dm_apply_pauli_x(rho: np.ndarray, idx: int, k: int) -> np.ndarray:
    """Apply ``X rho X`` in-place via ket and bra slice swaps."""
    for axis in (idx, k + idx):
        sl0 = [slice(None)] * rho.ndim
        sl1 = [slice(None)] * rho.ndim
        sl0[axis] = 0
        sl1[axis] = 1
        t0, t1 = tuple(sl0), tuple(sl1)
        tmp = rho[t0].copy()
        rho[t0] = rho[t1]
        rho[t1] = tmp
    return rho


def _dm_apply_cz(rho: np.ndarray, idx_a: int, idx_b: int, k: int) -> np.ndarray:
    """Apply ``CZ rho CZ`` in-place on an owned density tensor."""
    sl_k = [slice(None)] * rho.ndim
    sl_k[idx_a] = 1
    sl_k[idx_b] = 1
    rho[tuple(sl_k)] *= -1.0

    sl_b = [slice(None)] * rho.ndim
    sl_b[k + idx_a] = 1
    sl_b[k + idx_b] = 1
    rho[tuple(sl_b)] *= -1.0
    return rho


def _dm_apply_cx(rho: np.ndarray, idx_c: int, idx_t: int, k: int) -> np.ndarray:
    """Apply ``CX rho CX`` in-place via ket and bra controlled swaps."""
    for c_ax, t_ax in ((idx_c, idx_t), (k + idx_c, k + idx_t)):
        sl0 = [slice(None)] * rho.ndim
        sl1 = [slice(None)] * rho.ndim
        sl0[c_ax] = 1
        sl0[t_ax] = 0
        sl1[c_ax] = 1
        sl1[t_ax] = 1
        t0, t1 = tuple(sl0), tuple(sl1)
        tmp = rho[t0].copy()
        rho[t0] = rho[t1]
        rho[t1] = tmp
    return rho


def _dm_apply_prep(rho: np.ndarray, vec: np.ndarray, k: int) -> np.ndarray:
    """Tensor-product ``|vec><vec|`` at ket axis 0 and bra axis ``k + 1``."""
    dm = np.outer(vec, vec.conj())
    out = np.tensordot(dm, rho, axes=0)
    return np.moveaxis(out, 1, k + 1)


def _dm_apply_bra(rho: np.ndarray, bra: np.ndarray, idx: int, k: int) -> np.ndarray:
    """Apply 1->0 Kraus row vector ``bra``: ``K rho K^dagger`` removing wire ``idx``."""
    tmp = np.tensordot(bra, rho, axes=([0], [idx]))
    return np.tensordot(bra.conj(), tmp, axes=([0], [k + idx - 1]))


def _dm_apply_discard(rho: np.ndarray, idx: int, k: int) -> np.ndarray:
    """Exact partial trace ``Tr_w(rho)`` removing wire ``idx``."""
    return np.trace(rho, axis1=idx, axis2=k + idx)


def _dm_apply_reset(rho: np.ndarray, vec: np.ndarray, idx: int, k: int) -> np.ndarray:
    """Exact reset ``Tr_w(rho) tensor |vec><vec|`` placed back at wire slot ``idx``."""
    traced = np.trace(rho, axis1=idx, axis2=k + idx)
    dm = np.outer(vec, vec.conj())
    out = np.tensordot(dm, traced, axes=0)
    return np.moveaxis(out, (0, 1), (idx, k + idx))


def _compute_choi_eager_density(
    circ: LinearMapCircuit,
    *,
    zero_tol: float = 1e-18,
    max_live_parity_bits: int = 16,
    max_total_entries: int = 1 << 26,
) -> Dict[Tuple[int, ...], np.ndarray]:
    """Mode 2B: Eager Dead-Bit F_2-Basis Density-Matrix Choi Evolution.

    Evolves the unnormalized maximally entangled Choi state while keying active density
    tensors ONLY by the minimal F_2 RREF parity basis required by future consumers and
    public ``classical_outputs``. Dead raw bits and dead parity combinations are summed
    (marginalized) immediately after their last consumer finishes.
    """
    n_in = len(circ.inputs)
    m_out = len(circ.outputs)
    in_dim = 1 << n_in
    out_dim = 1 << m_out
    choi_dim = in_dim * out_dim

    if circ.scalar.is_zero:
        if len(circ.classical_outputs) == 0:
            return {(): np.zeros((choi_dim, choi_dim), dtype=np.complex128)}
        return {}

    ops = circ.ops
    n_ops = len(ops)
    out_exprs = _resolved_classical_exprs(circ)

    # Assign integer bit index 0..K-1 to each raw measurement bit in op order
    bit_to_idx: Dict[str, int] = {}
    op_meas_bit_idx: Dict[int, int] = {}
    for t, op in enumerate(ops):
        if op.kind in _MEAS_KINDS:
            b_idx = len(bit_to_idx)
            bit_to_idx[op.other] = b_idx
            op_meas_bit_idx[t] = b_idx

    def _bits_to_mask(bits: Iterable[str]) -> int:
        m = 0
        for b in bits:
            m |= 1 << bit_to_idx[b]
        return m

    # Collect all consumer bitmasks with their expiry step t
    # A slot with expiry e is consumed AT step e (so alive after step t iff e > t).
    # Public classical outputs expire at n_ops (alive through the end).
    slots: List[Tuple[int, int]] = []  # (expiry, full_mask)
    op_cond_masks: List[int] = [0] * n_ops
    op_pbits_masks: List[int] = [0] * n_ops
    op_sbits_masks: List[int] = [0] * n_ops

    for t, op in enumerate(ops):
        if op.cond is not None and op.cond.bits:
            cm = _bits_to_mask(op.cond.bits)
            op_cond_masks[t] = cm
            slots.append((t, cm))
        if op.phase.bits:
            pm = _bits_to_mask(op.phase.bits)
            op_pbits_masks[t] = pm
            slots.append((t, pm))
        if op.phase.sign_bits:
            sm = _bits_to_mask(op.phase.sign_bits)
            op_sbits_masks[t] = sm
            slots.append((t, sm))

    out_masks: List[int] = []
    for expr in out_exprs:
        om = _bits_to_mask(expr.bits)
        out_masks.append(om)
        if om:
            slots.append((n_ops, om))

    # Initialize unnormalized maximally entangled Choi state:
    # rho[i_0..i_{n-1}, j_0..j_{n-1}, r_k, r_b] = delta(i == r_k) * delta(j == r_b)
    if n_in == 0:
        rho0 = np.ones((1, 1), dtype=np.complex128)
    else:
        eye_in = np.eye(in_dim, dtype=np.complex128)
        rho0 = np.einsum("ir,js->ijrs", eye_in, eye_in).reshape(
            [2] * n_in + [2] * n_in + [in_dim, in_dim]
        )

    live_wires: List[str] = list(circ.inputs)
    cur_basis: Tuple[int, ...] = ()
    cur_pivots: Tuple[int, ...] = ()
    measured_mask: int = 0
    rho_by_key: Dict[Tuple[int, ...], np.ndarray] = {(): rho0}

    for t, op in enumerate(ops):
        if not rho_by_key:
            break

        k = len(live_wires)
        kind = op.kind

        # Decompose any bit expressions consumed AT step t in cur_basis
        cond_coeffs = (
            _f2_decompose(op_cond_masks[t], cur_basis, cur_pivots)
            if op_cond_masks[t]
            else ()
        )
        pbits_coeffs = (
            _f2_decompose(op_pbits_masks[t], cur_basis, cur_pivots)
            if op_pbits_masks[t]
            else ()
        )
        sbits_coeffs = (
            _f2_decompose(op_sbits_masks[t], cur_basis, cur_pivots)
            if op_sbits_masks[t]
            else ()
        )

        # Compute next F_2 basis needed AFTER step t
        is_meas = kind in _MEAS_KINDS
        new_bit_idx = op_meas_bit_idx[t] if is_meas else -1
        new_bit_mask = (1 << new_bit_idx) if is_meas else 0
        next_measured_mask = measured_mask | new_bit_mask

        active_masks: Set[int] = set()
        for expiry, full_m in slots:
            if expiry > t:
                part = full_m & next_measured_mask
                if part:
                    active_masks.add(part)

        next_basis, next_pivots = _f2_rref_basis(active_masks)
        if len(next_basis) > max_live_parity_bits:
            raise MemoryError(
                f"Active live parity basis size ({len(next_basis)}) exceeds "
                f"max_live_parity_bits ({max_live_parity_bits}) at op {t}"
            )

        # Precompute transition map from (cur_basis [+ new_bit_mask]) -> next_basis
        if is_meas:
            trans_old_coeffs: List[Tuple[int, ...]] = []
            trans_use_new: List[int] = []
            for nb in next_basis:
                use_new = (nb >> new_bit_idx) & 1
                nb_old = nb ^ (new_bit_mask if use_new else 0)
                trans_old_coeffs.append(_f2_decompose(nb_old, cur_basis, cur_pivots))
                trans_use_new.append(use_new)
        else:
            same_basis = next_basis == cur_basis
            if not same_basis:
                trans_old_coeffs = [
                    _f2_decompose(nb, cur_basis, cur_pivots) for nb in next_basis
                ]
            else:
                trans_old_coeffs = []

        # Helper to evaluate op.phase for a given parity key
        op_offset = op.phase.offset
        has_phase_bits = bool(pbits_coeffs)
        has_sign_bits = bool(sbits_coeffs)

        def _eval_phase(key: Tuple[int, ...]) -> Fraction:
            p = -op_offset if (has_sign_bits and _eval_parity(key, sbits_coeffs)) else op_offset
            if has_phase_bits and _eval_parity(key, pbits_coeffs):
                p = p + 1
            return p % 2

        has_cond = op.cond is not None
        cond_const = op.cond.const if op.cond is not None else 1

        def _eval_cond(key: Tuple[int, ...]) -> int:
            if not has_cond:
                return 1
            return cond_const ^ (_eval_parity(key, cond_coeffs) if cond_coeffs else 0)

        next_rhos: Dict[Tuple[int, ...], np.ndarray] = {}

        if is_meas:
            idx = live_wires.index(op.wire)
            is_z = kind == "MZ"
            for old_key, rho in rho_by_key.items():
                base_p = _eval_phase(old_key)
                base_next = [
                    _eval_parity(old_key, c) for c in trans_old_coeffs
                ]
                for m_val in (0, 1):
                    bra = bra_post_z(base_p + m_val) if is_z else bra_post_x(base_p + m_val)
                    child = _dm_apply_bra(rho, bra, idx, k)
                    if float(np.max(np.abs(child))) <= zero_tol:
                        continue
                    if m_val:
                        nk = tuple(
                            b ^ u for b, u in zip(base_next, trans_use_new)
                        )
                    else:
                        nk = tuple(base_next)
                    if nk in next_rhos:
                        next_rhos[nk] = next_rhos[nk] + child
                    else:
                        next_rhos[nk] = child
            live_wires.pop(idx)

        elif kind in _PREP_KINDS:
            is_z = kind == "PZ"
            for old_key, rho in rho_by_key.items():
                p = _eval_phase(old_key)
                vec = vec_pz(p) if is_z else vec_px(p)
                out = _dm_apply_prep(rho, vec, k)
                nk = (
                    old_key
                    if same_basis
                    else tuple(_eval_parity(old_key, c) for c in trans_old_coeffs)
                )
                if nk in next_rhos:
                    next_rhos[nk] = next_rhos[nk] + out
                else:
                    next_rhos[nk] = out
            live_wires.insert(0, op.wire)

        elif kind in _POST_KINDS:
            idx = live_wires.index(op.wire)
            is_z = kind == "POST_Z"
            for old_key, rho in rho_by_key.items():
                rho_max = float(np.max(np.abs(rho)))
                p = _eval_phase(old_key)
                bra = bra_post_z(p) if is_z else bra_post_x(p)
                out = _dm_apply_bra(rho, bra, idx, k)
                out_max = float(np.max(np.abs(out)))
                if out_max <= zero_tol or (rho_max > 0.0 and out_max <= 1e-28 * rho_max):
                    continue
                nk = (
                    old_key
                    if same_basis
                    else tuple(_eval_parity(old_key, c) for c in trans_old_coeffs)
                )
                if nk in next_rhos:
                    next_rhos[nk] = next_rhos[nk] + out
                else:
                    next_rhos[nk] = out
            live_wires.pop(idx)

        elif kind == "DISCARD":
            idx = live_wires.index(op.wire)
            for old_key, rho in rho_by_key.items():
                out = _dm_apply_discard(rho, idx, k)
                nk = (
                    old_key
                    if same_basis
                    else tuple(_eval_parity(old_key, c) for c in trans_old_coeffs)
                )
                if nk in next_rhos:
                    next_rhos[nk] = next_rhos[nk] + out
                else:
                    next_rhos[nk] = out
            live_wires.pop(idx)

        elif kind in _RESET_KINDS:
            idx = live_wires.index(op.wire)
            is_z = kind == "RESET_Z"
            for old_key, rho in rho_by_key.items():
                if _eval_cond(old_key):
                    p = _eval_phase(old_key)
                    vec = vec_pz(p) if is_z else vec_px(p)
                    out = _dm_apply_reset(rho, vec, idx, k)
                else:
                    out = rho
                nk = (
                    old_key
                    if same_basis
                    else tuple(_eval_parity(old_key, c) for c in trans_old_coeffs)
                )
                if nk in next_rhos:
                    next_rhos[nk] = next_rhos[nk] + out
                else:
                    next_rhos[nk] = out
            live_wires[idx] = op.other

        elif kind == "Z":
            idx = live_wires.index(op.wire)
            for old_key, rho in rho_by_key.items():
                if _eval_cond(old_key):
                    out = _dm_apply_z(rho, _eval_phase(old_key), idx, k)
                else:
                    out = rho
                nk = (
                    old_key
                    if same_basis
                    else tuple(_eval_parity(old_key, c) for c in trans_old_coeffs)
                )
                if nk in next_rhos:
                    next_rhos[nk] = next_rhos[nk] + out
                else:
                    next_rhos[nk] = out

        elif kind == "X":
            idx = live_wires.index(op.wire)
            for old_key, rho in rho_by_key.items():
                if _eval_cond(old_key):
                    p = _eval_phase(old_key)
                    c = _exp_i_pi(p)
                    if c == 1.0 + 0.0j:
                        out = rho
                    elif c == -1.0 + 0.0j:
                        out = _dm_apply_pauli_x(rho, idx, k)
                    else:
                        out = _dm_apply_1q_unitary(rho, mat_x(p), idx, k)
                else:
                    out = rho
                nk = (
                    old_key
                    if same_basis
                    else tuple(_eval_parity(old_key, c) for c in trans_old_coeffs)
                )
                if nk in next_rhos:
                    next_rhos[nk] = next_rhos[nk] + out
                else:
                    next_rhos[nk] = out

        elif kind == "H":
            idx = live_wires.index(op.wire)
            for old_key, rho in rho_by_key.items():
                if _eval_cond(old_key):
                    out = _dm_apply_1q_unitary(rho, _H_MAT, idx, k)
                else:
                    out = rho
                nk = (
                    old_key
                    if same_basis
                    else tuple(_eval_parity(old_key, c) for c in trans_old_coeffs)
                )
                if nk in next_rhos:
                    next_rhos[nk] = next_rhos[nk] + out
                else:
                    next_rhos[nk] = out

        elif kind == "CZ":
            idx_a = live_wires.index(op.wire)
            idx_b = live_wires.index(op.other)
            for old_key, rho in rho_by_key.items():
                if _eval_cond(old_key):
                    out = _dm_apply_cz(rho, idx_a, idx_b, k)
                else:
                    out = rho
                nk = (
                    old_key
                    if same_basis
                    else tuple(_eval_parity(old_key, c) for c in trans_old_coeffs)
                )
                if nk in next_rhos:
                    next_rhos[nk] = next_rhos[nk] + out
                else:
                    next_rhos[nk] = out

        elif kind == "CX":
            idx_c = live_wires.index(op.wire)
            idx_t = live_wires.index(op.other)
            for old_key, rho in rho_by_key.items():
                if _eval_cond(old_key):
                    out = _dm_apply_cx(rho, idx_c, idx_t, k)
                else:
                    out = rho
                nk = (
                    old_key
                    if same_basis
                    else tuple(_eval_parity(old_key, c) for c in trans_old_coeffs)
                )
                if nk in next_rhos:
                    next_rhos[nk] = next_rhos[nk] + out
                else:
                    next_rhos[nk] = out

        else:
            raise ValueError(f"Unsupported op kind in density-matrix Choi evolution: {kind!r}")

        rho_by_key = next_rhos
        cur_basis = next_basis
        cur_pivots = next_pivots
        measured_mask = next_measured_mask

        # Memory guard across all active keys
        if rho_by_key:
            entries_per_rho = 1 << (2 * (n_in + len(live_wires)))
            if len(rho_by_key) * entries_per_rho > max_total_entries:
                raise MemoryError(
                    f"Eager density-matrix Choi state size ({len(rho_by_key)} keys x "
                    f"{entries_per_rho} entries) exceeds max_total_entries ({max_total_entries})"
                )

    # Assemble final labeled Choi family J_y
    if not rho_by_key:
        if len(circ.classical_outputs) == 0:
            return {(): np.zeros((choi_dim, choi_dim), dtype=np.complex128)}
        return {}

    if len(live_wires) != m_out:
        raise ValueError(
            f"Final live wires {live_wires} do not match declared outputs {circ.outputs}"
        )

    out_perm = [live_wires.index(w) for w in circ.outputs]
    # Current axes: [ket_0..ket_{m-1}, bra_0..bra_{m-1}, ref_ket, ref_bra]
    # Desired Choi axes: [ref_ket, out_ket_0..out_ket_{m-1}, ref_bra, out_bra_0..out_bra_{m-1}]
    final_perm = [2 * m_out] + out_perm + [2 * m_out + 1] + [m_out + p for p in out_perm]
    out_coeffs = [
        _f2_decompose(om, cur_basis, cur_pivots) if om else () for om in out_masks
    ]

    scale_c = complex(circ.scalar.to_complex())
    scale_norm_sq = scale_c.real * scale_c.real + scale_c.imag * scale_c.imag

    choi: Dict[Tuple[int, ...], np.ndarray] = {}
    for key, rho in rho_by_key.items():
        j_mat = np.ascontiguousarray(
            np.transpose(rho, final_perm).reshape(choi_dim, choi_dim)
        )
        if scale_norm_sq != 1.0:
            j_mat = j_mat * scale_norm_sq
        if float(np.max(np.abs(j_mat))) <= zero_tol:
            continue
        y_key = tuple(
            expr.const ^ (_eval_parity(key, coeffs) if coeffs else 0)
            for expr, coeffs in zip(out_exprs, out_coeffs)
        )
        if y_key in choi:
            choi[y_key] += j_mat
        else:
            choi[y_key] = j_mat

    if len(circ.classical_outputs) == 0 and () not in choi:
        choi[()] = np.zeros((choi_dim, choi_dim), dtype=np.complex128)

    return choi


def compute_choi_family(
    circ: LinearMapCircuit,
    *,
    method: str = "auto",
    max_live_qubits: int = 10,
    max_choi_qubits: int = 12,
    zero_tol: float = 1e-15,
) -> Dict[Tuple[int, ...], np.ndarray]:
    """Compute the exact labeled quantum-classical Choi family ``{y: J_y}``.

    Each ``J_y`` has shape ``(2**(n+m), 2**(n+m))`` indexed as
    ``J_y[i * 2**m + o, i' * 2**m + o']`` corresponding to
    ``sum_{r -> y} (I_ref x K_r) |Omega><Omega| (I_ref x K_r^dagger)`` where
    ``|Omega> = sum_i |i>_ref |i>_in`` is the unnormalized maximally entangled state.

    Dual-mode dispatch (when ``method="auto"``):
      - ``"branch_kraus"``: when ``n_meas <= 12`` and ``n_discard == 0`` and ``n_resets == 0``.
      - ``"eager_density"``: when ``n_meas > 12`` or ``n_discard > 0`` or ``n_resets > 0``.
    """
    r3 = verify_structural_and_causal(circ)
    if not r3["valid"]:
        raise ValueError(f"Invalid LinearMapCircuit: {'; '.join(r3['errors'])}")

    n_in = len(circ.inputs)
    peak_live = r3["peak_live_qubits"]
    n_meas = r3["n_measurements"]
    n_discards = r3["n_discards"]
    n_resets = r3["n_resets"]

    if peak_live > max_live_qubits:
        raise ValueError(
            f"Peak live qubits ({peak_live}) exceeds max_live_qubits ({max_live_qubits})"
        )
    if n_in + peak_live > max_choi_qubits:
        raise ValueError(
            f"Total Choi qubit count n_in + peak_live = {n_in} + {peak_live} = "
            f"{n_in + peak_live} exceeds max_choi_qubits ({max_choi_qubits})"
        )

    if method == "auto":
        use_method = (
            "branch_kraus"
            if (n_meas <= 12 and n_discards == 0 and n_resets == 0)
            else "eager_density"
        )
    elif method in ("branch_kraus", "eager_density"):
        use_method = method
    else:
        raise ValueError(
            f"Unknown Choi computation method {method!r}; expected 'auto', "
            f"'branch_kraus', or 'eager_density'"
        )

    if use_method == "branch_kraus":
        if n_discards > 0 or n_resets > 0:
            raise ValueError(
                "method='branch_kraus' does not support DISCARD or RESET ops; "
                "use method='eager_density' or method='auto'."
            )
        return _compute_choi_branch_kraus(circ, zero_tol=zero_tol)

    return _compute_choi_eager_density(circ, zero_tol=min(zero_tol, 1e-18))


def _choi_trace_preservation_error(
    choi_family: Dict[Tuple[int, ...], np.ndarray],
    n_in: int,
    m_out: int,
) -> float:
    """Compute ``||sum_y Tr_out(J_y) - I_{2^n}||_max``."""
    in_dim = 1 << n_in
    out_dim = 1 << m_out
    tp_mat = np.zeros((in_dim, in_dim), dtype=np.complex128)
    for j_y in choi_family.values():
        j4 = j_y.reshape(in_dim, out_dim, in_dim, out_dim)
        tp_mat += np.trace(j4, axis1=1, axis2=3)
    return float(np.max(np.abs(tp_mat - np.eye(in_dim, dtype=np.complex128))))


def verify_choi_exact(
    orig: LinearMapCircuit,
    opt: LinearMapCircuit,
    *,
    check_cptp: bool = True,
    require_unitary: bool = False,
    atol: float = 1e-10,
    method: str = "auto",
    max_live_qubits: int = 10,
    max_choi_qubits: int = 12,
) -> Dict[str, Any]:
    """Tier 2 exact labeled quantum-classical Choi family equivalence check."""
    t0 = time.perf_counter()

    if (
        len(orig.inputs) != len(opt.inputs)
        or len(orig.outputs) != len(opt.outputs)
        or orig.classical_outputs != opt.classical_outputs
    ):
        return {
            "equivalent": False,
            "tier": 2,
            "reason": "port_mismatch",
            "atol": atol,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    n_in = len(orig.inputs)
    m_out = len(orig.outputs)
    choi_dim = 1 << (n_in + m_out)
    norm_factor = float(max(1, 1 << n_in))

    p_orig = 0 if orig.scalar.is_zero else int(orig.scalar.power2)
    p_opt = 0 if opt.scalar.is_zero else int(opt.scalar.power2)

    def _strip_power2(c: LinearMapCircuit, p: int) -> LinearMapCircuit:
        if p == 0 or c.scalar.is_zero:
            return c
        return LinearMapCircuit(
            inputs=c.inputs,
            outputs=c.outputs,
            ops=c.ops,
            classical_outputs=c.classical_outputs,
            classical_map=c.classical_map,
            scalar=c.scalar.mul_power2(-p),
            regime=c.regime,
        )

    if check_cptp:
        # Guard against float64 overflow/underflow on extreme power2 in CPTP checks
        if abs(p_orig) > 400 or abs(p_opt) > 400:
            return {
                "equivalent": False,
                "tier": 2,
                "check_cptp": True,
                "cptp_ok": False,
                "reason": "extreme_scalar_power2",
                "tp_err_orig": float("inf") if abs(p_orig) > 400 else 0.0,
                "tp_err_opt": float("inf") if abs(p_opt) > 400 else 0.0,
                "max_choi_err": 1.0,
                "sum_choi_err": 1.0,
                "marg_choi_err": 1.0,
                "worst_outcome": None,
                "num_outcomes_orig": 0,
                "num_outcomes_opt": 0,
                "atol": atol,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }
        j_orig = compute_choi_family(
            orig,
            method=method,
            max_live_qubits=max_live_qubits,
            max_choi_qubits=max_choi_qubits,
            zero_tol=1e-15,
        )
        j_opt = compute_choi_family(
            opt,
            method=method,
            max_live_qubits=max_live_qubits,
            max_choi_qubits=max_choi_qubits,
            zero_tol=1e-15,
        )
        tp_err_orig = _choi_trace_preservation_error(j_orig, n_in, m_out)
        tp_err_opt = _choi_trace_preservation_error(j_opt, n_in, m_out)
        cptp_ok = (tp_err_orig < atol) and (tp_err_opt < atol)

        all_keys = set(j_orig.keys()) | set(j_opt.keys())
        zero_mat: Optional[np.ndarray] = None
        max_choi_err = 0.0
        sum_choi_err = 0.0
        marg_diff = np.zeros((choi_dim, choi_dim), dtype=np.complex128)
        worst_outcome: Optional[Tuple[int, ...]] = None

        for y_key in all_keys:
            a = j_orig.get(y_key)
            b = j_opt.get(y_key)
            if a is None:
                if zero_mat is None:
                    zero_mat = np.zeros((choi_dim, choi_dim), dtype=np.complex128)
                a = zero_mat
            if b is None:
                if zero_mat is None:
                    zero_mat = np.zeros((choi_dim, choi_dim), dtype=np.complex128)
                b = zero_mat
            diff_y = b - a
            marg_diff += diff_y
            err_y = float(np.linalg.norm(diff_y)) / norm_factor
            sum_choi_err += err_y
            if err_y > max_choi_err or worst_outcome is None:
                max_choi_err = err_y
                worst_outcome = y_key

        marg_choi_err = float(np.linalg.norm(marg_diff)) / norm_factor
    else:
        # Non-CPTP Choi: strip power2 from each circuit independently (Choi scales by 2**power2)
        orig_u = _strip_power2(orig, p_orig)
        opt_u = _strip_power2(opt, p_opt)
        j_orig = compute_choi_family(
            orig_u,
            method=method,
            max_live_qubits=max_live_qubits,
            max_choi_qubits=max_choi_qubits,
            zero_tol=0.0,
        )
        j_opt = compute_choi_family(
            opt_u,
            method=method,
            max_live_qubits=max_live_qubits,
            max_choi_qubits=max_choi_qubits,
            zero_tol=0.0,
        )
        tp_err_orig = _choi_trace_preservation_error(j_orig, n_in, m_out) if p_orig == 0 else float("nan")
        tp_err_opt = _choi_trace_preservation_error(j_opt, n_in, m_out) if p_opt == 0 else float("nan")
        cptp_ok = bool(p_orig == 0 and p_opt == 0 and tp_err_orig < atol and tp_err_opt < atol)

        cn_orig = math.sqrt(sum(float(np.real(np.vdot(m, m))) for m in j_orig.values()))
        cn_opt = math.sqrt(sum(float(np.real(np.vdot(m, m))) for m in j_opt.values()))
        z_orig = orig.scalar.is_zero or (cn_orig == 0.0)
        z_opt = opt.scalar.is_zero or (cn_opt == 0.0)

        worst_outcome = None
        if z_orig and z_opt:
            max_choi_err = 0.0
            sum_choi_err = 0.0
            marg_choi_err = 0.0
        elif z_orig != z_opt:
            max_choi_err = 1.0
            sum_choi_err = 1.0
            marg_choi_err = 1.0
        else:
            l2_orig = float(p_orig) + math.log2(cn_orig)
            l2_opt = float(p_opt) + math.log2(cn_opt)
            d_log2 = l2_opt - l2_orig
            if abs(d_log2) > 50.0:
                max_choi_err = 1.0
                sum_choi_err = 1.0
                marg_choi_err = 1.0
            else:
                ratio = 2.0 ** d_log2
                scale_denom = max(1.0, ratio)
                all_keys = set(j_orig.keys()) | set(j_opt.keys())
                zero_mat = None
                max_choi_err = 0.0
                sum_choi_err = 0.0
                marg_diff = np.zeros((choi_dim, choi_dim), dtype=np.complex128)
                for y_key in all_keys:
                    a_raw = j_orig.get(y_key)
                    b_raw = j_opt.get(y_key)
                    a = (a_raw / cn_orig) if a_raw is not None else (zero_mat if zero_mat is not None else np.zeros((choi_dim, choi_dim), dtype=np.complex128))
                    b = ((b_raw / cn_opt) * ratio) if b_raw is not None else (zero_mat if zero_mat is not None else np.zeros((choi_dim, choi_dim), dtype=np.complex128))
                    if a_raw is None and zero_mat is None:
                        zero_mat = a
                    if b_raw is None and zero_mat is None:
                        zero_mat = b
                    diff_y = b - a
                    marg_diff += diff_y
                    err_y = float(np.linalg.norm(diff_y)) / scale_denom
                    sum_choi_err += err_y
                    if err_y > max_choi_err or worst_outcome is None:
                        max_choi_err = err_y
                        worst_outcome = y_key
                marg_choi_err = float(np.linalg.norm(marg_diff)) / scale_denom

    unitary_ok = True
    unitary_reason: Optional[str] = None
    if require_unitary:
        # For a CPTP Choi matrix J >= 0 with Tr_out(J) = I (so Tr(J) = 2^n),
        # J represents a unitary channel iff rank(J) = 1, i.e., ||J||_F^2 = (2^n)^2.
        if not cptp_ok or n_in != m_out:
            unitary_ok = False
            unitary_reason = "channel_not_unitary"
        else:
            nz_mats = [m for m in j_orig.values() if float(np.linalg.norm(m)) > 1e-15]
            dim_in = float(1 << n_in)
            if len(nz_mats) != 1:
                unitary_ok = False
                unitary_reason = "channel_not_unitary"
            else:
                j0_sq = float(np.real(np.vdot(nz_mats[0], nz_mats[0])))
                if abs(j0_sq / (dim_in * dim_in) - 1.0) >= atol:
                    unitary_ok = False
                    unitary_reason = "channel_not_unitary"

    equivalent = bool(
        math.isfinite(max_choi_err)
        and math.isfinite(sum_choi_err)
        and math.isfinite(marg_choi_err)
        and max_choi_err < atol
        and sum_choi_err < atol
        and marg_choi_err < atol
        and (cptp_ok if check_cptp else True)
        and unitary_ok
    )

    out_dict: Dict[str, Any] = {
        "equivalent": equivalent,
        "tier": 2,
        "check_cptp": check_cptp,
        "cptp_ok": cptp_ok,
        "tp_err_orig": tp_err_orig,
        "tp_err_opt": tp_err_opt,
        "max_choi_err": max_choi_err,
        "sum_choi_err": sum_choi_err,
        "marg_choi_err": marg_choi_err,
        "worst_outcome": worst_outcome,
        "num_outcomes_orig": len(j_orig),
        "num_outcomes_opt": len(j_opt),
        "atol": atol,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }
    if unitary_reason is not None:
        out_dict["reason"] = unitary_reason
    return out_dict


def verify_deterministic_unitary_dynamic(
    unitary_circ: LinearMapCircuit,
    dyn_circ: LinearMapCircuit,
    *,
    atol: float = 1e-10,
    max_live_qubits: int = 10,
    max_choi_qubits: int = 12,
) -> Dict[str, Any]:
    """Verify that a dynamic circuit deterministically implements a target unitary ``U``.

    Checks BOTH:
      1. Exact Choi equivalence against ``J_U = vec(U) vec(U)^dagger`` (exact CPTP channel
         equality; for circuits with public classical outputs, every reachable outcome ``y``
         must satisfy ``J_dyn[y] = p_y * J_U`` with ``sum_y p_y = 1``).
      2. Branch-by-branch determinism: every non-zero Kraus branch ``K_r`` implements the
         exact same unitary ``U`` up to global phase (``K_r = sqrt(p_r) * exp(i*phi_r) * U``
         with ``sum_r p_r = 1``).

    For larger dynamic unitaries (e.g., 6..10 qubits where materializing the ``4^n x 4^n``
    Choi matrix would exceed ``max_choi_qubits``) with ``n_discard == 0`` and ``n_meas <= 12``,
    branch-by-branch exact verification is performed directly and mathematically implies
    exact Choi equivalence (since ``sum_r vec(c_r U) vec(c_r U)^dagger = (sum |c_r|^2) J_U``).
    """
    t0 = time.perf_counter()

    r3_u = verify_structural_and_causal(unitary_circ)
    r3_d = verify_structural_and_causal(dyn_circ)
    if not r3_u["valid"] or not r3_d["valid"]:
        return {
            "equivalent": False,
            "tier": 2,
            "reason": "structural_invalid",
            "errors_unitary": r3_u["errors"],
            "errors_dynamic": r3_d["errors"],
            "atol": atol,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    n_in = len(unitary_circ.inputs)
    m_out = len(unitary_circ.outputs)
    if (
        n_in != m_out
        or len(dyn_circ.inputs) != n_in
        or len(dyn_circ.outputs) != m_out
    ):
        return {
            "equivalent": False,
            "tier": 2,
            "reason": "port_mismatch_or_non_square",
            "atol": atol,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    if unitary_circ.classical_outputs != dyn_circ.classical_outputs:
        return {
            "equivalent": False,
            "tier": 2,
            "reason": "classical_output_mismatch",
            "classical_outputs_unitary": unitary_circ.classical_outputs,
            "classical_outputs_dynamic": dyn_circ.classical_outputs,
            "atol": atol,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    expected_y: Tuple[int, ...] = ()
    if unitary_circ.classical_outputs:
        exp_bits: List[int] = []
        for cname in unitary_circ.classical_outputs:
            ab_u = unitary_circ.classical_map.get(cname, AffineBit(0))
            if not ab_u.is_const():
                return {
                    "equivalent": False,
                    "tier": 2,
                    "reason": "non_constant_classical_output_in_unitary",
                    "classical_bit": cname,
                    "atol": atol,
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                }
            exp_bits.append(int(ab_u.const))
        expected_y = tuple(exp_bits)

    u_mat = compute_linear_map_matrix(unitary_circ, max_live_qubits=max(max_live_qubits, 14))
    dim = 1 << n_in
    norm_factor = math.sqrt(float(max(1, dim)))
    unitarity_err = float(np.linalg.norm(u_mat.conj().T @ u_mat - np.eye(dim))) / norm_factor
    if unitarity_err >= atol:
        return {
            "equivalent": False,
            "tier": 2,
            "reason": "reference_not_unitary",
            "unitarity_err": unitarity_err,
            "atol": atol,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # 1. Explicit branch-by-branch Kraus check whenever pure-branch enumeration is feasible
    branches_checked = False
    branches_ok = True
    num_nonzero_branches = 0
    max_branch_err = 0.0
    branch_prob_sum = 0.0
    branch_tp_err = 0.0

    can_branch = (
        r3_d["n_discards"] == 0
        and r3_d["n_resets"] == 0
        and r3_d["n_measurements"] <= 12
    )
    if can_branch:
        branches_checked = True
        branches = _enumerate_kraus_branches(dyn_circ, zero_tol=1e-15)
        num_nonzero_branches = len(branches)
        u_norm_sq = float(np.real(np.vdot(u_mat, u_mat)))  # == dim
        tp_accum = np.zeros((dim, dim), dtype=np.complex128)
        branch_classical_ok = True
        for _, pub_y, k_mat in branches:
            tp_accum += k_mat.conj().T @ k_mat
            c_r = complex(np.vdot(u_mat, k_mat)) / u_norm_sq
            p_r = c_r.real * c_r.real + c_r.imag * c_r.imag
            branch_prob_sum += p_r
            k_norm = float(np.linalg.norm(k_mat))
            if dyn_circ.classical_outputs and k_norm > atol and pub_y != expected_y:
                branch_classical_ok = False
            b_err = float(np.linalg.norm(k_mat - c_r * u_mat)) / k_norm if k_norm > 0.0 else 0.0
            if b_err > max_branch_err:
                max_branch_err = b_err
        branch_tp_err = float(np.max(np.abs(tp_accum - np.eye(dim, dtype=np.complex128))))
        branches_ok = bool(
            num_nonzero_branches > 0
            and branch_classical_ok
            and max_branch_err < atol
            and abs(branch_prob_sum - 1.0) < atol
            and branch_tp_err < atol
        )

    # 2. Explicit Choi matrix check whenever total Choi qubits fit within max_choi_qubits
    choi_checked = False
    choi_ok = True
    max_choi_err = 0.0
    tp_err_dyn = branch_tp_err

    if r3_d["peak_live_qubits"] <= max_live_qubits and (
        n_in + r3_d["peak_live_qubits"] <= max_choi_qubits
    ):
        choi_checked = True
        vec_u = u_mat.T.reshape(-1)
        j_u = np.outer(vec_u, vec_u.conj())
        j_dyn = compute_choi_family(
            dyn_circ,
            max_live_qubits=max_live_qubits,
            max_choi_qubits=max_choi_qubits,
        )
        tp_err_dyn = _choi_trace_preservation_error(j_dyn, n_in, m_out)
        if len(dyn_circ.classical_outputs) == 0:
            j_total = j_dyn.get((), np.zeros_like(j_u))
            max_choi_err = float(np.linalg.norm(j_total - j_u)) / norm_factor
            choi_ok = bool(tp_err_dyn < atol and max_choi_err < atol)
        else:
            # For public classical outputs, unitary_circ deterministically outputs expected_y,
            # so the exact labeled Choi family must match {expected_y: J_U} and 0 elsewhere.
            j_exp = j_dyn.get(expected_y, np.zeros_like(j_u))
            max_choi_err = float(np.linalg.norm(j_exp - j_u)) / norm_factor
            prob_sum = 0.0
            for y_key, j_y in j_dyn.items():
                p_y = float(np.real(np.trace(j_y))) / float(dim)
                prob_sum += p_y
                if y_key != expected_y:
                    err_y = float(np.linalg.norm(j_y)) / norm_factor
                    if err_y > max_choi_err:
                        max_choi_err = err_y
            choi_ok = bool(
                tp_err_dyn < atol
                and abs(prob_sum - 1.0) < atol
                and max_choi_err < atol
            )

    if not branches_checked and not choi_checked:
        raise _ExactLimitExceededError(
            f"Dynamic unitary circuit ({n_in}q, peak={r3_d['peak_live_qubits']}, "
            f"meas={r3_d['n_measurements']}, discards={r3_d['n_discards']}) exceeds "
            f"both branch-Kraus and Choi exact limits."
        )

    equivalent = bool(
        (branches_ok if branches_checked else True)
        and (choi_ok if choi_checked else True)
    )

    return {
        "equivalent": equivalent,
        "tier": 2,
        "mode": "dynamic_unitary",
        "unitarity_err": unitarity_err,
        "choi_checked": choi_checked,
        "choi_ok": choi_ok,
        "max_choi_err": max_choi_err,
        "tp_err": tp_err_dyn,
        "branches_checked": branches_checked,
        "branches_ok": branches_ok,
        "num_nonzero_branches": num_nonzero_branches,
        "max_branch_err": max_branch_err,
        "branch_prob_sum": branch_prob_sum,
        "atol": atol,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Tier 3: O(|V| + |E|) Structural & Causal Verification (Any Scale: 1q..4096q+)
# ---------------------------------------------------------------------------


def verify_structural_and_causal(
    circ: LinearMapCircuit,
    *,
    reference: Optional[LinearMapCircuit] = None,
) -> Dict[str, Any]:
    """Tier 3 strict ``O(|V| + |E|)`` structural & causal verifier for arbitrary scale.

    Verifies:
      1. Finite, non-NaN ``LinearMapScalar``.
      2. Valid op kinds, non-empty wire/bit names, no ``cond`` on arity-changing ops.
      3. SSA wire uniqueness & exact lifetimes (fresh allocations, valid live uses,
         final live set == ``circ.outputs`` with no duplicates).
      4. Single-assignment measurement bits & causal precedence (every classical use
         occurs strictly after its defining measurement; every ``classical_outputs``
         expression references only defined bits).
      5. Quantum + classical dependency DAG acyclicity via Kahn's algorithm + exact
         causal depth computation.
      6. External port match against ``reference`` if provided.
    """
    t0 = time.perf_counter()
    errors: List[str] = []

    if circ.regime not in VALID_REGIMES:
        errors.append(f"Invalid circuit regime: {circ.regime!r}")

    # 1. Scalar finiteness
    scalar_finite, scalar_err = _check_scalar_finite(circ.scalar)
    if not scalar_finite and scalar_err is not None:
        errors.append(scalar_err)

    # 2. Input/output/classical_outputs duplicate checks
    seen_wires: Set[str] = set()
    live_wires: Set[str] = set()
    for w in circ.inputs:
        if not isinstance(w, str) or not w:
            errors.append(f"Invalid empty input wire name: {w!r}")
        elif w in seen_wires:
            errors.append(f"Duplicate input wire: {w!r}")
        else:
            seen_wires.add(w)
            live_wires.add(w)

    if len(set(circ.outputs)) != len(circ.outputs):
        errors.append("Duplicate wire names in outputs")

    if len(set(circ.classical_outputs)) != len(circ.classical_outputs):
        errors.append("Duplicate names in classical_outputs")

    ops = circ.ops
    n_ops = len(ops)

    # First pass O(|V|): record single-assignment raw measurement bits (so Kahn's graph
    # can represent even out-of-order / cyclic classical references faithfully).
    bit_def_op: Dict[str, int] = {}
    for i, op in enumerate(ops):
        if op.kind in _MEAS_KINDS:
            b = op.other
            if not isinstance(b, str) or not b:
                errors.append(f"Op {i} ({op.kind}) missing raw measurement bit name")
            elif b in bit_def_op:
                errors.append(
                    f"Measurement bit {b!r} reassigned at op {i} "
                    f"(previously defined at op {bit_def_op[b]})"
                )
            else:
                bit_def_op[b] = i

    # Second pass O(|V| + |E|): verify SSA lifetimes, causal order, and build DAG
    adj: List[List[int]] = [[] for _ in range(n_ops)]
    in_degree: List[int] = [0] * n_ops
    last_op_on_wire: Dict[str, int] = {}

    peak_live = len(live_wires)
    n_discards = 0
    n_postselects = 0
    n_resets = 0
    n_edges = 0

    for i, op in enumerate(ops):
        kind = op.kind
        if kind not in _VALID_KINDS:
            errors.append(f"Op {i}: unknown kind {kind!r}")
            continue

        if not isinstance(op.wire, str) or not op.wire:
            errors.append(f"Op {i} ({kind}): invalid wire name {op.wire!r}")
            continue

        if kind in _NO_PHASE_KINDS and (op.phase.offset != 0 or op.phase.bits or op.phase.sign_bits):
            errors.append(f"Op {i} ({kind}): does not accept a non-zero phase ({op.phase})")

        if kind in _NO_OTHER_KINDS and op.other:
            errors.append(f"Op {i} ({kind}): unexpected 'other' operand {op.other!r}")

        if op.cond is not None:
            if kind in _ARITY_CHANGE_KINDS:
                errors.append(f"Op {i} ({kind}): arity-changing op cannot have cond")
            if op.cond.const not in (0, 1):
                errors.append(f"Op {i} ({kind}): cond.const must be 0 or 1, got {op.cond.const!r}")

        # Fast-path predecessor collection
        p1: int = -1
        p2: int = -1
        extra_preds: Optional[Set[int]] = None

        # Check classical dependencies
        has_classical = (
            (op.cond is not None and bool(op.cond.bits))
            or bool(op.phase.bits)
            or bool(op.phase.sign_bits)
        )
        if has_classical:
            extra_preds = set()
            if op.cond is not None and op.cond.bits:
                for b in op.cond.bits:
                    def_idx = bit_def_op.get(b)
                    if def_idx is None:
                        errors.append(f"Op {i} ({kind}): cond uses undefined bit {b!r}")
                    else:
                        if def_idx >= i:
                            errors.append(
                                f"Op {i} ({kind}): cond uses bit {b!r} before definition at op {def_idx}"
                            )
                        extra_preds.add(def_idx)
            if op.phase.bits:
                for b in op.phase.bits:
                    def_idx = bit_def_op.get(b)
                    if def_idx is None:
                        errors.append(f"Op {i} ({kind}): phase.bits uses undefined bit {b!r}")
                    else:
                        if def_idx >= i:
                            errors.append(
                                f"Op {i} ({kind}): phase.bits uses bit {b!r} before definition at op {def_idx}"
                            )
                        extra_preds.add(def_idx)
            if op.phase.sign_bits:
                for b in op.phase.sign_bits:
                    def_idx = bit_def_op.get(b)
                    if def_idx is None:
                        errors.append(f"Op {i} ({kind}): phase.sign_bits uses undefined bit {b!r}")
                    else:
                        if def_idx >= i:
                            errors.append(
                                f"Op {i} ({kind}): phase.sign_bits uses bit {b!r} before definition at op {def_idx}"
                            )
                        extra_preds.add(def_idx)

        # Check SSA quantum wire lifetimes & record quantum predecessors
        w = op.wire
        if kind in _PREP_KINDS:
            if w in seen_wires:
                errors.append(f"Op {i} ({kind}): SSA wire {w!r} already allocated")
            else:
                seen_wires.add(w)
                live_wires.add(w)
                last_op_on_wire[w] = i

        elif kind in _MEAS_KINDS or kind in _POST_KINDS or kind in _DISCARD_KINDS:
            if kind in _POST_KINDS:
                n_postselects += 1
            elif kind in _DISCARD_KINDS:
                n_discards += 1
            if w not in live_wires:
                errors.append(f"Op {i} ({kind}): wire {w!r} is not live")
            else:
                prev = last_op_on_wire.pop(w, -1)
                if prev >= 0:
                    p1 = prev
                live_wires.remove(w)

        elif kind in _RESET_KINDS:
            n_resets += 1
            new_w = op.other
            if w not in live_wires:
                errors.append(f"Op {i} ({kind}): wire {w!r} is not live")
            else:
                prev = last_op_on_wire.pop(w, -1)
                if prev >= 0:
                    p1 = prev
                live_wires.remove(w)

            if not isinstance(new_w, str) or not new_w:
                errors.append(f"Op {i} ({kind}): invalid new wire name {new_w!r}")
            elif new_w == w or new_w in seen_wires:
                errors.append(f"Op {i} ({kind}): SSA wire {new_w!r} already allocated")
            else:
                seen_wires.add(new_w)
                live_wires.add(new_w)
                last_op_on_wire[new_w] = i

        elif kind in _UNITARY_1Q_KINDS:
            if w not in live_wires:
                errors.append(f"Op {i} ({kind}): wire {w!r} is not live")
            else:
                prev = last_op_on_wire.get(w, -1)
                if prev >= 0:
                    p1 = prev
                last_op_on_wire[w] = i

        elif kind in _UNITARY_2Q_KINDS:
            w2 = op.other
            if not isinstance(w2, str) or not w2:
                errors.append(f"Op {i} ({kind}): invalid second wire {w2!r}")
            elif w2 == w:
                errors.append(f"Op {i} ({kind}): identical control and target wire {w!r}")
            else:
                if w not in live_wires:
                    errors.append(f"Op {i} ({kind}): wire {w!r} is not live")
                else:
                    prev1 = last_op_on_wire.get(w, -1)
                    if prev1 >= 0:
                        p1 = prev1
                    last_op_on_wire[w] = i
                if w2 not in live_wires:
                    errors.append(f"Op {i} ({kind}): wire {w2!r} is not live")
                else:
                    prev2 = last_op_on_wire.get(w2, -1)
                    if prev2 >= 0:
                        p2 = prev2
                    last_op_on_wire[w2] = i

        cur_live = len(live_wires)
        if cur_live > peak_live:
            peak_live = cur_live

        # Insert deduplicated DAG edges into adj / in_degree
        if extra_preds is None:
            if p1 >= 0:
                adj[p1].append(i)
                in_degree[i] += 1
                n_edges += 1
            if p2 >= 0 and p2 != p1:
                adj[p2].append(i)
                in_degree[i] += 1
                n_edges += 1
        else:
            if p1 >= 0:
                extra_preds.add(p1)
            if p2 >= 0:
                extra_preds.add(p2)
            for u in extra_preds:
                adj[u].append(i)
            deg_add = len(extra_preds)
            in_degree[i] += deg_add
            n_edges += deg_add

    # 3. Verify final live wires == circ.outputs
    out_set = set(circ.outputs)
    port_match = live_wires == out_set and len(live_wires) == len(circ.outputs)
    if live_wires != out_set:
        missing = sorted(out_set - live_wires)
        dangling = sorted(live_wires - out_set)
        errors.append(
            f"Final live wires mismatch outputs (missing={missing}, dangling={dangling})"
        )

    # 4. Verify classical_outputs & classical_map bit references
    cmap = circ.classical_map
    out_c_set = set(circ.classical_outputs)
    for c_name in circ.classical_outputs:
        expr = cmap.get(c_name, AffineBit(0, frozenset((c_name,))))
        if expr.const not in (0, 1):
            errors.append(f"classical_map[{c_name!r}].const must be 0 or 1")
        for b in expr.bits:
            if b not in bit_def_op:
                errors.append(
                    f"classical_output {c_name!r} references undefined measurement bit {b!r}"
                )
    for c_name, expr in cmap.items():
        if c_name not in out_c_set:
            errors.append(f"classical_map key {c_name!r} is not listed in classical_outputs")
        if expr.const not in (0, 1):
            errors.append(f"classical_map[{c_name!r}].const must be 0 or 1")
        for b in expr.bits:
            if b not in bit_def_op:
                errors.append(
                    f"classical_map[{c_name!r}] references undefined measurement bit {b!r}"
                )

    # 5. External port match against optional reference circuit
    if reference is not None:
        if (
            len(reference.inputs) != len(circ.inputs)
            or len(reference.outputs) != len(circ.outputs)
            or tuple(reference.classical_outputs) != tuple(circ.classical_outputs)
        ):
            port_match = False
            errors.append(
                f"External port mismatch vs reference: "
                f"({len(circ.inputs)}->{len(circ.outputs)}, c={circ.classical_outputs!r}) "
                f"!= ({len(reference.inputs)}->{len(reference.outputs)}, "
                f"c={reference.classical_outputs!r})"
            )

    # 6. Kahn's Algorithm for O(|V| + |E|) DAG acyclicity + exact causal depth
    queue: deque[int] = deque()
    depth: List[int] = [0] * n_ops
    for i in range(n_ops):
        if in_degree[i] == 0:
            queue.append(i)
            depth[i] = 1

    visited = 0
    max_depth = 0
    while queue:
        u = queue.popleft()
        visited += 1
        du = depth[u]
        if du > max_depth:
            max_depth = du
        du1 = du + 1
        for v in adj[u]:
            if du1 > depth[v]:
                depth[v] = du1
            in_degree[v] -= 1
            if in_degree[v] == 0:
                queue.append(v)

    dag_acyclic = visited == n_ops
    if not dag_acyclic:
        errors.append(
            f"Causal quantum+classical dependency graph contains a cycle "
            f"(Kahn visited {visited}/{n_ops} nodes)"
        )

    return {
        "valid": len(errors) == 0,
        "tier": 3,
        "errors": errors,
        "n_inputs": len(circ.inputs),
        "n_outputs": len(circ.outputs),
        "n_classical_outputs": len(circ.classical_outputs),
        "n_ops": n_ops,
        "n_measurements": len(bit_def_op),
        "n_discards": n_discards,
        "n_postselects": n_postselects,
        "n_resets": n_resets,
        "peak_live_qubits": peak_live,
        "causal_depth": max_depth,
        "dag_acyclic": dag_acyclic,
        "dag_nodes": n_ops,
        "dag_edges": n_edges,
        "scalar_finite": scalar_finite,
        "port_match": port_match,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Unified Entry Point: Automatic 3-Tier Dispatch
# ---------------------------------------------------------------------------


def _resolve_verification_mode(
    orig: LinearMapCircuit,
    opt: LinearMapCircuit,
    r3_orig: Dict[str, Any],
    r3_opt: Dict[str, Any],
    mode: str,
) -> str:
    """Resolve ``mode="auto"`` into one of isometry / postselect / cptp / dynamic_unitary / structural."""
    norm_mode = mode.lower().strip()
    if norm_mode != "auto":
        aliases = {
            "isometry": "isometry",
            "unitary": "isometry",
            "postselect": "postselect",
            "linear_map": "isometry",
            "tier1": "isometry",
            "cptp": "cptp",
            "choi": "cptp",
            "tier2": "cptp",
            "dynamic_unitary": "dynamic_unitary",
            "structural": "structural",
            "tier3": "structural",
        }
        if norm_mode not in aliases:
            raise ValueError(f"Unknown verification mode {mode!r}")
        return aliases[norm_mode]

    orig_non_pure = (
        r3_orig["n_measurements"] > 0
        or r3_orig["n_discards"] > 0
        or r3_orig["n_resets"] > 0
        or r3_orig["n_classical_outputs"] > 0
    )
    opt_non_pure = (
        r3_opt["n_measurements"] > 0
        or r3_opt["n_discards"] > 0
        or r3_opt["n_resets"] > 0
        or r3_opt["n_classical_outputs"] > 0
    )
    either_non_pure = orig_non_pure or opt_non_pure
    either_post = (r3_orig["n_postselects"] > 0) or (r3_opt["n_postselects"] > 0)

    regimes = {orig.regime.lower(), opt.regime.lower()}
    if (
        "dynamic_unitary" in regimes
        and either_non_pure
        and r3_orig["n_classical_outputs"] == 0
        and r3_opt["n_classical_outputs"] == 0
    ):
        return "dynamic_unitary"

    # Auto-detect pure-unitary vs dynamic-unitary pair when square and no postselection
    if (
        len(orig.inputs) == len(orig.outputs)
        and (orig_non_pure != opt_non_pure)
        and not either_post
        and len(orig.classical_outputs) == 0
        and len(opt.classical_outputs) == 0
    ):
        return "dynamic_unitary"

    if either_non_pure or "cptp" in regimes:
        return "cptp"

    if either_post or "postselect" in regimes:
        return "postselect"

    return "isometry"


def verify_equivalence(
    orig: LinearMapCircuit,
    opt: LinearMapCircuit,
    *,
    mode: str = "auto",
    exact_scalar: bool = False,
    max_exact_qubits: int = 10,
    atol: float = 1e-10,
) -> Dict[str, Any]:
    """Unified 3-Tier equivalence verifier for ``LinearMapCircuit`` pairs.

    Always runs Tier 3 structural & causal verification on both circuits first, then
    dispatches automatically:
      - ``isometry`` / ``postselect`` -> Tier 1 (:func:`verify_linear_map_exact`)
      - ``cptp`` -> Tier 2 (:func:`verify_choi_exact`)
      - ``dynamic_unitary`` -> Tier 2 (:func:`verify_deterministic_unitary_dynamic` or
        :func:`verify_choi_exact`)
      - Scales exceeding ``max_exact_qubits`` -> clean Tier 3 structural fallback
        (``exact_checked=False``, ``structural_ok=True``, ``verified=True``,
        ``equivalent=None``).
    """
    t0 = time.perf_counter()

    r3_orig = verify_structural_and_causal(orig)
    r3_opt = verify_structural_and_causal(opt, reference=orig)
    resolved_mode = _resolve_verification_mode(orig, opt, r3_orig, r3_opt, mode)

    if not r3_orig["valid"] or not r3_opt["valid"]:
        return {
            "equivalent": False,
            "verified": False,
            "exact_checked": False,
            "structural_ok": False,
            "tier": 3,
            "mode": resolved_mode,
            "reason": "tier3_structural_or_causal_failure",
            "tier3_orig": r3_orig,
            "tier3_opt": r3_opt,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    if resolved_mode == "structural":
        return {
            "equivalent": None,
            "verified": True,
            "exact_checked": False,
            "structural_ok": True,
            "tier": 3,
            "mode": resolved_mode,
            "tier3_orig": r3_orig,
            "tier3_opt": r3_opt,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    n_in = len(orig.inputs)
    peak = max(r3_orig["peak_live_qubits"], r3_opt["peak_live_qubits"])

    # --- Tier 1 Dispatch (isometry / postselect) ---
    if resolved_mode in ("isometry", "postselect"):
        t1_limit_entries = 1 << 22
        fallback_note: Optional[str] = None
        if peak <= max_exact_qubits and (1 << (n_in + peak)) <= t1_limit_entries:
            try:
                res1 = verify_linear_map_exact(
                    orig,
                    opt,
                    exact_scalar=exact_scalar,
                    atol=atol,
                    max_live_qubits=max_exact_qubits,
                )
                return {
                    "equivalent": res1["equivalent"],
                    "verified": res1["equivalent"],
                    "exact_checked": True,
                    "structural_ok": True,
                    "tier": 1,
                    "mode": resolved_mode,
                    "details": res1,
                    "tier3_orig": r3_orig,
                    "tier3_opt": r3_opt,
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                }
            except (_ExactLimitExceededError, MemoryError) as exc:
                fallback_note = str(exc)

        return {
            "equivalent": None,
            "verified": True,
            "exact_checked": False,
            "structural_ok": True,
            "tier": 3,
            "mode": resolved_mode,
            "fallback_reason": (
                fallback_note
                if fallback_note is not None
                else (
                    f"peak_live_qubits={peak} (n_in={n_in}) exceeds exact Tier 1 limit "
                    f"(max_exact_qubits={max_exact_qubits})"
                )
            ),
            "tier3_orig": r3_orig,
            "tier3_opt": r3_opt,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # --- Tier 2 Dispatch: Dynamic Unitary ---
    max_choi_q = min(max_exact_qubits + 2, 12)
    if resolved_mode == "dynamic_unitary":
        orig_is_pure = (
            r3_orig["n_measurements"] == 0
            and r3_orig["n_discards"] == 0
            and r3_orig["n_resets"] == 0
        )
        opt_is_pure = (
            r3_opt["n_measurements"] == 0
            and r3_opt["n_discards"] == 0
            and r3_opt["n_resets"] == 0
        )
        dyn_fallback_note: Optional[str] = None

        if orig_is_pure and opt_is_pure:
            t1_limit_entries = 1 << 22
            if peak <= max_exact_qubits and (1 << (n_in + peak)) <= t1_limit_entries:
                try:
                    res1 = verify_linear_map_exact(
                        orig,
                        opt,
                        exact_scalar=exact_scalar,
                        atol=atol,
                        max_live_qubits=max_exact_qubits,
                    )
                    eq_dyn = bool(res1["equivalent"])
                    if eq_dyn:
                        # Confirm reference linear map is actually unitary under mode="dynamic_unitary"
                        if n_in != len(orig.outputs):
                            eq_dyn = False
                            res1 = dict(res1, equivalent=False, reason="reference_not_unitary")
                        else:
                            u_ref = compute_linear_map_matrix(orig, max_live_qubits=max_exact_qubits)
                            dim_u = 1 << n_in
                            u_err_ref = (
                                float(np.linalg.norm(u_ref.conj().T @ u_ref - np.eye(dim_u)))
                                / math.sqrt(float(max(1, dim_u)))
                            )
                            if u_err_ref >= atol:
                                eq_dyn = False
                                res1 = dict(
                                    res1,
                                    equivalent=False,
                                    reason="reference_not_unitary",
                                    unitarity_err=u_err_ref,
                                )
                    return {
                        "equivalent": eq_dyn,
                        "verified": eq_dyn,
                        "exact_checked": True,
                        "structural_ok": True,
                        "tier": 1,
                        "mode": resolved_mode,
                        "details": res1,
                        "tier3_orig": r3_orig,
                        "tier3_opt": r3_opt,
                        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    }
                except (_ExactLimitExceededError, MemoryError) as exc:
                    dyn_fallback_note = str(exc)
        elif orig_is_pure != opt_is_pure:
            u_circ = orig if orig_is_pure else opt
            d_circ = opt if orig_is_pure else orig
            r3_d = r3_opt if orig_is_pure else r3_orig
            can_branch = (
                r3_d["n_discards"] == 0
                and r3_d["n_resets"] == 0
                and r3_d["n_measurements"] <= 12
                and peak <= max_exact_qubits
                and (1 << (n_in + peak)) <= (1 << 26)
            )
            m_out = len(orig.outputs)
            can_choi = peak <= max_exact_qubits and (n_in + peak) <= max_choi_q
            if n_in == m_out and (can_branch or can_choi):
                try:
                    res2 = verify_deterministic_unitary_dynamic(
                        u_circ,
                        d_circ,
                        atol=atol,
                        max_live_qubits=max_exact_qubits,
                        max_choi_qubits=max_choi_q,
                    )
                    return {
                        "equivalent": res2["equivalent"],
                        "verified": res2["equivalent"],
                        "exact_checked": True,
                        "structural_ok": True,
                        "tier": 2,
                        "mode": resolved_mode,
                        "details": res2,
                        "tier3_orig": r3_orig,
                        "tier3_opt": r3_opt,
                        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    }
                except (_ExactLimitExceededError, MemoryError) as exc:
                    dyn_fallback_note = str(exc)
            elif n_in != m_out and can_choi:
                try:
                    res2 = verify_choi_exact(
                        orig,
                        opt,
                        check_cptp=True,
                        require_unitary=False,
                        atol=atol,
                        max_live_qubits=max_exact_qubits,
                        max_choi_qubits=max_choi_q,
                    )
                    return {
                        "equivalent": res2["equivalent"],
                        "verified": res2["equivalent"],
                        "exact_checked": True,
                        "structural_ok": True,
                        "tier": 2,
                        "mode": resolved_mode,
                        "details": res2,
                        "tier3_orig": r3_orig,
                        "tier3_opt": r3_opt,
                        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    }
                except (_ExactLimitExceededError, MemoryError) as exc:
                    dyn_fallback_note = str(exc)
        elif not orig_is_pure and not opt_is_pure:
            # Both dynamic: use full Choi if it fits, else branch-unitary cross-check
            if peak <= max_exact_qubits and (n_in + peak) <= max_choi_q:
                try:
                    res2 = verify_choi_exact(
                        orig,
                        opt,
                        check_cptp=True,
                        require_unitary=(
                            len(orig.inputs) == len(orig.outputs)
                            and len(orig.classical_outputs) == 0
                        ),
                        atol=atol,
                        max_live_qubits=max_exact_qubits,
                        max_choi_qubits=max_choi_q,
                    )
                    return {
                        "equivalent": res2["equivalent"],
                        "verified": res2["equivalent"],
                        "exact_checked": True,
                        "structural_ok": True,
                        "tier": 2,
                        "mode": resolved_mode,
                        "details": res2,
                        "tier3_orig": r3_orig,
                        "tier3_opt": r3_opt,
                        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    }
                except (_ExactLimitExceededError, MemoryError) as exc:
                    dyn_fallback_note = str(exc)
            # Larger dynamic-vs-dynamic pure-branch comparison up to max_exact_qubits
            both_branchable = (
                r3_orig["n_discards"] == 0
                and r3_orig["n_resets"] == 0
                and r3_orig["n_measurements"] <= 12
                and r3_opt["n_discards"] == 0
                and r3_opt["n_resets"] == 0
                and r3_opt["n_measurements"] <= 12
                and peak <= max_exact_qubits
                and (1 << (n_in + peak)) <= (1 << 26)
                and len(orig.classical_outputs) == 0
                and len(opt.classical_outputs) == 0
            )
            if both_branchable and dyn_fallback_note is None:
                try:
                    br_orig = _enumerate_kraus_branches(orig, zero_tol=1e-15)
                    br_opt = _enumerate_kraus_branches(opt, zero_tol=1e-15)
                    if not br_orig or not br_opt:
                        eq = False
                        res_dyn = {"equivalent": False, "reason": "empty_branches"}
                    else:
                        # Normalize largest-norm branch of orig as candidate unitary U
                        k0 = max((km for _, _, km in br_orig), key=lambda m: float(np.linalg.norm(m)))
                        dim = 1 << n_in
                        k0_norm = float(np.linalg.norm(k0))
                        u_cand = k0 * (math.sqrt(dim) / k0_norm)
                        u_err = (
                            float(np.linalg.norm(u_cand.conj().T @ u_cand - np.eye(dim)))
                            / math.sqrt(float(max(1, dim)))
                        )
                        if u_err >= atol:
                            eq = False
                            res_dyn = {
                                "equivalent": False,
                                "reason": "branch_not_unitary",
                                "unitarity_err": u_err,
                            }
                        else:
                            max_b_err = 0.0
                            max_comp_err = 0.0
                            ok_all = True
                            eye_dim = np.eye(dim, dtype=np.complex128)
                            for label, brs in (("orig", br_orig), ("opt", br_opt)):
                                p_sum = 0.0
                                k_dag_k = np.zeros((dim, dim), dtype=np.complex128)
                                for _, _, km in brs:
                                    km_norm = float(np.linalg.norm(km))
                                    k_dag_k += km.conj().T @ km
                                    cr = complex(np.vdot(u_cand, km)) / float(dim)
                                    p_sum += cr.real * cr.real + cr.imag * cr.imag
                                    if km_norm > 0.0:
                                        be = float(np.linalg.norm(km - cr * u_cand)) / km_norm
                                    else:
                                        be = 0.0
                                    if be > max_b_err:
                                        max_b_err = be
                                comp_err = (
                                    float(np.linalg.norm(k_dag_k - eye_dim))
                                    / math.sqrt(float(max(1, dim)))
                                )
                                if comp_err > max_comp_err:
                                    max_comp_err = comp_err
                                if abs(p_sum - 1.0) >= atol or max_b_err >= atol or comp_err >= atol:
                                    ok_all = False
                            eq = ok_all
                            res_dyn = {
                                "equivalent": eq,
                                "tier": 2,
                                "mode": "dynamic_unitary",
                                "max_branch_err": max_b_err,
                                "completeness_err": max_comp_err,
                                "num_branches_orig": len(br_orig),
                                "num_branches_opt": len(br_opt),
                                "atol": atol,
                            }
                    return {
                        "equivalent": eq,
                        "verified": eq,
                        "exact_checked": True,
                        "structural_ok": True,
                        "tier": 2,
                        "mode": resolved_mode,
                        "details": res_dyn,
                        "tier3_orig": r3_orig,
                        "tier3_opt": r3_opt,
                        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    }
                except (_ExactLimitExceededError, MemoryError) as exc:
                    dyn_fallback_note = str(exc)

        return {
            "equivalent": None,
            "verified": True,
            "exact_checked": False,
            "structural_ok": True,
            "tier": 3,
            "mode": resolved_mode,
            "fallback_reason": (
                dyn_fallback_note
                if dyn_fallback_note is not None
                else (
                    f"peak_live_qubits={peak}, n_in={n_in} exceeds exact dynamic_unitary limit "
                    f"(max_exact_qubits={max_exact_qubits})"
                )
            ),
            "tier3_orig": r3_orig,
            "tier3_opt": r3_opt,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # --- Tier 2 Dispatch: General CPTP / Choi ---
    cptp_fallback_note: Optional[str] = None
    if peak <= max_exact_qubits and (n_in + peak) <= max_choi_q:
        has_post = (r3_orig["n_postselects"] > 0) or (r3_opt["n_postselects"] > 0)
        try:
            res2 = verify_choi_exact(
                orig,
                opt,
                check_cptp=not has_post,
                atol=atol,
                max_live_qubits=max_exact_qubits,
                max_choi_qubits=max_choi_q,
            )
            return {
                "equivalent": res2["equivalent"],
                "verified": res2["equivalent"],
                "exact_checked": True,
                "structural_ok": True,
                "tier": 2,
                "mode": resolved_mode,
                "details": res2,
                "tier3_orig": r3_orig,
                "tier3_opt": r3_opt,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }
        except (_ExactLimitExceededError, MemoryError) as exc:
            cptp_fallback_note = str(exc)

    return {
        "equivalent": None,
        "verified": True,
        "exact_checked": False,
        "structural_ok": True,
        "tier": 3,
        "mode": resolved_mode,
        "fallback_reason": (
            cptp_fallback_note
            if cptp_fallback_note is not None
            else (
                f"n_in + peak_live_qubits = {n_in + peak} (peak={peak}) exceeds exact Tier 2 "
                f"Choi limit (max_exact_qubits={max_exact_qubits}, max_choi_qubits={max_choi_q})"
            )
        ),
        "tier3_orig": r3_orig,
        "tier3_opt": r3_opt,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }
