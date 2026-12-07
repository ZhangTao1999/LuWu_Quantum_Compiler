"""Core Unified Linear-Map IR, Sparse ZX Diagram, Qiskit/PyZX Adapters, and Metrics (LuWu).

Strictly adheres to the canonical public interface contract:
  - Dataclasses: AffineBit, AffinePhase, LinearMapScalar, LMOp, LinearMapCircuit
  - Validator & Lowering: validate_linear_map_circuit, lower_resets, snap_angle_to_fraction
  - Adapters: from_qiskit, to_qiskit, from_pyzx_circuit, to_pyzx_circuit
  - Metrics: compute_stats
  - Sparse ZX Representation: LinearMapZXDiagram, circuit_to_zx, zx_to_circuit

Exact Operational Semantics (matching ZX-calculus & PyZX `to_matrix`):
  - Z(w, p):        diag(1, exp(i*pi*p))
  - X(w, p):        H @ diag(1, exp(i*pi*p)) @ H
  - H(w):           (1/sqrt(2)) [[1, 1], [1, -1]]
  - CX(c, t):       |0><0| x I + |1><1| x X
  - CZ(a, b):       diag(1, 1, 1, -1)
  - PX(w, alpha):   (1/sqrt(2)) (|0> + exp(i*pi*alpha) |1>)    [1-leg Z-spider * 1/sqrt(2)]
  - PZ(w, alpha):   (1/2) ((1+e^{i*pi*alpha})|0> + (1-e^{i*pi*alpha})|1>)  [1-leg X-spider * 1/sqrt(2)]
  - POST_X(w, a):   (1/sqrt(2)) (<0| + exp(i*pi*a) <1|)        [1-leg Z-effect * 1/sqrt(2)]
  - POST_Z(w, a):   (1/2) ((1+e^{i*pi*a})<0| + (1-e^{i*pi*a})<1|)  [1-leg X-effect * 1/sqrt(2)]
  - MZ(w, b):       applies POST_Z(m) = <m| for outcome m in {0, 1}, defines fresh raw bit b
  - MX(w, b):       applies POST_X(m) = <+_m| for outcome m in {0, 1}, defines fresh raw bit b
  - DISCARD(w):     partial trace Tr_w(.)
  - RESET_Z(w, w'): DISCARD(w) followed by PZ(w', 0)
  - RESET_X(w, w'): DISCARD(w) followed by PX(w', 0)
"""

from __future__ import annotations

import cmath
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
import heapq
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import pyzx as zx


# ---------------------------------------------------------------------------
# Constants & Angle Snapping
# ---------------------------------------------------------------------------

VALID_OP_KINDS: FrozenSet[str] = frozenset({
    "PZ", "PX",
    "MZ", "MX",
    "POST_Z", "POST_X",
    "DISCARD",
    "RESET_Z", "RESET_X",
    "Z", "X", "H", "CX", "CZ",
})

VALID_REGIMES: FrozenSet[str] = frozenset({
    "auto", "isometry", "cptp", "postselect", "dynamic_unitary",
})

_SNAP_DENOMS: Tuple[int, ...] = (
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024,
    3, 6, 12, 24, 48, 96, 5, 10, 20, 15, 30,
)


def snap_angle_to_fraction(
    theta_rad: float,
    max_denom: int = 10**12,
    *,
    tol: float = 1e-12,
) -> Fraction:
    """Convert an angle in radians to an exact signed Fraction multiple of pi.

    Snaps within `tol` (default 1e-12) to clean rational multiples of pi such as
    1/4, -1/4, 1/2, 1/8, ..., and any exact small fraction with denominator <= 10000,
    falling back to `Fraction(theta_rad / pi).limit_denominator(max_denom)`.

    Note: The returned Fraction is unwrapped (signed), preserving half-angle signs
    like `exp(-i * theta / 2)` when tracking exact global phase. `AffinePhase` and
    `LinearMapScalar` reduce modulo 2 automatically.
    """
    val = float(theta_rad) / math.pi
    if abs(val) < tol:
        return Fraction(0, 1)
    for d in _SNAP_DENOMS:
        if d > max_denom:
            continue
        n = round(val * d)
        if abs(val - (n / d)) < tol:
            return Fraction(int(n), d)
    small_limit = min(max_denom, 10000)
    f_small = Fraction(val).limit_denominator(small_limit)
    if abs(val - float(f_small)) < tol:
        return f_small
    return Fraction(val).limit_denominator(max_denom)


def _coerce_pi_fraction(val: Any) -> Fraction:
    """Coerce an angle already expressed in units of pi into a Fraction mod 2 in [0, 2)."""
    if isinstance(val, Fraction):
        return val % 2
    if isinstance(val, int):
        return Fraction(val % 2, 1)
    return snap_angle_to_fraction(float(val) * math.pi) % 2


# ---------------------------------------------------------------------------
# 1. Core Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AffineBit:
    """Affine linear boolean function over raw measurement bits: const ^ XOR(bits)."""

    const: int = 0
    bits: FrozenSet[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "const", int(self.const) & 1)
        if not isinstance(self.bits, frozenset):
            object.__setattr__(self, "bits", frozenset(self.bits))

    def __xor__(self, other: "AffineBit") -> "AffineBit":
        if isinstance(other, int):
            return AffineBit(const=(self.const ^ (other & 1)) & 1, bits=self.bits)
        if not isinstance(other, AffineBit):
            return NotImplemented
        return AffineBit(
            const=(self.const ^ other.const) & 1,
            bits=self.bits ^ other.bits,
        )

    def evaluate(self, assignment: Dict[str, int]) -> int:
        val = self.const
        for b in self.bits:
            val ^= int(assignment[b]) & 1
        return val

    def is_const(self) -> bool:
        return len(self.bits) == 0

    def is_zero(self) -> bool:
        return self.const == 0 and len(self.bits) == 0

    def is_one(self) -> bool:
        return self.const == 1 and len(self.bits) == 0

    def negate(self) -> "AffineBit":
        return AffineBit(const=self.const ^ 1, bits=self.bits)

    def substitute(self, subst: Dict[str, "AffineBit"]) -> "AffineBit":
        res_const = self.const
        res_bits: Set[str] = set()
        for b in self.bits:
            if b in subst:
                ab = subst[b]
                res_const ^= ab.const
                res_bits ^= ab.bits
            else:
                if b in res_bits:
                    res_bits.remove(b)
                else:
                    res_bits.add(b)
        return AffineBit(const=res_const & 1, bits=frozenset(res_bits))


@dataclass(frozen=True)
class AffinePhase:
    """Affine / adaptive phase in units of pi modulo 2:

        phase(m) = (-1)^(XOR(sign_bits)) * offset + XOR(bits)   (mod 2)
    """

    offset: Fraction = Fraction(0)
    bits: FrozenSet[str] = frozenset()
    sign_bits: FrozenSet[str] = frozenset()

    def __post_init__(self) -> None:
        off = _coerce_pi_fraction(self.offset)
        b = self.bits if isinstance(self.bits, frozenset) else frozenset(self.bits)
        sb = self.sign_bits if isinstance(self.sign_bits, frozenset) else frozenset(self.sign_bits)

        # Canonicalize sign_bits for Clifford offsets:
        #   - For offset in {0, 1}: (-1)^s * offset == offset (mod 2) -> sign_bits redundant.
        #   - For offset in {1/2, 3/2}: (-1)^s * offset == offset + s (mod 2) -> fold into bits.
        if sb:
            if off == 0 or off == 1:
                sb = frozenset()
            elif (off * 2).denominator == 1:
                b = b ^ sb
                sb = frozenset()

        object.__setattr__(self, "offset", off)
        object.__setattr__(self, "bits", b)
        object.__setattr__(self, "sign_bits", sb)

    def can_add(self, other: "AffinePhase") -> bool:
        if self.sign_bits == other.sign_bits:
            return True
        if not self.sign_bits and (self.offset * 2).denominator == 1:
            return True
        if not other.sign_bits and (other.offset * 2).denominator == 1:
            return True
        return False

    def __add__(self, other: "AffinePhase") -> "AffinePhase":
        if not isinstance(other, AffinePhase):
            return NotImplemented
        if self.sign_bits == other.sign_bits:
            return AffinePhase(
                offset=(self.offset + other.offset) % 2,
                bits=self.bits ^ other.bits,
                sign_bits=self.sign_bits,
            )
        # Adding a Clifford phase (empty sign_bits) to an adaptive phase with sign_bits S:
        #   (-1)^S * a1 + a2 == (-1)^S * (a1 + a2)                 if a2 in {0, 1}
        #   (-1)^S * a1 + a2 == (-1)^S * (a1 + a2) + XOR(S) (mod 2) if a2 in {1/2, 3/2}
        if not other.sign_bits and (other.offset * 2).denominator == 1:
            extra_bits = self.sign_bits if other.offset.denominator == 2 else frozenset()
            return AffinePhase(
                offset=(self.offset + other.offset) % 2,
                bits=self.bits ^ other.bits ^ extra_bits,
                sign_bits=self.sign_bits,
            )
        if not self.sign_bits and (self.offset * 2).denominator == 1:
            extra_bits = other.sign_bits if self.offset.denominator == 2 else frozenset()
            return AffinePhase(
                offset=(self.offset + other.offset) % 2,
                bits=self.bits ^ other.bits ^ extra_bits,
                sign_bits=other.sign_bits,
            )
        raise ValueError(
            f"Cannot add AffinePhase with incompatible sign_bits: "
            f"{sorted(self.sign_bits)} vs {sorted(other.sign_bits)}"
        )

    def negate(self) -> "AffinePhase":
        return AffinePhase(
            offset=(-self.offset) % 2,
            bits=self.bits,
            sign_bits=self.sign_bits,
        )

    def evaluate(self, assignment: Dict[str, int]) -> Fraction:
        sign = 1
        if self.sign_bits:
            s_par = 0
            for b in self.sign_bits:
                s_par ^= int(assignment[b]) & 1
            if s_par:
                sign = -1
        p_par = 0
        for b in self.bits:
            p_par ^= int(assignment[b]) & 1
        return (sign * self.offset + p_par) % 2

    def is_zero(self) -> bool:
        return self.offset == 0 and not self.bits

    def is_const(self) -> bool:
        return not self.bits and not self.sign_bits

    def is_clifford(self) -> bool:
        return self.offset.denominator <= 2 and not self.sign_bits

    def is_pauli_only(self) -> bool:
        return self.offset in (0, 1) and not self.sign_bits

    def substitute(self, subst: Dict[str, AffineBit]) -> "AffinePhase":
        ab = AffineBit(0, self.bits).substitute(subst)
        if self.sign_bits:
            sb = AffineBit(0, self.sign_bits).substitute(subst)
            eff_offset = (-self.offset) % 2 if sb.const else self.offset
            new_sign_bits = sb.bits
        else:
            eff_offset = self.offset
            new_sign_bits = frozenset()
        return AffinePhase(
            offset=(eff_offset + ab.const) % 2,
            bits=ab.bits,
            sign_bits=new_sign_bits,
        )


@dataclass(frozen=True)
class LinearMapScalar:
    """Exact scalar factor: sqrt(2)^power2 * exp(i*pi*phase) * prod_p(1 + exp(i*pi*p)) * floatfactor."""

    power2: int = 0
    phase: Fraction = Fraction(0)
    phase_nodes: Tuple[Fraction, ...] = ()
    floatfactor: complex = 1.0 + 0.0j
    is_zero: bool = False

    def __post_init__(self) -> None:
        if self.is_zero:
            object.__setattr__(self, "power2", 0)
            object.__setattr__(self, "phase", Fraction(0))
            object.__setattr__(self, "phase_nodes", ())
            object.__setattr__(self, "floatfactor", 0.0 + 0.0j)
            object.__setattr__(self, "is_zero", True)
            return
        ff = complex(self.floatfactor)
        if ff == 0.0:
            object.__setattr__(self, "power2", 0)
            object.__setattr__(self, "phase", Fraction(0))
            object.__setattr__(self, "phase_nodes", ())
            object.__setattr__(self, "floatfactor", 0.0 + 0.0j)
            object.__setattr__(self, "is_zero", True)
            return
        ph = _coerce_pi_fraction(self.phase)
        pnodes = tuple(_coerce_pi_fraction(p) for p in self.phase_nodes)
        if any(p == 1 for p in pnodes):
            object.__setattr__(self, "power2", 0)
            object.__setattr__(self, "phase", Fraction(0))
            object.__setattr__(self, "phase_nodes", ())
            object.__setattr__(self, "floatfactor", 0.0 + 0.0j)
            object.__setattr__(self, "is_zero", True)
            return
        object.__setattr__(self, "power2", int(self.power2))
        object.__setattr__(self, "phase", ph)
        object.__setattr__(self, "phase_nodes", pnodes)
        object.__setattr__(self, "floatfactor", ff)

    def to_complex(self) -> complex:
        if self.is_zero:
            return 0.0 + 0.0j
        half_p, rem = divmod(self.power2, 2)
        mag = math.ldexp(1.0, half_p) * (math.sqrt(2.0) if rem else 1.0)
        val = mag * cmath.exp(1j * math.pi * float(self.phase)) * self.floatfactor
        for p in self.phase_nodes:
            val *= 1.0 + cmath.exp(1j * math.pi * float(p))
        return complex(val)

    def mul_power2(self, dp: int) -> "LinearMapScalar":
        if self.is_zero:
            return self
        return LinearMapScalar(
            power2=self.power2 + int(dp),
            phase=self.phase,
            phase_nodes=self.phase_nodes,
            floatfactor=self.floatfactor,
            is_zero=False,
        )

    def add_phase(self, dp: Fraction) -> "LinearMapScalar":
        if self.is_zero:
            return self
        return LinearMapScalar(
            power2=self.power2,
            phase=(self.phase + _coerce_pi_fraction(dp)) % 2,
            phase_nodes=self.phase_nodes,
            floatfactor=self.floatfactor,
            is_zero=False,
        )

    def add_phase_node(self, p: Fraction) -> "LinearMapScalar":
        if self.is_zero:
            return self
        pn = _coerce_pi_fraction(p)
        if pn == 0:
            # 1 + exp(0) = 2 = sqrt(2)^2
            return self.mul_power2(2)
        if pn == 1:
            # 1 + exp(i*pi) = 0
            return LinearMapScalar(is_zero=True)
        if pn == Fraction(1, 2):
            # 1 + i = sqrt(2) * exp(i*pi/4)
            return self.mul_power2(1).add_phase(Fraction(1, 4))
        if pn == Fraction(3, 2):
            # 1 - i = sqrt(2) * exp(i*7*pi/4)
            return self.mul_power2(1).add_phase(Fraction(7, 4))
        return LinearMapScalar(
            power2=self.power2,
            phase=self.phase,
            phase_nodes=self.phase_nodes + (pn,),
            floatfactor=self.floatfactor,
            is_zero=False,
        )

    def mul(self, other: "LinearMapScalar") -> "LinearMapScalar":
        if self.is_zero or other.is_zero:
            return LinearMapScalar(is_zero=True)
        return LinearMapScalar(
            power2=self.power2 + other.power2,
            phase=(self.phase + other.phase) % 2,
            phase_nodes=self.phase_nodes + other.phase_nodes,
            floatfactor=self.floatfactor * other.floatfactor,
            is_zero=False,
        )

    def __mul__(self, other: "LinearMapScalar") -> "LinearMapScalar":
        if not isinstance(other, LinearMapScalar):
            return NotImplemented
        return self.mul(other)


@dataclass(frozen=True)
class LMOp:
    """Single SSA operation in a LinearMapCircuit."""

    kind: str
    wire: str
    other: str = ""
    phase: AffinePhase = AffinePhase()
    cond: Optional[AffineBit] = None


@dataclass(frozen=True)
class LinearMapCircuit:
    """Topologically ordered SSA linear-map quantum-classical circuit."""

    inputs: Tuple[str, ...]
    ops: Tuple[LMOp, ...]
    outputs: Tuple[str, ...]
    classical_outputs: Tuple[str, ...] = ()
    classical_map: Dict[str, AffineBit] = field(default_factory=dict)
    scalar: LinearMapScalar = LinearMapScalar()
    regime: str = "auto"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.inputs, tuple):
            object.__setattr__(self, "inputs", tuple(self.inputs))
        if not isinstance(self.ops, tuple):
            object.__setattr__(self, "ops", tuple(self.ops))
        if not isinstance(self.outputs, tuple):
            object.__setattr__(self, "outputs", tuple(self.outputs))
        if not isinstance(self.classical_outputs, tuple):
            object.__setattr__(self, "classical_outputs", tuple(self.classical_outputs))
        cmap = dict(self.classical_map)
        for c in self.classical_outputs:
            if c not in cmap:
                cmap[c] = AffineBit(0, frozenset({c}))
        object.__setattr__(self, "classical_map", cmap)
        if not isinstance(self.metadata, dict):
            object.__setattr__(self, "metadata", dict(self.metadata))


# ---------------------------------------------------------------------------
# 2. Validation & Reset Lowering
# ---------------------------------------------------------------------------

def validate_linear_map_circuit(circ: LinearMapCircuit) -> None:
    """Strictly validate SSA wire lifetimes, unique raw bits, causal deps, and classical_map in O(|ops|)."""
    if circ.regime not in VALID_REGIMES:
        raise ValueError(f"Invalid regime {circ.regime!r}; expected one of {sorted(VALID_REGIMES)}")

    ever_seen_wires: Set[str] = set()
    live_wires: Set[str] = set()
    for w in circ.inputs:
        if not isinstance(w, str) or not w:
            raise ValueError(f"Invalid input wire name: {w!r}")
        if w in ever_seen_wires:
            raise ValueError(f"Duplicate input wire: {w!r}")
        ever_seen_wires.add(w)
        live_wires.add(w)

    defined_bits: Set[str] = set()

    for idx, op in enumerate(circ.ops):
        kind = op.kind
        if kind not in VALID_OP_KINDS:
            raise ValueError(f"Op {idx}: invalid kind {kind!r}")
        if not isinstance(op.wire, str) or not op.wire:
            raise ValueError(f"Op {idx} ({kind}): invalid wire name {op.wire!r}")

        # Check causal classical bit dependencies before this op defines any new bit
        for b in op.phase.bits:
            if b not in defined_bits:
                raise ValueError(f"Op {idx} ({kind} on {op.wire}): undefined phase bit {b!r}")
        for b in op.phase.sign_bits:
            if b not in defined_bits:
                raise ValueError(f"Op {idx} ({kind} on {op.wire}): undefined phase sign_bit {b!r}")
        if op.cond is not None:
            for b in op.cond.bits:
                if b not in defined_bits:
                    raise ValueError(f"Op {idx} ({kind} on {op.wire}): undefined cond bit {b!r}")

        if kind in ("PZ", "PX"):
            if op.wire in ever_seen_wires:
                raise ValueError(f"Op {idx} ({kind}): SSA violation, wire {op.wire!r} already used")
            if op.other != "":
                raise ValueError(f"Op {idx} ({kind}): unexpected other={op.other!r}")
            if op.cond is not None:
                raise ValueError(f"Op {idx} ({kind}): prep cannot have cond")
            ever_seen_wires.add(op.wire)
            live_wires.add(op.wire)

        elif kind in ("MZ", "MX"):
            if op.wire not in live_wires:
                raise ValueError(f"Op {idx} ({kind}): wire {op.wire!r} is not live")
            if not isinstance(op.other, str) or not op.other:
                raise ValueError(f"Op {idx} ({kind}): missing raw bit name in `other`")
            if op.other in defined_bits:
                raise ValueError(f"Op {idx} ({kind}): duplicate raw measurement bit {op.other!r}")
            if op.cond is not None:
                raise ValueError(f"Op {idx} ({kind}): measurement cannot have cond")
            if not op.phase.is_zero():
                raise ValueError(f"Op {idx} ({kind}): measurement cannot carry non-zero phase")
            live_wires.remove(op.wire)
            defined_bits.add(op.other)

        elif kind in ("POST_Z", "POST_X"):
            if op.wire not in live_wires:
                raise ValueError(f"Op {idx} ({kind}): wire {op.wire!r} is not live")
            if op.other != "":
                raise ValueError(f"Op {idx} ({kind}): unexpected other={op.other!r}")
            if op.cond is not None:
                raise ValueError(f"Op {idx} ({kind}): post-selection cannot have cond")
            live_wires.remove(op.wire)

        elif kind == "DISCARD":
            if op.wire not in live_wires:
                raise ValueError(f"Op {idx} (DISCARD): wire {op.wire!r} is not live")
            if op.other != "":
                raise ValueError(f"Op {idx} (DISCARD): unexpected other={op.other!r}")
            if op.cond is not None:
                raise ValueError(f"Op {idx} (DISCARD): discard cannot have cond")
            if not op.phase.is_zero():
                raise ValueError(f"Op {idx} (DISCARD): discard cannot carry non-zero phase")
            live_wires.remove(op.wire)

        elif kind in ("RESET_Z", "RESET_X"):
            if op.wire not in live_wires:
                raise ValueError(f"Op {idx} ({kind}): input wire {op.wire!r} is not live")
            if not isinstance(op.other, str) or not op.other:
                raise ValueError(f"Op {idx} ({kind}): missing fresh output wire name in `other`")
            if op.other in ever_seen_wires:
                raise ValueError(f"Op {idx} ({kind}): SSA violation, wire {op.other!r} already used")
            if op.cond is not None:
                raise ValueError(f"Op {idx} ({kind}): reset cannot have cond")
            if not op.phase.is_zero():
                raise ValueError(f"Op {idx} ({kind}): reset cannot carry non-zero phase")
            live_wires.remove(op.wire)
            ever_seen_wires.add(op.other)
            live_wires.add(op.other)

        elif kind in ("Z", "X"):
            if op.wire not in live_wires:
                raise ValueError(f"Op {idx} ({kind}): wire {op.wire!r} is not live")
            if op.other != "":
                raise ValueError(f"Op {idx} ({kind}): unexpected other={op.other!r}")

        elif kind == "H":
            if op.wire not in live_wires:
                raise ValueError(f"Op {idx} (H): wire {op.wire!r} is not live")
            if op.other != "":
                raise ValueError(f"Op {idx} (H): unexpected other={op.other!r}")
            if not op.phase.is_zero():
                raise ValueError(f"Op {idx} (H): H cannot carry non-zero phase")

        elif kind in ("CX", "CZ"):
            if op.wire not in live_wires:
                raise ValueError(f"Op {idx} ({kind}): wire {op.wire!r} is not live")
            if not isinstance(op.other, str) or not op.other or op.other not in live_wires:
                raise ValueError(f"Op {idx} ({kind}): target wire {op.other!r} is not live")
            if op.other == op.wire:
                raise ValueError(f"Op {idx} ({kind}): control and target wire must differ ({op.wire!r})")
            if not op.phase.is_zero():
                raise ValueError(f"Op {idx} ({kind}): {kind} cannot carry non-zero phase")

    # Validate outputs
    seen_out: Set[str] = set()
    for w in circ.outputs:
        if w in seen_out:
            raise ValueError(f"Duplicate output wire: {w!r}")
        seen_out.add(w)
    if seen_out != live_wires:
        missing = sorted(live_wires - seen_out)
        extra = sorted(seen_out - live_wires)
        raise ValueError(
            f"Output wire mismatch: live wires not in outputs={missing}, "
            f"non-live wires in outputs={extra}"
        )

    # Validate classical_outputs & classical_map
    seen_cout: Set[str] = set()
    for c in circ.classical_outputs:
        if not isinstance(c, str) or not c:
            raise ValueError(f"Invalid classical output name: {c!r}")
        if c in seen_cout:
            raise ValueError(f"Duplicate classical output: {c!r}")
        seen_cout.add(c)
        if c not in circ.classical_map:
            raise ValueError(f"Classical output {c!r} missing from classical_map")
        ab = circ.classical_map[c]
        if not isinstance(ab, AffineBit):
            raise ValueError(f"classical_map[{c!r}] must be AffineBit, got {type(ab).__name__}")
        for b in ab.bits:
            if b not in defined_bits:
                raise ValueError(f"classical_map[{c!r}] references undefined raw bit {b!r}")

    for k, ab in circ.classical_map.items():
        if k not in seen_cout:
            raise ValueError(f"classical_map contains key {k!r} not in classical_outputs")
        if not isinstance(ab, AffineBit):
            raise ValueError(f"classical_map[{k!r}] must be AffineBit, got {type(ab).__name__}")
        for b in ab.bits:
            if b not in defined_bits:
                raise ValueError(f"classical_map[{k!r}] references undefined raw bit {b!r}")


def lower_resets(circ: LinearMapCircuit) -> LinearMapCircuit:
    """Replace RESET_Z(w, w') -> DISCARD(w), PZ(w', 0) and RESET_X(w, w') -> DISCARD(w), PX(w', 0)."""
    has_reset = any(op.kind in ("RESET_Z", "RESET_X") for op in circ.ops)
    if not has_reset:
        return circ
    new_ops: List[LMOp] = []
    zero_phase = AffinePhase()
    for op in circ.ops:
        if op.kind == "RESET_Z":
            new_ops.append(LMOp(kind="DISCARD", wire=op.wire))
            new_ops.append(LMOp(kind="PZ", wire=op.other, phase=zero_phase))
        elif op.kind == "RESET_X":
            new_ops.append(LMOp(kind="DISCARD", wire=op.wire))
            new_ops.append(LMOp(kind="PX", wire=op.other, phase=zero_phase))
        else:
            new_ops.append(op)
    return LinearMapCircuit(
        inputs=circ.inputs,
        ops=tuple(new_ops),
        outputs=circ.outputs,
        classical_outputs=circ.classical_outputs,
        classical_map=dict(circ.classical_map),
        scalar=circ.scalar,
        regime=circ.regime,
        metadata=dict(circ.metadata),
    )


# ---------------------------------------------------------------------------
# 3. Qiskit Adapter: from_qiskit & to_qiskit
# ---------------------------------------------------------------------------

_DIRECT_QISKIT_GATES: FrozenSet[str] = frozenset({
    "id", "barrier", "delay",
    "h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg",
    "rx", "ry", "rz", "p", "u", "u1", "u2", "u3",
    "cx", "cz", "cy", "swap", "ccx", "ccz", "cp", "crz", "crx", "cry",
    "rzz", "rxx", "ryy", "ch", "cs", "csdg", "cswap",
    "reset", "measure", "if_else",
})


def _parse_postselect_spec(spec: Any) -> Tuple[str, AffinePhase]:
    """Normalize a postselect_map value to (kind, AffinePhase)."""
    if isinstance(spec, int):
        if spec not in (0, 1):
            raise ValueError(f"Invalid Z post-select value: {spec!r}")
        return "POST_Z", AffinePhase(offset=Fraction(spec, 1))
    if isinstance(spec, str):
        s = spec.strip()
        if s in ("0", "|0>", "<0|"):
            return "POST_Z", AffinePhase(offset=Fraction(0, 1))
        if s in ("1", "|1>", "<1|"):
            return "POST_Z", AffinePhase(offset=Fraction(1, 1))
        if s in ("+", "|+>", "<+|"):
            return "POST_X", AffinePhase(offset=Fraction(0, 1))
        if s in ("-", "|->", "<-|"):
            return "POST_X", AffinePhase(offset=Fraction(1, 1))
        raise ValueError(f"Unrecognized post-select spec string: {spec!r}")
    if isinstance(spec, tuple) and len(spec) == 2:
        basis, ph = spec
        b_up = str(basis).upper()
        if b_up in ("Z", "POST_Z"):
            kind = "POST_Z"
        elif b_up in ("X", "POST_X"):
            kind = "POST_X"
        else:
            raise ValueError(f"Unrecognized post-select basis: {basis!r}")
        if isinstance(ph, AffinePhase):
            return kind, ph
        return kind, AffinePhase(offset=_coerce_pi_fraction(ph))
    raise ValueError(f"Unsupported post-select specification: {spec!r}")


def _collect_touched_qubits(inst_list: Sequence[Any], q_map: Dict[Any, int]) -> Set[int]:
    """Return all outer qubit indices touched by real (non-barrier/id/delay) ops in inst_list."""
    touched: Set[int] = set()
    for inst in inst_list:
        op = inst.operation
        name = op.name.lower()
        if name in ("barrier", "id", "delay"):
            continue
        if name == "if_else":
            inner_q_map = {
                inner_q: q_map[outer_q]
                for inner_q, outer_q in zip(op.params[0].qubits, inst.qubits)
            }
            touched.update(_collect_touched_qubits(op.params[0].data, inner_q_map))
            if len(op.params) > 1 and op.params[1] is not None:
                inner_q_map_f = {
                    inner_q: q_map[outer_q]
                    for inner_q, outer_q in zip(op.params[1].qubits, inst.qubits)
                }
                touched.update(_collect_touched_qubits(op.params[1].data, inner_q_map_f))
        else:
            for q in inst.qubits:
                touched.add(q_map[q])
    return touched


def _next_op_on_qubit(
    inst_list: Sequence[Any],
    start_idx: int,
    target_q: int,
    q_map: Dict[Any, int],
) -> Optional[str]:
    """Return the name of the very next real op touching `target_q` from `start_idx`, or None."""
    for j in range(start_idx, len(inst_list)):
        inst = inst_list[j]
        op = inst.operation
        name = op.name.lower()
        if name in ("barrier", "id", "delay"):
            continue
        if name == "if_else":
            # Check if target_q is touched anywhere inside either branch
            for body in op.params:
                if body is None:
                    continue
                inner_q_map = {
                    inner_q: q_map[outer_q]
                    for inner_q, outer_q in zip(body.qubits, inst.qubits)
                }
                if target_q in _collect_touched_qubits(body.data, inner_q_map):
                    return "if_else"
            continue
        for q in inst.qubits:
            if q_map[q] == target_q:
                return name
    return None


def from_qiskit(
    qc,
    *,
    initial_zero_qubits: Sequence[int] = (),
    discard_qubits: Sequence[int] = (),
    postselect_map: Optional[Dict[int, Any]] = None,
    regime: str = "auto",
) -> LinearMapCircuit:
    """Convert a Qiskit 1.x QuantumCircuit into an exact SSA LinearMapCircuit.

    Handles elementary and composite gates (`h, x, y, z, s, sdg, t, tdg, sx, sxdg,
    rx, ry, rz, p, u, u1, u2, u3, cx, cz, cy, swap, ccx, ccz, cp, crz, crx, cry,
    rzz, rxx, ryy, ch, cs, csdg, cswap, reset, measure, barrier, IfElseOp`, plus
    `StatePreparation`, `Initialize`, and arbitrary composite gates via decomposition),
    tracking exact global phase in `scalar`.
    """
    from qiskit.circuit import Clbit, ClassicalRegister, QuantumCircuit
    from qiskit.circuit.classical import expr as qexpr

    n_qubits = qc.num_qubits
    q_to_idx: Dict[Any, int] = {bit: i for i, bit in enumerate(qc.qubits)}
    c_to_idx: Dict[Any, int] = {bit: i for i, bit in enumerate(qc.clbits)}

    def _resolve_qidx(q_spec: Any) -> int:
        if isinstance(q_spec, int):
            if not (0 <= q_spec < n_qubits):
                raise ValueError(f"Qubit index {q_spec} out of range [0, {n_qubits})")
            return q_spec
        if q_spec in q_to_idx:
            return q_to_idx[q_spec]
        raise ValueError(f"Unknown qubit specifier: {q_spec!r}")

    init_zero_set: Set[int] = {_resolve_qidx(q) for q in initial_zero_qubits}
    discard_set: Set[int] = {_resolve_qidx(q) for q in discard_qubits}
    ps_resolved: Dict[int, Tuple[str, AffinePhase]] = {}
    if postselect_map:
        for k, v in postselect_map.items():
            qi = _resolve_qidx(k)
            ps_resolved[qi] = _parse_postselect_spec(v)

    # Pre-expand top-level composite gates (e.g. StatePreparation, Initialize, custom gates)
    # while leaving IfElseOp intact so lookahead sees inside Initialize resets.
    def _expand_body(
        body_data: Sequence[Any],
        q_map: Dict[Any, int],
        c_map: Dict[Any, Any],
        depth: int = 0,
    ) -> Tuple[List[Tuple[Any, Tuple[int, ...], Tuple[Any, ...]]], Fraction]:
        if depth > 20:
            raise ValueError("Exceeded maximum gate decomposition depth (20) in from_qiskit")
        out: List[Tuple[Any, Tuple[int, ...], Tuple[Any, ...]]] = []
        extra_gp = Fraction(0)
        for inst in body_data:
            op = inst.operation
            name = op.name.lower()
            outer_qs = tuple(q_map[b] for b in inst.qubits)
            outer_cs = tuple(c_map[b] for b in inst.clbits)
            if name in ("id", "barrier", "delay"):
                continue
            if name in _DIRECT_QISKIT_GATES:
                out.append((op, outer_qs, outer_cs))
                continue
            defn = getattr(op, "definition", None)
            if defn is not None:
                sub_q_map = {sub_q: outer_qs[i] for i, sub_q in enumerate(defn.qubits)}
                sub_c_map = {sub_c: outer_cs[i] for i, sub_c in enumerate(defn.clbits)}
                if getattr(defn, "global_phase", 0.0):
                    extra_gp = (extra_gp + snap_angle_to_fraction(float(defn.global_phase), max_denom=10_000_000)) % 2
                sub_items, sub_gp = _expand_body(defn.data, sub_q_map, sub_c_map, depth + 1)
                out.extend(sub_items)
                extra_gp = (extra_gp + sub_gp) % 2
            else:
                # Fallback: wrap single instruction in a mini QuantumCircuit and decompose/transpile
                mini = QuantumCircuit(len(outer_qs), len(outer_cs))
                mini.append(op, list(range(len(outer_qs))), list(range(len(outer_cs))))
                dec = mini.decompose(reps=10)
                if any(i.operation.name.lower() not in _DIRECT_QISKIT_GATES for i in dec.data):
                    from qiskit import transpile
                    dec = transpile(dec, basis_gates=["u", "cx"], optimization_level=0)
                sub_q_map = {dec.qubits[i]: outer_qs[i] for i in range(len(outer_qs))}
                sub_c_map = {dec.clbits[i]: outer_cs[i] for i in range(len(outer_cs))}
                if getattr(dec, "global_phase", 0.0):
                    extra_gp = (extra_gp + snap_angle_to_fraction(float(dec.global_phase), max_denom=10_000_000)) % 2
                sub_items, sub_gp = _expand_body(dec.data, sub_q_map, sub_c_map, depth + 1)
                out.extend(sub_items)
                extra_gp = (extra_gp + sub_gp) % 2
        return out, extra_gp

    top_c_map = {b: b for b in qc.clbits}
    expanded_top, top_extra_gp = _expand_body(qc.data, q_to_idx, top_c_map)

    # Wire & bit allocation state
    inputs: List[str] = []
    ops: List[LMOp] = []
    live_wire: List[Optional[str]] = [None] * n_qubits
    wire_ver: List[int] = [0] * n_qubits
    clbit_state: Dict[Any, AffineBit] = {b: AffineBit(0, frozenset()) for b in qc.clbits}
    clbit_meas_cnt: Dict[int, int] = {}
    used_wires: Set[str] = set()
    used_bits: Set[str] = set()
    anc_counter = 0

    def _fresh_wire(q: int) -> str:
        wire_ver[q] += 1
        cand = f"q{q}_{wire_ver[q]}"
        while cand in used_wires:
            wire_ver[q] += 1
            cand = f"q{q}_{wire_ver[q]}"
        used_wires.add(cand)
        return cand

    def _fresh_bit_for_clbit(ci: int) -> str:
        cnt = clbit_meas_cnt.get(ci, 0)
        clbit_meas_cnt[ci] = cnt + 1
        cand = f"c{ci}" if cnt == 0 else f"c{ci}_m{cnt}"
        while cand in used_bits:
            cnt += 1
            cand = f"c{ci}_m{cnt}"
        used_bits.add(cand)
        return cand

    def _fresh_internal_and_bit() -> Tuple[str, str]:
        nonlocal anc_counter
        while True:
            anc_counter += 1
            w = f"_and_w{anc_counter}"
            b = f"_and_b{anc_counter}"
            if w not in used_wires and b not in used_bits:
                used_wires.add(w)
                used_bits.add(b)
                return w, b

    for q in range(n_qubits):
        w = f"q{q}"
        used_wires.add(w)
        live_wire[q] = w
        if q in init_zero_set:
            ops.append(LMOp(kind="PZ", wire=w, phase=AffinePhase()))
        else:
            inputs.append(w)

    scalar = LinearMapScalar()
    if getattr(qc, "global_phase", 0.0):
        scalar = scalar.add_phase(snap_angle_to_fraction(float(qc.global_phase), max_denom=10_000_000))
    if top_extra_gp:
        scalar = scalar.add_phase(top_extra_gp)

    def _combine_and(a: AffineBit, b: AffineBit) -> AffineBit:
        """Exact logical AND of two AffineBits (synthesizing a deterministic ancilla if nonlinear)."""
        if a.is_zero() or b.is_zero():
            return AffineBit(0, frozenset())
        if a.is_one():
            return b
        if b.is_one():
            return a
        if a == b:
            return a
        if a == b.negate():
            return AffineBit(0, frozenset())
        # Nonlinear product of two distinct non-constant AffineBits:
        # Prepare |0>, apply X^a conditioned on b -> state |a AND b>, measure deterministically!
        w_anc, b_anc = _fresh_internal_and_bit()
        ops.append(LMOp(kind="PZ", wire=w_anc, phase=AffinePhase()))
        ops.append(LMOp(
            kind="X",
            wire=w_anc,
            phase=AffinePhase(offset=Fraction(a.const), bits=a.bits),
            cond=b,
        ))
        ops.append(LMOp(kind="MZ", wire=w_anc, other=b_anc))
        return AffineBit(0, frozenset({b_anc}))

    def _combine_and_many(terms: Sequence[AffineBit]) -> AffineBit:
        filtered: List[AffineBit] = []
        seen: Set[AffineBit] = set()
        for t in terms:
            if t.is_zero():
                return AffineBit(0, frozenset())
            if t.is_one():
                continue
            if t.negate() in seen:
                return AffineBit(0, frozenset())
            if t not in seen:
                seen.add(t)
                filtered.append(t)
        if not filtered:
            return AffineBit(1, frozenset())
        acc = filtered[0]
        for t in filtered[1:]:
            acc = _combine_and(acc, t)
        return acc

    def _eval_reg_eq(reg_bits: Sequence[AffineBit], val: int) -> AffineBit:
        if val < 0 or val >= (1 << len(reg_bits)):
            return AffineBit(0, frozenset())
        terms = []
        for k, ab in enumerate(reg_bits):
            bit_k = (val >> k) & 1
            terms.append(ab if bit_k == 1 else ab.negate())
        return _combine_and_many(terms)

    def _eval_qiskit_expr(node: Any, c_map: Dict[Any, Any]) -> Any:
        """Evaluate a Qiskit classical expr node into an AffineBit, int, or list[AffineBit]."""
        if isinstance(node, qexpr.Value):
            if isinstance(node.value, bool):
                return AffineBit(1 if node.value else 0, frozenset())
            return int(node.value)
        if isinstance(node, qexpr.Var):
            v = node.var
            if isinstance(v, Clbit):
                outer_c = c_map.get(v, v)
                return clbit_state[outer_c]
            if isinstance(v, ClassicalRegister):
                return [clbit_state[c_map.get(c, c)] for c in v]
            raise ValueError(f"Unsupported expr.Var target: {v!r}")
        if isinstance(node, qexpr.Cast):
            inner = _eval_qiskit_expr(node.operand, c_map)
            if isinstance(inner, AffineBit):
                return inner
            if isinstance(inner, int):
                return AffineBit(1 if inner != 0 else 0, frozenset())
            if isinstance(inner, list):
                # Cast bit-vector to Bool: True iff any bit is 1 (OR of all bits)
                if len(inner) == 1:
                    return inner[0]
                return _combine_and_many([b.negate() for b in inner]).negate()
            return inner
        if isinstance(node, qexpr.Index):
            target = _eval_qiskit_expr(node.target, c_map)
            idx_val = _eval_qiskit_expr(node.index, c_map)
            if isinstance(target, list) and isinstance(idx_val, int):
                return target[idx_val]
            raise ValueError(f"Unsupported expr.Index: {node!r}")
        if isinstance(node, qexpr.Unary):
            inner = _eval_qiskit_expr(node.operand, c_map)
            if node.op in (qexpr.Unary.Op.LOGIC_NOT, qexpr.Unary.Op.BIT_NOT):
                if isinstance(inner, AffineBit):
                    return inner.negate()
                if isinstance(inner, list):
                    return [b.negate() for b in inner]
                if isinstance(inner, int):
                    return AffineBit(1 if inner == 0 else 0, frozenset())
            raise ValueError(f"Unsupported expr.Unary op: {node.op!r}")
        if isinstance(node, qexpr.Binary):
            lhs = _eval_qiskit_expr(node.left, c_map)
            rhs = _eval_qiskit_expr(node.right, c_map)
            bop = node.op
            if bop == qexpr.Binary.Op.BIT_XOR:
                if isinstance(lhs, AffineBit) and isinstance(rhs, AffineBit):
                    return lhs ^ rhs
                if isinstance(lhs, list) and isinstance(rhs, list):
                    return [a ^ b for a, b in zip(lhs, rhs)]
                if isinstance(lhs, list) and isinstance(rhs, int):
                    return [a ^ AffineBit((rhs >> k) & 1) for k, a in enumerate(lhs)]
                if isinstance(lhs, int) and isinstance(rhs, list):
                    return [b ^ AffineBit((lhs >> k) & 1) for k, b in enumerate(rhs)]
            if bop in (qexpr.Binary.Op.BIT_AND, qexpr.Binary.Op.LOGIC_AND):
                if isinstance(lhs, AffineBit) and isinstance(rhs, AffineBit):
                    return _combine_and(lhs, rhs)
            if bop in (qexpr.Binary.Op.BIT_OR, qexpr.Binary.Op.LOGIC_OR):
                if isinstance(lhs, AffineBit) and isinstance(rhs, AffineBit):
                    return _combine_and(lhs.negate(), rhs.negate()).negate()
            if bop == qexpr.Binary.Op.EQUAL:
                if isinstance(lhs, AffineBit) and isinstance(rhs, AffineBit):
                    return (lhs ^ rhs).negate()
                if isinstance(lhs, AffineBit) and isinstance(rhs, int):
                    if rhs not in (0, 1):
                        return AffineBit(0, frozenset())
                    return lhs if rhs == 1 else lhs.negate()
                if isinstance(lhs, int) and isinstance(rhs, AffineBit):
                    if lhs not in (0, 1):
                        return AffineBit(0, frozenset())
                    return rhs if lhs == 1 else rhs.negate()
                if isinstance(lhs, list) and isinstance(rhs, int):
                    return _eval_reg_eq(lhs, rhs)
                if isinstance(lhs, int) and isinstance(rhs, list):
                    return _eval_reg_eq(rhs, lhs)
                if isinstance(lhs, list) and isinstance(rhs, list):
                    if len(lhs) != len(rhs):
                        raise ValueError("Mismatched ClassicalRegister widths in EQUAL")
                    return _combine_and_many([(a ^ b).negate() for a, b in zip(lhs, rhs)])
            if bop == qexpr.Binary.Op.NOT_EQUAL:
                eq_res = _eval_qiskit_expr(
                    qexpr.Binary(qexpr.Binary.Op.EQUAL, node.left, node.right, node.type),
                    c_map,
                )
                return eq_res.negate()
            raise ValueError(f"Unsupported expr.Binary op: {bop!r} on ({type(lhs)}, {type(rhs)})")
        raise ValueError(f"Unsupported Qiskit classical expression node: {node!r}")

    def _eval_condition(cond_obj: Any, c_map: Dict[Any, Any]) -> AffineBit:
        if isinstance(cond_obj, qexpr.Expr):
            res = _eval_qiskit_expr(cond_obj, c_map)
            if isinstance(res, AffineBit):
                return res
            if isinstance(res, list):
                return _combine_and_many([b.negate() for b in res]).negate()
            return AffineBit(1 if res else 0, frozenset())
        if isinstance(cond_obj, tuple) and len(cond_obj) == 2:
            target, val = cond_obj
            val_int = int(val)
            if isinstance(target, Clbit):
                ab = clbit_state[c_map.get(target, target)]
                if val_int == 1:
                    return ab
                if val_int == 0:
                    return ab.negate()
                return AffineBit(0, frozenset())
            if isinstance(target, ClassicalRegister):
                reg_bits = [clbit_state[c_map.get(c, c)] for c in target]
                return _eval_reg_eq(reg_bits, val_int)
        raise ValueError(f"Unsupported Qiskit condition format: {cond_obj!r}")

    def _snap(rad: float) -> Fraction:
        return snap_angle_to_fraction(float(rad), max_denom=10**12, tol=1e-13)

    def _add_global_phase(dp: Fraction, cond: Optional[AffineBit]) -> None:
        nonlocal scalar
        if cond is None and dp != 0:
            scalar = scalar.add_phase(dp)

    def _emit_z(w: str, frac: Fraction, cond: Optional[AffineBit]) -> None:
        p = frac % 2
        if p == 0:
            return
        if cond is not None and p == 1:
            ops.append(LMOp(kind="Z", wire=w, phase=AffinePhase(offset=Fraction(cond.const), bits=cond.bits)))
        else:
            ops.append(LMOp(kind="Z", wire=w, phase=AffinePhase(offset=p), cond=cond))

    def _emit_x(w: str, frac: Fraction, cond: Optional[AffineBit]) -> None:
        p = frac % 2
        if p == 0:
            return
        if cond is not None and p == 1:
            ops.append(LMOp(kind="X", wire=w, phase=AffinePhase(offset=Fraction(cond.const), bits=cond.bits)))
        else:
            ops.append(LMOp(kind="X", wire=w, phase=AffinePhase(offset=p), cond=cond))

    def _emit_h(w: str, cond: Optional[AffineBit]) -> None:
        ops.append(LMOp(kind="H", wire=w, cond=cond))

    def _emit_cx(wc: str, wt: str, cond: Optional[AffineBit]) -> None:
        ops.append(LMOp(kind="CX", wire=wc, other=wt, cond=cond))

    def _emit_cz(wa: str, wb: str, cond: Optional[AffineBit]) -> None:
        ops.append(LMOp(kind="CZ", wire=wa, other=wb, cond=cond))

    def _emit_ccz(wa: str, wb: str, wc: str, cond: Optional[AffineBit]) -> None:
        # Exact 6-CNOT, 7-T/Tdg decomposition of CCZ (zero global phase)
        t_pos = Fraction(1, 4)
        t_neg = Fraction(7, 4)
        _emit_cx(wb, wc, cond)
        _emit_z(wc, t_neg, cond)
        _emit_cx(wa, wc, cond)
        _emit_z(wc, t_pos, cond)
        _emit_cx(wb, wc, cond)
        _emit_z(wc, t_neg, cond)
        _emit_cx(wa, wc, cond)
        _emit_z(wc, t_pos, cond)
        _emit_z(wb, t_pos, cond)
        _emit_cx(wa, wb, cond)
        _emit_z(wb, t_neg, cond)
        _emit_cx(wa, wb, cond)
        _emit_z(wa, t_pos, cond)

    def _emit_elementary_gate(
        op: Any,
        qs: Tuple[int, ...],
        cond: Optional[AffineBit],
    ) -> None:
        name = op.name.lower()
        ws = [live_wire[q] for q in qs]
        for q, w in zip(qs, ws):
            if w is None:
                raise ValueError(f"Qiskit gate {name!r} acts on closed qubit {q}")
        w0 = ws[0] if ws else ""

        if name == "h":
            _emit_h(w0, cond)
        elif name == "x":
            _emit_x(w0, Fraction(1), cond)
        elif name == "z":
            _emit_z(w0, Fraction(1), cond)
        elif name == "y":
            # Y = exp(i * 3*pi/2) * Z * X  (op order: X then Z)
            _emit_x(w0, Fraction(1), cond)
            _emit_z(w0, Fraction(1), cond)
            _add_global_phase(Fraction(3, 2), cond)
        elif name == "s":
            _emit_z(w0, Fraction(1, 2), cond)
        elif name == "sdg":
            _emit_z(w0, Fraction(3, 2), cond)
        elif name == "t":
            _emit_z(w0, Fraction(1, 4), cond)
        elif name == "tdg":
            _emit_z(w0, Fraction(7, 4), cond)
        elif name == "sx":
            _emit_x(w0, Fraction(1, 2), cond)
        elif name == "sxdg":
            _emit_x(w0, Fraction(3, 2), cond)
        elif name in ("p", "u1"):
            p = _snap(op.params[0])
            _emit_z(w0, p, cond)
        elif name == "rz":
            # Rz(theta) = exp(-i*theta/2) * Z(theta/pi)
            p = _snap(op.params[0])
            _emit_z(w0, p, cond)
            _add_global_phase(-p / 2, cond)
        elif name == "rx":
            # Rx(theta) = exp(-i*theta/2) * X(theta/pi)
            p = _snap(op.params[0])
            _emit_x(w0, p, cond)
            _add_global_phase(-p / 2, cond)
        elif name == "ry":
            # Ry(theta) = exp(-i*theta/2) * S * X(theta/pi) * Sdg
            # Circuit order: Sdg -> X(p) -> S
            p = _snap(op.params[0])
            if p % 2 != 0:
                _emit_z(w0, Fraction(3, 2), cond)
                _emit_x(w0, p, cond)
                _emit_z(w0, Fraction(1, 2), cond)
            _add_global_phase(-p / 2, cond)
        elif name in ("u", "u3"):
            # U(theta, phi, lam) = exp(-i*theta/2) * Z(phi/pi + 1/2) * X(theta/pi) * Z(lam/pi - 1/2)
            # Circuit order: Z(lam/pi - 1/2) -> X(theta/pi) -> Z(phi/pi + 1/2)
            p_the = _snap(op.params[0])
            p_phi = _snap(op.params[1])
            p_lam = _snap(op.params[2])
            if p_the % 2 == 0:
                _emit_z(w0, p_phi + p_lam, cond)
            else:
                _emit_z(w0, p_lam - Fraction(1, 2), cond)
                _emit_x(w0, p_the, cond)
                _emit_z(w0, p_phi + Fraction(1, 2), cond)
            _add_global_phase(-p_the / 2, cond)
        elif name == "u2":
            # U2(phi, lam) = U(pi/2, phi, lam)
            p_phi = _snap(op.params[0])
            p_lam = _snap(op.params[1])
            _emit_z(w0, p_lam - Fraction(1, 2), cond)
            _emit_x(w0, Fraction(1, 2), cond)
            _emit_z(w0, p_phi + Fraction(1, 2), cond)
            _add_global_phase(Fraction(-1, 4), cond)
        elif name == "cx":
            _emit_cx(ws[0], ws[1], cond)
        elif name == "cz":
            _emit_cz(ws[0], ws[1], cond)
        elif name == "cy":
            # CY(c, t) = (I x S) CX(c, t) (I x Sdg)  (zero global phase)
            _emit_z(ws[1], Fraction(3, 2), cond)
            _emit_cx(ws[0], ws[1], cond)
            _emit_z(ws[1], Fraction(1, 2), cond)
        elif name == "swap":
            _emit_cx(ws[0], ws[1], cond)
            _emit_cx(ws[1], ws[0], cond)
            _emit_cx(ws[0], ws[1], cond)
        elif name == "cp":
            # diag(1, 1, 1, exp(i*theta))  (zero global phase)
            p = _snap(op.params[0]) % 2
            if p == 0:
                return
            if p == 1:
                _emit_cz(ws[0], ws[1], cond)
            else:
                half = p / 2
                _emit_z(ws[0], half, cond)
                _emit_z(ws[1], half, cond)
                _emit_cx(ws[0], ws[1], cond)
                _emit_z(ws[1], -half, cond)
                _emit_cx(ws[0], ws[1], cond)
        elif name == "cs":
            # cp(pi/2)
            _emit_z(ws[0], Fraction(1, 4), cond)
            _emit_z(ws[1], Fraction(1, 4), cond)
            _emit_cx(ws[0], ws[1], cond)
            _emit_z(ws[1], Fraction(7, 4), cond)
            _emit_cx(ws[0], ws[1], cond)
        elif name == "csdg":
            # cp(-pi/2)
            _emit_z(ws[0], Fraction(7, 4), cond)
            _emit_z(ws[1], Fraction(7, 4), cond)
            _emit_cx(ws[0], ws[1], cond)
            _emit_z(ws[1], Fraction(1, 4), cond)
            _emit_cx(ws[0], ws[1], cond)
        elif name == "crz":
            # diag(1, 1, exp(-i*theta/2), exp(i*theta/2))  (zero global phase)
            p = _snap(op.params[0])
            half = p / 2
            if half % 2 != 0:
                _emit_z(ws[1], half, cond)
                _emit_cx(ws[0], ws[1], cond)
                _emit_z(ws[1], -half, cond)
                _emit_cx(ws[0], ws[1], cond)
        elif name == "crx":
            # (I x H) CRz(theta) (I x H)  (zero global phase)
            p = _snap(op.params[0])
            half = p / 2
            if half % 2 != 0:
                _emit_h(ws[1], cond)
                _emit_z(ws[1], half, cond)
                _emit_cx(ws[0], ws[1], cond)
                _emit_z(ws[1], -half, cond)
                _emit_cx(ws[0], ws[1], cond)
                _emit_h(ws[1], cond)
        elif name == "cry":
            # (I x S) CRx(theta) (I x Sdg)  (zero global phase)
            p = _snap(op.params[0])
            half = p / 2
            if half % 2 != 0:
                _emit_z(ws[1], Fraction(3, 2), cond)
                _emit_h(ws[1], cond)
                _emit_z(ws[1], half, cond)
                _emit_cx(ws[0], ws[1], cond)
                _emit_z(ws[1], -half, cond)
                _emit_cx(ws[0], ws[1], cond)
                _emit_h(ws[1], cond)
                _emit_z(ws[1], Fraction(1, 2), cond)
        elif name == "ch":
            # CH = (I x Ry(pi/4)) CZ (I x Ry(-pi/4))  (zero global phase, 1 CZ)
            _emit_z(ws[1], Fraction(3, 2), cond)
            _emit_x(ws[1], Fraction(7, 4), cond)
            _emit_z(ws[1], Fraction(1, 2), cond)
            _emit_cz(ws[0], ws[1], cond)
            _emit_z(ws[1], Fraction(3, 2), cond)
            _emit_x(ws[1], Fraction(1, 4), cond)
            _emit_z(ws[1], Fraction(1, 2), cond)
        elif name == "rzz":
            # exp(-i * theta/2 * Z x Z) = exp(-i*theta/2) CX Z(p) CX
            p = _snap(op.params[0])
            if p % 2 != 0:
                _emit_cx(ws[0], ws[1], cond)
                _emit_z(ws[1], p, cond)
                _emit_cx(ws[0], ws[1], cond)
            _add_global_phase(-p / 2, cond)
        elif name == "rxx":
            # (H x H) Rzz(theta) (H x H)
            p = _snap(op.params[0])
            if p % 2 != 0:
                _emit_h(ws[0], cond)
                _emit_h(ws[1], cond)
                _emit_cx(ws[0], ws[1], cond)
                _emit_z(ws[1], p, cond)
                _emit_cx(ws[0], ws[1], cond)
                _emit_h(ws[0], cond)
                _emit_h(ws[1], cond)
            _add_global_phase(-p / 2, cond)
        elif name == "ryy":
            # (S x S) Rxx(theta) (Sdg x Sdg)
            p = _snap(op.params[0])
            if p % 2 != 0:
                _emit_z(ws[0], Fraction(3, 2), cond)
                _emit_z(ws[1], Fraction(3, 2), cond)
                _emit_h(ws[0], cond)
                _emit_h(ws[1], cond)
                _emit_cx(ws[0], ws[1], cond)
                _emit_z(ws[1], p, cond)
                _emit_cx(ws[0], ws[1], cond)
                _emit_h(ws[0], cond)
                _emit_h(ws[1], cond)
                _emit_z(ws[0], Fraction(1, 2), cond)
                _emit_z(ws[1], Fraction(1, 2), cond)
            _add_global_phase(-p / 2, cond)
        elif name == "ccz":
            _emit_ccz(ws[0], ws[1], ws[2], cond)
        elif name == "ccx":
            _emit_h(ws[2], cond)
            _emit_ccz(ws[0], ws[1], ws[2], cond)
            _emit_h(ws[2], cond)
        elif name == "cswap":
            _emit_cx(ws[2], ws[1], cond)
            _emit_h(ws[2], cond)
            _emit_ccz(ws[0], ws[1], ws[2], cond)
            _emit_h(ws[2], cond)
            _emit_cx(ws[2], ws[1], cond)
        else:
            raise ValueError(f"Unsupported Qiskit gate after expansion: {name!r}")

    def _next_op_expanded(
        items: Sequence[Tuple[Any, Tuple[int, ...], Tuple[Any, ...]]],
        start_idx: int,
        target_q: int,
    ) -> Optional[str]:
        for j in range(start_idx, len(items)):
            op_j, qs_j, _ = items[j]
            name_j = op_j.name.lower()
            if name_j == "if_else":
                if target_q in qs_j:
                    # Verify target_q is actually used inside a branch body
                    for body in op_j.params:
                        if body is None:
                            continue
                        sub_q_map = {body.qubits[k]: qs_j[k] for k in range(len(qs_j))}
                        if target_q in _collect_touched_qubits(body.data, sub_q_map):
                            return "if_else"
                continue
            if target_q in qs_j:
                return name_j
        return None

    def _process_items(
        items: Sequence[Tuple[Any, Tuple[int, ...], Tuple[Any, ...]]],
        c_map: Dict[Any, Any],
        active_cond: Optional[AffineBit],
        trailing_items: Sequence[Tuple[Any, Tuple[int, ...], Tuple[Any, ...]]] = (),
    ) -> None:
        nonlocal scalar
        for idx, (op, qs, cs) in enumerate(items):
            name = op.name.lower()

            if name == "if_else":
                cond_ab = _eval_condition(op.condition, c_map)
                true_cond = cond_ab if active_cond is None else _combine_and(active_cond, cond_ab)
                false_cond = cond_ab.negate() if active_cond is None else _combine_and(active_cond, cond_ab.negate())

                true_body = op.params[0]
                false_body = op.params[1] if len(op.params) > 1 else None
                rest_after = tuple(items[idx + 1 :]) + tuple(trailing_items)

                if true_body is not None and not true_cond.is_zero():
                    eff_t = None if true_cond.is_one() else true_cond
                    sub_q_map = {true_body.qubits[k]: qs[k] for k in range(len(qs))}
                    sub_c_map = {true_body.clbits[k]: cs[k] for k in range(len(cs))}
                    sub_items, sub_gp = _expand_body(true_body.data, sub_q_map, sub_c_map)
                    if getattr(true_body, "global_phase", 0.0):
                        sub_gp = (sub_gp + _snap(true_body.global_phase)) % 2
                    _add_global_phase(sub_gp, eff_t)
                    _process_items(sub_items, sub_c_map, eff_t, rest_after)

                if false_body is not None and not false_cond.is_zero():
                    eff_f = None if false_cond.is_one() else false_cond
                    sub_q_map = {false_body.qubits[k]: qs[k] for k in range(len(qs))}
                    sub_c_map = {false_body.clbits[k]: cs[k] for k in range(len(cs))}
                    sub_items, sub_gp = _expand_body(false_body.data, sub_q_map, sub_c_map)
                    if getattr(false_body, "global_phase", 0.0):
                        sub_gp = (sub_gp + _snap(false_body.global_phase)) % 2
                    _add_global_phase(sub_gp, eff_f)
                    _process_items(sub_items, sub_c_map, eff_f, rest_after)
                continue

            # Support legacy op.condition (c_if) if present on a gate
            gate_cond = active_cond
            legacy_cond = getattr(op, "condition", None)
            if legacy_cond is not None:
                c_ab = _eval_condition(legacy_cond, c_map)
                gate_cond = c_ab if gate_cond is None else _combine_and(gate_cond, c_ab)
                if gate_cond.is_zero():
                    continue
                if gate_cond.is_one():
                    gate_cond = None

            if name == "reset":
                if gate_cond is not None:
                    raise ValueError("Conditional reset inside non-constant if_test is not supported in SSA IR")
                q = qs[0]
                w_cur = live_wire[q]
                w_new = _fresh_wire(q)
                if w_cur is None:
                    ops.append(LMOp(kind="PZ", wire=w_new, phase=AffinePhase()))
                else:
                    ops.append(LMOp(kind="RESET_Z", wire=w_cur, other=w_new))
                live_wire[q] = w_new
                continue

            if name == "measure":
                if gate_cond is not None:
                    raise ValueError("Conditional measure inside non-constant if_test is not supported in SSA IR")
                q = qs[0]
                c_outer = cs[0]
                w_cur = live_wire[q]
                if w_cur is None:
                    raise ValueError(f"Qiskit measure acts on already-closed qubit {q}")
                ci = c_to_idx[c_outer]
                bit_name = _fresh_bit_for_clbit(ci)
                ops.append(LMOp(kind="MZ", wire=w_cur, other=bit_name))
                clbit_state[c_outer] = AffineBit(0, frozenset({bit_name}))

                # Determine whether qubit q stays open after measurement:
                # - If next op is unconditional reset or no future ops (and not post-selected): close wire cleanly.
                # - Otherwise: non-destructive Qiskit measure re-prepares |bit_name>.
                nxt = _next_op_expanded(items, idx + 1, q)
                if nxt is None and trailing_items:
                    nxt = _next_op_expanded(trailing_items, 0, q)
                if nxt is None and q not in ps_resolved:
                    live_wire[q] = None
                elif nxt == "reset":
                    live_wire[q] = None
                else:
                    w_new = _fresh_wire(q)
                    ops.append(LMOp(
                        kind="PZ",
                        wire=w_new,
                        phase=AffinePhase(offset=Fraction(0), bits=frozenset({bit_name})),
                    ))
                    live_wire[q] = w_new
                continue

            _emit_elementary_gate(op, qs, gate_cond)

    _process_items(expanded_top, top_c_map, None)

    # Apply explicit post-selections and discards at end of circuit
    for q in range(n_qubits):
        w = live_wire[q]
        if q in ps_resolved:
            if w is None:
                raise ValueError(f"Cannot post-select qubit {q}: wire was already closed by measurement")
            ps_kind, ps_phase = ps_resolved[q]
            ops.append(LMOp(kind=ps_kind, wire=w, phase=ps_phase))
            live_wire[q] = None
        elif q in discard_set:
            if w is not None:
                ops.append(LMOp(kind="DISCARD", wire=w))
                live_wire[q] = None

    outputs = tuple(live_wire[q] for q in range(n_qubits) if live_wire[q] is not None)
    classical_outputs = tuple(f"c{i}" for i in range(qc.num_clbits))
    classical_map = {f"c{i}": clbit_state[qc.clbits[i]] for i in range(qc.num_clbits)}

    return LinearMapCircuit(
        inputs=tuple(inputs),
        ops=tuple(ops),
        outputs=outputs,
        classical_outputs=classical_outputs,
        classical_map=classical_map,
        scalar=scalar,
        regime=regime,
    )


def _build_qiskit_condition(ab: AffineBit, bit_to_clbit: Dict[str, Any]) -> Any:
    """Build a Qiskit 1.4.5 if_test condition (Clbit tuple or classical expr.bit_xor AST)."""
    from qiskit.circuit.classical import expr as qexpr

    bits = sorted(ab.bits)
    if not bits:
        raise ValueError("Cannot build dynamic Qiskit condition for constant AffineBit")
    if len(bits) == 1:
        return (bit_to_clbit[bits[0]], 0 if ab.const else 1)
    node = qexpr.lift(bit_to_clbit[bits[0]])
    for b in bits[1:]:
        node = qexpr.bit_xor(node, qexpr.lift(bit_to_clbit[b]))
    if ab.const:
        node = qexpr.logic_not(node)
    return node


def to_qiskit(
    circ: LinearMapCircuit,
    *,
    include_measurements: bool = True,
    allow_unapplied_classical_map: bool = False,
    allow_discard: bool = False,
):
    """Convert a Qiskit-representable LinearMapCircuit into a Qiskit 1.4.5 QuantumCircuit.

    Uses an optimal greedy physical-qubit recycling allocator (minimizing physical qubits
    to `peak_qubits`), emitting `reset`, `measure`, trailing output-order `swap` gates,
    and `with qc.if_test(...)` (including XOR parity expressions via
    `qiskit.circuit.classical.expr.bit_xor`).

    When `include_measurements=True`, single-bit constant negations in `circ.classical_map`
    on non-feedforward measurements are synthesized via pre-measurement Pauli flips; any
    remaining non-identity `classical_map` or `classical_outputs` remapping raises
    `ValueError` unless `allow_unapplied_classical_map=True`. Terminal (unrecycled)
    `DISCARD` operations raise `ValueError` unless `allow_discard=True`.
    """
    from qiskit import QuantumCircuit

    validate_linear_map_circuit(circ)

    # Check for non-Qiskit-representable post-selections
    for op in circ.ops:
        if op.kind in ("POST_Z", "POST_X"):
            raise ValueError(f"Cannot convert post-selected circuit ({op.kind}) to Qiskit QuantumCircuit")

    # Pre-scan: identify which raw measurement bits are actually referenced by feedforward ops
    ff_bits: Set[str] = set()
    raw_meas_bits: List[str] = []
    for op in circ.ops:
        if op.kind in ("MZ", "MX"):
            raw_meas_bits.append(op.other)
        ff_bits.update(op.phase.bits)
        ff_bits.update(op.phase.sign_bits)
        if op.cond is not None:
            ff_bits.update(op.cond.bits)

    # Validate / lower classical_map & classical_outputs so we never silently drop classical flips/XORs
    pre_meas_flip_bits: Set[str] = set()
    raw_meas_set = set(raw_meas_bits)
    if include_measurements:
        if circ.classical_outputs:
            unhandled: List[str] = []
            for out_b in circ.classical_outputs:
                expr = circ.classical_map.get(out_b, AffineBit(0, frozenset({out_b})))
                if expr.const == 0 and expr.bits == frozenset({out_b}) and out_b in raw_meas_set:
                    continue
                if (
                    expr.const == 1
                    and expr.bits == frozenset({out_b})
                    and out_b in raw_meas_set
                    and out_b not in ff_bits
                ):
                    pre_meas_flip_bits.add(out_b)
                    continue
                unhandled.append(f"{out_b}={expr}")
            if unhandled and not allow_unapplied_classical_map:
                raise ValueError(
                    "Cannot faithfully export non-identity classical_map to Qiskit without "
                    f"classical post-processing: {', '.join(unhandled)} "
                    "(pass allow_unapplied_classical_map=True to export raw measurements only)"
                )
            if list(circ.classical_outputs) != list(raw_meas_bits) and not allow_unapplied_classical_map:
                # Reorder emitted clbits to match classical_outputs when classical_outputs is a permutation
                if set(circ.classical_outputs) == raw_meas_set:
                    emitted_bits = list(circ.classical_outputs)
                else:
                    raise ValueError(
                        "Cannot faithfully export classical_outputs that differ from measured raw bits "
                        f"({circ.classical_outputs!r} vs {tuple(raw_meas_bits)!r}); "
                        "pass allow_unapplied_classical_map=True to export raw measurements only"
                    )
            else:
                emitted_bits = list(raw_meas_bits)
        else:
            emitted_bits = list(raw_meas_bits)
    else:
        emitted_bits = [b for b in raw_meas_bits if b in ff_bits]
    emitted_bit_set = set(emitted_bits)

    # Pass 1: Greedy register allocation to determine exact minimal physical qubit count
    n_phys = len(circ.inputs)
    wire_to_phys: Dict[str, int] = {w: i for i, w in enumerate(circ.inputs)}
    free_phys: List[int] = []  # min-heap of freed physical qubits
    # Track exact recycled/fresh status per op index for Pass 2
    alloc_plan: Dict[int, Tuple[int, bool, Optional[str]]] = {}
    # phys_last_meas_bit[p] = raw bit name if p was JUST closed by MZ into that bit
    phys_last_meas_bit: Dict[int, Optional[str]] = {}

    for idx, op in enumerate(circ.ops):
        if op.kind in ("PZ", "PX"):
            if free_phys:
                p = heapq.heappop(free_phys)
                last_b = phys_last_meas_bit.pop(p, None)
                alloc_plan[idx] = (p, True, last_b)
            else:
                p = n_phys
                n_phys += 1
                alloc_plan[idx] = (p, False, None)
            wire_to_phys[op.wire] = p
        elif op.kind in ("RESET_Z", "RESET_X"):
            p = wire_to_phys.pop(op.wire)
            wire_to_phys[op.other] = p
            alloc_plan[idx] = (p, True, None)
        elif op.kind in ("MZ", "MX", "DISCARD"):
            p = wire_to_phys.pop(op.wire)
            alloc_plan[idx] = (p, False, None)
            phys_last_meas_bit[p] = op.other if (op.kind == "MZ" and op.other in emitted_bit_set) else None
            heapq.heappush(free_phys, p)

    qc = QuantumCircuit(n_phys, len(emitted_bits))
    bit_to_clbit = {b: qc.clbits[i] for i, b in enumerate(emitted_bits)}

    # Replay allocation for Pass 2 emission
    live_phys: Dict[str, int] = {w: i for i, w in enumerate(circ.inputs)}
    phys_closed_by_discard: Set[int] = set()
    extra_global_phase = float(circ.scalar.phase) * math.pi

    def _emit_z_const(p: int, frac: Fraction, inside_cond: bool) -> None:
        nonlocal extra_global_phase
        f = frac % 2
        if f == 0:
            return
        if f == 1:
            qc.z(p)
        elif f == Fraction(1, 2):
            qc.s(p)
        elif f == Fraction(3, 2):
            qc.sdg(p)
        elif f == Fraction(1, 4):
            qc.t(p)
        elif f == Fraction(7, 4):
            qc.tdg(p)
        else:
            # qc.p(theta) = diag(1, e^{i*theta}) has exact zero global phase
            qc.p(float(f) * math.pi, p)

    def _emit_x_const(p: int, frac: Fraction, inside_cond: bool) -> None:
        nonlocal extra_global_phase
        f = frac % 2
        if f == 0:
            return
        if f == 1:
            qc.x(p)
        elif f == Fraction(1, 2):
            qc.sx(p)
        elif f == Fraction(3, 2):
            qc.sxdg(p)
        else:
            if not inside_cond:
                # X(f) = exp(i*pi*f/2) * Rx(pi*f)
                qc.rx(float(f) * math.pi, p)
                extra_global_phase += float(f) * math.pi / 2.0
            else:
                # Inside if_test: H * P(f*pi) * H has zero relative global phase
                qc.h(p)
                qc.p(float(f) * math.pi, p)
                qc.h(p)

    def _emit_phase_gate(axis: str, p: int, ph: AffinePhase, inside_cond: bool) -> None:
        emit_fn = _emit_z_const if axis == "Z" else _emit_x_const
        pauli_fn = qc.z if axis == "Z" else qc.x

        if ph.sign_bits:
            s_cond = _build_qiskit_condition(AffineBit(0, ph.sign_bits), bit_to_clbit)
            with qc.if_test(s_cond) as else_:
                emit_fn(p, (-ph.offset) % 2, True)
            with else_:
                emit_fn(p, ph.offset, True)
        elif ph.offset != 0:
            emit_fn(p, ph.offset, inside_cond)

        if ph.bits:
            b_cond = _build_qiskit_condition(AffineBit(0, ph.bits), bit_to_clbit)
            with qc.if_test(b_cond):
                pauli_fn(p)

    for idx, op in enumerate(circ.ops):
        kind = op.kind

        if kind in ("PZ", "PX"):
            p, recycled, last_b = alloc_plan[idx]
            live_phys[op.wire] = p
            phys_closed_by_discard.discard(p)
            # Fast-path: non-destructive MZ(w, b) immediately reused as PZ(w', AffinePhase(0, {b}))
            if (
                kind == "PZ"
                and recycled
                and last_b is not None
                and op.phase.offset == 0
                and not op.phase.sign_bits
                and op.phase.bits == frozenset({last_b})
            ):
                continue
            if recycled:
                qc.reset(p)
            if kind == "PZ":
                # PZ(alpha) = X(alpha)|0>
                _emit_phase_gate("X", p, op.phase, inside_cond=False)
            else:
                # PX(alpha) = Z(alpha) H |0>
                qc.h(p)
                _emit_phase_gate("Z", p, op.phase, inside_cond=False)

        elif kind == "RESET_Z":
            p = live_phys.pop(op.wire)
            live_phys[op.other] = p
            qc.reset(p)

        elif kind == "RESET_X":
            p = live_phys.pop(op.wire)
            live_phys[op.other] = p
            qc.reset(p)
            qc.h(p)

        elif kind == "MZ":
            p = live_phys.pop(op.wire)
            if op.other in bit_to_clbit:
                if op.other in pre_meas_flip_bits:
                    qc.x(p)
                qc.measure(p, bit_to_clbit[op.other])
            else:
                phys_closed_by_discard.add(p)

        elif kind == "MX":
            p = live_phys.pop(op.wire)
            if op.other in bit_to_clbit:
                if op.other in pre_meas_flip_bits:
                    qc.z(p)
                qc.h(p)
                qc.measure(p, bit_to_clbit[op.other])
            else:
                phys_closed_by_discard.add(p)

        elif kind == "DISCARD":
            p = live_phys.pop(op.wire)
            phys_closed_by_discard.add(p)

        else:
            # Unitary / feedforward gate: Z, X, H, CX, CZ
            cond = op.cond
            if cond is not None and cond.is_const():
                if cond.const == 0:
                    continue
                cond = None

            def _emit_body(inside: bool) -> None:
                if kind == "Z":
                    _emit_phase_gate("Z", live_phys[op.wire], op.phase, inside)
                elif kind == "X":
                    _emit_phase_gate("X", live_phys[op.wire], op.phase, inside)
                elif kind == "H":
                    qc.h(live_phys[op.wire])
                elif kind == "CX":
                    qc.cx(live_phys[op.wire], live_phys[op.other])
                elif kind == "CZ":
                    qc.cz(live_phys[op.wire], live_phys[op.other])

            if cond is None:
                _emit_body(False)
            else:
                qcond = _build_qiskit_condition(cond, bit_to_clbit)
                with qc.if_test(qcond):
                    _emit_body(True)

    if phys_closed_by_discard and not allow_discard:
        raise ValueError(
            "Cannot faithfully export terminal (unrecycled) DISCARD to bare Qiskit QuantumCircuit "
            "without losing partial-trace semantics "
            "(pass allow_discard=True to export with discarded indices in qc.metadata['discard_qubits'])"
        )

    # Permute live output wires onto their sorted STILL-LIVE physical indices (never
    # swapping onto physical qubits already closed by MZ/MX/DISCARD).
    # When all qubits remain live, live_slots == [0, 1, ..., len(circ.outputs) - 1].
    live_slots = sorted(live_phys.values())
    phys_to_wire: Dict[int, str] = {p: w for w, p in live_phys.items()}
    for target_p, out_w in zip(live_slots, circ.outputs):
        cur_p = live_phys[out_w]
        if cur_p != target_p:
            qc.swap(cur_p, target_p)
            other_w = phys_to_wire.pop(target_p, None)
            phys_to_wire[target_p] = out_w
            live_phys[out_w] = target_p
            if other_w is not None:
                phys_to_wire[cur_p] = other_w
                live_phys[other_w] = cur_p
            else:
                phys_to_wire.pop(cur_p, None)

    qc.global_phase = extra_global_phase % (2.0 * math.pi)
    qc.metadata = {
        "output_wire_to_phys": {w: live_phys[w] for w in circ.outputs},
        "raw_bit_to_clbit": {b: i for i, b in enumerate(emitted_bits)},
        "discard_qubits": sorted(phys_closed_by_discard),
        "initial_zero_qubits": list(range(len(circ.inputs), n_phys)),
    }
    return qc


# ---------------------------------------------------------------------------
# 4. PyZX Circuit Adapters: from_pyzx_circuit & to_pyzx_circuit
# ---------------------------------------------------------------------------

def from_pyzx_circuit(
    pyzx_circ: zx.Circuit,
    *,
    wire_names: Optional[Sequence[str]] = None,
    initial_zero: Any = False,
    already_basic: bool = False,
) -> LinearMapCircuit:
    """Convert a PyZX Circuit into a LinearMapCircuit."""
    n = pyzx_circ.qubits
    if wire_names is None:
        wires = tuple(f"q{i}" for i in range(n))
    else:
        wires = tuple(wire_names)
        if len(wires) != n or len(set(wires)) != n:
            raise ValueError(f"wire_names must have {n} distinct names, got {wires!r}")

    if isinstance(initial_zero, bool):
        init_zero_set = set(range(n)) if initial_zero else set()
    else:
        init_zero_set = set(int(q) for q in initial_zero)

    inputs: List[str] = []
    ops: List[LMOp] = []
    for i, w in enumerate(wires):
        if i in init_zero_set:
            ops.append(LMOp(kind="PZ", wire=w, phase=AffinePhase()))
        else:
            inputs.append(w)

    basic = pyzx_circ if already_basic else pyzx_circ.to_basic_gates()
    for g in basic.gates:
        gname = getattr(g, "name", type(g).__name__).upper()
        if gname == "HAD":
            ops.append(LMOp(kind="H", wire=wires[g.target]))
        elif gname in ("CNOT", "CX"):
            ops.append(LMOp(kind="CX", wire=wires[g.control], other=wires[g.target]))
        elif gname == "CZ":
            ops.append(LMOp(kind="CZ", wire=wires[g.control], other=wires[g.target]))
        elif gname == "SWAP":
            wa, wb = wires[g.control], wires[g.target]
            ops.append(LMOp(kind="CX", wire=wa, other=wb))
            ops.append(LMOp(kind="CX", wire=wb, other=wa))
            ops.append(LMOp(kind="CX", wire=wa, other=wb))
        elif gname in ("ZPHASE", "T", "S", "Z"):
            p = _coerce_pi_fraction(getattr(g, "phase", 1))
            if p != 0:
                ops.append(LMOp(kind="Z", wire=wires[g.target], phase=AffinePhase(offset=p)))
        elif gname in ("XPHASE", "NOT", "X", "SX"):
            p = _coerce_pi_fraction(getattr(g, "phase", 1))
            if p != 0:
                ops.append(LMOp(kind="X", wire=wires[g.target], phase=AffinePhase(offset=p)))
        else:
            raise ValueError(f"Unsupported PyZX gate in from_pyzx_circuit: {g!r}")

    return LinearMapCircuit(
        inputs=tuple(inputs),
        ops=tuple(ops),
        outputs=wires,
        regime="isometry" if init_zero_set else "auto",
    )


def to_pyzx_circuit(
    circ: LinearMapCircuit,
    *,
    skip_validate: bool = False,
) -> zx.Circuit:
    """Convert a pure unitary LinearMapCircuit island into a PyZX Circuit."""
    if not skip_validate:
        validate_linear_map_circuit(circ)

    if len(circ.inputs) != len(circ.outputs) or set(circ.inputs) != set(circ.outputs):
        raise ValueError(
            "to_pyzx_circuit requires a pure unitary circuit with identical input and output wire sets"
        )
    if circ.classical_outputs:
        raise ValueError("to_pyzx_circuit does not support classical outputs")

    n = len(circ.inputs)
    w_to_idx: Dict[str, int] = {w: i for i, w in enumerate(circ.inputs)}
    c = zx.Circuit(n)

    for op in circ.ops:
        if op.cond is not None:
            if op.cond.is_const():
                if op.cond.const == 0:
                    continue
            else:
                raise ValueError(f"to_pyzx_circuit does not support conditional op: {op!r}")
        if not op.phase.is_const():
            raise ValueError(f"to_pyzx_circuit does not support classical phase op: {op!r}")

        kind = op.kind
        if kind == "H":
            c.add_gate("HAD", w_to_idx[op.wire])
        elif kind == "CX":
            c.add_gate("CNOT", w_to_idx[op.wire], w_to_idx[op.other])
        elif kind == "CZ":
            c.add_gate("CZ", w_to_idx[op.wire], w_to_idx[op.other])
        elif kind == "Z":
            p = op.phase.offset % 2
            q = w_to_idx[op.wire]
            if p == 0:
                continue
            elif p == 1:
                c.add_gate("Z", q)
            elif p == Fraction(1, 2):
                c.add_gate("S", q)
            elif p == Fraction(3, 2):
                c.add_gate("S", q, adjoint=True)
            elif p == Fraction(1, 4):
                c.add_gate("T", q)
            elif p == Fraction(7, 4):
                c.add_gate("T", q, adjoint=True)
            else:
                c.add_gate("ZPhase", q, phase=p)
        elif kind == "X":
            p = op.phase.offset % 2
            q = w_to_idx[op.wire]
            if p == 0:
                continue
            elif p == 1:
                c.add_gate("NOT", q)
            else:
                c.add_gate("XPhase", q, phase=p)
        else:
            raise ValueError(f"to_pyzx_circuit only supports unitary gates (Z/X/H/CX/CZ), got {kind!r}")

    # Realize any output wire permutation via SWAPs
    if circ.outputs != circ.inputs:
        cur_order = list(circ.inputs)
        pos_of = {w: i for i, w in enumerate(cur_order)}
        for target_pos, desired_w in enumerate(circ.outputs):
            cur_pos = pos_of[desired_w]
            if cur_pos != target_pos:
                other_w = cur_order[target_pos]
                c.add_gate("SWAP", target_pos, cur_pos)
                cur_order[target_pos], cur_order[cur_pos] = desired_w, other_w
                pos_of[desired_w] = target_pos
                pos_of[other_w] = cur_pos

    return c


# ---------------------------------------------------------------------------
# 5. Resource Metrics Calculator: compute_stats
# ---------------------------------------------------------------------------

def compute_stats(circ: LinearMapCircuit) -> Dict[str, Any]:
    """Compute exact quantum + dynamic + causal + hardware-cycle metrics in O(|ops|).

    Hardware cycle latencies: d_1Q = 1, d_2Q = 2, d_meas/reset = 5, tau_ff = 2.
    """
    cnot_count = 0
    cz_count = 0
    single_qubit = 0
    t_count = 0          # all non-Clifford rotations where (offset * 2).denominator != 1
    exact_t_count = 0    # exact odd multiples of pi/4 (offset.denominator == 4)
    meas_count = 0
    post_count = 0
    discard_count = 0
    prep_count = 0
    feedforward_ops = 0

    # Greedy qubit-reuse tracker for peak_qubits & reset_equiv_count
    live_count = len(circ.inputs)
    peak_qubits = live_count
    free_pool = 0
    reset_equiv_count = 0

    # Causal DAG timestamps
    w_causal: Dict[str, int] = {w: 0 for w in circ.inputs}
    w_2q: Dict[str, int] = {w: 0 for w in circ.inputs}
    w_hw: Dict[str, int] = {w: 0 for w in circ.inputs}
    born_hw: Dict[str, int] = {w: 0 for w in circ.inputs}
    died_hw: Dict[str, int] = {}
    # Deferred just-in-time birth for unconditioned ancilla preparations (PZ/PX + leading 1Q ops)
    # so multi-round QEC ancillas are allocated when first entangled rather than all at t=0.
    prep_pending: Dict[str, Tuple[int, int]] = {}

    bit_causal: Dict[str, int] = {}
    bit_2q: Dict[str, int] = {}
    bit_hw: Dict[str, int] = {}

    max_causal = 0
    max_2q = 0
    max_hw = 0

    _D_1Q = 1
    _D_2Q = 2
    _D_MEAS_RESET = 5
    _TAU_FF = 2

    for op in circ.ops:
        kind = op.kind
        ph = op.phase
        cond = op.cond

        # Classical dependencies
        has_ff = bool(ph.bits) or bool(ph.sign_bits) or (cond is not None and bool(cond.bits))
        if has_ff:
            feedforward_ops += 1
            c_c = 0
            c_2 = 0
            c_h = 0
            for b in ph.bits:
                if bit_causal[b] > c_c:
                    c_c = bit_causal[b]
                if bit_2q[b] > c_2:
                    c_2 = bit_2q[b]
                if bit_hw[b] + _TAU_FF > c_h:
                    c_h = bit_hw[b] + _TAU_FF
            for b in ph.sign_bits:
                if bit_causal[b] > c_c:
                    c_c = bit_causal[b]
                if bit_2q[b] > c_2:
                    c_2 = bit_2q[b]
                if bit_hw[b] + _TAU_FF > c_h:
                    c_h = bit_hw[b] + _TAU_FF
            if cond is not None:
                for b in cond.bits:
                    if bit_causal[b] > c_c:
                        c_c = bit_causal[b]
                    if bit_2q[b] > c_2:
                        c_2 = bit_2q[b]
                    if bit_hw[b] + _TAU_FF > c_h:
                        c_h = bit_hw[b] + _TAU_FF
        else:
            c_c = 0
            c_2 = 0
            c_h = 0

        # Non-Clifford / exact T accounting on phase-carrying ops
        if kind in ("Z", "X", "PZ", "PX", "POST_Z", "POST_X"):
            off = ph.offset
            if off.denominator > 2:
                t_count += 1
                if off.denominator == 4:
                    exact_t_count += 1

        if kind in ("PZ", "PX"):
            prep_count += 1
            if free_pool > 0:
                free_pool -= 1
                reset_equiv_count += 1
            live_count += 1
            if live_count > peak_qubits:
                peak_qubits = live_count

            # Initial |0> prep with no deps has 0 latency; non-zero phase or PX or FF takes 1Q cycle
            dur_c = 0 if (kind == "PZ" and ph.is_zero() and not has_ff) else 1
            dur_h = 0 if (kind == "PZ" and ph.is_zero() and not has_ff) else _D_1Q
            end_c = c_c + dur_c
            end_2 = c_2
            end_h = c_h + dur_h
            w_causal[op.wire] = end_c
            w_2q[op.wire] = end_2
            w_hw[op.wire] = end_h
            if has_ff:
                born_hw[op.wire] = c_h
            else:
                born_hw[op.wire] = c_h
                prep_pending[op.wire] = (c_h, dur_h)
            if end_c > max_causal:
                max_causal = end_c
            if end_2 > max_2q:
                max_2q = end_2
            if end_h > max_hw:
                max_hw = end_h

        elif kind in ("RESET_Z", "RESET_X"):
            reset_equiv_count += 1
            t_start_h = max(w_hw[op.wire], c_h)
            if op.wire in prep_pending:
                pc_h, pdur_h = prep_pending.pop(op.wire)
                born_hw[op.wire] = max(pc_h, t_start_h - pdur_h)
            end_c = max(w_causal[op.wire], c_c) + 1
            end_2 = max(w_2q[op.wire], c_2)
            end_h = t_start_h + _D_MEAS_RESET
            died_hw[op.wire] = end_h
            w_causal[op.other] = end_c
            w_2q[op.other] = end_2
            w_hw[op.other] = end_h
            born_hw[op.other] = end_h
            if end_c > max_causal:
                max_causal = end_c
            if end_2 > max_2q:
                max_2q = end_2
            if end_h > max_hw:
                max_hw = end_h

        elif kind in ("MZ", "MX"):
            meas_count += 1
            live_count -= 1
            free_pool += 1
            t_start_h = max(w_hw[op.wire], c_h)
            if op.wire in prep_pending:
                pc_h, pdur_h = prep_pending.pop(op.wire)
                born_hw[op.wire] = max(pc_h, t_start_h - pdur_h)
            end_c = max(w_causal[op.wire], c_c) + 1
            end_2 = max(w_2q[op.wire], c_2)
            end_h = t_start_h + _D_MEAS_RESET
            died_hw[op.wire] = end_h
            bit_causal[op.other] = end_c
            bit_2q[op.other] = end_2
            bit_hw[op.other] = end_h
            if end_c > max_causal:
                max_causal = end_c
            if end_2 > max_2q:
                max_2q = end_2
            if end_h > max_hw:
                max_hw = end_h

        elif kind in ("POST_Z", "POST_X"):
            post_count += 1
            live_count -= 1
            free_pool += 1
            t_start_h = max(w_hw[op.wire], c_h)
            if op.wire in prep_pending:
                pc_h, pdur_h = prep_pending.pop(op.wire)
                born_hw[op.wire] = max(pc_h, t_start_h - pdur_h)
            end_c = max(w_causal[op.wire], c_c) + 1
            end_2 = max(w_2q[op.wire], c_2)
            end_h = t_start_h + _D_MEAS_RESET
            died_hw[op.wire] = end_h
            if end_c > max_causal:
                max_causal = end_c
            if end_2 > max_2q:
                max_2q = end_2
            if end_h > max_hw:
                max_hw = end_h

        elif kind == "DISCARD":
            discard_count += 1
            live_count -= 1
            free_pool += 1
            if op.wire in prep_pending:
                pc_h, pdur_h = prep_pending.pop(op.wire)
                born_hw[op.wire] = max(pc_h, w_hw[op.wire] - pdur_h)
            died_hw[op.wire] = w_hw[op.wire]

        elif kind in ("Z", "X"):
            if ph.is_zero() and cond is None:
                continue
            single_qubit += 1
            t_start_h = max(w_hw[op.wire], c_h)
            if op.wire in prep_pending:
                pc_h, pdur_h = prep_pending[op.wire]
                if has_ff:
                    prep_pending.pop(op.wire)
                    born_hw[op.wire] = max(pc_h, t_start_h - pdur_h)
                else:
                    prep_pending[op.wire] = (pc_h, pdur_h + _D_1Q)
            end_c = max(w_causal[op.wire], c_c) + 1
            end_2 = max(w_2q[op.wire], c_2)
            end_h = t_start_h + _D_1Q
            w_causal[op.wire] = end_c
            w_2q[op.wire] = end_2
            w_hw[op.wire] = end_h
            if end_c > max_causal:
                max_causal = end_c
            if end_2 > max_2q:
                max_2q = end_2
            if end_h > max_hw:
                max_hw = end_h

        elif kind == "H":
            single_qubit += 1
            t_start_h = max(w_hw[op.wire], c_h)
            if op.wire in prep_pending:
                pc_h, pdur_h = prep_pending[op.wire]
                if has_ff:
                    prep_pending.pop(op.wire)
                    born_hw[op.wire] = max(pc_h, t_start_h - pdur_h)
                else:
                    prep_pending[op.wire] = (pc_h, pdur_h + _D_1Q)
            end_c = max(w_causal[op.wire], c_c) + 1
            end_2 = max(w_2q[op.wire], c_2)
            end_h = t_start_h + _D_1Q
            w_causal[op.wire] = end_c
            w_2q[op.wire] = end_2
            w_hw[op.wire] = end_h
            if end_c > max_causal:
                max_causal = end_c
            if end_2 > max_2q:
                max_2q = end_2
            if end_h > max_hw:
                max_hw = end_h

        elif kind in ("CX", "CZ"):
            if kind == "CX":
                cnot_count += 1
            else:
                cz_count += 1
            t_start_h = max(w_hw[op.wire], w_hw[op.other], c_h)
            for _qw in (op.wire, op.other):
                if _qw in prep_pending:
                    pc_h, pdur_h = prep_pending.pop(_qw)
                    born_hw[_qw] = max(pc_h, t_start_h - pdur_h)
            end_c = max(w_causal[op.wire], w_causal[op.other], c_c) + 1
            end_2 = max(w_2q[op.wire], w_2q[op.other], c_2) + 1
            end_h = t_start_h + _D_2Q
            w_causal[op.wire] = w_causal[op.other] = end_c
            w_2q[op.wire] = w_2q[op.other] = end_2
            w_hw[op.wire] = w_hw[op.other] = end_h
            if end_c > max_causal:
                max_causal = end_c
            if end_2 > max_2q:
                max_2q = end_2
            if end_h > max_hw:
                max_hw = end_h

    # Wire-integrated spacetime volume in hardware cycles AND schedule-consistent
    # concurrent peak qubits under the ASAP parallel schedule (so 2*G_2Q <= D_2Q * peak_qubits
    # holds identically, avoiding sequential-vs-parallel accounting mismatches).
    spacetime_volume = 0
    _par_events: List[Tuple[int, int]] = []
    _zero_dur_at: Dict[int, int] = {}
    for w, t_born in born_hw.items():
        t_die = died_hw.get(w, max_hw + 1)
        if t_die > t_born:
            spacetime_volume += min(t_die, max_hw) - t_born
            _par_events.append((t_born, 1))
            _par_events.append((t_die, -1))
        else:
            _zero_dur_at[t_born] = _zero_dur_at.get(t_born, 0) + 1
    # Sort deaths (-1) before births (+1) at equal timestamps so in-place RESET_Z/RESET_X
    # and immediate post-measurement physical qubit reuse do not double-count a single qubit.
    _par_events.sort(key=lambda ev: (ev[0], ev[1]))
    _cur_par = 0
    peak_qubits_parallel = len(circ.inputs)
    _idx_ev = 0
    _n_ev = len(_par_events)
    _all_times = sorted({ev[0] for ev in _par_events} | set(_zero_dur_at.keys()))
    for _t in _all_times:
        while _idx_ev < _n_ev and _par_events[_idx_ev][0] == _t and _par_events[_idx_ev][1] < 0:
            _cur_par += _par_events[_idx_ev][1]
            _idx_ev += 1
        while _idx_ev < _n_ev and _par_events[_idx_ev][0] == _t:
            _cur_par += _par_events[_idx_ev][1]
            _idx_ev += 1
        _live_here = _cur_par + _zero_dur_at.get(_t, 0)
        if _live_here > peak_qubits_parallel:
            peak_qubits_parallel = _live_here
    peak_qubits_sequential = peak_qubits
    peak_qubits = peak_qubits_parallel

    two_qubit = cnot_count + cz_count
    total_quantum_gates = two_qubit + single_qubit

    return {
        "two_qubit": two_qubit,
        "cnot_count": cnot_count,
        "cz_count": cz_count,
        "t_count": t_count,
        "exact_t_count": exact_t_count,
        "non_clifford": t_count,
        "single_qubit": single_qubit,
        "total_quantum_gates": total_quantum_gates,
        "depth_causal": max_causal,
        "depth_2q": max_2q,
        "depth_hw": max_hw,
        "meas_count": meas_count,
        "post_count": post_count,
        "discard_count": discard_count,
        "prep_count": prep_count,
        "reset_equiv_count": reset_equiv_count,
        "feedforward_ops": feedforward_ops,
        "peak_qubits": peak_qubits,
        "peak_qubits_sequential": peak_qubits_sequential,
        "spacetime_volume": spacetime_volume,
        "num_inputs": len(circ.inputs),
        "num_outputs": len(circ.outputs),
        "num_classical_outputs": len(circ.classical_outputs),
        "num_ops": len(circ.ops),
    }


# ---------------------------------------------------------------------------
# 6. Sparse Adjacency-List ZX Diagram: LinearMapZXDiagram, circuit_to_zx, zx_to_circuit
# ---------------------------------------------------------------------------

class LinearMapZXDiagram:
    """Fast O(|V| + |E|) sparse adjacency-list ZX diagram with exact scalar and SSA wire paths.

    Vertex types:
      - "B_IN":    quantum input boundary (degree 1)
      - "B_OUT":   quantum output boundary (degree 1)
      - "Z":       Z-spider (carries AffinePhase; degree-1 start = PX, degree-1 end = POST_X)
      - "X":       X-spider (carries AffinePhase; degree-1 start = PZ, degree-1 end = POST_Z)
      - "GROUND":  discard / partial trace node (degree 1)
      - "MEAS_Z":  Z-basis measurement effect defining `bit_name[v]` (degree 1)
      - "MEAS_X":  X-basis measurement effect defining `bit_name[v]` (degree 1)
      - "H_COND":  classically conditioned Hadamard gate (degree 2)

    Edge types in `adj[u][v]`:
      - "S": simple edge
      - "H": Hadamard edge
    """

    __slots__ = (
        "_next_vid",
        "vtype",
        "phase",
        "cond",
        "bit_name",
        "wire_of",
        "adj",
        "wire_paths",
        "inputs",
        "outputs",
        "classical_outputs",
        "classical_map",
        "scalar",
        "regime",
        "metadata",
    )

    def __init__(
        self,
        *,
        inputs: Tuple[str, ...] = (),
        outputs: Tuple[str, ...] = (),
        classical_outputs: Tuple[str, ...] = (),
        classical_map: Optional[Dict[str, AffineBit]] = None,
        scalar: LinearMapScalar = LinearMapScalar(),
        regime: str = "auto",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._next_vid: int = 0
        self.vtype: Dict[int, str] = {}
        self.phase: Dict[int, AffinePhase] = {}
        self.cond: Dict[int, Optional[AffineBit]] = {}
        self.bit_name: Dict[int, str] = {}
        self.wire_of: Dict[int, str] = {}
        self.adj: Dict[int, Dict[int, str]] = {}
        self.wire_paths: Dict[str, List[int]] = {}
        self.inputs: Tuple[str, ...] = tuple(inputs)
        self.outputs: Tuple[str, ...] = tuple(outputs)
        self.classical_outputs: Tuple[str, ...] = tuple(classical_outputs)
        self.classical_map: Dict[str, AffineBit] = dict(classical_map) if classical_map else {}
        self.scalar: LinearMapScalar = scalar
        self.regime: str = regime
        self.metadata: Dict[str, Any] = dict(metadata) if metadata else {}

    def add_vertex(
        self,
        vtype: str,
        *,
        phase: AffinePhase = AffinePhase(),
        cond: Optional[AffineBit] = None,
        bit_name: str = "",
        wire: str = "",
    ) -> int:
        vid = self._next_vid
        self._next_vid += 1
        self.vtype[vid] = vtype
        self.phase[vid] = phase
        self.cond[vid] = cond
        if bit_name:
            self.bit_name[vid] = bit_name
        self.wire_of[vid] = wire
        self.adj[vid] = {}
        return vid

    def remove_vertex(self, v: int) -> None:
        nbrs = list(self.adj[v].keys())
        for u in nbrs:
            del self.adj[u][v]
        del self.adj[v]
        del self.vtype[v]
        del self.phase[v]
        del self.cond[v]
        self.bit_name.pop(v, None)
        self.wire_of.pop(v, None)

    def add_edge(self, u: int, v: int, etype: str = "S") -> None:
        if u == v:
            raise ValueError(f"Self-loop not supported in simple adjacency map on vertex {u}")
        self.adj[u][v] = etype
        self.adj[v][u] = etype

    def remove_edge(self, u: int, v: int) -> None:
        self.adj[u].pop(v, None)
        self.adj[v].pop(u, None)

    def toggle_edge(self, u: int, v: int, etype: str = "H") -> None:
        if v in self.adj[u]:
            self.remove_edge(u, v)
        else:
            self.add_edge(u, v, etype)

    def edge_type(self, u: int, v: int) -> Optional[str]:
        return self.adj[u].get(v)

    def neighbors(self, v: int) -> Dict[int, str]:
        return self.adj[v]

    def degree(self, v: int) -> int:
        return len(self.adj[v])

    def num_vertices(self) -> int:
        return len(self.vtype)

    def num_edges(self) -> int:
        return sum(len(nbrs) for nbrs in self.adj.values()) // 2

    def clone(self) -> "LinearMapZXDiagram":
        d = LinearMapZXDiagram(
            inputs=self.inputs,
            outputs=self.outputs,
            classical_outputs=self.classical_outputs,
            classical_map=dict(self.classical_map),
            scalar=self.scalar,
            regime=self.regime,
            metadata=dict(self.metadata),
        )
        d._next_vid = self._next_vid
        d.vtype = dict(self.vtype)
        d.phase = dict(self.phase)
        d.cond = dict(self.cond)
        d.bit_name = dict(self.bit_name)
        d.wire_of = dict(self.wire_of)
        d.adj = {u: dict(nbrs) for u, nbrs in self.adj.items()}
        d.wire_paths = {w: list(path) for w, path in self.wire_paths.items()}
        return d


def circuit_to_zx(circ: LinearMapCircuit) -> LinearMapZXDiagram:
    """Convert a LinearMapCircuit into a sparse LinearMapZXDiagram in O(|ops|) time."""
    validate_linear_map_circuit(circ)
    lowered = lower_resets(circ)

    diag = LinearMapZXDiagram(
        inputs=lowered.inputs,
        outputs=lowered.outputs,
        classical_outputs=lowered.classical_outputs,
        classical_map=lowered.classical_map,
        scalar=lowered.scalar,
        regime=lowered.regime,
        metadata=lowered.metadata,
    )

    wire_tail: Dict[str, int] = {}
    pending_h: Dict[str, bool] = {}

    for w in lowered.inputs:
        v = diag.add_vertex("B_IN", wire=w)
        wire_tail[w] = v
        pending_h[w] = False
        diag.wire_paths[w] = [v]

    def _append(w: str, v_new: int) -> None:
        prev = wire_tail[w]
        etype = "H" if pending_h[w] else "S"
        diag.add_edge(prev, v_new, etype)
        pending_h[w] = False
        wire_tail[w] = v_new
        diag.wire_paths[w].append(v_new)

    zero_ph = AffinePhase()

    for op in lowered.ops:
        kind = op.kind
        w = op.wire

        if kind == "PZ":
            v = diag.add_vertex("X", phase=op.phase, wire=w)
            diag.scalar = diag.scalar.mul_power2(-1)
            wire_tail[w] = v
            pending_h[w] = False
            diag.wire_paths[w] = [v]

        elif kind == "PX":
            v = diag.add_vertex("Z", phase=op.phase, wire=w)
            diag.scalar = diag.scalar.mul_power2(-1)
            wire_tail[w] = v
            pending_h[w] = False
            diag.wire_paths[w] = [v]

        elif kind == "Z":
            if op.phase.is_zero() and op.cond is None:
                continue
            v = diag.add_vertex("Z", phase=op.phase, cond=op.cond, wire=w)
            _append(w, v)

        elif kind == "X":
            if op.phase.is_zero() and op.cond is None:
                continue
            v = diag.add_vertex("X", phase=op.phase, cond=op.cond, wire=w)
            _append(w, v)

        elif kind == "H":
            if op.cond is None:
                pending_h[w] = not pending_h[w]
            else:
                v = diag.add_vertex("H_COND", cond=op.cond, wire=w)
                _append(w, v)

        elif kind == "CX":
            vc = diag.add_vertex("Z", phase=zero_ph, cond=op.cond, wire=w)
            vt = diag.add_vertex("X", phase=zero_ph, cond=op.cond, wire=op.other)
            _append(w, vc)
            _append(op.other, vt)
            diag.add_edge(vc, vt, "S")
            if op.cond is None:
                diag.scalar = diag.scalar.mul_power2(1)

        elif kind == "CZ":
            va = diag.add_vertex("Z", phase=zero_ph, cond=op.cond, wire=w)
            vb = diag.add_vertex("Z", phase=zero_ph, cond=op.cond, wire=op.other)
            _append(w, va)
            _append(op.other, vb)
            diag.add_edge(va, vb, "H")
            if op.cond is None:
                diag.scalar = diag.scalar.mul_power2(1)

        elif kind == "MZ":
            v = diag.add_vertex("MEAS_Z", bit_name=op.other, wire=w)
            _append(w, v)

        elif kind == "MX":
            v = diag.add_vertex("MEAS_X", bit_name=op.other, wire=w)
            _append(w, v)

        elif kind == "POST_Z":
            v = diag.add_vertex("X", phase=op.phase, wire=w)
            _append(w, v)
            diag.scalar = diag.scalar.mul_power2(-1)

        elif kind == "POST_X":
            v = diag.add_vertex("Z", phase=op.phase, wire=w)
            _append(w, v)
            diag.scalar = diag.scalar.mul_power2(-1)

        elif kind == "DISCARD":
            v = diag.add_vertex("GROUND", wire=w)
            _append(w, v)

    for w in lowered.outputs:
        v = diag.add_vertex("B_OUT", wire=w)
        _append(w, v)

    return diag


def zx_to_circuit(diag: LinearMapZXDiagram) -> LinearMapCircuit:
    """Deterministic O(|V| + |E|) wavefront readout from a LinearMapZXDiagram back to LinearMapCircuit."""
    wire_paths = diag.wire_paths
    vtype = diag.vtype
    phase = diag.phase
    cond = diag.cond
    bit_name = diag.bit_name
    adj = diag.adj
    wire_of = diag.wire_of

    # Identify path-local predecessors/successors and cross-wire neighbors per vertex
    rem_cross: Dict[int, Set[int]] = {}
    in_etype: Dict[int, str] = {}
    for w, path in wire_paths.items():
        plen = len(path)
        for pos, v in enumerate(path):
            local_nbrs: Set[int] = set()
            if pos > 0:
                prev_v = path[pos - 1]
                local_nbrs.add(prev_v)
                et = adj[prev_v].get(v)
                if et is None:
                    raise ValueError(f"Broken wire path on {w!r}: missing edge ({prev_v}, {v})")
                in_etype[v] = et
            if pos + 1 < plen:
                local_nbrs.add(path[pos + 1])
            rem_cross[v] = {u for u in adj[v] if u not in local_nbrs}

    idx: Dict[str, int] = {w: 0 for w in wire_paths}
    h_emitted: Dict[str, bool] = {w: False for w in wire_paths}
    wire_opened: Dict[str, bool] = {w: (w in diag.inputs) for w in wire_paths}
    phase_emitted: Dict[int, bool] = {}

    defined_bits: Set[str] = set()
    bit_waiters: Dict[str, List[str]] = {}

    ops: List[LMOp] = []
    out_scalar = diag.scalar

    ready: deque[str] = deque()
    in_queue: Set[str] = set()

    def _enqueue(w: str) -> None:
        if w not in in_queue and idx[w] < len(wire_paths[w]):
            in_queue.add(w)
            ready.append(w)

    # Seed worklist in deterministic order: inputs first, then remaining wires
    for w in diag.inputs:
        if w in wire_paths:
            _enqueue(w)
    for w in wire_paths:
        _enqueue(w)

    def _deps_ok(v: int, w: str) -> bool:
        ph = phase[v]
        c = cond[v]
        ok = True
        for b in ph.bits:
            if b not in defined_bits:
                bit_waiters.setdefault(b, []).append(w)
                ok = False
        for b in ph.sign_bits:
            if b not in defined_bits:
                bit_waiters.setdefault(b, []).append(w)
                ok = False
        if c is not None:
            for b in c.bits:
                if b not in defined_bits:
                    bit_waiters.setdefault(b, []).append(w)
                    ok = False
        return ok

    def _wake_bit(b: str) -> None:
        defined_bits.add(b)
        waiters = bit_waiters.pop(b, None)
        if waiters:
            for ww in waiters:
                _enqueue(ww)

    def _emit_2q(v: int, u: int) -> None:
        nonlocal out_scalar
        w_v = wire_of[v]
        w_u = wire_of[u]
        tv = vtype[v]
        tu = vtype[u]
        et = adj[v][u]
        c_op = cond[v] if cond[v] is not None else cond[u]
        if tv == "Z" and tu == "X" and et == "S":
            ops.append(LMOp(kind="CX", wire=w_v, other=w_u, cond=c_op))
        elif tv == "X" and tu == "Z" and et == "S":
            ops.append(LMOp(kind="CX", wire=w_u, other=w_v, cond=c_op))
        elif tv == "Z" and tu == "Z" and et == "H":
            ops.append(LMOp(kind="CZ", wire=w_v, other=w_u, cond=c_op))
        elif tv == "X" and tu == "X" and et == "H":
            ops.append(LMOp(kind="H", wire=w_v))
            ops.append(LMOp(kind="H", wire=w_u))
            ops.append(LMOp(kind="CZ", wire=w_v, other=w_u, cond=c_op))
            ops.append(LMOp(kind="H", wire=w_v))
            ops.append(LMOp(kind="H", wire=w_u))
        else:
            raise ValueError(
                f"Incompatible cross-wire edge ({v}:{tv} --{et}-- {u}:{tu}) in zx_to_circuit"
            )
        if c_op is None:
            out_scalar = out_scalar.mul_power2(-1)

    while ready:
        w = ready.popleft()
        in_queue.discard(w)
        path = wire_paths[w]

        while idx[w] < len(path):
            pos = idx[w]
            v = path[pos]
            vt = vtype[v]
            is_first = pos == 0
            is_last = pos == len(path) - 1

            # Step 1: Handle start-of-wire node (B_IN, PZ, PX)
            if is_first:
                if vt == "B_IN":
                    idx[w] = 1
                    h_emitted[w] = False
                    continue
                if not wire_opened[w]:
                    if vt not in ("X", "Z"):
                        raise ValueError(f"Wire {w!r} must start with B_IN, X (PZ), or Z (PX), got {vt!r}")
                    prep_kind = "PZ" if vt == "X" else "PX"
                    if not rem_cross[v]:
                        if not _deps_ok(v, w):
                            break
                        ops.append(LMOp(kind=prep_kind, wire=w, phase=phase[v]))
                        out_scalar = out_scalar.mul_power2(1)
                        wire_opened[w] = True
                        idx[w] = 1
                        h_emitted[w] = False
                        continue
                    else:
                        # Fused prep hub: open with 0 phase, then handle phase & cross-edges below
                        ops.append(LMOp(kind=prep_kind, wire=w, phase=AffinePhase()))
                        out_scalar = out_scalar.mul_power2(1)
                        wire_opened[w] = True

            # Step 2: Emit incoming Hadamard edge along wire before processing v
            if not is_first and not h_emitted[w]:
                if in_etype[v] == "H":
                    ops.append(LMOp(kind="H", wire=w))
                h_emitted[w] = True

            # Step 3: Terminal boundary / measurement / discard nodes
            if vt == "B_OUT":
                idx[w] = len(path)
                break
            if vt == "GROUND":
                ops.append(LMOp(kind="DISCARD", wire=w))
                idx[w] = len(path)
                break
            if vt == "MEAS_Z":
                b = bit_name[v]
                ops.append(LMOp(kind="MZ", wire=w, other=b))
                idx[w] = len(path)
                _wake_bit(b)
                break
            if vt == "MEAS_X":
                b = bit_name[v]
                ops.append(LMOp(kind="MX", wire=w, other=b))
                idx[w] = len(path)
                _wake_bit(b)
                break
            if vt == "H_COND":
                if not _deps_ok(v, w):
                    break
                ops.append(LMOp(kind="H", wire=w, cond=cond[v]))
                idx[w] = pos + 1
                h_emitted[w] = False
                continue

            # Step 4: Z or X spider (either POST_*, single-qubit gate, or 2Q hub)
            if vt not in ("Z", "X"):
                raise ValueError(f"Unsupported vertex type {vt!r} on wire {w!r}")

            # Pure terminal post-selection (no cross-wire edges)
            if is_last and not rem_cross[v]:
                if not _deps_ok(v, w):
                    break
                post_kind = "POST_Z" if vt == "X" else "POST_X"
                ops.append(LMOp(kind=post_kind, wire=w, phase=phase[v]))
                out_scalar = out_scalar.mul_power2(1)
                idx[w] = len(path)
                break

            # Emit vertex's own non-zero phase once deps are satisfied
            if not phase_emitted.get(v, False):
                ph = phase[v]
                if not ph.is_zero():
                    if not _deps_ok(v, w):
                        break
                    # If no cross-edges, preserve op.cond on this single-qubit gate
                    gate_cond = cond[v] if not rem_cross[v] else None
                    ops.append(LMOp(kind=vt, wire=w, phase=ph, cond=gate_cond))
                phase_emitted[v] = True

            # Emit any ready cross-wire 2Q gates incident to v
            if rem_cross[v]:
                if not _deps_ok(v, w):
                    break
                fired_any = False
                for u in list(rem_cross[v]):
                    w_u = wire_of[u]
                    pos_u = idx[w_u]
                    if pos_u >= len(wire_paths[w_u]) or wire_paths[w_u][pos_u] != u:
                        continue
                    # Ensure u's wire is opened, incoming H emitted, and phase ready
                    if pos_u == 0 and not wire_opened[w_u]:
                        _enqueue(w_u)
                        continue
                    if pos_u > 0 and not h_emitted[w_u]:
                        _enqueue(w_u)
                        continue
                    if not phase_emitted.get(u, False):
                        _enqueue(w_u)
                        continue
                    if not _deps_ok(u, w_u):
                        continue
                    _emit_2q(v, u)
                    rem_cross[v].remove(u)
                    rem_cross[u].remove(v)
                    fired_any = True
                    _enqueue(w_u)
                if rem_cross[v]:
                    # Still waiting on a partner wire
                    if not fired_any:
                        break
                    continue

            # All cross-edges of v resolved!
            if is_last:
                # Fused terminal post-select spider (phase already emitted)
                post_kind = "POST_Z" if vt == "X" else "POST_X"
                ops.append(LMOp(kind=post_kind, wire=w, phase=AffinePhase()))
                out_scalar = out_scalar.mul_power2(1)
                idx[w] = len(path)
                break

            idx[w] = pos + 1
            h_emitted[w] = False

    stuck = [w for w, path in wire_paths.items() if idx[w] < len(path)]
    if stuck:
        raise ValueError(
            f"zx_to_circuit deadlock (causal/2Q cycle or unresolved classical dependency) "
            f"on wires: {stuck[:10]}"
        )

    return LinearMapCircuit(
        inputs=diag.inputs,
        ops=tuple(ops),
        outputs=diag.outputs,
        classical_outputs=diag.classical_outputs,
        classical_map=dict(diag.classical_map),
        scalar=out_scalar,
        regime=diag.regime,
        metadata=dict(diag.metadata),
    )


__all__ = [
    "VALID_OP_KINDS",
    "VALID_REGIMES",
    "AffineBit",
    "AffinePhase",
    "LinearMapScalar",
    "LMOp",
    "LinearMapCircuit",
    "snap_angle_to_fraction",
    "validate_linear_map_circuit",
    "lower_resets",
    "from_qiskit",
    "to_qiskit",
    "from_pyzx_circuit",
    "to_pyzx_circuit",
    "compute_stats",
    "LinearMapZXDiagram",
    "circuit_to_zx",
    "zx_to_circuit",
]
