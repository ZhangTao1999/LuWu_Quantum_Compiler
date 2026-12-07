"""LuWu unitary quantum circuit compiler (generations G0 through G33, with G33 = LuWu).

Uses the compiled C++11 native backend (`luwu._luwu_native`, built via
`python scripts/build_native.py` or `pip install -e .`) when available, executing
strictly inside the 11-rule C++11 subset of the 17-axiom ZX-calculus sandbox with
independent from-scratch trace replay and O(|V|+|E|) D(G, P) == 0 readout certification.

When the native C++11 extension has not been compiled yet, `compile_unitary`
transparently falls back to the pure-Python elementary-axiom sandbox engine
(unless `require_native=True` is passed).
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Union
import warnings

import pyzx as zx

from .atomic_kernel import (
    ALLOWED_ATOMIC_OPS,
    AtomicZXDiagram,
    verify_atomic_trace_and_readout,
)
from .metrics import analyze_circuit
from .python_engine import atomic_actions_pass

try:
    from . import _luwu_native as _native_mod  # type: ignore[attr-defined]
    HAS_NATIVE_BACKEND = True
except Exception as _native_exc:
    _native_mod = None
    HAS_NATIVE_BACKEND = False
    _pkg_dir = Path(__file__).resolve().parent
    if any(p.suffix in (".pyd", ".so") for p in _pkg_dir.glob("_luwu_native.*")):
        warnings.warn(
            f"Compiled `luwu._luwu_native` binary exists in {_pkg_dir.name}/ but failed to import "
            f"({_native_exc}). Falling back to pure-Python engine; rebuild with `python scripts/build_native.py`.",
            RuntimeWarning,
        )


# Maps public paper generation index G0..G33 onto the native C++11 engine's
# internal dispatch id (G0..G32 -> 0..32; G33 = LuWu -> 39).
_PAPER_TO_NATIVE_GEN: Dict[int, int] = {g: g for g in range(33)}
_PAPER_TO_NATIVE_GEN[33] = 39


UNITARY_GENERATIONS: Dict[int, Dict[str, str]] = {
    0: {"tag": "G0", "short": "Baseline: degree-2 spider simplification"},
    1: {"tag": "G1", "short": "+ Color normalization and phase sliding"},
    2: {"tag": "G2", "short": "+ Coupled Hopf and commuting wire fusion"},
    3: {"tag": "G3", "short": "+ Pauli leg-swap, JW CZ-ladder, bounded K2,2"},
    4: {"tag": "G4", "short": "+ Global Z/X phase teleportation"},
    5: {"tag": "G5", "short": "+ In-place sparse cycle check (CSR Kahn)"},
    6: {"tag": "G6", "short": "+ Ordered hub split and Hadamard push"},
    7: {"tag": "G7", "short": "+ 4-step atomic LComp and unbounded K2,2"},
    8: {"tag": "G8", "short": "+ Clifford simplification and two-pass readout"},
    9: {"tag": "G9", "short": "+ Chromatic ZZ orientation and Euler-H collapse"},
    10: {"tag": "G10", "short": "+ Clifford ZZ(pi/2, pi) cuts"},
    11: {"tag": "G11", "short": "+ Hub-agnostic K2,2 and mixed CZ cascades"},
    12: {"tag": "G12", "short": "+ Critical-path triple-schedule readout"},
    13: {"tag": "G13", "short": "+ Zero-SWAP bialgebra and interleaved Clifford collapse"},
    14: {"tag": "G14", "short": "+ Unified 3-to-2/1 CNOT/CZ conjugation"},
    15: {"tag": "G15", "short": "+ DSATUR chromatic orientation and Kahn-core contraction"},
    16: {"tag": "G16", "short": "+ Generalized LComp peel-and-unify"},
    17: {"tag": "G17", "short": "+ Exact 1Q-Clifford and H-migration"},
    18: {"tag": "G18", "short": "+ Zero-clone 6-stage synergy and VerifyWorkspace cache"},
    19: {"tag": "G19", "short": "+ Exact C1 reducer, Y-dual DP, and min-H cut"},
    20: {"tag": "G20", "short": "+ Dual-128-bit symplectic-Y phase teleportation"},
    21: {"tag": "G21", "short": "+ Run-aware 2Q closure, exact C2, and 3-body gadgets"},
    22: {"tag": "G22", "short": "+ 3Q cyclic phase-polynomial unlock and 4-CZ star DP"},
    23: {"tag": "G23", "short": "+ Dyadic Pauli tree and commuting-block merge"},
    24: {"tag": "G24", "short": "+ 3-frame gadget alignment and 3-ZZ triangle compression"},
    25: {"tag": "G25", "short": "+ Windowed GL(k, F2) CNOT synthesis and S_n 2-core SWAP"},
    26: {"tag": "G26", "short": "+ Kahn-core contraction, Huffman trees, and QFT H-push"},
    27: {"tag": "G27", "short": "+ Super-hub readout scheduling and Stage-4E synergy"},
    28: {"tag": "G28", "short": "+ Dense live-vertex engine and Readout v6"},
    29: {"tag": "G29", "short": "+ QSVT/HHL unwrap and exact QPBO min-H cut"},
    30: {"tag": "G30", "short": "+ Generalized hub commutation & parity closure"},
    31: {"tag": "G31", "short": "+ Commutation-aware GL(k, F2) (P=I) and QFT seam"},
    32: {"tag": "G32", "short": "+ Mode-B PMH GL(k, F2) synthesis and Stage-5 GL2 polish"},
    33: {"tag": "G33", "short": "LuWu: implementation-level C++11 acceleration of G32"},
}


def _sanitize_duplicate_qubit_gates(c: zx.Circuit, *, allow_drop_invalid: bool = False) -> zx.Circuit:
    """Fold algebraically valid degenerate gates (CCZ(a,b,a)->CZ, CZ(a,a)->Z,
    CPhase(a,a,p)->ZPhase(a,p), Tofolli(a,a,b)->CNOT).

    When ``allow_drop_invalid=True`` (used for public OpenQASM/.qc benchmark files
    such as QASMBench 3-SAT QAOA containing self-targeting CNOT/CRZ artifacts),
    invalid duplicate-wire gates (CNOT(a,a), Tofolli(a,b,a)) are dropped; on
    programmatic ``zx.Circuit`` inputs they are preserved so ``compile_unitary``
    cleanly rejects them with ``supported=False``.
    """
    clean = zx.Circuit(c.qubits)
    for gt in c.gates:
        gcls = type(gt).__name__
        gname = getattr(gt, "name", gcls).upper()
        if gcls == "CCZ" or gname == "CCZ":
            uniq = list(dict.fromkeys([gt.ctrl1, gt.ctrl2, gt.target]))
            if len(uniq) == 3:
                clean.add_gate(gt)
            elif len(uniq) == 2:
                clean.add_gate("CZ", uniq[0], uniq[1])
            elif len(uniq) == 1:
                clean.add_gate("Z", uniq[0])
        elif gcls in ("TOF", "Tofolli", "Toffoli") or gname in ("TOF", "TOFOLLI", "TOFFOLI"):
            if gt.ctrl1 == gt.ctrl2 and gt.ctrl1 != gt.target:
                clean.add_gate("CNOT", gt.ctrl1, gt.target)
            elif len({gt.ctrl1, gt.ctrl2, gt.target}) == 3:
                clean.add_gate(gt)
            elif not allow_drop_invalid:
                clean.add_gate(gt)
            else:
                warnings.warn(
                    f"Dropping physically invalid duplicate-qubit gate {gt} while parsing circuit file.",
                    RuntimeWarning,
                    stacklevel=3,
                )
        elif hasattr(gt, "control") and hasattr(gt, "target"):
            if gt.control != gt.target:
                clean.add_gate(gt)
            elif gcls == "SWAP" or gname == "SWAP":
                # SWAP(a, a) is the identity
                continue
            elif gcls == "CZ" or gname == "CZ":
                clean.add_gate("Z", gt.target)
            elif gcls == "CPhase" or gname == "CPHASE":
                p = Fraction(getattr(gt, "phase", 0)) % 2
                if p == 1:
                    clean.add_gate("Z", gt.target)
                elif p == Fraction(1, 2):
                    clean.add_gate("S", gt.target)
                elif p == Fraction(3, 2):
                    clean.add_gate("S", gt.target, adjoint=True)
                elif p == Fraction(1, 4):
                    clean.add_gate("T", gt.target)
                elif p == Fraction(7, 4):
                    clean.add_gate("T", gt.target, adjoint=True)
                elif p != 0:
                    clean.add_gate("ZPhase", gt.target, phase=p)
            elif not allow_drop_invalid:
                clean.add_gate(gt)
            else:
                warnings.warn(
                    f"Dropping physically invalid duplicate-qubit gate {gt} while parsing circuit file.",
                    RuntimeWarning,
                    stacklevel=3,
                )
        else:
            clean.add_gate(gt)
    return clean


def _find_invalid_duplicate_wire_gate(c: zx.Circuit) -> Optional[str]:
    """Return an error message if ``c`` contains a physically invalid duplicate-wire gate."""
    for gt in c.gates:
        gcls = type(gt).__name__
        if hasattr(gt, "ctrl1") and hasattr(gt, "ctrl2") and hasattr(gt, "target"):
            if len({gt.ctrl1, gt.ctrl2, gt.target}) < 3:
                return f"Invalid duplicate-qubit gate {gt}"
        elif hasattr(gt, "control") and hasattr(gt, "target"):
            if gt.control == gt.target:
                return f"Invalid duplicate-qubit gate {gt}"
    return None


_QASM_COMMENT_OR_STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/', re.DOTALL)


def _split_qasm_statements(qasm_text: str) -> List[str]:
    """Split OpenQASM 2.0 text into top-level statements respecting comments and `{...}` blocks."""
    # Strip // line comments and /* ... */ block comments in a single left-to-right lexical pass
    # while preserving quoted strings (prevents `// /*` from commenting out subsequent gates).
    cleaned = _QASM_COMMENT_OR_STRING_RE.sub(
        lambda m: m.group(0) if m.group(0).startswith('"') else "",
        qasm_text,
    )
    stmts: List[str] = []
    buf: List[str] = []
    brace_depth = 0
    in_string = False
    escaped = False
    for ch in cleaned:
        buf.append(ch)
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
            if brace_depth == 0:
                s = "".join(buf).strip()
                if s:
                    stmts.append(s)
                buf = []
        elif ch == ";" and brace_depth == 0:
            s = "".join(buf).strip()
            if s:
                stmts.append(s)
            buf = []
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def _parse_unitary_qasm_text(qasm_text: str) -> zx.Circuit:
    """Parse OpenQASM 2.0 for unitary optimization, stripping barriers and trailing measures.

    Raises a clear ValueError pointing to `compile_linear_map` if any reset, classical
    feedforward (`if`), or mid-circuit measurement followed by quantum gates appears
    (including inside custom `gate ... { ... }` bodies).
    """
    stmts = _split_qasm_statements(qasm_text)
    seen_measure = False
    kept_stmts: List[str] = []
    for stmt in stmts:
        low = stmt.lstrip().lower()
        if not low:
            continue
        if re.match(r"^(barrier|creg)\b", low):
            continue
        if re.match(r"^gate\b", low):
            brace_idx = low.find("{")
            if brace_idx >= 0:
                body_low = low[brace_idx:]
                m_bad = re.search(r"\b(reset|measure|if)\b", body_low)
                if m_bad:
                    raise ValueError(
                        f"Input OpenQASM custom `gate` definition contains non-unitary `{m_bad.group(1)}`; "
                        "use `luwu.compile_linear_map` for dynamic/non-unitary circuits."
                    )
        if re.match(r"^if\b", low):
            raise ValueError(
                "Input OpenQASM contains classical feedforward (`if`); "
                "use `luwu.compile_linear_map` for dynamic/non-unitary circuits."
            )
        if re.match(r"^reset\b", low):
            raise ValueError(
                "Input OpenQASM contains non-unitary `reset`; "
                "use `luwu.compile_linear_map` for dynamic/non-unitary circuits."
            )
        if re.match(r"^measure\b", low):
            seen_measure = True
            continue
        if seen_measure and not re.match(r"^(openqasm|include|qreg|gate|opaque)\b", low):
            raise ValueError(
                "Input OpenQASM contains mid-circuit measurement followed by quantum gates; "
                "use `luwu.compile_linear_map` for dynamic/non-unitary circuits."
            )
        if low.startswith("openqasm"):
            stmt = re.sub(r"(?i)^openqasm\b", "OPENQASM", stmt.lstrip())
        kept_stmts.append(stmt)
    if seen_measure:
        warnings.warn(
            "Stripped terminal OpenQASM `measure` statements before unitary compilation; "
            "use `luwu.compile_linear_map` to preserve measurement semantics.",
            RuntimeWarning,
            stacklevel=3,
        )
    c_raw = zx.Circuit.from_qasm("\n".join(kept_stmts))
    return _sanitize_duplicate_qubit_gates(c_raw, allow_drop_invalid=True).to_basic_gates()


def _coerce_circuit(circuit: Union[zx.Circuit, str, Path]) -> zx.Circuit:
    if isinstance(circuit, zx.Circuit):
        return _sanitize_duplicate_qubit_gates(circuit, allow_drop_invalid=False).to_basic_gates()
    if isinstance(circuit, Path):
        if not circuit.exists():
            raise FileNotFoundError(f"Circuit file not found: {circuit}")
        if circuit.suffix.lower() == ".qc":
            return _sanitize_duplicate_qubit_gates(
                zx.Circuit.from_qc_file(str(circuit)), allow_drop_invalid=True
            ).to_basic_gates()
        return _parse_unitary_qasm_text(circuit.read_text(encoding="utf-8", errors="ignore"))
    if isinstance(circuit, str):
        stripped = circuit.strip()
        low_s = stripped.lower()
        if (
            "openqasm" in low_s
            or "\n" in stripped
            or ";" in stripped
            or re.match(r"^(include|qreg|creg|gate|opaque)\b", low_s)
        ):
            return _parse_unitary_qasm_text(stripped)
        p = Path(stripped)
        if p.exists():
            return _coerce_circuit(p)
        if p.suffix.lower() in (".qasm", ".qc") or "/" in stripped or "\\" in stripped:
            raise FileNotFoundError(f"Circuit file not found: {p}")
        return _parse_unitary_qasm_text(stripped)
    raise TypeError(f"Expected pyzx.Circuit, OpenQASM string, or file Path; got {type(circuit).__name__}")


def compile_unitary(
    circuit: Union[zx.Circuit, str, Path],
    *,
    gen: int = 33,
    return_trace: bool = False,
    require_native: bool = False,
    allow_approx_phases: bool = False,
) -> Dict[str, Any]:
    """Compile a unitary quantum circuit with LuWu (G0..G33, default G33 = LuWu).

    Parameters
    ----------
    circuit:
        Input `pyzx.Circuit`, OpenQASM 2.0 string, or `.qasm` / `.qc` file path.
    gen:
        Cumulative generation index in `0..33` (default `33`, i.e., final LuWu).
    return_trace:
        If True, include the full elementary-axiom rewrite trace in the returned dict.
    require_native:
        If True, raise `RuntimeError` instead of falling back to Python when the
        C++11 native extension is not built.
    allow_approx_phases:
        If False (default), float-snapped phase overflow (`exact_phases=False`, when a
        rational phase denominator exceeds `2^60`) causes `verified` to be set to `False`.
        Pass `True` to allow float-snapped approximate phases to still report `verified=True`.

    Returns
    -------
    dict
        Result dictionary containing `circuit` (compiled `pyzx.Circuit`), `verified`
        (True iff independent trace replay, `D(G, P) == 0` certification, and exact phase
        arithmetic passed — or `allow_approx_phases=True`), `exact_phases` (True iff no
        rational denominator exceeded `2^60` during C++11 phase arithmetic; if False,
        intermediate phases were snapped to denominator `<= 10^9` and a `RuntimeWarning`
        is emitted), `backend` (`"cpp11_native"` or `"python_fallback"`), `gen`, `gen_tag`,
        `init_stats`, `stats`, `opt_elapsed_ms`, `verify_elapsed_ms`, `elapsed_ms`,
        `trace_length`, `op_counts`, and optional `trace`.
    """
    gen_int = int(gen)
    if gen_int not in _PAPER_TO_NATIVE_GEN:
        raise ValueError(f"Invalid gen={gen!r}; expected an integer in 0..33 (G0..G33).")

    circ = _coerce_circuit(circuit)
    init_stats = analyze_circuit(circ)

    dup_err = _find_invalid_duplicate_wire_gate(circ)
    if dup_err is not None:
        return {
            "supported": False,
            "backend": "cpp11_native" if _native_mod is not None else "python_fallback",
            "gen": gen_int,
            "gen_tag": UNITARY_GENERATIONS[gen_int]["tag"],
            "exact_phases": True,
            "verified": False,
            "replay_ok": False,
            "circuit": None,
            "init_stats": init_stats,
            "stats": init_stats,
            "opt_elapsed_ms": 0.0,
            "verify_elapsed_ms": 0.0,
            "elapsed_ms": 0.0,
            "trace_length": 0,
            "op_counts": {},
            "error": dup_err,
        }

    if _native_mod is not None:
        native_id = _PAPER_TO_NATIVE_GEN[gen_int]
        res = _native_mod.compile_and_verify_gen(circ, native_id, return_trace=bool(return_trace))
        res.setdefault("supported", True)
        res.setdefault("verified", False)
        res.setdefault("replay_ok", False)
        res.setdefault("exact_phases", True)
        res.setdefault("circuit", None)
        res.setdefault("opt_elapsed_ms", 0.0)
        res.setdefault("verify_elapsed_ms", 0.0)
        res.setdefault("elapsed_ms", 0.0)
        res.setdefault("trace_length", 0)
        res.setdefault("op_counts", {})
        if not res["supported"] and not res.get("error"):
            res["error"] = "Unsupported or malformed input circuit for native C++11 backend"
        if not res.get("exact_phases", True):
            warnings.warn(
                "C++11 phase denominator exceeded 2^60 and was snapped to denominator <= 10^9 "
                "(`exact_phases=False`).",
                RuntimeWarning,
                stacklevel=2,
            )
            if allow_approx_phases:
                if res.get("replay_ok") and res.get("circuit") is not None:
                    res["verified"] = True
                    res["error"] = None
            else:
                res["verified"] = False
                if not res.get("error"):
                    res["error"] = (
                        "C++11 phase denominator exceeded 2^60 (`exact_phases=False`); "
                        "pass allow_approx_phases=True to accept float-snapped phases."
                    )
        res["backend"] = "cpp11_native"
        res["gen"] = gen_int
        res["gen_tag"] = UNITARY_GENERATIONS[gen_int]["tag"]
        res["init_stats"] = init_stats
        res["stats"] = analyze_circuit(res["circuit"]) if res.get("circuit") is not None else init_stats
        return res

    if require_native:
        raise RuntimeError(
            "Native C++11 module `luwu._luwu_native` is not built. "
            "Build it with `python scripts/build_native.py` or `pip install -e .` "
            "(requires GCC or Clang C++11: g++ or clang++; e.g., Linux, macOS, WSL, or MinGW-w64)."
        )

    # Transparent pure-Python elementary-axiom sandbox fallback (generation-agnostic)
    warnings.warn(
        f"Native C++11 module `luwu._luwu_native` is unavailable; falling back to the "
        f"generation-agnostic pure-Python engine (requested gen=G{gen_int} is not reproduced in fallback mode). "
        f"Build the native engine with `python scripts/build_native.py` for full G0..G33 fidelity and speed.",
        RuntimeWarning,
        stacklevel=2,
    )
    t0 = time.perf_counter()
    diag = AtomicZXDiagram(circ.to_graph(), record_trace=True)
    atomic_actions_pass(diag)
    t_opt = (time.perf_counter() - t0) * 1000.0
    trace = diag.trace
    op_counts = Counter(op for op, _ in trace)
    illegal = [op for op in op_counts if op not in ALLOWED_ATOMIC_OPS]
    t1 = time.perf_counter()
    ver = verify_atomic_trace_and_readout(circ, trace)
    t_ver = (time.perf_counter() - t1) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    verified = (not illegal) and ver.verified and (ver.circuit is not None)
    out_circ = ver.circuit if verified else None
    out: Dict[str, Any] = {
        "supported": True,
        "backend": "python_fallback",
        "fallback_pass": "python_atomic_sandbox",
        "gen": gen_int,
        "requested_gen": gen_int,
        "effective_gen": None,
        "gen_tag": "python_fallback",
        "exact_phases": True,
        "verified": verified,
        "replay_ok": ver.trace_valid,
        "circuit": out_circ,
        "init_stats": init_stats,
        "stats": analyze_circuit(out_circ) if out_circ is not None else init_stats,
        "opt_elapsed_ms": t_opt,
        "verify_elapsed_ms": t_ver,
        "elapsed_ms": total_ms,
        "trace_length": len(trace),
        "op_counts": dict(op_counts),
        "error": f"Illegal ops {illegal}" if illegal else ver.error,
    }
    if return_trace:
        out["trace"] = trace
    return out


def compile_unitary_fast(
    pyzx_circ: zx.Circuit,
    *,
    gen: int = 33,
    require_exact_phases: bool = True,
) -> Optional[zx.Circuit]:
    """Zero-overhead native C++11 compilation for already-basic PyZX circuits.

    Calls `_luwu_native.compile_and_verify_gen` directly, skipping redundant
    `_coerce_circuit` conversion and both `analyze_circuit` metric passes.
    Returns the compiled `zx.Circuit` iff the native C++11 backend is available
    and `verified` is True (and `exact_phases` is True when `require_exact_phases=True`);
    otherwise returns `None`.
    """
    if _native_mod is None:
        return None
    gen_int = int(gen)
    if gen_int not in _PAPER_TO_NATIVE_GEN:
        raise ValueError(f"Invalid gen={gen!r}; expected an integer in 0..33 (G0..G33).")
    res = _native_mod.compile_and_verify_gen(
        pyzx_circ,
        _PAPER_TO_NATIVE_GEN[gen_int],
        return_trace=False,
    )
    ok_native = bool(res.get("verified", False)) or (
        (not require_exact_phases)
        and bool(res.get("replay_ok", False))
        and not res.get("exact_phases", True)
    )
    if ok_native:
        if require_exact_phases and not res.get("exact_phases", True):
            return None
        out_circ = res.get("circuit")
        if out_circ is not None:
            return out_circ
    return None


__all__ = [
    "HAS_NATIVE_BACKEND",
    "UNITARY_GENERATIONS",
    "compile_unitary",
    "compile_unitary_fast",
]
