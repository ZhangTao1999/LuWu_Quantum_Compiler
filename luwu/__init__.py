"""LuWu: An Efficient, Universal and Scalable Quantum Circuit Optimizer based on the ZX-Calculus."""

__version__ = "2.0.0"

from .circuit_like import CircuitLikeReport, evaluate_circuit_likeness, readout_circuit
from .linear_map_compiler import (
    LINEAR_MAP_GENERATIONS,
    compile_linear_map,
    extract_verification_error,
    verify_linear_map_trace,
)
from .linear_map_ir import (
    AffineBit,
    AffinePhase,
    LinearMapCircuit,
    LinearMapScalar,
    LMOp,
    compute_stats,
    from_pyzx_circuit,
    to_pyzx_circuit,
    validate_linear_map_circuit,
)
from .linear_map_oracle import verify_equivalence, verify_structural_and_causal
from .metrics import CircuitStats, analyze_circuit, compute_reductions, fast_unitary_equivalent
from .unitary import HAS_NATIVE_BACKEND, UNITARY_GENERATIONS, compile_unitary

__all__ = [
    "__version__",
    # Unitary compiler (G0..G33, G33 = LuWu)
    "HAS_NATIVE_BACKEND",
    "UNITARY_GENERATIONS",
    "compile_unitary",
    # Non-unitary / general linear-map compiler (G0..G6 + optional G7)
    "LINEAR_MAP_GENERATIONS",
    "compile_linear_map",
    "verify_linear_map_trace",
    "extract_verification_error",
    # Linear-map IR & exact/structural verification
    "AffineBit",
    "AffinePhase",
    "LinearMapScalar",
    "LMOp",
    "LinearMapCircuit",
    "compute_stats",
    "validate_linear_map_circuit",
    "from_pyzx_circuit",
    "to_pyzx_circuit",
    "verify_equivalence",
    "verify_structural_and_causal",
    # Unitary metrics & D(G, P) == 0 certification
    "CircuitStats",
    "CircuitLikeReport",
    "analyze_circuit",
    "compute_reductions",
    "evaluate_circuit_likeness",
    "readout_circuit",
    "fast_unitary_equivalent",
]
