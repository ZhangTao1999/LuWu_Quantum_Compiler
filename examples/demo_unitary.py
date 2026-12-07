"""Demo: Unitary quantum circuit compilation with LuWu (G33).

Compiles small and medium scalable circuits, checks exact unitary equivalence on
small circuits (<= 10 qubits) and linear-time D(G, P) == 0 certification on all
circuits, and prints gate/depth reductions.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.scaling_generators import (
    build_approx_qft,
    build_cuccaro_adder,
    build_mod5_4,
    build_pauli_trotter,
    build_tof_n,
)
from luwu import HAS_NATIVE_BACKEND, compile_unitary, fast_unitary_equivalent


def main() -> None:
    backend_note = "C++11 native (_luwu_native)" if HAS_NATIVE_BACKEND else "pure-Python axiom-sandbox fallback"
    print(f"LuWu Unitary Compilation Demo (G33) | Backend: {backend_note}")
    print("-" * 92)
    print(
        f"{'Circuit':24s} {'Q':>4s}  {'T (in->out)':>14s}  {'2Q (in->out)':>14s}  "
        f"{'Depth (in->out)':>16s}  {'D=0':>4s}  {'Time(ms)':>8s}"
    )
    print("-" * 92)

    circuits = [
        ("mod5_4", build_mod5_4()),
        ("cuccaro_4 (10q)", build_cuccaro_adder(4)),
        ("tof_10 (19q)", build_tof_n(10)),
        ("pauli_trotter_20q", build_pauli_trotter(20, steps=2)),
        ("approx_qft_16q", build_approx_qft(16)),
    ]
    if HAS_NATIVE_BACKEND:
        circuits.append(("cuccaro_128 (258q)", build_cuccaro_adder(128)))
        circuits.append(("pauli_trotter_250q", build_pauli_trotter(250, steps=2)))

    for name, circ in circuits:
        res = compile_unitary(circ, gen=33)
        assert res["verified"], f"D=0 certification failed on {name}: {res.get('error')}"
        s0 = res["init_stats"]
        s1 = res["stats"]
        if s0.qubits <= 10:
            assert fast_unitary_equivalent(circ, res["circuit"]), f"Exact unitary check failed on {name}!"
        print(
            f"{name:24s} {s0.qubits:4d}  "
            f"{s0.basic_t_count:6d}->{s1.basic_t_count:<6d}  "
            f"{s0.basic_two_qubit:6d}->{s1.basic_two_qubit:<6d}  "
            f"{s0.depth:7d}->{s1.depth:<7d}  "
            f"{'PASS':>4s}  {res['elapsed_ms']:8.1f}"
        )

    print("-" * 92)
    if not HAS_NATIVE_BACKEND:
        print("Tip: Run `python scripts/build_native.py` (or `pip install -e .`) with a C++11 compiler")
        print("     to unlock the full G0..G33 native engine and multi-thousand-qubit speed.")


if __name__ == "__main__":
    main()
