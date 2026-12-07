"""Demo: General linear-map, non-unitary, and dynamic circuit compilation with LuWu (G6 & optional G7).

Compiles one representative benchmark from each of the five families (F1..F5):
  - F1: State preparation / isometry (Steane [[7,1,3]] encoder)
  - F2: Mid-circuit measurement & reset (Steane syndrome extraction)
  - F3: Dynamic feedforward & measurement-based uncomputation (Gidney 4-T MBU Toffoli)
  - F4: Post-selected non-unitary map (1D TFIM LCU block encoding)
  - F5: Active unitary-to-dynamic depth compression (8-qubit CNOT fanout, G6 vs optional G7)

Verifies exact linear-map / Choi-channel / causal equivalence on every circuit.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.linear_map_suite import build_linear_map_suite
from luwu import compile_linear_map, extract_verification_error


def main() -> None:
    selected = [
        ("f1_qec_enc_steane_7q", 6, False),
        ("f2_qec_steane_synd_r1_8q", 6, False),
        ("f3_mbu_gidney_toffoli_7q", 6, False),
        ("f4_lcu_tfim_4q", 6, False),
        ("f5_cnot_fanout_8q", 6, False),
        ("f5_cnot_fanout_8q", 7, True),
    ]
    needed = [name for name, _, _ in selected]
    suite = {entry["name"]: entry for entry in build_linear_map_suite(names=needed)}

    print("LuWu General Linear-Map Compilation Demo (G6 & Optional Active Dynamic G7)")
    print("-" * 112)
    print(
        f"{'Benchmark':28s} {'Gen':>4s} {'Family':17s}  {'T (in->out)':>11s}  "
        f"{'2Q (in->out)':>12s}  {'D2Q (in->out)':>13s}  {'Check':>14s}"
    )
    print("-" * 112)

    for name, gen_id, allow_dyn in selected:
        entry = suite[name]
        res = compile_linear_map(
            entry["circuit"],
            gen_id=gen_id,
            verify=True,
            max_exact_qubits=10,
            allow_active_dynamic=allow_dyn if gen_id == 7 else False,
        )
        assert res["verified"], f"Verification failed on {name} at G{gen_id}!"
        s0 = res["init_stats"]
        s1 = res["stats"]
        ver = res["verification"] or {}
        err = extract_verification_error(ver)
        chk = f"T{ver.get('tier', 3)} err={err:.1e}" if err is not None else f"T{ver.get('tier', 3)} causal OK"
        tag = f"G{gen_id}" + ("*" if gen_id == 7 else "")
        print(
            f"{name:28s} {tag:>4s} {entry['family']:17s}  "
            f"{s0['t_count']:4d}->{s1['t_count']:<4d}  "
            f"{s0['two_qubit']:5d}->{s1['two_qubit']:<5d}  "
            f"{s0['depth_2q']:5d}->{s1['depth_2q']:<5d}  "
            f"{chk:>14s}"
        )

    print("-" * 112)
    print("* G7 enables optional active ancilla/feedforward constant-depth compression on unitary inputs (F5).")


if __name__ == "__main__":
    main()
