"""CLI to run LuWu on OpenQASM/QC unitary circuits or the 64-circuit general linear-map suite.

Examples:
  # Compile one or more OpenQASM / .qc unitary circuits at G33 (LuWu)
  python scripts/run_benchmark.py --qasm path/to/circuit.qasm --gen 33

  # Run LuWu on the built-in scalable unitary demo circuits
  python scripts/run_benchmark.py --unitary-demo --gen 33

  # Run LuWu on the 64-circuit non-unitary/dynamic suite (G0..G6 or optional G7)
  python scripts/run_benchmark.py --linear-map --gen 6
  python scripts/run_benchmark.py --linear-map --max-qubits 15 --gen 6
  python scripts/run_benchmark.py --linear-map --gen 7 --allow-active-dynamic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.linear_map_suite import build_linear_map_suite
from benchmarks.scaling_generators import get_demo_unitary_suite
from luwu import HAS_NATIVE_BACKEND, compile_linear_map, compile_unitary


def _agg_pct(in_sum: int, out_sum: int) -> float:
    return 100.0 * (in_sum - out_sum) / in_sum if in_sum > 0 else 0.0


def _run_unitary(paths: List[Path], demo: bool, gen: int, out_json: Path | None) -> None:
    items = []
    if demo:
        items.extend((b.name, b.circuit) for b in get_demo_unitary_suite())
    for p in paths:
        items.append((p.name, p))
    if not items:
        raise SystemExit("Pass --qasm <file>... or --unitary-demo for unitary compilation.")

    backend_label = "C++11 native" if HAS_NATIVE_BACKEND else "pure-Python fallback"
    print(f"[LuWu Unitary G{gen}] {len(items)} circuit(s) | backend={backend_label}")
    rows: List[Dict[str, Any]] = []
    totals = {"t_in": 0, "t_out": 0, "q2_in": 0, "q2_out": 0, "tot_in": 0, "tot_out": 0, "dep_in": 0, "dep_out": 0}
    n_ok = 0

    for name, src in items:
        res = compile_unitary(src, gen=gen)
        ok = bool(res["verified"])
        n_ok += int(ok)
        s0 = res["init_stats"]
        s1 = res["stats"] if ok else s0
        totals["t_in"] += s0.basic_t_count
        totals["t_out"] += s1.basic_t_count
        totals["q2_in"] += s0.basic_two_qubit
        totals["q2_out"] += s1.basic_two_qubit
        totals["tot_in"] += s0.basic_total_gates
        totals["tot_out"] += s1.basic_total_gates
        totals["dep_in"] += s0.depth
        totals["dep_out"] += s1.depth
        row = {
            "name": name,
            "qubits": s0.qubits,
            "gen": gen,
            "backend": res["backend"],
            "verified": ok,
            "elapsed_ms": float(res["elapsed_ms"]),
            "t_in": s0.basic_t_count,
            "t_out": s1.basic_t_count,
            "two_qubit_in": s0.basic_two_qubit,
            "two_qubit_out": s1.basic_two_qubit,
            "total_in": s0.basic_total_gates,
            "total_out": s1.basic_total_gates,
            "depth_in": s0.depth,
            "depth_out": s1.depth,
        }
        rows.append(row)
        print(
            f"  {name:26s} q={s0.qubits:4d}  "
            f"T:{s0.basic_t_count}->{s1.basic_t_count}  "
            f"2Q:{s0.basic_two_qubit}->{s1.basic_two_qubit}  "
            f"Dep:{s0.depth}->{s1.depth}  "
            f"D=0:{'OK' if ok else 'FAIL'}  {res['elapsed_ms']:.1f}ms"
        )

    r_t = _agg_pct(totals["t_in"], totals["t_out"])
    r_2q = _agg_pct(totals["q2_in"], totals["q2_out"])
    r_tot = _agg_pct(totals["tot_in"], totals["tot_out"])
    r_dep = _agg_pct(totals["dep_in"], totals["dep_out"])
    q_agg = 0.25 * (r_t + r_2q + r_tot + r_dep)
    print(f"Verified: {n_ok}/{len(items)} | Aggregate: R_T={r_t:+.2f}%  R_2Q={r_2q:+.2f}%  R_Tot={r_tot:+.2f}%  R_Dep={r_dep:+.2f}%  Q_agg={q_agg:+.2f}%")

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"mode": "unitary", "gen": gen, "rows": rows}, indent=2), encoding="utf-8")
    if n_ok < len(items):
        raise SystemExit(f"Verification failed on {len(items) - n_ok}/{len(items)} unitary circuit(s).")


def _run_linear_map(
    family: str | None,
    max_qubits: int | None,
    gen: int,
    allow_dyn: bool,
    verify: bool,
    out_json: Path | None,
) -> None:
    try:
        suite = build_linear_map_suite(family=family, max_qubits=max_qubits)
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("qiskit"):
            raise SystemExit(
                "Error: 4 F1 state-preparation benchmarks require optional dependency 'qiskit'.\n"
                "Install it with `pip install -e \".[benchmarks]\"`, or run families F2..F5 with core deps only "
                "(e.g. `python scripts/run_benchmark.py --linear-map --family F2 --gen 6`)."
            ) from exc
        raise
    max_q_label = "all" if max_qubits is None else str(max_qubits)
    filt = f"family={family or 'all'} | max_qubits={max_q_label}"
    if not suite:
        raise SystemExit(f"No linear-map benchmark circuits matched filter ({filt}); valid families are F1..F5.")
    print(f"[LuWu Linear-Map G{gen}] {len(suite)} circuit(s) | {filt} | verify={verify}")

    rows: List[Dict[str, Any]] = []
    totals = {"t_in": 0, "t_out": 0, "q2_in": 0, "q2_out": 0, "tot_in": 0, "tot_out": 0, "d2_in": 0, "d2_out": 0}
    n_ok = 0

    for entry in suite:
        res = compile_linear_map(
            entry["circuit"],
            gen_id=gen,
            verify=verify,
            allow_active_dynamic=(True if allow_dyn else None) if gen == 7 else False,
        )
        ok = True if not verify else bool(res["verified"])
        n_ok += int(ok)
        s0 = res["init_stats"]
        s1 = res["stats"] if ok else s0
        totals["t_in"] += int(s0["t_count"])
        totals["t_out"] += int(s1["t_count"])
        totals["q2_in"] += int(s0["two_qubit"])
        totals["q2_out"] += int(s1["two_qubit"])
        totals["tot_in"] += int(s0["total_quantum_gates"])
        totals["tot_out"] += int(s1["total_quantum_gates"])
        totals["d2_in"] += int(s0["depth_2q"])
        totals["d2_out"] += int(s1["depth_2q"])
        rows.append(
            {
                "name": entry["name"],
                "family": entry["family"],
                "qubits": entry["qubits"],
                "gen": gen,
                "verified": ok,
                "opt_elapsed_ms": float(res["opt_elapsed_ms"]),
                "verify_elapsed_ms": float(res["verify_elapsed_ms"]),
                "init": s0,
                "compiled": s1,
            }
        )
        print(
            f"  {entry['name']:34s} {entry['family']}  "
            f"T:{s0['t_count']}->{s1['t_count']}  "
            f"2Q:{s0['two_qubit']}->{s1['two_qubit']}  "
            f"D2Q:{s0['depth_2q']}->{s1['depth_2q']}  "
            f"{'OK' if ok else 'FAIL'}  {res['elapsed_ms']:.1f}ms"
        )

    r_t = _agg_pct(totals["t_in"], totals["t_out"])
    r_2q = _agg_pct(totals["q2_in"], totals["q2_out"])
    r_tot = _agg_pct(totals["tot_in"], totals["tot_out"])
    r_d2 = _agg_pct(totals["d2_in"], totals["d2_out"])
    q_agg = 0.25 * (r_t + r_2q + r_tot + r_d2)
    print(
        f"Verified: {n_ok}/{len(suite)} | "
        f"R_T={r_t:+.2f}%  R_2Q={r_2q:+.2f}%  R_Tot={r_tot:+.2f}%  R_D2Q={r_d2:+.2f}%  Q_agg={q_agg:+.2f}%"
    )
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"mode": "linear_map", "gen": gen, "rows": rows}, indent=2), encoding="utf-8")
    if verify and n_ok < len(suite):
        raise SystemExit(f"Verification failed on {len(suite) - n_ok}/{len(suite)} linear-map circuit(s).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run LuWu on unitary QASM circuits or the 64-circuit linear-map suite.")
    ap.add_argument("--qasm", type=Path, nargs="*", default=None, help="One or more .qasm / .qc circuit files.")
    ap.add_argument("--unitary-demo", action="store_true", help="Run built-in scalable unitary demo circuits.")
    ap.add_argument("--linear-map", action="store_true", help="Run the 64-circuit general linear-map suite.")
    ap.add_argument("--family", default=None, help="Optional linear-map family filter (F1..F5).")
    ap.add_argument("--max-qubits", type=int, default=None, help="Optional upper bound on linear-map circuit qubit count.")
    ap.add_argument("--gen", type=int, default=None, help="Generation index (unitary 0..33, linear-map 0..7).")
    ap.add_argument(
        "--allow-active-dynamic",
        action="store_true",
        help="Force G7 active dynamic compression across all families F1..F5 (with --gen 7, F5 is already enabled by default).",
    )
    ap.add_argument("--no-verify", action="store_true", help="Skip oracle verification on linear-map runs.")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = ap.parse_args()

    try:
        if args.linear_map:
            gen = 6 if args.gen is None else args.gen
            _run_linear_map(args.family, args.max_qubits, gen, args.allow_active_dynamic, not args.no_verify, args.out)
        else:
            gen = 33 if args.gen is None else args.gen
            qasm_paths = [] if args.qasm is None else list(args.qasm)
            use_demo = bool(args.unitary_demo or (args.qasm is None))
            _run_unitary(qasm_paths, use_demo, gen, args.out)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc


if __name__ == "__main__":
    main()
