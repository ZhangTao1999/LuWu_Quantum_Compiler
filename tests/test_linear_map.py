"""Unit tests for the LuWu general linear-map compiler (G0..G6 + optional G7)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.linear_map_suite import (
    build_linear_map_benchmark,
    build_linear_map_suite,
    list_linear_map_benchmarks,
)
from luwu import (
    LINEAR_MAP_GENERATIONS,
    compile_linear_map,
    verify_linear_map_trace,
)


def test_linear_map_generation_registry():
    assert set(LINEAR_MAP_GENERATIONS.keys()) == set(range(8))
    assert LINEAR_MAP_GENERATIONS[0]["tag"] == "G0"
    assert LINEAR_MAP_GENERATIONS[6]["tag"] == "G6"
    assert LINEAR_MAP_GENERATIONS[7]["tag"] == "G7"
    for gid, meta in LINEAR_MAP_GENERATIONS.items():
        assert meta["tag"] == f"G{gid}"


def test_linear_map_suite_counts():
    meta_all = list_linear_map_benchmarks()
    meta_small = list_linear_map_benchmarks(max_qubits=15)
    assert len(meta_all) == 64
    assert len(meta_small) == 33
    fam_counts = {}
    for e in meta_all:
        key = e["family"].split("_")[0]
        fam_counts[key] = fam_counts.get(key, 0) + 1
    assert fam_counts == {"F1": 14, "F2": 12, "F3": 14, "F4": 12, "F5": 12}

    f5 = build_linear_map_suite(family="F5")
    assert len(f5) == 12
    pytest.importorskip("qiskit")
    full = build_linear_map_suite()
    assert len(full) == 64


@pytest.mark.parametrize(
    "name",
    [
        "f1_qec_enc_513_5q",
        "f1_qec_enc_steane_7q",
        "f2_qec_rep_d3_r2_5q",
        "f2_open_stinespring_ampdamp_6q",
        "f3_semiclassical_qft_4q",
        "f3_mbu_gidney_toffoli_7q",
        "f4_lcu_tfim_4q",
        "f4_mbqc_pattern_4to2_6q",
        "f5_cnot_fanout_8q",
    ],
)
def test_compile_linear_map_g6_exact_and_trace_verified(name):
    circ = build_linear_map_benchmark(name)["circuit"]
    res = compile_linear_map(circ, gen_id=6, verify=True, max_exact_qubits=10)
    assert res["verified"] is True, f"Failed on {name}: {res.get('verification')}"
    assert res["gen_tag"] == "G6"

    audit = verify_linear_map_trace(circ, res["compiled_circuit"], res["trace"], max_exact_qubits=10)
    assert audit["verified"] is True
    assert audit["structural_ok"] is True
    assert audit["trace_valid"] is True


def test_compile_linear_map_g7_active_depth_compression():
    circ = build_linear_map_benchmark("f5_cnot_fanout_8q")["circuit"]

    res_g6 = compile_linear_map(circ, gen_id=6, verify=True, max_exact_qubits=10)
    res_g7 = compile_linear_map(
        circ,
        gen_id=7,
        verify=True,
        max_exact_qubits=10,
        allow_active_dynamic=True,
    )
    assert res_g6["verified"] is True
    assert res_g7["verified"] is True
    assert res_g7["stats"]["depth_2q"] < res_g6["stats"]["depth_2q"]
    assert res_g7["stats"]["depth_2q"] <= 3
