"""Negative and adversarial regression tests for LuWu verifiers, ZX kernel, and IR adapters.

Verifies rejection of:
  1. Corrupted elementary rule traces and violated preconditions (unfuse duplicates,
     non-pi Hadamard removal, pi scalar removal, invalid bialgebra/lcomp).
  2. Non-circuit diagrams with D > 0 (causal cycles C > 0, incompatible edges E_inc > 0,
     uncovered spiders N_unc > 0).
  3. Sub-unit norm false positives in Tier 1, Tier 2 Choi, and Tier 2 dynamic Kraus oracles.
  4. Tier 3 SSA violations, causal cycles, and invalid regimes.
  5. Silent dropping of non-identity classical_map in to_qiskit(), and coarse float angle snapping.
"""
from __future__ import annotations

from fractions import Fraction
import math

import pytest
import pyzx as zx

from luwu import compile_unitary
from luwu.atomic_kernel import AtomicZXDiagram, verify_atomic_trace_and_readout
from luwu.circuit_like import evaluate_circuit_likeness
from luwu.linear_map_compiler import compile_linear_map
from luwu.linear_map_ir import (
    AffineBit,
    AffinePhase,
    LinearMapCircuit,
    LinearMapScalar,
    LMOp,
    from_qiskit,
    to_qiskit,
)
from luwu.linear_map_oracle import (
    verify_choi_exact,
    verify_deterministic_unitary_dynamic,
    verify_equivalence,
    verify_linear_map_exact,
    verify_structural_and_causal,
)
from luwu.metrics import circuit_to_unitary_fast


def _simple_cnot_circuit() -> zx.Circuit:
    c = zx.Circuit(2)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("T", 1)
    return c


def test_atomic_kernel_rejects_violated_preconditions_and_corrupted_trace() -> None:
    c = _simple_cnot_circuit()
    diag = AtomicZXDiagram(c.to_graph())
    z_nodes = [v for v in diag.vertices() if diag.type(v) == zx.VertexType.Z]
    assert z_nodes
    v0 = z_nodes[0]
    nbs = diag.neighbors(v0)
    assert nbs

    # 1. Duplicate neighbors in unfuse must fail atomically without mutating graph
    n_verts_before = diag.num_vertices()
    phase_before = diag.phase(v0)
    res = diag.unfuse(v0, Fraction(1, 4), [nbs[0], nbs[0]])
    assert res is None
    assert len(diag.trace) == 0
    assert diag.num_vertices() == n_verts_before
    assert diag.phase(v0) == phase_before

    # 2. Removing a non-Hadamard vertex via remove_hadamard fails cleanly
    assert not diag.remove_hadamard(v0)
    assert len(diag.trace) == 0

    # 3. Corrupted trace must be rejected by independent trace replay
    r_corrupt = verify_atomic_trace_and_readout(c, [("remove_node", (999999,))])
    assert not r_corrupt.verified and not r_corrupt.trace_valid

    r_badop = verify_atomic_trace_and_readout(c, [("nonexistent_rule", ())])
    assert not r_badop.verified and not r_badop.trace_valid


def test_atomic_kernel_add_cnots_near_input_boundary_preserves_tensor() -> None:
    c = zx.Circuit(2)
    c.add_gate("ZPhase", 0, phase=Fraction(1, 4))
    c.add_gate("ZPhase", 1, phase=Fraction(1, 4))
    diag = AtomicZXDiagram(c.to_graph())
    inputs = list(diag.inputs())
    nb0 = diag.neighbors(inputs[0])[0]
    nb1 = diag.neighbors(inputs[1])[0]
    created = diag.add_cnots(inputs[0], nb0, inputs[1], nb1)
    assert created is not None
    # Tensor evaluation must succeed without row <= 0 ValueError and preserve unitary
    assert zx.compare_tensors(c.to_graph().to_tensor(), diag.peek_graph_copy().to_tensor(), preserve_scalar=False)


def test_circuit_like_distance_rejects_cycle_and_uncovered_vertex() -> None:
    # Uncovered spider (degree-3 dead branch off wire 0) -> D > 0
    g = zx.Circuit(2).to_graph()
    in0, out0 = g.inputs()[0], g.outputs()[0]
    g.remove_edge(g.edge(in0, out0))
    v = g.add_vertex(zx.VertexType.Z, qubit=0, row=1)
    dangling = g.add_vertex(zx.VertexType.Z, qubit=0.5, row=1.5)
    g.add_edge((in0, v), zx.EdgeType.SIMPLE)
    g.add_edge((v, out0), zx.EdgeType.SIMPLE)
    g.add_edge((v, dangling), zx.EdgeType.SIMPLE)
    rep = evaluate_circuit_likeness(g)
    assert not rep.is_circuit_like and rep.distance > 0.0 and rep.n_uncovered >= 1

    # Causal cycle across two wires (C > 0) -> D > 0
    gc = zx.Graph()
    i0 = gc.add_vertex(zx.VertexType.BOUNDARY, qubit=0, row=0)
    i1 = gc.add_vertex(zx.VertexType.BOUNDARY, qubit=1, row=0)
    a0 = gc.add_vertex(zx.VertexType.Z, qubit=0, row=1)
    b0 = gc.add_vertex(zx.VertexType.X, qubit=0, row=2)
    a1 = gc.add_vertex(zx.VertexType.X, qubit=1, row=1)
    b1 = gc.add_vertex(zx.VertexType.Z, qubit=1, row=2)
    o0 = gc.add_vertex(zx.VertexType.BOUNDARY, qubit=0, row=3)
    o1 = gc.add_vertex(zx.VertexType.BOUNDARY, qubit=1, row=3)
    gc.set_inputs((i0, i1))
    gc.set_outputs((o0, o1))
    for u, w in [(i0, a0), (a0, b0), (b0, o0), (i1, a1), (a1, b1), (b1, o1)]:
        gc.add_edge((u, w), zx.EdgeType.SIMPLE)
    # Cross edges forming causal cycle: (a0 -> b1) and (a1 -> b0)
    gc.add_edge((a0, b1), zx.EdgeType.HADAMARD)
    gc.add_edge((a1, b0), zx.EdgeType.HADAMARD)
    rep_c = evaluate_circuit_likeness(gc)
    assert not rep_c.is_circuit_like and rep_c.distance > 0.0 and (rep_c.c_cycles >= 1 or rep_c.e_inc >= 1)


def test_oracle_rejects_sub_unit_norm_false_positives() -> None:
    # Tier 1: orthogonal maps (I vs X) scaled by sqrt(2)^-80 = 2^-40 (~9e-13) must be rejected
    tiny_scale = LinearMapScalar(power2=-80)
    c_id = LinearMapCircuit(inputs=("q0",), outputs=("q0",), ops=(), scalar=tiny_scale, regime="postselect")
    c_x = LinearMapCircuit(
        inputs=("q0",),
        outputs=("q0",),
        ops=(LMOp("X", "q0", phase=AffinePhase(Fraction(1, 1))),),
        scalar=tiny_scale,
        regime="postselect",
    )
    r_orth = verify_linear_map_exact(c_id, c_x, exact_scalar=False, atol=1e-10)
    assert not r_orth["equivalent"] and r_orth["rel_err"] > 0.9

    # Tier 1: 2x scalar mismatch at sub-unit norm must be rejected
    c_id_2x = LinearMapCircuit(inputs=("q0",), outputs=("q0",), ops=(), scalar=LinearMapScalar(power2=-78), regime="postselect")
    r_scale = verify_linear_map_exact(c_id, c_id_2x, exact_scalar=False, atol=1e-10)
    assert not r_scale["equivalent"] and r_scale["rel_norm_diff"] > 0.4

    # Tier 2 non-CPTP Choi: orthogonal maps scaled by sqrt(2)^-40 = 2^-20 (~9.5e-7) must be rejected
    sub_scale = LinearMapScalar(power2=-40)
    ch_id = LinearMapCircuit(inputs=("q0",), outputs=("q0",), ops=(), scalar=sub_scale, regime="postselect")
    ch_x = LinearMapCircuit(
        inputs=("q0",),
        outputs=("q0",),
        ops=(LMOp("X", "q0", phase=AffinePhase(Fraction(1, 1))),),
        scalar=sub_scale,
        regime="postselect",
    )
    r_choi = verify_choi_exact(ch_id, ch_x, check_cptp=False, atol=1e-10)
    assert not r_choi["equivalent"]

    # Tier 2 dynamic unitary: faulty small-weight branch (prob ~ 1e-22, ||K_1|| ~ 1e-11) must be rejected
    eps_frac = Fraction(1, 10**11)
    u_ref = LinearMapCircuit(inputs=("q0",), outputs=("q0",), ops=(), regime="isometry")
    dyn_faulty = LinearMapCircuit(
        inputs=("q0",),
        outputs=("q0",),
        ops=(
            LMOp("PZ", "a0"),
            LMOp("X", "a0", phase=AffinePhase(eps_frac)),
            LMOp("MZ", "a0", other="m0"),
            LMOp("X", "q0", phase=AffinePhase(Fraction(1, 1)), cond=AffineBit(0, frozenset({"m0"}))),
        ),
        classical_outputs=(),
        regime="dynamic_unitary",
    )
    r_dyn = verify_deterministic_unitary_dynamic(u_ref, dyn_faulty, atol=1e-10)
    assert not r_dyn["equivalent"] and r_dyn.get("reason") is None


def test_tier3_rejects_invalid_regime_and_causal_cycle() -> None:
    bad_regime = LinearMapCircuit(inputs=("q0",), outputs=("q0",), ops=(), regime="invalid_regime")
    r_reg = verify_structural_and_causal(bad_regime)
    assert not r_reg["valid"]

    # Use bit m0 before it is defined by MZ -> causal violation
    bad_causal = LinearMapCircuit(
        inputs=("q0",),
        outputs=(),
        ops=(
            LMOp("Z", "q0", phase=AffinePhase(Fraction(0), bits=frozenset({"m0"}))),
            LMOp("MZ", "q0", other="m0"),
        ),
        classical_outputs=("m0",),
        regime="cptp",
    )
    r_caus = verify_structural_and_causal(bad_causal)
    assert not r_caus["valid"]


def test_to_qiskit_preserves_classical_flip_and_rejects_unhandled_xor() -> None:
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit

    # 1. Single-bit flip absorbed into classical_map must round-trip faithfully
    qc_in = QuantumCircuit(1, 1)
    qc_in.x(0)
    qc_in.measure(0, 0)
    qc_in.reset(0)
    orig_ir = from_qiskit(qc_in)
    res = compile_linear_map(orig_ir, gen_id=5, verify=True)
    assert res["verified"]
    qc_out = to_qiskit(res["compiled_circuit"])
    rt_ir = from_qiskit(qc_out)
    chk = verify_equivalence(orig_ir, rt_ir, atol=1e-10)
    assert chk["equivalent"], f"Qiskit round-trip lost classical flip: {chk}"

    # 2. Multi-bit XOR classical_map cannot be exported silently
    xor_ir = LinearMapCircuit(
        inputs=("q0", "q1"),
        outputs=(),
        ops=(LMOp("MZ", "q0", other="m0"), LMOp("MZ", "q1", other="m1")),
        classical_outputs=("y0",),
        classical_map={"y0": AffineBit(0, frozenset({"m0", "m1"}))},
        regime="cptp",
    )
    with pytest.raises(ValueError, match="classical_map"):
        to_qiskit(xor_ir)


def test_affine_phase_float_snapping_precision() -> None:
    val = 1.0 / 3.0 + 5e-6
    ph = AffinePhase(val)
    err_rad = abs(float(ph.offset) * math.pi - val * math.pi)
    assert err_rad < 1e-10


def test_tier1_extreme_power2_underflow_and_mismatch() -> None:
    # Orthogonal maps with power2=-2200 must NOT underflow to 0 == 0 false positive
    tiny = LinearMapScalar(power2=-2200)
    c_id = LinearMapCircuit(inputs=("q0",), outputs=("q0",), ops=(), scalar=tiny, regime="postselect")
    c_x = LinearMapCircuit(
        inputs=("q0",),
        outputs=("q0",),
        ops=(LMOp("X", "q0", phase=AffinePhase(Fraction(1, 1))),),
        scalar=tiny,
        regime="postselect",
    )
    r_orth = verify_linear_map_exact(c_id, c_x, exact_scalar=False, atol=1e-10)
    assert not r_orth["equivalent"]
    # Identical circuits at power2=-2200 still verify equivalent
    r_same = verify_linear_map_exact(c_id, c_id, exact_scalar=True, atol=1e-10)
    assert r_same["equivalent"]
    # Vastly different power2 exponents on non-zero maps must be rejected
    c_big = LinearMapCircuit(inputs=("q0",), outputs=("q0",), ops=(), scalar=LinearMapScalar(power2=2200), regime="postselect")
    r_diff = verify_linear_map_exact(c_id, c_big, exact_scalar=False, atol=1e-10)
    assert not r_diff["equivalent"]


def test_tier2_rejects_choi_outcome_dilution_and_both_branchable_tiny_branch() -> None:
    # 1. Coherent error on data qubit diluted across 2^10 = 1024 uniform outcomes must be caught
    ops_base = []
    couts = []
    for k in range(10):
        ops_base.append(LMOp("PX", f"a{k}"))
        ops_base.append(LMOp("MZ", f"a{k}", other=f"m{k}"))
        couts.append(f"m{k}")
    c_ref = LinearMapCircuit(
        inputs=("q0",),
        outputs=("q0",),
        ops=tuple(ops_base),
        classical_outputs=tuple(couts),
        regime="cptp",
    )
    c_err = LinearMapCircuit(
        inputs=("q0",),
        outputs=("q0",),
        ops=tuple(ops_base) + (LMOp("Z", "q0", phase=AffinePhase(Fraction(1, 30_000_000))),),
        classical_outputs=tuple(couts),
        regime="cptp",
    )
    r_choi = verify_choi_exact(c_ref, c_err, check_cptp=True, atol=1e-10)
    assert not r_choi["equivalent"] and r_choi["marg_choi_err"] > 1e-8

    # 2. Dynamic-vs-dynamic both_branchable path (n_in=6, peak=7 -> n_in+peak=13 > 12)
    eps = Fraction(1, 10**11)
    q_in = tuple(f"q{i}" for i in range(6))
    d1 = LinearMapCircuit(
        inputs=q_in,
        outputs=q_in,
        ops=(
            LMOp("PZ", "a0"),
            LMOp("X", "a0", phase=AffinePhase(eps)),
            LMOp("MZ", "a0", other="m0"),
        ),
        classical_outputs=(),
        regime="dynamic_unitary",
    )
    d2 = LinearMapCircuit(
        inputs=q_in,
        outputs=q_in,
        ops=(
            LMOp("PZ", "a0"),
            LMOp("X", "a0", phase=AffinePhase(eps)),
            LMOp("MZ", "a0", other="m0"),
            LMOp("X", "q0", phase=AffinePhase(Fraction(1, 1)), cond=AffineBit(0, frozenset({"m0"}))),
        ),
        classical_outputs=(),
        regime="dynamic_unitary",
    )
    r_both = verify_equivalence(d1, d2, atol=1e-10, max_exact_qubits=10)
    assert not r_both["equivalent"] and not r_both["verified"]


def test_tier3_matches_validate_linear_map_circuit_strictness() -> None:
    # Conditional reset must fail Tier 3
    bad_reset = LinearMapCircuit(
        inputs=("q0", "q1"),
        outputs=("q1_new",),
        ops=(
            LMOp("MZ", "q0", other="m0"),
            LMOp("RESET_Z", "q1", other="q1_new", cond=AffineBit(0, frozenset({"m0"}))),
        ),
        classical_outputs=("m0",),
        regime="cptp",
    )
    assert not verify_structural_and_causal(bad_reset)["valid"]

    # Non-zero phase on H and spurious other on Z must fail Tier 3
    bad_h = LinearMapCircuit(
        inputs=("q0",), outputs=("q0",), ops=(LMOp("H", "q0", phase=AffinePhase(Fraction(1, 4))),), regime="isometry"
    )
    assert not verify_structural_and_causal(bad_h)["valid"]

    bad_other = LinearMapCircuit(
        inputs=("q0",), outputs=("q0",), ops=(LMOp("Z", "q0", other="extra"),), regime="isometry"
    )
    assert not verify_structural_and_causal(bad_other)["valid"]

    # Extra key in classical_map absent from classical_outputs must fail Tier 3
    bad_cmap = LinearMapCircuit(
        inputs=("q0",),
        outputs=(),
        ops=(LMOp("MZ", "q0", other="m0"),),
        classical_outputs=(),
        classical_map={"m0": AffineBit(0, frozenset({"m0"}))},
        regime="cptp",
    )
    assert not verify_structural_and_causal(bad_cmap)["valid"]


def test_qiskit_adapter_if_test_measure_output_perm_and_discard() -> None:
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit

    # 1. Constant-True if_test containing measure followed by outer gate must not crash
    qc_if = QuantumCircuit(1, 1)
    with qc_if.if_test((qc_if.clbits[0], 0)):
        qc_if.measure(0, 0)
    qc_if.x(0)
    lm_if = from_qiskit(qc_if)
    assert verify_structural_and_causal(lm_if)["valid"]

    # 2. Output permutation must round-trip faithfully via emitted SWAPs
    perm_ir = LinearMapCircuit(inputs=("q0", "q1"), outputs=("q1", "q0"), ops=(), regime="isometry")
    qc_perm = to_qiskit(perm_ir)
    rt_perm = from_qiskit(qc_perm)
    assert verify_equivalence(perm_ir, rt_perm, atol=1e-10)["equivalent"]

    # 3. Terminal (unrecycled) DISCARD must raise ValueError unless allow_discard=True
    disc_ir = LinearMapCircuit(
        inputs=("q0", "q1"), outputs=("q0",), ops=(LMOp("DISCARD", "q1"),), regime="cptp"
    )
    with pytest.raises(ValueError, match="DISCARD"):
        to_qiskit(disc_ir)
    qc_disc = to_qiskit(disc_ir, allow_discard=True)
    assert qc_disc.metadata["discard_qubits"] == [1]


def test_unitary_zero_qubit_and_metrics_fallback() -> None:
    c0 = zx.Circuit(0)
    res0 = compile_unitary(c0, gen=33)
    assert res0["verified"] is True
    assert res0["circuit"] is not None and res0["circuit"].qubits == 0

    # Malformed circuit must return full schema without KeyError or SystemError
    c_bad = zx.Circuit(2)
    c_bad.add_gate("CNOT", 0, 0)
    res_bad = compile_unitary(c_bad, gen=33)
    assert "verified" in res_bad and "circuit" in res_bad and "elapsed_ms" in res_bad
    if not res_bad.get("supported", True):
        assert res_bad["verified"] is False and res_bad["circuit"] is None and res_bad["error"]

    c1 = zx.Circuit(1)
    c1.add_gate("HAD", 0)
    u1 = circuit_to_unitary_fast(c1)
    assert u1.shape == (2, 2)


def test_g4_adaptive_postselect_and_forward_fusion_causality() -> None:
    # Adaptive Pauli post-selections after CX/CZ with measurement bit defined after 2Q gate
    for twoq in (LMOp("CZ", "w0", "w1"), LMOp("CX", "w0", "w1")):
        for post in (
            LMOp("POST_Z", "w0", phase=AffinePhase(Fraction(0), bits=frozenset({"b"}))),
            LMOp("POST_X", "w1", phase=AffinePhase(Fraction(0), bits=frozenset({"b"}))),
        ):
            c = LinearMapCircuit(
                inputs=("w0", "w1", "w2"),
                outputs=("w1",) if post.wire == "w0" else ("w0",),
                ops=(twoq, LMOp("H", "w2"), LMOp("MZ", "w2", other="b"), post),
                classical_outputs=("b",),
                regime="postselect",
            )
            res = compile_linear_map(c, gen_id=6, verify=True)
            assert res["verified"] is True

    # Forward PZ/Z fusion with phase bit defined between earlier op and later op
    for ops_case in (
        (LMOp("PZ", "w0"), LMOp("H", "w1"), LMOp("MZ", "w1", other="b"), LMOp("X", "w0", phase=AffinePhase(Fraction(0), bits=frozenset({"b"})))),
        (LMOp("Z", "w0", phase=AffinePhase(Fraction(1, 4))), LMOp("H", "w1"), LMOp("MZ", "w1", other="b"), LMOp("Z", "w0", phase=AffinePhase(Fraction(0), bits=frozenset({"b"})))),
    ):
        c_fwd = LinearMapCircuit(
            inputs=("w1",) if ops_case[0].kind == "PZ" else ("w0", "w1"),
            outputs=("w0",),
            ops=ops_case,
            classical_outputs=("b",),
            regime="cptp",
        )
        res_fwd = compile_linear_map(c_fwd, gen_id=6, verify=True)
        assert res_fwd["verified"] is True


def test_oracle_sub_1e14_norm_extreme_power2_and_520_dyadic_pairs() -> None:
    # 1. 100 PZ(0); POST_X(0) pairs (norm ~ 2^-50 ~ 8.9e-16, power2=0): must reject ZERO and wrong unitary
    pairs100 = []
    for k in range(100):
        pairs100.append(LMOp("PZ", f"a{k}"))
        pairs100.append(LMOp("POST_X", f"a{k}"))
    c_z = LinearMapCircuit(inputs=("q0",), outputs=("q0",), ops=tuple(pairs100) + (LMOp("Z", "q0", phase=AffinePhase(Fraction(1, 4))),), regime="postselect")
    c_x = LinearMapCircuit(inputs=("q0",), outputs=("q0",), ops=tuple(pairs100) + (LMOp("X", "q0", phase=AffinePhase(Fraction(1, 1))),), regime="postselect")
    c_zero = LinearMapCircuit(inputs=("q0",), outputs=("q0",), ops=(), scalar=LinearMapScalar(is_zero=True), regime="postselect")
    assert not verify_linear_map_exact(c_z, c_zero, exact_scalar=False, atol=1e-10)["equivalent"]
    assert not verify_linear_map_exact(c_z, c_x, exact_scalar=False, atol=1e-10)["equivalent"]
    assert verify_linear_map_exact(c_z, c_z, exact_scalar=True, atol=1e-10)["equivalent"]

    # 2. Extreme power2 (+3000 / -3000) vs ZERO: no false positive, no OverflowError in Tier 1 or Tier 2
    for p2 in (-3000, 3000):
        c_ext = LinearMapCircuit(inputs=("q0",), outputs=("q0",), ops=(), scalar=LinearMapScalar(power2=p2), regime="postselect")
        assert not verify_linear_map_exact(c_ext, c_zero, exact_scalar=False, atol=1e-10)["equivalent"]
        assert not verify_choi_exact(c_ext, c_zero, check_cptp=False, atol=1e-10)["equivalent"]
        assert not verify_choi_exact(c_ext, c_zero, check_cptp=True, atol=1e-10)["equivalent"]

    # 3. 520 PZ(0); POST_X(0) pairs contracted by G6 to power2=-520 must verify equivalent!
    pairs520 = []
    for k in range(520):
        pairs520.append(LMOp("PZ", f"a{k}"))
        pairs520.append(LMOp("POST_X", f"a{k}"))
    c_520 = LinearMapCircuit(inputs=("q0",), outputs=("q0",), ops=tuple(pairs520), regime="postselect")
    res_520 = compile_linear_map(c_520, gen_id=6, verify=True)
    assert res_520["verified"] is True


def test_atomic_kernel_rejects_shared_boundary_fusion_without_mutation() -> None:
    g = zx.Graph()
    b = g.add_vertex(zx.VertexType.BOUNDARY, qubit=0, row=0)
    v1 = g.add_vertex(zx.VertexType.Z, qubit=0, row=1, phase=Fraction(1, 4))
    v2 = g.add_vertex(zx.VertexType.Z, qubit=0, row=2, phase=Fraction(1, 2))
    g.add_edge((b, v1), zx.EdgeType.SIMPLE)
    g.add_edge((b, v2), zx.EdgeType.SIMPLE)
    g.add_edge((v1, v2), zx.EdgeType.SIMPLE)
    diag = AtomicZXDiagram(g)
    assert diag.fuse_nodes(v1, v2) is None
    assert diag.phase(v1) == Fraction(1, 4)
    assert len(diag.trace) == 0


def test_qasm_sanitization_missing_file_and_circuit_like_soundness() -> None:
    # 1. Trailing measure + barrier + creg OpenQASM (QASMBench style) compiles cleanly
    qasm_trailing = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\ncreg c[3];\n'
        'h q[0];\ncx q[0],q[1];\nt q[1];\nbarrier q[0],q[1],q[2];\n'
        'cx q[1],q[2];\ntdg q[1];\ncx q[0],q[1];\n'
        'measure q[0] -> c[0];\nmeasure q[1] -> c[1];\n'
    )
    res_q = compile_unitary(qasm_trailing, gen=33)
    assert res_q["verified"] is True

    # 2. Mid-circuit measure followed by quantum gate raises actionable ValueError
    qasm_mid = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\n'
        'h q[0];\nmeasure q[0] -> c[0];\ncx q[0],q[1];\n'
    )
    with pytest.raises(ValueError, match="compile_linear_map"):
        compile_unitary(qasm_mid, gen=33)

    # 3. Nonexistent .qasm path raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        compile_unitary("does_not_exist_12345.qasm", gen=33)

    # 4. AtomicZXDiagram accepts zx.Circuit directly
    c2 = zx.Circuit(2)
    c2.add_gate("HAD", 0)
    c2.add_gate("CNOT", 0, 1)
    d2 = AtomicZXDiagram(c2)
    assert d2.num_vertices() > 0

    # 5. Odd closed ring of degree-2 H_BOX vertices (Tr(H^3) = 0, zero map) MUST NOT pass D=0
    g_odd = zx.Graph()
    i0 = g_odd.add_vertex(zx.VertexType.BOUNDARY, qubit=0, row=0)
    o0 = g_odd.add_vertex(zx.VertexType.BOUNDARY, qubit=0, row=2)
    z0 = g_odd.add_vertex(zx.VertexType.Z, qubit=0, row=1, phase=0)
    g_odd.add_edge((i0, z0), zx.EdgeType.SIMPLE)
    g_odd.add_edge((z0, o0), zx.EdgeType.SIMPLE)
    g_odd.set_inputs((i0,))
    g_odd.set_outputs((o0,))
    # Add disconnected odd 3-cycle of H_BOX vertices (3 Hadamards -> Tr(H^3) = 0)
    h1 = g_odd.add_vertex(zx.VertexType.H_BOX, qubit=2, row=0, phase=1)
    h2 = g_odd.add_vertex(zx.VertexType.H_BOX, qubit=2, row=1, phase=1)
    h3 = g_odd.add_vertex(zx.VertexType.H_BOX, qubit=2, row=2, phase=1)
    g_odd.add_edge((h1, h2), zx.EdgeType.SIMPLE)
    g_odd.add_edge((h2, h3), zx.EdgeType.SIMPLE)
    g_odd.add_edge((h3, h1), zx.EdgeType.SIMPLE)
    rep_odd = evaluate_circuit_likeness(g_odd)
    assert rep_odd.is_circuit_like is False and rep_odd.distance > 0.0

    # 6. Parallel cross-wire edges via H_BOX chain must be flagged as incompatible (D > 0)
    g_par = zx.Graph()
    bi0 = g_par.add_vertex(zx.VertexType.BOUNDARY, qubit=0, row=0)
    bo0 = g_par.add_vertex(zx.VertexType.BOUNDARY, qubit=0, row=3)
    bi1 = g_par.add_vertex(zx.VertexType.BOUNDARY, qubit=1, row=0)
    bo1 = g_par.add_vertex(zx.VertexType.BOUNDARY, qubit=1, row=3)
    za = g_par.add_vertex(zx.VertexType.Z, qubit=0, row=1, phase=0)
    xb = g_par.add_vertex(zx.VertexType.X, qubit=1, row=1, phase=0)
    hb1 = g_par.add_vertex(zx.VertexType.H_BOX, qubit=0.5, row=1.5, phase=1)
    hb2 = g_par.add_vertex(zx.VertexType.H_BOX, qubit=0.5, row=2.0, phase=1)
    g_par.add_edge((bi0, za), zx.EdgeType.SIMPLE)
    g_par.add_edge((za, bo0), zx.EdgeType.SIMPLE)
    g_par.add_edge((bi1, xb), zx.EdgeType.SIMPLE)
    g_par.add_edge((xb, bo1), zx.EdgeType.SIMPLE)
    g_par.add_edge((za, xb), zx.EdgeType.SIMPLE)
    g_par.add_edge((za, hb1), zx.EdgeType.SIMPLE)
    g_par.add_edge((hb1, hb2), zx.EdgeType.SIMPLE)
    g_par.add_edge((hb2, xb), zx.EdgeType.SIMPLE)
    g_par.set_inputs((bi0, bi1))
    g_par.set_outputs((bo0, bo1))
    rep_par = evaluate_circuit_likeness(g_par)
    assert rep_par.is_circuit_like is False and rep_par.distance > 0.0

    # 7. Huge numerator Fraction(2**70 + 1, 4) reduces mod 2 cleanly without overflow
    c_big = zx.Circuit(1)
    c_big.add_gate("ZPhase", 0, phase=Fraction(2**70 + 1, 4))
    res_big = compile_unitary(c_big, gen=33)
    assert res_big["verified"] is True
    assert res_big.get("exact_phases", True) is True


def test_unitary_and_nonunitary_soundness_regressions() -> None:
    """Regression suite covering unitary, non-unitary, oracle, and adapter edge-case fixes."""
    from luwu.atomic_kernel import AtomicZXDiagram, VT_Z, VT_HBOX, ET_SIMPLE
    from luwu.metrics import fast_unitary_equivalent
    from benchmarks.scaling_generators import build_4body_chemistry_n4

    # 1. G7 active phase-gadget parity_order must deduplicate wires toggled out and back in
    c_g7 = LinearMapCircuit(
        inputs=("q0", "q1", "q2", "q3", "q4", "q5"),
        outputs=("q0", "q1", "q2", "q3", "q4", "q5"),
        ops=(
            LMOp("X", "q0", "", AffinePhase(Fraction(1, 4))),
            LMOp("X", "q1", "", AffinePhase(Fraction(1, 4))),
            LMOp("X", "q2", "", AffinePhase(Fraction(1, 4))),
            LMOp("X", "q3", "", AffinePhase(Fraction(1, 4))),
            LMOp("X", "q4", "", AffinePhase(Fraction(1, 4))),
            LMOp("CX", "q0", "q3"), LMOp("CX", "q0", "q2"), LMOp("CX", "q0", "q1"),
            LMOp("CX", "q1", "q2"), LMOp("CX", "q2", "q3"), LMOp("CX", "q3", "q4"), LMOp("CX", "q4", "q5"),
            LMOp("Z", "q5", "", AffinePhase(Fraction(1, 4))),
            LMOp("CX", "q4", "q5"), LMOp("CX", "q3", "q4"), LMOp("CX", "q2", "q3"),
            LMOp("CX", "q1", "q2"), LMOp("CX", "q0", "q1"), LMOp("CX", "q0", "q2"), LMOp("CX", "q0", "q3"),
            LMOp("X", "q0", "", AffinePhase(Fraction(1, 4))),
            LMOp("X", "q1", "", AffinePhase(Fraction(1, 4))),
            LMOp("X", "q2", "", AffinePhase(Fraction(1, 4))),
            LMOp("X", "q3", "", AffinePhase(Fraction(1, 4))),
            LMOp("X", "q4", "", AffinePhase(Fraction(1, 4))),
        ),
        regime="dynamic_unitary",
    )
    res_g7 = compile_linear_map(c_g7, gen_id=7, allow_active_dynamic=True, verify=True, max_exact_qubits=8)
    assert res_g7["verified"] is True

    # 2. G4/G6 CPTP wire-bend must enforce classical-bit causality (no KeyError / SSA break)
    c_wb = LinearMapCircuit(
        inputs=("a", "q2"),
        outputs=("b",),
        classical_outputs=("k",),
        ops=(
            LMOp("PX", "b"),
            LMOp("CZ", "a", "b"),
            LMOp("H", "q2"),
            LMOp("MZ", "q2", "k"),
            LMOp("Z", "a", "", AffinePhase(Fraction(1, 4), frozenset(), frozenset({"k"}))),
            LMOp("MX", "a", "m"),
            LMOp("X", "b", "", AffinePhase(Fraction(0), frozenset({"m"}))),
        ),
        regime="cptp",
    )
    for g_id in (4, 6):
        r_wb = compile_linear_map(c_wb, gen_id=g_id, verify=True)
        assert r_wb["verified"] is True

    # 3. Tier 1 oracle dispatch cap (1<<22) falls back cleanly to Tier 3 on 12-qubit isometry
    c12 = LinearMapCircuit(
        inputs=tuple(f"q{i}" for i in range(12)),
        outputs=tuple(f"q{i}" for i in range(12)),
        ops=(LMOp("H", "q0"), LMOp("CX", "q0", "q1")),
        regime="isometry",
    )
    v12 = verify_equivalence(c12, c12, max_exact_qubits=12)
    assert v12["verified"] is True and v12["tier"] == 3

    # 4. AtomicZXDiagram.remove_node / remove_hadamard must remain atomic on boundary failure
    g = zx.Graph()
    b = g.add_vertex(zx.VertexType.BOUNDARY, qubit=0, row=0)
    u = g.add_vertex(VT_Z, qubit=0, row=1)
    v = g.add_vertex(VT_Z, qubit=0, row=2)
    g.add_edge((b, u), ET_SIMPLE)
    g.add_edge((b, v), ET_SIMPLE)
    g.add_edge((v, u), ET_SIMPLE)
    d = AtomicZXDiagram(g, record_trace=True)
    assert d.remove_node(v) is False and d.num_vertices() == 3 and len(d.trace) == 0

    # 5. Global GraphS.add_edge patch must not delete degree >= 3 H_BOX vertices
    gzh = zx.Graph()
    z1 = gzh.add_vertex(VT_Z, 0, 1)
    z2 = gzh.add_vertex(VT_Z, 0, 2)
    hb = gzh.add_vertex(VT_HBOX, 1, 1, phase=1)
    o1 = gzh.add_vertex(zx.VertexType.BOUNDARY, 1, 2)
    gzh.add_edge((z1, z2), ET_SIMPLE)
    gzh.add_edge((z1, hb), ET_SIMPLE)
    gzh.add_edge((z2, hb), ET_SIMPLE)
    gzh.add_edge((hb, o1), ET_SIMPLE)
    with pytest.raises(ValueError):
        gzh.add_edge((z1, hb), ET_SIMPLE)
    assert hb in gzh.vertices()

    # 6. OpenQASM parser rejects trailing reset and multi-statement mid-circuit measures/if,
    #    and preserves gates after creg/barrier on the same line
    for bad_qasm in (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nh q[0];\nreset q[0];\n',
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nh q[0]; reset q[0]; x q[0];\n',
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\nmeasure q[0] -> c[0]; cx q[0], q[1];\n',
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\nh q[0]; if(c==1) x q[0];\n',
    ):
        with pytest.raises(ValueError):
            compile_unitary(bad_qasm, gen=33)
    r_multi = compile_unitary(
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2]; h q[0];\nbarrier q[0], q[1]; cx q[0], q[1];\n',
        gen=33,
    )
    assert r_multi["verified"] is True and r_multi["init_stats"].total_gates == 2

    # 7. Tofolli(0,0,1) -> CNOT(0,1), CPhase(0,0,1/4) -> T(0), programmatic CNOT(0,0) -> supported=False
    c_tof = zx.Circuit(2)
    c_tof.add_gate("TOF", 0, 0, 1)
    r_tof = compile_unitary(c_tof, gen=33)
    assert r_tof["verified"] is True and r_tof["init_stats"].total_gates == 1

    c_cp = zx.Circuit(1)
    c_cp.add_gate(zx.gates.CPhase(0, 0, Fraction(1, 4)))
    r_cp = compile_unitary(c_cp, gen=33)
    c_t = zx.Circuit(1)
    c_t.add_gate("T", 0)
    assert r_cp["verified"] is True and fast_unitary_equivalent(r_cp["circuit"], c_t, atol=1e-10)

    c_bad = zx.Circuit(2)
    c_bad.add_gate("CNOT", 0, 0)
    r_bad = compile_unitary(c_bad, gen=33)
    assert r_bad["supported"] is False and r_bad["verified"] is False and r_bad["circuit"] is None

    # 8. 0-qubit check_only consistency, linear fast_unitary_equivalent sensitivity, 4-body generator counts
    g0 = zx.Circuit(0).to_graph()
    assert evaluate_circuit_likeness(g0, check_only=True).is_circuit_like is True
    assert evaluate_circuit_likeness(g0, check_only=False).is_circuit_like is True
    c_id = zx.Circuit(1)
    c_tiny = zx.Circuit(1)
    c_tiny.add_gate("ZPhase", 0, phase=Fraction(1, 1250))
    assert fast_unitary_equivalent(c_id, c_tiny, atol=1e-6) is False
    assert len(build_4body_chemistry_n4(6).gates) == 366
    assert len(build_4body_chemistry_n4(20).gates) == 83715


def test_kernel_oracle_ir_and_pass_regressions() -> None:
    """End-to-end regression suite covering kernel, IR, pass, oracle, and parser edge cases."""
    import subprocess
    import sys
    import warnings
    from pathlib import Path
    from luwu.atomic_kernel import AtomicZXDiagram, VT_Z, VT_X, VT_HBOX, ET_SIMPLE, ET_HADAMARD
    from luwu.linear_map_ir import compute_stats
    from luwu.linear_map_passes_adv import (
        _contract_ancilla_phase_gadgets,
        _contract_single_ancilla_lcu,
    )
    from luwu.metrics import fast_unitary_equivalent
    from benchmarks import scaling_generators as sg

    # 1. Even-multiplicity partner wire in G4 ancilla phase-gadget & LCU contractions
    #    must check commutation across intervening non-commuting ops (e.g., H(q0)).
    c_pg_even = LinearMapCircuit(
        inputs=("q0", "q1"),
        outputs=("q0", "q1"),
        ops=(
            LMOp("PZ", "a"),
            LMOp("CX", "q0", "a"),
            LMOp("H", "q0"),
            LMOp("CX", "q0", "a"),
            LMOp("CX", "q1", "a"),
            LMOp("Z", "a", phase=AffinePhase(Fraction(1, 4))),
            LMOp("CX", "q1", "a"),
            LMOp("POST_Z", "a"),
        ),
        regime="postselect",
    )
    opt_pg, _ = _contract_ancilla_phase_gadgets(c_pg_even, None)
    assert verify_linear_map_exact(c_pg_even, opt_pg, exact_scalar=True, atol=1e-10)["equivalent"]
    res_pg = compile_linear_map(c_pg_even, gen_id=6, verify=True)
    assert res_pg["verified"] is True
    assert verify_linear_map_exact(c_pg_even, res_pg["compiled_circuit"], exact_scalar=True, atol=1e-10)["equivalent"]

    c_lcu_even = LinearMapCircuit(
        inputs=("q0", "q1"),
        outputs=("q0", "q1"),
        ops=(
            LMOp("PX", "a"),
            LMOp("CZ", "a", "q0"),
            LMOp("H", "q0"),
            LMOp("CZ", "a", "q0"),
            LMOp("CZ", "a", "q1"),
            LMOp("POST_X", "a"),
        ),
        regime="postselect",
    )
    opt_lcu, _ = _contract_single_ancilla_lcu(c_lcu_even, None)
    assert verify_linear_map_exact(c_lcu_even, opt_lcu, exact_scalar=True, atol=1e-10)["equivalent"]
    res_lcu = compile_linear_map(c_lcu_even, gen_id=6, verify=True)
    assert res_lcu["verified"] is True
    assert verify_linear_map_exact(c_lcu_even, res_lcu["compiled_circuit"], exact_scalar=True, atol=1e-10)["equivalent"]

    # 2. Oracle classical-output, dynamic_unitary consistency, Tier 2 MemoryError fallback,
    #    and zero-amplitude postselected+measured equivalence.
    c_p0 = LinearMapCircuit(
        inputs=("q0",), outputs=("q0",), ops=(),
        classical_outputs=("y0",), classical_map={"y0": AffineBit(0)},
        regime="dynamic_unitary",
    )
    c_p1 = LinearMapCircuit(
        inputs=("q0",), outputs=("q0",), ops=(),
        classical_outputs=("y0",), classical_map={"y0": AffineBit(1)},
        regime="dynamic_unitary",
    )
    r_2a = verify_equivalence(c_p0, c_p1, mode="auto", atol=1e-10)
    assert r_2a["exact_checked"] is True and r_2a["equivalent"] is False and r_2a["verified"] is False
    r_2a_dyn = verify_equivalence(c_p0, c_p1, mode="dynamic_unitary", atol=1e-10)
    assert r_2a_dyn["exact_checked"] is True and r_2a_dyn["equivalent"] is False and r_2a_dyn["verified"] is False
    assert verify_linear_map_exact(c_p0, c_p1, atol=1e-10)["equivalent"] is False

    c_dyn_rand = LinearMapCircuit(
        inputs=("q0",), outputs=("q0",),
        ops=(LMOp("PX", "a0"), LMOp("MZ", "a0", other="m0")),
        classical_outputs=("y0",), classical_map={"y0": AffineBit(0, frozenset({"m0"}))},
        regime="dynamic_unitary",
    )
    assert verify_deterministic_unitary_dynamic(c_p0, c_dyn_rand, atol=1e-10)["equivalent"] is False
    r_2c_auto = verify_equivalence(c_p0, c_dyn_rand, mode="auto", atol=1e-10)
    assert r_2c_auto["exact_checked"] is True and r_2c_auto["equivalent"] is False

    # verify_choi_exact must check exact classical_outputs tuple equality (not just length)
    c_ab = LinearMapCircuit(
        inputs=("q0",), outputs=(),
        ops=(LMOp("MZ", "q0", other="a"), LMOp("PZ", "q1"), LMOp("MZ", "q1", other="b")),
        classical_outputs=("a", "b"),
        regime="cptp",
    )
    c_ba = LinearMapCircuit(
        inputs=("q0",), outputs=(),
        ops=(LMOp("MZ", "q0", other="b"), LMOp("PZ", "q1"), LMOp("MZ", "q1", other="a")),
        classical_outputs=("b", "a"),
        regime="cptp",
    )
    assert verify_choi_exact(c_ab, c_ba, atol=1e-10)["equivalent"] is False

    # dynamic_unitary mode must consistently reject non-unitary channels at both small and large width
    for nq_du in (2, 7):
        w_in = tuple(f"q{i}" for i in range(nq_du))
        w_out = ("q0_new",) + w_in[1:]
        c_nonu = LinearMapCircuit(
            inputs=w_in,
            outputs=w_out,
            ops=(LMOp("MZ", "q0", other="m0"), LMOp("PZ", "q0_new")),
            regime="dynamic_unitary",
        )
        v_nonu = verify_equivalence(c_nonu, c_nonu, mode="dynamic_unitary", atol=1e-10)
        assert v_nonu["exact_checked"] is True and v_nonu["equivalent"] is False and v_nonu["verified"] is False

    # Tier 2 MemoryError (17 live classical parity bits > max_live_parity_bits=16) must fall back to Tier 3
    ops_17 = []
    cout_17 = []
    for r in range(17):
        ops_17.append(LMOp("PX", f"a{r}"))
        ops_17.append(LMOp("MZ", f"a{r}", other=f"m{r}"))
        cout_17.append(f"m{r}")
    c_17 = LinearMapCircuit(
        inputs=("q0",), outputs=("q0",), ops=tuple(ops_17),
        classical_outputs=tuple(cout_17), regime="cptp",
    )
    v_17 = verify_equivalence(c_17, c_17, mode="cptp", atol=1e-10)
    assert v_17["tier"] == 3 and v_17["exact_checked"] is False and v_17["verified"] is True
    r_17 = compile_linear_map(c_17, gen_id=6, verify=True)
    assert r_17["verified"] is True

    # Zero-amplitude postselected+measured non-Clifford circuit must verify True (no float64 1e-34 residual failure)
    c_zero_pm = LinearMapCircuit(
        inputs=("q0",),
        outputs=(),
        ops=(
            LMOp("MZ", "q0", other="m0"),
            LMOp("PX", "a", phase=AffinePhase(Fraction(1, 4))),
            LMOp("Z", "a", phase=AffinePhase(Fraction(3, 4))),
            LMOp("POST_X", "a", phase=AffinePhase(Fraction(0))),
        ),
        classical_outputs=("m0",),
        classical_map={"m0": AffineBit(0, frozenset({"m0"}))},
        regime="postselect",
    )
    r_zpm = compile_linear_map(c_zero_pm, gen_id=6, verify=True)
    assert r_zpm["compiled_circuit"].scalar.is_zero is True
    assert r_zpm["verified"] is True

    # 3. _subrule_2a_px0_free_shift (primal PX+CX & dual PZ+CZ) must never split a skipped 3-op Rzz block
    for is_dual in (False, True):
        if not is_dual:
            ops_rzz = (
                LMOp("PX", "t", phase=AffinePhase(Fraction(1, 4))),
                LMOp("CX", "cw1", "t"),
                LMOp("CX", "other", "cw1"),
                LMOp("PX", "cw2", phase=AffinePhase(Fraction(1, 4))),
                LMOp("Z", "cw1", phase=AffinePhase(Fraction(1, 4))),
                LMOp("CX", "other", "cw1"),
                LMOp("CX", "cw2", "t"),
                LMOp("Z", "t", phase=AffinePhase(Fraction(1, 4))),
                LMOp("CX", "cw1", "t"),
                LMOp("CX", "cw2", "t"),
                LMOp("Z", "t", phase=AffinePhase(Fraction(1, 2))),
            )
        else:
            ops_rzz = (
                LMOp("PZ", "t", phase=AffinePhase(Fraction(1, 4))),
                LMOp("CZ", "cw1", "t"),
                LMOp("CX", "other", "cw1"),
                LMOp("PX", "cw2", phase=AffinePhase(Fraction(1, 4))),
                LMOp("Z", "cw1", phase=AffinePhase(Fraction(1, 4))),
                LMOp("CX", "other", "cw1"),
                LMOp("CZ", "cw2", "t"),
                LMOp("X", "t", phase=AffinePhase(Fraction(1, 4))),
                LMOp("CZ", "cw1", "t"),
                LMOp("CZ", "cw2", "t"),
                LMOp("X", "t", phase=AffinePhase(Fraction(1, 2))),
            )
        c_rzz4 = LinearMapCircuit(
            inputs=("cw1", "other"),
            outputs=("cw1", "other", "cw2", "t"),
            ops=ops_rzz,
            regime="isometry",
        )
        res_rzz4 = compile_linear_map(c_rzz4, gen_id=6, verify=True)
        assert res_rzz4["verified"] is True
        assert verify_linear_map_exact(c_rzz4, res_rzz4["compiled_circuit"], exact_scalar=True, atol=1e-10)["equivalent"]
        # Padded to 15 qubits (Tier 3): compiled active 4q subcircuit must remain exact!
        pad_wires = tuple(f"s{i}" for i in range(11))
        c_rzz15 = LinearMapCircuit(
            inputs=("cw1", "other") + pad_wires,
            outputs=("cw1", "other", "cw2", "t") + pad_wires,
            ops=ops_rzz,
            regime="isometry",
        )
        res_rzz15 = compile_linear_map(c_rzz15, gen_id=6, verify=True)
        assert res_rzz15["verified"] is True
        sub15 = LinearMapCircuit(
            inputs=("cw1", "other"),
            outputs=("cw1", "other", "cw2", "t"),
            ops=res_rzz15["compiled_circuit"].ops,
            scalar=res_rzz15["compiled_circuit"].scalar,
            regime="isometry",
        )
        assert verify_linear_map_exact(c_rzz4, sub15, exact_scalar=True, atol=1e-10)["equivalent"]

    # 4. Sound 2-ary H_BOX parallel-edge reduction on Z & X and atomic rejection of 3-ary H_BOX
    for vty in (VT_Z, VT_X):
        for et1 in (ET_SIMPLE, ET_HADAMARD):
            for et2 in (ET_SIMPLE, ET_HADAMARD):
                g_rn = zx.Graph()
                i0 = g_rn.add_vertex(zx.VertexType.BOUNDARY, 0, 0)
                o0 = g_rn.add_vertex(zx.VertexType.BOUNDARY, 0, 3)
                v = g_rn.add_vertex(vty, 0, 1, phase=Fraction(1, 4))
                h = g_rn.add_vertex(VT_HBOX, 1, 1.5, phase=1)
                d = g_rn.add_vertex(vty, 1, 2.0, phase=0)
                g_rn.set_inputs((i0,))
                g_rn.set_outputs((o0,))
                g_rn.add_edge((i0, v), ET_SIMPLE)
                g_rn.add_edge((v, o0), ET_SIMPLE)
                g_rn.add_edge((v, h), et1)
                g_rn.add_edge((h, d), ET_SIMPLE)
                g_rn.add_edge((d, v), et2)
                t_before = g_rn.to_tensor()
                diag_rn = AtomicZXDiagram(g_rn)
                assert diag_rn.remove_node(d) is True
                assert zx.compare_tensors(t_before, diag_rn.peek_graph_copy().to_tensor(), preserve_scalar=True)

    g3 = zx.Graph()
    i0 = g3.add_vertex(zx.VertexType.BOUNDARY, 0, 0)
    o0 = g3.add_vertex(zx.VertexType.BOUNDARY, 0, 3)
    o1 = g3.add_vertex(zx.VertexType.BOUNDARY, 1, 3)
    z0 = g3.add_vertex(VT_Z, 0, 1)
    d0 = g3.add_vertex(VT_Z, 0, 2)
    hb3 = g3.add_vertex(VT_HBOX, 1, 1.5, phase=1)
    g3.set_inputs((i0,))
    g3.set_outputs((o0, o1))
    g3.add_edge((i0, z0), ET_SIMPLE)
    g3.add_edge((z0, o0), ET_SIMPLE)
    g3.add_edge((z0, hb3), ET_SIMPLE)
    g3.add_edge((z0, d0), ET_SIMPLE)
    g3.add_edge((d0, hb3), ET_SIMPLE)
    g3.add_edge((hb3, o1), ET_SIMPLE)
    diag3 = AtomicZXDiagram(g3)
    n_v3 = diag3.num_vertices()
    assert diag3.remove_node(d0) is False and diag3.num_vertices() == n_v3
    assert diag3.fuse_nodes(z0, d0) is None and diag3.num_vertices() == n_v3

    # 5. Exact scalar global phase preservation on 6q pure unitary island
    q6 = tuple(f"q{i}" for i in range(6))
    c6 = LinearMapCircuit(
        inputs=q6,
        outputs=q6,
        ops=(
            LMOp("H", "q0"), LMOp("H", "q1"), LMOp("H", "q2"),
            LMOp("CX", "q0", "q1"), LMOp("CX", "q1", "q2"), LMOp("CX", "q2", "q3"),
            LMOp("CX", "q3", "q4"), LMOp("CX", "q4", "q5"),
            LMOp("Z", "q5", phase=AffinePhase(Fraction(1, 4))),
            LMOp("CX", "q4", "q5"), LMOp("CX", "q3", "q4"), LMOp("CX", "q2", "q3"),
            LMOp("CX", "q1", "q2"), LMOp("CX", "q0", "q1"),
            LMOp("Z", "q0", phase=AffinePhase(Fraction(1, 2))),
            LMOp("X", "q0", phase=AffinePhase(Fraction(1, 2))),
            LMOp("Z", "q0", phase=AffinePhase(Fraction(1, 2))),
        ),
        regime="isometry",
    )
    res6 = compile_linear_map(c6, gen_id=6, verify=True)
    assert res6["verified"] is True
    assert verify_linear_map_exact(c6, res6["compiled_circuit"], exact_scalar=True, atol=1e-10)["equivalent"]

    # 6. compute_stats()["peak_qubits"] on in-place RESET_Z is 1 (not 2)
    c_rst = LinearMapCircuit(
        inputs=("q0",), outputs=("q0_new",),
        ops=(LMOp("H", "q0"), LMOp("RESET_Z", "q0", other="q0_new"), LMOp("X", "q0_new", phase=AffinePhase(Fraction(1, 1)))),
        regime="cptp",
    )
    assert compute_stats(c_rst)["peak_qubits"] == 1

    # 7. to_qiskit live-slot permutation around measured qubits + initial_zero_qubits metadata
    pytest.importorskip("qiskit")
    c_meas_ord = LinearMapCircuit(
        inputs=("q0", "q1", "q2"),
        outputs=("q2", "q1"),
        ops=(
            LMOp("H", "q0"),
            LMOp("CX", "q0", "q1"),
            LMOp("MZ", "q0", other="c0"),
            LMOp("Z", "q2", phase=AffinePhase(Fraction(1, 4))),
        ),
        classical_outputs=("c0",),
        regime="cptp",
    )
    qc_mo = to_qiskit(c_meas_ord)
    assert qc_mo.metadata["initial_zero_qubits"] == []
    rt_mo = from_qiskit(qc_mo)
    assert verify_equivalence(c_meas_ord, rt_mo, atol=1e-10)["equivalent"] is True

    c_anc_meta = LinearMapCircuit(
        inputs=("q0",), outputs=("q0", "a0"),
        ops=(LMOp("PZ", "a0"), LMOp("CX", "q0", "a0")),
        regime="isometry",
    )
    qc_am = to_qiskit(c_anc_meta)
    assert qc_am.metadata["initial_zero_qubits"] == [1]

    # 8. OpenQASM sanitizer edge cases (comments, quoted semicolons, single-line /, custom gate { reset },
    #    invalid ccx warning, SWAP(a,a) fold) & direct Frobenius + large-numerator Fraction phases
    qasm_comment = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\n'
        '// /* comment start inside line comment\n'
        'h q[0];\ncx q[0],q[1];\n'
        '/* real block comment */\n'
        't q[1];\n'
    )
    r_cm = compile_unitary(qasm_comment, gen=33)
    assert r_cm["verified"] is True and r_cm["init_stats"].total_gates == 3

    r_inline = compile_unitary('openqasm 2.0; include "qelib1.inc"; qreg q[1]; rz(pi/2) q[0];', gen=33)
    assert r_inline["verified"] is True and r_inline["init_stats"].total_gates == 1
    # Single-line QASM with angle division without OPENQASM header must NOT trigger FileNotFoundError
    with pytest.raises((TypeError, ValueError)):
        compile_unitary("qreg q[1]; rz(pi/2) q[0];", gen=33)

    from luwu.unitary import _split_qasm_statements
    stmts_quoted = _split_qasm_statements(
        'OPENQASM 2.0;\ninclude "foo;reset q[0];bar.inc";\nqreg q[1];\nh q[0];\n'
    )
    assert len(stmts_quoted) == 4 and stmts_quoted[1] == 'include "foo;reset q[0];bar.inc";'

    qasm_bad_gate = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
        'gate sneaky a { reset a; }\n'
        'qreg q[1];\nsneaky q[0];\n'
    )
    with pytest.raises(ValueError, match="compile_linear_map"):
        compile_unitary(qasm_bad_gate, gen=33)

    with warnings.catch_warnings(record=True) as w_ccx:
        warnings.simplefilter("always")
        r_ccx = compile_unitary(
            'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nccx q[0],q[1],q[0];\nh q[1];\n',
            gen=33,
        )
        assert r_ccx["verified"] is True and r_ccx["init_stats"].total_gates == 1
        assert any("duplicate-qubit" in str(x.message) for x in w_ccx)

    c_swap_self = zx.Circuit(2)
    c_swap_self.add_gate("SWAP", 0, 0)
    c_swap_self.add_gate("HAD", 1)
    r_sw = compile_unitary(c_swap_self, gen=33)
    assert r_sw["verified"] is True and r_sw["init_stats"].total_gates == 1

    c_id1 = zx.Circuit(1)
    c_eps = zx.Circuit(1)
    c_eps.add_gate("ZPhase", 0, phase=Fraction(1, 10**9))
    assert fast_unitary_equivalent(c_id1, c_eps, atol=1e-10) is False
    assert fast_unitary_equivalent(c_id1, c_eps, atol=1e-8) is True

    # Large-numerator Fraction phases must reduce mod 2 before float() in circuit_to_unitary_fast
    c_t1 = zx.Circuit(1)
    c_t1.add_gate("T", 0)
    for shift in (60, 1050):
        c_hi = zx.Circuit(1)
        c_hi.add_gate("ZPhase", 0, phase=Fraction((1 << shift) + 1, 4))
        assert fast_unitary_equivalent(c_hi, c_t1, atol=1e-12) is True

    # 9. scaling_generators small-n & max_dist ValueError guards
    for fn, bad_arg in [
        (sg.build_pauli_trotter, 1),
        (sg.build_approx_qft, 0),
        (sg.build_qaoa_ring_chords, 3),
        (sg.build_qft, 0),
        (sg.build_mqt_ghz, 0),
        (sg.build_mqt_graphstate_ring_chords, 3),
        (sg.build_mqt_bv, 1),
        (sg.build_mqt_dj, 1),
        (sg.build_mqt_qpe_exact, 1),
        (sg.build_gf2_mult_circuit, 0),
        (sg.build_4body_chemistry_n4, 3),
    ]:
        with pytest.raises(ValueError):
            fn(bad_arg)
    with pytest.raises(ValueError):
        sg.build_approx_qft(4, max_dist=0)

    # 10. CLI smoke check: empty --qasm exits non-zero cleanly (does not silently run demo)
    repo_root = Path(__file__).resolve().parents[1]
    proc_empty = subprocess.run(
        [sys.executable, "-B", str(repo_root / "scripts" / "run_benchmark.py"), "--qasm"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc_empty.returncode != 0
    proc_mq0 = subprocess.run(
        [sys.executable, "-B", str(repo_root / "scripts" / "run_benchmark.py"), "--linear-map", "--max-qubits", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc_mq0.returncode != 0 and "max_qubits=0" in proc_mq0.stdout
