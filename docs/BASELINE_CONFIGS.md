# Full External Compiler Configurations and Adapter Reference

This document provides the complete, verbatim configuration of every external compiler evaluated in the *LuWu* manuscript (Figs. 2–4) and Technical Appendix (`docs/Technical_Appendix.pdf`, Tables S1–S7 and Figs. S1–S2).

## Shared Hardware, Threading, and Verification Protocol

- **CPU:** Intel Xeon Platinum 8378HC (all-to-all connectivity, `coupling_map=None`).
- **Single-threaded per-worker pinning:**
  ```bash
  export OMP_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1
  export RAYON_NUM_THREADS=1
  ```
- **Common input representation:** Identical zero-SWAP basic-gate circuits (`to_basic_gates()`). Two upstream files containing invalid self-targeting gates (`90` $\mathrm{CCZ}(a,b,a) \to \mathrm{CZ}(a,b)$ in the 58-qubit Feynman modular adder; `23` self-targeting CNOT/$R_{ZZ}$ gates in QASMBench 1,000q 3-SAT QAOA) were cleaned identically for all compilers.
- **Scoring & equivalence verification:** All outputs are scored over the same native gate set `{H, X, Z, S, Sdg, T, Tdg, SX, Rz, Rx, CX, CZ}` (output SWAPs count as 3 CNOTs in 2Q and total gate counts and depth 1 in pre-expansion parallel depth). Final Exp 20 hardened-adapter sweeps ran in low-contention 12-worker batches with compile-only 240 s timers excluding process startup and import overhead. Every adapter configuration passed exact $2^n \times 2^n$ unitary verification via `pyzx.compare_tensors` on $\le 10$-qubit Clifford+$T$ and continuous-rotation test circuits before large-scale benchmarking.

---

## Per-Tool Exact Configurations

### 1. *LuWu* (G33)
- **Implementation:** Zero-dependency C++11 (`luwu/_luwu_native.cpp`, built with `g++ -O3 -fwrapv -march=native`).
- **Invocation:** `compile_unitary(circuit, gen=33)` (deterministic 9 of 17 elementary ZX rules in sandbox $\mathcal{A}$ + linear-time $D=0$ trace replay certification).
- **Builds:** Default engine (`python scripts/build_native.py`) in Tables S1 and S3–S5; unthrottled Tarjan-SCC build (`python scripts/build_native.py --unthrottled` or `LUWU_UNTHROTTLED=1 pip install -e .`, defining `-DLUWU_UNTHROTTLED`, `exp18_fig4_unthrottled_vs_N.json`) in Fig. 4 & Table S6.
- **Cutoff:** 240 s/circuit (0 timeouts across all 212 unitary circuits and 60 random circuits).

### 2. Qiskit (`qiskit` 1.4.5, Rust + Python)
- **Invocation (`scripts/baseline_adapters.py`):**
  ```python
  transpile(qc, basis_gates=BASIS, optimization_level=3, seed_transpiler=42)
  ```
  with `coupling_map=None` (all-to-all).
- **Target bases:**
  - **NISQ basis (Table S1):** `["cx", "cz", "rz", "sx", "x"]`
  - **Input-preserving `BasicBasis` (Fig. 2, Tables S3 & S5):** `["cx", "cz", "h", "s", "sdg", "t", "tdg", "x", "z", "sx", "rz"]` (omitting `"rx"` to avoid ZXZ Euler non-Clifford rotation bloat on Pauli–Trotter workloads)
- **Phase snapping:** `snap_phase_multiple_of_pi(tol=1e-10)` with genuine `1e-12` ($\times \pi$) zero threshold and `10**12` fallback rational denominator (preserving small QFT/QPE phases without silent truncation).
- **Non-unitary suite (Table S2, Appendix C.1):** `optimization_level=3`, `seed_transpiler=42`, evaluated in both NISQ and input-preserving `BasicBasis` (`exp20_linear_map_64_fair_baselines.json`), both natively (`Qiskit O3+`) and with unitary-dilation wrapping (`Qiskit U_dil`).
- **Cutoff:** 240 s/circuit (compile-only timer in Exp 20).

### 3. Quantinuum TKET (`pytket` 1.22.0, C++)
- **Invocation (`scripts/baseline_adapters.py`):**
  ```python
  tkc = pyzx_to_tket(circuit)
  FullPeepholeOptimise(allow_swaps=False).apply(tkc)   # target_2qb_gate=OpType.CX, no forced swap insertion
  RemoveRedundancies().apply(tkc)
  tkc.replace_implicit_wire_swaps()
  out = tket_to_pyzx(tkc)
  ```
- **Single-qubit canonicalization:** `tket_to_pyzx` computes the exact $2\times 2$ unitary matrix of every `OpType.TK1` and `OpType.U3` gate (`_emit_1q_zx_euler`) and recognizes exact 1-gate ($I, Z, S, S^\dagger, T, T^\dagger, R_z, X, \sqrt{X}, R_x, H$) and exact 2-gate native operators ($R_z\text{--}H$, $H\text{--}R_z$, $R_x\text{--}R_z$, $R_z\text{--}R_x$) via linear projective Frobenius distance $< 10^{-11}$ before falling back to $R_z\text{--}R_x\text{--}R_z$, preventing both artificial 3-gate Hadamard expansion and spurious non-Clifford rotation inflation (`exp20_unseen131_fair_final.json`, `exp20_random60_fair_final.json`, `exp20_linear_map_64_fair_baselines.json`, used across Tables S1–S3, S5 and Figs. 3, S2).
- **Cutoff:** 240 s/circuit (compile-only timer in Exp 20).

### 4. PyZX (`pyzx` 0.10.0, Python)
- **`PyZX-T` (PyZX Teleport, Fig. 3 & Table S1):**
  ```python
  g = zx.teleport_reduce(circuit.to_graph())
  c_out = zx.Circuit.from_graph(g)
  out = zx.optimize.basic_optimization(c_out.to_basic_gates())
  ```
- **Composed pipelines (Fig. 3, Table S3, Appendix D.1):**
  - `PyZX-TP -> TKET` (Fig. 3 Panel 2, Table S3; 86/131 completed): retains `basic_optimization` before `run_tket_full_peephole(allow_swaps=False)`.
  - `PyZX-T* -> TKET` (Appendix D.1; 87/131 completed): runs `zx.teleport_reduce` **without** `basic_optimization` before `run_tket_full_peephole(allow_swaps=False)`.
  - `PyZX-TP -> Qiskit (Basic/NISQ)` (Table S3 & Appendix D.1; 93/131 completed): retains `basic_optimization` before Qiskit O3.
- **`PyZX FullReduce` (Tables S1 & S5):**
  ```python
  g = circuit.to_graph()
  zx.full_reduce(g)
  g.normalize()
  ext = zx.extract_circuit(g.copy())  # defaults: optimize_czs=True, optimize_cnots=2, up_to_perm=False
  out = zx.optimize.basic_optimization(ext.to_basic_gates())
  ```
- **`PyZX FullOpt` (Table S3, Clifford+$T$ only):** `zx.optimize.full_optimize(circuit.to_basic_gates(), quiet=True)`.
- **Non-unitary suite (Table S2, Appendix C.1):** `full_reduce + extract_circuit + basic_optimization` on supported purely unitary F5 circuits (11/64 completed).
- **Cutoff:** 240 s/circuit (end-to-end compile-only timer for composed pipelines).

### 5. QuiZX (`quizx` 0.3.0, Rust + Python)
- **Invocation (`scripts/baseline_adapters.py`):**
  ```python
  g = circuit.to_graph(backend="quizx-vec")
  quizx.full_simp(g)
  c_ext = quizx.extract_circuit(g)
  out = zx.optimize.basic_optimization(c_ext.to_basic_gates())
  ```
  Note: `quizx 0.3.0` does not expose `teleport_reduce`. On the 64-circuit non-unitary suite (Table S2, `QuiZX 0.3.0 FullSimp`), `quizx.full_simp` + `quizx.extract_circuit` runs without the PyZX `basic_optimization` post-pass (12/64 completed). The `No extractible vertex found` failures on 2 unseen circuits and 5/5 256-qubit random circuits reflect an upstream `quizx 0.3.0` extractor defect subsequently fixed in `quizx 0.4.0`.
- **Cutoff:** 240 s/circuit (`RAYON_NUM_THREADS=1`).

### 6. VOQC (`mlvoqc` 0.3.0, commit `40548f3`, OCaml 4.14.2)
- **Invocation:** Coq-verified `optimize_nam` pass over exact rational `rzq` angles via flat VOQC CLI (`voqc_cli in.voqc out.voqc nam`).
- **Post-folding:** Generalized exact linear-time `fold_nam_to_native_basic` reversing $H(q)$-conjugable multi-gate NAM runs ($H(q)\text{--}[\mathrm{op}_1,\dots,\mathrm{op}_r]\text{--}H(q)$ over $\mathrm{CNOT}(*,q)$, $\mathrm{CZ}(*,q)$, $R_z(q)$, and $R_x(q)$ gates, $H\text{--}\mathrm{CNOT}\text{--}H \to \mathrm{CZ}$, $H\text{--}R_z\text{--}H \to R_x$, $H\text{--}X\text{--}H \to Z$, $H\text{--}H \to I$, and adjacent $Z$/$X$ rotation merging; `exp20_unseen131_nam_folded_final.json`, `exp20_random60_fair_final.json`).
- **Cutoff:** 240 s/circuit (12-worker compile-only sweep in Exp 20).

### 7. Feynman (`feynopt` 0.1.0.0, commit `d2c382a`, GHC 8.10.7)
- **Invocation:**
  - **Primary comparison (Fig. 3, Table S3):** `feynopt -purecircuit -O3 in.qasm` (phase folding + state folding + simplify + CNOT minimization).
  - **Phase-folding mode (Tables S3 & S5):** `feynopt -purecircuit -O2 in.qasm`.
  - **Excluded modes:** Upstream `-O4` crashes (`Incompatible matrix dimensions`) or produces non-equivalent unitaries on benchmark circuits (`mod5_4`, `qft_6q`, `rand_6q`); `-apf`/`-ppf` omit two-qubit reduction and time out beyond ~29-qubit QFT.
- **Post-processing:** `snap_phase_multiple_of_pi(tol=1e-10)` ($10^{-12}\pi$ zero threshold) + exact linear-time `fold_nam_to_native_basic` (generalized multi-gate folding for Unseen-131 `-O2` and Random-60 `-O2`/`-O3`; single-gate folding for Unseen-131 `-O3`; `exp19_feynman_o3_folded_unseen131.json`, `exp20_unseen131_nam_folded_final.json`, `exp20_random60_fair_final.json`).
- **Cutoff:** 240 s/circuit.

### 8. GUOQ 1.0 (`wisq` 0.2.7, OpenJDK 21)
- **Official exact configuration (matching `wisq/guoq.py` for `approximation_epsilon=0`):**
  ```bash
  java -Xmx3g \
       -XX:ActiveProcessorCount=1 -XX:ParallelGCThreads=1 -XX:ConcGCThreads=1 \
       -ea -cp guoq.jar qoptimizer.Optimizer \
       --rules-dir <wisq/lib/rules> \
       -g NAM -opt TOTAL -resynth NONE --seed 42 \
       -out <tmpdir> -job job1 in.qasm
  ```
  Note: `BQSKIT` performs approximate numerical resynthesis ($\epsilon > 0$) and `SYNTHETIQ` targets discrete Clifford+$T$ with approximate rotation synthesis; `-resynth NONE` is `wisq`'s exact-mode default.
- **Budgets:** **3,600 s (1 hour) per circuit** on all 74 unseen circuits with $\le 5{,}000$ input gates (`exp19_superopt_1h_unseen74.json`, used in Fig. 3 and Table S3; 74/74 completed), alongside 240 s sweeps archived in the JSONs (Appendix D.1) and Table S5.
- **Post-folding:** Exact linear-time single-gate `fold_nam_to_native_basic` on 1-hour (`exp19_superopt_1h_unseen74.json`, Table S3) and archival 240 s (`exp17_fair_unseen131.json`, Appendix D.1) Unseen-74 runs; archival full Unseen-131 240 s runs (`unitary_unseen131_extended_baselines.json`) and Random-60 (Table S5) are unfolded.

### 9. Quartz 0.1.0 (commit `03507a9`, C++17, GCC 12.4.0)
- **Official C++ driver (`scripts/quartz_cli_official.cpp`):**
  1. Load OpenQASM 2.0 in NAM $\pi$-multiple format (`Graph::from_qasm_file`) with v0.2.0 `Nam_5_3_complete_ECC_set.json` (the legacy v0.1.0 `nam_ecc.json` schema in the repository segfaults v0.2.0 `EquivalenceSet::load_json`).
  2. Run Quartz's official built-in preprocessing: `graph->rotation_merging(GateType::rz)` followed by `graph->constant_and_rotation_elimination()`.
  3. Run `graph->optimize(&ctx, eqs, "circ", false, nullptr, -1.0, timeout_sec, "", sopts)` with `sopts.compress_candidates = true` (eliminating prior OOMs and yielding **74/74 = 100% completion**) and default gate-count cost objective.
  4. Export via `graph_opt->to_qasm(false, false, 15)` (15-digit floating-point rotation precision).
  5. Separate discrete Clifford+$T$ evaluation (Table S3): `Clifford_T_5_3_complete_ECC_set.json` without `rz` merging on the 38 Clifford+$T$ $\le 5{,}000$-gate circuits (37/38 completed).
- **Budgets:** **3,600 s (1 hour) per circuit** (+ 600 s outer slack for `greedy_optimize` + flush) on all 74 unseen circuits with $\le 5{,}000$ gates (`exp19_superopt_1h_unseen74.json`, used in Fig. 3 and Table S3; 74/74 completed), alongside archival 240 s sweeps discussed in Appendix D.1.
- **Post-folding:** Exact linear-time single-gate `fold_nam_to_native_basic` on 1-hour (`exp19_superopt_1h_unseen74.json`, with `rotation_merging`, Table S3) and archival 240 s (`exp17_fair_unseen131.json`, Appendix D.1) Unseen-74 runs; archival full Unseen-131 240 s runs (`unitary_unseen131_extended_baselines.json`) are unfolded.
