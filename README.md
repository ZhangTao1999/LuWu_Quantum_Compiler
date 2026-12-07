# LuWu: An Efficient, Universal and Scalable Quantum Circuit Optimizer

**Authors:** Tao Zhang, Linghui Chen, and Hui Zhai  
**Paper:** [arXiv:2612.04231](https://arxiv.org/abs/2612.04231) · **Technical Appendix:** [docs/Technical_Appendix.pdf](docs/Technical_Appendix.pdf)

*LuWu* is a universal, scalable quantum circuit optimizer based on the ZX-calculus, discovered through a human-AI collaborative evolutionary workflow. For unitary optimization (generations **G0–G33**, with **G33 = LuWu**), every rewrite executes strictly inside a fixed sandbox of 17 elementary ZX-calculus rewrite rules (11 implemented in C++11, 9 invoked by G33), guaranteeing exact unitary equivalence by construction for bounded-denominator rational multiples of $\pi$ without exponential state-vector simulation or global graph extraction. By making brief, bounded excursions into non-circuit ZX diagrams ($D > 0$) and returning directly to circuit-like diagrams ($D = 0$), *LuWu* captures nonlocal cancellations up to 8,192 qubits. Extending the same graphical representation with non-unitary $\mathrm{ZX}_\perp$ rewrites, multi-controlled algebraic factoring, and bounded small-width ($\le 10$-qubit) state-preparation/local-amplitude synthesis in Python (outside the 17-rule C++11 kernel) paired with the C++11 unitary engine on contiguous unitary blocks ($\le 2{,}048$ qubits) optimizes general linear maps, quantum-classical channels, and dynamic circuits (**G0–G6**, plus an optional active dynamic software mode **G7**) up to 1,024 qubits.

---

## Installation

*LuWu* requires **Python >= 3.9** (`numpy`, `pyzx`). For full native speed and generation-specific G0–G33 unitary compilation on large circuits (hundreds to thousands of qubits), a **64-bit GCC or Clang C++11 compiler** supporting `__int128` (`g++` or `clang++`, e.g., on Linux, macOS, WSL, or MinGW-w64; MSVC and 32-bit targets are not supported) is recommended.

```bash
git clone https://github.com/ZhangTao1999/LuWu_Quantum_Compiler.git
cd LuWu_Quantum_Compiler
pip install -e .
```

If a GCC or Clang C++11 compiler is available on `PATH` on Linux or macOS, `pip install -e .` automatically builds the zero-dependency C++11 extension `luwu._luwu_native`. On Windows with MinGW-w64 `g++` (where `setuptools` defaults to MSVC and skips the C++ extension), or to build explicitly on any platform, run:

```bash
python scripts/build_native.py                    # default native -march=native build
python scripts/build_native.py --unthrottled      # unthrottled Tarjan-SCC build (Fig. 4 / Table S6; -DLUWU_UNTHROTTLED)
python scripts/build_native.py --no-march-native  # portable binary
```

To build the unthrottled Tarjan-SCC variant via `pip`, set `LUWU_UNTHROTTLED=1 pip install -e .`. If no GCC/Clang compiler is present, installation still succeeds and `luwu` transparently falls back to its generation-agnostic pure-Python elementary-axiom sandbox engine on small/medium circuits. Optional benchmark/test extras can be installed with `pip install -e ".[benchmarks,dev]"`.

---

## Quickstart

*(Run the snippets below from the repository root so `benchmarks/` is on Python's module path.)*

### 1. Unitary Circuit Compilation (G0–G33, default G33 = LuWu)

```python
from benchmarks.scaling_generators import build_cuccaro_adder
from luwu import compile_unitary

circ = build_cuccaro_adder(16)  # 34-qubit fault-tolerant ripple-carry adder
res = compile_unitary(circ, gen=33)
print(res["verified"], res["init_stats"].basic_t_count, "->", res["stats"].basic_t_count)
```

### 2. General Linear-Map, Non-Unitary, and Dynamic Circuits (G0–G6 & optional G7)

```python
from benchmarks.linear_map_suite import build_linear_map_benchmark
from luwu import compile_linear_map

entry = build_linear_map_benchmark("f1_qec_enc_steane_7q")  # Steane [[7,1,3]] encoder (core deps only)
res = compile_linear_map(entry["circuit"], gen_id=6, verify=True)  # use gen_id=7 (default allow_active_dynamic=None applies to F5)
print(res["verified"], res["init_stats"]["depth_2q"], "->", res["stats"]["depth_2q"])
```

Run the included demos:

```bash
python examples/demo_unitary.py
python examples/demo_linear_map.py
```

---

## Repository Map

```text
LuWu_Quantum_Compiler/
├── luwu/                       # Core compiler package (unitary G0–G33 + non-unitary G0–G7)
│   ├── __init__.py             # Public API: compile_unitary, compile_linear_map, verifiers
│   ├── _luwu_native.cpp        # Zero-dependency C++11 unitary engine & O(|V|+|E|) D=0 certifier
│   ├── unitary.py              # Unitary driver (G0–G33 -> native C++11 or pure-Python fallback)
│   ├── atomic_kernel.py        # 17-axiom elementary ZX sandbox & independent trace replayer
│   ├── atomic_macros.py        # Elementary-axiom composite rewrites (Python fallback)
│   ├── python_engine.py        # Pure-Python elementary-axiom compiler fallback
│   ├── _extract_helpers.py     # Python-fallback-only helpers (unused by C++11 G0–G33)
│   ├── circuit_like.py         # Structural distance D(G, P) & O(|V|+|E|) direct circuit readout
│   ├── metrics.py              # Gate counts, depth, and exact small-circuit unitary oracle
│   ├── linear_map_ir.py        # General linear-map / dynamic circuit IR & Qiskit/PyZX adapters
│   ├── linear_map_oracle.py    # Exact linear-map, Choi-channel, and causal/acyclicity verifiers
│   ├── linear_map_passes_core.py  # Non-unitary core passes G0–G3
│   ├── linear_map_passes_adv.py   # Non-unitary advanced passes (LCU/MBQC/MBU/active-dynamic)
│   ├── _evo_f1_isometry.py     # Clean-ancilla AND/unzip, dual stabilizer peeling & |0>-tree rebalance
│   ├── _evo_f2_open_qec.py     # Projective stabilizer idempotence, discard-tail Euler & QEC scheduling
│   ├── _evo_f3_dynamic.py      # Det-meas/Rzz boundary, PX(0) shift, cond-CZ & generalized WB collapse
│   ├── _evo_f4_lcu_select.py   # Gray toggle telescoping, GF(2) Mobius MUX & radix-3 MCX/CCZ factoring
│   ├── _evo_f5_unitary_alg.py  # Venn-atom commuting Pauli trees, Z-epoch scheduling & symplectic Clifford
│   ├── _evo_g5_bridge.py       # Peak-preserving epoch coalescing & 2,048q native C++11 G33 island bridge
│   └── linear_map_compiler.py  # Unified non-unitary compiler driver (G0–G6 + optional G7) & trace auditor
├── benchmarks/
│   ├── MANIFEST.json           # Registry of all 212 public unitary circuits (81 discovery + 131 unseen)
│   ├── linear_map_suite.py     # Deterministic generator for all 64 non-unitary/dynamic circuits (F1–F5)
│   └── scaling_generators.py   # Parametric unitary generators (Cuccaro, Toffoli/MCX, Trotter, AQFT, QAOA)
├── docs/
│   ├── Technical_Appendix.pdf  # Formal ZX proofs, evaluation protocols, full benchmark tables (S1–S7), scaling/memory analysis, and verification details
│   └── BASELINE_CONFIGS.md     # Complete verbatim configurations, versions, commits, CLI flags, seeds, and budgets for all external compilers
├── examples/
│   ├── demo_unitary.py         # Unitary optimization & D=0 certification demo
│   └── demo_linear_map.py      # Non-unitary / dynamic optimization (F1–F5, G6 & optional G7) demo
├── scripts/
│   ├── build_native.py         # Cross-platform C++11 builder for luwu._luwu_native
│   ├── baseline_adapters.py    # Exact Qiskit/TKET/PyZX/QuiZX adapters, 2x2 TKET 1Q canonicalizer, and O(N) NAM post-folding pass
│   ├── quartz_cli_official.cpp # Official Quartz 0.1.0 C++ driver (rotation_merging + Nam_5_3 ECC + compress_candidates)
│   ├── run_benchmark.py        # CLI runner for OpenQASM/QC files and the 64-circuit linear-map suite
│   └── verify_paper_tables.py  # Reproduces and asserts all headline paper tables from results/*.json
├── results/
│   ├── unitary_212_g0_g33.json                 # Summary metrics across 212 unitary circuits (G0–G33 + Qiskit O3)
│   ├── unitary_unseen131_baselines.json        # External universal baselines (PyZX, TKET, QuiZX) on Unseen-131
│   ├── unitary_unseen131_extended_baselines.json # Extended baselines & ablations (VOQC, Feynman, GUOQ, Quartz, composed pipelines, Qiskit BasicBasis)
│   ├── unitary_random_clifford_t_60.json       # Zero-shot random Clifford+T benchmark (60 circuits, 8–1,024 qubits, 12 optimizers; Appendix E, Table S5 & Fig. S2)
│   ├── scaling_g33_median5.json                # Archival median-of-5 single-core qubit-width scaling runtimes up to 8,192 qubits
│   ├── exp16_pyzx_raw_tket_unseen131.json      # Archival pre-Exp-20 raw PyZX Teleport -> TKET ablation on Unseen-131 (superseded by exp20_unseen131_fair_final.json)
│   ├── exp16_scaling_and_memory_vs_N.json      # Adaptive-budget gate-count scaling runs & supplementary random geometries (Appendix F)
│   ├── exp16c_true_memory_vs_N.json            # Adaptive-budget isolated fresh-process peak RSS (VmHWM) scaling runs
│   ├── exp17_fair_unseen131.json               # Fair adapter-fixed re-benchmarks on Unseen-131 (superseded on TKET/VOQC/Feynman-O2 by Exp 20; retains Quartz Clifford+T ECC & 240 s folded GUOQ/Quartz; Table S3)
│   ├── exp17_fair_random60.json                # Archival pre-Exp-20 Random-60 re-benchmarks (10/10 8q Qiskit tensor checks; superseded by exp20_random60_fair_final.json)
│   ├── exp17_fig4a_baselines_seq1core.json     # Sequential single-core Qiskit O3 BasicBasis & VOQC runtime scaling reference curves (Appendix F)
│   ├── exp17_g33_mod5_4_trace.json             # Recorded 474-step C++11 LuWu (G33) trace on mod5_4 for Fig. 1(c) & Appendix A.3
│   ├── exp18_fig4_unthrottled_vs_N.json        # Unthrottled Tarjan-SCC Fig. 4 runtime, non-decaying reduction stability, and isolated VmHWM memory across 4 families (Fig. 4 & Table S6)
│   ├── exp19_feynman_o3_folded_unseen131.json  # Fair adapter-fixed Feynman -purecircuit -O3 (1e-10 snap + O(N) folding) on Unseen-131 (Fig. 3 & Table S3)
│   ├── exp19_superopt_1h_unseen74.json         # Official 1-hour (3,600 s/circuit) GUOQ 1.0 & Quartz 0.1.0 (with rotation_merging) benchmarks on <=5k Unseen-74 (Fig. 3 & Table S3)
│   ├── exp20_unseen131_fair_final.json         # Exp 20 hardened-adapter re-benchmarks on Unseen-131 (TKET allow_swaps=False & 1-/2-gate 1Q, Qiskit BasicBasis w/o "rx", 1e-12*pi zero snap; Tables S1, S3, S4, Figs. 2–3)
│   ├── exp20_unseen131_nam_folded_final.json   # Exp 20 generalized multi-gate O(N) NAM post-folding on Unseen-131 for VOQC & Feynman -O2 (Fig. 3, Tables S3–S4)
│   ├── exp20_random60_fair_final.json          # Exp 20 hardened-adapter re-benchmarks on Random-60 (70/70 exact 8q verified; Table S5 & Fig. S2)
│   ├── exp20_linear_map_64_fair_baselines.json # Exp 20 fair-adapter non-unitary baselines (Qiskit BasicBasis & fixed-1Q TKET with 17/17 exact Tier 1/2 checks; Table S2)
│   └── linear_map_64_g0_g6.json                # Summary metrics across 64 linear-map circuits (G0–G6 + baselines)
├── tests/                      # pytest suite (unitary, linear-map, negative/edge cases, and paper-table verification)
├── pyproject.toml              # Package metadata & optional extras
├── requirements.txt            # Core runtime dependency list
├── setup.py                    # Optional C++11 extension build hook
├── CITATION.cff                # Machine-readable citation metadata (arXiv:2612.04231)
└── LICENSE                     # MIT License
```

---

## Reproducing Paper Headline Results

For formal ZX-calculus proofs, complete evaluation protocols, benchmark tables (`Tables S1–S7`, including the consolidated full configuration table for all external compilers in Appendix G / `Table S7`), scaling/memory analysis, and verification details accompanying the main manuscript, see [`docs/Technical_Appendix.pdf`](docs/Technical_Appendix.pdf) and [`docs/BASELINE_CONFIGS.md`](docs/BASELINE_CONFIGS.md) (with exact Python/C++ adapter code in [`scripts/baseline_adapters.py`](scripts/baseline_adapters.py) and [`scripts/quartz_cli_official.cpp`](scripts/quartz_cli_official.cpp)).

All unitary summary JSONs from the single-core Intel Xeon Platinum 8378HC evaluation (240 s timeout per circuit), together with the 64-circuit general linear-map summary JSON (`linear_map_64_g0_g6.json`, pairing single-core sequential workstation timings for *LuWu* G0–G6 with Xeon node timings for external baselines), are bundled in `results/`. Verify every headline table in the paper and technical appendix directly from the raw summary data:

```bash
python scripts/verify_paper_tables.py
pytest
```

### Summary of Headline Results

**Unitary Compilation — 131 Unseen Large Circuits (12 to 8,192 qubits, 7.17M input gates; 240 s timeout):**

| Compiler | Completed | $R_T$ | $R_{\mathrm{2Q}}$ | $R_{\mathrm{Tot}}$ | $R_{\mathrm{Dep}}$ | $Q_{\mathrm{agg}}$ | Single-Core Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LuWu (G33, C++11)** | **131/131** | **+57.14%** | **+28.10%** | **+50.81%** | **+47.32%** | **+45.84%** | **132.7 s (1.0×)** |
| Qiskit 1.4.5 O3 | 130/131 | +17.27% | +3.81% | +9.70% | −6.81% | +5.99% | 796.8 s (6.0×) |
| PyZX Teleport | 92/131 | +1.80% | +0.92% | +1.78% | +0.89% | +1.35% | 11,722.9 s (88.4×) |
| TKET FullPeephole | 101/131 | +1.06% | +1.46% | +2.10% | +0.13% | +1.19% | 10,710.9 s (80.7×) |
| PyZX FullReduce | 73/131 | +0.94% | −2.50% | −0.03% | −0.94% | −0.63% | 17,070.3 s (128.7×) |
| QuiZX 0.3.0 BasicOpt | 98/131 | +2.75% | −21.33% | −5.71% | −10.09% | −8.59% | 8,509.3 s (64.1×) |

- **Full Unified-212 corpus (81 discovery + 131 unseen, 10.64M gates):** *LuWu* (G33) reaches $Q_{\mathrm{agg}} = 47.22\%$ in 234.3 s (5.1× faster than Qiskit O3 at $6.68\%$), passing 212/212 $D = 0$ certifications.
- **Extended baselines, fair adapter re-benchmarks, and 1-hour official superoptimizer budgets (Appendix D, Tables S3–S4, Fig. 3):** After eliminating basis-translation artifacts (disabling forced swap insertion in TKET via `allow_swaps=False`, exact $2\times 2$ 1- and 2-gate TKET canonicalization via projective Frobenius distance $<10^{-11}$, tightened $10^{-10}\pi$ snapping with $10^{-12}\pi$ zero threshold and $10^{12}$ fallback denominator, Qiskit `BasicBasis` omitting `"rx"`, and exact $O(N)$ NAM-to-native post-folding—generalized multi-gate $H(q)$-conjugable folding in Exp 20 for VOQC and Feynman `-O2`, and single-gate folding in Exp 17/19 for Feynman `-O3`, GUOQ, and Quartz; `exp17_fair_unseen131.json`, `exp20_unseen131_fair_final.json`, `exp20_unseen131_nam_folded_final.json`, `exp19_feynman_o3_folded_unseen131.json`, `exp19_superopt_1h_unseen74.json`), *LuWu* matches or exceeds every baseline across all four individual metrics ($T$, 2Q, total, depth) on every baseline's completed subset: `PyZX-T` (92/131), `PyZX-TP -> TKET` (Fig. 3 Panel 2, 86/131, *LuWu* `49.8%/30.4%/53.3%/53.0%` vs. `48.9%/23.7%/38.9%/25.4%`, $Q_3 = +44.4\%$ vs. $+32.7\%$), raw `PyZX-T* -> TKET` (87/131, *LuWu* `49.2%/31.2%/53.1%/53.7%` vs. `48.4%/23.9%/34.0%/18.4%`), **VOQC** `optimize_nam` (109/131, $Q_3 = +27.1\%$ matched vs. *LuWu* $+40.5\%$), **Feynman** `-O3` (67/131, $R_T = +47.3\%$ vs. $+47.3\%$, $R_{\mathrm{2Q}} = +14.7\%$ vs. $+42.1\%$, $R_{\mathrm{Tot}} = +33.6\%$ vs. $+59.1\%$, $R_{\mathrm{Dep}} = -61.0\%$ vs. $+54.7\%$, $Q_3 = +0.3\%$ vs. $+48.1\%$; `-O2` 106/131, $Q_3 = +17.1\%$ vs. $+43.4\%$), and—even under full **1-hour (3,600 s) per-circuit official budgets** across all 74 unseen circuits ($\le 5\text{k}$ gates, 74 CPU-hours each vs. 1.80 s total for *LuWu*)—exact **GUOQ 1.0** (74/74, `37.3%/19.0%/33.0%/15.4%`, $Q_3 = +23.9\%$ vs. *LuWu* `41.6%/23.8%/44.1%/54.1%`, $Q_3 = +39.8\%$) and **Quartz 0.1.0** with built-in `rotation_merging(rz)` and candidate compression (74/74, `34.0%/12.1%/29.0%/11.6%`, $Q_3 = +19.2\%$ vs. *LuWu* $+39.8\%$; plus `Clifford_T_5_3` ECC at 240 s cutoff on 37/38 Clifford+$T$, $Q_3 = +6.1\%$ vs. $+44.1\%$). Across the 38 circuits whose algorithm families have zero instances in Discovery-81, *LuWu* achieves $Q_{\mathrm{agg}} = +29.98\%$ ($Q_3 = +21.27\%$, 38/38 compiled).
- **Gate-count runtime & peak memory scaling (Fig. 4 & Appendix F, Table S6):** Under the unthrottled Tarjan-SCC build (`python scripts/build_native.py --unthrottled`, `exp18_fig4_unthrottled_vs_N.json`), single-core runtime scales nearly linearly with input gate count $N$ ($\beta \in [1.10, 1.26]$ across $\mathrm{GF}(2^m)$ modular multiplication $N \propto n^2$, synthetic 4-body parity gadgets $N \propto n^4$, Cuccaro adders up to 16,386 qubits, and random Clifford+$T$ circuits up to 256,000 gates), while optimization quality on random Clifford+$T$ stays completely flat with no decay across $N = 10^3$–$2.56\times 10^5$ ($T$: 33%–35%, depth: 25%–27%, total: 18%–19%, 2Q: 6.4%–7.7%). Isolated fresh-process peak resident memory (`VmHWM`) scales as $\Delta\mathrm{VmHWM} \propto N^{\gamma}$ with $\gamma \in [0.87, 0.93]$ ($2.2$–$6.1$ KiB/gate across $N \ge 10^3$, converging to $2.2$–$3.7$ KiB/gate and staying below $1\;\mathrm{GiB}$ total RSS at maximum size).
- **Zero-shot unstructured random Clifford+$T$ benchmark (Appendix E, Table S5 & Fig. S2; 60 circuits, 8–1,024 qubits):** Across canonical `CNOT_HAD_PHASE_circuit` instances ($p_H=0.2, p_T=0.2, p_{\mathrm{CNOT}}=0.6$; zero random circuits in Discovery-81), *LuWu* wins 100% of per-circuit $Q_3$ matchups against all 11 baselines (0 ties, 0 losses, including after Exp 20 hardened-adapter re-benchmarks in `exp20_random60_fair_final.json`), achieves $Q_3 = +21.12\%$ across Regime A ($G=25n$, 8–1,024q; $\alpha = 1.12$) and $Q_3 = +23.59\%$ across Regime B ($G=100n$, 8–64q), and passes all 10/10 exact 8-qubit unitary checks across every Exp 20 hardened baseline (`70/70` exact tensor checks across the 7 hardened baselines; `80/80` including *LuWu*).

**General Linear-Map, Non-Unitary, and Dynamic Circuits — 64 Circuits (4 to 1,024 qubits; Table S2):**

| Compiler | Compiled | $R_T$ | $R_{\mathrm{2Q}}$ | $R_{\mathrm{Tot}}$ | $R_{D_{\mathrm{2Q}}}$ | $Q_{\mathrm{agg}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LuWu (G6)** | **64/64** | **+73.1%** | **+67.5%** | **+74.7%** | **+66.7%** | **+70.5%** |
| Qiskit 1.4.5 O3+ ($U_{\mathrm{dil}}$, BasicBasis) | 62/64 | +10.9% | +0.4% | +9.7% | +0.1% | +5.3% |
| Qiskit 1.4.5 O3+ ($U_{\mathrm{dil}}$, NISQ) | 62/64 | +11.0% | +0.4% | +3.4% | +0.1% | +3.7% |
| Qiskit 1.4.5 O3+ (native, BasicBasis) | 49/64 | +1.0% | +0.1% | +0.4% | +0.1% | +0.4% |
| TKET 1.22.0 FullPeephole (native 1Q) | 35/64 | +0.6% | +0.2% | +0.1% | +0.2% | +0.3% |
| Qiskit 1.4.5 O3+ (native, NISQ) | 49/64 | +1.2% | +0.1% | −1.5% | +0.1% | 0.0% |
| PyZX 0.10.0 FullReduce | 11/64 | +0.9% | −1.1% | −0.1% | −1.0% | −0.3% |
| QuiZX 0.3.0 FullSimp | 12/64 | +0.9% | −1.3% | −0.2% | −1.6% | −0.5% |

*(At G6, LuWu also reduces measurements by 63.0% and post-selections by 23.2% while passing 32/32 exact Tier 1/2 numerical checks across all 32 eligible circuits of width $\le 15$ qubits with max deviation $1.68\times 10^{-14}$; the 8-qubit Steane syndrome circuit uses Tier 3 because $n_{\mathrm{in}} + Q_{\mathrm{peak}} = 15 > 12$, and fixed-1Q TKET passes 17/17 exact Tier 1/2 checks in `exp20_linear_map_64_fair_baselines.json`. In `linear_map_64_g0_g6.json`, `tier` (`1` or `2` vs. `3`) and `exact_err` record exact Tier 1/2 numerical verification for *LuWu* G0–G7 (with `exact_checked` additionally recorded on Exp 20 baseline entries), while `verified` records end-to-end verification including Tier 3 structural certification on larger widths. Optional software extension not included in Table S2: running `gen_id=7` with default `allow_active_dynamic=None` enables active constant-depth feedforward on F5 circuits, reaching $R_{D_{\mathrm{2Q}}} = +69.9\%$ at $Q_{\mathrm{agg}} = +69.5\%$; pass `allow_active_dynamic=True` to force active dynamic compression across all families.)*

To run *LuWu* on your own OpenQASM files or the built-in linear-map suite *(running the full 64-circuit suite—specifically 4 state-preparation benchmarks in `F1`—requires `qiskit` via `pip install -e ".[benchmarks]"`; families `F2`–`F5` run with core dependencies only)*:

```bash
python scripts/run_benchmark.py --qasm path/to/circuit.qasm --gen 33
python scripts/run_benchmark.py --linear-map --gen 6
python scripts/run_benchmark.py --linear-map --family F2 --gen 6   # core deps only
```

Third-party unitary benchmark QASM/QC files are not redistributed here; see [`benchmarks/MANIFEST.json`](benchmarks/MANIFEST.json) for all 212 circuit names, splits, qubit counts, and upstream public repository URLs.

---

## Citation

If you use *LuWu* in your research, please cite:

```bibtex
@misc{Zhang2026LuWu,
  title        = {An Efficient, Universal and Scalable Quantum Circuit Optimizer},
  author       = {Tao Zhang and Linghui Chen and Hui Zhai},
  year         = {2026},
  eprint       = {2612.04231},
  archivePrefix= {arXiv},
  primaryClass = {quant-ph},
  url          = {https://arxiv.org/abs/2612.04231}
}
```

---

## License & AI Disclosure

This repository is released under the [MIT License](LICENSE).

Consistent with the accompanying manuscript, *LuWu* was developed through a human-AI collaborative evolutionary workflow involving Gemini 4 Neon alongside human conceptual design, formal verification architecture, and experimental auditing. The authors take full responsibility for all scientific content, software, and reported results.
