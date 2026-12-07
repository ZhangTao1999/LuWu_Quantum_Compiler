#!/usr/bin/env python3
"""Verification suite for LuWu paper tables and headline numbers.

Recomputes and asserts all headline results reported in the LuWu manuscript
and companion Technical Appendix (docs/Technical_Appendix.pdf) directly from release JSONs:
  - Table S1 / tab:overview (Overall unitary comparisons on Unseen-131, Discovery-81, Unified-212)
  - Fig. 2 / Appendix B.1 (Generation-by-generation progression G0..G33 and archival per-collection / qubit-width JSON checks)
  - Table S2 / tab:app_lm_overall / Appendix C (Linear-map and dynamic compilation suite across G0..G6 + optional G7 + baselines)
  - Tables S3 & S4 / Appendix D (Extended unitary baselines: composed PyZX-Teleport pipelines, Qiskit BasicBasis, VOQC, Feynman, GUOQ, Quartz, Q3 robustness, and held-out algorithm-family generalization)
  - Table S5 / Appendix E (60-circuit zero-shot random Clifford+T benchmark across Regimes A & B, Fig. S2, 100% Q3 win rate, and 70/70 exact 8q checks)
  - Table S6 / Appendix F & Appendix A.3 / Figs. 1(c), 4 (Unthrottled gate-count runtime & VmHWM memory scaling, mod5_4 trace, and Exp 16-20 fair-adapter & 1-hour superoptimizer checks)

Stdlib only. Self-contained and reproducible.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

def _load_json(filename: str) -> Dict[str, Any]:
    path = RESULTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing required release data file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

def _is_ok(result: Dict[str, Any] | None) -> bool:
    if result is None:
        return False
    return bool(result.get("verified", False) and not result.get("timeout", False) and result.get("ok", True))

def _compute_reductions(
    circuits: List[Dict[str, Any]],
    gen_key: str,
    metric_keys: Tuple[str, str, str, str] = ("t_count", "two_qubit_basic", "total_basic", "depth"),
) -> Tuple[List[float], float, int, float]:
    """Computes aggregate reductions R_M = 100 * (sum(in) - sum(out)) / sum(in).
    
    Timeouts and failures fall back to input metrics (0% reduction).
    Returns (Rs, Q_agg, completed_count, total_time_sec).
    """
    si = {k: 0 for k in metric_keys}
    so = {k: 0 for k in metric_keys}
    completed = 0
    total_time_ms = 0.0

    for c in circuits:
        r = c["results"].get(gen_key)
        good = _is_ok(r)
        if good:
            completed += 1
        for k in metric_keys:
            init_v = c["init"][k]
            si[k] += init_v
            so[k] += r[k] if good else init_v
        if r is not None:
            total_time_ms += float(r.get("elapsed_ms", 0.0) or 0.0)

    Rs = [100.0 * (si[k] - so[k]) / si[k] if si[k] > 0 else 0.0 for k in metric_keys]
    q_agg = sum(Rs) / float(len(Rs))
    return Rs, q_agg, completed, total_time_ms / 1000.0

def verify_overview_table(data: Dict[str, Any] | None = None) -> List[Tuple[str, bool, str]]:
    """Verifies Table tab:overview headline numbers."""
    if data is None:
        data = _load_json("unitary_212_g0_g33.json")
    circuits = data["circuits"]

    unseen = [c for c in circuits if c["split"] == "unseen_131"]
    discovery = [c for c in circuits if c["split"] == "discovery_81"]
    unified = circuits

    checks = []

    # 1. Unseen-131 LuWu (G33) + totals, verification times, and 89.3M rule profile
    tot_in_212 = sum(c["init"]["total_basic"] for c in unified)
    tot_in_131 = sum(c["init"]["total_basic"] for c in unseen)
    ver_212_s = sum(float(c["results"]["Gen_33"].get("verify_elapsed_ms", 0.0) or 0.0) for c in unified) / 1000.0
    ver_131_s = sum(float(c["results"]["Gen_33"].get("verify_elapsed_ms", 0.0) or 0.0) for c in unseen) / 1000.0
    checks.append((
        "Overview: Input gate totals & cert times",
        tot_in_212 == 10643938 and tot_in_131 == 7172792 and abs(ver_212_s - 14.36) <= 0.05 and abs(ver_131_s - 9.55) <= 0.05,
        f"in212={tot_in_212:,}, in131={tot_in_131:,}, cert212={ver_212_s:.2f}s, cert131={ver_131_s:.2f}s",
    ))

    rp = data.get("meta", {}).get("g33_rule_profile") or {}
    rp_counts = rp.get("counts") or {}
    rp_sum = sum(int(v) for v in rp_counts.values())
    split_excursion = sum(
        int(rp_counts.get(k, 0))
        for k in ("spider_splitting", "bialgebra_expansion", "euler_hadamard_folding", "local_complementation")
    )
    split_pct = (100.0 * split_excursion / rp_sum) if rp_sum > 0 else 0.0
    checks.append((
        "Overview: G33 89.3M elementary rule profile",
        rp_sum == 89313107 and len(rp_counts) == 9 and abs(split_pct - 32.43) <= 0.05,
        f"total={rp_sum:,} across {len(rp_counts)} rules (split/excursion={split_pct:.2f}%)",
    ))

    rs, q, n, t = _compute_reductions(unseen, "Gen_33")
    r_t, r_2q, r_tot, r_dep = rs
    ok_g33 = (
        abs(r_t - 57.14) <= 0.01
        and abs(r_2q - 28.10) <= 0.01
        and abs(r_tot - 50.81) <= 0.01
        and abs(r_dep - 47.32) <= 0.01
        and abs(q - 45.84) <= 0.01
        and n == 131
        and abs(t - 132.67) <= 0.05
    )
    detail_g33 = f"R_T={r_t:.2f}%, R_2Q={r_2q:.2f}%, R_Tot={r_tot:.2f}%, R_Dep={r_dep:.2f}%, Q_agg={q:.2f}%, n={n}/131, t={t:.2f}s"
    checks.append(("Overview: Unseen-131 LuWu (G33)", ok_g33, detail_g33))

    # 2. Unseen-131 Qiskit O3 (Exp 20 fixed 1e-12 snap)
    rs_qk, q_qk, n_qk, t_qk = _compute_reductions(unseen, "Qiskit_O3")
    ok_qk = (
        abs(rs_qk[0] - 17.27) <= 0.01
        and abs(rs_qk[1] - 3.81) <= 0.01
        and abs(rs_qk[2] - 9.70) <= 0.01
        and abs(rs_qk[3] - (-6.81)) <= 0.01
        and abs(q_qk - 5.99) <= 0.01
        and n_qk == 130
        and abs(t_qk - 796.76) <= 0.1
    )
    detail_qk = f"Q_agg={q_qk:.2f}%, n={n_qk}/131, t={t_qk:.2f}s"
    checks.append(("Overview: Unseen-131 Qiskit O3", ok_qk, detail_qk))

    # 3. Discovery-81 LuWu (G33)
    rs_d, q_d, n_d, t_d = _compute_reductions(discovery, "Gen_33")
    ok_d = (
        abs(rs_d[0] - 53.01) <= 0.01
        and abs(rs_d[1] - 40.55) <= 0.01
        and abs(rs_d[2] - 54.66) <= 0.01
        and abs(rs_d[3] - 50.81) <= 0.01
        and abs(q_d - 49.76) <= 0.01
        and n_d == 81
        and abs(t_d - 101.61) <= 0.05
    )
    detail_d = f"Q_agg={q_d:.2f}%, n={n_d}/81, t={t_d:.2f}s"
    checks.append(("Overview: Discovery-81 LuWu (G33)", ok_d, detail_d))

    # 4. Discovery-81 Qiskit O3 (all 4 metrics + Q_agg, Exp 20 fixed-snap protocol)
    rs_dq, q_dq, n_dq, t_dq = _compute_reductions(discovery, "Qiskit_O3")
    ok_dq = (
        abs(rs_dq[0] - 7.62) <= 0.01
        and abs(rs_dq[1] - 3.25) <= 0.01
        and abs(rs_dq[2] - 12.12) <= 0.01
        and abs(rs_dq[3] - 5.28) <= 0.01
        and abs(q_dq - 7.07) <= 0.01
        and n_dq == 81
        and abs(t_dq - 400.50) <= 0.1
    )
    detail_dq = f"Q_agg={q_dq:.2f}%, n={n_dq}/81, t={t_dq:.2f}s"
    checks.append(("Overview: Discovery-81 Qiskit O3", ok_dq, detail_dq))

    # 5. Unified-212 LuWu (G33)
    rs_u, q_u, n_u, t_u = _compute_reductions(unified, "Gen_33")
    ok_u = (
        abs(rs_u[0] - 55.87) <= 0.01
        and abs(rs_u[1] - 32.15) <= 0.01
        and abs(rs_u[2] - 52.07) <= 0.01
        and abs(rs_u[3] - 48.80) <= 0.01
        and abs(q_u - 47.22) <= 0.01
        and n_u == 212
        and abs(t_u - 234.28) <= 0.05
    )
    detail_u = f"Q_agg={q_u:.2f}%, n={n_u}/212, t={t_u:.2f}s"
    checks.append(("Overview: Unified-212 LuWu (G33)", ok_u, detail_u))

    # 6. Unified-212 Qiskit O3 (all 4 metrics + Q_agg, uniform Exp 20 fixed-snap protocol)
    rs_uq, q_uq, n_uq, t_uq = _compute_reductions(unified, "Qiskit_O3")
    ok_uq = (
        abs(rs_uq[0] - 14.31) <= 0.01
        and abs(rs_uq[1] - 3.62) <= 0.01
        and abs(rs_uq[2] - 10.49) <= 0.01
        and abs(rs_uq[3] - (-1.69)) <= 0.01
        and abs(q_uq - 6.68) <= 0.01
        and n_uq == 211
        and abs(t_uq - 1197.27) <= 0.1
    )
    detail_uq = f"Q_agg={q_uq:.2f}%, n={n_uq}/212, t={t_uq:.2f}s"
    checks.append(("Overview: Unified-212 Qiskit O3", ok_uq, detail_uq))

    # 7. External unitary baselines on Unseen-131 + all 4 matched timeout-free subsets (Table S1)
    ext_data = _load_json("unitary_unseen131_baselines.json")
    ext_by_name = {c["name"]: c["results"] for c in ext_data["circuits"]}

    ext_targets = {
        "PyZX_FullReduce":   {"n": 73,  "to": 58, "fail": 0, "r_t": 0.94, "r_2q": -2.50,  "r_tot": -0.03, "r_dep": -0.94,  "q": -0.63, "t": 17070.3},
        "PyZX_Teleport":     {"n": 92,  "to": 39, "fail": 0, "r_t": 1.80, "r_2q": 0.92,   "r_tot": 1.78,  "r_dep": 0.89,   "q": 1.35,  "t": 11722.9},
        "QuiZX_BasicOpt":    {"n": 98,  "to": 31, "fail": 2, "r_t": 2.75, "r_2q": -21.33, "r_tot": -5.71, "r_dep": -10.09, "q": -8.59, "t": 8509.3},
        "TKET_FullPeephole": {"n": 101, "to": 30, "fail": 0, "r_t": 1.06, "r_2q": 1.46,   "r_tot": 2.10,  "r_dep": 0.13,   "q": 1.19,  "t": 10710.9},
    }
    mkeys = ("t_count", "two_qubit_basic", "total_basic", "depth")
    for ck, exp in ext_targets.items():
        si = {k: 0 for k in mkeys}
        so = {k: 0 for k in mkeys}
        n_ok = 0
        n_to = 0
        n_fail = 0
        t_ms = 0.0
        for c in unseen:
            r = ext_by_name[c["name"]][ck]
            is_to = bool(r.get("timeout", False))
            good = bool(r.get("ok", False) and not is_to)
            if good:
                n_ok += 1
            elif is_to:
                n_to += 1
            else:
                n_fail += 1
            for k in mkeys:
                iv = c["init"][k]
                si[k] += iv
                so[k] += r[k] if good else iv
            t_ms += float(r.get("elapsed_ms", 0.0) or 0.0)
        rs_e = [100.0 * (si[k] - so[k]) / si[k] for k in mkeys]
        q_e = sum(rs_e) / 4.0
        t_e = t_ms / 1000.0
        ok_e = (
            n_ok == exp["n"]
            and n_to == exp["to"]
            and n_fail == exp["fail"]
            and abs(rs_e[0] - exp["r_t"]) <= 0.01
            and abs(rs_e[1] - exp["r_2q"]) <= 0.01
            and abs(rs_e[2] - exp["r_tot"]) <= 0.01
            and abs(rs_e[3] - exp["r_dep"]) <= 0.01
            and abs(q_e - exp["q"]) <= 0.01
            and abs(t_e - exp["t"]) <= 0.2
        )
        checks.append((f"Overview: Unseen-131 {ck}", ok_e, f"Q_agg={q_e:+.2f}%, n={n_ok}/131 (TO={n_to}, fail={n_fail}), t={t_e:.1f}s"))

    # Matched timeout-free subsets (LuWu vs Competitor — all 4 metrics + Q_agg + times)
    matched_targets = [
        ("Qiskit_O3",         130, (57.3, 28.9, 49.9, 49.3, 46.4, 84.78), (17.3, 4.3, 10.8, -8.0, 6.1, 556.6)),
        ("TKET_FullPeephole", 101, (45.2, 34.7, 52.3, 50.0, 45.6, 6.47),  (17.9, 21.0, 29.3, 2.2, 17.6, 3506.7)),
        ("PyZX_Teleport",     92,  (45.4, 33.3, 52.3, 49.8, 45.2, 3.87),  (45.4, 20.4, 36.5, 20.0, 30.6, 2345.3)),
        ("PyZX_FullReduce",   73,  (52.1, 32.4, 58.5, 60.2, 50.8, 2.37),  (52.1, -126.1, -1.3, -58.8, -33.5, 3123.5)),
        ("QuiZX_BasicOpt",    98,  (40.4, 34.6, 54.3, 46.5, 44.0, 6.84),  (40.4, -298.3, -67.9, -162.8, -122.1, 998.0)),
    ]
    for ck, exp_n, exp_l, exp_c in matched_targets:
        sub = []
        for c in unseen:
            r = c["results"]["Qiskit_O3"] if ck == "Qiskit_O3" else ext_by_name[c["name"]][ck]
            good = _is_ok(r) if ck == "Qiskit_O3" else bool(r.get("ok", False) and not r.get("timeout", False))
            if good:
                sub.append((c, r))
        rs_l, q_l, _, t_l = _compute_reductions([x[0] for x in sub], "Gen_33")
        si = {k: sum(x[0]["init"][k] for x in sub) for k in mkeys}
        so = {k: sum(x[1][k] for x in sub) for k in mkeys}
        rs_c = [100.0 * (si[k] - so[k]) / si[k] for k in mkeys]
        q_c = sum(rs_c) / 4.0
        t_c = sum(float(x[1].get("elapsed_ms", 0.0) or 0.0) for x in sub) / 1000.0
        ok_m = (
            len(sub) == exp_n
            and all(abs(rs_l[i] - exp_l[i]) <= 0.06 for i in range(4))
            and abs(q_l - exp_l[4]) <= 0.06
            and abs(t_l - exp_l[5]) <= 0.05
            and all(abs(rs_c[i] - exp_c[i]) <= 0.06 for i in range(4))
            and abs(q_c - exp_c[4]) <= 0.06
            and abs(t_c - exp_c[5]) <= 0.2
        )
        checks.append((f"Matched Subset: LuWu vs {ck}", ok_m, f"n={len(sub)}, Q={q_l:.1f}%/{q_c:.1f}%, t={t_l:.2f}s/{t_c:.1f}s"))

    return checks

def verify_evolution_table(data: Dict[str, Any] | None = None) -> List[Tuple[str, bool, str]]:
    """Verifies Fig. 2 / Appendix B.1 milestone progression on Unseen-131."""
    if data is None:
        data = _load_json("unitary_212_g0_g33.json")
    unseen = [c for c in data["circuits"] if c["split"] == "unseen_131"]

    evo_targets = {
        "Gen_0":  {"q": 1.07,  "t": 16.40,  "r_t": 0.11,  "r_2q": 0.00,  "r_tot": 7.70,  "r_dep": -3.52},
        "Gen_12": {"q": 33.87, "t": 132.25, "r_t": 57.05, "r_2q": 18.52, "r_tot": 37.06, "r_dep": 22.84},
        "Gen_22": {"q": 45.73, "t": 330.28, "r_t": 57.14, "r_2q": 27.43, "r_tot": 50.14, "r_dep": 48.22},
        "Gen_32": {"q": 45.86, "t": 433.35, "r_t": 57.14, "r_2q": 28.01, "r_tot": 50.78, "r_dep": 47.49},
        "Gen_33": {"q": 45.84, "t": 132.67, "r_t": 57.14, "r_2q": 28.10, "r_tot": 50.81, "r_dep": 47.32},
    }

    checks = []
    for g, exp in evo_targets.items():
        rs, q, n, t = _compute_reductions(unseen, g)
        ok = (
            abs(q - exp["q"]) <= 0.01
            and abs(rs[0] - exp["r_t"]) <= 0.01
            and abs(rs[1] - exp["r_2q"]) <= 0.01
            and abs(rs[2] - exp["r_tot"]) <= 0.01
            and abs(rs[3] - exp["r_dep"]) <= 0.01
            and abs(t - exp["t"]) <= 0.05
            and n == 131
        )
        detail = f"Q_agg={q:.2f}% (exp {exp['q']}%), t={t:.2f}s (exp {exp['t']}s), n={n}/131"
        checks.append((f"Evolution: {g} Unseen-131", ok, detail))
    return checks

def verify_repos_table(data: Dict[str, Any] | None = None) -> List[Tuple[str, bool, str]]:
    """Verifies archival per-collection breakdowns across all 9 public collections (Appendix B.1)."""
    if data is None:
        data = _load_json("unitary_212_g0_g33.json")
    circuits = data["circuits"]

    repo_targets = {
        "Nam / Feynman":           {"n": 44, "qk_q": 3.44,  "g32_q": 31.75, "g32_t": 25.75,  "g33_q": 31.70, "g33_t": 9.03},
        "MQT / Scaling":           {"n": 45, "qk_q": 0.13,  "g32_q": 40.31, "g32_t": 13.66,  "g33_q": 40.25, "g33_t": 5.28},
        "QASMBench":               {"n": 46, "qk_q": 8.42,  "g32_q": 55.41, "g32_t": 117.53, "g33_q": 55.41, "g33_t": 39.12},
        "VOQC / Nam":              {"n": 17, "qk_q": 7.49,  "g32_q": 39.45, "g32_t": 155.74, "g33_q": 39.43, "g33_t": 49.76},
        "RevLib":                  {"n": 21, "qk_q": -2.46, "g32_q": 45.59, "g32_t": 152.10, "g33_q": 45.59, "g33_t": 49.89},
        "FastTODD / GUOQ":         {"n": 7,  "qk_q": 1.01,  "g32_q": 39.98, "g32_t": 4.04,   "g33_q": 39.98, "g33_t": 1.72},
        "AutoQ / VeriQ":           {"n": 8,  "qk_q": 1.88,  "g32_q": 50.05, "g32_t": 35.39,  "g33_q": 50.16, "g33_t": 16.39},
        "FTCB / MQT / Benchpress": {"n": 12, "qk_q": 26.88, "g32_q": 49.59, "g32_t": 16.04,  "g33_q": 49.59, "g33_t": 6.84},
        "HamLib / ATQ / Chemistry":{"n": 12, "qk_q": 6.95,  "g32_q": 38.90, "g32_t": 230.70, "g33_q": 38.90, "g33_t": 56.24},
    }

    checks = []
    total_repo_n = 0
    for repo, exp in repo_targets.items():
        sub = [c for c in circuits if c["repository"] == repo]
        total_repo_n += len(sub)
        _, qk_q, _, _ = _compute_reductions(sub, "Qiskit_O3")
        _, g32_q, _, g32_t = _compute_reductions(sub, "Gen_32")
        _, g33_q, _, g33_t = _compute_reductions(sub, "Gen_33")

        ok = (
            len(sub) == exp["n"]
            and abs(qk_q - exp["qk_q"]) <= 0.01
            and abs(g32_q - exp["g32_q"]) <= 0.01
            and abs(g33_q - exp["g33_q"]) <= 0.01
            and abs(g32_t - exp["g32_t"]) <= 0.05
            and abs(g33_t - exp["g33_t"]) <= 0.05
        )
        detail = f"n={len(sub)}, Qk={qk_q:.2f}%, G32={g32_q:.2f}% ({g32_t:.2f}s), G33={g33_q:.2f}% ({g33_t:.2f}s)"
        checks.append((f"Repo: {repo}", ok, detail))
    checks.append(("Repo: Partition sums to 212", total_repo_n == 212 and len(circuits) == 212, f"sum={total_repo_n}"))
    return checks

def verify_scaling_table(data: Dict[str, Any] | None = None) -> List[Tuple[str, bool, str]]:
    """Verifies archival qubit-width scaling JSON (scaling_g33_median5.json) across 5 families."""
    if data is None:
        data = _load_json("scaling_g33_median5.json")
    circuits = data["circuits"]

    families = {
        "Band-truncated VOQC QFT adder": {
            "names": ["voqc__QFTAdd512", "voqc__QFTAdd1024", "voqc__QFTAdd2048"],
            "alpha": 1.20,
            "min_t": 742.41,
            "max_t": 3895.58,
            "q_range": (1024, 4096),
        },
        "VOQC ripple adder": {
            "names": ["Adder16", "Adder32", "Adder64", "voqc__Adder1024", "voqc__Adder2048"],
            "alpha": 1.08,
            "min_t": 10.17,
            "max_t": 1933.27,
            "q_range": (47, 6143),
        },
        "Cuccaro ripple adder": {
            "names": ["cuccaro_128 (258q)", "cuccaro_256 (514q)", "cuccaro_512 (1026q)", "cuccaro_1000 (2002q)", "ftodd__adder_4096"],
            "alpha": 1.11,
            "min_t": 23.99,
            "max_t": 1098.78,
            "q_range": (258, 8192),
        },
        "Pauli--Trotter simulation": {
            "names": ["trotter_250q_s2", "trotter_500q_s2", "trotter_1000q_s2", "trotter_2000q_s2"],
            "alpha": 1.03,
            "min_t": 34.94,
            "max_t": 298.95,
            "q_range": (250, 2000),
        },
        "Toffoli / MCX cascade": {
            "names": ["tof_128 (255q)", "tof_256 (511q)", "tof_512 (1023q)", "autoq__mctoffoli_2000q"],
            "alpha": 1.10,
            "min_t": 16.09,
            "max_t": 149.91,
            "q_range": (255, 2000),
        },
    }

    checks = []
    total_points = 0
    for fam_name, info in families.items():
        names = info["names"]
        total_points += len(names)
        qs = [circuits[n]["qubits"] for n in names]
        meds = [circuits[n]["median_ms"] for n in names]
        xs = [math.log(q) for q in qs]
        ys = [math.log(m) for m in meds]
        med_ok = all(
            "runs_ms" in circuits[n]
            and len(circuits[n]["runs_ms"]) >= 5
            and abs(statistics.median(circuits[n]["runs_ms"]) - circuits[n]["median_ms"]) <= 0.01
            for n in names
        )
        x_bar = sum(xs) / len(xs)
        y_bar = sum(ys) / len(ys)
        slope = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys)) / sum((x - x_bar) ** 2 for x in xs)

        min_t = min(meds)
        max_t = max(meds)
        q_range_ok = (min(qs), max(qs)) == info["q_range"]

        ok = (
            abs(slope - info["alpha"]) <= 0.01
            and abs(min_t - info["min_t"]) <= 0.05
            and abs(max_t - info["max_t"]) <= 0.05
            and q_range_ok
            and med_ok
            and 1.03 <= slope <= 1.20
        )
        detail = f"alpha={slope:.2f} (exp {info['alpha']:.2f}), q={min(qs)}..{max(qs)}, median=[{min_t:.1f}ms, {max_t:.1f}ms], n={len(names)}"
        checks.append((f"Scaling: {fam_name}", ok, detail))

    # Verify Cuccaro 8,192q max time ~1.10 s
    cuccaro_8192_t = circuits["ftodd__adder_4096"]["median_ms"] / 1000.0
    ok_c8192 = abs(cuccaro_8192_t - 1.10) <= 0.05
    checks.append(("Scaling: Cuccaro 8,192q ~1.10s", ok_c8192, f"time={cuccaro_8192_t:.2f}s"))

    # Total scaling points check
    ok_pts = total_points == 21
    checks.append(("Scaling: 21 scaling points across 5 families", ok_pts, f"points={total_points}"))
    return checks

def verify_linear_map_table(data: Dict[str, Any] | None = None) -> List[Tuple[str, bool, str]]:
    """Verifies Table tab:app_lm_overall linear-map and dynamic compilation results."""
    if data is None:
        data = _load_json("linear_map_64_g0_g6.json")
    circuits = data["circuits"]

    metrics = [
        ("t_count", "t_count"),
        ("two_qubit", "two_qubit"),
        ("total_quantum_gates", "total_quantum_gates"),
        ("depth_2q", "depth_2q"),
    ]

    def _eval_lm(comp_key: str, subset: List[Dict[str, Any]] | None = None) -> Tuple[List[float], float, int, float]:
        rows = circuits if subset is None else subset
        si = {m[0]: 0 for m in metrics}
        so = {m[0]: 0 for m in metrics}
        n_pass = 0
        tot_time = 0.0
        for c in rows:
            rec = c["results"].get(comp_key)
            passed = (rec is not None and rec.get("status") == "PASS")
            if passed:
                n_pass += 1
                st = rec.get("stats") or {}
                for m_in, m_out in metrics:
                    si[m_in] += c["init"].get(m_in, 0)
                    so[m_in] += st.get(m_out, c["init"].get(m_in, 0))
            else:
                for m_in, m_out in metrics:
                    si[m_in] += c["init"].get(m_in, 0)
                    so[m_in] += c["init"].get(m_in, 0)
            if rec is not None:
                tot_time += (rec.get("elapsed_ms", 0.0) or 0.0) / 1000.0
        Rs = [100.0 * (si[m[0]] - so[m[0]]) / si[m[0]] for m in metrics]
        return Rs, sum(Rs) / 4.0, n_pass, tot_time

    targets = {
        "G0": {"pass": 64, "q": 5.3,  "r_t": 11.0, "r_2q": 0.3,  "r_tot": 9.8,  "r_d2q": 0.1,  "t": 5.22},
        "G1": {"pass": 64, "q": 9.0,  "r_t": 13.0, "r_2q": 3.3,  "r_tot": 15.3, "r_d2q": 4.3,  "t": 30.07},
        "G2": {"pass": 64, "q": 9.3,  "r_t": 13.1, "r_2q": 3.3,  "r_tot": 16.2, "r_d2q": 4.4,  "t": 41.74},
        "G3": {"pass": 64, "q": 14.0, "r_t": 22.5, "r_2q": 6.8,  "r_tot": 22.0, "r_d2q": 4.7,  "t": 51.16},
        "G4": {"pass": 64, "q": 19.2, "r_t": 27.2, "r_2q": 13.4, "r_tot": 28.3, "r_d2q": 7.8,  "t": 74.32},
        "G5": {"pass": 64, "q": 69.1, "r_t": 72.4, "r_2q": 67.0, "r_tot": 73.5, "r_d2q": 63.3, "t": 29.97},
        "G6": {"pass": 64, "q": 70.5, "r_t": 73.1, "r_2q": 67.5, "r_tot": 74.7, "r_d2q": 66.7, "t": 50.22},
        "Qiskit_O3_Plus":                      {"pass": 49, "q": 0.0,  "r_t": 1.2,  "r_2q": 0.1,  "r_tot": -1.5, "r_d2q": 0.1,  "t": 64.03},
        "Qiskit_O3_Plus_BasicBasis":           {"pass": 49, "q": 0.4,  "r_t": 1.0,  "r_2q": 0.1,  "r_tot": 0.4,  "r_d2q": 0.1,  "t": 61.03},
        "Qiskit_O3_Plus_Udilation":            {"pass": 62, "q": 3.7,  "r_t": 11.0, "r_2q": 0.4,  "r_tot": 3.4,  "r_d2q": 0.1,  "t": 99.22},
        "Qiskit_O3_Plus_Udilation_BasicBasis": {"pass": 62, "q": 5.3,  "r_t": 10.9, "r_2q": 0.4,  "r_tot": 9.7,  "r_d2q": 0.1,  "t": 89.62},
        "TKET":                                {"pass": 35, "q": 0.3,  "r_t": 0.6,  "r_2q": 0.2,  "r_tot": 0.1,  "r_d2q": 0.2,  "t": 292.23},
        "PyZX":                                {"pass": 11, "q": -0.3, "r_t": 0.9,  "r_2q": -1.1, "r_tot": -0.1, "r_d2q": -1.0, "t": 1686.31},
        "QuiZX":                               {"pass": 12, "q": -0.5, "r_t": 0.9,  "r_2q": -1.3, "r_tot": -0.2, "r_d2q": -1.6, "t": 256.96},
    }

    checks = []
    for comp, exp in targets.items():
        rs, q, n, t = _eval_lm(comp)
        ok = (
            n == exp["pass"]
            and abs(q - exp["q"]) <= 0.06
            and abs(rs[0] - exp["r_t"]) <= 0.06
            and abs(rs[1] - exp["r_2q"]) <= 0.06
            and abs(rs[2] - exp["r_tot"]) <= 0.06
            and abs(rs[3] - exp["r_d2q"]) <= 0.06
            and abs(t - exp["t"]) <= 0.1
        )
        q_disp = 0.0 if abs(q) < 0.05 else q
        detail = (
            f"pass={n}/64, Q_agg={q_disp:.1f}%, t={t:.2f}s "
            f"(R_T={rs[0]:.1f}%, R_2Q={rs[1]:.1f}%, R_Tot={rs[2]:.1f}%, R_D2Q={rs[3]:.1f}%)"
        )
        checks.append((f"Linear-Map: {comp}", ok, detail))

    # Family-level G6 breakdowns reported in Appendix C.1 (F1..F5)
    for fam, exp_n, exp_rt, exp_r2, exp_rd2, exp_q, exp_opt in [
        ("F1_isometry",      14, 57.3, 41.2, 68.3, 55.9, 3.3),
        ("F2_cptp",          12, None, 44.2, 77.2, 44.2, 4.8),
        ("F3_feedforward",   14, 13.6, 26.1, 10.2, 20.1, 4.4),
        ("F4_postselect",    12, 82.6, 76.2, 69.8, 77.7, 33.4),
        ("F5_dynamic_depth", 12, 64.6, 12.6, 28.7, 33.6, 1.7),
    ]:
        sub = [c for c in circuits if c.get("family") == fam]
        rs_f, q_f, n_f, _t_f = _eval_lm("G6", sub)
        opt_f = sum((c["results"]["G6"].get("opt_elapsed_ms", 0.0) or 0.0) for c in sub) / 1000.0
        ok_f = (
            len(sub) == exp_n
            and n_f == exp_n
            and (exp_rt is None or abs(rs_f[0] - exp_rt) <= 0.06)
            and abs(rs_f[1] - exp_r2) <= 0.06
            and abs(rs_f[3] - exp_rd2) <= 0.06
            and abs(q_f - exp_q) <= 0.06
            and abs(opt_f - exp_opt) <= 0.1
        )
        checks.append((
            f"Linear-Map Family G6: {fam}",
            ok_f,
            f"pass={n_f}/{exp_n}, R_T={rs_f[0]:.1f}%, R_2Q={rs_f[1]:.1f}%, R_D2Q={rs_f[3]:.1f}%, Q={q_f:.1f}%, opt={opt_f:.1f}s",
        ))

    # Exact Tier 1/2 numerical checks across all 32 eligible <=15q circuits + max deviation
    exact_g6 = [c for c in circuits if c["results"]["G6"].get("tier") in (1, 2)]
    max_err_g6 = max(float(c["results"]["G6"].get("exact_err") or 0.0) for c in exact_g6)
    checks.append((
        "Linear-Map G6: Exact Tier 1/2 checks",
        len(exact_g6) == 32 and all(c["qubits"] <= 15 for c in exact_g6) and max_err_g6 <= 2.0e-14,
        f"exact={len(exact_g6)}/32 (all q<=15), max_err={max_err_g6:.2e}",
    ))

    # Measurements (-63.0%) and post-selections (-23.2% overall) at G6
    mi = sum(c["init"]["meas_count"] for c in circuits)
    mo = sum(c["results"]["G6"]["stats"]["meas_count"] for c in circuits)
    pi = sum(c["init"]["post_count"] for c in circuits)
    po = sum(c["results"]["G6"]["stats"]["post_count"] for c in circuits)
    r_meas = 100.0 * (mi - mo) / mi
    r_post = 100.0 * (pi - po) / pi
    checks.append((
        "Linear-Map G6: Meas & Post reductions",
        abs(r_meas - 62.95) <= 0.05 and abs(r_post - 23.19) <= 0.05,
        f"meas={mi}->{mo} ({r_meas:.2f}%), post={pi}->{po} ({r_post:.2f}%)",
    ))

    # Completed-subset (no fallback) checks reported in Appendix C.1
    for comp, exp_n, exp_q_base, exp_q_g6 in [
        ("Qiskit_O3_Plus",                      49,  0.3, 41.4),
        ("Qiskit_O3_Plus_BasicBasis",           49,  3.3, 41.4),
        ("Qiskit_O3_Plus_Udilation",            62,  3.9, 72.3),
        ("Qiskit_O3_Plus_Udilation_BasicBasis", 62,  5.5, 72.3),
        ("TKET",                                35,  3.8, 52.8),
        ("PyZX",                                11, -4.9, 41.4),
        ("QuiZX",                               12, -3.3, 33.6),
    ]:
        sub = [c for c in circuits if (c["results"].get(comp) or {}).get("status") == "PASS"]
        _rs_b, q_b, n_b, _ = _eval_lm(comp, sub)
        _rs_l, q_l, n_l, _ = _eval_lm("G6", sub)
        ok_sub = (
            len(sub) == exp_n
            and n_b == exp_n
            and n_l == exp_n
            and abs(q_b - exp_q_base) <= 0.06
            and abs(q_l - exp_q_g6) <= 0.06
        )
        checks.append((
            f"Linear-Map Completed Subset: {comp}",
            ok_sub,
            f"n={len(sub)}/64, Base Q={q_b:+.1f}%, G6 Q={q_l:+.1f}%",
        ))

    # Optional software extension (not in Table S2)
    rs7, q7, n7, t7 = _eval_lm("G7")
    ok7 = (
        n7 == 64
        and abs(q7 - 69.5) <= 0.06
        and abs(rs7[3] - 69.9) <= 0.06
        and abs(t7 - 76.00) <= 0.1
    )
    checks.append(("Optional Ext (non-paper): G7", ok7, f"pass={n7}/64, Q_agg={q7:.1f}%, R_D2Q={rs7[3]:.1f}%"))
    return checks


def verify_extended_baselines_table() -> List[Tuple[str, bool, str]]:
    """Verifies Appendix D Tables S3 & S4 (composed ablations, Qiskit BasicBasis,
    VOQC, Feynman, GUOQ, Quartz, non-overlapping Q3, and held-out family generalization)."""
    u_data = _load_json("unitary_212_g0_g33.json")
    ext_data = _load_json("unitary_unseen131_extended_baselines.json")
    unseen = [c for c in u_data["circuits"] if c["split"] == "unseen_131"]
    u_by = {c["name"]: c for c in unseen}
    ext_by = {c["name"]: c for c in ext_data["circuits"]}

    checks: List[Tuple[str, bool, str]] = []
    all_nms = [c["name"] for c in unseen]
    sm_nms = [nm for nm in all_nms if u_by[nm]["init"]["total_basic"] <= 5000]

    # 1. Bit-for-bit init identity across all 131 circuits
    init_ok = len(ext_by) == 131 and all(
        nm in ext_by and all(
            u_by[nm]["init"][k] == ext_by[nm]["init"][k]
            for k in ("qubits", "t_count", "two_qubit_basic", "total_basic", "depth")
        )
        for nm in all_nms
    )
    checks.append(("Ext Baselines: 131-circuit init identity", init_ok, f"n={len(ext_by)}/131"))

    def _ok_ext(res: Dict[str, Any]) -> bool:
        return (
            bool(res.get("ok", True))
            and bool(res.get("verified", True))
            and not bool(res.get("timeout", False))
        )

    def _agg_ext(nms: List[str], get_fn, fallback: bool = True):
        si = [0, 0, 0, 0]
        so = [0, 0, 0, 0]
        keys = ("t_count", "two_qubit_basic", "total_basic", "depth")
        ok_n = 0
        t_ms = 0.0
        q3s = []
        for nm in nms:
            ini = u_by[nm]["init"]
            res = get_fn(nm)
            good = _ok_ext(res)
            t_ms += float(res.get("elapsed_ms", 0.0) or 0.0)
            if good:
                ok_n += 1
                vals = [res[k] for k in keys]
            else:
                if not fallback:
                    continue
                vals = [ini[k] for k in keys]
            for j, k in enumerate(keys):
                si[j] += ini[k]
                so[j] += vals[j]
            pc = [100.0 * (ini[k] - vals[j]) / ini[k] for j, k in ((0, "t_count"), (1, "two_qubit_basic"), (3, "depth")) if ini[k] > 0]
            if pc:
                q3s.append(sum(pc) / len(pc))
        rs = [100.0 * (si[j] - so[j]) / si[j] if si[j] > 0 else 0.0 for j in range(4)]
        q4 = sum(rs) / 4.0
        q3 = (rs[0] + rs[1] + rs[3]) / 3.0
        med_q3 = statistics.median(q3s) if q3s else 0.0
        return ok_n, rs, q4, q3, med_q3, t_ms / 1000.0

    # 2. LuWu non-overlapping Q3 & median Q3
    _, _, lq4, lq3, lmq3, _ = _agg_ext(all_nms, lambda nm: u_by[nm]["results"]["Gen_33"])
    checks.append((
        "Ext Baselines: LuWu (G33) Q3 & Med Q3",
        abs(lq4 - 45.84) <= 0.01 and abs(lq3 - 44.19) <= 0.01 and abs(lmq3 - 34.4) <= 0.06,
        f"Q4={lq4:+.2f}%, Q3={lq3:+.2f}%, MedQ3={lmq3:+.1f}%",
    ))

    # 3. Full Unseen-131 sweep across all 12 extended methods (Table S3 Top Panel subset + Table S1 / Appendix D.1 / archival)
    panel1_targets = [
        ("Qiskit_O3_BasicBasis",                   130, (9.18, 3.81, 10.51, 1.83),  6.33,  4.94,  3.3,   751.3),
        ("TKET_FullPeephole",                      101, (1.06, 1.46,  2.10, 0.13),  1.19,  0.88,  3.1, 10710.9),
        ("PyZX_Teleport_Then_QiskitO3",             93, (1.55, 1.12,  1.36, 0.64),  1.17,  1.10,  8.3, 11470.3),
        ("PyZX_Teleport_Then_QiskitO3_BasicBasis",  93, (1.64, 1.12,  1.69, 0.87),  1.33,  1.21, 10.8, 11455.6),
        ("PyZX_Teleport_Then_TKET",                 86, (1.40, 0.74,  1.37, 0.76),  1.07,  0.97,  7.9, 13465.1),
        ("PyZX_TeleportRaw_Then_TKET",              87, (1.51, 0.80,  1.27, 0.63),  1.05,  0.98,  8.3, 13312.8),
        ("VOQC_Nam",                               109, (5.10, 2.22,  5.57, 3.20),  4.02,  3.51, 17.7,  6815.1),
        ("Feynman_O2",                             106, (2.94, 0.00,  2.94, 1.32),  1.80,  1.42, 10.3,  7295.1),
        ("Feynman_O3",                              67, (1.12, 0.48,  1.09, -0.78), 0.48,  0.27,  0.0, 16755.7),
        ("PyZX_FullOpt_PhasePoly",                  27, (0.11, -0.91, -0.29, -0.39), -0.37, -0.39, 0.0, 13267.9),
        ("GUOQ_NAM",                               131, (0.75, 0.61, -4.54, -2.58), -1.44, -0.41,  0.0, 30447.1),
        ("Quartz_NAM",                              80, (0.09, 0.16, -0.01, 0.07),  0.08,  0.10,  0.0, 30636.8),
    ]
    for mkey, exp_n, exp_rs, exp_q4, exp_q3, exp_mq3, exp_t in panel1_targets:
        n_ok, rs, q4, q3, mq3, ts = _agg_ext(all_nms, lambda nm, k=mkey: ext_by[nm]["results"][k])
        ok_m = (
            n_ok == exp_n
            and all(abs(rs[j] - exp_rs[j]) <= 0.015 for j in range(4))
            and abs(q4 - exp_q4) <= 0.015
            and abs(q3 - exp_q3) <= 0.015
            and abs(mq3 - exp_mq3) <= 0.06
            and abs(ts - exp_t) <= 0.2
        )
        checks.append((f"Table S3 Full: {mkey}", ok_m, f"n={n_ok}/131, Q4={q4:+.2f}%, Q3={q3:+.2f}%, MedQ3={mq3:+.1f}%, t={ts:.1f}s"))

    # 4. Matched timeout-free subsets (LuWu Q3 vs Competitor Q3 + runtimes; Table S3 Middle Panel + Appendix D.1)
    matched_ext_targets = [
        ("Qiskit_O3_BasicBasis",                   130, 45.2,  5.2, 84.78,   511.2),
        ("TKET_FullPeephole",                      101, 43.3, 13.7,  6.47,  3506.7),
        ("PyZX_Teleport_Then_TKET",                 86, 44.4, 32.7,  3.10,  2659.1),
        ("PyZX_TeleportRaw_Then_TKET",              87, 44.7, 30.2,  3.17,  2746.9),
        ("PyZX_Teleport_Then_QiskitO3_BasicBasis",  93, 42.7, 28.3,  3.91,  2330.3),
        ("PyZX_Teleport_Then_QiskitO3",             93, 42.7, 25.8,  3.91,  2345.0),
        ("VOQC_Nam",                               109, 40.5, 27.1, 12.17,  1526.8),
        ("Feynman_O2",                             106, 43.4, 17.1,  7.76,  1287.0),
        ("Feynman_O3",                              67, 48.1,  0.3,  3.10,  1379.9),
        ("PyZX_FullOpt_PhasePoly",                  27, 38.2, -59.0, 1.09,  1020.1),
    ]
    for mkey, exp_n, exp_lq3, exp_cq3, exp_lt, exp_ct in matched_ext_targets:
        sub_nms = [nm for nm in all_nms if _ok_ext(ext_by[nm]["results"][mkey])]
        _, _, _, lq3_s, _, lt_s = _agg_ext(sub_nms, lambda nm: u_by[nm]["results"]["Gen_33"], fallback=False)
        _, _, _, cq3_s, _, ct_s = _agg_ext(sub_nms, lambda nm, k=mkey: ext_by[nm]["results"][k], fallback=False)
        ok_sub = (
            len(sub_nms) == exp_n
            and abs(lq3_s - exp_lq3) <= 0.06
            and abs(cq3_s - exp_cq3) <= 0.06
            and abs(lt_s - exp_lt) <= 0.05
            and abs(ct_s - exp_ct) <= 0.2
        )
        checks.append((f"Table S3 Matched: {mkey}", ok_sub, f"n={len(sub_nms)}, LuWu Q3={lq3_s:+.1f}% ({lt_s:.2f}s) vs Comp Q3={cq3_s:+.1f}% ({ct_s:.1f}s)"))

    # 5. Panel 3: <=5,000-gate small/medium subset (N=74; exact Table S3 Panel 3)
    for lbl, get_fn, exp_n, exp_q4, exp_q3 in [
        ("LuWu (G33)", lambda nm: u_by[nm]["results"]["Gen_33"], 74, 40.87, 39.81),
        ("VOQC_Nam (folded)", lambda nm: ext_by[nm]["results"]["VOQC_Nam"], 74, 27.74, 24.42),
        ("Feynman_O2 (folded)", lambda nm: ext_by[nm]["results"]["Feynman_O2"], 74, 19.66, 16.43),
    ]:
        n_ok, _, q4, q3, _, _ = _agg_ext(sm_nms, get_fn)
        ok_sm = n_ok == exp_n and abs(q4 - exp_q4) <= 0.015 and abs(q3 - exp_q3) <= 0.015
        checks.append((f"Table S3 <=5k ({len(sm_nms)}): {lbl}", ok_sm, f"n={n_ok}/74, Q4={q4:+.2f}%, Q3={q3:+.2f}%"))

    # 6. Table S4: Completely held-out algorithm families (all 5 sub-rows + subtotal),
    #    held-out AutoQ/VeriQ repo (8 circuits), and width-scaled families (93 circuits),
    #    verifying BOTH LuWu (Q4, Q3) AND Qiskit NISQ / Qiskit Basic / VOQC Q3!
    sub_qml_12 = [
        "qasmbench_swap_test_n361", "qbl__swap_test_n41", "qbl__swap_test_n83", "qbl__swap_test_n115",
        "qbl__dnn_n33", "qbl__dnn_n51", "qbl__qugan_n39", "qbl__qugan_n71", "qbl__qugan_n111", "qbl__qugan_n395",
        "qbl__knn_n31", "qbl__knn_n67",
    ]
    sub_graph_9 = [
        "qasmbench_ghz_n255", "ghz_100", "ghz_2000", "qasmbench_cat_n260", "qasmbench_wstate_n380",
        "graphstate_64", "graphstate_1000", "mqt__graphstate_42q", "bp__dtc_100_cz",
    ]
    sub_bvdj_7 = [
        "qasmbench_bv_n280", "bv_64", "bv_512", "bv_1024", "autoq__bvsym_1000q", "autoq__mobv_1999q", "dj_64",
    ]
    sub_ferm_5 = [
        "atq__basis_change_p4_o5", "atq__basis_change_p5_o4", "atq__basis_change_p6_o3", "atq__basis_change_p7_o3",
        "atq__unary_iteration_n5",
    ]
    sub_misc_5 = [
        "mqt__ae_42q", "mqt__qwalk_33q", "hlopt__color3_bin_72q", "chem__uccsd_35q", "hlopt__vib_cyclo_64q",
    ]
    heldout_38 = sub_qml_12 + sub_graph_9 + sub_bvdj_7 + sub_ferm_5 + sub_misc_5
    scaled_93 = [nm for nm in all_nms if nm not in set(heldout_38)]
    autoq_8 = [nm for nm in all_nms if u_by[nm]["repository"] == "AutoQ / VeriQ"]

    for lbl, nms, exp_q4, exp_q3, exp_qn, exp_qb, exp_qv in [
        ("Table S4: QML / Swap / KNN / DNN / QuGAN (12)", sub_qml_12, 24.78, 24.16,   5.8,   5.2,  9.8),
        ("Table S4: Graph / GHZ / W / Cat / DTC (9)",     sub_graph_9, 26.89, 19.23, -27.8, -12.9,  9.6),
        ("Table S4: Bernstein-Vazirani & DJ (7)",         sub_bvdj_7, 28.69, 22.27,  14.9,  15.0, 22.3),
        ("Table S4: Fermionic & Unary Iter. (5)",         sub_ferm_5, 42.53, 42.94,   4.1,   6.5, 33.2),
        ("Table S4: AE / QWalk / 3Col / UCCSD / Vib (5)", sub_misc_5, 32.56, 23.89,   3.6,   3.6,  3.1),
        ("Table S4: Held-Out Families Subtotal (38)",     heldout_38, 29.98, 21.27,  -5.8,  -5.8,  3.3),
        ("Table S4: Held-Out AutoQ/VeriQ (8)",            autoq_8,    50.16, 48.32,   0.1,   0.7,  4.9),
        ("Table S4: Width-Scaled Families (93)",          scaled_93,  46.81, 45.73,   4.7,   5.3,  3.6),
    ]:
        _, _, q4, q3, _, _ = _agg_ext(nms, lambda nm: u_by[nm]["results"]["Gen_33"])
        _, _, _, qn, _, _ = _agg_ext(nms, lambda nm: u_by[nm]["results"]["Qiskit_O3"])
        _, _, _, qb, _, _ = _agg_ext(nms, lambda nm: ext_by[nm]["results"]["Qiskit_O3_BasicBasis"])
        _, _, _, qv, _, _ = _agg_ext(nms, lambda nm: ext_by[nm]["results"]["VOQC_Nam"])
        ok_h = (
            abs(q4 - exp_q4) <= 0.015
            and abs(q3 - exp_q3) <= 0.015
            and abs(qn - exp_qn) <= 0.06
            and abs(qb - exp_qb) <= 0.06
            and abs(qv - exp_qv) <= 0.06
        )
        checks.append((
            lbl,
            ok_h,
            f"n={len(nms)}, LuWu Q4={q4:+.2f}% Q3={q3:+.2f}%, QkNISQ={qn:+.1f}%, QkBasic={qb:+.1f}%, VOQC={qv:+.1f}%",
        ))

    return checks


def verify_random_clifford_t_table() -> List[Tuple[str, bool, str]]:
    """Verifies Appendix E / Table S5 & Fig. S2: 60 unstructured random Clifford+T circuits."""
    import math
    import statistics

    checks: List[Tuple[str, bool, str]] = []
    rand_path = RESULTS_DIR / "unitary_random_clifford_t_60.json"
    if not rand_path.exists():
        checks.append(("Random C+T JSON Exists", False, f"Missing {rand_path}"))
        return checks

    d = _load_json("unitary_random_clifford_t_60.json")
    circs = d["circuits"]
    checks.append(("Table S5: 60 Random C+T Circuits", len(circs) == 60, f"n={len(circs)}"))

    def _red(i: float, o: float) -> float:
        return 100.0 * (i - o) / i if i > 0 else 0.0

    def _fit_alpha(xs: List[float], ys: List[float]) -> float:
        lx = [math.log(x) for x in xs]
        ly = [math.log(y) for y in ys]
        mx = sum(lx) / len(lx)
        my = sum(ly) / len(ly)
        return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)

    def _eval_regime(sub: List[Dict[str, Any]], m: str):
        it = i2 = idep = ot = o2 = odep = 0
        ok_c = []
        for c in sub:
            ini = c["init"]
            r = c["results"][m]
            it += ini["t_count"]; i2 += ini["two_qubit_basic"]; idep += ini["depth"]
            if r.get("ok"):
                ok_c.append(c)
                ot += r["t_count"]; o2 += r["two_qubit_basic"]; odep += r["depth"]
            else:
                ot += ini["t_count"]; o2 += ini["two_qubit_basic"]; odep += ini["depth"]
        fq3 = (_red(it, ot) + _red(i2, o2) + _red(idep, odep)) / 3.0
        mt = _red(sum(c["init"]["t_count"] for c in ok_c), sum(c["results"][m]["t_count"] for c in ok_c))
        m2 = _red(sum(c["init"]["two_qubit_basic"] for c in ok_c), sum(c["results"][m]["two_qubit_basic"] for c in ok_c))
        mdep = _red(sum(c["init"]["depth"] for c in ok_c), sum(c["results"][m]["depth"] for c in ok_c))
        mq3 = (mt + m2 + mdep) / 3.0
        l_mt = _red(sum(c["init"]["t_count"] for c in ok_c), sum(c["results"]["LuWu_G33"]["t_count"] for c in ok_c))
        l_m2 = _red(sum(c["init"]["two_qubit_basic"] for c in ok_c), sum(c["results"]["LuWu_G33"]["two_qubit_basic"] for c in ok_c))
        l_mdep = _red(sum(c["init"]["depth"] for c in ok_c), sum(c["results"]["LuWu_G33"]["depth"] for c in ok_c))
        l_mq3 = (l_mt + l_m2 + l_mdep) / 3.0
        return len(ok_c), fq3, (mt, m2, mdep, mq3), (l_mt, l_m2, l_mdep, l_mq3)

    d25 = [c for c in circs if c["regime"] == "width_scaling_d25"]
    d100 = [c for c in circs if c["regime"] == "high_depth_d100"]

    # Regime A targets (N=40, incorporating Exp 20 fair final adapters — verifies BOTH LuWu & Comp matched cells!)
    reg_a_targets = [
        ("LuWu_G33",                40,   21.12,   21.1, (34.0,  0.8, 28.5, 21.1)),
        ("VOQC_Nam",                40,   12.81,   12.8, (34.0,  0.8, 28.5, 21.1)),
        ("Qiskit_O3_BasicBasis",    40,   12.22,   12.2, (34.0,  0.8, 28.5, 21.1)),
        ("Feynman_O2",              40,   12.03,   12.0, (34.0,  0.8, 28.5, 21.1)),
        ("Qiskit_O3_NISQ",          40,    6.37,    6.4, (34.0,  0.8, 28.5, 21.1)),
        ("TKET_FullPeephole",       33,    1.84,    8.0, (34.3,  1.7, 28.4, 21.4)),
        ("PyZX_Teleport",           20,   -0.49,    9.4, (36.7,  6.6, 29.2, 24.2)),
        ("PyZX_Teleport_Then_TKET", 20,   -3.84,    1.7, (36.7,  6.6, 29.2, 24.2)),
        ("Feynman_O3",              15,  -18.94,  -77.4, (38.3, 10.3, 30.0, 26.2)),
        ("GUOQ_NAM",                40,  -27.33,  -27.3, (34.0,  0.8, 28.5, 21.1)),
        ("PyZX_FullReduce",         20, -138.55, -457.1, (36.7,  6.6, 29.2, 24.2)),
        ("QuiZX_BasicOpt",          25, -724.00, -1502.4, (35.9, 4.1, 29.0, 23.0)),
    ]
    for m, exp_n, exp_fq3, exp_mq3, exp_lw in reg_a_targets:
        n_ok, fq3, (_, _, _, mq3), lw_m = _eval_regime(d25, m)
        ok_m = (
            n_ok == exp_n
            and abs(fq3 - exp_fq3) <= 0.02
            and abs(mq3 - exp_mq3) <= 0.1
            and all(abs(lw_m[j] - exp_lw[j]) <= 0.06 for j in range(4))
        )
        checks.append((f"Table S5 RegA: {m}", ok_m, f"n={n_ok}/40, fullQ3={fq3:+.2f}%, LuWu/Comp Q3={lw_m[3]:+.1f}/{mq3:+.1f}%"))

    # Regime B targets (N=20, incorporating Exp 20 fair final adapters — verifies BOTH LuWu & Comp matched cells!)
    reg_b_targets = [
        ("LuWu_G33",                20,   23.59,   23.6, (34.0,  8.0, 28.8, 23.6)),
        ("VOQC_Nam",                20,   14.37,   14.4, (34.0,  8.0, 28.8, 23.6)),
        ("Qiskit_O3_BasicBasis",    20,   13.18,   13.2, (34.0,  8.0, 28.8, 23.6)),
        ("Feynman_O2",              20,   12.25,   12.3, (34.0,  8.0, 28.8, 23.6)),
        ("TKET_FullPeephole",       20,    9.01,    9.0, (34.0,  8.0, 28.8, 23.6)),
        ("Qiskit_O3_NISQ",          20,    7.47,    7.5, (34.0,  8.0, 28.8, 23.6)),
        ("PyZX_Teleport",           15,    5.27,   11.8, (34.1, 12.8, 29.1, 25.3)),
        ("PyZX_Teleport_Then_TKET", 15,    0.34,    4.9, (34.1, 12.8, 29.1, 25.3)),
        ("GUOQ_NAM",                20,   -7.42,   -7.4, (34.0,  8.0, 28.8, 23.6)),
        ("Feynman_O3",               7,  -12.14,  -46.9, (34.3, 23.4, 32.5, 30.0)),
        ("PyZX_FullReduce",         15, -105.11, -167.8, (34.1, 12.8, 29.1, 25.3)),
        ("QuiZX_BasicOpt",          20, -532.98, -533.0, (34.0,  8.0, 28.8, 23.6)),
    ]
    for m, exp_n, exp_fq3, exp_mq3, exp_lw in reg_b_targets:
        n_ok, fq3, (_, _, _, mq3), lw_m = _eval_regime(d100, m)
        ok_m = (
            n_ok == exp_n
            and abs(fq3 - exp_fq3) <= 0.02
            and abs(mq3 - exp_mq3) <= 0.1
            and all(abs(lw_m[j] - exp_lw[j]) <= 0.06 for j in range(4))
        )
        checks.append((f"Table S5 RegB: {m}", ok_m, f"n={n_ok}/20, fullQ3={fq3:+.2f}%, LuWu/Comp Q3={lw_m[3]:+.1f}/{mq3:+.1f}%"))

    # Power-law scaling exponent for LuWu on Regime A (n=16..1024)
    xs_lw = [16, 32, 64, 128, 256, 512, 1024]
    ys_lw = [
        statistics.median(c["results"]["LuWu_G33"]["elapsed_ms"] for c in d25 if c["qubits"] == w) / 1000.0
        for w in xs_lw
    ]
    alpha_lw = _fit_alpha(xs_lw, ys_lw)
    checks.append(("Table S5: LuWu Random Scaling alpha", abs(alpha_lw - 1.12) <= 0.015, f"alpha={alpha_lw:.2f} (1024q={ys_lw[-1]:.2f}s)"))

    # 100% per-circuit Q3 win rate across all 60 circuits against all 11 baselines (0 losses, 0 ties)
    total_cmp = total_wins = 0
    for c in circs:
        ini = c["init"]
        lw = c["results"]["LuWu_G33"]
        qlw = (_red(ini["t_count"], lw["t_count"]) + _red(ini["two_qubit_basic"], lw["two_qubit_basic"]) + _red(ini["depth"], lw["depth"])) / 3.0
        for m in d["meta"]["methods"]:
            if m == "LuWu_G33" or not c["results"][m].get("ok"):
                continue
            r = c["results"][m]
            qb = (_red(ini["t_count"], r["t_count"]) + _red(ini["two_qubit_basic"], r["two_qubit_basic"]) + _red(ini["depth"], r["depth"])) / 3.0
            total_cmp += 1
            if qlw > qb + 1e-6:
                total_wins += 1
    checks.append(("Appendix E: LuWu 100% Q3 Win Rate", total_wins == total_cmp and total_cmp > 0, f"{total_wins}/{total_cmp} wins (0 ties, 0 losses)"))

    return checks


def verify_v2_exp16_and_exp17() -> List[Tuple[str, bool, str]]:
    """Verifies all v2.0 Exp 16 / 16c / 17 / 18 / 19 / 20 results (Fig. 1(c) trace, Fig. 3 fair re-benchmarks,
    Fig. 4 gate-count scaling & baseline overlays, Table S6 VmHWM memory, Quartz Clifford+T ECC,
    and Random-60 exact verification)."""
    checks: List[Tuple[str, bool, str]] = []

    def _fit_slope(xs: List[float], ys: List[float]) -> float:
        lx = [math.log(x) for x in xs]
        ly = [math.log(y) for y in ys]
        mx = sum(lx) / len(lx)
        my = sum(ly) / len(ly)
        return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)

    # 1. Exp 17 Part D: authentic C++11 G33 mod5_4 trace (Fig. 1c)
    tr = _load_json("exp17_g33_mod5_4_trace.json")
    max_d = max(s["D"] for s in tr["steps"])
    ok_d = (
        tr["circuit"] == "mod5_4"
        and tr["trace_length"] == 474
        and tr["init"]["t_count"] == 28 and tr["final_g33"]["t_count"] == 8
        and tr["init"]["two_qubit_basic"] == 28 and tr["final_g33"]["two_qubit_basic"] == 22
        and tr["init"]["depth"] == 48 and tr["final_g33"]["depth"] == 27
        and abs(max_d - 0.1122) <= 0.002
    )
    checks.append(("v2 Fig. 1c: mod5_4 G33 trace", ok_d, f"steps={tr['trace_length']}, T:28->8, 2Q:28->22, Dep:48->27, maxD={max_d:.3f}"))

    # 2. Archival Exp 16: adaptive-budget gate-count runtime scaling (Appendix F.1)
    e16 = _load_json("exp16_scaling_and_memory_vs_N.json")
    by_g: Dict[str, List[Dict[str, Any]]] = {}
    for r in e16["records"]:
        by_g.setdefault(r["group"], []).append(r)
    for grp, exp_beta in [("mod_mult_n2", 0.98), ("chem_jw_n4", 0.87), ("cuccaro_n1", 0.94)]:
        rows = sorted([r for r in by_g[grp] if r["N_gates"] >= 1000], key=lambda x: x["N_gates"])
        b = _fit_slope([r["N_gates"] for r in rows], [r["median_ms"] / 1000.0 for r in rows])
        checks.append((f"Archival Exp16 (adaptive): {grp} beta", abs(b - exp_beta) <= 0.02, f"beta={b:.2f} (exp {exp_beta:.2f})"))
    r32_bn: Dict[int, List[Dict[str, Any]]] = {}
    for r in by_g["rand_fixed_n32"]:
        r32_bn.setdefault(r["N_gates"], []).append(r)
    rx = sorted(r32_bn.keys())
    ry = [statistics.median(r["median_ms"] for r in r32_bn[ng]) / 1000.0 for ng in rx]
    b_r32 = _fit_slope(rx, ry)
    checks.append(("Archival Exp16 (adaptive): rand_n32 beta", abs(b_r32 - 1.07) <= 0.03, f"beta={b_r32:.2f}"))

    # 3. Archival Exp 16c: adaptive-budget isolated VmHWM peak memory
    e16c = _load_json("exp16c_true_memory_vs_N.json")
    bm: Dict[str, List[Dict[str, Any]]] = {}
    all_kpg: List[float] = []
    for r in e16c["records"]:
        bm.setdefault(r["group"], []).append(r)
    for grp, exp_gam in [("mod_mult_n2", 0.87), ("chem_jw_n4", 0.84), ("chem_real_public", 0.97), ("cuccaro_n1", 0.91), ("rand_fixed_n32", 0.87), ("rand_1d_local", 0.89)]:
        rows = sorted([r for r in bm[grp] if r["N_gates"] >= 1000], key=lambda x: x["N_gates"])
        g = _fit_slope([r["N_gates"] for r in rows], [r["delta_total_mb"] for r in rows])
        all_kpg.extend([r["delta_total_mb"] * 1024.0 / r["N_gates"] for r in rows])
        checks.append((f"Archival Exp16c VmHWM: {grp}", abs(g - exp_gam) <= 0.02, f"gamma={g:.2f}, maxPeak={rows[-1]['peak_hwm_mb']:.1f}MiB"))
    checks.append(("Archival Exp16c: KiB/gate range", abs(min(all_kpg) - 1.39) <= 0.05 and abs(max(all_kpg) - 6.07) <= 0.05, f"{min(all_kpg):.2f}..{max(all_kpg):.2f} KiB/gate"))

    # 4. Exp 17 Part C: sequential 1-core Fig. 4a baseline scaling curves
    e17c = _load_json("exp17_fig4a_baselines_seq1core.json")
    mm_b = e17c["mod_mult_n2"]
    qkx = [r["n_gates"] for r in mm_b if "qiskit_o3_basic_s" in r and r["n_gates"] >= 1000]
    qky = [r["qiskit_o3_basic_s"] for r in mm_b if "qiskit_o3_basic_s" in r and r["n_gates"] >= 1000]
    vox = [r["n_gates"] for r in mm_b if "voqc_s" in r and r["n_gates"] >= 1000]
    voy = [r["voqc_s"] for r in mm_b if "voqc_s" in r and r["n_gates"] >= 1000]
    bqk, bvo = _fit_slope(qkx, qky), _fit_slope(vox, voy)
    checks.append(("v2 Fig. 4a: Seq Qiskit & VOQC beta", abs(bqk - 1.13) <= 0.02 and abs(bvo - 1.99) <= 0.02, f"Qiskit={bqk:.2f}, VOQC={bvo:.2f}"))

    # 5. Exp 17 Part A: Fair adapter-fixed Unseen-131 + Quartz Clifford+T ECC (Fig. 3 & Table S3)
    u212 = _load_json("unitary_212_g0_g33.json")
    u_by = {c["name"]: c for c in u212["circuits"] if c["split"] == "unseen_131"}
    e17a = _load_json("exp17_fair_unseen131.json")
    f_by = {c["name"]: c for c in e17a["circuits"]}
    all_nms = list(u_by.keys())
    sm_nms = [nm for nm in all_nms if u_by[nm]["init"]["total_basic"] <= 5000]
    sm_ct = [nm for nm in sm_nms if f_by[nm]["is_clifford_t"]]

    def _ok17(r: Dict[str, Any] | None) -> bool:
        return bool(r) and bool(r.get("ok", False)) and not bool(r.get("timeout", False)) and not r.get("error")

    for m, pool, exp_n, exp_b_q3 in [
        ("TKET_FullPeephole_Fixed",          all_nms,  95, 15.7),
        ("PyZX_Teleport_Then_TKET_Fixed",    all_nms,  86, 32.7),
        ("PyZX_TeleportRaw_Then_TKET_Fixed", all_nms,  85, 31.1),
        ("VOQC_Nam_Folded",                  all_nms, 106, 22.5),
        ("Feynman_O2_Folded",                all_nms, 105, 14.5),
        ("GUOQ_NAM_Folded",                  sm_nms,   74, 17.9),
        ("Quartz_NAM_Folded",                sm_nms,   72,  6.9),
        ("Quartz_CliffordT_ECC",             sm_ct,    37,  6.1),
    ]:
        sub = [nm for nm in pool if _ok17(f_by[nm]["results"].get(m))]
        ks = ("t_count", "two_qubit_basic", "depth")
        rs_b = [100.0 * (sum(u_by[nm]["init"][k] for nm in sub) - sum(f_by[nm]["results"][m][k] for nm in sub)) / sum(u_by[nm]["init"][k] for nm in sub) for k in ks]
        q3_b = sum(rs_b) / 3.0
        checks.append((f"v2 Exp17 Fair: {m}", len(sub) == exp_n and abs(q3_b - exp_b_q3) <= 0.15, f"n={len(sub)}/{len(pool)}, matched Q3={q3_b:+.1f}%"))

    # 6. Exp 17 Part B: Random-60 exact 10/10 Qiskit tensor verification & fixed TKET
    e17b = _load_json("exp17_fair_random60.json")
    tv_8q = [c["results"]["Qiskit_O3_NISQ_FixedSnap"].get("tensor_verified") for c in e17b["circuits"] if c["qubits"] == 8]
    checks.append(("v2 Exp17 Part B: 10/10 8q Qiskit exact", len(tv_8q) == 10 and all(tv_8q), f"verified={sum(bool(x) for x in tv_8q)}/10"))

    # 7. Exp 18: Unthrottled Tarjan-SCC Fig. 4 (4 benchmark families) & Table S6 VmHWM
    e18 = _load_json("exp18_fig4_unthrottled_vs_N.json")
    e18_recs = e18["records"]
    e18_mem = e18["memory_records"]
    for grp, exp_beta in [("mod_mult_n2", 1.12), ("chem_jw_n4", 1.11), ("cuccaro_n1", 1.10)]:
        rows = sorted([r for r in e18_recs if r["group"] == grp and r["N_gates"] >= 1000], key=lambda x: x["N_gates"])
        b = _fit_slope([r["N_gates"] for r in rows], [r["median_ms"] / 1000.0 for r in rows])
        checks.append((f"v2 Exp18 Fig. 4a: {grp} beta", abs(b - exp_beta) <= 0.02, f"beta={b:.2f} (exp {exp_beta:.2f})"))
    e18_r32: Dict[int, List[Dict[str, Any]]] = {}
    for r in e18_recs:
        if r["group"] == "rand_fixed_n32":
            e18_r32.setdefault(r["N_gates"], []).append(r)
    e18_rx = sorted(e18_r32.keys())
    e18_ry = [statistics.median(r["median_ms"] for r in e18_r32[ng]) / 1000.0 for ng in e18_rx]
    b18_r32 = _fit_slope(e18_rx, e18_ry)
    checks.append(("v2 Exp18 Fig. 4a: rand_fixed_n32 beta", abs(b18_r32 - 1.26) <= 0.02, f"beta={b18_r32:.2f}"))

    # Fig. 4b flat non-decaying reductions across N = 1k..256k
    r2q_means = [statistics.mean(100.0 * (r["init"]["two_qubit_basic"] - r["out"]["two_qubit_basic"]) / r["init"]["two_qubit_basic"] for r in e18_r32[ng]) for ng in e18_rx]
    rtot_means = [statistics.mean(100.0 * (r["init"]["total_basic"] - r["out"]["total_basic"]) / r["init"]["total_basic"] for r in e18_r32[ng]) for ng in e18_rx]
    rt_means = [statistics.mean(100.0 * (r["init"]["t_count"] - r["out"]["t_count"]) / r["init"]["t_count"] for r in e18_r32[ng]) for ng in e18_rx]
    rdep_means = [statistics.mean(100.0 * (r["init"]["depth"] - r["out"]["depth"]) / r["init"]["depth"] for r in e18_r32[ng]) for ng in e18_rx]
    ok_flat = (
        6.3 <= min(r2q_means) and max(r2q_means) <= 7.8
        and 17.6 <= min(rtot_means) and max(rtot_means) <= 19.0
        and 33.0 <= min(rt_means) and max(rt_means) <= 35.0
        and 24.7 <= min(rdep_means) and max(rdep_means) <= 27.3
    )
    checks.append((
        "v2 Exp18 Fig. 4b: Flat reductions (1k..256k)",
        ok_flat,
        f"T={min(rt_means):.1f}..{max(rt_means):.1f}%, Dep={min(rdep_means):.1f}..{max(rdep_means):.1f}%, Tot={min(rtot_means):.1f}..{max(rtot_means):.1f}%, 2Q={min(r2q_means):.1f}..{max(r2q_means):.1f}%",
    ))

    # Table S6: Unthrottled VmHWM peak memory across all 4 families
    e18_kpg: List[float] = []
    e18_max_hwm = 0.0
    for grp, exp_gam in [("mod_mult_n2", 0.93), ("chem_jw_n4", 0.87), ("cuccaro_n1", 0.90), ("rand_fixed_n32", 0.92)]:
        rows = sorted([r for r in e18_mem if r["group"] == grp and r["N_gates"] >= 1000], key=lambda x: x["N_gates"])
        g = _fit_slope([r["N_gates"] for r in rows], [r["delta_total_mb"] for r in rows])
        e18_kpg.extend([r["delta_total_mb"] * 1024.0 / r["N_gates"] for r in rows])
        e18_max_hwm = max(e18_max_hwm, max(r["peak_hwm_mb"] for r in rows))
        checks.append((f"v2 Exp18 Table S6 VmHWM: {grp}", abs(g - exp_gam) <= 0.02, f"gamma={g:.2f}, maxPeak={rows[-1]['peak_hwm_mb']:.1f}MiB"))
    checks.append((
        "v2 Exp18 Table S6: KiB/g & <1GiB peak",
        abs(min(e18_kpg) - 2.17) <= 0.05 and abs(max(e18_kpg) - 6.05) <= 0.05 and e18_max_hwm < 1024.0,
        f"{min(e18_kpg):.2f}..{max(e18_kpg):.2f} KiB/g, maxPeak={e18_max_hwm:.1f} MiB",
    ))

    # 8. Exp 19: Feynman -O3 (1e-10 snap + folded) & Official 1-hour GUOQ / Quartz (Fig. 3 & Table S3)
    e19f = _load_json("exp19_feynman_o3_folded_unseen131.json")
    f3_by = {c["name"]: c for c in e19f["circuits"]}
    f3_sub = [nm for nm in all_nms if f3_by[nm].get("ok")]
    ks4 = ("t_count", "two_qubit_basic", "total_basic", "depth")
    f3_rs = [
        100.0 * (sum(u_by[nm]["init"][k] for nm in f3_sub) - sum(f3_by[nm]["folded"][k] for nm in f3_sub))
        / sum(u_by[nm]["init"][k] for nm in f3_sub)
        for k in ks4
    ]
    f3_q3 = (f3_rs[0] + f3_rs[1] + f3_rs[3]) / 3.0
    lw67_rs = [
        100.0 * (sum(u_by[nm]["init"][k] for nm in f3_sub) - sum(u_by[nm]["results"]["Gen_33"][k] for nm in f3_sub))
        / sum(u_by[nm]["init"][k] for nm in f3_sub)
        for k in ks4
    ]
    checks.append((
        "v2 Exp19 Fig. 3: Feynman -O3 folded",
        len(f3_sub) == 67
        and abs(f3_rs[0] - 47.34) <= 0.1 and abs(f3_rs[1] - 14.72) <= 0.1
        and abs(f3_rs[2] - 33.62) <= 0.1 and abs(f3_rs[3] - (-61.02)) <= 0.15
        and abs(f3_q3 - 0.35) <= 0.1 and lw67_rs[0] >= f3_rs[0],
        f"n={len(f3_sub)}/131, T={f3_rs[0]:+.1f}%, 2Q={f3_rs[1]:+.1f}%, Tot={f3_rs[2]:+.1f}%, Dep={f3_rs[3]:+.1f}%, Q3={f3_q3:+.1f}%",
    ))

    e19s = _load_json("exp19_superopt_1h_unseen74.json")
    for lbl, key, exp_rs, exp_q3 in [
        ("v2 Exp19 Fig. 3: GUOQ 1h official",   "guoq_1h",   (37.33, 19.00, 33.03, 15.43), 23.92),
        ("v2 Exp19 Fig. 3: Quartz 1h official", "quartz_1h", (33.99, 12.05, 29.05, 11.57), 19.20),
    ]:
        s_by = {c["name"]: c for c in e19s[key]}
        s_sub = [nm for nm in sm_nms if s_by[nm].get("ok")]
        s_rs = [
            100.0 * (sum(u_by[nm]["init"][k] for nm in s_sub) - sum(s_by[nm]["folded"][k] for nm in s_sub))
            / sum(u_by[nm]["init"][k] for nm in s_sub)
            for k in ks4
        ]
        s_q3 = (s_rs[0] + s_rs[1] + s_rs[3]) / 3.0
        ok_s = (
            len(s_sub) == 74
            and all(abs(s_rs[j] - exp_rs[j]) <= 0.1 for j in range(4))
            and abs(s_q3 - exp_q3) <= 0.1
        )
        checks.append((lbl, ok_s, f"n={len(s_sub)}/74, T={s_rs[0]:+.1f}%, 2Q={s_rs[1]:+.1f}%, Tot={s_rs[2]:+.1f}%, Dep={s_rs[3]:+.1f}%, Q3={s_q3:+.2f}%"))

    # 9. Exp 20: Final fair adapter checks (Unseen-131, Random-60 10/10 exact, Linear-Map-64 17/17 exact TKET)
    e20a = _load_json("exp20_unseen131_fair_final.json")
    a_by = {c["name"]: c["results"] for c in e20a["circuits"]}
    sub_tp_tk = [nm for nm in all_nms if _ok17(a_by[nm].get("PyZX_Teleport_Then_TKET_NoSwap_Fixed"))]
    tp_rs = [
        100.0 * (sum(u_by[nm]["init"][k] for nm in sub_tp_tk) - sum(a_by[nm]["PyZX_Teleport_Then_TKET_NoSwap_Fixed"][k] for nm in sub_tp_tk))
        / sum(u_by[nm]["init"][k] for nm in sub_tp_tk)
        for k in ks4
    ]
    checks.append((
        "v2 Exp20 Fig. 3: PyZX-TP -> TKET (no-swap)",
        len(sub_tp_tk) == 86 and abs(tp_rs[0] - 48.9) <= 0.1 and abs(tp_rs[1] - 23.7) <= 0.1 and abs(tp_rs[2] - 38.9) <= 0.1 and abs(tp_rs[3] - 25.4) <= 0.1,
        f"n={len(sub_tp_tk)}/131, T={tp_rs[0]:+.1f}%, 2Q={tp_rs[1]:+.1f}%, Tot={tp_rs[2]:+.1f}%, Dep={tp_rs[3]:+.1f}%",
    ))

    e20d = _load_json("exp20_unseen131_nam_folded_final.json")
    d_by = {c["name"]: c["results"] for c in e20d["circuits"]}
    sub_voqc = [nm for nm in all_nms if _ok17(d_by[nm].get("VOQC_Nam_Folded"))]
    vo_rs = [
        100.0 * (sum(u_by[nm]["init"][k] for nm in sub_voqc) - sum(d_by[nm]["VOQC_Nam_Folded"][k] for nm in sub_voqc))
        / sum(u_by[nm]["init"][k] for nm in sub_voqc)
        for k in ks4
    ]
    checks.append((
        "v2 Exp20 Fig. 3: VOQC multi-gate folded",
        len(sub_voqc) == 109 and abs(vo_rs[0] - 41.2) <= 0.1 and abs(vo_rs[1] - 16.8) <= 0.1 and abs(vo_rs[2] - 39.5) <= 0.1 and abs(vo_rs[3] - 23.3) <= 0.1,
        f"n={len(sub_voqc)}/131, T={vo_rs[0]:+.1f}%, 2Q={vo_rs[1]:+.1f}%, Tot={vo_rs[2]:+.1f}%, Dep={vo_rs[3]:+.1f}%",
    ))

    e20b = _load_json("exp20_random60_fair_final.json")
    e20b_8q = [c for c in e20b["circuits"] if c["qubits"] == 8]
    e20b_methods = list(e20b_8q[0]["results"].keys()) if e20b_8q else []
    e20b_checked = sum(
        1
        for c in e20b_8q
        for m in e20b_methods
        if c["results"][m].get("ok") and "tensor_verified" in c["results"][m]
    )
    e20b_passed = sum(
        1
        for c in e20b_8q
        for m in e20b_methods
        if c["results"][m].get("ok") and c["results"][m].get("tensor_verified") is True
    )
    e20b_ok = (len(e20b_8q) == 10 and len(e20b_methods) == 7 and e20b_checked == 70 and e20b_passed == 70)
    checks.append((
        "v2 Exp20 Part B: 70/70 8q exact verified",
        e20b_ok,
        f"verified={e20b_passed}/{e20b_checked} across {len(e20b_8q)} 8q circuits x {len(e20b_methods)} methods",
    ))

    # Cross-file merge consistency checks (merged summary JSONs match raw Exp 19/20 outputs)
    ext_m = _load_json("unitary_unseen131_extended_baselines.json")
    ext_m_by = {c["name"]: c["results"] for c in ext_m["circuits"]}
    merge_ok = True
    merge_detail = []
    for raw_key, merged_key in [
        ("Qiskit_O3_BasicBasis_Fixed", "Qiskit_O3_BasicBasis"),
        ("TKET_FullPeephole_NoSwap_Fixed", "TKET_FullPeephole"),
        ("PyZX_Teleport_Then_TKET_NoSwap_Fixed", "PyZX_Teleport_Then_TKET"),
        ("PyZX_TeleportRaw_Then_TKET_NoSwap_Fixed", "PyZX_TeleportRaw_Then_TKET"),
    ]:
        mism = sum(
            1 for nm in all_nms
            if bool(a_by[nm][raw_key].get("ok")) != bool(ext_m_by[nm][merged_key].get("ok"))
            or (a_by[nm][raw_key].get("ok") and a_by[nm][raw_key]["total_basic"] != ext_m_by[nm][merged_key]["total_basic"])
        )
        if mism:
            merge_ok = False
        merge_detail.append(f"{merged_key}:{mism}")
    for raw_key, merged_key in [("VOQC_Nam_Folded", "VOQC_Nam"), ("Feynman_O2_Folded", "Feynman_O2")]:
        mism = sum(
            1 for nm in all_nms
            if bool(d_by[nm][raw_key].get("ok")) != bool(ext_m_by[nm][merged_key].get("ok"))
            or (d_by[nm][raw_key].get("ok") and d_by[nm][raw_key]["total_basic"] != ext_m_by[nm][merged_key]["total_basic"])
        )
        if mism:
            merge_ok = False
        merge_detail.append(f"{merged_key}:{mism}")
    mism_f3 = sum(
        1 for nm in all_nms
        if bool(f3_by[nm].get("ok")) != bool(ext_m_by[nm]["Feynman_O3"].get("ok"))
        or (f3_by[nm].get("ok") and f3_by[nm]["folded"]["total_basic"] != ext_m_by[nm]["Feynman_O3"]["total_basic"])
    )
    if mism_f3:
        merge_ok = False
    merge_detail.append(f"Feynman_O3:{mism_f3}")
    checks.append(("v2 Exp19/20 Merge Consistency (Unseen-131)", merge_ok, "mismatches: " + ", ".join(merge_detail)))

    e20c = _load_json("exp20_linear_map_64_fair_baselines.json")
    tk_ex = [c["results"]["TKET_Fixed"] for c in e20c["circuits"] if c["results"]["TKET_Fixed"].get("status") == "PASS" and c["results"]["TKET_Fixed"].get("exact_checked")]
    checks.append((
        "v2 Exp20 Part C: TKET 17/17 exact LM checks",
        len(tk_ex) == 17 and all(r.get("verified") for r in tk_ex),
        f"verified={sum(bool(r.get('verified')) for r in tk_ex)}/17",
    ))

    return checks


def run_all_verifications() -> bool:
    """Runs all verifications, prints a formatted table, and returns True on success."""
    all_checks: List[Tuple[str, bool, str]] = []
    
    print("\n" + "=" * 90)
    print("LuWu Manuscript Results Verifier -- Standalone Reproducibility Certification")
    print("=" * 90)

    try:
        all_checks.extend(verify_overview_table())
        all_checks.extend(verify_evolution_table())
        all_checks.extend(verify_repos_table())
        all_checks.extend(verify_scaling_table())
        all_checks.extend(verify_linear_map_table())
        all_checks.extend(verify_extended_baselines_table())
        all_checks.extend(verify_random_clifford_t_table())
        all_checks.extend(verify_v2_exp16_and_exp17())
    except Exception as exc:
        print(f"\n[FATAL ERROR during verification]: {exc}\n")
        return False

    # Print Table
    print(f"\n{'Status':<8} | {'Test Name':<42} | {'Details'}")
    print("-" * 90)
    failed = 0
    for name, ok, detail in all_checks:
        status_str = "[PASS]" if ok else "[FAIL]"
        if not ok:
            failed += 1
        print(f"{status_str:<8} | {name:<42} | {detail}")
    print("-" * 90)
    total = len(all_checks)
    passed = total - failed
    print(f"Summary: {passed}/{total} checks passed ({failed} failures).\n")
    return failed == 0

if __name__ == "__main__":
    success = run_all_verifications()
    sys.exit(0 if success else 1)
