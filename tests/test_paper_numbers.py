"""Pytest test suite asserting bit-level and aggregate fidelity of paper headline numbers.

Directly wraps the standalone verification functions in scripts/verify_paper_tables.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from verify_paper_tables import (
    verify_overview_table,
    verify_evolution_table,
    verify_repos_table,
    verify_scaling_table,
    verify_linear_map_table,
    verify_extended_baselines_table,
    verify_random_clifford_t_table,
    verify_v2_exp16_and_exp17,
)


def test_overview_table():
    checks = verify_overview_table()
    failed = [f"{name}: {detail}" for name, ok, detail in checks if not ok]
    assert not failed, f"Overview table verification failed on {len(failed)} checks - \n" + "\n".join(failed)


def test_evolution_table():
    checks = verify_evolution_table()
    failed = [f"{name}: {detail}" for name, ok, detail in checks if not ok]
    assert not failed, f"Evolution table verification failed on {len(failed)} checks - \n" + "\n".join(failed)


def test_repos_table():
    checks = verify_repos_table()
    failed = [f"{name}: {detail}" for name, ok, detail in checks if not ok]
    assert not failed, f"Per-repository table verification failed on {len(failed)} checks - \n" + "\n".join(failed)


def test_scaling_table():
    checks = verify_scaling_table()
    failed = [f"{name}: {detail}" for name, ok, detail in checks if not ok]
    assert not failed, f"Scaling table verification failed on {len(failed)} checks - \n" + "\n".join(failed)


def test_linear_map_table():
    checks = verify_linear_map_table()
    failed = [f"{name}: {detail}" for name, ok, detail in checks if not ok]
    assert not failed, f"Linear-map table verification failed on {len(failed)} checks - \n" + "\n".join(failed)


def test_extended_baselines_table():
    checks = verify_extended_baselines_table()
    failed = [f"{name}: {detail}" for name, ok, detail in checks if not ok]
    assert not failed, f"Extended baselines verification failed on {len(failed)} checks - \n" + "\n".join(failed)


def test_random_clifford_t_table():
    checks = verify_random_clifford_t_table()
    failed = [f"{name}: {detail}" for name, ok, detail in checks if not ok]
    assert not failed, f"Random Clifford+T verification failed on {len(failed)} checks - \n" + "\n".join(failed)


def test_v2_scaling_memory_and_fair_rebenchmarks():
    checks = verify_v2_exp16_and_exp17()
    failed = [f"{name}: {detail}" for name, ok, detail in checks if not ok]
    assert not failed, f"v2.0 Exp 16-20 verification failed on {len(failed)} checks - \n" + "\n".join(failed)
