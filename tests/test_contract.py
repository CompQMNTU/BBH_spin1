"""The harness contract fixtures (tests/contract_cases.py) have the shape the code writes now.

A failure here means the out.json format changed: regenerate the fixtures
(scripts/make_contract_fixtures.py), add a "Harness impact" line to CHANGELOG.md, and open a
`handover` issue in the harness repo after the merge (CLAUDE.md).
"""
import json
import os

import pytest

import contract_cases as cc

pytestmark = pytest.mark.ad

# fields that s1h.collect_ipeps.parse_run reads (harness PR #21); each fixture must have them
HARNESS_TOP = ("status", "D", "chi_stages", "wall_time")
HARNESS_VALIDATION = ("energies", "class_energies", "ctm_converged", "c3_spread", "order")


@pytest.mark.parametrize("name", sorted(cc.CASES))
def test_fixture_has_harness_fields(name):
    with open(cc.fixture_path(name)) as f:
        rec = json.load(f)
    assert all(k in rec for k in HARNESS_TOP)
    assert rec["status"] in ("converged", "stalled", "max_steps")  # never "time" (harness rejects it)
    assert isinstance(rec["history"][-1]["grad_norm"], float)
    assert rec["options"]["ad"] == cc.CASES[name]["ad"]
    assert {"git", "host"} <= set(rec["metadata"])
    v = rec["validation"]
    assert all(k in v for k in HARNESS_VALIDATION)
    assert len(v["energies"]) == 2 and set(v["energies"]) == set(v["class_energies"]) == set(v["ctm_converged"])
    top = v["class_energies"][max(v["energies"], key=int)]
    assert {"h", "v", "d"} <= set(top)
    assert all(len(mq) == 2 for mq in v["order"].values())
    assert set(v["chirality"]) >= {"up", "down", "mean_up", "mean_down", "mean", "mean_abs", "convention"}


def test_fixture_cases_cover_the_contract():
    recs = {n: json.load(open(cc.fixture_path(n))) for n in cc.CASES}
    assert recs["sqrt3_fp"]["options"]["ad"] == "fp" and recs["sqrt3_fp"]["cell"]["unique_sites"] == 3
    assert recs["p22_unrolled"]["cell"]["dims"] == [2, 2]
    assert {"nnn_d", "nnn_k1", "nnn_k2"} <= set(next(iter(recs["p22_unrolled"]["validation"]["class_energies"].values())))
    assert len(recs["p22_unrolled"]["validation"]["chirality"]["up"]) == 4  # one up triangle per site
    assert recs["max_steps"]["status"] == "max_steps" and recs["max_steps"]["J_chi"] == -0.2
    assert {"tri_up", "tri_down"} <= set(next(iter(recs["max_steps"]["validation"]["class_energies"].values())))
    c = recs["complex_seed"]
    assert c["options"]["complex"] is True and "J_chi" not in c and c["validation"]["chirality"]["mean_abs"] > 0
    n = recs["sqrt3_fp_nnn"]
    assert n["init"]["bp_gates"] == "nn" and n["options"]["ad"] == "fp" and n["cell"]["unique_sites"] == 3
    assert {"nnn_d", "nnn_k1", "nnn_k2"} <= set(next(iter(n["validation"]["class_energies"].values())))


@pytest.mark.parametrize("name", sorted(cc.CASES))
def test_fixture_matches_the_code(name, tmp_path):
    with open(cc.fixture_path(name)) as f:
        stored = json.load(f)
    fresh = cc.run_case(name, str(tmp_path))
    assert cc.schema(fresh) == cc.schema(stored), (
        f"out.json format of case {name!r} changed; regenerate with scripts/make_contract_fixtures.py")
