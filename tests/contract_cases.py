"""Contract fixtures for the S1TriangularHarness collector (``s1h pin check ipeps``).

The harness keeps no copy of this code. Before a re-pin it parses ``tests/data/contract/<case>/out.json``
at the new commit with its collector (``s1h.collect_ipeps.parse_run``). The fixtures are written by
the real code path (``runs.run_variational``) at tiny D and chi on the CPU; their numbers mean
nothing, their shape is the exact shape the code writes.

``tests/test_contract.py`` regenerates every case and compares the structure (keys, value types)
with the stored file, so a change of the output format fails until the fixtures are regenerated:

    uv run --extra ad python scripts/make_contract_fixtures.py            # all cases
    uv run --extra ad python scripts/make_contract_fixtures.py sqrt3_fp   # one case

Cases (no ``status: "time"`` case: the harness rejects a max_hours stop by design):

- ``sqrt3_fp``: sqrt3 cell, ``ad: fp``, seed bp:AFM3_120, NN model, validated at 2 chi.
- ``p22_unrolled``: (2, 2) cell, ``ad: unrolled``, complex seed bp:TETRA, J2 != 0 (NNN classes, complex
  state; the short BP seed at this point loses most of its chirality, which does not matter here).
- ``max_steps``: a chain that ends on ``max_steps``, with validation; J_chi != 0 (adds the top-level
  ``J_chi`` and the class energies 'tri_up', 'tri_down').
- ``complex_seed``: sqrt3 cell, ``ad: unrolled``, real seed AFM3_120 made complex (``complex: true``)
  at J_chi = 0: complex state, non-zero ``validation.chirality``, no top-level ``J_chi``.
- ``sqrt3_fp_nnn``: sqrt3 cell, ``ad: fp``, J2 != 0, seed bp:AFQ with ``complex: true`` (NN-only BP start:
  ``init.bp_gates = "nn"``; NNN class energies on sqrt3).
"""
import json
import os

CONTRACT_DIR = os.path.join(os.path.dirname(__file__), "data", "contract")

_COMMON = {"task": "variational", "threads": 1, "sym": "dense", "device": "cpu", "D": 2, "chi": 8,
           "validate_chi": [4, 8], "rng": 0, "schedule": [0.1], "max_sweeps": 40}

CASES = {
    "sqrt3_fp": {**_COMMON, "theta_over_pi": 0.0, "seed": "bp:AFM3_120", "cell": "sqrt3", "ad": "fp",
                 "max_steps": 3},
    "p22_unrolled": {**_COMMON, "theta_over_pi": 0.15, "J2": 0.1, "seed": "bp:TETRA", "cell": "patch",
                     "cell_dims": [2, 2], "ad": "unrolled", "max_steps": 3},
    "max_steps": {**_COMMON, "theta_over_pi": 0.194, "J_chi": -0.2, "seed": "AFM3_120", "cell": "sqrt3",
                  "ad": "unrolled", "max_steps": 2},
    "complex_seed": {**_COMMON, "theta_over_pi": 0.1, "seed": "AFM3_120", "cell": "sqrt3", "ad": "unrolled",
                     "complex": True, "max_steps": 2},
    "sqrt3_fp_nnn": {**_COMMON, "theta_over_pi": 0.194, "J2": 0.2, "seed": "bp:AFQ", "cell": "sqrt3", "ad": "fp",
                     "complex": True, "max_steps": 2},
}

# keys whose presence depends on the numbers, not on the format: an FD check runs after a step that
# zeroed a degenerate pair (variational.Chain); not compared
OPTIONAL = {"fd_check"}


def run_case(name, workdir):
    """Run case ``name`` in ``workdir`` and return the record the code writes to OUT.json."""
    from bbh_tri import runs
    out = os.path.join(workdir, name, "out")
    runs.run_variational({**CASES[name], "out": out}, log=lambda *a, **k: None)
    with open(f"{out}.json") as f:
        return json.load(f)


def fixture_path(name):
    return os.path.join(CONTRACT_DIR, name, "out.json")


def schema(x):
    """Structure of a JSON value: dict -> {key: schema}, list -> schema of its elements merged
    (dicts: union of keys), numbers -> 'number', else the type name. Keys in OPTIONAL are dropped."""
    if isinstance(x, dict):
        return {k: schema(v) for k, v in x.items() if k not in OPTIONAL}
    if isinstance(x, list):
        merged = None
        for v in x:
            s = schema(v)
            merged = _merge(merged, s)
        return ["list", merged]
    if isinstance(x, bool):
        return "bool"
    if isinstance(x, (int, float)):
        return "number"
    return type(x).__name__


def _merge(a, b):
    if a is None:
        return b
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: _merge(a.get(k), b.get(k)) for k in sorted(set(a) | set(b))}
    if a == b:
        return a
    return ["any_of", sorted({json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True)})]
