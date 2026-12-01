"""Regenerate the harness contract fixtures tests/data/contract/<case>/out.json (tests/contract_cases.py).

    uv run --extra ad python scripts/make_contract_fixtures.py [CASE ...]

Runs on the CPU at D = 2 (a few minutes). Never on the login node: use scripts/slurm/pytest.sbatch
with SELECT unset and REGEN=1, or any compute node.
"""
import json
import os
import shutil
import sys
import tempfile

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
import contract_cases as cc  # noqa: E402


def main(names):
    for name in names or list(cc.CASES):
        work = tempfile.mkdtemp(prefix=f"contract_{name}_")
        try:
            rec = cc.run_case(name, work)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        path = cc.fixture_path(name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(rec, f, indent=1)
            f.write("\n")
        v = rec.get("validation", {})
        print(f"{name}: status {rec['status']}, energies {v.get('energies')} -> {path}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
