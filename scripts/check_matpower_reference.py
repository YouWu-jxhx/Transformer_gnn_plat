"""Cross-check independent analytic two-bus fixtures with MATPOWER runpf."""

import argparse
import math
import subprocess
from dataclasses import asdict
from pathlib import Path
from random import Random

from scipy.io import loadmat, savemat

from gridml.data import write_json
from gridml.domain import BranchFlow, BusState, GridSnapshot, Power
from gridml.fixtures import two_bus
from gridml.physics import SolverTolerances, solver_report


def _quoted(path):
    return path.resolve().as_posix().replace("'", "''")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matlab", type=Path, required=True)
    parser.add_argument("--matpower", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    samples = [two_bus(i, Random(100 + i)) for i in range(8)]
    conditions = [s.condition.buses["load:40"] for s in samples]
    savemat(out / "inputs.mat", {"demand": [[-c.p_mw, -c.q_mvar] for c in conditions]})
    script = out / "gridml_matpower.m"
    script.write_text(
        f"""
    addpath(genpath('{_quoted(args.matpower)}'));
    raw = load('{_quoted(out / "inputs.mat")}');
    mpopt = mpoption('verbose', 0, 'out.all', 0, 'pf.tol', 1e-11);
    results = zeros(size(raw.demand, 1), 7);
    for i = 1:size(raw.demand, 1)
        mpc.version = '2';
        mpc.baseMVA = 100;
        mpc.bus = [10 3 0 0 0 0 1 1 0 115 1 1.1 .9;
                   40 1 raw.demand(i,1) raw.demand(i,2) 0 0 1 1 0 115 1 1.1 .9];
        mpc.gen = [10 0 0 100 -100 1 100 1 100 -100 zeros(1,11)];
        mpc.branch = [10 40 0 .2 0 100 100 100 0 0 1 -360 360];
        r = runpf(mpc, mpopt);
        results(i,:) = [r.success r.bus(2,8:9) r.branch(1,14:17)];
    end
    solver_version = mpver;
    save('{_quoted(out / "results.mat")}', 'results', 'solver_version', '-v7');
    """,
        encoding="utf-8",
    )
    with (out / "matlab.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [str(args.matlab), "-wait", "-batch", f"run('{_quoted(script)}')"],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=240,
        )
    raw = loadmat(out / "results.mat", simplify_cells=True)

    class MatpowerResult:
        def __init__(self, row):
            self.row = row

        def solve(self, case, condition):
            success, vm, va, pf, qf, pt, qt = self.row
            return GridSnapshot(
                time_s=condition.time_s,
                source="reference",
                converged=bool(success),
                buses={
                    case.buses[0].id: BusState(vm_pu=1, va_rad=0),
                    case.buses[1].id: BusState(vm_pu=vm, va_rad=math.radians(va)),
                },
                branches={
                    case.branches[0].id: BranchFlow(
                        from_end=Power(p_mw=pf, q_mvar=qf),
                        to_end=Power(p_mw=pt, q_mvar=qt),
                    )
                },
            )

    rows = []
    for sample, row in zip(samples, raw["results"], strict=True):
        checks, errors = solver_report(
            sample.case,
            sample.condition,
            sample.snapshot,
            MatpowerResult(row),
            tolerances=SolverTolerances(
                vm_pu=1e-8, va_rad=1e-8, p_mw=1e-6, q_mvar=1e-6
            ),
        )
        rows.append(
            {
                "sample_id": sample.id,
                "checks": [asdict(c) for c in checks],
                "errors": errors,
            }
        )
    write_json(
        out / "comparison.json", {"solver": raw["solver_version"], "samples": rows}
    )
    if not all(c["passed"] for r in rows for c in r["checks"]):
        raise SystemExit("one or more independent solver comparisons failed")
    print(out / "comparison.json")


if __name__ == "__main__":
    main()
