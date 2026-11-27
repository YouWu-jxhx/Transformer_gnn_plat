"""Export a six-bus, two-island reference directly from MATPOWER 8.1."""

import argparse
import subprocess
from pathlib import Path

from scipy.io import loadmat

from gridml.data import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matlab", type=Path, required=True)
    parser.add_argument("--matpower", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def quoted(path):
        return path.resolve().as_posix().replace("'", "''")

    out = args.output
    driver = out / "reference.m"
    driver.write_text(
        f"""
    addpath(genpath('{quoted(args.matpower)}'));
    mpc.version = '2';
    mpc.baseMVA = 100;
    mpc.bus = [
        10 3 0 0 0 0 1 1.02 0 115 1 1.10 .90;
        20 2 15 8 0 0 1 1.01 0 115 1 1.10 .90;
        30 1 40 14 1 3 1 1 0 115 1 1.10 1.04;
        40 3 0 0 0 0 1 1 7 69 1 1.10 .90;
        50 1 12 5 0 0 1 1 7 69 1 1.10 .90;
        60 4 0 0 0 0 1 1 0 69 1 1.10 .90
    ];
    mpc.gen = [
        10 30 0 100 -100 1.02 100 1 100 -50 zeros(1,11);
        20 20 0 0 0 1.01 100 1 100 0 zeros(1,11);
        20 10 0 50 -50 1.01 100 0 50 0 zeros(1,11);
        40 15 0 100 -100 1 100 1 100 0 zeros(1,11)
    ];
    mpc.branch = [
        10 20 .015 .11 .02 12 15 20 1.03 6 1 -360 360;
        10 20 .025 .20 .04 40 50 60 0 0 1 -360 360;
        20 30 .02 .09 .03 60 70 80 0 0 1 -360 360;
        10 30 .03 .20 .01 30 40 50 0 0 0 -360 360;
        40 50 .04 .12 .01 0 0 0 0 0 1 -360 360;
        50 60 .02 .10 .02 30 40 50 0 0 0 -360 360
    ];
    solved = runpf(mpc, mpoption('verbose',0,'out.all',0,'pf.tol',1e-11,'pf.enforce_q_lims',0));
    assert(solved.success);
    solver_version = mpver;
    save('{quoted(out / "reference.mat")}', 'mpc','solved','solver_version','-v7');
    """,
        encoding="utf-8",
    )
    with (out / "matlab.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [str(args.matlab), "-wait", "-batch", f"run('{quoted(driver)}')"],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=240,
        )
    data = loadmat(out / "reference.mat", simplify_cells=True)

    def subset(case):
        result = {"version": str(case["version"]), "baseMVA": float(case["baseMVA"])}
        result.update(
            {field: case[field].tolist() for field in ("bus", "gen", "branch")}
        )
        if "success" in case:
            result["success"] = int(case["success"])
        return result

    output = out / "matpower-network.json"
    write_json(
        output,
        {
            "solver": str(data["solver_version"]),
            "input": subset(data["mpc"]),
            "solution": subset(data["solved"]),
        },
    )
    print(output)


if __name__ == "__main__":
    main()
