import cmath
from random import Random

import pytest

from gridml.domain import Branch, Bus, GridCase, Shunt
from gridml.fixtures import two_bus
from gridml.physics import ac_quantities, compare_solver, validate_ac


def test_reference_and_faulty_voltage():
    sample = two_bus(1, Random(7))
    checks = validate_ac(sample.case, sample.condition, sample.snapshot)
    assessed = [check for check in checks if check.applicable]
    assert all(check.passed is True for check in assessed)
    assert max(check.maximum_error for check in assessed) < 1e-10
    bad = sample.snapshot.buses["load:40"].model_copy(update={"vm_pu": 0.8})
    altered = sample.snapshot.model_copy(
        update={"buses": {**sample.snapshot.buses, "load:40": bad}}
    )
    checks = {
        check.name: check
        for check in validate_ac(sample.case, sample.condition, altered)
    }
    assert not checks["voltage_limits_pu"].passed
    assert not checks["reactive_injection_mvar"].passed

    class AnalyticSolver:
        def solve(self, case, condition):
            assert case == sample.case and condition == sample.condition
            return sample.snapshot

    assert all(
        check.passed
        for check in compare_solver(
            sample.case, sample.condition, sample.snapshot, AnalyticSolver()
        )
    )
    comparison = {
        check.name: check
        for check in compare_solver(
            sample.case, sample.condition, altered, AnalyticSolver()
        )
    }
    assert not comparison["solver_voltage_pu"].passed
    missing = sample.snapshot.model_copy(update={"branches": {}})
    assert not compare_solver(sample.case, sample.condition, missing, AnalyticSolver())[
        0
    ].passed


def test_shifted_tap_and_shunt():
    buses = (Bus(id="a", kind="Slack", base_kv=110), Bus(id="b", kind="PQ", base_kv=55))
    branch = Branch(
        id="t",
        from_bus="a",
        to_bus="b",
        r_pu=0.01,
        x_pu=0.1,
        kind="transformer",
        tap=1.06,
        shift_rad=0.12,
    )
    case = GridCase(
        id="tap",
        frequency_hz=50,
        base_mva=100,
        buses=buses,
        branches=(branch,),
        shunts=(Shunt(id="s", bus="b", g_pu=0.03, b_pu=0.04),),
    )
    result = ac_quantities(case, {"a": 1.06 * cmath.exp(0.12j), "b": 1.0 + 0j})
    assert result.terminal_mva["t"] == pytest.approx((0j, 0j), abs=1e-12)
    assert result.injection_mva["b"] == pytest.approx(3 - 4j, abs=1e-12)
