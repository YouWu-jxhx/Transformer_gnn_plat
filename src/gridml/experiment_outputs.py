"""Entity-aligned prediction export, AC reports and reference probe workflow."""

import math
from dataclasses import asdict

from .domain import BranchFlow, BusState, GridSnapshot, Power, device_state
from .operating import resolve_operating
from .physics import Solver, solver_report, validate_ac


def _physics(sample, predictions):
    point, flows = {}, {}
    invalid = 0
    reference = (
        sample.snapshot
        if sample.snapshot and sample.snapshot.converged is True
        else None
    )
    generation = {}
    if "generation" in predictions:
        for key, vector in predictions["generation"].items():
            if not any(v is not None for v in vector):
                continue
            if any(v is not None and not math.isfinite(v) for v in vector):
                invalid += 1
                continue
            p, q = (v * sample.case.base_mva if v is not None else None for v in vector)
            generation[key] = Power(p_mw=p, q_mvar=q)
    operating = resolve_operating(sample.case, sample.condition)
    buses_with_load = {
        d.bus
        for d in sample.case.loads
        if device_state(d, sample.condition.states).in_service
    }
    generators_by_bus = {}
    for device in sample.case.generators:
        if device_state(device, sample.condition.states).in_service:
            generators_by_bus.setdefault(device.bus, []).append(device.id)
    for bus in sample.case.buses:
        vm, va = predictions["voltage"][bus.id]
        known = reference.buses.get(bus.id) if reference else None
        if vm is None or va is None:
            continue
        if not all(math.isfinite(val) for val in (vm, va)) or vm <= 0:
            invalid += 1
            continue
        requested = None
        if "generation" in predictions:
            demand = operating.demand[bus.id]
            devices = generators_by_bus.get(bus.id, ())

            def net(attribute):
                gd = [getattr(generation.get(d, Power()), attribute) for d in devices]
                load = getattr(demand, attribute) if bus.id in buses_with_load else 0.0
                return (
                    sum(gd) - load
                    if load is not None and all(v is not None for v in gd)
                    else None
                )

            schedule = operating.buses[bus.id]
            requested = (
                Power(p_mw=schedule.p_mw, q_mvar=schedule.q_mvar)
                if not devices and bus.id not in buses_with_load
                else Power(p_mw=net("p_mw"), q_mvar=net("q_mvar"))
            )
        point[bus.id] = BusState(
            vm_pu=vm,
            va_rad=va,
            p_mw=requested.p_mw if requested else known.p_mw if known else None,
            q_mvar=requested.q_mvar if requested else known.q_mvar if known else None,
            effective_kind=known.effective_kind
            if known and requested is None
            else None,
        )
    for branch in sample.case.branches:
        pf, qf, pt, qt = [
            value * sample.case.base_mva if value is not None else None
            for value in predictions["flow"][branch.id]
        ]
        loading = predictions["loading"][branch.id][0]
        if any(v is not None and not math.isfinite(v) for v in (pf, qf, pt, qt)):
            invalid += 1
            pf = qf = pt = qt = None
        if loading is not None and (not math.isfinite(loading) or loading < 0):
            invalid += 1
            loading = None
        flows[branch.id] = BranchFlow(
            from_end=Power(p_mw=pf, q_mvar=qf),
            to_end=Power(p_mw=pt, q_mvar=qt),
            loading_fraction=loading,
        )
    prediction = GridSnapshot(
        time_s=sample.condition.time_s,
        source="prediction",
        buses=point,
        branches=flows,
        generators=generation,
    )
    report = [
        asdict(item) for item in validate_ac(sample.case, sample.condition, prediction)
    ]
    report.insert(
        0,
        {
            "name": "prediction_value_domain",
            "maximum_error": 1 if invalid else 0,
            "threshold": 0,
            "passed": not invalid,
            "count": len(point) + len(flows) + invalid,
            "reason": f"{invalid} out-of-domain value(s)" if invalid else None,
        },
    )
    return prediction, report


def physics_summary(records):
    limits = {
        "voltage_limits_pu",
        "thermal_excess_mva",
        "generator_limits_mw_mvar",
        "branch_angle_limits_rad",
    }
    equations = {
        "prediction_value_domain",
        "island_reference_count",
        "reference_angle_rad",
        "voltage_setpoint_pu",
        "active_injection_mw",
        "reactive_injection_mvar",
        "specified_active_injection_mw",
        "specified_reactive_injection_mvar",
        "fixed_generator_dispatch_mw_mvar",
        "terminal_flow_mw_mvar",
        "loading_fraction",
    }
    groups = {
        "combined": equations | limits,
        "equation_consistency": equations,
        "operating_limits": limits,
    }
    tallies = {
        name: {"passed": 0, "failed": 0, "unassessed": 0, "inapplicable": 0}
        for name in groups
    }
    counts = {}
    for record in records:
        checks = {entry["name"]: entry for entry in record["prediction"]}
        for group, required in groups.items():
            applicable = {
                key
                for key in required
                if checks.get(key, {}).get("applicable") is not False
            }
            errors = {key for key, row in checks.items() if row["passed"] is False}
            if (errors & applicable) or (
                group != "operating_limits"
                and errors & {"ac_inputs", "snapshot_convergence"}
            ):
                outcome = "failed"
            elif not applicable:
                outcome = "inapplicable"
            elif all(checks.get(key, {}).get("passed") is True for key in applicable):
                outcome = "passed"
            else:
                outcome = "unassessed"
            tallies[group][outcome] += 1
        for key, entry in checks.items():
            counter = counts.setdefault(
                key, {"passes": 0, "fails": 0, "unassessed": 0, "inapplicable": 0}
            )
            state = entry["passed"]
            outcome = (
                "passes"
                if state is True
                else "fails"
                if state is False
                else (
                    "inapplicable" if entry.get("applicable") is False else "unassessed"
                )
            )
            counter[outcome] += 1
    for results in tallies.values():
        assessed = results["passed"] + results["failed"]
        results.update(
            assessed=assessed,
            feasible_fraction=results["passed"] / assessed if assessed else None,
        )
    return {
        "samples": len(records),
        **tallies["combined"],
        "by_check": counts,
        "equation_consistency": tallies["equation_consistency"],
        "operating_limits": tallies["operating_limits"],
    }


def export_outputs(
    engine,
    test,
    task,
    samples,
    config,
    *,
    solver: Solver | None = None,
    labels_only=False,
):
    rows, physics = [], []
    event_index = {}
    if config.task == "cascade":
        for key, sample in samples.items():
            by_device = {}
            for event in sample.trajectory.events if sample.trajectory else ():
                if event.kind in {"branch_trip", "line_trip"}:
                    by_device.setdefault(event.device_id, []).append(
                        (event.time_s, event.id)
                    )
            event_index[key] = by_device
    if labels_only and config.task != "cascade":
        raise ValueError("label-only export is reserved for cascade training baselines")
    batches = (
        (
            ({key: row.values for key, row in batch.targets.items()}, batch)
            for batch in test(0)
        )
        if labels_only
        else engine.predict(test(0))
    )
    for outputs, batch in batches:
        per_sample = {order.sample_id: {} for order in batch.order}
        for field, values in outputs.items():
            spec = task.fields[field]
            offset = 0
            if not labels_only:
                values = task.probability(field, values)
            truth = batch.targets[field]
            for order in batch.order:
                ids = (
                    order.node_ids
                    if spec.level == "node"
                    else order.edge_ids
                    if spec.level == "edge"
                    else order.generator_ids
                    if spec.level == "generator"
                    else (order.sample_id,)
                )
                per_sample[order.sample_id][field] = {}
                sample = samples[order.sample_id]
                devices = (
                    {
                        d.id: d
                        for d in (
                            sample.case.buses
                            if spec.level == "node"
                            else sample.case.generators
                            if spec.level == "generator"
                            else sample.case.branches
                        )
                    }
                    if config.task == "power_flow"
                    else {}
                )
                for entity_id in ids:
                    vector = []
                    device = devices.get(entity_id)
                    eligible = (
                        device is not None
                        and device_state(device, sample.condition.states).in_service
                    )
                    if eligible and field == "loading":
                        eligible = device.rate_mva is not None
                    for i, label in enumerate(spec.channels):
                        valid = bool(truth.mask[offset, i])
                        value = (
                            float(values[offset, i])
                            if not labels_only and (valid or eligible)
                            else None
                        )
                        vector.append(value)
                        coord = order.output_times[i] if order.output_times else None
                        event_metadata = {}
                        if config.task == "cascade":
                            previous = (
                                order.input_times[-1]
                                if i == 0
                                else order.output_times[i - 1]
                            )
                            event_coordinates = {
                                event: point
                                for point, event in event_index[order.sample_id].get(
                                    entity_id, ()
                                )
                                if previous is not None
                                and coord is not None
                                and previous < point <= coord
                            }
                            if (
                                valid
                                and truth.values[offset, i] == 1
                                and event_coordinates
                            ):
                                first = min(
                                    event_coordinates,
                                    key=lambda key: (event_coordinates[key], key),
                                )
                                event_coordinates = {first: event_coordinates[first]}
                            else:
                                event_coordinates = {}
                            event_metadata = {
                                "target_start": previous,
                                "event_ids": list(event_coordinates),
                                "event_coordinates": event_coordinates,
                                "network_case": sample.case.id,
                                "operating_condition": sample.groups.get(
                                    "operating_condition", sample.condition.id
                                ),
                                "initial_fault": sample.initial_fault.id
                                if sample.initial_fault
                                else sample.groups.get("initial_fault"),
                            }
                        rows.append(
                            {
                                **(
                                    {"pf_case": sample.power_flow_origin.model_dump()}
                                    if sample.power_flow_origin
                                    else {}
                                ),
                                **event_metadata,
                                "sample_id": order.sample_id,
                                "entity_level": spec.level,
                                "entity_id": entity_id,
                                "field": field,
                                "channel": label,
                                "time_s": coord
                                if order.time_axis == "seconds"
                                else None,
                                **(
                                    {
                                        "episode_id": order.episode_id,
                                        "window_id": order.window_id,
                                        "window_start": order.window_start,
                                        "input_start": order.input_times[0],
                                        "input_end": order.input_times[-1],
                                        "time_axis": order.time_axis,
                                    }
                                    if order.window_id is not None
                                    else {}
                                ),
                                **(
                                    {"journal_step": int(coord)}
                                    if coord is not None
                                    and order.time_axis == "journal_step"
                                    else {}
                                ),
                                "valid": valid,
                                "prediction": value,
                                "target": float(truth.values[offset, i])
                                if valid
                                else None,
                            }
                        )
                    per_sample[order.sample_id][field][entity_id] = vector
                    offset += 1
            if offset != len(values):
                raise ValueError("prediction row count does not match entity order")
        if config.task == "power_flow":
            for sample_id, predicted in per_sample.items():
                sample = samples[sample_id]
                snapshot, checks = _physics(sample, predicted)
                reference = (
                    sample.snapshot
                    if sample.snapshot and sample.snapshot.converged is True
                    else None
                )
                solver_checks, solver_rows = (
                    solver_report(sample.case, sample.condition, snapshot, solver)
                    if solver
                    else (None, None)
                )
                physics.append(
                    {
                        "sample_id": sample_id,
                        "prediction": checks,
                        "injection_basis": "predicted_generation_and_input_demand"
                        if "generation" in predicted
                        else "held_out_reference"
                        if reference
                        else "operating_schedule",
                        "reference": [
                            asdict(x)
                            for x in validate_ac(
                                sample.case, sample.condition, reference
                            )
                        ]
                        if reference
                        else [],
                        "independent_solver": [asdict(x) for x in solver_checks]
                        if solver_checks is not None
                        else None,
                        "independent_solver_errors": solver_rows,
                    }
                )
    return rows, physics
