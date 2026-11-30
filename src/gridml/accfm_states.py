"""Convert AC-CFM original-row observations and authoritative device actions."""

from math import radians

import numpy as np

from .domain import (
    BranchFlow,
    BusState,
    EventRecord,
    GridSnapshot,
    Power,
    ShuntAdmittance,
    SwitchState,
)

IDENTITY = {
    "bus": (0,),
    "gen": (0, 6, 8, 9),
    "branch": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12),
}
MATRIX_NAMES = ("bus", "gen", "branch")
BUS_KINDS = {1: "PQ", 2: "PV", 3: "Slack", 4: "Isolated"}


def row_ids(value, count):
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError("AC-CFM row keys must be integers")
    flat = array.reshape(-1)
    if not np.isfinite(flat).all() or (np.floor(flat) != flat).any():
        raise ValueError("AC-CFM row keys must be integers")
    rows = [int(i) - 1 for i in flat]
    if len(set(rows)) != len(rows) or any(i < 0 or i >= count for i in rows):
        raise ValueError("invalid or duplicate AC-CFM original row keys")
    return rows


def numeric(value):
    return float(value) if np.isfinite(value) else None


def initial_devices(case, initial):
    numbers = {int(bus.id.split(":")[-1]): bus.id for bus in case.buses}
    bus_numbers = np.asarray(initial["bus_numbers"]).reshape(-1)
    if (
        not np.issubdtype(bus_numbers.dtype, np.number)
        or not np.isfinite(bus_numbers).all()
        or (np.floor(bus_numbers) != bus_numbers).any()
    ):
        raise ValueError("AC-CFM bus numbers must be integers")
    requested = [
        *(numbers[int(bus)] for bus in bus_numbers),
        *(
            case.branches[i].id
            for i in row_ids(initial["branch_rows"], len(case.branches))
        ),
        *(
            case.generators[i].id
            for i in row_ids(initial["gen_rows"], len(case.generators))
        ),
    ]
    return tuple(sorted(set(requested)))


class Observations:
    def __init__(self, case, matrices):
        self.case = case
        self.pre = {name: matrices[f"pre_{name}"] for name in MATRIX_NAMES}
        self.devices = dict(
            zip(MATRIX_NAMES, (case.buses, case.generators, case.branches), strict=True)
        )
        self.load = {item.bus: item.id for item in case.loads}
        self.shunts = {item.bus: item for item in case.shunts}
        self.shunt = {key: item.id for key, item in self.shunts.items()}
        self.off = {device.id for device in case.devices if not device.in_service}
        self.dependents = {bus.id: set() for bus in case.buses}
        for branch in case.branches:
            for terminal in (branch.from_bus, branch.to_bus):
                self.dependents[terminal].add(branch.id)
        for equipment in (*case.loads, *case.shunts, *case.generators):
            self.dependents[equipment.bus].add(equipment.id)

    def ids(self, key, value):
        catalog = self.devices[key]
        return [catalog[i].id for i in row_ids(value, len(catalog))]

    def mark_off(self, device_id):
        self.off.add(device_id)
        self.off.update(self.dependents.get(device_id, ()))

    def actions(self, initial, row, episode, fault):
        stage, detail, seq = row["stage"], row["detail"], row["sequence"]
        action = detail.get("type", stage)
        mapped = []
        if stage == "after_initial":
            self.off.update(self.ids("branch", initial["branch_rows"]))
            self.off.update(self.ids("gen", initial["gen_rows"]))
            for bus_id in self.ids("bus", initial["bus_rows"]):
                self.mark_off(bus_id)
            for device_id in fault:
                kind = (
                    "branch_trip"
                    if device_id.startswith("branch:")
                    else "generator_trip"
                    if device_id.startswith("gen:")
                    else "bus_trip"
                )
                mapped.append((device_id, kind, True))
        elif stage == "island_deenergized":
            mapped.extend(
                (key, "bus_trip", True)
                for key in self.ids("bus", row["bus_rows"])
                if key not in self.off
            )
        elif stage in {"action", "action_applied"}:
            if action in {"OL", "INT"}:
                mapped.extend(
                    (key, "branch_trip", True)
                    for key in self.ids("branch", detail["branch_rows"])
                )
            elif action in {"OFGS", "ULGT", "XL"}:
                tripped = action != "XL"
                mapped.extend(
                    (key, "generator_trip" if tripped else "protection", tripped)
                    for key in self.ids("gen", detail["gen_rows"])
                )
            elif action in {"UFLS", "UVLS", "VC", "SH", "OPF"}:
                for key in self.ids("bus", detail["bus_rows"]):
                    if action == "SH":
                        mapped.append(
                            (
                                self.shunt.get(key, key),
                                "shunt_switch",
                                key in self.shunt and self.shunts[key].g_pu == 0,
                            )
                        )
                    elif action == "OPF":
                        mapped.append((key, "bus_trip", True))
                    else:
                        mapped.append((self.load[key], "load_shed", False))
        parameters = {
            k: float(v)
            for k, v in detail.items()
            if isinstance(v, (int, float))
            and not isinstance(v, bool)
            and np.isfinite(v)
            and not k.endswith("_rows")
        }
        parameters.update(generation=row["generation"], local_depth=row["local_depth"])
        events = []
        for index, (device_id, kind, off) in enumerate(mapped):
            if off:
                self.mark_off(device_id)
            events.append(
                EventRecord(
                    id=f"{episode}:{seq}:{index}",
                    kind=kind,
                    source_kind="controlled_intervention"
                    if action == "INT"
                    else action,
                    device_id=device_id,
                    time_s=seq,
                    source="AC-CFM",
                    parameters=parameters,
                )
            )
        return events

    def snapshot(
        self,
        seq,
        matrices,
        indexes,
        *,
        stage,
        converged=None,
        journal=None,
        update_online=True,
    ):
        matched = {}
        for name, matrix in matrices.items():
            rows = indexes[name]
            if matrix.ndim != 2 or len(rows) != len(matrix):
                raise ValueError(
                    f"AC-CFM {name} row map and numeric state differ at {seq}"
                )
            if rows:
                columns = IDENTITY[name]
                if not np.array_equal(
                    matrix[:, columns], self.pre[name][rows][:, columns]
                ):
                    raise ValueError(
                        f"AC-CFM {name} identity mismatch at journal position {seq}"
                    )
            matched[name] = tuple(
                zip((self.devices[name][i] for i in rows), matrix, strict=True)
            )

        if update_online:
            for name, column, inactive in (
                ("bus", 1, lambda value: value == 4),
                ("gen", 7, lambda value: value <= 0),
                ("branch", 10, lambda value: value <= 0),
            ):
                for device, row in matched.get(name, ()):
                    if inactive(row[column]):
                        self.mark_off(device.id)
        loads, buses, generators, branches = {}, {}, {}, {}
        net, vg, shunt_admittances = {}, {}, {}
        computed_off = set()
        for bus, row in matched.get("bus", ()):
            gs, bs = numeric(row[4]), numeric(row[5])
            if gs is None or bs is None:
                raise ValueError(
                    f"invalid AC-CFM shunt admittance at {bus.id}, journal position {seq}"
                )
            shunt = self.shunts.get(bus.id)
            if shunt:
                shunt_admittances[shunt.id] = ShuntAdmittance(
                    g_pu=gs / self.case.base_mva, b_pu=bs / self.case.base_mva
                )
                if gs == 0 and bs == 0:
                    # A temporary solve may remove susceptance before the action is committed.
                    computed_off.add(shunt.id)
            elif gs or bs:
                raise ValueError(
                    f"AC-CFM shunt missing from inventory at {bus.id}, journal position {seq}"
                )
            loads[self.load[bus.id]] = Power(
                p_mw=numeric(row[2]), q_mvar=numeric(row[3])
            )
            net[bus.id] = [numeric(-row[2]), numeric(-row[3])]
        for gen, row in matched.get("gen", ()):
            pg, qg = numeric(row[1]), numeric(row[2])
            generators[gen.id] = Power(p_mw=pg, q_mvar=qg)
            if gen.bus in net and row[7] > 0:
                if np.isfinite(row[5]) and row[5] > 0:
                    vg.setdefault(gen.bus, set()).add(float(row[5]))
                net[gen.bus] = [
                    a + b if a is not None and b is not None else None
                    for a, b in zip(net[gen.bus], (pg, qg), strict=True)
                ]
        for bus, row in matched.get("bus", ()):
            vm = numeric(row[7])
            p, q = net[bus.id]
            buses[bus.id] = BusState(
                vm_pu=vm if vm is not None and vm > 0 else None,
                va_rad=radians(row[8]) if np.isfinite(row[8]) else None,
                p_mw=p,
                q_mvar=q,
                effective_kind=BUS_KINDS[int(row[1])],
            )
        for branch, row in matched.get("branch", ()):
            if len(row) < 17:
                continue
            sf, qf, st, qt = (numeric(value) for value in row[13:17])
            rate = float(row[5])
            loading = (
                max(abs(complex(sf, qf)), abs(complex(st, qt))) / rate
                if rate > 0 and all(v is not None for v in (sf, qf, st, qt))
                else None
            )
            branches[branch.id] = BranchFlow(
                from_end=Power(p_mw=sf, q_mvar=qf),
                to_end=Power(p_mw=st, q_mvar=qt),
                loading_fraction=loading,
            )
        observed = {device.id for items in matched.values() for device, _ in items}
        observed.update(loads)
        observed.update(self.shunt[bid] for bid in buses if bid in self.shunt)
        return GridSnapshot(
            time_s=seq,
            source="simulation",
            converged=converged,
            stage=stage,
            generation=journal["generation"] if journal else None,
            local_depth=journal["local_depth"] if journal else None,
            graph_parent=journal["graph_parent"] if journal else None,
            states={
                key: SwitchState(in_service=False)
                for key in sorted(self.off | computed_off)
            },
            observed_devices=tuple(sorted(observed)),
            buses=buses,
            branches=branches,
            generators=generators,
            loads=loads,
            shunt_admittances=shunt_admittances,
            generator_voltage_setpoints={
                d.id: float(row[5])
                for d, row in matched.get("gen", ())
                if row[7] > 0 and np.isfinite(row[5]) and row[5] > 0
            },
            voltage_setpoints={
                bus: next(iter(values))
                for bus, values in vg.items()
                if len(values) == 1
            },
        )
