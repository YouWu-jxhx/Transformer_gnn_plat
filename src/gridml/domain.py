"""Canonical positive-sequence AC data. Field suffixes identify physical units."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

NonEmptyStr = Annotated[str, Field(min_length=1)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Origin(Record):
    source: NonEmptyStr
    raw_id: NonEmptyStr
    checksum: str | None = None


class Device(Record):
    id: NonEmptyStr
    origin: Origin | None = None
    in_service: bool = True


class Bus(Device):
    kind: Literal["PQ", "PV", "Slack", "Isolated"]
    base_kv: float = Field(gt=0)
    vmin_pu: float = Field(default=0.9, gt=0)
    vmax_pu: float = Field(default=1.1, gt=0)
    reference_rad: float = 0.0

    @model_validator(mode="after")
    def check_limits(self) -> Self:
        if self.vmin_pu > self.vmax_pu:
            raise ValueError("bus voltage limits are reversed")
        return self


class Branch(Device):
    from_bus: NonEmptyStr
    to_bus: NonEmptyStr
    r_pu: float = Field(ge=0)
    x_pu: float
    b_pu: float = 0.0
    rate_mva: float | None = Field(default=None, gt=0)
    tap: float = Field(default=1.0, gt=0)
    shift_rad: float = 0.0
    kind: Literal["line", "transformer"] = "line"

    @model_validator(mode="after")
    def check_branch(self) -> Self:
        if self.from_bus == self.to_bus or (self.r_pu == 0 and self.x_pu == 0):
            raise ValueError("a branch needs distinct terminals and nonzero impedance")
        return self


class Generator(Device):
    bus: NonEmptyStr
    pmin_mw: float | None = None
    pmax_mw: float | None = None
    qmin_mvar: float | None = None
    qmax_mvar: float | None = None
    renewable: bool = False

    @model_validator(mode="after")
    def check_limits(self) -> Self:
        for low, high in (
            (self.pmin_mw, self.pmax_mw),
            (self.qmin_mvar, self.qmax_mvar),
        ):
            if low is not None and high is not None and low > high:
                raise ValueError("generator limits are reversed")
        return self


class Load(Device):
    bus: NonEmptyStr
    p_mw: float | None = None
    q_mvar: float | None = None


class Shunt(Device):
    bus: NonEmptyStr
    g_pu: float = 0.0
    b_pu: float = 0.0


class GridCase(Record):
    id: NonEmptyStr
    base_mva: float = Field(gt=0)
    frequency_hz: float = Field(gt=0)
    buses: tuple[Bus, ...] = Field(min_length=1)
    branches: tuple[Branch, ...] = ()
    generators: tuple[Generator, ...] = ()
    loads: tuple[Load, ...] = ()
    shunts: tuple[Shunt, ...] = ()

    @property
    def devices(self) -> tuple[Device, ...]:
        return self.buses + self.branches + self.generators + self.loads + self.shunts

    @model_validator(mode="after")
    def validate_topology(self) -> Self:
        ids = [device.id for device in self.devices]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate device ID")
        buses = {bus.id for bus in self.buses}
        for branch in self.branches:
            if not {branch.from_bus, branch.to_bus} <= buses:
                raise ValueError(f"unknown terminal on {branch.id}")
        for device in self.generators + self.loads + self.shunts:
            if device.bus not in buses:
                raise ValueError(f"unknown bus on {device.id}")
        return self


class SwitchState(Record):
    present: bool = True
    in_service: bool = True

    @model_validator(mode="after")
    def check(self) -> Self:
        if not self.present and self.in_service:
            raise ValueError("an absent device cannot be in service")
        return self


class Power(Record):
    p_mw: float | None = None
    q_mvar: float | None = None


class BusInput(Record):
    p_mw: float | None = None
    q_mvar: float | None = None
    vm_set_pu: float | None = Field(default=None, gt=0)
    va_set_rad: float | None = None


class OperatingCondition(Record):
    id: NonEmptyStr
    time_s: float
    buses: dict[str, BusInput] = Field(default_factory=dict)
    load: dict[str, Power] = Field(default_factory=dict)
    dispatch: dict[str, Power] = Field(default_factory=dict)
    states: dict[str, SwitchState] = Field(default_factory=dict)
    environment: dict[str, float] = Field(default_factory=dict)


class BusState(Power):
    vm_pu: float | None = Field(default=None, gt=0)
    va_rad: float | None = None
    effective_kind: Literal["PQ", "PV", "Slack", "Isolated"] | None = None


class BranchFlow(Record):
    from_end: Power
    to_end: Power
    loading_fraction: float | None = Field(default=None, ge=0)


class GridSnapshot(Record):
    time_s: float
    source: Literal["simulation", "reference", "ground_truth", "prediction"]
    converged: bool | None = None
    states: dict[str, SwitchState] = Field(default_factory=dict)
    buses: dict[str, BusState] = Field(default_factory=dict)
    branches: dict[str, BranchFlow] = Field(default_factory=dict)
    generators: dict[str, Power] = Field(default_factory=dict)
    loads: dict[str, Power] = Field(default_factory=dict)
    stage: str | None = None
    generation: int | None = Field(default=None, ge=0)
    local_depth: int | None = Field(default=None, ge=0)
    graph_parent: str | None = None
    observed_devices: tuple[str, ...] | None = None
    voltage_setpoints: dict[str, float] = Field(default_factory=dict)


class Measurement(Record):
    device_id: NonEmptyStr
    variable: NonEmptyStr
    unit: NonEmptyStr
    time_s: float
    source: NonEmptyStr
    value: float | None = None
    quality: Literal["valid", "unobserved", "invalid"] = "valid"
    uncertainty: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_observed(self) -> Self:
        if self.quality == "valid" and self.value is None:
            raise ValueError("a valid measurement requires a value")
        if self.quality == "unobserved" and self.value is not None:
            raise ValueError("an unobserved measurement cannot have a value")
        return self


class MeasurementSet(Record):
    records: tuple[Measurement, ...] = ()


class EventRecord(Record):
    id: NonEmptyStr
    kind: NonEmptyStr
    device_id: NonEmptyStr
    time_s: float
    source: NonEmptyStr
    parameters: dict[str, float] = Field(default_factory=dict)
    source_kind: str | None = None


class InitialFault(Record):
    id: NonEmptyStr
    device_ids: tuple[str, ...]


class SimulationProvenance(Record):
    simulator: NonEmptyStr
    schema_version: int
    observation_version: int | None = None
    scenario_id: str
    seed: int
    case_sha256: str
    plan_sha256: str | None = None
    status: str
    load_scale: float = Field(gt=0)
    states_recorded: bool
    terminal_available: bool
    configuration: dict[str, JsonValue] = Field(default_factory=dict)
    summary: dict[str, JsonValue] = Field(default_factory=dict)
    quality_flags: tuple[str, ...] = ()


class Trajectory(Record):
    id: NonEmptyStr
    frames: tuple[GridSnapshot, ...] = Field(min_length=1)
    events: tuple[EventRecord, ...] = ()
    results: dict[str, float] = Field(default_factory=dict)
    time_axis: Literal["seconds", "journal_step"] = "seconds"
    terminal: GridSnapshot | None = None

    @model_validator(mode="after")
    def check_order(self) -> Self:
        times = [frame.time_s for frame in self.frames]
        if any(first >= second for first, second in zip(times, times[1:])):
            raise ValueError("snapshot times must be strictly increasing")
        if self.time_axis == "journal_step" and any(
            point < 0 or point != int(point)
            for point in (
                *times,
                *(event.time_s for event in self.events),
                *((self.terminal.time_s,) if self.terminal else ()),
            )
        ):
            raise ValueError("journal positions must be nonnegative integers")
        sorted_events = sorted(self.events, key=lambda event: event.time_s)
        if list(self.events) != sorted_events or len(
            {e.id for e in self.events}
        ) != len(self.events):
            raise ValueError("events must be ordered and have unique IDs")
        if any(not times[0] <= event.time_s <= times[-1] for event in self.events):
            raise ValueError("event outside its trajectory")
        return self


class LabelProtocol(Record):
    source: NonEmptyStr
    protocol: NonEmptyStr
    denominator: int | None = Field(default=None, gt=0)
    distribution: str | None = None
    consequence: str | None = None
    time_axis: Literal["seconds", "journal_step"] | None = None
    window: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def check_window(self) -> Self:
        if (self.time_axis is None) != (self.window is None):
            raise ValueError("label window and time axis must be provided together")
        if self.time_axis == "journal_step" and not self.window.is_integer():
            raise ValueError("precomputed journal-step window must be integral")
        return self


class Sample(Record):
    id: NonEmptyStr
    case: GridCase
    condition: OperatingCondition
    origin: Origin
    snapshot: GridSnapshot | None = None
    measurements: MeasurementSet = Field(default_factory=MeasurementSet)
    trajectory: Trajectory | None = None
    initial_fault: InitialFault | None = None
    simulation: SimulationProvenance | None = None
    groups: dict[str, str] = Field(default_factory=dict)
    labels: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    label_protocols: dict[str, LabelProtocol] = Field(default_factory=dict)
    power_flow_input: float | None = None

    @model_validator(mode="after")
    def check_references(self) -> Self:
        buses = {item.id for item in self.case.buses}
        branches = {item.id for item in self.case.branches}
        generators = {item.id for item in self.case.generators}
        loads = {item.id for item in self.case.loads}
        devices = {item.id for item in self.case.devices}
        references = [
            (self.condition.buses, buses),
            (self.condition.states, devices),
            (self.condition.load, loads),
            (self.condition.dispatch, generators),
            ((m.device_id for m in self.measurements.records), devices),
        ]
        frames = (self.snapshot,) if self.snapshot else ()
        if self.initial_fault:
            fault_ids = self.initial_fault.device_ids
            if len(fault_ids) != len(set(fault_ids)):
                raise ValueError("duplicate initial fault device")
            references.append((fault_ids, devices))
        if self.trajectory:
            if self.trajectory.terminal:
                frames += (self.trajectory.terminal,)
            frames += self.trajectory.frames
            references.append(((e.device_id for e in self.trajectory.events), devices))
        for frame in frames:
            references.extend(
                [
                    (frame.buses, buses),
                    (frame.branches, branches),
                    (frame.generators, generators),
                    (frame.loads, loads),
                    (frame.voltage_setpoints, buses),
                    (frame.states, devices),
                    (frame.observed_devices or (), devices),
                ]
            )
        for used, allowed in references:
            unexpected = set(used) - allowed
            if unexpected:
                raise ValueError(f"unknown device IDs: {sorted(unexpected)}")
        return self


def device_state(device: Device, states: dict[str, SwitchState]) -> SwitchState:
    return states.get(device.id, SwitchState(in_service=device.in_service))
