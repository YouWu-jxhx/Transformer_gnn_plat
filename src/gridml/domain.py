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
    angle_min_rad: float | None = None
    angle_max_rad: float | None = None

    @model_validator(mode="after")
    def check_branch(self) -> Self:
        if self.from_bus == self.to_bus or (self.r_pu == 0 and self.x_pu == 0):
            raise ValueError("a branch needs distinct terminals and nonzero impedance")
        if (
            self.angle_min_rad is not None
            and self.angle_max_rad is not None
            and self.angle_min_rad > self.angle_max_rad
        ):
            raise ValueError("branch angle limits are reversed")
        return self


class Generator(Device):
    bus: NonEmptyStr
    pmin_mw: float | None = None
    pmax_mw: float | None = None
    qmin_mvar: float | None = None
    qmax_mvar: float | None = None
    renewable: bool = False
    vm_set_pu: float | None = Field(default=None, gt=0)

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
    generator_voltage_setpoints: dict[str, float] = Field(default_factory=dict)
    environment: dict[str, float] = Field(default_factory=dict)


class BusState(Power):
    vm_pu: float | None = Field(default=None, gt=0)
    va_rad: float | None = None
    effective_kind: Literal["PQ", "PV", "Slack", "Isolated"] | None = None


class BranchFlow(Record):
    from_end: Power
    to_end: Power
    loading_fraction: float | None = Field(default=None, ge=0)


class ShuntAdmittance(Record):
    g_pu: float
    b_pu: float


class GridSnapshot(Record):
    time_s: float
    source: Literal["simulation", "reference", "ground_truth", "prediction"]
    converged: bool | None = None
    states: dict[str, SwitchState] = Field(default_factory=dict)
    buses: dict[str, BusState] = Field(default_factory=dict)
    branches: dict[str, BranchFlow] = Field(default_factory=dict)
    generators: dict[str, Power] = Field(default_factory=dict)
    loads: dict[str, Power] = Field(default_factory=dict)
    shunt_admittances: dict[str, ShuntAdmittance] = Field(default_factory=dict)
    static_shunts: tuple[NonEmptyStr, ...] = ()
    stage: str | None = None
    generation: int | None = Field(default=None, ge=0)
    local_depth: int | None = Field(default=None, ge=0)
    graph_parent: str | None = None
    observed_devices: tuple[str, ...] | None = None
    voltage_setpoints: dict[str, float] = Field(default_factory=dict)
    generator_voltage_setpoints: dict[str, float] = Field(default_factory=dict)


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
    terminal_audit: dict[str, JsonValue] | None = None
    quality_flags: tuple[str, ...] = ()


class EventLedgerCoverage(Record):
    """Observed interval and device scope of a complete trip and reclosure ledger."""

    start: float
    end: float
    max_observation_gap_s: float | None = Field(default=None, gt=0)
    branches: tuple[NonEmptyStr, ...] | None = None

    @model_validator(mode="after")
    def check_scope(self) -> Self:
        if self.start >= self.end:
            raise ValueError("event ledger interval must have positive span")
        if self.branches is not None and len(self.branches) != len(set(self.branches)):
            raise ValueError("duplicate branch in event ledger scope")
        return self


class Trajectory(Record):
    id: NonEmptyStr
    frames: tuple[GridSnapshot, ...] = Field(min_length=1)
    events: tuple[EventRecord, ...] = ()
    results: dict[str, float] = Field(default_factory=dict)
    time_axis: Literal["seconds", "journal_step"] = "seconds"
    terminal: GridSnapshot | None = None
    event_coverage: EventLedgerCoverage | None = None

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
        if self.event_coverage:
            coverage = self.event_coverage
            if not times[0] <= coverage.start < coverage.end <= times[-1]:
                raise ValueError("event ledger coverage lies outside the trajectory")
            if self.time_axis == "journal_step" and (
                coverage.start != int(coverage.start)
                or coverage.end != int(coverage.end)
                or coverage.max_observation_gap_s is not None
            ):
                raise ValueError("journal event coverage uses whole steps")
        return self


class LabelProtocol(Record):
    source: NonEmptyStr
    protocol: NonEmptyStr
    denominator: int | None = Field(default=None, gt=0, strict=True)
    denominator_scope: Literal["uniform", "per_branch"] | None = None
    distribution: str | None = None
    consequence: str | None = None
    fault_context: Literal["pre_contingency", "post_contingency"] | None = None
    time_axis: Literal["seconds", "journal_step"] | None = None
    window: float | None = Field(default=None, gt=0)
    terminal_rule: Literal["cascade_absorption"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def check_window(self) -> Self:
        if self.denominator_scope == "uniform" and self.denominator is None:
            raise ValueError("uniform exposure needs a positive denominator")
        if self.terminal_rule:
            if self.time_axis != "journal_step" or self.window is not None:
                raise ValueError(
                    "cascade absorption requires a journal axis without a fixed window"
                )
        elif (self.time_axis is None) != (self.window is None):
            raise ValueError("label window and time axis must be provided together")
        if (
            self.time_axis == "journal_step"
            and self.window is not None
            and not self.window.is_integer()
        ):
            raise ValueError("precomputed journal-step window must be integral")
        return self


class ExposureEstimate(Record):
    failures: int = Field(ge=0)
    trials: int = Field(gt=0, strict=True)
    lower: float = Field(ge=0, le=1)
    upper: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def check_estimate(self):
        if (
            self.failures > self.trials
            or not self.lower <= self.failures / self.trials <= self.upper
        ):
            raise ValueError("invalid exposure estimate")
        return self


class CriticalityEvidence(Record):
    baseline_id: NonEmptyStr
    intervention_id: NonEmptyStr
    baseline_outcome: float
    intervention_outcome: float
    intervention_source: NonEmptyStr
    intervention_offset: float = Field(ge=0)
    initial_disturbance: tuple[str, ...]
    condition_fingerprint: NonEmptyStr
    pre_history_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    outage_confirmed_at: float | None = Field(default=None, ge=0)


class CriticalityContext(Record):
    frame: GridSnapshot
    axis: Literal["seconds", "journal_step"]
    intervention_offset: float = Field(ge=0)
    initial_devices: tuple[NonEmptyStr, ...]


class PowerFlowProvenance(Record):
    sample_id: NonEmptyStr
    episode_id: NonEmptyStr
    condition_id: NonEmptyStr
    input_coordinate: float
    result_coordinate: float | None = None
    converged: Literal[True] | None = None
    axis: Literal["seconds", "journal_step"]
    stage: NonEmptyStr
    generation: int | None = None
    local_depth: int | None = None
    graph_parent: str | None = None
    input_fingerprint: NonEmptyStr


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
    exposure_estimates: dict[str, ExposureEstimate] = Field(default_factory=dict)
    criticality_pairs: dict[str, CriticalityEvidence] = Field(default_factory=dict)
    criticality_context: CriticalityContext | None = None
    power_flow_input: float | None = None
    power_flow_origin: PowerFlowProvenance | None = None

    @model_validator(mode="after")
    def check_references(self) -> Self:
        branches = {branch.id for branch in self.case.branches}
        for key, row in self.exposure_estimates.items():
            if (
                key not in branches
                or self.labels.get("susceptibility", {}).get(key)
                != row.failures / row.trials
            ):
                raise ValueError(
                    f"exposure estimate does not match susceptibility label for {key}"
                )
        for key, row in self.criticality_pairs.items():
            if (
                key not in branches
                or self.labels.get("criticality", {}).get(key)
                != row.intervention_outcome - row.baseline_outcome
            ):
                raise ValueError(
                    f"pair evidence does not match criticality label for {key}"
                )
        buses = {item.id for item in self.case.buses}
        branches = {item.id for item in self.case.branches}
        generators = {item.id for item in self.case.generators}
        loads = {item.id for item in self.case.loads}
        shunts = {item.id for item in self.case.shunts}
        devices = {item.id for item in self.case.devices}
        references = [
            (self.condition.buses, buses),
            (self.condition.states, devices),
            (self.condition.load, loads),
            (self.condition.dispatch, generators),
            (self.condition.generator_voltage_setpoints, generators),
            ((m.device_id for m in self.measurements.records), devices),
        ]
        frames = (self.snapshot,) if self.snapshot else ()
        if self.criticality_context:
            context = self.criticality_context
            frames += (context.frame,)
            references.append((context.initial_devices, devices))
            if any(
                row.intervention_offset != context.intervention_offset
                or row.initial_disturbance != context.initial_devices
                for row in self.criticality_pairs.values()
            ):
                raise ValueError(
                    "criticality context disagrees with the intervention evidence"
                )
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
            cover = self.trajectory.event_coverage
            if cover and cover.branches is not None:
                references.append((cover.branches, branches))
        for frame in frames:
            references.extend(
                [
                    (frame.buses, buses),
                    (frame.branches, branches),
                    (frame.generators, generators),
                    (frame.loads, loads),
                    (frame.shunt_admittances, shunts),
                    (frame.static_shunts, shunts),
                    (frame.voltage_setpoints, buses),
                    (frame.generator_voltage_setpoints, generators),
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
