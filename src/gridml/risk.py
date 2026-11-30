"""Observed branch and endpoint exposure on a declared trajectory coordinate."""

from bisect import bisect_left, bisect_right
from decimal import Decimal

from .domain import device_state

TRIPS = frozenset({"branch_trip", "line_trip"})


def coordinate_end(start, width, axis):
    if axis == "journal_step":
        return start + width
    return float(Decimal(str(start)) + Decimal(str(width)))


def _recorded_devices(frame):
    if frame.observed_devices is not None:
        return set(frame.observed_devices)
    buses = {
        key
        for key, row in frame.buses.items()
        if any(
            v is not None
            for v in (row.vm_pu, row.va_rad, row.p_mw, row.q_mvar, row.effective_kind)
        )
    }
    edges = {
        key
        for key, row in frame.branches.items()
        if any(
            v is not None
            for v in (
                row.from_end.p_mw,
                row.from_end.q_mvar,
                row.to_end.p_mw,
                row.to_end.q_mvar,
                row.loading_fraction,
            )
        )
    }
    return set(frame.states) | buses | edges


class BranchExposure:
    def __init__(self, sample):
        self.trajectory = sample.trajectory
        self.coverage = self.trajectory.event_coverage
        self.covered_branches = (
            frozenset(self.coverage.branches)
            if self.coverage and self.coverage.branches is not None
            else None
        )
        frames = self.trajectory.frames
        self.times = tuple(frame.time_s for frame in frames)
        self.buses = {bus.id: bus for bus in sample.case.buses}
        self.states = tuple(sample.condition.states | frame.states for frame in frames)
        self.observed = tuple(_recorded_devices(frame) for frame in frames)
        self.isolated = tuple(
            {
                key
                for key, row in frame.buses.items()
                if row.effective_kind == "Isolated"
            }
            for frame in frames
        )
        self.trips = {}
        self.interruptions = {}
        for event in self.trajectory.events:
            if event.kind in TRIPS:
                self.trips.setdefault(event.device_id, []).append(event.time_s)
            if event.kind in {"branch_close", "bus_trip"}:
                self.interruptions.setdefault(event.device_id, []).append(event.time_s)

    def observed_online(self, branch, index):
        devices = (branch, self.buses[branch.from_bus], self.buses[branch.to_bus])
        return all(
            d.id in self.observed[index]
            and d.id not in self.isolated[index]
            and device_state(d, self.states[index]).in_service
            for d in devices
        )

    def label(self, branch, start, end, *, complete_ledger):
        """Return 1 for an exposed recorded trip, 0 for full exposure, else unknown."""
        if end <= start:
            raise ValueError("risk interval must have positive span")
        first = bisect_left(self.times, start)
        if first == len(self.times) or self.times[first] != start:
            return None
        trips = self.trips.get(branch.id, ())
        next_trip = bisect_left(trips, start)
        if next_trip < len(trips) and trips[next_trip] == start:
            return None
        hit = (
            trips[next_trip]
            if next_trip < len(trips) and trips[next_trip] <= end
            else None
        )
        stop = hit if hit is not None else end
        for key in (branch.id, branch.from_bus, branch.to_bus):
            actions = self.interruptions.get(key, ())
            index = bisect_left(actions, start)
            if index < len(actions) and actions[index] <= stop:
                return None
        last = (
            bisect_left(self.times, stop)
            if hit is not None
            else bisect_right(self.times, stop)
        )
        if self.trajectory.time_axis == "journal_step":
            expected = int(stop - start) + (hit is None)
            if last - first != expected:
                return None
        if last <= first or not all(
            self.observed_online(branch, i) for i in range(first, last)
        ):
            return None
        if hit is not None:
            return 1.0
        if (
            not complete_ledger
            or self.coverage is None
            or not self.coverage.start <= start < end <= self.coverage.end
            or (
                self.covered_branches is not None
                and branch.id not in self.covered_branches
            )
            or last <= first + 1
            or self.times[last - 1] != end
        ):
            return None
        if self.trajectory.time_axis == "seconds":
            gap = self.coverage.max_observation_gap_s
            if gap is None or any(
                right > coordinate_end(left, gap, "seconds")
                for left, right in zip(
                    self.times[first : last - 1],
                    self.times[first + 1 : last],
                    strict=True,
                )
            ):
                return None
        return 0.0
