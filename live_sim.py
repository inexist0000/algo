"""Compare two online elevator policy files with measured decision delays."""

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

from elevator import (
    Action, Elevator, boarding_passengers, collective, direct_trip_times,
    dispatch_collective, minmax, result_payload, simulate, total_wait,
)


def compare_delayed_actions(proposal, *, now, elevators, ready, busy_until, directions,
                            waiting, capacity, door_time, travel_time, next_elevators):
    """Compare a delayed first action with collective continuation from the live state."""
    current = dispatch_collective(
        collective, now=now, elevators=elevators, ready=ready, busy_until=busy_until,
        directions=directions, waiting=waiting, capacity=capacity, door_time=door_time,
        travel_time=travel_time, next_elevators=next_elevators,
    )
    available = {p.id: p for p in waiting}
    candidate = current.copy()
    claimed = set()
    for car_id, action in proposal.items():
        if car_id not in current or action is None:
            continue
        if action.command == "o":
            elevator = elevators[car_id - 1]
            pickup_ids = action.pickup_ids
            if pickup_ids is None:
                remaining = sum(p.destination != elevator.floor for p in elevator.passengers)
                pickup_ids = tuple(p.id for p in boarding_passengers(
                    waiting, elevator.floor, action.boarding_direction, capacity - remaining
                ))
            pickup_ids = tuple(pid for pid in pickup_ids if pid in available and pid not in claimed)
            if not pickup_ids and not any(p.destination == elevator.floor for p in elevator.passengers):
                continue
            action = Action("o", action.boarding_direction, pickup_ids)
            claimed.update(pickup_ids)
        candidate[car_id] = action
    for car_id, action in current.items():
        if candidate[car_id] is not action or action is None or action.pickup_ids is None:
            continue
        ids = tuple(pid for pid in action.pickup_ids if pid not in claimed)
        if ids != action.pickup_ids:
            elevator = elevators[car_id - 1]
            has_dropoff = any(p.destination == elevator.floor for p in elevator.passengers)
            candidate[car_id] = Action("o", action.boarding_direction, ids) if ids or has_dropoff else None

    def score(actions):
        costs = []
        remaining = available.copy()
        positions = []
        for index, elevator in enumerate(elevators):
            end = busy_until[index]
            if end is not None:
                elevator = next_elevators[index]
            else:
                end = now
                action = actions.get(index + 1)
                if action is not None and action.command in ("u", "d"):
                    step = 1 if action.command == "u" else -1
                    elevator = Elevator(elevator.floor + step, False, elevator.passengers)
                    end += travel_time
                elif action is not None and action.command == "o":
                    end += door_time
                    costs.extend((end - p.time) ** 2 for p in elevator.passengers
                                 if p.destination == elevator.floor)
                    onboard = tuple(p for p in elevator.passengers if p.destination != elevator.floor)
                    onboard += tuple(remaining.pop(pid) for pid in action.pickup_ids or ())
                    elevator = Elevator(elevator.floor, True, onboard)
                elif action is not None and action.command == "c":
                    end += door_time
                    elevator = Elevator(elevator.floor, False, elevator.passengers)
                elif action is not None and action.command == "w":
                    end += 1
            if elevator.door_open:
                end += door_time
            positions.append((elevator.floor, end))
            costs.extend(t * t for t in direct_trip_times(
                end, elevator.floor, elevator.passengers, (), door_time, travel_time
            ))
        for p in remaining.values():
            pickup = min(end + abs(p.source - floor) * travel_time for floor, end in positions)
            elapsed = pickup + 3 * door_time + abs(p.destination - p.source) * travel_time - p.time
            costs.append(elapsed * elapsed)
        return math.sqrt(sum(costs) / max(1, len(costs)))

    continued = score(current)
    changed = score(candidate)
    return (candidate if changed < continued else current), continued, changed



class DecisionClock:
    """Schedule policy results as events while the elevator simulator advances."""

    def __init__(self):
        self.next_event = None
        self.total_s = 0.0
        self.revision = 0
        self.pending = None

    def invalidate(self):
        self.revision += 1

    def _schedule(self, started, now, proposal, actions, comparison, events):
        runtime_us = max(1, (time.perf_counter_ns() - started + 999) // 1000)
        runtime = runtime_us / 1_000_000
        self.next_event = round(now + runtime, 6)
        self.total_s += runtime
        self.pending = self.revision, proposal, actions, comparison
        event = dict(time=now, event="decision_start", ends_at=self.next_event, duration_s=runtime)
        if comparison is not None:
            event["phase"] = "comparison"
        events.append(event)

    def start(self, decide, state, events):
        started = time.perf_counter_ns()
        actions = decide(state)
        self._schedule(started, state["now"], actions, actions, None, events)

    def finish(self, now, active, snapshot_state, events):
        revision, proposal, actions, comparison = self.pending
        self.next_event = self.pending = None
        event = dict(time=now, event="decision_finish")
        events.append(event)
        if not active:
            event["status"] = "finished"
            return None
        if revision != self.revision:
            event["status"] = "recheck"
            state = snapshot_state(True)
            del state["floors"]
            started = time.perf_counter_ns()
            actions, continued, changed = compare_delayed_actions(proposal, **state)
            self._schedule(started, now, proposal, actions, (continued, changed), events)
            return None
        event["status"] = "applied"
        if comparison is not None:
            continued, changed = comparison
            event.update(status="rerouted" if changed < continued else "continued",
                         continuation_rms=continued, proposal_rms=changed)
        return actions


def simulate_live(config, decide, *, max_simulation_time=None):
    clock = DecisionClock()
    result = simulate(config, None, decide=decide, max_simulation_time=max_simulation_time,
                      _decision_clock=clock)
    result.decision_time_s = clock.total_s
    return result


def run_policy(path, config, *, index, trace):
    path = path.resolve()
    spec = importlib.util.spec_from_file_location(f"_live_policy_{index}", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Expected a Python policy file: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
        build_policy = getattr(module, "build_policy", None)
        if build_policy is not None:
            settings = {key: value for key, value in config.items() if key != "requests"}
            decide = build_policy(settings)
        else:
            decide = getattr(module, "decide", None)
        if not callable(decide):
            raise ValueError(f"{path.name} must expose decide(**state).")
        result = simulate_live(config, decide)
    finally:
        sys.path.pop(0)
        sys.modules.pop(spec.name, None)
    report = result_payload(result, path.stem, "rms", trace=trace)
    report.update(policy_file=str(path), mean_s=total_wait(result) / max(1, len(result.elapsed)),
                  max_s=minmax(result))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy1", type=Path, help="First Python file exposing decide(**state).")
    parser.add_argument("policy2", type=Path, help="Second Python file exposing decide(**state).")
    parser.add_argument("requests", type=Path, help="Request JSON shared by both runs.")
    parser.add_argument("--trace", action="store_true", help="Include actions and decision timing events.")
    args = parser.parse_args()
    try:
        config = json.loads(args.requests.read_text(encoding="utf-8-sig"))
        first = run_policy(args.policy1, config, index=1, trace=args.trace)
        second = run_policy(args.policy2, config, index=2, trace=args.trace)
    except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
        parser.error(str(error))
    print(json.dumps(dict(policies=[first, second], rms_delta_s=second["value"] - first["value"]),
                     indent=2))


if __name__ == "__main__":
    main()
