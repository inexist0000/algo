"""Online elevator simulation. Run python elevator.py --help for CLI options."""

import argparse
import heapq
import importlib.util
import json
import math
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from inspect import Parameter, signature
from pathlib import Path

from collective import assign_calls, dispatch as dispatch_collective
from branch_and_bound_e1 import (
    FleetStopSearch,
    brute_force,
    brute_force2,
    brute_force3,
    brute_force4,
    brute_force4_settings,
    direct_trip_times,
)
from branch_and_bound_collective_assignment import brute_force4_1
from branch_and_bound_collective_assignment import make_fleet_search as make_collective_search
from branch_and_bound_route_cost_assignment import brute_force4_2
from branch_and_bound_route_cost_assignment import make_fleet_search as make_route_cost_search


@dataclass(frozen=True)
class Request:
    id: int
    time: int
    source: int
    destination: int

    @property
    def direction(self):
        return 1 if self.destination > self.source else -1


@dataclass(frozen=True)
class Elevator:
    floor: int = 1
    door_open: bool = False
    passengers: tuple[Request, ...] = ()


@dataclass(frozen=True)
class Action:
    command: str
    boarding_direction: int = 0  # 0 allows boarding in either direction.
    pickup_ids: tuple[int, ...] | None = None  # None uses automatic boarding.


@dataclass
class Result:
    elapsed: list[int | float]
    commands: list[list[str]]
    events: list[dict] = field(default_factory=list)
    optimal: bool | None = None
    search_complete: bool | None = None
    decision_time_s: float | None = None


def total_wait(result):
    return sum(result.elapsed)


def minmax(result):
    return max(result.elapsed, default=0)


def rms(result):
    return math.sqrt(sum(t * t for t in result.elapsed) / max(1, len(result.elapsed)))


def collective(elevator, waiting, capacity, previous, *, now=0, requests=()):
    """Serve calls ahead, reverse at the end of a sweep, and close after each stop."""
    if elevator.door_open:
        return Action("c")
    floor = elevator.floor
    onboard = elevator.passengers
    destinations = [p.destination for p in onboard]
    directions = (previous, -previous) if previous else (1, -1)
    if onboard:
        directions = (onboard[0].direction,)

    for direction in directions:
        continues = any((target - floor) * direction > 0 for target in destinations)
        room_after_dropoff = sum(target != floor for target in destinations) < capacity
        ahead = room_after_dropoff and any(
            (p.source - floor) * direction > 0 for p in waiting
        )
        here = [p for p in waiting if p.source == floor] if room_after_dropoff else []
        if any(p.direction == direction for p in here):
            return Action("o", direction)
        if floor in destinations:
            boarding_direction = direction if continues or ahead or not here else -direction
            return Action("o", boarding_direction)
        if continues or ahead:
            return Action("u" if direction == 1 else "d")
    return None


class ClassicCollective:
    """Assign released hall calls across cars by estimated pickup time."""

    def __call__(self, elevator, waiting, capacity, previous, *, now=0, requests=()):
        return collective(elevator, waiting, capacity, previous, now=now, requests=requests)

    @staticmethod
    def decide(**state):
        return dispatch_collective(collective, defer_boarding=True, **state)


classic = ClassicCollective()
# Keep the previous public Python entry points working.
Collective2 = ClassicCollective
collective2 = classic


def boarding_passengers(waiting, floor, direction, seats):
    return tuple(p for p in waiting if p.source == floor
                 and direction in (0, p.direction))[:seats]


def nearest_stop_action(elevator, waiting):
    if elevator.door_open:
        return Action("c")
    floor = elevator.floor
    if elevator.passengers:
        target = min(elevator.passengers, key=lambda p: abs(p.destination - floor)).destination
        if target == floor:
            return Action("o")
    elif waiting:
        target = min(waiting, key=lambda p: abs(p.source - floor)).source
        if target == floor:
            return Action("o")
    else:
        return None
    return Action("u" if target > floor else "d")


class Search:
    """Compare next actions by simulating one elevator."""

    def __init__(self, *, offline=False):
        self.offline = offline

    rollout_action = staticmethod(nearest_stop_action)

    def __call__(self, elevator, waiting, capacity, previous, *, now, requests,
                 floors, door_time, travel_time, evaluation="total_wait"):
        baseline = self.rollout_action(elevator, waiting)
        future = tuple(sorted(
            (p for p in requests if p.time > now), key=lambda p: p.time
        )) if self.offline else ()
        if elevator.door_open or (baseline is None and not future):
            return baseline

        floor = elevator.floor
        if baseline is None and future[0].source != floor:
            baseline = Action("u" if future[0].source > floor else "d")
        candidates = [baseline]
        if future:
            candidates.append(None)
        if floor > 1:
            candidates.append(Action("d"))
        if floor < floors:
            candidates.append(Action("u"))
        remaining = sum(p.destination != floor for p in elevator.passengers)
        if remaining < len(elevator.passengers):
            candidates.append(Action("o"))
        at_open = waiting + tuple(p for p in future if p.time <= now + door_time)
        for direction in (0, 1, -1):
            if boarding_passengers(at_open, floor, direction, capacity - remaining):
                candidates.append(Action("o", direction))

        def score(first_action):
            car, queue, action, time = elevator, waiting, first_action, now
            elapsed = []
            releases = deque(future)
            while action is not None or releases:
                if action is None:
                    time = releases[0].time
                    while releases and releases[0].time <= time:
                        queue += (releases.popleft(),)
                    action = self.rollout_action(car, queue)
                    continue
                floor = car.floor
                passengers = car.passengers
                if action.command in ("u", "d"):
                    floor += 1 if action.command == "u" else -1
                    time += travel_time
                else:
                    time += door_time
                while releases and releases[0].time <= time:
                    queue += (releases.popleft(),)
                if action.command == "o":
                    elapsed.extend(time - p.time for p in passengers if p.destination == floor)
                    passengers = tuple(p for p in passengers if p.destination != floor)
                    boarded = boarding_passengers(
                        queue, floor, action.boarding_direction, capacity - len(passengers)
                    )
                    if boarded:
                        boarded_ids = {p.id for p in boarded}
                        queue = tuple(p for p in queue if p.id not in boarded_ids)
                        passengers += boarded
                car = Elevator(floor, action.command == "o", passengers)
                action = self.rollout_action(car, queue)
                if action is None and releases:
                    target = releases[0].source
                    if target != floor:
                        action = Action("u" if target > floor else "d")
            if evaluation == "minmax":
                return max(elapsed, default=0)
            if evaluation == "rms":
                return sum(t * t for t in elapsed)
            return sum(elapsed)

        return min(dict.fromkeys(candidates), key=score)


search = Search()
search_offline = Search(offline=True)


class BruteForce5:
    """Enumerate stop sequences for released requests and execute the first action."""

    def __init__(self, depth=3):
        if type(depth) is not int or depth < 0:
            raise ValueError("search_depth must be a nonnegative integer.")
        self.depth = depth

    def decide(self, *, now, capacity, door_time, travel_time, **state):
        def select(elevator, waiting, capacity, previous):
            if elevator.door_open:
                return Action("c")
            if not elevator.passengers and not waiting:
                return None

            best_score = math.inf
            best_action = None

            def visit(floor, ready, onboard, queue, cost, depth, first_action):
                nonlocal best_score, best_action
                lower = direct_trip_times(ready, floor, onboard, queue, door_time, travel_time)
                bound = cost + sum(t * t for t in lower)
                if bound >= best_score:
                    return
                if depth == 0 or not lower:
                    best_score, best_action = bound, first_action
                    return

                stops = {p.destination for p in onboard}
                if len(onboard) < capacity:
                    stops.update(p.source for p in queue)
                for target in sorted(stops, key=lambda f: (abs(f - floor), f)):
                    opened = ready + abs(target - floor) * travel_time + door_time
                    remaining = tuple(p for p in onboard if p.destination != target)
                    drop_cost = sum((opened - p.time) ** 2 for p in onboard if p.destination == target)
                    tried = set()
                    for direction in (0, 1, -1):
                        boarded = boarding_passengers(queue, target, direction, capacity - len(remaining))
                        if (not drop_cost and not boarded) or boarded in tried:
                            continue
                        tried.add(boarded)
                        boarded_set = set(boarded)
                        next_queue = tuple(p for p in queue if p not in boarded_set)
                        action = first_action
                        if action is None:
                            action = (Action("o", direction) if target == floor
                                      else Action("u" if target > floor else "d"))
                        visit(target, opened + door_time, remaining + boarded, next_queue,
                              cost + drop_cost, depth - 1, action)

            # Depth zero scores the next stop without expanding any later stops.
            visit(elevator.floor, now, elevator.passengers, tuple(waiting), 0,
                  max(1, self.depth), None)
            return best_action

        return dispatch_collective(collective, now=now, capacity=capacity, door_time=door_time,
                                   travel_time=travel_time, ready_action=select, **state)


brute_force5 = BruteForce5()


def simulate(config, algorithm, *, evaluation=None,
             on_improvement=None, should_stop=None, decide=None, max_simulation_time=None,
             _decision_clock=None):
    """Run a policy with keyword arguments now and requests.

    requests is the full immutable schedule in input order, including future calls.
    waiting contains released, unboarded requests available to this elevator.
    None parks a closed elevator until the next event. Actions already in
    progress run to completion. Search ranks candidates using evaluation.
    An optional group decision callback receives only current state and released
    requests, and returns actions keyed by one-based elevator ID. Its next_elevators
    field projects the completion of each car's action already in progress.
    Policy computation is instantaneous on the simulation clock by default.
    """
    if algorithm in (brute_force4, brute_force4_1, brute_force4_2):
        evaluation = "rms"
    elif evaluation is None:
        evaluation = "rms" if isinstance(algorithm, BruteForce5) else "total_wait"
    floors = config["floors"]
    count = config.get("elevators", 1)
    capacity = config.get("capacity", 4)
    door_time = config.get("door_time", 1)
    travel_time = config.get("travel_time_per_floor", 1)
    if any(type(v) is not int or v < 1 for v in
           (floors, count, capacity, door_time, travel_time)):
        raise ValueError("Building parameters must be positive integers.")

    requests = []
    for index, row in enumerate(config["requests"], 1):
        if len(row) != 3 or any(type(v) is not int for v in row):
            raise ValueError(f"Request {index} must have three integers.")
        requested_at, source, destination = row
        if requested_at < 0 or not (1 <= source <= floors and 1 <= destination <= floors):
            raise ValueError(f"Request {index} has an invalid time or floor.")
        if source == destination:
            raise ValueError(f"Request {index} must travel to a different floor.")
        requests.append(Request(index, requested_at, source, destination))

    requests = tuple(requests)
    fleet_search = None
    if algorithm in (brute_force4_1, brute_force4_2) and count > 1:
        if decide is not None or _decision_clock is not None:
            raise ValueError("Fleet stop search uses its own offline dispatcher.")
        make_search = make_route_cost_search if algorithm is brute_force4_2 else make_collective_search
        fleet_search = make_search(config, requests, should_stop)
        decide = fleet_search.decide
    elif algorithm in (brute_force, brute_force2, brute_force3, brute_force4, brute_force4_1, brute_force4_2):
        if _decision_clock is not None:
            raise ValueError("Decision timing requires an online group policy.")
        if count != 1:
            raise ValueError(f"{algorithm.__name__} requires exactly one elevator.")
        return algorithm(config, requests, floors, capacity, door_time, travel_time, evaluation,
                           on_improvement=on_improvement, should_stop=should_stop)
    future = deque(sorted(requests, key=lambda p: p.time))
    waiting = {}
    elevators = [Elevator() for _ in range(count)]
    directions = [0] * count
    busy = {}
    group_decide = decide
    if group_decide is None and isinstance(algorithm, ClassicCollective):
        group_decide = algorithm.decide
    if group_decide is None and isinstance(algorithm, BruteForce5):
        depth = config.get("search_depth", algorithm.depth)
        group_decide = BruteForce5(depth).decide
    if _decision_clock is not None and group_decide is None:
        raise ValueError("Decision timing requires an online group policy.")
    project_busy = False
    if group_decide is not None:
        try:
            parameters = signature(group_decide).parameters
        except (TypeError, ValueError):
            parameters = {}
        project_busy = "next_elevators" in parameters or any(
            parameter.kind == Parameter.VAR_KEYWORD for parameter in parameters.values()
        )
    policy_options = {}
    if isinstance(algorithm, Search):
        if evaluation not in EVALUATORS:
            raise ValueError(f"Unknown search evaluation: {evaluation}")
        policy_options = dict(floors=floors, door_time=door_time,
                              travel_time=travel_time, evaluation=evaluation)
    completions = []
    elapsed = {}
    result = Result([], [[] for _ in range(count)])
    now = 0

    def projected_elevator(index):
        elevator = elevators[index]
        if index not in busy:
            return elevator
        _, action = busy[index]
        if action.command in ("u", "d"):
            floor = elevator.floor + (1 if action.command == "u" else -1)
            return Elevator(floor, False, elevator.passengers)
        if action.command == "o":
            passengers = tuple(p for p in elevator.passengers if p.destination != elevator.floor)
            passengers += tuple(waiting[pid] for pid in (action.pickup_ids or ()))
            return Elevator(elevator.floor, True, passengers)
        return Elevator(elevator.floor, False, elevator.passengers)

    def decision_state(project):
        state = dict(
            now=now, elevators=tuple(elevators),
            ready=tuple(i + 1 for i in range(count) if i not in busy),
            busy_until=tuple(busy[i][0] if i in busy else None for i in range(count)),
            directions=tuple(directions),
            waiting=tuple(p for p in waiting.values() if p.id not in reserved),
            capacity=capacity, floors=floors, door_time=door_time, travel_time=travel_time,
        )
        if project:
            state["next_elevators"] = tuple(projected_elevator(i) for i in range(count))
        return state

    def choose_group(state):
        actions = group_decide(**state)
        if not isinstance(actions, dict) or not actions.keys() <= set(state["ready"]):
            raise ValueError("Policy must return a dict keyed by ready elevator IDs.")
        return actions

    def decision_pending():
        return _decision_clock is not None and _decision_clock.next_event is not None

    reserved = set()
    while (len(elapsed) < len(requests) or busy or any(e.door_open for e in elevators)
           or decision_pending()):
        if max_simulation_time is not None and now > max_simulation_time:
            raise ValueError("Simulation exceeded its time limit with unfinished actions.")
        if _decision_clock is not None and (
            (future and future[0].time == now) or (completions and completions[0][0] == now)
        ):
            _decision_clock.invalidate()
        while future and future[0].time == now:
            request = future.popleft()
            waiting[request.id] = request
            result.events.append(dict(time=now, event="request", passenger=request.id,
                                      floor=request.source))

        while completions and completions[0][0] == now:
            _, index, action = heapq.heappop(completions)
            del busy[index]
            elevator = elevators[index]
            floor = elevator.floor
            onboard = list(elevator.passengers)
            command = action.command
            if command in ("u", "d"):
                directions[index] = 1 if command == "u" else -1
                floor += directions[index]
            if command == "o":
                for passenger in elevator.passengers:
                    if passenger.destination == floor:
                        onboard.remove(passenger)
                        elapsed[passenger.id] = now - passenger.time
                        result.events.append(dict(time=now, event="dropoff",
                                                  elevator=index + 1, floor=floor,
                                                  passenger=passenger.id))
                if action.pickup_ids is None:
                    boarded = boarding_passengers(
                        (p for p in waiting.values() if p.id not in reserved),
                        floor, action.boarding_direction, capacity - len(onboard)
                    )
                else:
                    boarded = tuple(waiting[pid] for pid in action.pickup_ids)
                    reserved.difference_update(action.pickup_ids)
                for passenger in boarded:
                    onboard.append(waiting.pop(passenger.id))
                    result.events.append(dict(time=now, event="pickup",
                                              elevator=index + 1, floor=floor,
                                              passenger=passenger.id))
            elevators[index] = Elevator(floor, command == "o", tuple(onboard))

        active = len(elapsed) < len(requests)
        group_actions = None
        if decision_pending() and _decision_clock.next_event == now:
            group_actions = _decision_clock.finish(now, active, decision_state, result.events)

        if (group_decide is not None and active and len(busy) < count
                and not decision_pending() and group_actions is None):
            if _decision_clock is None:
                group_actions = choose_group(decision_state(project_busy))
            elif waiting or any(e.passengers or e.door_open for e in elevators):
                _decision_clock.start(choose_group, decision_state(project_busy), result.events)
            else:
                group_actions = {}

        for index, elevator in enumerate(elevators):
            if index in busy or decision_pending():
                continue
            if group_actions is not None:
                action = group_actions.get(index + 1)
            elif active:
                action = algorithm(elevator, tuple(waiting.values()), capacity, directions[index],
                                   now=now, requests=requests, **policy_options)
            else:
                action = Action("c") if elevator.door_open else None
            if action is None:
                if elevator.door_open:
                    raise ValueError("Close the doors before parking.")
                continue
            if not isinstance(action, Action):
                raise ValueError("Policy actions must be elevator.Action objects or None.")
            command = action.command
            if action.pickup_ids is not None:
                ids = action.pickup_ids
                seats = capacity - sum(p.destination != elevator.floor for p in elevator.passengers)
                if (command != "o" or not isinstance(ids, tuple)
                        or any(type(pid) is not int for pid in ids)
                        or len(set(ids)) != len(ids) or len(ids) > seats
                        or any(pid not in waiting or pid in reserved
                               or waiting[pid].source != elevator.floor
                               or action.boarding_direction not in (0, waiting[pid].direction)
                               for pid in ids)):
                    raise ValueError(f"Elevator {index + 1}: invalid pickup IDs at {now}.")
                reserved.update(ids)
            if command in ("u", "d"):
                target = elevator.floor + (1 if command == "u" else -1)
                if elevator.door_open or not 1 <= target <= floors:
                    raise ValueError(f"Elevator {index + 1}: invalid move at {now}.")
                duration = travel_time
            elif (command == "o" and not elevator.door_open) or (
                command == "c" and elevator.door_open
            ):
                duration = door_time
            elif command == "w" and not elevator.door_open:
                duration = 1
            else:
                raise ValueError(f"Elevator {index + 1}: invalid action at {now}.")
            if command != "w":
                result.commands[index].append(command)
                result.events.append(dict(time=now, event="action_start",
                                          elevator=index + 1, floor=elevator.floor,
                                          command=command, ends_at=now + duration))
            heapq.heappush(completions, (now + duration, index, action))
            busy[index] = (now + duration, action)

        next_times = ([future[0].time] if future else []) + (
            [completions[0][0]] if completions else []
        )
        if decision_pending():
            next_times.append(_decision_clock.next_event)
        if not next_times:
            if active:
                raise ValueError("The algorithm parked with unfinished requests.")
            break
        now = min(next_times)

    result.elapsed = [elapsed[p.id] for p in requests]
    if fleet_search is not None:
        result.optimal = False
        result.search_complete = fleet_search.search_complete
    return result


ALGORITHMS = {
    "collective": collective,
    "classic": classic,
    "collective2": classic,
    "search": search,
    "search_offline": search_offline,
    "brute_force": brute_force,
    "brute_force2": brute_force2,
    "brute_force3": brute_force3,
    "brute_force4": brute_force4,
    "brute_force4_1": brute_force4_1,
    "brute_force4_2": brute_force4_2,
    "brute_force5": brute_force5,
}
EVALUATORS = {"total_wait": total_wait, "minmax": minmax, "rms": rms}


def solve(config, evaluation, algorithm):
    """Return the chosen objective value. Both arguments can be names or callables."""
    evaluate = EVALUATORS[evaluation] if isinstance(evaluation, str) else evaluation
    schedule = ALGORITHMS[algorithm] if isinstance(algorithm, str) else algorithm
    if schedule in (brute_force4, brute_force4_1, brute_force4_2):
        evaluate = rms
    objective = next((name for name, fn in EVALUATORS.items() if fn is evaluate), "total_wait")
    return evaluate(simulate(config, schedule, evaluation=objective))


def result_payload(result, algorithm, evaluation, *, trace=False):
    """Return the JSON fields shared by the CLI and simulator replays."""
    output = {
        "algorithm": algorithm,
        "evaluation": evaluation,
        "value": EVALUATORS[evaluation](result),
        "commands": [" ".join(commands) for commands in result.commands],
        "request_to_dropoff": result.elapsed,
    }
    if result.decision_time_s is not None:
        output["decision_time_s"] = round(result.decision_time_s, 6)
    if trace:
        output["events"] = result.events
    if result.optimal is not None:
        output["optimal"] = result.optimal
    if result.search_complete is not None:
        output["search_complete"] = result.search_complete
    return output


def load_policy_file(path):
    """Load an explicitly selected local Python policy, including sibling imports."""
    path = Path(path).resolve()
    if path.suffix.lower() != ".py" or not path.is_file():
        raise ValueError(f"Policy must be an existing .py file: {path}")
    existing = sys.modules.get(path.stem)
    origin = getattr(existing, "__file__", None)
    if origin is not None and Path(origin).resolve() == path:
        return existing
    name = f"_elevator_policy_{path.stem}_{hash(path):x}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    except Exception as error:
        sys.modules.pop(name, None)
        raise ValueError(f"{path}: {error}") from error
    finally:
        sys.path.pop(0)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--algorithm", default="collective", metavar="NAME_OR_PY",
                        help="Built-in algorithm name or Python file exposing decide(**state). "
                             f"Built-ins: {', '.join(ALGORITHMS)}.")
    parser.add_argument("--step-seconds", type=float, metavar="SECONDS",
                        help="Per-step budget for a Python policy exposing benchmark_decide.")
    parser.add_argument("--evaluation", choices=EVALUATORS, help="Defaults to RMS for brute_force4, brute_force4_1, brute_force4_2, and brute_force5.")
    parser.add_argument("--trace", action="store_true", help="Include the timed event log.")
    parser.add_argument("--time-limit", type=float, metavar="SECONDS",
                        help="Stop brute-force search after this many seconds.")
    parser.add_argument("--search-depth", type=int, help="Stops to explore. For brute_force5, 0 scores only the next stop.")
    parser.add_argument("--lookahead-seconds", type=int,
                        help="Future request window for brute_force4, brute_force4_1, and brute_force4_2.")
    args = parser.parse_args()
    algorithm = ALGORITHMS.get(args.algorithm)
    module = None
    if algorithm is None:
        try:
            module = load_policy_file(args.algorithm)
        except ValueError as error:
            parser.error(str(error))
        algorithm = getattr(module, "offline_algorithm", None)
    label = Path(args.algorithm).stem if module is not None else args.algorithm
    factory = getattr(module, "benchmark_decide", None)
    decide = getattr(module, "decide", None)
    if module is not None and algorithm is None and not (callable(factory) or callable(decide)):
        parser.error("Policy file must expose decide(**state), benchmark_decide, or offline_algorithm.")
    if algorithm is not None and not callable(algorithm) and not callable(getattr(algorithm, "decide", None)):
        parser.error("offline_algorithm must be callable.")
    if args.step_seconds is not None and (not callable(factory)
            or not math.isfinite(args.step_seconds) or args.step_seconds <= 0):
        parser.error("--step-seconds requires a policy factory and a positive finite value.")
    stop_search = (brute_force4, brute_force4_1, brute_force4_2)
    if args.search_depth is not None and algorithm not in (*stop_search, brute_force5) and not callable(factory):
        parser.error("--search-depth requires a stop search algorithm or a policy factory.")
    if args.lookahead_seconds is not None and algorithm not in stop_search:
        parser.error("--lookahead-seconds requires brute_force4, brute_force4_1, or brute_force4_2.")
    if algorithm in (*stop_search, brute_force5) and args.evaluation not in (None, "rms"):
        parser.error(f"{label} uses RMS evaluation.")
    bounded_search = algorithm in (brute_force, brute_force2, brute_force3, *stop_search)
    bounded_search = bounded_search or (module is not None and algorithm is not None)
    limit = args.time_limit
    if limit is not None and (
        not bounded_search or not math.isfinite(limit) or limit <= 0
    ):
        parser.error("--time-limit must be positive and finite, and requires an offline search.")
    try:
        config = json.loads(args.input.read_text(encoding="utf-8-sig"))
        if args.search_depth is not None:
            config["search_depth"] = args.search_depth
        if args.lookahead_seconds is not None:
            config["lookahead_seconds"] = args.lookahead_seconds
        default_evaluation = "rms" if algorithm in (*stop_search, brute_force5) else "total_wait"
        if algorithm is None and callable(factory):
            seconds = args.step_seconds if args.step_seconds is not None else math.inf
            decide, default_evaluation = factory(config, seconds)
            if not callable(decide) or default_evaluation not in EVALUATORS:
                raise ValueError("benchmark_decide must return (decide, evaluation name).")
            if args.evaluation not in (None, default_evaluation):
                raise ValueError(f"{label} uses {default_evaluation} evaluation.")
        args.evaluation = args.evaluation or default_evaluation
        if bounded_search:
            interrupted = False
            deadline = time.monotonic() + limit if limit is not None else math.inf

            def request_stop(signum, frame):
                nonlocal interrupted
                interrupted = True

            def should_stop():
                return interrupted or time.monotonic() >= deadline

            def report(value):
                print(f"Best so far: {value} s", file=sys.stderr, flush=True)

            previous_handler = signal.signal(signal.SIGINT, request_stop)
            try:
                result = simulate(config, algorithm, evaluation=args.evaluation,
                                  on_improvement=report, should_stop=should_stop)
            finally:
                signal.signal(signal.SIGINT, previous_handler)
        else:
            result = simulate(config, algorithm, evaluation=args.evaluation, decide=decide)
        output = result_payload(result, label, args.evaluation, trace=args.trace)
        if result.optimal is not None:
            destination = args.input.with_name(
                f"{args.input.stem}_{label}_{args.evaluation}.json"
            )
            saved_output = dict(output, events=result.events)
            destination.write_text(json.dumps(saved_output, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {destination}", file=sys.stderr)
        print(json.dumps(output, indent=2))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    # Policies importing elevator.Action must use the same class as this CLI.
    sys.modules["elevator"] = sys.modules[__name__]
    main()
