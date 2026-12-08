"""Online elevator simulation. Run python elevator.py --help for CLI options."""

import argparse
import heapq
import json
import math
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path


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
    boarding_ids: frozenset[int] | None = None
    wait_duration: int = 1


@dataclass
class Result:
    elapsed: list[int]
    commands: list[list[str]]
    events: list[dict] = field(default_factory=list)
    optimal: bool | None = None
    optimization: dict | None = None


def total_wait(result):
    return sum(result.elapsed)


def minmax(result):
    return max(result.elapsed, default=0)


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


class Collective2:
    """Assign each hall call to the car with the earliest estimated pickup."""

    def __call__(self, elevator, waiting, capacity, previous, *, now=0, requests=()):
        return collective(elevator, waiting, capacity, previous, now=now, requests=requests)

    @staticmethod
    def pickup_eta(target, elevator, waiting, capacity, direction, door_time,
                   travel_time, now, pending, *, requests=()):
        elapsed = 0
        queue = list(waiting) + [target]
        action = None
        if pending is not None:
            end, action = pending
            elapsed = end - now

        while True:
            if action is None:
                action = collective(elevator, queue, capacity, direction)
                elapsed += travel_time if action.command in ("u", "d") else door_time

            floor = elevator.floor
            passengers = elevator.passengers
            if action.command in ("u", "d"):
                direction = 1 if action.command == "u" else -1
                floor += direction
            if action.command == "o":
                passengers = tuple(p for p in passengers if p.destination != floor)
                # Predict hall stops without using destinations of waiting people.
                eligible = [p for p in queue if p.source == floor
                            and action.boarding_direction in (0, p.direction)]
                boarding = eligible[:capacity - len(passengers)]
                if target in boarding:
                    return elapsed
                queue = [p for p in queue if p not in boarding]
            elevator = Elevator(floor, action.command == "o", passengers)
            action = None


collective2 = Collective2()


def boarding_passengers(waiting, floor, direction, seats):
    return tuple(p for p in waiting if p.source == floor
                 and direction in (0, p.direction))[:seats]


class Search:
    """Compare next actions by simulating one elevator."""

    def __init__(self, *, offline=False):
        self.offline = offline

    @staticmethod
    def rollout_action(elevator, waiting):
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
            return max(elapsed, default=0) if evaluation == "minmax" else sum(elapsed)

        return min(dict.fromkeys(candidates), key=score)


search = Search()
search_offline = Search(offline=True)


def brute_force(config, requests, floors, capacity, door_time, travel_time, evaluation,
                *, on_improvement=None, should_stop=None):
    """Find an optimal single-car schedule under the simulator's boarding rules."""
    evaluate = EVALUATORS[evaluation]
    incumbent = min(
        (simulate(config, search, evaluation=objective) for objective in EVALUATORS),
        key=evaluate,
    )
    best = evaluate(incumbent)
    best_plan = None
    if on_improvement is not None:
        on_improvement(best)
    # Match the simulator's queue order, including ties in release times.
    ordered = tuple(sorted(requests, key=lambda passenger: passenger.time))
    all_done = frozenset(requests)
    seen = {}
    stack = [(0, 1, False, (), frozenset(), 0, None)]

    while stack:
        if should_stop is not None and should_stop():
            break
        now, floor, opened, onboard, done, cost, plan = stack.pop()
        if done == all_done:
            if cost < best:
                best, best_plan = cost, plan
                if on_improvement is not None:
                    on_improvement(best)
            continue
        state = (now, floor, opened, onboard, done)
        if seen.get(state, best) <= cost:
            continue
        seen[state] = cost

        waiting = tuple(p for p in ordered if p not in done and p not in onboard)
        ready = now + (door_time if opened else 0)
        # Bound each unfinished passenger assuming a direct trip and no other stops.
        lower = [ready + abs(p.destination - floor) * travel_time + door_time - p.time
                 for p in onboard]
        lower.extend(
            max(p.time, ready + abs(p.source - floor) * travel_time + door_time)
            + 2 * door_time + abs(p.destination - p.source) * travel_time - p.time
            for p in waiting
        )
        bound = max(cost, max(lower, default=0)) if evaluation == "minmax" else cost + sum(lower)
        if bound >= best:
            continue

        if opened:
            stack.append((ready, floor, False, onboard, done, cost, (plan, now, Action("c"))))
            continue

        # Wait for one integer time unit, or move one floor in either direction.
        stack.append((now + 1, floor, False, onboard, done, cost, (plan, now, Action("w"))))
        for command, target in (("d", floor - 1), ("u", floor + 1)):
            if 1 <= target <= floors:
                stack.append((now + travel_time, target, False, onboard, done, cost,
                              (plan, now, Action(command))))

        end = now + door_time
        dropped = tuple(p for p in onboard if p.destination == floor)
        remaining = tuple(p for p in onboard if p.destination != floor)
        released = tuple(p for p in waiting if p.time <= end)
        times = [end - p.time for p in dropped]
        next_cost = max([cost, *times]) if evaluation == "minmax" else cost + sum(times)
        boardings = set()
        for direction in (0, 1, -1):
            boarded = boarding_passengers(released, floor, direction, capacity - len(remaining))
            if (not dropped and not boarded) or boarded in boardings:
                continue
            boardings.add(boarded)
            stack.append((end, floor, True, remaining + boarded, done.union(dropped),
                          next_cost, (plan, now, Action("o", direction))))

    optimal = not stack
    if best_plan is None:
        incumbent.optimal = optimal
        return incumbent

    actions = {}
    while best_plan is not None:
        best_plan, time, action = best_plan
        actions[time] = action

    def replay(elevator, waiting, capacity, previous, *, now, requests):
        return actions[now]

    result = simulate(config, replay, evaluation=evaluation)
    result.optimal = optimal
    return result


def kompauer_offline(config, requests, evaluation, should_stop=None):
    from kompauer_offline import schedule

    return schedule(config, requests, evaluation, simulate, Action, should_stop)


def simulate(config, algorithm, *, evaluation="total_wait",
             on_improvement=None, should_stop=None):
    """Run a policy with keyword arguments now and requests.

    requests is the full immutable schedule in input order, including future calls.
    waiting contains released, unboarded requests available to this elevator.
    None parks a closed elevator until the next event. Actions already in
    progress run to completion. Search ranks candidates using evaluation.
    """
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
        time, source, destination = row
        if time < 0 or not (1 <= source <= floors and 1 <= destination <= floors):
            raise ValueError(f"Request {index} has an invalid time or floor.")
        if source == destination:
            raise ValueError(f"Request {index} must travel to a different floor.")
        requests.append(Request(index, time, source, destination))

    requests = tuple(requests)
    if algorithm is kompauer_offline:
        if count != 2:
            raise ValueError("kompauer_offline requires exactly two elevators.")
        return kompauer_offline(config, requests, evaluation, should_stop)
    if algorithm is brute_force:
        if count != 1:
            raise ValueError("brute_force requires exactly one elevator.")
        return brute_force(config, requests, floors, capacity, door_time, travel_time, evaluation,
                           on_improvement=on_improvement, should_stop=should_stop)
    future = deque(sorted(requests, key=lambda p: p.time))
    waiting = {}
    elevators = [Elevator() for _ in range(count)]
    directions = [0] * count
    busy = {}
    owners = {}
    dispatch = isinstance(algorithm, Collective2)
    indexed_actions = getattr(algorithm, "indexed_actions", False)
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

    def hall_call(passenger):
        return passenger.source, passenger.direction

    def assigned_to(index):
        return tuple(p for p in waiting.values()
                     if not dispatch or owners.get(hall_call(p)) == index)

    while len(elapsed) < len(requests) or busy or any(e.door_open for e in elevators):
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
                eligible = assigned_to(index)
                if action.boarding_ids is not None:
                    eligible = tuple(p for p in eligible if p.id in action.boarding_ids)
                for passenger in boarding_passengers(
                    eligible, floor, action.boarding_direction, capacity - len(onboard)
                ):
                    onboard.append(waiting.pop(passenger.id))
                    result.events.append(dict(time=now, event="pickup",
                                              elevator=index + 1, floor=floor,
                                              passenger=passenger.id))
            elevators[index] = Elevator(floor, command == "o", tuple(onboard))

        if dispatch:
            calls = {hall_call(p) for p in waiting.values()}
            owners = {call: owner for call, owner in owners.items() if call in calls}
            for passenger in waiting.values():
                call = hall_call(passenger)
                if call not in owners:
                    owners[call] = min(
                        range(count),
                        key=lambda index: algorithm.pickup_eta(
                            passenger, elevators[index], assigned_to(index), capacity,
                            directions[index], door_time, travel_time, now, busy.get(index),
                            requests=requests,
                        ),
                    )

        active = len(elapsed) < len(requests)
        for index, elevator in enumerate(elevators):
            if index in busy:
                continue
            action_options = dict(car_index=index) if indexed_actions else policy_options
            action = (algorithm(elevator, assigned_to(index), capacity,
                                directions[index], now=now, requests=requests,
                                **action_options) if active else
                      Action("c") if elevator.door_open else None)
            if action is None:
                if elevator.door_open:
                    raise ValueError("Close the doors before parking.")
                continue
            command = action.command
            if command in ("u", "d"):
                target = elevator.floor + (1 if command == "u" else -1)
                if elevator.door_open or not 1 <= target <= floors:
                    raise ValueError(f"Elevator {index + 1}: invalid move at {now}.")
                duration = travel_time
            elif (command == "o" and not elevator.door_open) or (
                command == "c" and elevator.door_open
            ):
                duration = door_time
            elif command == "w" and not elevator.door_open and action.wait_duration > 0:
                duration = action.wait_duration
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
        if not next_times:
            if active:
                raise ValueError("The algorithm parked with unfinished requests.")
            break
        now = min(next_times)

    result.elapsed = [elapsed[p.id] for p in requests]
    return result


ALGORITHMS = {
    "collective": collective,
    "collective2": collective2,
    "search": search,
    "search_offline": search_offline,
    "brute_force": brute_force,
    "kompauer_offline": kompauer_offline,
}
EVALUATORS = {"total_wait": total_wait, "minmax": minmax}


def solve(config, evaluation, algorithm):
    """Return the chosen objective value. Both arguments can be names or callables."""
    evaluate = EVALUATORS[evaluation] if isinstance(evaluation, str) else evaluation
    schedule = ALGORITHMS[algorithm] if isinstance(algorithm, str) else algorithm
    objective = "minmax" if evaluate is minmax else "total_wait"
    return evaluate(simulate(config, schedule, evaluation=objective))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="collective")
    parser.add_argument("--evaluation", choices=EVALUATORS, default="total_wait")
    parser.add_argument("--trace", action="store_true", help="Include the timed event log.")
    parser.add_argument("--time-limit", type=float, metavar="SECONDS",
                        help="Time budget for brute_force or kompauer_offline (default 2 s for the latter).")
    args = parser.parse_args()
    limit = args.time_limit
    if limit is not None and (
        args.algorithm not in ("brute_force", "kompauer_offline")
        or not math.isfinite(limit) or limit <= 0
    ):
        parser.error("--time-limit must be positive and finite, and requires brute_force or kompauer_offline.")
    try:
        config = json.loads(args.input.read_text(encoding="utf-8"))
        if args.algorithm == "brute_force":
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
                result = simulate(config, brute_force, evaluation=args.evaluation,
                                  on_improvement=report, should_stop=should_stop)
            finally:
                signal.signal(signal.SIGINT, previous_handler)
        elif args.algorithm == "kompauer_offline" and limit is not None:
            deadline = time.monotonic() + limit
            result = simulate(config, kompauer_offline, evaluation=args.evaluation,
                              should_stop=lambda: time.monotonic() >= deadline)
        else:
            result = simulate(config, ALGORITHMS[args.algorithm], evaluation=args.evaluation)
        output = {
            "algorithm": args.algorithm,
            "evaluation": args.evaluation,
            "value": EVALUATORS[args.evaluation](result),
            "commands": [" ".join(commands) for commands in result.commands],
            "request_to_dropoff": result.elapsed,
        }
        if args.trace:
            output["events"] = result.events
        if result.optimization is not None:
            output["optimization"] = result.optimization
        if result.optimal is not None:
            output["optimal"] = result.optimal
            destination = args.input.with_name(
                f"{args.input.stem}_brute_force_{args.evaluation}.json"
            )
            saved_output = dict(output, events=result.events)
            destination.write_text(json.dumps(saved_output, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {destination}", file=sys.stderr)
        print(json.dumps(output, indent=2))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
