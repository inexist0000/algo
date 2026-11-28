"""Online elevator simulation. Run python elevator.py --help for CLI options."""

import argparse
import heapq
import json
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


@dataclass
class Result:
    elapsed: list[int]
    commands: list[list[str]]
    events: list[dict] = field(default_factory=list)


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


def simulate(config, algorithm):
    """Run a policy with keyword arguments now and requests.

    requests is the full immutable schedule in input order, including future calls.
    waiting contains released, unboarded requests available to this elevator.
    None parks a closed elevator until the next event. Actions already in
    progress run to completion.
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
    future = deque(sorted(requests, key=lambda p: p.time))
    waiting = {}
    elevators = [Elevator() for _ in range(count)]
    directions = [0] * count
    busy = {}
    owners = {}
    dispatch = isinstance(algorithm, Collective2)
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
                for passenger in assigned_to(index):
                    if len(onboard) == capacity:
                        break
                    if passenger.source == floor and action.boarding_direction in (
                        0, passenger.direction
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
            action = (algorithm(elevator, assigned_to(index), capacity,
                                directions[index], now=now, requests=requests) if active else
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
            else:
                raise ValueError(f"Elevator {index + 1}: invalid action at {now}.")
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


ALGORITHMS = {"collective": collective, "collective2": collective2}
EVALUATORS = {"total_wait": total_wait, "minmax": minmax}


def solve(config, evaluation, algorithm):
    """Return the chosen objective value. Both arguments can be names or callables."""
    evaluate = EVALUATORS[evaluation] if isinstance(evaluation, str) else evaluation
    schedule = ALGORITHMS[algorithm] if isinstance(algorithm, str) else algorithm
    return evaluate(simulate(config, schedule))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="collective")
    parser.add_argument("--evaluation", choices=EVALUATORS, default="total_wait")
    parser.add_argument("--trace", action="store_true", help="Include the timed event log.")
    args = parser.parse_args()
    try:
        config = json.loads(args.input.read_text(encoding="utf-8"))
        result = simulate(config, ALGORITHMS[args.algorithm])
        output = {
            "algorithm": args.algorithm,
            "evaluation": args.evaluation,
            "value": EVALUATORS[args.evaluation](result),
            "commands": [" ".join(commands) for commands in result.commands],
            "request_to_dropoff": result.elapsed,
        }
        if args.trace:
            output["events"] = result.events
        print(json.dumps(output, indent=2))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
