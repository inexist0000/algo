"""Exact two-car offline scheduler for small instances. Times are in seconds."""
import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path


@dataclass(frozen=True)
class Request:
    id: int
    time: int
    source: int
    destination: int


def integer(value, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Expected an integer >= {minimum}, got {value!r}")
    return value


def pair(value):
    values = value if isinstance(value, (list, tuple)) else (value, value)
    if len(values) != 2:
        raise ValueError("Expected one value per elevator.")
    return tuple(integer(v, 1) for v in values)


def accept(front, label):
    """Keep nondominated tuples of time and/or objective values."""
    if any(all(a <= b for a, b in zip(old, label)) for old in front):
        return False
    for old in list(front):
        if all(a <= b for a, b in zip(label, old)):
            del front[old]
    front[label] = None
    return True


def single_car(requests, capacity, initial, travel, opening, closing):
    best = defaultdict(dict)
    frontier = defaultdict(dict)
    route = []

    def visit(floor, ready, picked, aboard, total, longest):
        if not accept(frontier[floor, picked, aboard], (ready, total, longest)):
            return
        if not aboard and accept(best[picked], (total, longest)):
            best[picked][total, longest] = tuple(route)

        pickups = defaultdict(list)
        drops = defaultdict(list)
        for i, p in enumerate(requests):
            if aboard & (1 << i):
                drops[p.destination].append(i)
            elif not picked & (1 << i):
                pickups[p.source].append(i)

        for target in sorted(pickups.keys() | drops.keys()):
            opened = ready + abs(target - floor) * travel + opening
            exiting = drops[target]
            durations = [opened - requests[i].time for i in exiting]
            remaining = aboard ^ sum(1 << i for i in exiting)
            seats = capacity - remaining.bit_count()
            candidates = pickups[target]
            for size in range(0 if exiting else 1, min(seats, len(candidates)) + 1):
                for entering in combinations(candidates, size):
                    # A car can pre-position and hold its doors for later releases.
                    pickups_at = tuple((requests[i].id, max(opened, requests[i].time))
                                       for i in entering)
                    close_at = max((t for _, t in pickups_at), default=opened)
                    next_ready = close_at + closing
                    occupied = remaining | sum(1 << i for i in entering)
                    route.append((target, opened, tuple(requests[i].id for i in exiting),
                                  pickups_at, next_ready))
                    visit(target, next_ready, picked | occupied, occupied,
                          total + sum(durations), max([longest, *durations]))
                    route.pop()

    visit(initial, 0, 0, 0, 0, 0)
    return best
def solve(config, evaluation="average"):
    """Return (average elapsed time, routes), or None if no feasible schedule exists."""
    floors = integer(config["floors"], 1)
    if integer(config.get("elevators", 2), 1) != 2:
        raise ValueError("Exactly two elevators are required.")
    initial = pair(config.get("initial_floors", 1))
    capacity = pair(config.get("capacity", 4))
    if max(initial) > floors:
        raise ValueError("Initial floor outside the building.")
    travel = integer(config.get("travel_time_per_floor", 1), 1)
    opening = integer(config.get("door_open_time", config.get("door_time", 1)), 0)
    closing = integer(config.get("door_close_time", config.get("door_time", 1)), 0)
    if evaluation not in ("minmax", "average", "total_wait"):
        raise ValueError("Unknown evaluation.")
    requests = []
    for index, row in enumerate(config["requests"], 1):
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError(f"Request {index}: expected [time, source, destination].")
        time, source, destination = row
        integer(time, 0)
        if max(integer(source, 1), integer(destination, 1)) > floors or source == destination:
            raise ValueError(f"Request {index}: invalid floors.")
        requests.append(Request(index, time, source, destination))

    first = single_car(requests, capacity[0], initial[0], travel, opening, closing)
    second = first if (capacity[0], initial[0]) == (capacity[1], initial[1]) else single_car(
        requests, capacity[1], initial[1], travel, opening, closing)
    full = (1 << len(requests)) - 1
    score = answer = None
    for group, choices in first.items():
        for (total1, max1), route1 in choices.items():
            for (total2, max2), route2 in second.get(full ^ group, {}).items():
                total = total1 + total2
                longest = max(max1, max2)
                candidate = (longest, total) if evaluation == "minmax" else (total, longest)
                if score is None or candidate < score:
                    score = candidate
                    answer = total / max(1, len(requests)), (route1, route2)
    return answer


def print_routes(routes, initial):
    for car, (route, floor) in enumerate(zip(routes, initial), 1):
        print(f"Elevator {car} starts at floor {floor}")
        assigned = sorted(pid for stop in route for pid, _ in stop[3])
        print(f"  assigned passengers={assigned}")
        for floor, opened, exits, pickups, closed in route:
            print(f"  floor={floor} open={opened} off={list(exits)} "
                  f"on(id,time)={list(pickups)} closed={closed}")
        print(f"  parked at floor {floor}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--evaluation", choices=("minmax", "average", "total_wait"),
                        default="average")
    parser.add_argument("--trace", "--schedule", action="store_true")
    args = parser.parse_args()
    try:
        config = json.loads(args.input.read_text(encoding="utf-8-sig"))
        answer = solve(config, args.evaluation)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    if answer is None:
        print("INFEASIBLE")
        return
    average, routes = answer
    print(average, flush=True)
    if args.trace:
        print_routes(routes, pair(config.get("initial_floors", 1)))
    elif sys.stdin.isatty():
        print("Type route to show the schedule, or press Enter to finish.", file=sys.stderr)
        if sys.stdin.readline().strip().lower() in ("route", "schedule", "경로"):
            print_routes(routes, pair(config.get("initial_floors", 1)))

if __name__ == "__main__":
    main()