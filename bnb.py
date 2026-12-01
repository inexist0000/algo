"""Offline two-car branch and bound. Objective: minimum total request-to-drop time. Times are in seconds."""
import argparse
import json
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


def solve(config):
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
    requests = []
    for index, row in enumerate(config["requests"], 1):
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError(f"Request {index}: expected [time, source, destination].")
        time, source, destination = row
        integer(time, 0)
        if max(integer(source, 1), integer(destination, 1)) > floors or source == destination:
            raise ValueError(f"Request {index}: invalid floors.")
        requests.append(Request(index, time, source, destination))

    return Scheduler(requests, initial, capacity, travel, opening, closing).run()


@dataclass(frozen=True)
class Car:
    floor: int
    ready: int = 0
    aboard: frozenset = frozenset()


class Scheduler:
    def __init__(self, requests, initial, capacity, travel, opening, closing):
        self.requests = {p.id: p for p in requests}
        self.starts = tuple(Car(f) for f in initial)
        self.capacity = capacity
        self.travel = travel
        self.opening = opening
        self.closing = closing
        self.visited = self.pruned = 0

    def open_at(self, car, floor):
        return car.ready + abs(car.floor - floor) * self.travel + self.opening

    def stop(self, car, floor, entering):
        """Drop everyone destined here, then board the chosen passengers."""
        opened = self.open_at(car, floor)
        exiting = sorted(i for i in car.aboard if self.requests[i].destination == floor)
        board = [(i, max(opened, self.requests[i].time)) for i in entering]
        ready = max((t for _, t in board), default=opened) + self.closing
        aboard = car.aboard.difference(exiting).union(entering)
        cost = sum(opened - self.requests[i].time for i in exiting)
        return Car(floor, ready, aboard), cost, (floor, opened, exiting, board, ready)

    def simulate(self, k, plan, new_id):
        """Replay a heuristic plan of (floor, boarding IDs) stops."""
        car = self.starts[k]
        total = 0
        route = []
        pickup = None
        for floor, entering in plan:
            if not entering and not any(self.requests[i].destination == floor for i in car.aboard):
                continue
            car, delta, stop = self.stop(car, floor, entering)
            if len(car.aboard) > self.capacity[k]:
                return None
            total += delta
            route.append(stop)
            for i, time in stop[3]:
                if i == new_id:
                    pickup = time
        assert not car.aboard
        return pickup, total, route

    def insertion(self):
        plans = [[], []]
        totals = [0, 0]
        routes = [[], []]
        for p in sorted(self.requests.values(), key=lambda r: (r.time, r.id)):
            best = None
            for k, plan in enumerate(plans):
                for a in range(len(plan) + 1):
                    for b in range(a, len(plan) + 1):
                        raw = (plan[:a] + [(p.source, (p.id,))] + plan[a:b]
                               + [(p.destination, ())] + plan[b:])
                        merged = []
                        for floor, ids in raw:
                            if merged and merged[-1][0] == floor:
                                ids = merged.pop()[1] + ids
                            merged.append((floor, ids))
                        result = self.simulate(k, merged, p.id)
                        if result is None:
                            continue
                        pickup, total, route = result
                        key = (pickup, total + totals[1-k])
                        if best is None or key < best[0]:
                            best = key, k, merged, total, route
            _, k, plans_k, total, route = best
            plans[k], totals[k], routes[k] = plans_k, total, route
        return sum(totals), routes

    def lower_bound(self, cars, waiting, active, total):
        # Give each passenger an independent direct trip, ignoring competition.
        for car in cars:
            for i in car.aboard:
                p = self.requests[i]
                total += self.open_at(car, p.destination) - p.time
        for i in waiting:
            p = self.requests[i]
            first_open = min(self.open_at(car, p.source) for car in cars[active:])
            board = max(first_open, p.time)
            total += (board - p.time + self.closing + self.opening
                      + abs(p.source - p.destination) * self.travel)
        return total

    def run(self):
        self.initial_total, self.best_routes = self.insertion()
        self.best_total = self.initial_total
        self.routes = [[], []]
        self.search(self.starts, frozenset(self.requests), 0, 0)
        return dict(initial_total=self.initial_total, optimal_total=self.best_total,
                    optimal_average=self.best_total / max(1, len(self.requests)),
                    routes=self.best_routes, visited=self.visited, pruned=self.pruned)

    def search(self, cars, waiting, active, total):
        self.visited += 1
        car = cars[active]
        if not waiting and not car.aboard:
            if total < self.best_total:
                self.best_total = total
                self.best_routes = [r.copy() for r in self.routes]
            return
        if self.lower_bound(cars, waiting, active, total) >= self.best_total:
            self.pruned += 1
            return

        # Enumerate route 1, then route 2, to avoid duplicate interleavings.
        # Both car clocks start at zero: their physical trips run in parallel.
        if active == 0 and not car.aboard:
            self.search(cars, waiting, 1, total)

        pickups, drops = defaultdict(list), defaultdict(list)
        for i in sorted(waiting):
            pickups[self.requests[i].source].append(i)
        for i in car.aboard:
            drops[self.requests[i].destination].append(i)
        for floor in sorted(pickups.keys() | drops.keys(), key=lambda f: (abs(car.floor-f), f)):
            seats = self.capacity[active] - len(car.aboard) + len(drops[floor])
            ids = pickups[floor]
            for n in range(0 if drops[floor] else 1, min(seats, len(ids)) + 1):
                for entering in combinations(ids, n):
                    updated, delta, stop = self.stop(car, floor, entering)
                    next_cars = list(cars)
                    next_cars[active] = updated
                    self.routes[active].append(stop)
                    self.search(next_cars, waiting.difference(entering), active, total + delta)
                    self.routes[active].pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON configuration")
    parser.add_argument("--trace", action="store_true", help="print the optimal routes")
    args = parser.parse_args()
    try:
        result = solve(json.loads(args.input.read_text(encoding="utf-8-sig")))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    for key, value in result.items():
        if key != "routes":
            print(f"{key} = {value}")
    if args.trace:
        for k, route in enumerate(result["routes"], 1):
            print(f"Elevator {k}")
            for floor, opened, off, board, ready in route:
                print(f"  floor={floor} open={opened} off={off} on(id,time)={board} closed={ready}")


if __name__ == "__main__":
    main()
