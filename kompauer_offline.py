"""Two-car offline scheduling inspired by Kompauer (2025), sections 4.1 and 5.2.

Use directional trips and advance knowledge of releases. Search feasible routes
by insertion and reinsertion under elevator.py's request-to-dropoff objective.
"""

from dataclasses import dataclass, replace
from heapq import nsmallest
from random import Random
from time import monotonic


@dataclass(frozen=True)
class Stop:
    floor: int
    pickups: tuple[int, ...] = ()
    dropoffs: tuple[int, ...] = ()


@dataclass(frozen=True)
class Route:
    stops: tuple[Stop, ...]
    total: int = 0
    longest: int = 0
    ready_times: tuple[int, ...] = ()


class Replay:
    indexed_actions = True

    def __init__(self, actions):
        self.actions = actions

    def __call__(self, elevator, waiting, capacity, previous, *, now, requests, car_index):
        return self.actions[car_index].get(now)


class Planner:
    def __init__(self, config, requests, evaluation):
        if evaluation not in ("total_wait", "minmax"):
            raise ValueError(f"Unknown evaluation: {evaluation}")
        self.requests = {passenger.id: passenger for passenger in requests}
        self.capacity = config.get("capacity", 4)
        self.door = config.get("door_time", 1)
        self.travel = config.get("travel_time_per_floor", 1)
        self.minmax = evaluation == "minmax"

    def score(self, routes):
        total = sum(route.total for route in routes)
        longest = max(route.longest for route in routes)
        return (longest, total) if self.minmax else (total, longest)

    def directional_seed(self, ordered):
        """Assign each new trip to the first free car and fill seats along its path."""
        routes = [Route(()), Route(())]
        pending = {p.id: p for p in ordered}
        ready = [0, 0]
        while pending:
            car = min(range(2), key=ready.__getitem__)
            route = routes[car]
            floor = route.stops[-1].floor if route.stops else 1
            now = ready[car]
            anchor = min(pending.values(), key=lambda p: (
                max(p.time, now + abs(p.source - floor) * self.travel + self.door),
                p.time))
            direction = anchor.direction
            stops = list(route.stops)
            drops = {}
            load = 0
            target = anchor.source
            while True:
                opened = now + abs(target - floor) * self.travel + self.door
                if target == anchor.source:
                    opened = max(opened, anchor.time)
                exiting = drops.pop(target, [])
                load -= len(exiting)
                pickups = []
                for p in pending.values():
                    if load == self.capacity:
                        break
                    if p.source == target and p.direction == direction and p.time <= opened:
                        pickups.append(p.id)
                        drops.setdefault(p.destination, []).append(p.id)
                        load += 1
                for passenger_id in pickups:
                    del pending[passenger_id]
                stops.append(Stop(target, tuple(pickups), tuple(exiting)))
                floor, now = target, opened + self.door
                if not drops:
                    break
                target = min(drops, key=lambda f: abs(f - floor))
                if load < self.capacity:
                    for p in pending.values():
                        distance = (p.source - floor) * direction
                        if (p.direction == direction and 0 < distance < abs(target - floor)
                                and p.time <= now + distance * self.travel + self.door):
                            target = p.source
            routes[car] = self.evaluate(tuple(stops))
            ready[car] = routes[car].ready_times[-1]
        return tuple(routes)

    def evaluate(self, stops, trace=None, arrivals=None):
        """Score one route under elevator.py's arrival and door timing rules."""
        floor, ready, load, total, longest = 1, 0, 0, 0, 0
        onboard_by_floor = {}
        actual_stops = []
        ready_times = []
        direction = 0
        for stop in stops:
            exiting = onboard_by_floor.pop(stop.floor, ())
            if not exiting and not stop.pickups:
                continue
            # Every passenger rides within one monotone trip. Turn only when empty.
            if load and (stop.floor - floor) * direction < 0:
                return None
            if load == len(exiting):
                direction = 0
            load += len(stop.pickups) - len(exiting)
            if load > self.capacity:
                return None

            reached = ready + abs(stop.floor - floor) * self.travel
            opened = max(reached + self.door,
                         max((self.requests[i].time for i in stop.pickups), default=0))
            for passenger_id in exiting:
                elapsed = opened - self.requests[passenger_id].time
                total += elapsed
                longest = max(longest, elapsed)
                if arrivals is not None:
                    arrivals[passenger_id] = elapsed
            for passenger_id in stop.pickups:
                passenger = self.requests[passenger_id]
                destination = passenger.destination
                if direction and direction != passenger.direction:
                    return None
                direction = passenger.direction
                onboard_by_floor.setdefault(destination, []).append(passenger_id)
            if any((target - stop.floor) * direction < 0 for target in onboard_by_floor):
                return None
            actual_stop = Stop(stop.floor, stop.pickups, tuple(exiting))
            actual_stops.append(actual_stop)
            if trace is not None:
                trace.append((actual_stop, opened))
            floor, ready = stop.floor, opened + self.door
            ready_times.append(ready)
        if load:
            return None
        return Route(tuple(actual_stops), total, longest, tuple(ready_times))

    def positions(self, stops, floor, start, width, route=None, release=0):
        """Shortlist new stops by detour and merge with stops on the same floor."""
        if width == 0:
            return [(len(stops), False)]
        positions = []
        for index in range(start, len(stops) + 1):
            previous = stops[index - 1].floor if index else 1
            distance = abs(floor - previous)
            time_cost = 0
            if route is not None:
                ready = route.ready_times[index - 1] if index else 0
                time_cost = abs(ready + distance * self.travel + self.door - release)
            if index < len(stops):
                following = stops[index].floor
                distance += abs(following - floor) - abs(following - previous)
                if following == floor:
                    positions.append((time_cost, index, True))
            positions.append((time_cost + distance * self.travel + 2 * self.door, index, False))
        shortlist = [(index, merge) for _, index, merge in nsmallest(width, positions)]
        # Keep the fallback feasible even if every shortlisted position is full.
        end = (len(stops), False)
        if end not in shortlist:
            shortlist.append(end)
        return shortlist

    @staticmethod
    def insert_stop(stops, position, passenger, pickup):
        index, merge = position
        ids = (passenger.id,)
        if merge:
            old = stops[index]
            stop = (replace(old, pickups=old.pickups + ids) if pickup else
                    replace(old, dropoffs=old.dropoffs + ids))
            return stops[:index] + (stop,) + stops[index + 1:]
        stop = (Stop(passenger.source, pickups=ids) if pickup else
                Stop(passenger.destination, dropoffs=ids))
        return stops[:index] + (stop,) + stops[index:]

    def insert(self, routes, passenger, width):
        best, best_score = None, None
        for index, route in enumerate(routes):
            for pickup in self.positions(route.stops, passenger.source, 0, width,
                                         route, passenger.time):
                first = self.insert_stop(route.stops, pickup, passenger, pickup=True)
                for dropoff in self.positions(first, passenger.destination, pickup[0] + 1, width):
                    stops = self.insert_stop(first, dropoff, passenger, pickup=False)
                    updated = self.evaluate(stops)
                    if updated is None:
                        continue
                    candidate = (updated, routes[1]) if index == 0 else (routes[0], updated)
                    score = self.score(candidate)
                    if best_score is None or score < best_score:
                        best, best_score = candidate, score
        return best

    def remove(self, route, removed):
        stops = []
        for stop in route.stops:
            pickups = tuple(i for i in stop.pickups if i not in removed)
            dropoffs = tuple(i for i in stop.dropoffs if i not in removed)
            if pickups or dropoffs:
                stops.append(Stop(stop.floor, pickups, dropoffs))
        return self.evaluate(tuple(stops))

    def make_replay(self, routes, action_type):
        actions, arrivals = [], {}
        for route in routes:
            car_actions, trace = {}, []
            self.evaluate(route.stops, trace, arrivals)
            floor, ready = 1, 0
            for stop, opened in trace:
                step = 1 if stop.floor > floor else -1
                while floor != stop.floor:
                    car_actions[ready] = action_type("u" if step == 1 else "d")
                    ready += self.travel
                    floor += step
                wait = opened - self.door - ready
                if wait:
                    car_actions[ready] = action_type("w", wait_duration=wait)
                car_actions[opened - self.door] = action_type("o", boarding_ids=frozenset(stop.pickups))
                car_actions[opened] = action_type("c")
                ready = opened + self.door
            actions.append(car_actions)
        return Replay(actions), [arrivals[i] for i in self.requests]


def schedule(config, requests, evaluation, simulate, action_type, should_stop=None):
    start = monotonic()
    if should_stop is None:
        should_stop = lambda: monotonic() - start >= 2.0

    planner = Planner(config, requests, evaluation)
    ordered = sorted(requests, key=lambda passenger: passenger.time)
    empty = (Route(()), Route(()))

    baseline = planner.directional_seed(ordered)
    best = baseline

    current = empty
    width = 4
    for passenger in ordered:
        if should_stop():
            break
        current = planner.insert(current, passenger, width)
    else:
        if planner.score(current) < planner.score(best):
            best = current

    rng = Random(0)
    iterations = 0
    # Sum/maximum of independent direct-trip lower bounds. This ignores congestion.
    direct = [max(p.time, (p.source - 1) * planner.travel + planner.door)
              + abs(p.destination - p.source) * planner.travel + 2 * planner.door - p.time
              for p in ordered]
    bound = max(direct, default=0) if planner.minmax else sum(direct)
    while len(ordered) > 1 and planner.score(best)[0] > bound and not should_stop():
        size = min(len(ordered), rng.randint(2, 6))
        if iterations % 2:
            anchor = rng.choice(ordered)
            removed = nsmallest(size, ordered, key=lambda p: (
                abs(p.time - anchor.time) + planner.travel * (
                    abs(p.source - anchor.source) + abs(p.destination - anchor.destination))))
        else:
            removed = rng.sample(ordered, size)
        removed_ids = {p.id for p in removed}
        candidate = tuple(planner.remove(route, removed_ids) for route in best)
        rng.shuffle(removed)
        for passenger in removed:
            if should_stop():
                break
            candidate = planner.insert(candidate, passenger, width)
        else:
            iterations += 1
            if planner.score(candidate) < planner.score(best):
                best = candidate
            continue
        break

    replay, expected_elapsed = planner.make_replay(best, action_type)
    result = simulate(config, replay, evaluation=evaluation)
    if result.elapsed != expected_elapsed:
        raise ValueError("The simulator's drop-off times do not match the planned schedule.")
    total = sum(result.elapsed)
    result.optimization = dict(
        initial_value=planner.score(baseline)[0],
        lower_bound=bound,
        matches_lower_bound=planner.score(best)[0] == bound,
        total_request_to_dropoff=total,
        average_request_to_dropoff=total / len(requests) if requests else 0.0,
        max_request_to_dropoff=max(result.elapsed, default=0),
        iterations=iterations,
        runtime_seconds=round(monotonic() - start, 6),
    )
    return result
