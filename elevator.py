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
from functools import partial
from inspect import Parameter, signature
from pathlib import Path

from collective import assign_calls, dispatch as dispatch_collective
from fleet_assignment import assign_by_route_cost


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


class Collective2:
    """Assign released hall calls across cars by estimated pickup time."""

    def __call__(self, elevator, waiting, capacity, previous, *, now=0, requests=()):
        return collective(elevator, waiting, capacity, previous, now=now, requests=requests)

    @staticmethod
    def decide(**state):
        return dispatch_collective(collective, **state)


collective2 = Collective2()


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


def direct_trip_times(ready, floor, onboard, waiting, door_time, travel_time):
    """Bound unfinished passengers by direct trips with no intermediate stops."""
    return [
        ready + abs(p.destination - floor) * travel_time + door_time - p.time
        for p in onboard
    ] + [
        max(p.time, ready + abs(p.source - floor) * travel_time + door_time)
        + 2 * door_time + abs(p.destination - p.source) * travel_time - p.time
        for p in waiting
    ]


def brute_force(config, requests, floors, capacity, door_time, travel_time, evaluation,
                *, on_improvement=None, should_stop=None, _by_stop=False, _stop_depth=None,
                _leaf_score=None, _lookahead_seconds=10, _start=None):
    """Find an optimal single-car schedule under the simulator's boarding rules."""
    evaluate = EVALUATORS[evaluation]
    if evaluation == "rms":
        evaluate = lambda result: sum(t * t for t in result.elapsed)

    def add_cost(cost, times):
        if evaluation == "minmax":
            return max([cost, *times])
        if evaluation == "rms":
            return cost + sum(t * t for t in times)
        return cost + sum(times)

    def report(cost):
        if on_improvement is not None:
            on_improvement(math.sqrt(cost / max(1, len(requests))) if evaluation == "rms" else cost)
    best_plan = None
    if _start is None:
        incumbent = min(
            (simulate(config, search, evaluation=objective) for objective in EVALUATORS),
            key=evaluate,
        )
        best = evaluate(incumbent)
        report(best)
        root = (0, 1, False, (), frozenset(), 0, None)
    else:
        now, car = _start
        best = math.inf
        root = (now, car.floor, car.door_open, car.passengers, frozenset(), 0, None)
    # Match the simulator's queue order, including ties in release times.
    ordered = tuple(sorted(requests, key=lambda passenger: passenger.time))
    all_done = frozenset(requests)
    seen = {}
    stack = [root]

    def bounds(ready, floor, onboard, waiting, cost):
        lower = direct_trip_times(ready, floor, onboard, waiting, door_time, travel_time)
        if evaluation == "minmax":
            return max(cost, max(lower, default=0)), sum(lower)
        return add_cost(cost, lower), len(waiting) + len(onboard)

    def stop_children(now, floor, onboard, done, cost, plan, waiting):
        horizon = now + _lookahead_seconds
        eligible = tuple(p for p in waiting if p.time <= horizon)
        stops = sorted({p.source for p in eligible} | {p.destination for p in onboard})
        if not stops:
            # Skip to when the next request enters the lookahead window.
            wake = waiting[0].time - _lookahead_seconds
            yield (wake, floor, False, onboard, done, cost, (plan, now, wake))
            return
        for target in stops:
            dropped = tuple(p for p in onboard if p.destination == target)
            remaining = tuple(p for p in onboard if p.destination != target)
            queue = tuple(p for p in waiting if p.source == target)
            earliest = now + abs(target - floor) * travel_time + door_time
            # A later stop with identical boarding is dominated by the earlier stop.
            openings = sorted({earliest} | {p.time for p in queue if earliest < p.time <= horizon})
            boardings = set()
            for end in openings:
                released = tuple(p for p in queue if p.time <= end)
                for direction in (0, 1, -1):
                    boarded = boarding_passengers(
                        released, target, direction, capacity - len(remaining)
                    )
                    if (not dropped and not boarded) or boarded in boardings:
                        continue
                    boardings.add(boarded)
                    times = [end - p.time for p in dropped]
                    next_cost = add_cost(cost, times)
                    stop = (target, end, direction)
                    next_onboard = remaining + boarded
                    yield (end, target, True, next_onboard, done.union(dropped),
                           next_cost, (plan, now, stop))

    def state_rank(state):
        now, floor, opened, onboard, done, cost, _ = state
        waiting = tuple(p for p in ordered if p not in done and p not in onboard)
        ready = now + (door_time if opened else 0)
        return bounds(ready, floor, onboard, waiting, cost)

    def expand_stops(state):
        now, floor, opened, onboard, done, cost, plan = state
        if opened:
            plan = (plan, now, Action("c"))
            now += door_time
        waiting = tuple(p for p in ordered if p not in done and p not in onboard)
        yield from stop_children(now, floor, onboard, done, cost, plan, waiting)

    def choose_stop(state, depth):
        if should_stop is not None and should_stop():
            return None
        if state[4] == all_done or depth == 0:
            return state_rank(state), state
        best_choice = None
        for child in expand_stops(state):
            result = choose_stop(child, depth - int(child[2]))
            if result is None:
                return None
            rank, _ = result
            if best_choice is None or rank < best_choice[0]:
                best_choice = rank, child
        return best_choice

    def choose_beam_stop(state, depth):
        beam = [(state, None)]
        for _ in range(depth):
            ranked = []
            for current, first in beam:
                if should_stop is not None and should_stop():
                    return None
                if current[4] == all_done:
                    children = (current,)
                else:
                    children = tuple(expand_stops(current))
                    if not children[0][2]:
                        wake = children[0]
                        first = first or wake
                        children = tuple(expand_stops(wake))
                for child in children:
                    now, floor, _, onboard, done, _, _ = child
                    waiting = tuple(p for p in ordered
                                    if p.time <= now and p not in done and p not in onboard)
                    rank = (_leaf_score(now, floor, waiting), *state_rank(child))
                    ranked.append((rank, child, first or child))
            best = sorted(ranked, key=lambda entry: entry[0])[:20]
            beam = [(child, first) for _, child, first in best]
            if all(child[4] == all_done for child, _ in beam):
                break
        rank, _, first = best[0]
        return rank, first

    if _stop_depth is not None:
        select_stop = choose_beam_stop if _leaf_score is not None else choose_stop
        state = stack[0] if evaluation == "rms" or _start is not None else stack.pop()
        while state[4] != all_done:
            choice = select_stop(state, _stop_depth)
            if choice is None:
                break
            _, state = choice
        if state[4] == all_done:
            candidate_cost, candidate_plan = state[5:]
            if candidate_cost < best:
                best, best_plan = candidate_cost, candidate_plan
                report(best)
            elif _leaf_score is not None and evaluation != "rms":
                best_plan = candidate_plan

    while stack:
        if should_stop is not None and should_stop():
            break
        now, floor, opened, onboard, done, cost, plan = stack.pop()
        if done == all_done:
            if cost < best:
                best, best_plan = cost, plan
                report(best)
            continue
        state = (now, floor, opened, onboard, done)
        if seen.get(state, best) <= cost:
            continue
        seen[state] = cost

        waiting = tuple(p for p in ordered if p not in done and p not in onboard)
        ready = now + (door_time if opened else 0)
        bound, _ = bounds(ready, floor, onboard, waiting, cost)
        if bound >= best:
            continue

        if opened:
            stack.append((ready, floor, False, onboard, done, cost, (plan, now, Action("c"))))
            continue

        if _by_stop:
            children = []
            for child in stop_children(now, floor, onboard, done, cost, plan, waiting):
                rank = state_rank(child)
                if rank[0] < best:
                    children.append((rank, child))
            # The stack is LIFO, so push the most promising stop last.
            stack.extend(child for _, child in sorted(children, key=lambda item: item[0], reverse=True))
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
        next_cost = add_cost(cost, times)
        boardings = set()
        for direction in (0, 1, -1):
            boarded = boarding_passengers(released, floor, direction, capacity - len(remaining))
            if (not dropped and not boarded) or boarded in boardings:
                continue
            boardings.add(boarded)
            stack.append((end, floor, True, remaining + boarded, done.union(dropped),
                          next_cost, (plan, now, Action("o", direction))))

    search_complete = not stack and (_stop_depth is None or evaluation == "rms" or _start is not None)
    if _start is not None:
        first = None
        while best_plan is not None:
            best_plan, start, first = best_plan
        if first is None or isinstance(first, Action):
            return first, search_complete
        if isinstance(first, int):
            return Action("w"), search_complete
        target, opens_at, direction = first
        if car.floor != target:
            return Action("u" if target > car.floor else "d"), search_complete
        if opens_at > start + door_time:
            return Action("w"), search_complete
        return Action("o", direction), search_complete

    optimal = search_complete and not _by_stop
    if best_plan is None:
        incumbent.optimal = optimal
        incumbent.search_complete = search_complete
        return incumbent

    steps = []
    while best_plan is not None:
        best_plan, start, action = best_plan
        steps.append((start, action))

    actions = {}
    floor = 1
    for start, action in reversed(steps):
        if isinstance(action, Action):
            actions[start] = action
            continue
        if isinstance(action, int):
            for second in range(start, action):
                actions[second] = Action("w")
            continue
        target, opened_at, direction = action
        move = Action("u" if target > floor else "d")
        for _ in range(abs(target - floor)):
            actions[start] = move
            start += travel_time
        while start < opened_at - door_time:
            actions[start] = Action("w")
            start += 1
        actions[start] = Action("o", direction)
        floor = target

    def replay(elevator, waiting, capacity, previous, *, now, requests):
        return actions[now]

    result = simulate(config, replay, evaluation=evaluation)
    result.optimal = optimal
    result.search_complete = search_complete
    return result


def brute_force2(config, requests, floors, capacity, door_time, travel_time, evaluation,
                 *, on_improvement=None, should_stop=None):
    """Search service stops with a ten-second window for future pickups."""
    return brute_force(config, requests, floors, capacity, door_time, travel_time, evaluation,
                       on_improvement=on_improvement, should_stop=should_stop, _by_stop=True)


def brute_force3(config, requests, floors, capacity, door_time, travel_time, evaluation,
                 *, on_improvement=None, should_stop=None):
    """Commit one stop at a time after looking ahead up to three service stops."""
    return brute_force(config, requests, floors, capacity, door_time, travel_time, evaluation,
                       on_improvement=on_improvement, should_stop=should_stop,
                       _by_stop=True, _stop_depth=3)


def waiting_score(now, floor, waiting):
    """Score passengers who have requested service and are still outside the car."""
    distance = sum(abs(p.destination - floor) for p in waiting)
    longest_wait = max((now - p.time for p in waiting), default=0)
    return len(waiting) + distance + 10 * longest_wait


def brute_force4_settings(config):
    depth = config.get("search_depth", 3)
    lookahead = config.get("lookahead_seconds", 10)
    if type(depth) is not int or depth < 1:
        raise ValueError("search_depth must be a positive integer.")
    if type(lookahead) is not int or lookahead < 0:
        raise ValueError("lookahead_seconds must be a nonnegative integer.")
    return depth, lookahead


def brute_force4(config, requests, floors, capacity, door_time, travel_time, evaluation,
                 *, on_improvement=None, should_stop=None):
    """Search stops offline with a configurable future-request window."""
    depth, lookahead = brute_force4_settings(config)
    return brute_force(config, requests, floors, capacity, door_time, travel_time, evaluation,
                       on_improvement=on_improvement, should_stop=should_stop,
                       _by_stop=True, _stop_depth=depth,
                       _leaf_score=None if evaluation == "rms" else waiting_score,
                       _lookahead_seconds=lookahead)


def brute_force4_1(config, requests, floors, capacity, door_time, travel_time, evaluation,
                   *, on_improvement=None, should_stop=None):
    """Use the original stop search for a single-car 4-1 run."""
    return brute_force4(config, requests, floors, capacity, door_time, travel_time, evaluation,
                        on_improvement=on_improvement, should_stop=should_stop)



def brute_force4_2(config, requests, floors, capacity, door_time, travel_time, evaluation,
                   *, on_improvement=None, should_stop=None):
    """Use the original stop search for a single-car 4-2 run."""
    return brute_force4(config, requests, floors, capacity, door_time, travel_time, evaluation,
                        on_improvement=on_improvement, should_stop=should_stop)


class FleetStopSearch:
    """Reassign waiting calls from the actual fleet state before offline stop searches."""

    def __init__(self, config, requests, evaluation, should_stop, assign):
        self.depth, self.lookahead = brute_force4_settings(config)
        self.requests = tuple(sorted(requests, key=lambda request: request.time))
        self.evaluation = evaluation
        self.should_stop = should_stop
        self.search_complete = True
        self.assign = assign

    @staticmethod
    def continue_collective(car, queue, capacity, direction):
        if car.passengers:
            first = car.passengers[0]
            if (first.destination - car.floor) * first.direction < 0:
                # Resume the sweep after reaching the destination passed by the search.
                return nearest_stop_action(car, queue)
        return collective(car, queue, capacity, direction) or nearest_stop_action(car, queue)

    def decide(self, *, now, elevators, ready, directions, waiting, capacity,
               floors, door_time, travel_time, **state):
        allocation = dict(now=now, elevators=elevators, directions=directions,
                          capacity=capacity, door_time=door_time, travel_time=travel_time, **state)
        assigned = self.assign(waiting=waiting, **allocation)
        expired = self.should_stop is not None and self.should_stop()
        upcoming = (() if expired else
                    tuple(p for p in self.requests if now < p.time <= now + self.lookahead))
        planning = (self.assign(waiting=upcoming, initial=assigned, **allocation)
                    if upcoming else assigned)
        actions = {}
        for car_id in ready:
            index = car_id - 1
            car = elevators[index]
            queue = assigned[index]
            known = car.passengers + tuple(planning[index])
            if car.door_open:
                actions[car_id] = Action("c")
                continue
            if not known:
                actions[car_id] = None
                continue
            if expired or (self.should_stop is not None and self.should_stop()):
                self.search_complete = False
                action = None
            else:
                action, complete = brute_force(
                    None, known, floors, capacity, door_time, travel_time, self.evaluation,
                    should_stop=self.should_stop, _by_stop=True, _stop_depth=self.depth,
                    _lookahead_seconds=self.lookahead, _start=(now, car),
                )
                self.search_complete &= complete
            if action is None:
                action = self.continue_collective(car, queue, capacity, directions[index])
            if action is not None and action.command == "o":
                seats = capacity - sum(p.destination != car.floor for p in car.passengers)
                boarded = boarding_passengers(queue, car.floor, action.boarding_direction, seats)
                if boarded or any(p.destination == car.floor for p in car.passengers):
                    action = Action("o", action.boarding_direction, tuple(p.id for p in boarded))
                else:
                    action = Action("w")
            actions[car_id] = action
        return actions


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
    if evaluation is None:
        evaluation = "rms" if algorithm in (brute_force4, brute_force4_1, brute_force4_2) or isinstance(algorithm, BruteForce5) else "total_wait"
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
        assign = (assign_by_route_cost if algorithm is brute_force4_2
                  else partial(assign_calls, FleetStopSearch.continue_collective))
        fleet_search = FleetStopSearch(config, requests, evaluation, should_stop, assign)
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
    if group_decide is None and isinstance(algorithm, Collective2):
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
    "collective2": collective2,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="collective")
    parser.add_argument("--evaluation", choices=EVALUATORS, help="Defaults to RMS for brute_force4, brute_force4_1, brute_force4_2, and brute_force5.")
    parser.add_argument("--trace", action="store_true", help="Include the timed event log.")
    parser.add_argument("--time-limit", type=float, metavar="SECONDS",
                        help="Stop brute-force search after this many seconds.")
    parser.add_argument("--search-depth", type=int, help="Stops to explore. For brute_force5, 0 scores only the next stop.")
    parser.add_argument("--lookahead-seconds", type=int,
                        help="Future request window for brute_force4, brute_force4_1, and brute_force4_2.")
    args = parser.parse_args()
    if args.search_depth is not None and args.algorithm not in ("brute_force4", "brute_force4_1", "brute_force4_2", "brute_force5"):
        parser.error("--search-depth requires brute_force4, brute_force4_1, brute_force4_2, or brute_force5.")
    if args.lookahead_seconds is not None and args.algorithm not in ("brute_force4", "brute_force4_1", "brute_force4_2"):
        parser.error("--lookahead-seconds requires brute_force4, brute_force4_1, or brute_force4_2.")
    if args.evaluation is None:
        args.evaluation = "rms" if args.algorithm in ("brute_force4", "brute_force4_1", "brute_force4_2", "brute_force5") else "total_wait"
    if args.algorithm == "brute_force5" and args.evaluation != "rms":
        parser.error("brute_force5 uses RMS evaluation.")
    algorithm = ALGORITHMS[args.algorithm]
    bounded_search = algorithm in (brute_force, brute_force2, brute_force3, brute_force4, brute_force4_1, brute_force4_2)
    limit = args.time_limit
    if limit is not None and (
        not bounded_search or not math.isfinite(limit) or limit <= 0
    ):
        parser.error("--time-limit must be positive and finite, and requires a brute-force algorithm.")
    try:
        config = json.loads(args.input.read_text(encoding="utf-8"))
        if args.search_depth is not None:
            config["search_depth"] = args.search_depth
        if args.lookahead_seconds is not None:
            config["lookahead_seconds"] = args.lookahead_seconds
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
            result = simulate(config, algorithm, evaluation=args.evaluation)
        output = result_payload(result, args.algorithm, args.evaluation, trace=args.trace)
        if result.optimal is not None:
            destination = args.input.with_name(
                f"{args.input.stem}_{args.algorithm}_{args.evaluation}.json"
            )
            saved_output = dict(output, events=result.events)
            destination.write_text(json.dumps(saved_output, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {destination}", file=sys.stderr)
        print(json.dumps(output, indent=2))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
