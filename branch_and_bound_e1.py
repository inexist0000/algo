"""Single-elevator stop-based branch-and-bound and shared fleet search."""


import math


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
                _lookahead_seconds=10, _start=None):
    """Search for a single-car schedule under the simulator's boarding rules."""
    from elevator import Action, EVALUATORS, boarding_passengers, search, simulate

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

    if _stop_depth is not None:
        state = stack[0] if evaluation == "rms" or _start is not None else stack.pop()
        while state[4] != all_done:
            choice = choose_stop(state, _stop_depth)
            if choice is None:
                break
            _, state = choice
        if state[4] == all_done:
            candidate_cost, candidate_plan = state[5:]
            if candidate_cost < best:
                best, best_plan = candidate_cost, candidate_plan
                report(best)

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
    return brute_force(config, requests, floors, capacity, door_time, travel_time, "rms",
                       on_improvement=on_improvement, should_stop=should_stop,
                       _by_stop=True, _stop_depth=depth,
                       _lookahead_seconds=lookahead)


class FleetStopSearch:
    """Reassign waiting calls from the actual fleet state before bounded stop searches."""

    def __init__(self, config, requests, should_stop, assign,
                 *, start_car_search=None):
        self.depth, self.lookahead = brute_force4_settings(config)
        self.requests = tuple(sorted(requests, key=lambda request: request.time))
        self.should_stop = should_stop
        self.search_complete = True
        self.assign = assign
        self.start_car_search = start_car_search

    @staticmethod
    def continue_collective(car, queue, capacity, direction):
        from elevator import collective, nearest_stop_action

        if car.passengers:
            first = car.passengers[0]
            if (first.destination - car.floor) * first.direction < 0:
                # Resume the sweep after reaching the destination passed by the search.
                return nearest_stop_action(car, queue)
        return collective(car, queue, capacity, direction) or nearest_stop_action(car, queue)

    def decide(self, *, now, elevators, ready, directions, waiting, capacity,
               floors, door_time, travel_time, **state):
        from elevator import Action, boarding_passengers

        allocation = dict(now=now, elevators=elevators, directions=directions,
                          capacity=capacity, door_time=door_time, travel_time=travel_time, **state)
        assigned = self.assign(waiting=waiting, **allocation)
        expired = (self.start_car_search is None and self.should_stop is not None
                   and self.should_stop())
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
            if self.start_car_search is not None:
                self.start_car_search()
            if expired or (self.should_stop is not None and self.should_stop()):
                self.search_complete = False
                action = None
            else:
                action, complete = brute_force(
                    None, known, floors, capacity, door_time, travel_time, "rms",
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


offline_algorithm = brute_force4
