"""Compare offline insertion and destination grouping for multi-car elevator dispatch."""
import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from time import perf_counter


def integer(value, minimum, name):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def per_car(value, count, name):
    values = value if isinstance(value, list) else [value] * count
    if len(values) != count:
        raise ValueError(f"{name} needs one value per elevator")
    return [integer(v, 1, name) for v in values]


class Scheduler:
    def __init__(self, config):
        floors = integer(config["floors"], 1, "floors")
        count = integer(config.get("elevators", 2), 1, "elevators")
        starts = per_car(config.get("initial_floors", 1), count, "initial_floors")
        if max(starts) > floors:
            raise ValueError("Initial floor outside building")
        self.starts = [(floor, 0) for floor in starts]
        self.capacity = per_car(config.get("capacity", 4), count, "capacity")
        self.travel = integer(config.get("travel_time_per_floor", 1), 1, "travel time")
        door = config.get("door_time", 1)
        self.opening = integer(config.get("door_open_time", door), 0, "opening time")
        self.closing = integer(config.get("door_close_time", door), 0, "closing time")
        self.requests = {}
        self.floor_of = {}
        for pid, (release, source, destination) in enumerate(config["requests"], 1):
            integer(release, 0, "request time")
            integer(source, 1, "source")
            integer(destination, 1, "destination")
            if max(source, destination) > floors or source == destination:
                raise ValueError(f"Invalid floors for request {pid}")
            self.requests[pid] = release, source, destination
            self.floor_of[pid] = source
            self.floor_of[-pid] = destination

    def replay(self, car, plan, target=0, record=False):
        """Positive IDs board, negative IDs request a stop at their destination."""
        floor, ready = self.starts[car]
        aboard = set()
        timeline = []
        total = pickup = 0
        i = 0
        while i < len(plan):
            stop = self.floor_of[plan[i]]
            entering = []
            while i < len(plan) and self.floor_of[plan[i]] == stop:
                if plan[i] > 0:
                    entering.append(plan[i])
                i += 1
            exiting = [p for p in aboard if self.floor_of[-p] == stop]
            if not exiting and not entering:
                continue
            aboard.difference_update(exiting)
            if len(aboard) + len(entering) > self.capacity[car]:
                return None
            # Delay opening if needed so all assigned riders have arrived at pickup.
            opened = ready + abs(stop - floor) * self.travel + self.opening
            for p in entering:
                opened = max(opened, self.requests[p][0])
            total += sum(opened - self.requests[p][0] for p in exiting)
            if target in entering:
                pickup = opened
            aboard.update(entering)
            ready = opened + self.closing
            floor = stop
            if record:
                timeline.append((stop, opened, sorted(exiting), entering))
        assert not aboard
        return total, pickup, (floor, ready), timeline

    def best_insert(self, pid, plans, costs, earliest):
        best_key = None
        for car, plan in enumerate(plans):
            for a in range(len(plan) + 1):
                for b in range(a, len(plan) + 1):
                    candidate = plan[:a] + (pid,) + plan[a:b] + (-pid,) + plan[b:]
                    replay = self.replay(car, candidate, target=pid)
                    if replay is None:
                        continue
                    total, pickup, _, _ = replay
                    delta = total - costs[car]
                    key = (pickup, delta) if earliest else (delta, pickup)
                    if best_key is None or key < best_key:
                        best_key = key
                        best = car, candidate, total
        return best  # Appending a direct trip is always feasible.

    def batch(self, ids, passes):
        plans = [()] * len(self.starts)
        costs = [0] * len(plans)
        owners = {}
        for pid in ids:
            car, plan, cost = self.best_insert(pid, plans, costs, earliest=True)
            owners[pid], plans[car], costs[car] = car, plan, cost
        before = sum(costs)
        for _ in range(passes):
            improved = False
            for pid in ids:
                old = owners[pid]
                old_plan, old_cost = plans[old], costs[old]
                plans[old] = tuple(t for t in old_plan if abs(t) != pid)
                reduced = self.replay(old, plans[old])
                if reduced is None:
                    # Removing a shared stop may defer another rider's dropoff.
                    plans[old] = old_plan
                    continue
                costs[old] = reduced[0]
                car, plan, cost = self.best_insert(pid, plans, costs, earliest=False)
                if cost - costs[car] < old_cost - costs[old]:
                    owners[pid], plans[car], costs[car] = car, plan, cost
                    improved = True
                else:
                    plans[old], costs[old] = old_plan, old_cost
            if not improved:
                break
        return plans, before - sum(costs)

    def insertion_routes(self, batch_size, passes):
        ids = sorted(self.requests, key=lambda p: (self.requests[p][0], p))
        routes = [[] for _ in self.starts]
        saved = 0
        for i in range(0, len(ids), batch_size):
            plans, gain = self.batch(ids[i:i + batch_size], passes)
            saved += gain
            for car, plan in enumerate(plans):
                _, _, end, timeline = self.replay(car, plan, record=True)
                routes[car].extend(timeline)
                self.starts[car] = end  # Each car keeps its own clock.
        return routes, saved

    def grouped_routes(self):
        """Assign the oldest unassigned call and share stops with compatible riders."""
        ids = sorted(self.requests, key=lambda p: (self.requests[p][0], p))
        queues = defaultdict(dict)
        for pid in ids:
            _, source, dest = self.requests[pid]
            direction = 1 if dest > source else -1
            queues[source, direction].setdefault(dest, deque()).append(pid)

        routes = [[] for _ in self.starts]
        assigned = set()

        def board(source, direction, anchor, opened, seats):
            # Each destination queue is FIFO. Only take riders released by door-open.
            by_dest = queues.get((source, direction), {})
            riders = []
            for dest in sorted(by_dest, key=lambda f: (abs(f - anchor), direction * f)):
                line = by_dest[dest]
                while line and len(riders) < seats and self.requests[line[0]][0] <= opened:
                    riders.append(line.popleft())
                if not line:
                    del by_dest[dest]
                if len(riders) == seats:
                    break
            assigned.update(riders)
            return riders

        for pid in ids:
            if pid in assigned:
                continue
            release, source, anchor = self.requests[pid]
            direction = 1 if anchor > source else -1
            # Both planners allow an empty car to pre-position for a known request.
            candidates = []
            for car, (floor, ready) in enumerate(self.starts):
                arrival = ready + abs(source - floor) * self.travel + self.opening
                candidates.append((max(release, arrival), arrival, -self.capacity[car], car))
            opened, _, _, car = min(candidates)
            aboard = board(source, direction, anchor, opened, self.capacity[car])
            routes[car].append((source, opened, [], aboard.copy()))
            floor = source
            while aboard:
                targets = [self.floor_of[-p] for p in aboard]
                stop = min(targets) if direction == 1 else max(targets)
                opened += self.closing + abs(floor - stop) * self.travel + self.opening
                exiting = [p for p in aboard if self.floor_of[-p] == stop]
                aboard = [p for p in aboard if self.floor_of[-p] != stop]
                entering = []
                if aboard:
                    # Fill freed seats at this dropoff, without adding a pickup detour.
                    next_targets = [self.floor_of[-p] for p in aboard]
                    anchor = min(next_targets) if direction == 1 else max(next_targets)
                    entering = board(stop, direction, anchor, opened,
                                     self.capacity[car] - len(aboard))
                    aboard.extend(entering)
                routes[car].append((stop, opened, exiting, entering))
                floor = stop
            self.starts[car] = floor, opened + self.closing
        return routes

    def output(self, routes, initial, algorithm, trace):
        ids = sorted(self.requests, key=lambda p: (self.requests[p][0], p))
        elapsed = [0] * len(ids)
        commands = [[] for _ in routes]
        events = []
        if trace:
            events.extend(dict(time=self.requests[p][0], event="request", passenger=p,
                               floor=self.floor_of[p]) for p in ids)
        for car, stops in enumerate(routes):
            floor, now = initial[car]

            def action(cmd, start, duration):
                commands[car].append(cmd)
                if trace:
                    events.append(dict(time=start, event="action_start", elevator=car + 1,
                                       floor=floor, command=cmd, ends_at=start + duration))

            for stop, opened, exiting, entering in stops:
                while floor != stop:
                    step = 1 if stop > floor else -1
                    action("u" if step == 1 else "d", now, self.travel)
                    floor += step
                    now += self.travel
                action("o", opened - self.opening, self.opening)
                for p in exiting:
                    elapsed[p-1] = opened - self.requests[p][0]
                if trace:
                    for name, riders in (("dropoff", exiting), ("pickup", entering)):
                        for p in riders:
                            events.append(dict(time=opened, event=name, elevator=car + 1,
                                               floor=stop, passenger=p))
                action("c", opened, self.closing)
                now = opened + self.closing
        result = dict(algorithm=algorithm, evaluation="total_wait",
                      value=sum(elapsed), request_to_dropoff=elapsed,
                      commands=[" ".join(c) for c in commands])
        if trace:
            result["events"] = sorted(events, key=lambda event: event["time"])
        return result


def summarize(routes, requests):
    wait = elapsed = stops = served = 0
    for route in routes:
        stops += len(route)
        for _, opened, exiting, entering in route:
            wait += sum(opened - requests[p][0] for p in entering)
            elapsed += sum(opened - requests[p][0] for p in exiting)
            served += len(exiting)
    assert served == len(requests)
    return dict(total_request_to_dropoff=elapsed, total_wait_to_pickup=wait,
                stops=stops)


def solve(config, method="best", batch_size=8, passes=1, trace=False):
    integer(batch_size, 1, "batch size")
    integer(passes, 0, "passes")
    methods = ("insertion", "grouped") if method == "best" else (method,)
    comparison = {}
    best_cost = None
    for name in methods:
        planner = Scheduler(config)
        initial = planner.starts.copy()
        start = perf_counter()
        if name == "insertion":
            routes, saved = planner.insertion_routes(batch_size, passes)
        elif name == "grouped":
            routes = planner.grouped_routes()
        else:
            raise ValueError(f"Unknown method: {name}")
        seconds = perf_counter() - start
        stats = summarize(routes, planner.requests)
        comparison[name] = dict(stats, planning_seconds=round(seconds, 6))
        if name == "insertion":
            comparison[name]["within_batch_seconds_saved"] = saved
        cost = stats["total_request_to_dropoff"]
        if best_cost is None or cost < best_cost:
            best_cost = cost
            winner = planner, routes, initial, name
    planner, routes, initial, name = winner
    output = planner.output(routes, initial, name, trace)
    output["comparison"] = comparison
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--method", choices=("best", "insertion", "grouped"), default="best",
                        help="Default: compare both full schedules; ties keep insertion.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    try:
        config = json.loads(args.input.read_text(encoding="utf-8-sig"))
        result = solve(config, args.method, args.batch_size, args.passes, args.trace)
        data = json.dumps(result, indent=2)
        if args.output:
            args.output.write_text(data + "\n", encoding="utf-8")
        else:
            print(data)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
