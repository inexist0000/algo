"""Offline elevator dispatch by bounded-batch insertion and passenger relocation."""
import argparse
import json
from pathlib import Path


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

    def run(self, batch_size, passes, trace):
        ids = sorted(self.requests, key=lambda p: (self.requests[p][0], p))
        routes = [[] for _ in self.starts]
        initial = self.starts.copy()
        saved = 0
        for i in range(0, len(ids), batch_size):
            plans, gain = self.batch(ids[i:i + batch_size], passes)
            saved += gain
            for car, plan in enumerate(plans):
                _, _, end, timeline = self.replay(car, plan, record=True)
                routes[car].extend(timeline)
                self.starts[car] = end  # Each car keeps its own clock.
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
        result = dict(algorithm="batch_insertion_relocation", evaluation="total_wait",
                      value=sum(elapsed), request_to_dropoff=elapsed,
                      commands=[" ".join(c) for c in commands],
                      within_batch_seconds_saved=saved)
        if trace:
            result["events"] = sorted(events, key=lambda event: event["time"])
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    try:
        integer(args.batch_size, 1, "batch size")
        integer(args.passes, 0, "passes")
        config = json.loads(args.input.read_text(encoding="utf-8-sig"))
        result = Scheduler(config).run(args.batch_size, args.passes, args.trace)
        data = json.dumps(result, indent=2)
        if args.output:
            args.output.write_text(data + "\n", encoding="utf-8")
        else:
            print(data)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
