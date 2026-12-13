"""Online RMS policy for the algo project. Place this file beside elevator.py."""
import argparse
import json
from pathlib import Path

from elevator import Action, result_payload, simulate


class Planner:
    def __init__(self, passengers, capacity, door, travel):
        self.floor = {}
        self.release = {}
        for p in passengers:
            self.floor[p.id] = p.source
            self.floor[-p.id] = p.destination
            self.release[p.id] = p.time
        self.capacity = capacity
        self.door = door
        self.travel = travel

    def replay(self, start, plan, record=False):
        """Forecast service from the projected end of the action in progress."""
        floor, time, riders = start
        aboard = set(riders)
        cost = 0
        stops = []
        i = 0
        while i < len(plan):
            target = self.floor[plan[i]]
            entering = []
            while i < len(plan) and self.floor[plan[i]] == target:
                if plan[i] > 0:
                    entering.append(plan[i])
                i += 1
            leaving = [pid for pid in aboard if self.floor[-pid] == target]
            if not entering and not leaving:
                continue
            aboard.difference_update(leaving)
            if len(aboard) + len(entering) > self.capacity:
                return None
            opened = time + abs(target - floor) * self.travel + self.door
            cost += sum((opened - self.release[pid]) ** 2 for pid in leaving)
            aboard.update(entering)
            if record:
                stops.append((target, tuple(entering)))
            floor, time = target, opened + self.door
        return cost, (floor, time, ()), stops

    def insert(self, pid, starts, plans, costs):
        best = None
        for car, route in enumerate(plans):
            for i in range(len(route) + 1):
                for j in range(i, len(route) + 1):
                    trial = route[:i] + (pid,) + route[i:j] + (-pid,) + route[j:]
                    result = self.replay(starts[car], trial)
                    if result is None:
                        continue
                    delta = result[0] - costs[car]
                    if best is None or delta < best[0]:
                        best = delta, car, trial, result[0]
        return best

    def make_routes(self, starts, waiting, batch_size, passes):
        routes = [[] for _ in starts]
        # Seed mandatory dropoffs in nearest-destination order. Insertions can
        # cause an earlier dropoff when an intermediate stop serves that floor.
        plans = []
        for floor, _, onboard in starts:
            remaining = set(onboard)
            order = []
            while remaining:
                pid = min(remaining, key=lambda p: (abs(self.floor[-p] - floor), p))
                order.append(-pid)
                floor = self.floor[-pid]
                remaining.remove(pid)
            plans.append(tuple(order))
        ids = [p.id for p in sorted(waiting, key=lambda p: (p.time, p.id))]
        for offset in range(0, max(1, len(ids)), batch_size):
            batch = ids[offset:offset + batch_size]
            costs = [self.replay(s, r)[0] for s, r in zip(starts, plans)]
            owners = {}
            for pid in batch:
                _, car, route, cost = self.insert(pid, starts, plans, costs)
                owners[pid], plans[car], costs[car] = car, route, cost
            for _ in range(passes):
                improved = False
                for pid in batch:
                    old = owners[pid]
                    previous, old_cost = plans[old], costs[old]
                    plans[old] = tuple(k for k in previous if abs(k) != pid)
                    reduced = self.replay(starts[old], plans[old])
                    if reduced is not None:
                        costs[old] = reduced[0]
                        delta, car, route, cost = self.insert(pid, starts, plans, costs)
                        if delta < old_cost - costs[old]:
                            owners[pid], plans[car], costs[car] = car, route, cost
                            improved = True
                            continue
                    plans[old], costs[old] = previous, old_cost
                if not improved:
                    break
            for car, route in enumerate(plans):
                _, starts[car], stops = self.replay(starts[car], route, record=True)
                routes[car].extend(stops)
            plans = [() for _ in starts]
        return routes


class OnlinePolicy:
    def __init__(self, batch_size=8, passes=1):
        if batch_size < 1 or passes < 0:
            raise ValueError("batch_size must be positive and passes nonnegative")
        self.batch_size = batch_size
        self.passes = passes
        self.expected = None
        self.routes = []

    def decide(self, *, now, elevators, next_elevators, ready, busy_until, waiting,
               capacity, door_time, travel_time, **state):
        # The simulator projects already-started pickups, dropoffs and moves.
        # Waiting excludes passengers already reserved by an opening car.
        pending = {p.id for p in waiting}
        onboard = [{p.id for p in e.passengers} for e in next_elevators]
        if now == 0 or (pending, onboard) != self.expected:
            known = list(waiting)
            starts = []
            for car, end in zip(next_elevators, busy_until):
                known.extend(car.passengers)
                t = now if end is None else end
                starts.append((car.floor, t + door_time * car.door_open,
                               tuple(p.id for p in car.passengers)))
            self.routes = Planner(known, capacity, door_time, travel_time).make_routes(
                starts, waiting, self.batch_size, self.passes)
        actions = {}
        for car_id in ready:
            i = car_id - 1
            car = elevators[i]
            if car.door_open:
                actions[car_id] = Action("c")
            elif self.routes[i]:
                floor, pickup = self.routes[i][0]
                if floor != car.floor:
                    actions[car_id] = Action("u" if floor > car.floor else "d")
                else:
                    self.routes[i].pop(0)
                    actions[car_id] = Action("o", pickup_ids=pickup)
                    pending.difference_update(pickup)
                    onboard[i].difference_update(p.id for p in car.passengers
                                                 if p.destination == floor)
                    onboard[i].update(pickup)
        self.expected = pending, onboard
        return actions


# benchmark.py loads one module per policy worker.
decide = OnlinePolicy().decide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    try:
        config = json.loads(args.input.read_text(encoding="utf-8-sig"))
        policy = OnlinePolicy(args.batch_size, args.passes)
        result = simulate(config, None, decide=policy.decide, evaluation="rms")
        payload = result_payload(result, "heuristic_online", "rms", trace=args.trace)
        data = json.dumps(payload, indent=2)
        if args.output:
            args.output.write_text(data + "\n", encoding="utf-8")
        else:
            print(data)
    except (ValueError, OSError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
