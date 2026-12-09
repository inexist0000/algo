"""Allocate elevator calls by estimated increase in squared drop-off times."""

from collections import defaultdict, deque


def route_cost(car, ready, requests, capacity, door_time, travel_time):
    """Roll out nearest service stops, respecting release times and capacity."""
    pending = deque(sorted(requests, key=lambda request: (request.time, request.id)))
    waiting = {}
    destinations = defaultdict(list)
    for request in car.passengers:
        destinations[request.destination].append(request)

    count = len(car.passengers)
    floor = car.floor
    cost = 0
    if car.door_open:
        ready += door_time

    def release(now):
        while pending and pending[0].time <= now:
            request = pending.popleft()
            waiting.setdefault(request.source, deque()).append(request)

    while pending or waiting or destinations:
        release(ready)
        stops = destinations.keys() | waiting.keys() if count < capacity else destinations.keys()
        if not stops:
            ready = max(ready, pending[0].time)
            continue

        target = min(stops, key=lambda f: (abs(f - floor), f not in destinations, f))
        opened = ready + abs(target - floor) * travel_time + door_time
        floor = target
        release(opened)
        dropped = destinations.pop(floor, ())
        count -= len(dropped)
        cost += sum((opened - request.time) ** 2 for request in dropped)

        queue = waiting.get(floor)
        if queue:
            for _ in range(min(capacity - count, len(queue))):
                request = queue.popleft()
                destinations[request.destination].append(request)
                count += 1
            if not queue:
                del waiting[floor]
        ready = opened + door_time

    return cost


def assign_by_route_cost(*, now, elevators, busy_until, waiting, capacity, door_time,
                         travel_time, next_elevators=None, initial=None, **state):
    """Use one baseline forecast per car and refresh only its accepted assignments."""
    assigned = [list(queue) for queue in initial] if initial is not None else [[] for _ in elevators]
    if not waiting:
        return assigned

    projected = next_elevators if next_elevators is not None else elevators
    starts = [now if end is None else end for end in busy_until]

    def predict(index, requests):
        return route_cost(projected[index], starts[index], requests, capacity, door_time, travel_time)

    costs = [predict(index, queue) for index, queue in enumerate(assigned)]
    groups = {}
    for request in waiting:
        groups.setdefault((request.time, request.source, request.destination), []).append(request)
    for group in groups.values():
        for start in range(0, len(group), capacity):
            batch = group[start:start + capacity]
            estimates = [predict(index, queue + batch) for index, queue in enumerate(assigned)]
            car = min(range(len(assigned)),
                      key=lambda i: (estimates[i] - costs[i], len(assigned[i]), i))
            assigned[car].extend(batch)
            costs[car] = estimates[car]
    return assigned
