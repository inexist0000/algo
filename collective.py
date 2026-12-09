"""Online collective control with coordinated assignment across elevators."""

from dataclasses import replace
from math import inf


def _batch_pickup(queue, elevator, direction, capacity, select_action, door_time,
                  travel_time, delay, target, pending_ids):
    """Project when the first passenger in the batch can board and how many fit."""
    elapsed = delay
    visited = set()
    while True:
        state = (elevator.floor, elevator.door_open, direction)
        if state in visited:
            return inf, 0
        visited.add(state)
        action = select_action(elevator, queue, capacity, direction)
        if action is None:
            return inf, 0
        if action.command in ("u", "d"):
            direction = 1 if action.command == "u" else -1
            stops = [p.destination for p in elevator.passengers] + [p.source for p in queue]
            steps = min((floor - elevator.floor) * direction for floor in stops
                        if (floor - elevator.floor) * direction > 0)
            elapsed += steps * travel_time
            elevator = replace(elevator, floor=elevator.floor + steps * direction, door_open=False)
            continue

        elapsed += door_time
        if action.command == "c":
            elevator = replace(elevator, door_open=False)
            continue

        floor = elevator.floor
        onboard = tuple(p for p in elevator.passengers if p.destination != floor)
        seats = capacity - len(onboard)
        boarded = [p for p in queue
                   if p.source == floor and action.boarding_direction in (0, p.direction)][:seats]
        if target in boarded:
            return elapsed, sum(p.id in pending_ids for p in boarded)
        if boarded or len(onboard) < len(elevator.passengers):
            visited.clear()
        boarded_ids = {p.id for p in boarded}
        queue = [p for p in queue if p.id not in boarded_ids]
        elevator = replace(elevator, door_open=True, passengers=onboard + tuple(boarded))


def assign_calls(select_action, *, now, elevators, busy_until, directions, waiting,
                 capacity, door_time, travel_time, next_elevators=None, initial=None, **state):
    """Allocate hall calls using the projected completion of each car's current action."""
    assigned = [list(queue) for queue in initial] if initial is not None else [[] for _ in elevators]
    if len(elevators) == 1:
        assigned[0].extend(waiting)
    else:
        projected = next_elevators if next_elevators is not None else elevators
        delays = [end - now if end is not None else 0 for end in busy_until]
        projected_directions = [
            (after.floor > before.floor) - (after.floor < before.floor) or direction
            for before, after, direction in zip(elevators, projected, directions)
        ]
        calls = {}
        for passenger in waiting:
            calls.setdefault((passenger.source, passenger.direction), []).append(passenger)

        for group in calls.values():
            while group:
                pending_ids = {p.id for p in group}
                estimates = [
                    _batch_pickup(queue + group, elevator, direction, capacity, select_action,
                                  door_time, travel_time, delay, group[0], pending_ids)
                    for queue, elevator, direction, delay in
                    zip(assigned, projected, projected_directions, delays)
                ]
                car = min(range(len(elevators)),
                          key=lambda index: (estimates[index][0], len(assigned[index]), index))
                seats = max(1, estimates[car][1])
                assigned[car].extend(group[:seats])
                group = group[seats:]

    return assigned


def dispatch(select_action, *, elevators, ready, directions, capacity, ready_action=None,
             defer_boarding=False, **state):
    """Allocate released hall calls by pickup ETA and send one action per ready car."""
    assigned = assign_calls(select_action, elevators=elevators, directions=directions,
                            capacity=capacity, **state)
    ready_action = select_action if ready_action is None else ready_action
    actions = {}
    for car_id in ready:
        index = car_id - 1
        elevator = elevators[index]
        queue = assigned[index]
        action = ready_action(elevator, queue, capacity, directions[index])
        if not defer_boarding and action is not None and action.command == "o":
            remaining = sum(p.destination != elevator.floor for p in elevator.passengers)
            boarding = tuple(p.id for p in queue if p.source == elevator.floor
                             and action.boarding_direction in (0, p.direction))
            action = replace(action, pickup_ids=boarding[:capacity - remaining])
        actions[car_id] = action
    return actions


def decide(**state):
    """Policy entry point for benchmark.py."""
    from elevator import collective

    return dispatch(collective, defer_boarding=True, **state)
