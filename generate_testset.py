"""Generate a reproducible office day. Times are seconds after 08:00."""
import argparse
import json
import random
from collections import Counter
from itertools import groupby
from pathlib import Path

FLOORS, BIN = 10, 300
# Weights for successive 5-minute bins. Times and rates are scenario settings.
MORNING = [1, 2, 3, 4, 6, 9, 12, 15, 18, 16, 9, 5]
EVENING = [1, 2, 4, 4, 18, 12, 8, 7, 18, 5, 3, 2]  # Crites & Barto, Table 1
UP_ODDS_RATIO = 3.22  # Eves (2020), Study 1; applied to busy interfloor trips
DOWN_LIFT_PROB = 0.5
# Peters, Smith & Evans (2011), sections 4.1-4.2, incoming/outgoing/interfloor.
TARGETS = {"morning": (0.85, 0.10, 0.05), "lunch": (0.45, 0.45, 0.10)}
SEARCH_WINDOWS = {"morning": (0, 90 * 60), "lunch": (175 * 60, 360 * 60)}
# The study does not specify the frequency of exceptional days. Model assumption:
LUNCH_HEAVIER_CHANCE = 0.80


def sample_time(rng, start_minutes, weights):
    slot = rng.choices(range(len(weights)), weights=weights)[0]
    return start_minutes * 60 + slot * BIN + rng.randrange(BIN)


def other_office(rng, floor):
    return rng.choice([f for f in range(2, FLOORS + 1) if f != floor])


def make_trips(rng, employees, concentrated_lunch):
    people = list(range(1, employees + 1))
    rng.shuffle(people)
    trips = []

    def add(person, phase, time, origin, destination, party=None):
        trips.append(dict(person=person, phase=phase, time=time, origin=origin,
                          destination=destination, party=party))

    team = 0
    while people:
        team += 1
        sizes = [s for s in range(2, min(5, len(people)) + 1) if len(people) - s != 1]
        size = rng.choice(sizes) if sizes else 1
        floor = rng.randint(2, FLOORS)
        # Early teams return as late teams leave. Both spend exactly 60 min away
        # measured from departure request to return request. Variable start times
        # allow this overlap without shortening anyone's lunch.
        early = team % 2 == 1
        weights = [1, 2, 3, 4, 4, 3, 2, 1] if concentrated_lunch else [1] * 12
        start = 180 if early else 240  # 11:00 or 12:00
        lunch = sample_time(rng, start, weights)
        back = lunch + 3600
        for _ in range(size):
            person = people.pop()
            arrival = sample_time(rng, 0, MORNING)
            add(person, "morning", arrival, 1, floor)
            add(person, "evening", sample_time(rng, 540, EVENING), floor, 1)
            # Some employees make a short trip after they have reached their desks.
            draw = rng.random()
            leave = arrival + rng.randint(3, 8) * 60
            finish = leave + rng.randint(4, 10) * 60
            if draw < 0.15:
                add(person, "morning_lobby_out", leave, floor, 1)
                add(person, "morning_lobby_back", finish, 1, floor)
            elif draw < 0.21:
                other = other_office(rng, floor)
                add(person, "morning_office_out", leave, floor, other)
                add(person, "morning_office_back", finish, other, floor)
            if rng.random() < 0.40:
                other = other_office(rng, floor)
                visit = sample_time(rng, 120, [1, 2, 6, 2, 1])
                add(person, "office_visit", visit, floor, other)
                add(person, "office_return", visit + rng.randint(10, 26) * 60, other, floor)
            add(person, "lunch_out", lunch, floor, 1, team)
            add(person, "lunch_back", back, 1, floor, team)
            # Midday meetings take place after an early team's return or
            # before a late team's lunch. Staff always return to their own floor.
            if rng.random() < 0.15:
                other = other_office(rng, floor)
                visit = back + rng.randint(2, 5) * 60 if early else lunch - rng.randint(8, 12) * 60
                add(person, "midday_office_out", visit, floor, other)
                add(person, "midday_office_back", visit + rng.randint(3, 6) * 60, other, floor)
    return trips


def choose_modes(trips, rng, busy_threshold):
    demand = Counter(t["time"] // BIN for t in trips)
    p = DOWN_LIFT_PROB
    p_up = UP_ODDS_RATIO * p / (1 - p + UP_ODDS_RATIO * p)

    def leg(t):
        return (t["time"], t["phase"], t["party"] or t["person"])

    trips.sort(key=leg)
    for _, rows in groupby(trips, key=leg):
        members = list(rows)
        t = members[0]
        busy = demand[t["time"] // BIN] >= busy_threshold
        delta = t["destination"] - t["origin"]
        walk = False
        if busy and min(t["origin"], t["destination"]) > 1:
            walk = rng.random() >= (p_up if delta > 0 else p)
        elif busy and t["phase"] not in ("morning", "evening") and -5 <= delta <= 2:
            walk = rng.random() < 0.5
        for member in members:
            member.update(mode="stairs" if walk else "elevator", busy=busy)


def peak_counts(bins, start, end):
    # Count elevator passengers, including simultaneous teammates individually.
    # Select the busiest clock-aligned five minutes; first interval wins ties.
    slots = range(start // BIN, end // BIN)
    peak = max(slots, key=lambda slot: sum(bins.get(slot, ())))
    counts = bins.get(peak, [0, 0, 0])
    return dict(start_second=peak * BIN, passengers=sum(counts),
                incoming=counts[0], outgoing=counts[1], interfloor=counts[2])


def measure(trips):
    bins = {}
    for t in trips:
        if t["mode"] == "elevator":
            counts = bins.setdefault(t["time"] // BIN, [0, 0, 0])
            direction = 0 if t["origin"] == 1 else 1 if t["destination"] == 1 else 2
            counts[direction] += 1
    return {name: peak_counts(bins, *window) for name, window in SEARCH_WINDOWS.items()}


def fit_error(peaks):
    total = 0
    for name, target in TARGETS.items():
        peak = peaks[name]
        n = max(peak["passengers"], 1)
        total += sum(abs(peak[k] / n - share)
                     for k, share in zip(("incoming", "outgoing", "interfloor"), target))
    return total


def generate(seed=42, employees=100):
    if employees < 1:
        raise ValueError("employees must be positive")
    rng = random.Random(seed)
    typical = rng.random() < LUNCH_HEAVIER_CHANCE
    busy_threshold = max(2, round(employees * 0.08))
    # Select a representative synthetic day. Target shares describe elevator
    # use, so assess them after the stair choices. Never edit individual counts.
    best_key = None
    for _ in range(1200):
        trips = make_trips(rng, employees, typical)
        choose_modes(trips, rng, busy_threshold)
        peaks = measure(trips)
        lunch_heavier = peaks["lunch"]["passengers"] > peaks["morning"]["passengers"]
        key = (lunch_heavier != typical, fit_error(peaks))
        if best_key is None or key < best_key:
            best_key, best_trips, best_peaks = key, trips, peaks
        if key == (False, 0):
            break
    requests = [[t["time"], t["origin"], t["destination"]]
                for t in best_trips if t["mode"] == "elevator"]
    return dict(floors=FLOORS, elevators=4, capacity=8, door_time=1, travel_time_per_floor=1,
                employees=employees, seed=seed, time_origin="08:00", busy_threshold_per_5min=busy_threshold,
                peak_window_seconds=BIN, measured_peaks=best_peaks, requests=requests, trips=best_trips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--employees", "-n", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.employees < 1:
        parser.error("--employees must be positive")
    data = generate(args.seed, args.employees)
    output = args.output or Path(f"requests_{args.employees}.json")
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(output, data["measured_peaks"])
