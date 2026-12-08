"""Generate matched-size benchmark inputs from published elevator surveys."""

PETERS = "https://download.peters-research.com/library/Measuring_and_Simulating_Elevator_Passengers_in_Existing_Buildings.pdf"
KUUSINEN = "https://doi.org/10.1177/0143624411427459"
CRITES = "https://proceedings.neurips.cc/paper_files/paper/1995/file/390e982518a50e280d8e2b535462ec1f-Paper.pdf"
PROFILE_BUILDINGS = {
    "peters_evans_office": dict(floors=20, elevators=3, capacity=12, door_time=1, travel_time_per_floor=1),
    "kuusinen_office_lunch": dict(floors=16, elevators=4, capacity=12, door_time=1, travel_time_per_floor=1),
    "crites_barto_down_peak": dict(floors=10, elevators=4, capacity=20, door_time=4, travel_time_per_floor=1),
}

# Peters & Evans, 08:45-09:20. Relative demand and three trip shares per five minutes.
PETERS_BINS = (
    (5.2, 90.2, 6.6, 3.1), (6.1, 94.6, 2.3, 3.1), (6.4, 90.4, 6.5, 3.1),
    (7.4, 91.2, 5.6, 3.1), (6.1, 83.2, 13.7, 3.1), (4.9, 80.0, 16.8, 3.1),
    (5.2, 90.2, 6.6, 3.1),
)
# Kuusinen et al., 11:00-13:00. Rows count observed groups of each size.
KUUSINEN_COUNTS = (
    ((4, 8, 14, 11, 9, 12, 5, 13), (0, 2, 6, 7, 4, 2, 1, 0),
     (0, 0, 0, 4, 1, 2, 1, 3), (0, 0, 0, 1, 0, 0, 2, 0), (0, 0, 0, 0, 0, 1, 0, 0)),
    ((4, 2, 2, 3, 6, 1, 4, 6), (1, 0, 0, 1, 2, 1, 2, 0),
     (0, 0, 0, 0, 0, 0, 0, 1), (0, 0, 0, 0, 1, 0, 0, 0), (0, 0, 0, 0, 0, 0, 0, 0)),
)
CRITES_RATES = (1, 2, 4, 4, 18, 12, 8, 7, 18, 5, 3, 2)


TRAFFIC_SHARES = {
    "morning": (91.2, 5.6, 3.1),
    "evening": (14.6, 79.9, 5.5),
    "mixed": (44.9, 53.8, 1.3),
}


def directional_trip(floors, shares, rng):
    upper = range(2, floors + 1)
    direction = rng.choices(range(3), weights=shares)[0]
    if direction == 2 and len(upper) >= 2:
        return rng.sample(upper, 2)
    floor = rng.choice(upper)
    return (floor, 1) if direction == 1 else (1, floor)


def sampled_profile(name, rng):
    """Expand published aggregate data into consistently seeded requests."""
    config = dict(PROFILE_BUILDINGS[name])
    floors = config["floors"]
    requests = []
    if name == "peters_evans_office":
        for window, (rate, *shares) in enumerate(PETERS_BINS):
            for _ in range(round(1442 * rate / 100)):
                origin, destination = directional_trip(floors, shares, rng)
                requests.append([window * 300 + rng.randrange(300), origin, destination])
        sources = [f"{PETERS} (Table 2; observed population in section 6)"]
        assumptions = "The benchmark models a 20-floor, 3-car building. Times within bins and upper floors are sampled."
    elif name == "kuusinen_office_lunch":
        for origin, sizes in enumerate(KUUSINEN_COUNTS, 1):
            for size, intervals in enumerate(sizes, 1):
                for window, group_count in enumerate(intervals):
                    for _ in range(group_count):
                        second = window * 900 + rng.randrange(900)
                        destination = rng.randint(3, floors)
                        requests.extend([[second, origin, destination] for _ in range(size)])
        sources = [f"{KUUSINEN} (Table 3, both entrance floors)"]
        assumptions = "Observed group counts and sizes are retained. Times and destinations are sampled, car capacity is assumed."
    else:
        for origin in range(2, floors + 1):
            for window, count in enumerate(CRITES_RATES):
                for _ in range(count):
                    requests.append([window * 300 + rng.randrange(300), origin, 1])
        sources = [f"{CRITES} (Table 1 and simulation settings)"]
        assumptions = "Per-floor mean arrivals are used as counts. The benchmark includes lobby traffic and approximates stop and travel times."
    config["profile"] = dict(sources=sources, name=name, type="synthetic_from_published_profile",
                             assumptions=assumptions)
    config["requests"] = sorted(requests)
    return config
