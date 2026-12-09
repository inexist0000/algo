"""Online stop search with route-cost assignment and no future requests."""

from time import monotonic

from branch_and_bound_e1 import FleetStopSearch
from fleet_assignment import assign_by_route_cost


def make_search(config, seconds):
    deadline = monotonic() + seconds

    def start_car_search():
        nonlocal deadline
        deadline = monotonic() + seconds

    return FleetStopSearch(
        config={"search_depth": config.get("search_depth", 3), "lookahead_seconds": 0},
        requests=(),
        should_stop=lambda: monotonic() >= deadline,
        assign=assign_by_route_cost,
        start_car_search=start_car_search,
    )


def benchmark_decide(config, step_seconds):
    return make_search(config, step_seconds).decide, "rms"
