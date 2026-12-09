"""Offline stop search with fleet assignment."""

from fleet_assignment import assign_by_route_cost
from branch_and_bound_e1 import FleetStopSearch, brute_force4


def brute_force4_2(config, requests, floors, capacity, door_time, travel_time, evaluation,
                   *, on_improvement=None, should_stop=None):
    """Use the original stop search for a single-car 4-2 run."""
    return brute_force4(config, requests, floors, capacity, door_time, travel_time, evaluation,
                        on_improvement=on_improvement, should_stop=should_stop)


def make_fleet_search(config, requests, should_stop):
    return FleetStopSearch(config, requests, should_stop, assign_by_route_cost)


offline_algorithm = brute_force4_2
