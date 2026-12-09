"""Classic elevator control with idle cars returning to the first floor."""

from collective import dispatch
from elevator import Action, collective


def return_to_first_floor(elevator, waiting, capacity, previous):
    if not waiting and not elevator.passengers and not elevator.door_open and elevator.floor > 1:
        return Action("d")
    return collective(elevator, waiting, capacity, previous)


def decide(**state):
    return dispatch(
        collective, ready_action=return_to_first_floor, defer_boarding=True, **state
    )
