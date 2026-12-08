"""Online RMS policy entry point for the elevator simulators."""

from elevator import BruteForce5, brute_force5

decide = brute_force5.decide


def build_policy(settings):
    return BruteForce5(settings.get("search_depth", brute_force5.depth)).decide
