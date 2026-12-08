"""Benchmark offline branch-and-bound with live-state Collective2 allocation."""

from multiprocessing import freeze_support

from brute_force4 import main


if __name__ == "__main__":
    freeze_support()
    main(algorithm="brute_force4_1")
