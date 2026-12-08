"""Compare budgeted offline Brute Force 4 with Collective2."""

import argparse
import csv
import fnmatch
import hashlib
import json
import math
import multiprocessing as mp
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import monotonic

from benchmark import (
    BASELINE, DEFAULT_REQUEST_DIR, DEFAULT_RESULTS_DIR, Score, case_specs,
    comparison_record, find_cached_result, load_case, result_file, run_or_load, write_json,
)
from elevator import ALGORITHMS, brute_force4, result_payload, simulate


def search_cars(connection, config, groups, pending, deadline):
    with connection:
        for offset, index in enumerate(pending):
            ids = groups[index]
            now = monotonic()
            end = now + max(0, deadline - now) / (len(pending) - offset)
            single = dict(config, elevators=1, requests=[config["requests"][pid - 1] for pid in ids])
            try:
                result = simulate(single, brute_force4, evaluation="rms", should_stop=lambda: monotonic() >= end)
                connection.send((index, result_payload(result, "brute_force4", "rms", trace=True), None))
            except (ValueError, IndexError, KeyError) as error:
                connection.send((index, None, str(error)))


def optimize(config, baseline, seconds):
    groups = [[] for _ in baseline["commands"]]
    for event in baseline["events"]:
        if event["event"] == "pickup":
            groups[event["elevator"] - 1].append(event["passenger"])
    for ids in groups:
        ids.sort()
    elapsed = baseline["request_to_dropoff"].copy()
    commands = baseline["commands"].copy()
    events = [[] for _ in groups]
    released = []
    for event in baseline["events"]:
        if event["event"] == "request":
            released.append(event)
        else:
            events[event["elevator"] - 1].append(event)

    completed = set(baseline.get("completed_cars", []))
    completed.update(i for i, ids in enumerate(groups) if not ids)
    pending = [i for i in range(len(groups)) if i not in completed]
    improved = 0
    errors = []
    start = monotonic()
    deadline = start + seconds
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    worker = context.Process(target=search_cars, args=(child, config, groups, pending, deadline))
    with parent:
        worker.start()
        child.close()
        try:
            while True:
                try:
                    if not parent.poll(max(0, deadline + 3 - monotonic())):
                        break
                    index, result, error = parent.recv()
                except (EOFError, BrokenPipeError):
                    break
                if error is not None:
                    errors.append(f"car {index + 1}: {error}")
                    continue
                ids = groups[index]
                times = result["request_to_dropoff"]
                if len(times) != len(ids):
                    errors.append(f"car {index + 1}: incomplete replay")
                    continue
                if result["search_complete"]:
                    completed.add(index)
                if sum(t * t for t in times) >= sum(elapsed[pid - 1] ** 2 for pid in ids):
                    continue
                for pid, value in zip(ids, times):
                    elapsed[pid - 1] = value
                commands[index] = result["commands"][0]
                events[index] = [
                    dict(event, elevator=index + 1, passenger=ids[event["passenger"] - 1])
                    if "passenger" in event else dict(event, elevator=index + 1)
                    for event in result["events"] if event["event"] != "request"
                ]
                improved += 1
        finally:
            worker.join(0)
            if worker.is_alive():
                worker.kill()
                worker.join()
            worker.close()

    merged = released + [event for stream in events for event in stream]
    merged.sort(key=lambda event: (event["time"], event["event"] != "request",
                                   event["event"] == "action_start"))
    payload = dict(algorithm="brute_force4", evaluation="rms", value=math.sqrt(mean(t * t for t in elapsed)),
                   request_to_dropoff=elapsed, commands=commands, events=merged, optimal=False,
                   case_time_limit_s=seconds, search_elapsed_s=monotonic() - start,
                   improved_cars=improved, search_errors=errors, offline=True,
                   completed_cars=sorted(completed), search_complete=len(completed) == len(groups))
    return payload, score_trace(config, payload)


def score_trace(config, payload):
    elapsed = payload["request_to_dropoff"]
    score = Score(total_s=sum(elapsed), mean_s=mean(elapsed),
                  rms_s=math.sqrt(mean(t * t for t in elapsed)), max_s=max(elapsed))
    loads = [0] * config.get("elevators", 1)
    score.full_stops = 0
    for event in payload["events"]:
        if event["event"] == "pickup":
            car = event["elevator"] - 1
            loads[car] += 1
            score.full_stops += loads[car] == config["capacity"]
        elif event["event"] == "dropoff":
            loads[event["elevator"] - 1] -= 1
    return score


def optimize_fleet(config, seconds, algorithm="brute_force4_1"):
    start = monotonic()
    deadline = start + seconds
    last_release = max(row[0] for row in config["requests"])
    trip = 2 * config["floors"] * config.get("travel_time_per_floor", 1) + 4 * config.get("door_time", 1)
    result = simulate(config, ALGORITHMS[algorithm], evaluation="rms",
                      should_stop=lambda: monotonic() >= deadline,
                      max_simulation_time=last_release + 2 * len(config["requests"]) * trip)
    payload = result_payload(result, algorithm, "rms", trace=True)
    payload.update(case_time_limit_s=seconds, search_elapsed_s=monotonic() - start,
                   search_errors=[], offline=True)
    return payload, score_trace(config, payload)


def search_cache_key(config, seconds):
    inputs = json.dumps([config, float(seconds)], sort_keys=True).encode()
    return hashlib.sha256(inputs).hexdigest()[:16]


def main(*, algorithm="brute_force4"):
    dynamic = algorithm != "brute_force4"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-time-limit", type=float, default=30)
    parser.add_argument("--jobs", type=int, default=1, help="Maximum concurrent cases.")
    parser.add_argument("--case", default="*", help="Run only case names matching this glob")
    parser.add_argument("--retry-time-limit", type=float, help="Retry only unfinished cases after the first pass.")
    parser.add_argument("--compare-csv", type=Path, default=Path(f"{algorithm}_rms_comparison.csv"))
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--refresh", action="store_true", help="Recompute saved results for this algorithm.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if not math.isfinite(args.case_time_limit) or args.case_time_limit <= 0:
        parser.error("--case-time-limit must be positive and finite")

    if args.retry_time_limit is not None and (
        not math.isfinite(args.retry_time_limit) or args.retry_time_limit <= args.case_time_limit
    ):
        parser.error("--retry-time-limit must be finite and exceed --case-time-limit")

    defaults = Namespace(suite="all", floors=(8, 20, 50), elevators=(1, 3, 4), seed=42)
    specs = [spec for spec in case_specs(defaults) if fnmatch.fnmatchcase(spec.name, args.case)]
    if not specs:
        parser.error("No matching cases")
    baseline_args = Namespace(results_dir=DEFAULT_RESULTS_DIR, decision_timeout=2,
                              refresh=False, saved_only=False)
    args.compare_csv.parent.mkdir(parents=True, exist_ok=True)
    def run_case(spec, seconds, first_pass, fleet_workers):
        case = load_case(spec, DEFAULT_REQUEST_DIR)
        base_score, _ = run_or_load(case, BASELINE, None, baseline_args, None)
        if base_score.status != "ok":
            parser.error(f"Collective2 has no complete result for {case.name}")
        baseline = json.loads(Path(base_score.trace_file).read_text(encoding="utf-8"))
        config = case.config
        previous = first_pass[case.name] if first_pass else None
        key = search_cache_key(config, seconds)
        preferred = result_file(args.results_dir / algorithm, case.name, algorithm, f"{seconds:g}s")
        seed = json.loads(previous.read_text(encoding="utf-8")) if previous else baseline
        if seed.get("search_complete"):
            output, payload = previous, seed
        else:
            output, payload = find_cached_result(preferred, key)
        reused = payload is not None and (not args.refresh or output == previous)
        if reused:
            score = Score(**payload["score"])
        else:
            if dynamic and config["elevators"] > 1:
                payload, score = fleet_workers.submit(optimize_fleet, config, seconds, algorithm).result()
            else:
                payload, score = optimize(config, seed, seconds)
            payload.update(algorithm=algorithm, case=case.name, request_file=str(case.request_file.resolve()),
                           score=asdict(score), cache_key=key)
            write_json(output, payload)
        score.trace_file = str(output.resolve())
        dimensions = dict(
            case=case.name, request_file=str(case.request_file.resolve()),
            suite=case.suite, seed=case.seed, floors=config["floors"],
            elevators=config["elevators"], capacity=config["capacity"],
            passengers=case.passengers, floor_pattern=case.floor_pattern,
            arrival_pattern=case.arrival_pattern, density=config.get("density", ""),
            case_time_limit_s=payload["case_time_limit_s"],
            search_elapsed_s=payload["search_elapsed_s"],
            search_complete=payload["search_complete"],
            completed_cars=len(payload["completed_cars"]) if "completed_cars" in payload else "",
            search_errors="; ".join(payload["search_errors"]),
            improved_cars=payload.get("improved_cars", ""), offline=True,
        )
        row = comparison_record(dimensions, algorithm, base_score, score)
        return row, output, reused

    def run_pass(csv_path, seconds, first_pass=None):
        passes = {}
        with csv_path.open("w", encoding="utf-8", newline="") as csv_file, \
                ThreadPoolExecutor(max_workers=args.jobs) as executor, \
                ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as fleet_workers:
            writer = None
            rows = executor.map(lambda spec: run_case(spec, seconds, first_pass, fleet_workers), specs)
            for index, (row, output, reused) in enumerate(rows, 1):
                passes[row["case"]] = output
                if writer is None:
                    writer = csv.DictWriter(csv_file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                csv_file.flush()
                status = "completed" if row["search_complete"] else "unfinished"
                print(f"[{index}/{len(specs)}] {row['case']}: RMS delta {row['delta_rms_s']} s"
                      f" ({status}, {'cached' if reused else 'saved'})", flush=True)
        print(f"Saved {csv_path}", flush=True)
        return passes

    first = run_pass(args.compare_csv, args.case_time_limit)
    if args.retry_time_limit is not None:
        final_csv = args.compare_csv.with_stem(args.compare_csv.stem + "_final")
        run_pass(final_csv, args.retry_time_limit, first)


if __name__ == "__main__":
    mp.freeze_support()
    main()
