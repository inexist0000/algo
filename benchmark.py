"""Compare online elevator policies on the same request streams.

Run: python benchmark.py [policy.py ...] --csv results.csv --trace-dir replays
With one policy, compare it with Classic. With two, compare the second
policy with the first. Defaults are 108 matrix cases and three survey-based
cases. Four-car matrix cases reuse the three-car requests verbatim.
Append actual request JSONs with --actual-requests-dir or --actual-input.
Use --suite random for only the matrix's random cases. Each completed run is
saved as a replay-compatible JSON under benchmark_results/ and reused.
Use --export-requests to generate input JSON files without benchmarking.

Run a single policy on every file in --requests-dir:
    python benchmark.py policy.py --step-seconds 30
    python benchmark.py policy.py --case-seconds 300
Batch policies can expose benchmark_decide(config, step_seconds) returning
(decide, evaluation) to implement their own per-step search limit.

A policy module exposes decide(**state) -> dict[int, Action | None].
state has now, elevators, ready, busy_until, directions, waiting, capacity,
floors, door_time and travel_time. Car IDs in ready and the result start at 1.
The three per-car tuples are indexed by car_id - 1. For a busy car, the
reported elevator state is the state before its current action completes. The
optional next_elevators tuple projects its current action, including reserved pickups.

Use elevator.Action("u"/"d"/"o"/"c"/"w") to move one floor, open, close or
wait one second. Omit a car to park it until the next event (doors must be
closed). For "o", pickup_ids=(...) picks exact IDs from waiting, () picks
nobody, and None enables automatic boarding. Dropoff is always automatic.
"""

import argparse
import ast
import csv
import hashlib
import inspect
import itertools
import json
import math
import multiprocessing as mp
import os
import random
import sys
from dataclasses import asdict, dataclass
from glob import escape
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from time import perf_counter

from benchmark_profiles import PROFILE_BUILDINGS, TRAFFIC_SHARES, directional_trip, sampled_profile
from elevator import Action, classic, load_policy_file, nearest_stop_action, result_payload, simulate


ELEVATOR_COUNTS = (1, 3, 4)
CAPACITY = 12
BASELINE = "classic"
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_REQUEST_DIR = PROJECT_DIR / "benchmark_density_requests"
DEFAULT_RESULTS_DIR = PROJECT_DIR / "benchmark_results"
DEFAULT_ACTUAL_DIR = PROJECT_DIR / "benchmark_actual_requests"
DENSITIES = ("low", "high", "saturated")
PATTERNS = ("random", "morning", "evening", "mixed")
METRICS = (("mean_s", "Mean"), ("rms_s", "RMS"), ("max_s", "Max"))


def fallback_decision(*, elevators, waiting, ready, **state):
    return {car: nearest_stop_action(elevators[car - 1], waiting) for car in ready}


def policy_worker(connection, path, batch_config, step_seconds):
    with connection:
        try:
            evaluation = "total_wait"
            internal_step_limit = False
            if path == BASELINE:
                decide = classic.decide
            else:
                module = load_policy_file(path)
                factory = getattr(module, "benchmark_decide", None)
                if batch_config is not None and callable(factory):
                    decide, evaluation = factory(batch_config, step_seconds)
                    internal_step_limit = True
                else:
                    decide = module.decide
                if not callable(decide):
                    raise TypeError("decide must be callable")
            parameters = inspect.signature(decide).parameters
            accepts_projection = "next_elevators" in parameters or any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
            )
            connection.send(("ok", (internal_step_limit, evaluation)))
            while True:
                state = connection.recv()
                if not accepts_projection:
                    state.pop("next_elevators", None)
                actions = decide(**state)
                if not isinstance(actions, dict) or any(
                    type(car) is not int or (action is not None and type(action) is not Action)
                    for car, action in actions.items()
                ):
                    raise TypeError("decide must return a dict of integer car IDs and Action or None.")
                connection.send(("ok", actions))
        except (EOFError, BrokenPipeError):
            return
        except Exception as error:
            connection.send(("error", f"{type(error).__name__}: {error}"))


class PolicyRunner:
    def __init__(self, path, seconds, *, case_seconds=None):
        self.path = path
        self.seconds = seconds
        self.deadline = None if case_seconds is None else perf_counter() + case_seconds
        self.connection = self.process = None
        self.calls = self.fallback_calls = 0
        self.max_ms = 0.0
        self.timed_out = False
        self.batch_config = None
        self.retry_steps = False
        self.step_timeouts = 0

    def start(self):
        context = mp.get_context("spawn")
        self.connection, child = context.Pipe()
        process = context.Process(target=policy_worker, args=(child, self.path, self.batch_config, self.seconds), daemon=True)
        try:
            process.start()
            self.process = process
        finally:
            child.close()
        internal_step_limit, self.evaluation = self.receive(self.remaining(10))
        if internal_step_limit:
            self.seconds = math.inf

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            if self.process.is_alive():
                self.process.kill()
            self.process.join()
            self.process.close()
            self.process = None

    def receive(self, seconds):
        if not self.connection.poll(None if seconds == math.inf else max(0, seconds)):
            raise TimeoutError("Policy response deadline exceeded.")
        try:
            status, value = self.connection.recv()
        except (EOFError, OSError) as error:
            raise RuntimeError("Policy process exited before replying.") from error
        if status != "ok":
            raise RuntimeError(value)
        return value

    def remaining(self, maximum):
        if self.deadline is None:
            return maximum
        remaining = self.deadline - perf_counter()
        if remaining <= 0:
            raise TimeoutError("Case time limit exceeded.")
        return min(maximum, remaining)

    def __call__(self, **state):
        if not self.timed_out or self.retry_steps:
            if self.process is None:
                self.start()
            self.calls += 1
            start = perf_counter()
            try:
                self.connection.send(state)
                result = self.receive(self.remaining(self.seconds - (perf_counter() - start)))
                self.remaining(math.inf)
                if perf_counter() - start > self.seconds:
                    raise TimeoutError("Policy response deadline exceeded.")
                return result
            except TimeoutError:
                if self.deadline is not None:
                    raise TimeoutError("Case time limit exceeded.") from None
                self.timed_out = True
                self.step_timeouts += 1
            finally:
                self.max_ms = max(self.max_ms, (perf_counter() - start) * 1000)
            self.close()
        self.fallback_calls += 1
        return fallback_decision(**state)


@dataclass(frozen=True)
class Case:
    suite: str
    name: str
    seed: int | None
    floor_pattern: str
    arrival_pattern: str
    config: dict
    request_file: Path

    @property
    def passengers(self):
        return len(self.config["requests"])


def density_requests(spec, horizon):
    """Sample background trips and inject explicit same-floor, same-direction waves."""
    rng = random.Random(spec.seed)
    floors = range(1, spec.floors + 1)
    # Hold the three-car workload fixed when adding a fourth car.
    demand_cars = min(spec.cars, 3)

    def trip():
        if spec.pattern == "random":
            return rng.sample(floors, 2)
        return directional_trip(spec.floors, TRAFFIC_SHARES[spec.pattern], rng)

    if spec.density == "low":
        times = ()
        wave_size = 0
        background = max(1, 2 * CAPACITY // 3)
    else:
        background = demand_cars * CAPACITY
        if spec.density == "high":
            times = (horizon // 2,)
            wave_size = CAPACITY + CAPACITY // 4
        else:
            times = tuple(horizon * i // 4 for i in (1, 2, 3))
            wave_size = demand_cars * CAPACITY + CAPACITY // 2

    requests = [[rng.randrange(horizon + 1), *trip()] for _ in range(background)]
    waves = []
    for index, second in enumerate(times):
        if spec.pattern == "morning" or (spec.pattern == "mixed" and index % 2 == 0):
            origin, destinations = 1, range(2, spec.floors + 1)
        elif spec.pattern in ("evening", "mixed"):
            origin, destinations = rng.randrange(2, spec.floors + 1), (1,)
        else:
            origin, target = trip()
            destinations = range(origin + 1, spec.floors + 1) if target > origin else range(1, origin)
        direction = "up" if destinations[0] > origin else "down"
        waves.append(dict(time=second, source=origin, direction=direction, passengers=wave_size))
        requests.extend([[second, origin, rng.choice(destinations)] for _ in range(wave_size)])
    return sorted(requests), waves


@dataclass(frozen=True)
class CaseSpec:
    suite: str
    seed: int
    floors: int
    cars: int
    pattern: str
    density: str = ""

    @property
    def name(self):
        if self.suite == "measured":
            return f"measured-{self.pattern}-s{self.seed}"
        return f"matrix-f{self.floors}-e{self.cars}-{self.pattern}-{self.density}-s{self.seed}"


def case_specs(args):
    for cars, floors, pattern, density in itertools.product(
        args.elevators, args.floors, PATTERNS, DENSITIES
    ):
        suite = "random" if pattern == "random" else "patterned"
        if args.suite in ("all", suite):
            yield CaseSpec(suite, args.seed, floors, cars, pattern, density)
    if args.suite in ("all", "measured"):
        for name, building in PROFILE_BUILDINGS.items():
            yield CaseSpec("measured", args.seed, building["floors"], building["elevators"], name)


def read_requests(path):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if (not isinstance(config, dict) or "floors" not in config
            or not isinstance(config.get("requests"), list)):
        raise ValueError("Expected a JSON object with floors and a requests array.")
    return config


def actual_cases(inputs, directory):
    paths = list(inputs)
    if directory is not None:
        if not directory.is_dir():
            raise ValueError(f"Actual requests directory does not exist: {directory}")
        paths.extend(sorted(directory.glob("*.json")))
    for path in dict.fromkeys(path.resolve() for path in paths):
        try:
            config = read_requests(path)
            fields = (config["floors"], config.get("elevators"), config.get("capacity"),
                      config.get("door_time", 1), config.get("travel_time_per_floor", 1))
            if any(type(value) is not int or value < 1 for value in fields):
                raise ValueError("Expected positive floors, elevators, capacity and time settings.")
            if not config["requests"]:
                raise ValueError("An actual case must contain at least one request.")
            for index, request in enumerate(config["requests"], 1):
                if not isinstance(request, list) or len(request) != 3 or any(type(v) is not int for v in request):
                    raise ValueError(f"Request {index} must be [time, source, destination] in integers.")
                time, origin, destination = request
                if (time < 0 or origin == destination or not 1 <= origin <= config["floors"]
                        or not 1 <= destination <= config["floors"]):
                    raise ValueError(f"Request {index} has an invalid time or floor.")
        except (OSError, ValueError) as error:
            raise ValueError(f"{path}: {error}") from error
        identifier = hashlib.sha256(str(path).encode()).hexdigest()[:8]
        yield Case("actual", f"actual-{path.stem}-{identifier}", None, "", "", config, path)


def load_case(spec, directory):
    path = directory / f"{spec.name}.json"
    try:
        config = read_requests(path)
        capacity = PROFILE_BUILDINGS[spec.pattern]["capacity"] if spec.suite == "measured" else CAPACITY
        actual = (config["floors"], config.get("elevators"), config.get("capacity"))
        if actual != (spec.floors, spec.cars, capacity):
            raise ValueError("Floors, elevators or capacity do not match the case name.")
        if not config["requests"]:
            raise ValueError("A benchmark case must contain requests.")
        if spec.density and (config.get("density"), config.get("pattern")) != (spec.density, spec.pattern):
            raise ValueError("Density or traffic pattern does not match the case name.")
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    return Case(spec.suite, spec.name, spec.seed, spec.pattern, spec.density, config, path)


def export_requests(specs, directory, args):
    directory.mkdir(parents=True, exist_ok=True)
    pending = []
    for spec in specs:
        path = directory / f"{spec.name}.json"
        if spec.suite == "measured":
            config = sampled_profile(spec.pattern, random.Random(spec.seed))
            requests = config.pop("requests")
            config["door_time"] = args.door_time or config["door_time"]
            config["travel_time_per_floor"] = args.travel_time or config["travel_time_per_floor"]
        else:
            requests, waves = density_requests(spec, args.horizon or 120)
            config = dict(floors=spec.floors, elevators=spec.cars, capacity=CAPACITY,
                          door_time=args.door_time or 1, travel_time_per_floor=args.travel_time or 1,
                          pattern=spec.pattern, density=spec.density, waves=waves)
        if path.exists():
            if read_requests(path) != dict(config, requests=requests):
                raise ValueError(f"{path}: existing file differs. Select another --requests-dir.")
            continue
        fields = [f"  {json.dumps(key)}: {json.dumps(value)}," for key, value in config.items()]
        rows = ",\n".join(f"    {json.dumps(request)}" for request in requests)
        content = "\n".join(("{", *fields, '  "requests": [', rows, "  ]", "}", ""))
        pending.append((path, content))
    for path, content in pending:
        with path.open("x", encoding="utf-8", newline="\n") as file:
            file.write(content)
    return len(pending)

@dataclass
class Score:
    status: str = "ok"
    total_s: int | None = None
    mean_s: float | None = None
    rms_s: float | None = None
    max_s: int | None = None
    full_stops: int | None = None
    calls: int = 0
    max_ms: float = 0.0
    fallback_calls: int = 0
    detail: str = ""
    trace_file: str = ""


def evaluate(case, policy, seconds, *, case_seconds=None, retry_steps=False, batch=False):
    config = case.config
    runner = PolicyRunner(policy, seconds, case_seconds=case_seconds)
    runner.retry_steps = retry_steps
    if batch:
        runner.batch_config = config
    score = Score()
    replay = None
    try:
        runner.start()
        last_release = max((request[0] for request in config["requests"]), default=0)
        per_trip = (2 * config["floors"] * config.get("travel_time_per_floor", 1)
                    + 4 * config.get("door_time", 1))
        limit = last_release + 2 * max(1, len(config["requests"])) * per_trip
        result = simulate(config, None, decide=runner, evaluation=runner.evaluation,
                          max_simulation_time=limit)
        runner.remaining(math.inf)
        score.total_s = sum(result.elapsed)
        if result.elapsed:
            score.mean_s = mean(result.elapsed)
            score.rms_s = math.sqrt(mean(value ** 2 for value in result.elapsed))
            score.max_s = max(result.elapsed)
        loads = [0] * config.get("elevators", 1)
        score.full_stops = 0
        for event in result.events:
            if event["event"] == "dropoff":
                loads[event["elevator"] - 1] -= 1
            elif event["event"] == "pickup":
                car = event["elevator"] - 1
                loads[car] += 1
                score.full_stops += loads[car] == config["capacity"]
        algorithm = policy.stem if isinstance(policy, Path) else policy
        replay = result_payload(result, algorithm, runner.evaluation, trace=True)
        if runner.timed_out:
            replay["fallback"] = True
    except TimeoutError as error:
        score.status = "timeout"
        score.detail = str(error)
    except (ValueError, RuntimeError, OSError) as error:
        score.status = "error"
        score.detail = str(error)
    finally:
        runner.close()
        score.calls = runner.calls
        score.max_ms = runner.max_ms
        score.fallback_calls = runner.fallback_calls
        if runner.timed_out:
            score.status = "timeout"
            score.detail = f"{runner.step_timeouts} decision(s) exceeded {seconds:g}s. {score.detail}".strip()
    return score, replay


def score_index(reference, measured):
    """Give the reference 100 points and reward lower elapsed time."""
    if measured == 0:
        return 100.0 if reference == 0 else None
    return 100 * reference / measured


def comparison_metrics(reference, measured):
    index = score_index(reference, measured)
    return {
        "delta_mean_s": measured - reference,
        "delta_mean_pct": (measured - reference) * 100 / reference if reference else None,
        "score": index,
    }


def comparison_record(dimensions, label, baseline, candidate, reference=BASELINE):
    compared = baseline.status == candidate.status == "ok" and candidate.mean_s is not None
    compared = compared and baseline.mean_s is not None
    record = dict(dimensions, baseline=reference, policy=label, baseline_status=baseline.status,
                  policy_status=candidate.status, baseline_trace_file=baseline.trace_file,
                  policy_trace_file=candidate.trace_file)
    for metric in ("total_s", *(field for field, _ in METRICS)):
        before = getattr(baseline, metric)
        after = getattr(candidate, metric)
        record[f"baseline_{metric}"] = before
        record[f"policy_{metric}"] = after
        record[f"delta_{metric}"] = f"{after - before:+.6f}" if compared else ""
    comparison = comparison_metrics(baseline.mean_s, candidate.mean_s) if compared else {}
    percent = comparison.get("delta_mean_pct")
    index = comparison.get("score")
    record["delta_mean_pct"] = f"{percent:+.6f}" if percent is not None else ""
    record["score"] = f"{index:.6f}" if index is not None else ""
    return record


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            json.dump(payload, file, ensure_ascii=False, separators=(",", ":"))
            file.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def local_policy_sources(entry):
    """Find static Python imports in the policy's directory or the project root."""
    paths = set()
    pending = [entry]
    while pending:
        path = pending.pop()
        if path in paths:
            continue
        paths.add(path)
        try:
            tree = ast.parse(path.read_bytes(), filename=str(path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            roots = (entry.parent, PROJECT_DIR)
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = node.module or ""
                names = ([prefix] if prefix else []) + [
                    f"{prefix}.{alias.name}".strip(".") for alias in node.names if alias.name != "*"
                ]
                if node.level:
                    roots = (path.parents[node.level - 1],) if node.level <= len(path.parents) else ()
            else:
                continue
            for root in roots:
                for name in names:
                    parts = name.split(".")
                    module = root.joinpath(*parts).with_suffix(".py")
                    packages = [root.joinpath(*parts[:i], "__init__.py")
                                for i in range(1, len(parts) + 1)]
                    pending.extend(candidate for candidate in (module, *packages) if candidate.is_file())
    return paths


def policy_hash(policy):
    dependencies = {PROJECT_DIR / name for name in ("benchmark.py", "elevator.py", "collective.py")}
    if isinstance(policy, Path):
        dependencies.update(local_policy_sources(policy))
    digest = hashlib.sha256(str(policy).encode())
    for path in sorted(dependencies):
        digest.update(str(path).encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:16]


def result_file(directory, case_name, algorithm, *labels):
    stem = "__".join((Path(case_name).name, algorithm, *labels))
    return directory / f"{stem}.json"


def find_cached_result(preferred, key):
    """Keep the input fingerprint inside JSON, away from the readable filename."""
    alternatives = sorted(preferred.parent.glob(f"{escape(preferred.stem)}__run_*.json"))
    occupied = set()
    for path in (preferred, *alternatives):
        if path.is_file():
            occupied.add(path)
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (UnicodeError, ValueError):
                continue
            if isinstance(payload, dict) and payload.get("cache_key") == key:
                return path, payload
    if preferred not in occupied:
        return preferred, None
    run = 2
    while (path := preferred.with_stem(f"{preferred.stem}__run_{run:02d}")) in occupied:
        run += 1
    return path, None


def run_or_load(case, policy, fingerprint, args, trace_file):
    inputs = json.dumps([case.config, args.decision_timeout], sort_keys=True)
    key = hashlib.sha256(inputs.encode()).hexdigest()[:16]
    name = policy.stem if isinstance(policy, Path) else policy
    folder = name if policy == BASELINE else f"{name}-{fingerprint}"
    timeout_label = () if args.decision_timeout == 2 else (f"decision-{args.decision_timeout:g}s",)
    preferred = result_file(args.results_dir / folder, case.name, name, *timeout_label)
    saved_file, payload = find_cached_result(preferred, key)
    reused = payload is not None and not args.refresh
    if reused:
        try:
            score = Score(**payload["score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Unreadable saved result {saved_file}. Run again with --refresh.") from error
    else:
        if args.saved_only:
            raise ValueError(f"Missing saved result for {name}: {case.name}.")
        score, replay = evaluate(case, policy, args.decision_timeout)
        payload = dict(replay or {}, case=case.name, request_file=str(case.request_file.resolve()),
                       score=asdict(score), decision_timeout_s=args.decision_timeout, cache_key=key)
        write_json(saved_file, payload)
    if "events" in payload:
        if trace_file is not None and (not reused or not trace_file.exists()
                                       or trace_file.read_bytes() != saved_file.read_bytes()):
            write_json(trace_file, payload)
        score.trace_file = str((trace_file or saved_file).resolve())
    return score, reused


def print_comparison(trials, reference, label):
    pairs = [(base, candidate) for base, candidate in trials
             if base.status == candidate.status == "ok"
             and base.mean_s is not None and candidate.mean_s is not None]
    print(f"{label} vs {reference}  paired={len(pairs)}/{len(trials)}")
    if not pairs:
        return
    for field, metric in METRICS:
        before = mean(getattr(base, field) for base, _ in pairs)
        after = mean(getattr(candidate, field) for _, candidate in pairs)
        print(f"  {metric:<4} {before:8.2f}s -> {after:8.2f}s  ({after - before:+.2f}s)")
    wins = sum(candidate.mean_s < base.mean_s for base, candidate in pairs)
    ties = sum(candidate.mean_s == base.mean_s for base, candidate in pairs)
    print(f"  Mean wins/ties/losses  {wins}/{ties}/{len(pairs) - wins - ties}")
    index = score_index(mean(base.mean_s for base, _ in pairs),
                        mean(candidate.mean_s for _, candidate in pairs))
    if index is not None:
        print(f"  Score {index:.2f}  ({reference} = 100)")


def print_summary(rows, names, cases, reference):
    for name in names:
        for suite in ("random", "patterned", "input"):
            groups = {}
            for case, label, base, candidate in rows:
                if label == name and case.suite == suite:
                    key = (case.config["floors"], case.config["elevators"], case.arrival_pattern, case.passengers)
                    groups.setdefault(key, []).append((base, candidate))
            for (floors, cars, density, passengers), trials in groups.items():
                print(f"{suite}  |  {floors} floors, {cars} elevators, {density or 'custom'}, {passengers} passengers")
                print_comparison(trials, reference, name)
    for case in cases:
        if case.suite in ("measured", "actual"):
            print(case.name)
            for _, label, base, candidate in (row for row in rows if row[0] == case):
                print_comparison([(base, candidate)], reference, label)


def print_baseline(scores, reference):
    groups = {}
    for case, score in scores:
        if case.suite in ("measured", "actual"):
            label = case.name
        else:
            label = (f"{case.suite}  |  {case.config['floors']} floors, "
                     f"{case.config['elevators']} elevators, {case.arrival_pattern or 'custom'}, {case.passengers} passengers")
        groups.setdefault(label, []).append(score)
    for label, group in groups.items():
        valid = [score for score in group if score.status == "ok" and score.mean_s is not None]
        print(f"{reference} / {label}  completed={len(valid)}/{len(group)}")
        if valid:
            for field, metric in METRICS:
                print(f"  {metric:<4} {mean(getattr(score, field) for score in valid):8.2f}s")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def batch_cached_result(output, key):
    try:
        payload = json.loads(output.read_text(encoding="utf-8"))
    except (FileNotFoundError, UnicodeError, ValueError):
        return None
    if (isinstance(payload, dict) and payload.get("cache_key") == key
            and isinstance(payload.get("events"), list)):
        return payload
    return None


def run_batch(args):
    policy = args.policies[0].resolve()
    mode = "step" if args.step_seconds is not None else "case"
    seconds = args.step_seconds if mode == "step" else args.case_seconds
    fingerprint = policy_hash(policy)
    directory = args.results_dir / f"{policy.stem}-{fingerprint}" / f"{mode}-{seconds!r}s"
    cases = list(actual_cases([], args.requests_dir))
    if not cases:
        raise ValueError(f"No request JSON files in {args.requests_dir}")

    jobs = []
    for case in cases:
        output = result_file(directory, case.request_file.stem, policy.stem)
        inputs = json.dumps([case.config, fingerprint, mode, seconds], sort_keys=True)
        key = hashlib.sha256(inputs.encode()).hexdigest()
        cached = not args.refresh and batch_cached_result(output, key) is not None
        jobs.append((case, output, key, cached))

    total = len(jobs)
    completed = sum(cached for _, _, _, cached in jobs)
    print(f"[{completed}/{total}] matching results already saved in {directory}", flush=True)
    for case, output, key, cached in jobs:
        if cached:
            print(f"[{completed}/{total}] SKIP {case.request_file.name}", flush=True)
            continue
        if args.saved_only:
            continue
        print(f"[{completed}/{total}] RUN {case.request_file.name}", flush=True)
        score, replay = evaluate(
            case, policy, seconds if mode == "step" else math.inf,
            case_seconds=seconds if mode == "case" else None, retry_steps=mode == "step", batch=True,
        )
        if replay is None:
            print(f"[{completed}/{total}] {score.status.upper()} {case.request_file.name}: {score.detail}",
                  flush=True)
            continue
        payload = dict(replay, case=case.request_file.stem, request_file=str(case.request_file),
                       cache_key=key, time_limit_mode=mode, time_limit_s=seconds, score=asdict(score))
        write_json(output, payload)
        completed += 1
        print(f"[{completed}/{total}] SAVED {output.name} ({score.status})", flush=True)
    print(f"[{completed}/{total}] complete", flush=True)
    return 0 if completed == total else 1


def main():
    parser = argparse.ArgumentParser(description="Run paired online elevator benchmarks.")
    parser.add_argument("policies", type=Path, nargs="*", help="Python files exposing decide(**state)")
    request_source = parser.add_mutually_exclusive_group()
    request_source.add_argument("--input", action="append", type=Path,
                                help="Replay requests from JSON with the benchmark fleet and capacity")
    request_source.add_argument("--export-requests", action="store_true",
                                help="Write the selected input JSON files and exit")
    parser.add_argument("--actual-requests-dir", type=Path,
                        help="Append one case per JSON file, keeping the actual building settings")
    parser.add_argument("--actual-input", type=Path, action="append", default=[],
                        help="Append an individual actual request JSON; repeat for multiple files")
    parser.add_argument("--requests-dir", type=Path, default=DEFAULT_REQUEST_DIR,
                        help="Read or export case files here (default: benchmark_density_requests)")
    parser.add_argument("--suite", choices=("all", "random", "patterned", "measured"), default="all")
    parser.add_argument("--floors", type=positive_int, nargs="+", default=[8, 20, 50])
    parser.add_argument("--elevators", type=int, nargs="+", choices=ELEVATOR_COUNTS,
                        default=ELEVATOR_COUNTS, help="Fleet sizes to test (default: 1, 3 and 4)")
    parser.add_argument("--horizon", type=positive_int, help="Export: last possible release time (default: 120)")
    parser.add_argument("--door-time", type=positive_int, help="Export: door time (default: 1)")
    parser.add_argument("--travel-time", type=positive_int, help="Export: travel time per floor (default: 1)")
    parser.add_argument("--seed", type=int, default=42)
    batch_limit = parser.add_mutually_exclusive_group()
    batch_limit.add_argument("--step-seconds", type=float,
                             help="Run one policy on every request JSON, with seconds per joint decision")
    batch_limit.add_argument("--case-seconds", type=float,
                             help="Run one policy on every request JSON, with seconds per request file")
    parser.add_argument("--decision-timeout", type=float, default=2,
                        help="Wall-clock seconds per joint decision (default 2)")
    parser.add_argument("--csv", type=Path, help="Write one row per policy and case")
    parser.add_argument("--compare-csv", type=Path,
                        help="Write per-case policy minus baseline deltas and the score (baseline = 100)")
    parser.add_argument("--trace-dir", type=Path, help="Write one v.html replay JSON per policy and case")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                        help="Saved result and replay JSON directory")
    cache_options = parser.add_mutually_exclusive_group()
    cache_options.add_argument("--refresh", action="store_true", help="Run again even when results are saved")
    cache_options.add_argument("--saved-only", action="store_true", help="Compare existing results without running policies")
    parser.add_argument("--verbose", action="store_true", help="Print one progress line per case")
    args = parser.parse_args()
    if args.export_requests and args.suite != "measured" and args.horizon is not None and args.horizon < 4:
        parser.error("--horizon must be at least 4 seconds for the matrix arrival waves.")
    if min(args.floors) < 2:
        parser.error("Generated buildings need at least two floors.")
    if not math.isfinite(args.decision_timeout) or args.decision_timeout <= 0:
        parser.error("--decision-timeout must be positive and finite.")
    for path in args.policies:
        if path.suffix != ".py" or not path.is_file():
            parser.error(f"Policy must be an existing .py file: {path}")

    batch_seconds = args.step_seconds if args.step_seconds is not None else args.case_seconds
    if batch_seconds is not None:
        if not math.isfinite(batch_seconds) or batch_seconds <= 0:
            parser.error("The batch time limit must be positive and finite.")
        if (len(args.policies) != 1 or args.input or args.export_requests
                or args.actual_input or args.actual_requests_dir or args.csv
                or args.compare_csv or args.trace_dir):
            parser.error("Batch mode takes one policy and reads the request files from --requests-dir.")
        try:
            return run_batch(args)
        except (OSError, ValueError) as error:
            parser.error(str(error))

    if args.export_requests:
        if (args.policies or args.csv or args.compare_csv or args.trace_dir or args.refresh
                or args.saved_only or args.actual_input or args.actual_requests_dir):
            parser.error("--export-requests writes input files only.")
        specs = list(dict.fromkeys(case_specs(args)))
        try:
            written = export_requests(specs, args.requests_dir, args)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f"{len(specs)} request files in {args.requests_dir} ({written} newly written)")
        return
    if args.compare_csv and not args.policies:
        parser.error("--compare-csv requires at least one policy file.")
    if args.csv and args.compare_csv and args.csv.resolve() == args.compare_csv.resolve():
        parser.error("--csv and --compare-csv must use different output files.")
    if any(value is not None for value in (args.horizon, args.door_time, args.travel_time)):
        parser.error("--horizon, --door-time and --travel-time apply when exporting request files.")

    try:
        if args.input:
            cases = []
            for path in args.input:
                config = read_requests(path)
                for cars in args.elevators:
                    name = f"{path}-e{cars}-c{CAPACITY}"
                    building = dict(config, elevators=cars, capacity=CAPACITY)
                    cases.append(Case("input", name, None, "", "", building, path))
        else:
            cases = [load_case(spec, args.requests_dir) for spec in dict.fromkeys(case_specs(args))]
        actual_dir = args.actual_requests_dir
        if actual_dir is None and not args.input and DEFAULT_ACTUAL_DIR.exists():
            actual_dir = DEFAULT_ACTUAL_DIR
        cases.extend(actual_cases(args.actual_input, actual_dir))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    selected = [path.resolve() for path in args.policies]
    reference = selected.pop(0) if len(selected) > 1 else BASELINE
    policies = {str(path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path): path
                for path in selected}
    reference_label = BASELINE if reference == BASELINE else reference.stem
    if args.compare_csv and not policies:
        parser.error("--compare-csv needs a policy to compare.")
    rows = []
    baseline_scores = []
    records = []
    comparisons = []
    reused_count = 0
    comparison = f"  |  policies: {', '.join(policies)}" if policies else ""
    counts = {suite: sum(case.suite == suite for case in cases)
              for suite in ("random", "patterned", "measured", "actual", "input")}
    breakdown = ", ".join(f"{count} {suite}" for suite, count in counts.items() if count)
    print(f"{len(cases)} cases ({breakdown})  |  baseline: {reference_label}{comparison}", flush=True)
    try:
        fingerprints = {policy: policy_hash(policy) for policy in (reference, *policies.values())}
        for index, case in enumerate(cases, 1):
            config = case.config
            dimensions = dict(case=case.name, request_file=str(case.request_file.resolve()),
                              suite=case.suite, seed=case.seed, floors=config["floors"],
                              elevators=config["elevators"], capacity=config["capacity"],
                              passengers=case.passengers, floor_pattern=case.floor_pattern,
                              arrival_pattern=case.arrival_pattern, density=config.get("density", ""),
                              door_time=config.get("door_time", 1),
                              travel_time_per_floor=config.get("travel_time_per_floor", 1),
                              decision_timeout_s=args.decision_timeout)
            trace_name = f"{index:03d}-{Path(case.name).name}.json"
            reference_trace = args.trace_dir / reference_label / trace_name if args.trace_dir else None
            baseline, reused = run_or_load(case, reference, fingerprints[reference], args, reference_trace)
            reused_count += reused
            baseline_scores.append((case, baseline))
            records.append(dict(**dimensions, policy=reference_label, **asdict(baseline)))
            if (args.verbose and not policies) or baseline.status != "ok":
                print(f"[{index}/{len(cases)}] {case.name}  {reference_label}={baseline.status}"
                      f" {baseline.mean_s}  {baseline.detail}".rstrip(), flush=True)
            for policy_index, (label, path) in enumerate(policies.items(), 1):
                trace_folder = f"{policy_index:02d}-{path.stem}"
                candidate_trace = args.trace_dir / trace_folder / trace_name if args.trace_dir else None
                candidate, reused = run_or_load(case, path, fingerprints[path], args, candidate_trace)
                reused_count += reused
                rows.append((case, label, baseline, candidate))
                if args.compare_csv:
                    comparisons.append(comparison_record(dimensions, label, baseline, candidate, reference_label))
                records.append(dict(**dimensions, policy=label, **asdict(candidate)))
                if args.verbose or candidate.status != "ok":
                    print(f"[{index}/{len(cases)}] {case.name} / {label}"
                          f"  {reference_label}={baseline.status} {baseline.mean_s}"
                          f"  policy={candidate.status} {candidate.mean_s}"
                          f"  {candidate.detail}".rstrip(), flush=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Results: {len(records) - reused_count} ran, {reused_count} loaded from {args.results_dir}")
    if policies:
        print_summary(rows, policies, cases, reference_label)
    else:
        print_baseline(baseline_scores, reference_label)

    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(f"Saved {args.csv}")
    if args.compare_csv:
        with args.compare_csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)
        print(f"Saved {args.compare_csv}")
    if args.trace_dir:
        print(f"Saved {sum(bool(record['trace_file']) for record in records)} replays to {args.trace_dir}")


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
