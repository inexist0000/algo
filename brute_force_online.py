import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from time import monotonic

from benchmark import write_json
from brute_force4 import score_trace
from elevator import FleetStopSearch, collective2, result_payload, rms, simulate
from fleet_assignment import assign_by_route_cost


ROOT = Path(__file__).resolve().parent
REQUESTS = ROOT / "benchmark_density_requests"
RESULTS = ROOT / "benchmark_results" / "가지치기"
SECONDS = 30
NAME = "brute_force_online"


def run_case(path, seconds):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    output = RESULTS / f"{path.stem}__{NAME}.json"
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous["search_complete"] or previous["case_time_limit_s"] >= seconds:
            return previous

    start = monotonic()
    search = FleetStopSearch(
        config={"search_depth": config.get("search_depth", 3), "lookahead_seconds": 0},
        requests=(),
        evaluation="rms",
        should_stop=lambda: monotonic() - start >= seconds,
        assign=assign_by_route_cost,
    )
    result = simulate(config, None, decide=search.decide, evaluation="rms")
    payload = result_payload(result, NAME, "rms", trace=True)
    payload.update(
        case=path.stem,
        request_file=str(path),
        offline=False,
        optimal=False,
        search_complete=search.search_complete,
        case_time_limit_s=seconds,
        search_elapsed_s=monotonic() - start,
        search_errors=[],
        score=asdict(score_trace(config, payload)),
    )
    payload["collective2_rms_s"] = rms(simulate(config, collective2))
    write_json(output, payload)
    return payload


def write_comparison(results):
    rows = []
    for case, payload in sorted(results.items()):
        baseline = payload["collective2_rms_s"]
        online = payload["value"]
        rows.append({
            "case": case,
            "suite": "measured" if case.startswith("measured-") else "matrix",
            "collective2_rms_s": baseline,
            "online_rms_s": online,
            "delta_rms_s": online - baseline,
            "search_complete": payload["search_complete"],
        })
    with (RESULTS / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    pending = sorted(REQUESTS.glob("*.json"))
    if not pending:
        raise SystemExit(f"No benchmark inputs found in {REQUESTS}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    results = {}
    seconds = SECONDS
    with ProcessPoolExecutor(max_workers=3) as pool:
        while pending:
            jobs = {pool.submit(run_case, path, seconds): path for path in pending}
            pending = []
            for index, job in enumerate(as_completed(jobs), 1):
                path = jobs[job]
                payload = job.result()
                results[path.stem] = {
                    key: payload[key]
                    for key in ("collective2_rms_s", "value", "search_complete")
                }
                if not payload["search_complete"]:
                    pending.append(path)
                print(
                    f"[{index}/{len(jobs)} at {seconds}s] {path.stem} "
                    f"RMS {payload['collective2_rms_s']:.2f} -> {payload['value']:.2f} "
                    f"complete={payload['search_complete']} "
                    f"elapsed={payload['search_elapsed_s']:.2f}s",
                    flush=True,
                )
            write_comparison(results)
            seconds *= 2


if __name__ == "__main__":
    main()
