"""Build a case-by-case Excel comparison from benchmark.py --compare-csv output."""

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.hyperlink import Hyperlink


PATTERNS = {"random": "무작위", "morning": "출근", "mixed": "혼합", "evening": "퇴근"}
DENSITIES = {"saturated": "포화", "high": "많음", "low": "적음"}
NAVY = "173854"
BLUE = "DCEAF6"
SIGNED = "+0.00;-0.00;0.00"
SECONDS = "0.00"


@dataclass(frozen=True)
class Result:
    case: str
    request_file: Path | None
    suite: str
    pattern: str
    density: str
    floors: int
    elevators: int
    passengers: int
    baseline_mean: float | None
    policy_mean: float | None
    baseline_rms: float | None
    policy_rms: float | None
    baseline_max: float | None
    policy_max: float | None
    baseline_status: str
    policy_status: str

    @property
    def paired(self):
        return (self.baseline_status == self.policy_status == "ok"
                and self.baseline_mean is not None and self.policy_mean is not None)

    @property
    def matrix(self):
        return self.suite in ("random", "patterned") and self.pattern in PATTERNS and self.density in DENSITIES

    @property
    def max_delta(self):
        if self.paired and self.baseline_max is not None and self.policy_max is not None:
            return self.policy_max - self.baseline_max
        return None


def policy_name(value):
    return Path(value.replace("\\", "/")).stem


def read_comparison(path, selected_policy):
    def numeric(value):
        if not value:
            return None
        result = float(value)
        if not math.isfinite(result) or result < 0:
            raise ValueError(f"Invalid elapsed time: {value}")
        return result

    with path.open(encoding="utf-8-sig", newline="") as file:
        data = list(csv.DictReader(file))
    if not data:
        raise ValueError(f"No comparison rows in {path}")
    policies = list(dict.fromkeys(row["policy"] for row in data))
    if selected_policy in policies:
        policies = [selected_policy]
    elif selected_policy:
        policies = [name for name in policies if policy_name(name) == selected_policy]
    if len(policies) != 1:
        raise ValueError("Select exactly one candidate using --policy and the name in the policy column.")
    policy = policies[0]
    baselines = set()
    seen = set()
    rows = []
    for row in data:
        if row["policy"] != policy:
            continue
        key = (row["case"], row.get("request_file"))
        if key in seen:
            raise ValueError(f"Duplicate comparison row: {row['case']}")
        seen.add(key)
        baselines.add(row["baseline"])
        rows.append(Result(
            case=row["case"],
            request_file=Path(row["request_file"]) if row.get("request_file") else None,
            suite=row["suite"],
            pattern=row.get("floor_pattern") or ("random" if row["suite"] == "random" else ""),
            density=row.get("density") or row.get("arrival_pattern", ""),
            floors=int(row["floors"]), elevators=int(row["elevators"]), passengers=int(row["passengers"]),
            baseline_mean=numeric(row["baseline_mean_s"]), policy_mean=numeric(row["policy_mean_s"]),
            baseline_rms=numeric(row.get("baseline_rms_s")), policy_rms=numeric(row.get("policy_rms_s")),
            baseline_max=numeric(row.get("baseline_max_s")), policy_max=numeric(row.get("policy_max_s")),
            baseline_status=row["baseline_status"], policy_status=row["policy_status"],
        ))
    if len(baselines) != 1:
        raise ValueError("The selected candidate must use one baseline throughout.")
    return rows, policy_name(baselines.pop()), policy_name(policy)


def stats(rows):
    pairs = [row for row in rows if row.paired]
    if not pairs:
        return len(rows), 0, None, None, None, None, None, None
    before = mean(row.baseline_mean for row in pairs)
    after = mean(row.policy_mean for row in pairs)
    rms_pairs = [row for row in pairs if row.baseline_rms is not None and row.policy_rms is not None]
    before_rms = mean(row.baseline_rms for row in rms_pairs) if rms_pairs else None
    after_rms = mean(row.policy_rms for row in rms_pairs) if rms_pairs else None
    rms_delta = after_rms - before_rms if rms_pairs else None
    return len(rows), len(pairs), before, after, after - before, before_rms, after_rms, rms_delta


def append(sheet, values):
    sheet.append(list(values))
    for cell in sheet[sheet.max_row][:len(values)]:
        if isinstance(cell.value, str):
            cell.data_type = "s"


def headers(sheet, values):
    append(sheet, values)
    row_number = sheet.max_row
    for cell in sheet[row_number][:len(values)]:
        cell.fill = PatternFill("solid", fgColor=NAVY)
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(vertical="center")
    sheet.row_dimensions[row_number].height = 23
    return row_number


def section(sheet, text, width):
    row = sheet.max_row + 2
    sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=width)
    cell = sheet.cell(row, 1, text)
    cell.font = Font(size=14, color=NAVY, bold=True)
    cell.fill = PatternFill("solid", fgColor=BLUE)
    sheet.row_dimensions[row].height = 24


def note(sheet, row, text, width):
    sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=width)
    cell = sheet.cell(row, 1, text)
    cell.font = Font(color=NAVY)
    cell.alignment = Alignment(vertical="center")


def format_range(sheet, first, last, seconds=(), signed=()):
    if last < first:
        return
    for col in (*seconds, *signed):
        for row in range(first, last + 1):
            sheet.cell(row, col).number_format = SIGNED if col in signed else SECONDS
    for col in signed:
        letter = get_column_letter(col)
        address = f"{letter}{first}:{letter}{last}"
        sheet.conditional_formatting.add(address, CellIsRule(
            operator="lessThan", formula=["0"], fill=PatternFill("solid", fgColor="DDF4E7")))
        sheet.conditional_formatting.add(address, CellIsRule(
            operator="greaterThan", formula=["0"], fill=PatternFill("solid", fgColor="FCE3DF")))


def set_widths(sheet, widths):
    sheet.sheet_view.showGridLines = False
    for index, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(index)].width = width


def grouping(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(getattr(row, key) for key in keys)].append(row)
    return groups


def write_request_sheet(sheet, rows, matrix, baseline, policy):
    set_widths(sheet, (47, 13, 12, 9, 12, 10, 17, 17, 17, 15, 15, 15, 14, 14, 17, 17, 17))
    note(sheet, 1, "엘리베이터 요청별 성능 비교", 14)
    sheet["A1"].font = Font(size=19, bold=True, color=NAVY)
    sheet.row_dimensions[1].height = 30
    note(sheet, 2, f"기준 {baseline}  |  후보 {policy}  |  차이 = 후보 − 기준  |  음수면 후보가 더 빠름", 14)
    note(sheet, 3, "시간은 승객이 호출한 순간부터 목적층에 하차하기까지 걸린 시간(초).", 14)
    note(sheet, 4, "아래 집계는 1·3대 매트릭스의 성공한 요청 쌍에 같은 비중을 적용. 4대 복제본은 3대에서 4대 탭.", 14)
    note(sheet, 5, "아래 조건별 평균으로 이동", 14)
    header = headers(sheet, [
        "요청 파일", "패턴", "포화 조건", "층수", "엘리베이터", "승객 수",
        "기준 평균(초)", "후보 평균(초)", "평균 차이(초)", "기준 최대(초)", "후보 최대(초)",
        "최대 차이(초)", "기준 상태", "후보 상태",
        "기준 RMS(초)", "후보 RMS(초)", "RMS 차이(초)",
    ])
    pattern_order = {label: index for index, label in enumerate(PATTERNS)}
    density_order = {label: index for index, label in enumerate(DENSITIES)}
    for result in sorted(rows, key=lambda row: (
        not row.matrix, pattern_order.get(row.pattern, 4), density_order.get(row.density, 3),
        row.floors, row.elevators, row.case,
    )):
        pattern = PATTERNS.get(result.pattern, {"measured": "문헌 기반", "actual": "실측"}.get(result.suite, result.pattern))
        append(sheet, [
            result.case, pattern, DENSITIES.get(result.density, ""), result.floors,
            result.elevators, result.passengers, result.baseline_mean, result.policy_mean,
            result.policy_mean - result.baseline_mean if result.paired else None,
            result.baseline_max, result.policy_max, result.max_delta,
            result.baseline_status, result.policy_status, result.baseline_rms, result.policy_rms,
            result.policy_rms - result.baseline_rms
            if result.paired and result.baseline_rms is not None and result.policy_rms is not None else None,
        ])
    sheet.auto_filter.ref = f"A{header}:Q{sheet.max_row}"
    sheet.freeze_panes = "B7"
    format_range(sheet, header + 1, sheet.max_row, seconds=(7, 8, 10, 11, 15, 16), signed=(9, 12, 17))

    section(sheet, "패턴 × 포화 조건 평균", 7)
    sheet["A5"].hyperlink = Hyperlink(ref="A5", location=f"'{sheet.title}'!A{sheet.max_row}")
    sheet["A5"].font = Font(color="1261AC", underline="single")
    header = headers(sheet, ["패턴", "포화 조건", "전체 건수", "비교 건수", "기준 평균(초)", "후보 평균(초)", "차이(초)", "기준 RMS(초)", "후보 RMS(초)", "RMS 차이(초)"])
    combined = grouping(matrix, ("pattern", "density"))
    for pattern in PATTERNS:
        for density in DENSITIES:
            append(sheet, [PATTERNS[pattern], DENSITIES[density], *stats(combined[pattern, density])])
    format_range(sheet, header + 1, sheet.max_row, seconds=(5, 6, 8, 9), signed=(7, 10))

    section(sheet, "조건별 평균", 7)
    header = headers(sheet, ["항목", "조건", "전체 건수", "비교 건수", "기준 평균(초)", "후보 평균(초)", "차이(초)", "기준 RMS(초)", "후보 RMS(초)", "RMS 차이(초)"])
    for name, key, labels in (
        ("포화 조건", "density", DENSITIES),
        ("패턴", "pattern", PATTERNS),
        ("엘리베이터 대수", "elevators", {row.elevators: f"{row.elevators}대" for row in sorted(matrix, key=lambda r: r.elevators)}),
        ("층수", "floors", {row.floors: f"{row.floors}층" for row in sorted(matrix, key=lambda r: r.floors)}),
    ):
        groups = grouping(matrix, (key,))
        for code, label in labels.items():
            append(sheet, [name, label, *stats(groups[(code,)])])
    format_range(sheet, header + 1, sheet.max_row, seconds=(5, 6, 8, 9), signed=(7, 10))


def write_cross_sheet(sheet, matrix):
    floors = sorted({result.floors for result in matrix})
    elevators = sorted({result.elevators for result in matrix})
    dimensions = [(floor, cars) for floor in floors for cars in elevators]
    width = max(12, len(dimensions) + 2)
    set_widths(sheet, (15, 14, *([14] * (width - 2))))
    note(sheet, 1, "패턴·포화 조건·층수·엘리베이터 대수별 평균", width)
    sheet["A1"].font = Font(size=19, bold=True, color=NAVY)
    sheet.row_dimensions[1].height = 30
    note(sheet, 2, "1·3대 매트릭스 기준. 위 표는 후보 평균 − 기준 평균(초). 아래에 두 평균과 비교 건수를 표시.", width)
    header = headers(sheet, ["패턴", "포화 조건", *(f"{floor}층 · {cars}대" for floor, cars in dimensions)])
    groups = grouping(matrix, ("pattern", "density", "floors", "elevators"))
    for pattern in PATTERNS:
        for density in DENSITIES:
            append(sheet, [PATTERNS[pattern], DENSITIES[density], *(
                stats(groups[pattern, density, floor, cars])[4] for floor, cars in dimensions
            )])
    format_range(sheet, header + 1, sheet.max_row, signed=range(3, len(dimensions) + 3))
    section(sheet, "교차 조건 상세 평균", 9)
    header = headers(sheet, [
        "패턴", "포화 조건", "층수", "엘리베이터", "전체 건수", "비교 건수",
        "기준 평균(초)", "후보 평균(초)", "차이(초)", "기준 RMS(초)", "후보 RMS(초)", "RMS 차이(초)",
    ])
    for pattern in PATTERNS:
        for density in DENSITIES:
            for floor, cars in dimensions:
                append(sheet, [PATTERNS[pattern], DENSITIES[density], floor, cars,
                               *stats(groups[pattern, density, floor, cars])])
    format_range(sheet, header + 1, sheet.max_row, seconds=(7, 8, 10, 11), signed=(9, 12))
    sheet.freeze_panes = "C4"


@dataclass(frozen=True)
class FleetPair:
    three: Result
    four: Result

    @property
    def paired(self):
        return self.three.paired and self.four.paired


def match_fleets(rows):
    by_fleet = {3: {}, 4: {}}
    for result in rows:
        if not result.matrix or result.elevators not in by_fleet:
            continue
        prefix = f"matrix-f{result.floors}-e{result.elevators}-"
        if not result.case.startswith(prefix):
            continue
        key = result.floors, result.pattern, result.density, result.passengers, result.case[len(prefix):]
        fleet = by_fleet[result.elevators]
        if key in fleet:
            raise ValueError(f"Duplicate fleet comparison key: {result.case}")
        fleet[key] = result

    pairs = []
    for key, four in by_fleet[4].items():
        three = by_fleet[3].get(key)
        if three is None:
            continue
        files = three.request_file, four.request_file
        if all(path and path.is_file() for path in files):
            configs = [json.loads(path.read_text(encoding="utf-8-sig")) for path in files]
            for config in configs:
                config.pop("elevators", None)
            if configs[0] != configs[1]:
                raise ValueError(f"Three- and four-car inputs differ for {four.case}")
        pairs.append(FleetPair(three, four))

    pairs.sort(key=lambda pair: (
        tuple(DENSITIES).index(pair.three.density), tuple(PATTERNS).index(pair.three.pattern),
        pair.three.floors, pair.three.case,
    ))
    expected = sum(row.matrix and row.elevators == 4 for row in rows)
    return pairs, expected - len(pairs)


def fleet_values(pairs, field):
    before = mean(getattr(pair.three, field) for pair in pairs)
    after = mean(getattr(pair.four, field) for pair in pairs)
    rate = (before - after) / before if before else None
    return before, after, after - before, rate


def style_rates(sheet, first, last, columns):
    if last < first:
        return
    for col in columns:
        for row in range(first, last + 1):
            sheet.cell(row, col).number_format = "+0.00%;-0.00%;0.00%"
        letter = get_column_letter(col)
        address = f"{letter}{first}:{letter}{last}"
        for operator, fill in (("greaterThan", "DDF4E7"), ("lessThan", "FCE3DF")):
            sheet.conditional_formatting.add(address, CellIsRule(
                operator=operator, formula=["0"], fill=PatternFill("solid", fgColor=fill)))


def write_fleet_sheet(sheet, pairs, unmatched, baseline, policy):
    set_widths(sheet, (45, 13, 13, 12, 13, 15, 15, 15, 15, 15, 15, 16))
    note(sheet, 1, "엘리베이터 3대에서 4대로 늘린 효과", 12)
    sheet["A1"].font = Font(size=19, bold=True, color=NAVY)
    sheet.row_dimensions[1].height = 30
    note(sheet, 2, f"{baseline}와 {policy} 각각, 동일 요청에서 대수만 바뀐 시뮬레이션을 비교.", 12)
    note(sheet, 3, "차이 = 4대 − 3대. 개선율 = (3대 평균 − 4대 평균) ÷ 3대 평균. 개선율이 양수면 시간 단축.", 12)
    note(sheet, 4, f"두 알고리즘에서 모두 성공한 요청 쌍을 같은 비중으로 평균. 3대 짝을 찾지 못한 4대 요청 {unmatched}개.", 12)
    header = headers(sheet, [
        "알고리즘", "포화 조건", "전체 쌍", "비교 쌍", "3대 평균(초)", "4대 평균(초)", "차이(초)", "개선율",
    ])
    for density in DENSITIES:
        group = [pair for pair in pairs if pair.three.density == density]
        valid = [pair for pair in group if pair.paired]
        for label, field in ((baseline, "baseline_mean"), (policy, "policy_mean")):
            values = fleet_values(valid, field) if valid else [None] * 4
            append(sheet, [label, DENSITIES[density], len(group), len(valid), *values])
    format_range(sheet, header + 1, sheet.max_row, seconds=(5, 6), signed=(7,))
    style_rates(sheet, header + 1, sheet.max_row, (8,))

    section(sheet, "3대 → 4대 요청별 비교", 12)
    header = headers(sheet, [
        "3대 요청 파일", "층수", "패턴", "포화 조건",
        "기준 3대(초)", "기준 4대(초)", "기준 차이(초)", "기준 개선율",
        "후보 3대(초)", "후보 4대(초)", "후보 차이(초)", "후보 개선율",
    ])
    for pair in pairs:
        three, four = pair.three, pair.four
        baseline_values = fleet_values([pair], "baseline_mean") if pair.paired else [
            three.baseline_mean, four.baseline_mean, None, None
        ]
        policy_values = fleet_values([pair], "policy_mean") if pair.paired else [
            three.policy_mean, four.policy_mean, None, None
        ]
        append(sheet, [three.case, three.floors, PATTERNS[three.pattern], DENSITIES[three.density],
                       *baseline_values, *policy_values])
    format_range(sheet, header + 1, sheet.max_row, seconds=(5, 6, 9, 10), signed=(7, 11))
    style_rates(sheet, header + 1, sheet.max_row, (8, 12))
    sheet.freeze_panes = "B6"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison_csv", type=Path, help="CSV from benchmark.py --compare-csv")
    parser.add_argument("--output", type=Path, help="Excel path; defaults to the CSV name with .xlsx")
    parser.add_argument("--policy", help="Candidate name when the CSV has more than one candidate")
    args = parser.parse_args()
    output = args.output or args.comparison_csv.with_suffix(".xlsx")
    if output.suffix.lower() != ".xlsx":
        parser.error("--output must end in .xlsx")
    try:
        rows, baseline, policy = read_comparison(args.comparison_csv, args.policy)
        pairs, unmatched = match_fleets(rows)
        general_rows = [result for result in rows if not (result.matrix and result.elevators == 4)]
        matrix = [result for result in general_rows if result.matrix]
        workbook = Workbook()
        request_sheet = workbook.active
        request_sheet.title = "요청별 비교"
        write_request_sheet(request_sheet, general_rows, matrix, baseline, policy)
        write_cross_sheet(workbook.create_sheet("교차 평균"), matrix)
        write_fleet_sheet(workbook.create_sheet("3대에서 4대"), pairs, unmatched, baseline, policy)
        workbook.save(output)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Saved {output} ({len(general_rows)} general cases, {len(pairs)} fleet pairs)")


if __name__ == "__main__":
    main()
