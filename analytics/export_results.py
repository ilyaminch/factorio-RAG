"""Export a RAGAS evaluation JSON to a clean workbook."""

import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from analytics.evaluate import METRIC_NAMES


def export_results(run, output):
    workbook = Workbook()
    summary = workbook.active
    summary.title = "Summary"
    summary.append(["Metric", "Mean", "Scored", "Total", "Coverage", "Missing question IDs"])

    details = workbook.create_sheet("Per question")
    rows = run["rows"]
    top_k = run["top_k"]
    chunk_count = max((len(row["retrieved_contexts"]) for row in rows), default=0)
    details.append(["ID", "Question", *METRIC_NAMES, "First relevant rank", "Reciprocal Rank",
                    "Reference answer", "Model answer",
                    *(f"Chunk {rank}" for rank in range(1, chunk_count + 1))])
    for row in rows:
        case = row["case"]
        retrieval = row["retrieval"]
        details.append([case["id"], case["question"],
                        *(row.get("ragas", {}).get(name) for name in METRIC_NAMES),
                        retrieval["first_relevant_rank"], retrieval["reciprocal_rank"],
                        row["reference"], row["response"], *row["retrieved_contexts"]])

    metric_values = [(name, [row.get("ragas", {}).get(name) for row in rows]) for name in METRIC_NAMES]
    metric_values.extend([
        (f"MRR@{top_k}", [row["retrieval"]["reciprocal_rank"] for row in rows]),
        (f"Recall@{top_k}", [row["retrieval"]["recall_at_k"] for row in rows]),
    ])
    for name, values in metric_values:
        scored = [value for value in values if value is not None]
        missing = [row["case"]["id"] for row, value in zip(rows, values, strict=True) if value is None]
        mean = sum(scored) / len(scored) if scored else None
        coverage = len(scored) / len(rows) if rows else None
        summary.append([name, mean, len(scored), len(rows), coverage, ", ".join(missing)])
        summary.cell(summary.max_row, 2).number_format = "0.0000"
        summary.cell(summary.max_row, 5).number_format = "0.0%"

    for sheet, widths in ((summary, [42, 12, 12, 12, 14, 54]),
                          (details, [10, 44, 16, 20, 36, 18, 24, 22, 19, 60, 60] + [75] * chunk_count)):
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell, width in zip(sheet[1], widths, strict=True):
            sheet.column_dimensions[cell.column_letter].width = width
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(fill_type="solid", fgColor="24374A")

    for row in details.iter_rows(min_row=2):
        rank_index = 2 + len(METRIC_NAMES)
        for cell in (*row[2:rank_index], row[rank_index + 1]):
            cell.number_format = "0.0000"
        for cell in (*row[:2], *row[rank_index + 2:]):
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if isinstance(cell.value, str):
                cell.data_type = "s"
    for cell in summary["F"][1:]:
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/results.xlsx"))
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output workbook")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error(f"Output already exists: {args.output}. Choose a new path.")
    run = json.loads(args.input.read_text(encoding="utf-8"))
    export_results(run, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
