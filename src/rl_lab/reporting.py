"""Human-readable reporting: Markdown, CSV, HTML and ASCII curves."""
from __future__ import annotations

import csv
import html
import io
from typing import Dict, List, Sequence

from .metrics import moving_average
from .utils import format_number


def _rows_from_result(result: Dict) -> List[tuple]:
    config = result.get("config", {})
    summary = result.get("summary", {})
    evaluation = result.get("evaluation", {})
    rows = []
    for key in ("name", "environment", "agent", "episodes", "seed",
                "alpha", "gamma", "epsilon"):
        if key in config:
            rows.append((f"config.{key}", config[key]))
        elif key in result:
            rows.append((key, result[key]))
    for key, value in summary.items():
        rows.append((f"training.{key}", value))
    for key in ("mean_reward", "success_rate", "mean_length"):
        if key in evaluation:
            rows.append((f"evaluation.{key}", evaluation[key]))
    return rows


def _format_value(value) -> str:
    if isinstance(value, float):
        return format_number(value, 4)
    return str(value)


def markdown_report(result: Dict) -> str:
    title = result.get("name") or result.get("config", {}).get("name") or "Experiment"
    lines = [f"# {title}", "", "| Metric | Value |", "| --- | --- |"]
    for key, value in _rows_from_result(result):
        lines.append(f"| {key} | {_format_value(value)} |")
    rewards = result.get("rewards") or []
    if rewards:
        lines += ["", "## Learning curve (ASCII)", "", "```",
                  ascii_curve(rewards), "```"]
    lines.append("")
    return "\n".join(lines)


def csv_report(results: Sequence[Dict]) -> str:
    """One row per experiment, columns from the union of metric keys."""
    all_rows = [dict(_rows_from_result(r)) for r in results]
    columns: List[str] = []
    for row in all_rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for row in all_rows:
        writer.writerow({key: row.get(key, "") for key in columns})
    return buffer.getvalue()


def html_report(result: Dict) -> str:
    title = html.escape(str(result.get("name", "Experiment")))
    rows = "\n".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(_format_value(v))}</td></tr>"
        for k, v in _rows_from_result(result)
    )
    rewards = result.get("rewards") or []
    curve = ""
    if rewards:
        curve = f"<h2>Learning curve</h2><pre>{html.escape(ascii_curve(rewards))}</pre>"
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>{title}</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:2rem}"
        "table{border-collapse:collapse}td{border:1px solid #ccc;padding:.4rem .8rem}"
        "</style></head><body>"
        f"<h1>{title}</h1><table>{rows}</table>{curve}</body></html>\n"
    )


def ascii_curve(values: Sequence[float], width: int = 60, height: int = 10,
                window: int = 10) -> str:
    """Render a smoothed reward curve as text — no plotting dependency."""
    if not values:
        return "(no data)"
    smoothed = moving_average(list(values), window=min(window, len(values)))
    # Down-sample to the requested width by averaging buckets.
    if len(smoothed) > width:
        bucket = len(smoothed) / width
        points = [
            sum(smoothed[int(i * bucket):max(int((i + 1) * bucket), int(i * bucket) + 1)])
            / len(smoothed[int(i * bucket):max(int((i + 1) * bucket), int(i * bucket) + 1)])
            for i in range(width)
        ]
    else:
        points = list(smoothed)
    low, high = min(points), max(points)
    span = (high - low) or 1.0
    grid = [[" "] * len(points) for _ in range(height)]
    for x, value in enumerate(points):
        y = int((value - low) / span * (height - 1))
        grid[height - 1 - y][x] = "*"
    lines = ["".join(row) for row in grid]
    lines.append(f"min={format_number(low)} max={format_number(high)} "
                 f"points={len(values)}")
    return "\n".join(lines)


def comparison_table(rows: Sequence[Dict]) -> str:
    if not rows:
        return "(no rows)"
    lines = [
        "| Rank | Agent | Mean reward | Success rate | Mean length |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row.get('rank', '')} | {row.get('agent', '')} | "
            f"{format_number(row.get('mean_reward', 0.0))} | "
            f"{format_number(row.get('success_rate', 0.0))} | "
            f"{format_number(row.get('mean_length', 0.0))} |"
        )
    return "\n".join(lines)


def write_report(result: Dict, path: str, fmt: str = "markdown") -> str:
    from .errors import ValidationError
    from .persistence import _ensure_parent
    if fmt == "markdown":
        content = markdown_report(result)
    elif fmt == "html":
        content = html_report(result)
    elif fmt == "csv":
        content = csv_report([result])
    else:
        raise ValidationError(f"unknown report format {fmt!r}")
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)
    return path
