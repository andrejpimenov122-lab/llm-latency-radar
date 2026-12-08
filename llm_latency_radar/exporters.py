"""Markdown, CSV, and self-contained SVG chart exporters for latency radar rows."""

from __future__ import annotations

import csv
import html
import io
import math
from typing import Any


def _collect_columns(rows: list[dict[str, Any]]) -> list[str]:
    """Collect column names in insertion order across all rows."""
    columns: dict[str, None] = {}
    for row in rows:
        for key in row:
            columns.setdefault(str(key), None)
    return list(columns)


def _format_cell(value: Any) -> str:
    """Format a cell value for Markdown table output."""
    if value is None:
        return ""
    text = str(value)
    return text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ").replace("|", "\\|")


def _format_metric_value(value: float) -> str:
    """Format a numeric metric concisely for SVG labels."""
    if value.is_integer():
        return str(int(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _row_label(row: dict[str, Any], index: int) -> str:
    """Derive a human-readable label for a radar row."""
    if row.get("label"):
        return str(row["label"])
    provider = row.get("provider")
    model = row.get("model")
    if provider and model:
        return f"{provider} / {model}"
    if provider:
        return str(provider)
    if model:
        return str(model)
    for fallback_key in ("name", "id"):
        if row.get(fallback_key):
            return str(row[fallback_key])
    return f"Item {index + 1}"


def _extract_numeric(row: dict[str, Any], metric_key: str) -> float | None:
    """Extract a finite float value for metric_key, or None if unavailable."""
    raw = row.get(metric_key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


def export_markdown_table(rows: list[dict]) -> str:
    """Render a list of row dicts as a GitHub-Flavored Markdown table."""
    if not rows:
        return ""

    columns = _collect_columns(rows)
    if not columns:
        return ""

    header = "| " + " | ".join(_format_cell(col) for col in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, separator]

    for row in rows:
        cells = [_format_cell(row.get(col)) for col in columns]
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def export_csv(rows: list[dict]) -> str:
    """Render a list of row dicts as a UTF-8 CSV string with headers."""
    if not rows:
        return ""

    columns = _collect_columns(rows)
    if not columns:
        return ""

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=columns,
        restval="",
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        normalized = {str(k): ("" if v is None else v) for k, v in row.items()}
        writer.writerow(normalized)

    return buffer.getvalue()


def export_svg_chart(
    rows: list[dict],
    metric_key: str = "p50_ttft_ms",
    title: str = "LLM TTFT Latency (ms)",
) -> str:
    """Generate a valid, self-contained SVG horizontal bar chart for a metric."""
    width = 760
    left_pad = 210
    right_pad = 90
    top_pad = 64
    bottom_pad = 36
    row_height = 36
    bar_height = 22
    chart_width = width - left_pad - right_pad

    escaped_title = html.escape(title, quote=True)
    escaped_metric = html.escape(metric_key, quote=True)

    items: list[tuple[str, float]] = []
    for idx, row in enumerate(rows):
        val = _extract_numeric(row, metric_key)
        if val is not None:
            items.append((_row_label(row, idx), max(0.0, val)))

    if not items:
        height = 140
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-label="{escaped_title}">\n'
            f"  <title>{escaped_title}</title>\n"
            f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="8" />\n'
            f'  <text x="24" y="34" font-family="ui-sans-serif, system-ui, sans-serif" '
            f'font-size="18" font-weight="600" fill="#0f172a">{escaped_title}</text>\n'
            f'  <text x="24" y="84" font-family="ui-sans-serif, system-ui, sans-serif" '
            f'font-size="13" fill="#64748b">No numeric data for metric "{escaped_metric}".</text>\n'
            f"</svg>"
        )

    height = top_pad + len(items) * row_height + bottom_pad
    max_val = max(val for _, val in items)
    scale_max = max_val if max_val > 0 else 1.0
    palette = ("#2563eb", "#0891b2", "#059669", "#7c3aed", "#d97706", "#dc2626")

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escaped_title}">',
        f"  <title>{escaped_title}</title>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="8" />',
        f'  <text x="24" y="32" font-family="ui-sans-serif, system-ui, sans-serif" '
        f'font-size="18" font-weight="600" fill="#0f172a">{escaped_title}</text>',
        f'  <text x="24" y="50" font-family="ui-sans-serif, system-ui, sans-serif" '
        f'font-size="12" fill="#64748b">Metric: {escaped_metric}</text>',
    ]

    # Vertical gridlines at 0%, 25%, 50%, 75%, 100%
    y_grid_top = top_pad - 6
    y_grid_bottom = top_pad + len(items) * row_height
    for step in range(5):
        frac = step / 4
        gx = left_pad + frac * chart_width
        tick_val = _format_metric_value(scale_max * frac)
        parts.append(
            f'  <line x1="{gx:.1f}" y1="{y_grid_top}" x2="{gx:.1f}" y2="{y_grid_bottom}" '
            f'stroke="#e2e8f0" stroke-width="1" />'
        )
        parts.append(
            f'  <text x="{gx:.1f}" y="{y_grid_bottom + 18}" text-anchor="middle" '
            f'font-family="ui-sans-serif, system-ui, sans-serif" font-size="11" '
            f'fill="#64748b">{html.escape(tick_val)}</text>'
        )

    for idx, (label, val) in enumerate(items):
        y = top_pad + idx * row_height
        bar_y = y + (row_height - bar_height) / 2
        bar_w = (val / scale_max) * chart_width if max_val > 0 else 0.0
        color = palette[idx % len(palette)]
        display_label = label if len(label) <= 28 else label[:25] + "..."
        escaped_label = html.escape(display_label)
        val_str = html.escape(_format_metric_value(val))

        parts.append(
            f'  <text x="{left_pad - 12}" y="{bar_y + bar_height / 2 + 4:.1f}" '
            f'text-anchor="end" font-family="ui-sans-serif, system-ui, sans-serif" '
            f'font-size="12" fill="#1e293b">{escaped_label}</text>'
        )
        parts.append(
            f'  <rect x="{left_pad}" y="{bar_y:.1f}" width="{bar_w:.1f}" '
            f'height="{bar_height}" rx="4" fill="{color}" />'
        )
        parts.append(
            f'  <text x="{left_pad + bar_w + 8:.1f}" y="{bar_y + bar_height / 2 + 4:.1f}" '
            f'font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" '
            f'font-weight="500" fill="#0f172a">{val_str}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)
