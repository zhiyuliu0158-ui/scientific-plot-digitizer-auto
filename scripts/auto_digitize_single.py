#!/usr/bin/env python3
"""Automatically digitize simple scientific XY plot images.

The script is designed for use by the scientific-plot-digitizer-auto skill.
It accepts an optional chart plan, extracts series masks, converts pixels to
data coordinates, and writes auditable outputs.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import re
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "black": (0, 0, 0),
    "blue": (31, 119, 180),
    "cyan": (23, 190, 207),
    "gray": (127, 127, 127),
    "grey": (127, 127, 127),
    "green": (44, 160, 44),
    "magenta": (227, 119, 194),
    "orange": (255, 127, 14),
    "purple": (148, 103, 189),
    "red": (214, 39, 40),
    "yellow": (188, 189, 34),
}

OVERLAY_COLORS = [
    (255, 0, 0, 120),
    (0, 128, 255, 120),
    (0, 180, 80, 120),
    (255, 140, 0, 120),
    (180, 70, 220, 120),
    (0, 190, 190, 120),
]


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def safe_id(text: str, default: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9_-]+", "-", text.strip().lower()).strip("-")
    return text or default


def parse_color(value: Any, auto_colors: list[dict[str, Any]] | None = None) -> tuple[int, int, int] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return tuple(int(v) for v in value)
    text = str(value).strip().lower()
    if text.startswith("auto:") and auto_colors:
        try:
            idx = int(text.split(":", 1)[1]) - 1
        except ValueError:
            return None
        if 0 <= idx < len(auto_colors):
            return tuple(int(v) for v in auto_colors[idx]["rgb"])
        return None
    if text in NAMED_COLORS:
        return NAMED_COLORS[text]
    if text.startswith("#"):
        text = text[1:]
    if len(text) == 6 and re.fullmatch(r"[0-9a-f]{6}", text):
        return tuple(int(text[i : i + 2], 16) for i in (0, 2, 4))
    return None


def color_to_hex(rgb: tuple[int, int, int] | list[int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def clamp_roi(roi: list[Any], width: int, height: int) -> list[int]:
    if len(roi) != 4:
        raise ValueError("ROI must be [left, top, right, bottom].")
    left, top, right, bottom = [int(round(float(v))) for v in roi]
    left = max(0, min(width - 1, left))
    top = max(0, min(height - 1, top))
    right = max(left + 1, min(width, right))
    bottom = max(top + 1, min(height, bottom))
    return [left, top, right, bottom]


def longest_true_run(values: np.ndarray) -> tuple[int, int, int]:
    best_start = 0
    best_end = 0
    best_len = 0
    start: int | None = None
    for idx, flag in enumerate(values.tolist() + [False]):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            length = idx - start
            if length > best_len:
                best_start, best_end, best_len = start, idx - 1, length
            start = None
    return best_start, best_end, best_len


def detect_plot_roi(rgb: np.ndarray) -> tuple[list[int], list[str], float]:
    """Estimate plot area from long dark axis lines.

    This deliberately favors conservative fallbacks over overclaiming.
    """
    height, width, _ = rgb.shape
    gray = np.mean(rgb, axis=2)
    dark = gray < 105
    warnings: list[str] = []

    row_runs = []
    for y in range(int(height * 0.25), int(height * 0.97)):
        start, end, length = longest_true_run(dark[y, :])
        row_runs.append((length, y, start, end))
    col_runs = []
    for x in range(0, int(width * 0.65)):
        start, end, length = longest_true_run(dark[:, x])
        col_runs.append((length, x, start, end))

    row_runs.sort(reverse=True)
    col_runs.sort(reverse=True)
    min_row_run = max(30, int(width * 0.18))
    min_col_run = max(30, int(height * 0.18))

    axis_row = row_runs[0] if row_runs and row_runs[0][0] >= min_row_run else None
    axis_col = col_runs[0] if col_runs and col_runs[0][0] >= min_col_run else None

    if axis_row and axis_col:
        _, bottom, x_start, x_end = axis_row
        _, left, y_start, y_end = axis_col
        roi = [
            max(0, min(left, x_start)),
            max(0, y_start),
            min(width, max(left + 1, x_end + 1)),
            min(height, bottom + 1),
        ]
        confidence = 0.74
    else:
        non_bg = np.max(rgb, axis=2) < 248
        ys, xs = np.nonzero(non_bg)
        if len(xs) == 0:
            warnings.append("Could not detect plot content; using full image as ROI.")
            return [0, 0, width, height], warnings, 0.2
        qx1, qx2 = np.percentile(xs, [5, 95])
        qy1, qy2 = np.percentile(ys, [5, 95])
        roi = [int(qx1), int(qy1), int(qx2) + 1, int(qy2) + 1]
        warnings.append("Could not confidently detect axis lines; using content bounding box as ROI.")
        confidence = 0.42

    roi = clamp_roi(roi, width, height)
    if (roi[2] - roi[0]) < width * 0.2 or (roi[3] - roi[1]) < height * 0.2:
        warnings.append("Detected ROI is small; extraction may be cropped incorrectly.")
        confidence = min(confidence, 0.45)
    return roi, warnings, confidence


def group_positions(
    values: list[tuple[int, int, int]],
    max_gap: int = 3,
    combine_spans: bool = False,
) -> list[tuple[int, int, int, int]]:
    """Group nearby line candidates as (position, start, end, length)."""
    if not values:
        return []
    values = sorted(values)
    groups: list[list[tuple[int, int, int]]] = []
    for item in values:
        pos, start, end = item
        if not groups or pos - groups[-1][-1][0] > max_gap:
            groups.append([])
        groups[-1].append(item)
    result = []
    for group in groups:
        if combine_spans:
            pos = int(round(float(np.median([item[0] for item in group]))))
            start = min(item[1] for item in group)
            end = max(item[2] for item in group)
        else:
            best = max(group, key=lambda item: item[2] - item[1])
            pos, start, end = best
        result.append((pos, start, end, end - start + 1))
    return result


def true_runs(values: np.ndarray, min_len: int) -> list[tuple[int, int, int]]:
    runs = []
    start: int | None = None
    for idx, flag in enumerate(values.tolist() + [False]):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            length = idx - start
            if length >= min_len:
                runs.append((start, idx - 1, length))
            start = None
    return runs


def box_inside(inner: list[int], outer: list[int], margin: int = 3) -> bool:
    return (
        inner[0] >= outer[0] - margin
        and inner[1] >= outer[1] - margin
        and inner[2] <= outer[2] + margin
        and inner[3] <= outer[3] + margin
    )


def detect_panel_rois(rgb: np.ndarray) -> list[list[int]]:
    """Find large stitched plot panels and ignore small nested inset boxes."""
    height, width, _ = rgb.shape
    gray = np.mean(rgb, axis=2)
    dark = gray < 120
    h_candidates: list[tuple[int, int, int]] = []
    v_candidates: list[tuple[int, int, int]] = []
    min_h_run = max(60, int(width * 0.35))
    min_v_run = max(60, int(height * 0.16))

    for y in range(height):
        for start, end, length in true_runs(dark[y, :], min_h_run):
            h_candidates.append((y, start, end))
    for x in range(width):
        for start, end, length in true_runs(dark[:, x], min_v_run):
            v_candidates.append((x, start, end))

    h_lines = group_positions(h_candidates)
    v_lines = group_positions(v_candidates, combine_spans=True)
    if len(h_lines) < 2 or len(v_lines) < 2:
        return []

    boxes: list[list[int]] = []
    min_box_w = max(80, int(width * 0.38))
    min_box_h = max(80, int(height * 0.16))
    for top_line, bottom_line in zip(h_lines, h_lines[1:]):
        top_y, _, _, _ = top_line
        bottom_y, _, _, _ = bottom_line
        if bottom_y - top_y < min_box_h:
            continue
        for left_line, right_line in zip(v_lines, v_lines[1:]):
            left_x, left_top, left_bottom, _ = left_line
            right_x, right_top, right_bottom, _ = right_line
            if right_x - left_x < min_box_w:
                continue
            left_covers = left_top <= top_y + 4 and left_bottom >= bottom_y - 4
            right_covers = right_top <= top_y + 4 and right_bottom >= bottom_y - 4
            if not (left_covers and right_covers):
                continue
            box = clamp_roi([left_x, top_y, right_x + 1, bottom_y + 1], width, height)
            boxes.append(box)

    unique: list[list[int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for box in boxes:
        key = tuple(box)
        if key not in seen:
            unique.append(box)
            seen.add(key)

    filtered: list[list[int]] = []
    for box in unique:
        area = (box[2] - box[0]) * (box[3] - box[1])
        nested = False
        for other in unique:
            if box == other:
                continue
            other_area = (other[2] - other[0]) * (other[3] - other[1])
            if area < other_area * 0.65 and box_inside(box, other):
                nested = True
                break
        if not nested:
            filtered.append(box)

    filtered.sort(key=lambda item: (item[1], item[0]))
    return filtered


def detect_inset_rois(rgb: np.ndarray, panel_roi: list[int]) -> list[list[int]]:
    """Detect smaller boxed plots inside a main panel so they can be ignored."""
    left, top, right, bottom = panel_roi
    crop = rgb[top:bottom, left:right]
    if crop.size == 0:
        return []
    panel_h, panel_w, _ = crop.shape
    gray = np.mean(crop, axis=2)
    dark = gray < 210
    min_h_run = max(35, int(panel_w * 0.22))
    min_v_run = max(35, int(panel_h * 0.18))
    h_candidates: list[tuple[int, int, int]] = []
    v_candidates: list[tuple[int, int, int]] = []
    for y in range(panel_h):
        for start, end, _length in true_runs(dark[y, :], min_h_run):
            h_candidates.append((y, start, end))
    for x in range(panel_w):
        for start, end, _length in true_runs(dark[:, x], min_v_run):
            v_candidates.append((x, start, end))

    h_lines = group_positions(h_candidates)
    v_lines = group_positions(v_candidates, combine_spans=True)
    boxes: list[list[int]] = []
    for top_line, bottom_line in zip(h_lines, h_lines[1:]):
        local_top, _, _, _ = top_line
        local_bottom, _, _, _ = bottom_line
        box_h = local_bottom - local_top
        if box_h < 35 or box_h > panel_h * 0.75:
            continue
        for left_line, right_line in zip(v_lines, v_lines[1:]):
            local_left, left_top, left_bottom, _ = left_line
            local_right, right_top, right_bottom, _ = right_line
            box_w = local_right - local_left
            if box_w < 45 or box_w > panel_w * 0.75:
                continue
            if local_left <= 3 or local_right >= panel_w - 3:
                continue
            if local_left <= 3 and local_right >= panel_w - 4:
                continue
            if local_top <= 3 and local_bottom >= panel_h - 4:
                continue
            left_covers = left_top <= local_top + 5 and left_bottom >= local_bottom - 5
            right_covers = right_top <= local_top + 5 and right_bottom >= local_bottom - 5
            if not (left_covers and right_covers):
                continue
            boxes.append(clamp_roi([left + local_left, top + local_top, left + local_right + 1, top + local_bottom + 1], rgb.shape[1], rgb.shape[0]))

    unique: list[list[int]] = []
    for box in boxes:
        if any(all(abs(box[i] - seen[i]) <= 3 for i in range(4)) for seen in unique):
            continue
        unique.append(box)
    unique.sort(key=lambda item: (item[1], item[0]))
    return unique


def extract_json_from_text(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


def parse_range_from_text(text: str, axis_name: str) -> list[float] | None:
    patterns = [
        rf"{axis_name}\s*[_ -]?range\s*(?:[:=]|is|from)?\s*\[?\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)\s*(?:,|~|-|to)\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)",
        rf"{axis_name}\s*axis[^.\n\r]*?([-+]?\d*\.?\d+(?:e[-+]?\d+)?)\s*(?:to|-|~)\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return [float(match.group(1)), float(match.group(2))]
    return None


def plan_from_description(description: str) -> dict[str, Any]:
    parsed = extract_json_from_text(description)
    if parsed:
        return parsed
    plan: dict[str, Any] = {
        "chart_type": "xy_line",
        "description": description.strip(),
        "x_axis": {"scale": "linear"},
        "y_axes": [{"id": "left", "side": "left", "scale": "linear"}],
        "series": [],
    }
    x_range = parse_range_from_text(description, "x")
    y_range = parse_range_from_text(description, "y")
    if x_range:
        plan["x_axis"]["range"] = x_range
    if y_range:
        plan["y_axes"][0]["range"] = y_range
    if re.search(r"log", description, re.I):
        plan["notes"] = "Description mentions log scale; verify which axis is log10."
    return plan


def detect_auto_colors(rgb: np.ndarray, roi: list[int], max_series: int) -> list[dict[str, Any]]:
    left, top, right, bottom = roi
    crop = rgb[top:bottom, left:right]
    if crop.size == 0:
        return []
    arr = crop.reshape(-1, 3).astype(np.float32)
    maxc = arr.max(axis=1)
    minc = arr.min(axis=1)
    chroma = maxc - minc
    mask = (chroma > 35) & (maxc < 245) & (maxc > 40)
    colorful = arr[mask]
    if len(colorful) < 20:
        return []
    r, g, b = colorful[:, 0], colorful[:, 1], colorful[:, 2]
    hue = np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b))
    hue = (hue + 360) % 360
    bins = np.floor(hue / 12).astype(int)
    result = []
    for bin_id in np.unique(bins):
        member = colorful[bins == bin_id]
        if len(member) < 20:
            continue
        mean_rgb = np.median(member, axis=0).astype(int)
        result.append(
            {
                "id": f"auto:{len(result) + 1}",
                "rgb": [int(mean_rgb[0]), int(mean_rgb[1]), int(mean_rgb[2])],
                "hex": color_to_hex(mean_rgb),
                "pixel_count": int(len(member)),
                "hue_bin": int(bin_id),
            }
        )
    result.sort(key=lambda item: item["pixel_count"], reverse=True)
    result = result[:max_series]
    for idx, item in enumerate(result, start=1):
        item["id"] = f"auto:{idx}"
    return result


def normalize_baseline(
    axis: dict[str, Any],
    roi: list[int],
    kind: str,
    warnings: list[str],
    rgb: np.ndarray | None,
) -> tuple[list[float], float, str] | None:
    if kind == "x":
        return None
    if "baseline" in axis and isinstance(axis["baseline"], dict) and "pixel" in axis["baseline"]:
        value = float(axis["baseline"].get("value", 0.0))
        return [float(axis["baseline"]["pixel"][0]), float(axis["baseline"]["pixel"][1])], value, "baseline"
    if "zero_pixel" in axis:
        zero_pixel = axis["zero_pixel"]
        if isinstance(zero_pixel, (list, tuple)) and len(zero_pixel) == 2:
            return [float(zero_pixel[0]), float(zero_pixel[1])], 0.0, "zero_axis"
    if "zero_axis_pixel_y" in axis:
        return [float(roi[0]), float(axis["zero_axis_pixel_y"])], 0.0, "zero_axis"
    if axis.get("detect_zero_axis") and rgb is not None:
        detected = detect_horizontal_axis_value_pixel(rgb, roi)
        if detected is not None:
            warnings.append(f"Detected non-frame zero axis at pixel y={detected}.")
            return [float(roi[0]), float(detected)], 0.0, "detected_zero_axis"
    return None


def detect_horizontal_axis_value_pixel(rgb: np.ndarray, roi: list[int]) -> int | None:
    left, top, right, bottom = roi
    crop = rgb[top:bottom, left:right]
    if crop.size == 0:
        return None
    dark = np.mean(crop, axis=2) < 135
    width = right - left
    candidates: list[tuple[int, int, int]] = []
    for local_y in range(4, max(4, bottom - top - 4)):
        start, end, length = longest_true_run(dark[local_y, :])
        if length >= width * 0.45:
            y = top + local_y
            if abs(y - (bottom - 1)) <= 3 or abs(y - top) <= 3:
                continue
            candidates.append((length, y, end - start))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return int(candidates[0][1])


def normalize_axis(
    axis: dict[str, Any],
    roi: list[int],
    kind: str,
    warnings: list[str],
    rgb: np.ndarray | None = None,
) -> dict[str, Any]:
    out = dict(axis or {})
    out["scale"] = out.get("scale", "linear")
    if out["scale"] not in ("linear", "log10"):
        warnings.append(f"Unsupported {kind} scale {out['scale']!r}; using linear.")
        out["scale"] = "linear"
    if "calibration" in out and len(out["calibration"]) >= 2:
        out["calibration"] = out["calibration"][:2]
        out["calibration_source"] = "explicit"
        return out
    if "range" in out and len(out["range"]) == 2:
        v1, v2 = [float(out["range"][0]), float(out["range"][1])]
        if kind == "x":
            p1 = [roi[0], roi[3] - 1]
            p2 = [roi[2] - 1, roi[3] - 1]
        else:
            baseline = normalize_baseline(out, roi, kind, warnings, rgb)
            if baseline:
                base_pixel, base_value, base_source = baseline
                if abs(base_value - v1) <= abs(base_value - v2):
                    other_value = v2
                    other_pixel = [base_pixel[0], roi[1]]
                else:
                    other_value = v1
                    other_pixel = [base_pixel[0], roi[3] - 1]
                p1 = [int(round(base_pixel[0])), int(round(base_pixel[1]))]
                p2 = [int(round(other_pixel[0])), int(round(other_pixel[1]))]
                out["calibration"] = [{"pixel": p1, "value": base_value}, {"pixel": p2, "value": other_value}]
                out["calibration_source"] = f"range_plus_{base_source}"
                if v1 < base_value < v2:
                    warnings.append(
                        f"{kind} range spans the baseline value; calibration uses baseline plus one frame edge."
                    )
                return out
            p1 = [roi[0], roi[3] - 1]
            p2 = [roi[0], roi[1]]
        out["calibration"] = [{"pixel": p1, "value": v1}, {"pixel": p2, "value": v2}]
        out["calibration_source"] = "range_plus_roi"
        return out
    if kind == "x":
        out["range"] = [0.0, 1.0]
        out["calibration"] = [
            {"pixel": [roi[0], roi[3] - 1], "value": 0.0},
            {"pixel": [roi[2] - 1, roi[3] - 1], "value": 1.0},
        ]
    else:
        out["range"] = [0.0, 1.0]
        out["calibration"] = [
            {"pixel": [roi[0], roi[3] - 1], "value": 0.0},
            {"pixel": [roi[0], roi[1]], "value": 1.0},
        ]
    out["calibration_source"] = "normalized_fallback"
    warnings.append(f"Missing {kind}-axis range/calibration; using normalized 0-1 coordinates.")
    return out


def normalize_plan(
    plan: dict[str, Any],
    rgb: np.ndarray,
    description: str,
    max_series: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    height, width, _ = rgb.shape
    warnings: list[str] = []
    for item in plan.get("warnings", []):
        warnings.append(str(item))
    for item in plan.get("known_limitations", []):
        warnings.append(str(item))
    roi_confidence = 0.0
    if "roi" in plan:
        roi = clamp_roi(plan["roi"], width, height)
        roi_confidence = 0.9
    else:
        roi, roi_warnings, roi_confidence = detect_plot_roi(rgb)
        warnings.extend(roi_warnings)

    exclude_regions = []
    for idx, item in enumerate(plan.get("exclude_regions", []), start=1):
        if isinstance(item, dict) and "roi" in item:
            exclude_regions.append(
                {
                    "id": item.get("id", f"exclude-{idx}"),
                    "roi": clamp_roi(item["roi"], width, height),
                    "reason": item.get("reason", ""),
                }
            )
        elif isinstance(item, list):
            exclude_regions.append({"id": f"exclude-{idx}", "roi": clamp_roi(item, width, height), "reason": ""})

    auto_colors = detect_auto_colors(rgb, roi, max_series)
    x_axis = normalize_axis(plan.get("x_axis", {}), roi, "x", warnings, rgb)
    y_axes_in = plan.get("y_axes") or [{"id": "left", "side": "left"}]
    y_axes = []
    for idx, y_axis in enumerate(y_axes_in):
        axis = dict(y_axis)
        axis.setdefault("id", "left" if idx == 0 else f"y{idx + 1}")
        axis.setdefault("side", "left" if idx == 0 else "right")
        y_axes.append(normalize_axis(axis, roi, f"y-axis {axis['id']}", warnings, rgb))

    series_in = plan.get("series") or []
    if not series_in:
        if auto_colors:
            series_in = [
                {
                    "id": safe_id(color["id"], f"series-{idx}"),
                    "name": color["id"],
                    "color": color["id"],
                    "mode": "color",
                    "trace": "line",
                    "y_axis": y_axes[0]["id"],
                }
                for idx, color in enumerate(auto_colors, start=1)
            ]
        else:
            series_in = [
                {
                    "id": "series-1",
                    "name": "Series 1",
                    "color": "black",
                    "mode": "dark",
                    "trace": "line",
                    "y_axis": y_axes[0]["id"],
                }
            ]
            warnings.append("No colored series detected; falling back to dark-pixel extraction.")

    y_axis_ids = {axis["id"] for axis in y_axes}
    series = []
    for idx, item in enumerate(series_in, start=1):
        s = dict(item)
        s.setdefault("id", safe_id(str(s.get("name", "")), f"series-{idx}"))
        s.setdefault("name", s["id"])
        s.setdefault("trace", "line")
        s.setdefault("line_stat", "median")
        s.setdefault("min_area", 8)
        s.setdefault("tolerance", 45.0)
        s.setdefault("threshold", 90)
        if not s.get("y_axis"):
            s["y_axis"] = y_axes[0]["id"]
        elif s.get("y_axis") not in y_axis_ids:
            s["y_axis"] = y_axes[0]["id"]
            warnings.append(f"Series {s['id']} had missing/unknown y_axis; using {s['y_axis']}.")
        color = parse_color(s.get("color"), auto_colors)
        if color:
            s["target_rgb"] = [int(color[0]), int(color[1]), int(color[2])]
            s.setdefault("target_hex", color_to_hex(color))
            s.setdefault("mode", "color" if s.get("color") != "black" else "dark")
        else:
            s.setdefault("mode", "dark")
            if s.get("color"):
                warnings.append(f"Could not parse color for series {s['id']}; using {s['mode']} mode.")
        trace_aliases = {
            "marker": "marker_curve",
            "markers": "marker_curve",
            "marker_line": "marker_curve",
            "marker_curve": "marker_curve",
        }
        s["trace"] = trace_aliases.get(str(s["trace"]), s["trace"])
        if s["trace"] not in ("line", "dashed_line", "scatter", "bars", "marker_curve"):
            warnings.append(f"Unsupported trace {s['trace']!r} for series {s['id']}; using line.")
            s["trace"] = "line"
        if "line_pick" in s and s["line_pick"] not in (
            "mean",
            "median",
            "min",
            "max",
            "top",
            "bottom",
            "guide",
            "above_reference",
            "below_reference",
        ):
            warnings.append(f"Unsupported line_pick {s['line_pick']!r} for series {s['id']}; using median.")
            s["line_pick"] = "median"
        if s["mode"] not in ("color", "dark", "non-white"):
            warnings.append(f"Unsupported mode {s['mode']!r} for series {s['id']}; using color.")
            s["mode"] = "color"
        if "roi" in s:
            s["roi"] = clamp_roi(s["roi"], width, height)
        series.append(s)

    resolved = {
        "chart_type": plan.get("chart_type", "xy_line"),
        "description": plan.get("description", description),
        "notes": plan.get("notes", ""),
        "image_size": [width, height],
        "roi": roi,
        "exclude_regions": exclude_regions,
        "x_axis": x_axis,
        "y_axes": y_axes,
        "series": series,
        "auto_detected_colors": auto_colors,
        "warnings": warnings,
    }
    confidence = {
        "roi_confidence": roi_confidence,
        "axis_confidence": axis_confidence(x_axis, y_axes),
    }
    return resolved, confidence


def axis_confidence(x_axis: dict[str, Any], y_axes: list[dict[str, Any]]) -> float:
    sources = [x_axis.get("calibration_source", "explicit")]
    sources.extend(axis.get("calibration_source", "explicit") for axis in y_axes)
    scores = {
        "explicit": 0.95,
        "range_plus_baseline": 0.9,
        "range_plus_zero_axis": 0.88,
        "range_plus_detected_zero_axis": 0.82,
        "range_plus_roi": 0.78,
        "normalized_fallback": 0.32,
    }
    return float(np.mean([scores.get(source, 0.5) for source in sources]))


def transform_axis(pixel: float, p1: float, v1: float, p2: float, v2: float, scale: str) -> float:
    if p1 == p2:
        raise ValueError("Calibration pixel coordinates must not be identical.")
    t = (pixel - p1) / (p2 - p1)
    if scale == "linear":
        return v1 + t * (v2 - v1)
    if scale == "log10":
        if v1 <= 0 or v2 <= 0:
            raise ValueError("Log10 calibration values must be positive.")
        return 10 ** (math.log10(v1) + t * (math.log10(v2) - math.log10(v1)))
    raise ValueError(f"Unsupported scale: {scale}")


def inverse_transform_axis(value: float, p1: float, v1: float, p2: float, v2: float, scale: str) -> float:
    if v1 == v2:
        raise ValueError("Calibration values must not be identical.")
    if scale == "linear":
        t = (value - v1) / (v2 - v1)
    elif scale == "log10":
        if value <= 0 or v1 <= 0 or v2 <= 0:
            raise ValueError("Log10 calibration values must be positive.")
        t = (math.log10(value) - math.log10(v1)) / (math.log10(v2) - math.log10(v1))
    else:
        raise ValueError(f"Unsupported scale: {scale}")
    return p1 + t * (p2 - p1)


def axis_value_to_pixel(value: float, axis: dict[str, Any], coordinate: str) -> float:
    c1, c2 = axis["calibration"]
    idx = 0 if coordinate == "x" else 1
    return inverse_transform_axis(
        value,
        float(c1["pixel"][idx]),
        float(c1["value"]),
        float(c2["pixel"][idx]),
        float(c2["value"]),
        axis["scale"],
    )


def pixel_to_data(x: float, y: float, x_axis: dict[str, Any], y_axis: dict[str, Any]) -> tuple[float, float]:
    xc1, xc2 = x_axis["calibration"]
    yc1, yc2 = y_axis["calibration"]
    xv = transform_axis(
        x,
        float(xc1["pixel"][0]),
        float(xc1["value"]),
        float(xc2["pixel"][0]),
        float(xc2["value"]),
        x_axis["scale"],
    )
    yv = transform_axis(
        y,
        float(yc1["pixel"][1]),
        float(yc1["value"]),
        float(yc2["pixel"][1]),
        float(yc2["value"]),
        y_axis["scale"],
    )
    return xv, yv


def build_mask(crop: np.ndarray, series: dict[str, Any]) -> np.ndarray:
    if series["mode"] == "color":
        target = np.array(series.get("target_rgb", [0, 0, 0]), dtype=np.int32)
        diff = crop.astype(np.int32) - target
        return np.sqrt(np.sum(diff * diff, axis=2)) <= float(series.get("tolerance", 45.0))
    if series["mode"] == "dark":
        return np.max(crop, axis=2) <= int(series.get("threshold", 90))
    if series["mode"] == "non-white":
        return np.min(255 - crop, axis=2) >= int(series.get("threshold", 90))
    raise ValueError(f"Unsupported mode: {series['mode']}")


def clean_mask(mask: np.ndarray, mode: str) -> np.ndarray:
    cleaned = mask.copy()
    height, width = cleaned.shape
    if height < 3 or width < 3:
        return cleaned
    cleaned[0:2, :] = False
    cleaned[-2:, :] = False
    cleaned[:, 0:2] = False
    cleaned[:, -2:] = False
    if mode in ("dark", "non-white"):
        row_counts = cleaned.sum(axis=1)
        col_counts = cleaned.sum(axis=0)
        cleaned[row_counts > width * 0.65, :] = False
        cleaned[:, col_counts > height * 0.65] = False
    return cleaned


def apply_exclusions(mask: np.ndarray, series_roi: list[int], exclude_regions: list[dict[str, Any]]) -> np.ndarray:
    if not exclude_regions:
        return mask
    cleaned = mask.copy()
    left, top, right, bottom = series_roi
    for item in exclude_regions:
        ex_left, ex_top, ex_right, ex_bottom = item["roi"]
        ix_left = max(left, ex_left)
        iy_top = max(top, ex_top)
        ix_right = min(right, ex_right)
        iy_bottom = min(bottom, ex_bottom)
        if ix_left >= ix_right or iy_top >= iy_bottom:
            continue
        cleaned[iy_top - top : iy_bottom - top, ix_left - left : ix_right - left] = False
    return cleaned


def moving_median(values: list[float], window: int) -> list[float]:
    if window <= 1 or len(values) < 3:
        return values
    radius = max(1, window // 2)
    smoothed = []
    for idx in range(len(values)):
        lo = max(0, idx - radius)
        hi = min(len(values), idx + radius + 1)
        smoothed.append(float(np.median(values[lo:hi])))
    return smoothed


def column_runs(values: np.ndarray, max_gap: int = 1) -> list[tuple[float, int]]:
    if len(values) == 0:
        return []
    ys = sorted(int(v) for v in values.tolist())
    runs: list[tuple[int, int, int]] = []
    start = ys[0]
    prev = ys[0]
    count = 1
    for y in ys[1:]:
        if y <= prev + max_gap + 1:
            prev = y
            count += 1
            continue
        runs.append((start, prev, count))
        start = prev = y
        count = 1
    runs.append((start, prev, count))
    return [((start + end) / 2.0, count) for start, end, count in runs]


def interpolate_guide_y(series: dict[str, Any], x_value: float) -> float | None:
    raw = series.get("guide_points") or series.get("guide")
    if not raw:
        return None
    points: list[tuple[float, float]] = []
    for item in raw:
        if isinstance(item, dict):
            points.append((float(item["x"]), float(item["y"])))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            points.append((float(item[0]), float(item[1])))
    if not points:
        return None
    points.sort()
    if x_value <= points[0][0]:
        return points[0][1]
    if x_value >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x_value <= x1:
            if x1 == x0:
                return y0
            frac = (x_value - x0) / (x1 - x0)
            return y0 + frac * (y1 - y0)
    return None


def nearest_reference_pixel_y(rows: list[dict[str, Any]], px: float) -> float | None:
    if not rows:
        return None
    nearest = min(rows, key=lambda row: abs(float(row["pixel_x"]) - px))
    if abs(float(nearest["pixel_x"]) - px) > 3:
        return None
    return float(nearest["pixel_y"])


def choose_line_y(
    column_y: np.ndarray,
    px: float,
    x_value: float,
    y_axis: dict[str, Any],
    series: dict[str, Any],
    rows_by_series: dict[str, list[dict[str, Any]]] | None,
) -> float | None:
    if len(column_y) == 0:
        return None
    pick = str(series.get("line_pick", series.get("line_stat", "median")))
    if pick == "mean":
        return float(np.mean(column_y))
    if pick == "median":
        return float(np.median(column_y))
    if pick == "min":
        return float(np.min(column_y))
    if pick == "max":
        return float(np.max(column_y))

    centers = column_runs(column_y)
    if not centers:
        return None
    if pick == "top":
        return min(centers, key=lambda item: (item[0], -item[1]))[0]
    if pick == "bottom":
        return max(centers, key=lambda item: (item[0], item[1]))[0]
    if pick == "guide":
        guide_y = interpolate_guide_y(series, x_value)
        if guide_y is None:
            return None
        target_py = axis_value_to_pixel(guide_y, y_axis, "y")
        return min(centers, key=lambda item: (abs(item[0] - target_py), -item[1]))[0]
    if pick in ("above_reference", "below_reference"):
        ref_id = series.get("reference_series") or series.get("reference")
        if not ref_id or rows_by_series is None:
            return None
        ref_py = nearest_reference_pixel_y(rows_by_series.get(str(ref_id), []), px)
        if ref_py is None:
            return None
        sep = float(series.get("min_sep_px", series.get("min_reference_gap_px", 3.0)))
        if pick == "above_reference":
            candidates = [item for item in centers if item[0] < ref_py - sep]
        else:
            candidates = [item for item in centers if item[0] > ref_py + sep]
        if not candidates:
            return None
        mode = str(series.get("reference_pick", "nearest"))
        if mode == "farthest":
            return max(candidates, key=lambda item: abs(item[0] - ref_py))[0]
        return min(candidates, key=lambda item: (abs(item[0] - ref_py), -item[1]))[0]
    return float(np.median(column_y))


def group_line(
    mask: np.ndarray,
    roi: list[int],
    x_axis: dict[str, Any],
    y_axis: dict[str, Any],
    series: dict[str, Any],
    sample_every: int,
    smooth_window: int,
    rows_by_series: dict[str, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    left, top, _, _ = roi
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    rows_raw: list[tuple[float, float]] = []
    for local_x in sorted(set(xs.tolist())):
        if sample_every > 1 and (local_x % sample_every) != 0:
            continue
        column_y = ys[xs == local_x].astype(float) + top
        px = float(left + local_x)
        xval, _ = pixel_to_data(px, float(top), x_axis, y_axis)
        py = choose_line_y(column_y, px, xval, y_axis, series, rows_by_series)
        if py is None:
            continue
        rows_raw.append((px, float(py)))
    if not rows_raw:
        return []
    pxs = [p[0] for p in rows_raw]
    pys = moving_median([p[1] for p in rows_raw], smooth_window)
    rows = []
    for px, py in zip(pxs, pys, strict=False):
        xval, yval = pixel_to_data(px, py, x_axis, y_axis)
        rows.append(base_row(series, xval, yval, px, py))
    return rows


def distance_to_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    abx = bx - ax
    aby = by - ay
    denom = abx * abx + aby * aby
    if denom == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / denom))
    qx = ax + t * abx
    qy = ay + t * aby
    return math.hypot(px - qx, py - qy)


def point_in_triangle(px: float, py: float, vertices: list[tuple[float, float]]) -> bool:
    (x0, y0), (x1, y1), (x2, y2) = vertices
    den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if den == 0:
        return False
    a = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den
    b = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den
    c = 1.0 - a - b
    return a >= 0 and b >= 0 and c >= 0


def marker_template(
    shape: str,
    radius: int,
    orientation: str = "up",
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Return positive/inner/outer offsets for marker template matching."""
    shape = shape.lower().strip()
    radius = max(2, int(radius))
    reach = radius + 2
    positive: list[tuple[int, int]] = []
    inner: list[tuple[int, int]] = []
    outer: list[tuple[int, int]] = []

    if shape in ("square", "box"):
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                m = max(abs(dx), abs(dy))
                if radius - 1 <= m <= radius + 1:
                    positive.append((dy, dx))
                elif m < radius - 1:
                    inner.append((dy, dx))
                elif m <= radius + 2:
                    outer.append((dy, dx))
        return positive, inner, outer

    if shape in ("circle", "circ", "o"):
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                dist = math.hypot(dx, dy)
                if abs(dist - radius) <= 1.0:
                    positive.append((dy, dx))
                elif dist < radius - 1.3:
                    inner.append((dy, dx))
                elif radius + 1.0 < dist <= radius + 2.5:
                    outer.append((dy, dx))
        return positive, inner, outer

    if shape in ("triangle", "tri", "^"):
        if orientation == "down":
            vertices = [(0.0, float(radius)), (-float(radius), -float(radius)), (float(radius), -float(radius))]
        else:
            vertices = [(0.0, -float(radius)), (-float(radius), float(radius)), (float(radius), float(radius))]
        edges = [(vertices[0], vertices[1]), (vertices[1], vertices[2]), (vertices[2], vertices[0])]
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                edge_dist = min(distance_to_segment(dx, dy, ax, ay, bx, by) for (ax, ay), (bx, by) in edges)
                if edge_dist <= 1.0:
                    positive.append((dy, dx))
                elif point_in_triangle(dx, dy, vertices) and edge_dist > 1.4:
                    inner.append((dy, dx))
                elif max(abs(dx), abs(dy)) <= reach:
                    outer.append((dy, dx))
        return positive, inner, outer

    # Generic cross marker fallback.
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            if abs(dx) <= 1 or abs(dy) <= 1:
                positive.append((dy, dx))
            elif max(abs(dx), abs(dy)) <= radius:
                inner.append((dy, dx))
            elif max(abs(dx), abs(dy)) <= reach:
                outer.append((dy, dx))
    return positive, inner, outer


def score_marker_center(
    mask: np.ndarray,
    cy: int,
    cx: int,
    positive: list[tuple[int, int]],
    inner: list[tuple[int, int]],
    outer: list[tuple[int, int]],
    inner_penalty: float,
    outer_penalty: float,
) -> tuple[float, float, float, float]:
    pos_cov = sum(1 for dy, dx in positive if mask[cy + dy, cx + dx]) / max(1, len(positive))
    inner_cov = sum(1 for dy, dx in inner if mask[cy + dy, cx + dx]) / max(1, len(inner)) if inner else 0.0
    outer_cov = sum(1 for dy, dx in outer if mask[cy + dy, cx + dx]) / max(1, len(outer)) if outer else 0.0
    return pos_cov - inner_penalty * inner_cov - outer_penalty * outer_cov, pos_cov, inner_cov, outer_cov


def candidate_marker_centers(
    mask: np.ndarray,
    positive: list[tuple[int, int]],
    margin: int,
) -> set[tuple[int, int]]:
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    centers: set[tuple[int, int]] = set()
    for y, x in zip(ys.tolist(), xs.tolist(), strict=False):
        for dy, dx in positive:
            cy = int(y - dy)
            cx = int(x - dx)
            if margin <= cy < height - margin and margin <= cx < width - margin:
                centers.add((cy, cx))
    return centers


def marker_guide_accepts(
    series: dict[str, Any],
    x_axis: dict[str, Any],
    y_axis: dict[str, Any],
    px: float,
    py: float,
    roi_top: int,
) -> bool:
    window = series.get("guide_window_px", series.get("marker_guide_window_px"))
    if window is None:
        return True
    x_value, _ = pixel_to_data(px, float(roi_top), x_axis, y_axis)
    guide_value = interpolate_guide_y(series, x_value)
    if guide_value is None:
        return True
    guide_py = axis_value_to_pixel(guide_value, y_axis, "y")
    return abs(py - guide_py) <= float(window)


def group_marker_curve(
    mask: np.ndarray,
    roi: list[int],
    x_axis: dict[str, Any],
    y_axis: dict[str, Any],
    series: dict[str, Any],
) -> list[dict[str, Any]]:
    left, top, _, _ = roi
    shape = str(series.get("marker_shape", series.get("marker", "circle"))).lower()
    orientation = str(series.get("marker_orientation", "up"))
    radii = series.get("marker_radii")
    if radii is None:
        radii = [series.get("marker_radius", series.get("marker_size", 4))]
    if not isinstance(radii, list):
        radii = [radii]
    min_score = float(series.get("marker_score_threshold", 0.50))
    min_pos = float(series.get("marker_min_positive_fraction", 0.30))
    min_dist = float(series.get("marker_min_dist_px", 6.0))
    inner_penalty = float(series.get("marker_inner_penalty", 0.12))
    outer_penalty = float(series.get("marker_outer_penalty", 0.08))

    candidates: list[tuple[float, float, float, float, float, int, int, int]] = []
    for raw_radius in radii:
        radius = max(2, int(round(float(raw_radius))))
        positive, inner, outer = marker_template(shape, radius, orientation)
        margin = radius + 3
        for cy, cx in candidate_marker_centers(mask, positive, margin):
            px = float(left + cx)
            py = float(top + cy)
            if not marker_guide_accepts(series, x_axis, y_axis, px, py, top):
                continue
            score, pos_cov, inner_cov, outer_cov = score_marker_center(
                mask,
                cy,
                cx,
                positive,
                inner,
                outer,
                inner_penalty,
                outer_penalty,
            )
            if score >= min_score and pos_cov >= min_pos:
                candidates.append((score, pos_cov, inner_cov, outer_cov, float(radius), cx, cy, len(positive)))

    candidates.sort(reverse=True)
    selected: list[tuple[float, float, float, float, float, int, int, int]] = []
    for item in candidates:
        _, _, _, _, _, cx, cy, _ = item
        if all((cx - sx) ** 2 + (cy - sy) ** 2 >= min_dist**2 for _, _, _, _, _, sx, sy, _ in selected):
            selected.append(item)
    selected.sort(key=lambda item: (item[5], item[6]))

    rows = []
    for idx, (score, pos_cov, inner_cov, outer_cov, radius, cx, cy, _pos_count) in enumerate(selected, start=1):
        px = float(left + cx)
        py = float(top + cy)
        xval, yval = pixel_to_data(px, py, x_axis, y_axis)
        row = base_row(series, xval, yval, px, py)
        row["component_id"] = idx
        row["marker_shape"] = shape
        row["marker_radius_px"] = radius
        row["marker_score"] = score
        row["marker_positive_fraction"] = pos_cov
        row["marker_inner_fraction"] = inner_cov
        row["marker_outer_fraction"] = outer_cov
        rows.append(row)
    return rows


def connected_components(mask: np.ndarray, min_area: int) -> list[dict[str, float]]:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components: list[dict[str, float]] = []
    neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for y in range(height):
        for x in range(width):
            if not mask[y, x] or visited[y, x]:
                continue
            q: deque[tuple[int, int]] = deque([(x, y)])
            visited[y, x] = True
            coords: list[tuple[int, int]] = []
            while q:
                cx, cy = q.popleft()
                coords.append((cx, cy))
                for dx, dy in neighbors:
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < width and 0 <= ny < height and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((nx, ny))
            if len(coords) < min_area:
                continue
            arr = np.array(coords, dtype=float)
            components.append(
                {
                    "area": float(len(coords)),
                    "cx": float(np.mean(arr[:, 0])),
                    "cy": float(np.mean(arr[:, 1])),
                    "min_x": float(np.min(arr[:, 0])),
                    "max_x": float(np.max(arr[:, 0])),
                    "min_y": float(np.min(arr[:, 1])),
                    "max_y": float(np.max(arr[:, 1])),
                }
            )
    components.sort(key=lambda c: (c["cx"], c["cy"]))
    return components


def group_scatter(
    mask: np.ndarray,
    roi: list[int],
    x_axis: dict[str, Any],
    y_axis: dict[str, Any],
    series: dict[str, Any],
) -> list[dict[str, Any]]:
    left, top, _, _ = roi
    rows = []
    for idx, comp in enumerate(connected_components(mask, int(series.get("min_area", 8))), start=1):
        px = float(left + comp["cx"])
        py = float(top + comp["cy"])
        xval, yval = pixel_to_data(px, py, x_axis, y_axis)
        row = base_row(series, xval, yval, px, py)
        row["component_id"] = idx
        row["area_px"] = comp["area"]
        rows.append(row)
    return rows


def group_bars(
    mask: np.ndarray,
    roi: list[int],
    x_axis: dict[str, Any],
    y_axis: dict[str, Any],
    series: dict[str, Any],
) -> list[dict[str, Any]]:
    left, top, _, _ = roi
    rows = []
    y_base_pixel = float(y_axis["calibration"][0]["pixel"][1])
    _, y_base = pixel_to_data(float(left), y_base_pixel, x_axis, y_axis)
    for idx, comp in enumerate(connected_components(mask, int(series.get("min_area", 8))), start=1):
        px = float(left + (comp["min_x"] + comp["max_x"]) / 2.0)
        py = float(top + comp["min_y"])
        xval, y_top = pixel_to_data(px, py, x_axis, y_axis)
        row = base_row(series, xval, y_top, px, py)
        row["component_id"] = idx
        row["area_px"] = comp["area"]
        row["y_base"] = y_base
        row["height_from_baseline"] = y_top - y_base
        row["pixel_y_bottom"] = float(top + comp["max_y"])
        rows.append(row)
    return rows


def base_row(series: dict[str, Any], xval: float, yval: float, px: float, py: float) -> dict[str, Any]:
    return {
        "series_id": series["id"],
        "series_name": series.get("name", series["id"]),
        "y_axis": series["y_axis"],
        "trace": series["trace"],
        "x": xval,
        "y": yval,
        "pixel_x": px,
        "pixel_y": py,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_excel(path: Path, rows: list[dict[str, Any]]) -> bool:
    try:
        import pandas as pd
    except ImportError:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_excel(path, index=False)
    return True


def draw_overlay(
    image: Image.Image,
    masks: list[tuple[np.ndarray, list[int], dict[str, Any]]],
    rows: list[dict[str, Any]],
    roi: list[int],
    exclude_regions: list[dict[str, Any]],
    path: Path,
) -> None:
    overlay = image.convert("RGBA")
    layer = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
    draw_layer = ImageDraw.Draw(layer)
    draw_layer.rectangle(tuple(roi), outline=(255, 165, 0, 255), width=2)
    for item in exclude_regions:
        draw_layer.rectangle(tuple(item["roi"]), outline=(255, 0, 255, 220), width=2)
    for idx, (mask, sroi, _series) in enumerate(masks):
        left, top, _, _ = sroi
        color = OVERLAY_COLORS[idx % len(OVERLAY_COLORS)]
        mask_image = Image.fromarray((mask.astype(np.uint8) * 150), mode="L")
        color_img = Image.new("RGBA", mask_image.size, color)
        layer.paste(color_img, (left, top), mask_image)
    overlay = Image.alpha_composite(overlay, layer)
    draw = ImageDraw.Draw(overlay)
    for row in rows:
        px = row.get("pixel_x")
        py = row.get("pixel_y")
        if px is None or py is None:
            continue
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(0, 255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay.convert("RGB").save(path)


def value_range(axis: dict[str, Any]) -> tuple[float, float]:
    if "range" in axis and len(axis["range"]) == 2:
        return float(axis["range"][0]), float(axis["range"][1])
    c1, c2 = axis["calibration"]
    return float(c1["value"]), float(c2["value"])


def data_to_plot_pixel(value: float, axis: dict[str, Any], low_px: float, high_px: float) -> float:
    v1, v2 = value_range(axis)
    if axis["scale"] == "log10":
        if value <= 0 or v1 <= 0 or v2 <= 0:
            return float("nan")
        t = (math.log10(value) - math.log10(v1)) / (math.log10(v2) - math.log10(v1))
    else:
        t = (value - v1) / (v2 - v1)
    return low_px + t * (high_px - low_px)


def ticks_for_axis(axis: dict[str, Any]) -> list[float]:
    ticks = axis.get("ticks") or axis.get("major_ticks")
    if ticks:
        return [float(value) for value in ticks]
    v1, v2 = value_range(axis)
    if v1 == v2:
        return [v1]
    raw_step = abs(v2 - v1) / 5
    magnitude = 10 ** math.floor(math.log10(raw_step)) if raw_step else 1.0
    fraction = raw_step / magnitude
    if fraction <= 1:
        nice_fraction = 1
    elif fraction <= 2:
        nice_fraction = 2
    elif fraction <= 5:
        nice_fraction = 5
    else:
        nice_fraction = 10
    step = nice_fraction * magnitude
    start = math.ceil(min(v1, v2) / step) * step
    stop = max(v1, v2)
    out: list[float] = []
    value = start
    guard = 0
    while value <= stop + step * 0.25 and guard < 20:
        out.append(0.0 if abs(value) < step * 1e-9 else value)
        value += step
        guard += 1
    return out


def format_tick(value: float) -> str:
    if value == 0:
        return "0"
    abs_value = abs(value)
    if abs_value >= 1000 or abs_value < 0.001:
        return f"{value:.1e}"
    if abs_value >= 100:
        return f"{value:.0f}"
    if abs_value >= 10:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{value:.3f}".rstrip("0").rstrip(".")


def draw_replot(rows: list[dict[str, Any]], plan: dict[str, Any], path: Path) -> None:
    width, height = 900, 620
    margin_left, margin_top, margin_right, margin_bottom = 90, 40, 70, 80
    plot_left, plot_top = margin_left, margin_top
    plot_right, plot_bottom = width - margin_right, height - margin_bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((plot_left, plot_top, plot_right, plot_bottom), outline=(0, 0, 0), width=1)
    x_axis = plan["x_axis"]
    y_axis_map = {axis["id"]: axis for axis in plan["y_axes"]}
    primary_y_axis = plan["y_axes"][0]
    series_map = {series["id"]: series for series in plan.get("series", [])}
    for tick in ticks_for_axis(x_axis):
        px = data_to_plot_pixel(tick, x_axis, plot_left, plot_right)
        if not math.isfinite(px):
            continue
        draw.line((px, plot_top, px, plot_bottom), fill=(225, 225, 225), width=1)
        draw.line((px, plot_bottom, px, plot_bottom + 6), fill=(0, 0, 0), width=1)
        label = format_tick(tick)
        text_width = draw.textlength(label)
        draw.text((px - text_width / 2, plot_bottom + 10), label, fill=(0, 0, 0))
    for tick in ticks_for_axis(primary_y_axis):
        py = data_to_plot_pixel(tick, primary_y_axis, plot_bottom, plot_top)
        if not math.isfinite(py):
            continue
        draw.line((plot_left, py, plot_right, py), fill=(225, 225, 225), width=1)
        draw.line((plot_left - 6, py, plot_left, py), fill=(0, 0, 0), width=1)
        label = format_tick(tick)
        text_width = draw.textlength(label)
        draw.text((plot_left - 12 - text_width, py - 7), label, fill=(0, 0, 0))
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["series_id"]), []).append(row)
    for idx, (series_id, points) in enumerate(grouped.items()):
        series_plan = series_map.get(series_id, {})
        color = parse_color(series_plan.get("color"), None) or OVERLAY_COLORS[idx % len(OVERLAY_COLORS)][:3]
        points = sorted(points, key=lambda r: float(r["x"]))
        pixels = []
        for row in points:
            y_axis = y_axis_map.get(row["y_axis"], plan["y_axes"][0])
            px = data_to_plot_pixel(float(row["x"]), x_axis, plot_left, plot_right)
            py = data_to_plot_pixel(float(row["y"]), y_axis, plot_bottom, plot_top)
            if math.isfinite(px) and math.isfinite(py):
                pixels.append((px, py))
        trace = str(points[0].get("trace", "line")) if points else "line"
        if trace not in ("marker_curve", "scatter", "dashed_line") and len(pixels) >= 2:
            draw.line(pixels, fill=color, width=2)
        for px, py in pixels[:: max(1, len(pixels) // 80 or 1)]:
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=color)
        label = str(points[0].get("series_name", series_id)) if points else series_id
        legend_x = plot_right - 170
        legend_y = plot_top + 12 + idx * 18
        draw.line((legend_x, legend_y, legend_x + 26, legend_y), fill=color, width=3)
        draw.text((legend_x + 34, legend_y - 7), label, fill=color)
    x_label = axis_label(x_axis)
    x_label_width = draw.textlength(x_label)
    draw.text(((plot_left + plot_right - x_label_width) / 2, height - 42), x_label, fill=(0, 0, 0))
    for idx, axis in enumerate(plan["y_axes"]):
        label = axis_label(axis)
        x = plot_left if idx == 0 else width - 180
        draw.text((x, 18 + idx * 16), label, fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def axis_label(axis: dict[str, Any]) -> str:
    label = str(axis.get("label", axis.get("id", ""))).strip()
    unit = str(axis.get("unit", "")).strip()
    scale = axis.get("scale", "linear")
    if unit:
        label = f"{label} ({unit})" if label else unit
    if scale == "log10":
        label = f"{label}, log10"
    return label or "axis"


def quality_for_series(series: dict[str, Any], rows: list[dict[str, Any]], mask: np.ndarray, roi: list[int]) -> dict[str, Any]:
    width = roi[2] - roi[0]
    pixel_count = int(mask.sum())
    local_warnings: list[str] = []
    if not rows:
        local_warnings.append("No points extracted for this series.")
    elif series["trace"] == "marker_curve" and len(rows) < 5:
        local_warnings.append("Very few marker points were extracted; marker template settings may be wrong.")
    elif series["trace"] in ("line", "dashed_line") and len(rows) < 10:
        local_warnings.append("Very few line points were extracted; this may be legend text or noise.")
    if pixel_count < 20:
        local_warnings.append("Very few target pixels were detected.")
    coverage = 0.0
    if width > 0 and mask.any():
        coverage = float(len(set(np.nonzero(mask)[1].tolist())) / width)
    if series["trace"] in ("line", "dashed_line") and coverage < 0.08:
        local_warnings.append("Line coverage is low; curve may be dashed, cropped, or missed.")
    mode_score = {"color": 0.78, "dark": 0.58, "non-white": 0.55}.get(series["mode"], 0.5)
    count_score = (
        min(1.0, max(0.1, len(rows) / 80.0))
        if series["trace"] in ("line", "dashed_line")
        else min(1.0, len(rows) / 10.0)
    )
    confidence = float(max(0.05, min(0.95, 0.65 * mode_score + 0.35 * count_score - 0.08 * len(local_warnings))))
    return {
        "series_id": series["id"],
        "series_name": series.get("name", series["id"]),
        "mode": series["mode"],
        "trace": series["trace"],
        "rows": len(rows),
        "mask_pixels": pixel_count,
        "line_coverage": coverage,
        "confidence": confidence,
        "warnings": local_warnings,
    }


def build_calibration(plan: dict[str, Any]) -> dict[str, Any]:
    if "panels" in plan:
        return {
            "panels": [
                {
                    "panel_id": panel.get("panel_id", panel.get("id")),
                    "panel_name": panel.get("panel_name", panel.get("name")),
                    "roi": panel["roi"],
                    "x_axis": {
                        "scale": panel["x_axis"]["scale"],
                        "calibration": panel["x_axis"]["calibration"],
                        "ticks": panel["x_axis"].get("ticks") or panel["x_axis"].get("major_ticks"),
                        "source": panel["x_axis"].get("calibration_source"),
                        "label": panel["x_axis"].get("label"),
                        "unit": panel["x_axis"].get("unit"),
                    },
                    "y_axes": [
                        {
                            "id": axis["id"],
                            "side": axis.get("side"),
                            "scale": axis["scale"],
                            "calibration": axis["calibration"],
                            "ticks": axis.get("ticks") or axis.get("major_ticks"),
                            "source": axis.get("calibration_source"),
                            "label": axis.get("label"),
                            "unit": axis.get("unit"),
                        }
                        for axis in panel["y_axes"]
                    ],
                }
                for panel in plan["panels"]
            ]
        }
    return {
        "roi": plan["roi"],
        "x_axis": {
            "scale": plan["x_axis"]["scale"],
            "calibration": plan["x_axis"]["calibration"],
            "ticks": plan["x_axis"].get("ticks") or plan["x_axis"].get("major_ticks"),
            "source": plan["x_axis"].get("calibration_source"),
            "label": plan["x_axis"].get("label"),
            "unit": plan["x_axis"].get("unit"),
        },
        "y_axes": [
            {
                "id": axis["id"],
                "side": axis.get("side"),
                "scale": axis["scale"],
                "calibration": axis["calibration"],
                "ticks": axis.get("ticks") or axis.get("major_ticks"),
                "source": axis.get("calibration_source"),
                "label": axis.get("label"),
                "unit": axis.get("unit"),
            }
            for axis in plan["y_axes"]
        ],
    }


def write_readme(path: Path, image_path: Path, rows: list[dict[str, Any]], quality: dict[str, Any]) -> None:
    warnings = quality.get("warnings", [])
    warning_lines = "\n".join(f"- {w}" for w in warnings) if warnings else "- None"
    text = f"""# Digitization Result

Source image: `{image_path}`

Rows extracted: {len(rows)}

Overall confidence: {quality.get("overall_confidence", 0):.2f}

Coordinates are raster-derived estimates. Review `overlay.png`, `replot.png`, and `quality_report.json` before using the values quantitatively.

## Warnings

{warning_lines}
"""
    path.write_text(text, encoding="utf-8")


def merge_panel_plan(root: dict[str, Any], panel: dict[str, Any], idx: int) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for key in ("chart_type", "description", "notes", "x_axis", "y_axes", "series"):
        if key in root:
            merged[key] = copy.deepcopy(root[key])
    merged.update(copy.deepcopy(panel))
    merged.setdefault("id", f"panel-{idx}")
    merged.setdefault("name", merged["id"])
    root_excludes = copy.deepcopy(root.get("exclude_regions", []))
    panel_excludes = copy.deepcopy(panel.get("exclude_regions", []))
    merged["exclude_regions"] = root_excludes + panel_excludes
    return merged


def build_panel_plans(plan: dict[str, Any], rgb: np.ndarray, split_panels: str) -> list[dict[str, Any]]:
    explicit_panels = [item for item in plan.get("panels", []) if not item.get("ignore", False)]
    if explicit_panels:
        return [merge_panel_plan(plan, item, idx) for idx, item in enumerate(explicit_panels, start=1)]
    if split_panels == "off" or "roi" in plan:
        return []
    rois = detect_panel_rois(rgb)
    if split_panels == "auto" and len(rois) <= 1:
        return []
    panels = []
    for idx, roi in enumerate(rois, start=1):
        inset_regions = [
            {"id": f"auto-inset-{j}", "roi": inset, "reason": "Auto-detected inset plot"}
            for j, inset in enumerate(detect_inset_rois(rgb, roi), start=1)
        ]
        panels.append({"id": f"panel-{idx}", "name": f"Panel {idx}", "roi": roi, "exclude_regions": inset_regions})
    return [merge_panel_plan(plan, item, idx) for idx, item in enumerate(panels, start=1)]


def extract_from_resolved(
    rgb: np.ndarray,
    resolved: dict[str, Any],
    args: argparse.Namespace,
    panel_id: str | None = None,
    panel_name: str | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[np.ndarray, list[int], dict[str, Any]]], list[dict[str, Any]]]:
    y_axis_map = {axis["id"]: axis for axis in resolved["y_axes"]}
    all_rows: list[dict[str, Any]] = []
    all_masks: list[tuple[np.ndarray, list[int], dict[str, Any]]] = []
    series_quality = []
    rows_by_series: dict[str, list[dict[str, Any]]] = {}

    for series in resolved["series"]:
        sroi = series.get("roi", resolved["roi"])
        left, top, right, bottom = sroi
        crop = rgb[top:bottom, left:right]
        mask = clean_mask(build_mask(crop, series), series["mode"])
        mask = apply_exclusions(mask, sroi, resolved.get("exclude_regions", []))
        y_axis = y_axis_map.get(series["y_axis"], resolved["y_axes"][0])
        if series["trace"] == "line":
            rows = group_line(
                mask,
                sroi,
                resolved["x_axis"],
                y_axis,
                series,
                args.sample_every,
                args.smooth_window,
                rows_by_series,
            )
        elif series["trace"] == "marker_curve":
            rows = group_marker_curve(mask, sroi, resolved["x_axis"], y_axis, series)
        elif series["trace"] in ("dashed_line", "scatter"):
            rows = group_scatter(mask, sroi, resolved["x_axis"], y_axis, series)
        else:
            rows = group_bars(mask, sroi, resolved["x_axis"], y_axis, series)
        if panel_id is not None:
            for row in rows:
                row["panel_id"] = panel_id
                row["panel_name"] = panel_name or panel_id
        all_rows.extend(rows)
        rows_by_series[series["id"]] = rows
        all_masks.append((mask, sroi, series))
        quality = quality_for_series(series, rows, mask, sroi)
        if panel_id is not None:
            quality["panel_id"] = panel_id
            quality["panel_name"] = panel_name or panel_id
        series_quality.append(quality)
    return all_rows, all_masks, series_quality


def draw_overlay_multi(
    image: Image.Image,
    masks: list[tuple[np.ndarray, list[int], dict[str, Any]]],
    rows: list[dict[str, Any]],
    panels: list[dict[str, Any]],
    path: Path,
) -> None:
    overlay = image.convert("RGBA")
    layer = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
    draw_layer = ImageDraw.Draw(layer)
    for panel in panels:
        draw_layer.rectangle(tuple(panel["roi"]), outline=(255, 165, 0, 255), width=2)
        for item in panel.get("exclude_regions", []):
            draw_layer.rectangle(tuple(item["roi"]), outline=(255, 0, 255, 220), width=2)
    for idx, (mask, sroi, _series) in enumerate(masks):
        left, top, _, _ = sroi
        color = OVERLAY_COLORS[idx % len(OVERLAY_COLORS)]
        mask_image = Image.fromarray((mask.astype(np.uint8) * 150), mode="L")
        color_img = Image.new("RGBA", mask_image.size, color)
        layer.paste(color_img, (left, top), mask_image)
    overlay = Image.alpha_composite(overlay, layer)
    draw = ImageDraw.Draw(overlay)
    for row in rows:
        px = row.get("pixel_x")
        py = row.get("pixel_y")
        if px is None or py is None:
            continue
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(0, 255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay.convert("RGB").save(path)


def draw_replot_multi(rows: list[dict[str, Any]], panels: list[dict[str, Any]], path: Path) -> None:
    panel_count = max(1, len(panels))
    width = 900
    panel_height = 360
    height = 50 + panel_count * panel_height
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    margin_left, margin_right = 90, 70
    plot_left, plot_right = margin_left, width - margin_right
    panel_by_id = {panel.get("panel_id", panel.get("id", f"panel-{idx}")): panel for idx, panel in enumerate(panels, start=1)}
    for idx, panel in enumerate(panels):
        panel_id = panel.get("panel_id", panel.get("id", f"panel-{idx + 1}"))
        plot_top = 35 + idx * panel_height
        plot_bottom = plot_top + panel_height - 80
        draw.rectangle((plot_left, plot_top, plot_right, plot_bottom), outline=(0, 0, 0), width=1)
        draw.text((plot_left, plot_top - 18), str(panel.get("panel_name", panel_id)), fill=(0, 0, 0))
        x_label = axis_label(panel["x_axis"])
        draw.text((plot_left, plot_bottom + 28), x_label, fill=(0, 0, 0))
        for axis_idx, axis in enumerate(panel["y_axes"]):
            draw.text((8 if axis_idx == 0 else width - 160, plot_top + axis_idx * 16), axis_label(axis), fill=(0, 0, 0))

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row.get("panel_id", "panel-1")), str(row["series_id"])), []).append(row)
    for idx, ((panel_id, series_id), points) in enumerate(grouped.items()):
        panel = panel_by_id.get(panel_id)
        if not panel:
            continue
        panel_index = panels.index(panel)
        plot_top = 35 + panel_index * panel_height
        plot_bottom = plot_top + panel_height - 80
        y_axis_map = {axis["id"]: axis for axis in panel["y_axes"]}
        color = OVERLAY_COLORS[idx % len(OVERLAY_COLORS)][:3]
        points = sorted(points, key=lambda row: float(row["x"]))
        pixels = []
        for row in points:
            y_axis = y_axis_map.get(row["y_axis"], panel["y_axes"][0])
            px = data_to_plot_pixel(float(row["x"]), panel["x_axis"], plot_left, plot_right)
            py = data_to_plot_pixel(float(row["y"]), y_axis, plot_bottom, plot_top)
            if math.isfinite(px) and math.isfinite(py):
                pixels.append((px, py))
        trace = str(points[0].get("trace", "line")) if points else "line"
        if trace not in ("marker_curve", "scatter", "dashed_line") and len(pixels) >= 2:
            draw.line(pixels, fill=color, width=2)
        for px, py in pixels[:: max(1, len(pixels) // 80 or 1)]:
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=color)
        label = str(points[0].get("series_name", series_id)) if points else series_id
        legend_y = plot_top + 10 + (idx % 8) * 16
        draw.text((plot_left + 10, legend_y), label, fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def run_multi_panel(
    args: argparse.Namespace,
    image_path: Path,
    image: Image.Image,
    rgb: np.ndarray,
    plan: dict[str, Any],
    description: str,
    panel_plans: list[dict[str, Any]],
) -> int:
    output_dir = Path(args.output_dir)
    all_rows: list[dict[str, Any]] = []
    all_masks: list[tuple[np.ndarray, list[int], dict[str, Any]]] = []
    series_quality: list[dict[str, Any]] = []
    resolved_panels: list[dict[str, Any]] = []
    confidence_seeds: list[dict[str, Any]] = []
    warnings: list[str] = []

    for idx, panel_plan in enumerate(panel_plans, start=1):
        panel_id = str(panel_plan.get("id", f"panel-{idx}"))
        panel_name = str(panel_plan.get("name", panel_id))
        resolved, confidence_seed = normalize_plan(panel_plan, rgb, description, args.max_series)
        resolved["panel_id"] = panel_id
        resolved["panel_name"] = panel_name
        rows, masks, quality_items = extract_from_resolved(rgb, resolved, args, panel_id, panel_name)
        all_rows.extend(rows)
        all_masks.extend(masks)
        series_quality.extend(quality_items)
        resolved_panels.append(resolved)
        confidence_seeds.append(confidence_seed)
        warnings.extend([f"{panel_id}: {w}" for w in resolved.get("warnings", [])])

    csv_path = output_dir / "extracted_long.csv"
    write_csv(csv_path, all_rows)
    excel_written = False
    if not args.no_excel:
        excel_written = write_excel(output_dir / "extracted.xlsx", all_rows)
    draw_overlay_multi(image, all_masks, all_rows, resolved_panels, output_dir / "overlay.png")
    draw_replot_multi(all_rows, resolved_panels, output_dir / "replot.png")
    resolved_root = {
        "chart_type": "multi_panel_xy",
        "description": plan.get("description", description),
        "image_size": [rgb.shape[1], rgb.shape[0]],
        "panels": resolved_panels,
        "warnings": warnings,
    }
    write_json(output_dir / "chart_plan.resolved.json", resolved_root)
    write_json(output_dir / "calibration.json", build_calibration(resolved_root))

    for item in series_quality:
        prefix = f"{item.get('panel_id', 'panel')}/{item['series_id']}"
        warnings.extend([f"{prefix}: {w}" for w in item["warnings"]])
    series_conf = float(np.mean([item["confidence"] for item in series_quality])) if series_quality else 0.0
    roi_conf = float(np.mean([item["roi_confidence"] for item in confidence_seeds])) if confidence_seeds else 0.0
    axis_conf = float(np.mean([item["axis_confidence"] for item in confidence_seeds])) if confidence_seeds else 0.0
    overall = float(max(0.0, min(0.98, 0.35 * roi_conf + 0.35 * axis_conf + 0.30 * series_conf - 0.03 * min(len(warnings), 6))))
    quality = {
        "image": str(image_path),
        "rows": len(all_rows),
        "panel_count": len(resolved_panels),
        "overall_confidence": overall,
        "roi_confidence": roi_conf,
        "axis_confidence": axis_conf,
        "series_confidence": series_conf,
        "excel_written": excel_written,
        "coordinates": "axis" if axis_conf >= 0.5 else "normalized_fallback",
        "warnings": warnings,
        "series": series_quality,
    }
    write_json(output_dir / "quality_report.json", quality)
    write_readme(output_dir / "README_result.md", image_path, all_rows, quality)
    print(f"Wrote {len(all_rows)} rows to {csv_path}")
    print(f"Detected/processed {len(resolved_panels)} panels")
    print(f"Overall confidence: {overall:.2f}")
    if warnings:
        print("Warnings:")
        for warning in warnings[:10]:
            print(f"- {warning}")
    return 0


def run(args: argparse.Namespace) -> int:
    image_path = Path(args.image)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    rgb = np.array(image)

    description = args.description or ""
    if args.description_file:
        description += "\n" + Path(args.description_file).read_text(encoding="utf-8")

    if args.plan:
        plan = read_json(Path(args.plan))
    else:
        plan = plan_from_description(description)

    panel_plans = build_panel_plans(plan, rgb, args.split_panels)
    if panel_plans:
        return run_multi_panel(args, image_path, image, rgb, plan, description, panel_plans)

    resolved, confidence_seed = normalize_plan(plan, rgb, description, args.max_series)
    all_rows, all_masks, series_quality = extract_from_resolved(rgb, resolved, args)

    csv_path = output_dir / "extracted_long.csv"
    write_csv(csv_path, all_rows)
    excel_written = False
    if not args.no_excel:
        excel_written = write_excel(output_dir / "extracted.xlsx", all_rows)
    draw_overlay(
        image,
        all_masks,
        all_rows,
        resolved["roi"],
        resolved.get("exclude_regions", []),
        output_dir / "overlay.png",
    )
    draw_replot(all_rows, resolved, output_dir / "replot.png")
    write_json(output_dir / "chart_plan.resolved.json", resolved)
    write_json(output_dir / "calibration.json", build_calibration(resolved))

    warnings = list(resolved.get("warnings", []))
    for item in series_quality:
        warnings.extend([f"{item['series_id']}: {w}" for w in item["warnings"]])
    series_conf = float(np.mean([item["confidence"] for item in series_quality])) if series_quality else 0.0
    overall = float(
        max(
            0.0,
            min(
                0.98,
                0.35 * confidence_seed["roi_confidence"]
                + 0.35 * confidence_seed["axis_confidence"]
                + 0.30 * series_conf
                - 0.03 * min(len(warnings), 6),
            ),
        )
    )
    quality = {
        "image": str(image_path),
        "rows": len(all_rows),
        "overall_confidence": overall,
        "roi_confidence": confidence_seed["roi_confidence"],
        "axis_confidence": confidence_seed["axis_confidence"],
        "series_confidence": series_conf,
        "excel_written": excel_written,
        "coordinates": "axis" if confidence_seed["axis_confidence"] >= 0.5 else "normalized_fallback",
        "warnings": warnings,
        "series": series_quality,
    }
    write_json(output_dir / "quality_report.json", quality)
    write_readme(output_dir / "README_result.md", image_path, all_rows, quality)
    print(f"Wrote {len(all_rows)} rows to {csv_path}")
    print(f"Overall confidence: {overall:.2f}")
    if warnings:
        print("Warnings:")
        for warning in warnings[:10]:
            print(f"- {warning}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Auto-digitize scientific XY plot images.")
    parser.add_argument("image", help="Source plot image.")
    parser.add_argument("--plan", help="Chart plan JSON.")
    parser.add_argument("--description", default="", help="Optional free-text chart description or embedded JSON.")
    parser.add_argument("--description-file", help="Optional UTF-8 text file with chart description.")
    parser.add_argument("--output-dir", default="digitized-output", help="Output directory.")
    parser.add_argument("--max-series", type=int, default=6, help="Maximum auto-detected color series.")
    parser.add_argument(
        "--split-panels",
        choices=["auto", "off", "always"],
        default="auto",
        help="Split large stitched plot panels; nested inset boxes are ignored.",
    )
    parser.add_argument("--sample-every", type=int, default=1, help="Keep every Nth x-pixel column for line traces.")
    parser.add_argument("--smooth-window", type=int, default=1, help="Moving median window for line pixel y values.")
    parser.add_argument("--no-excel", action="store_true", help="Skip Excel output.")
    return parser


def main() -> int:
    return run(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
