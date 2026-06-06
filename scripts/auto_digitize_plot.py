#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def default_engine_script() -> Path:
    return (
        Path.home()
        / ".codex"
        / "skills"
        / "scientific-plot-digitizer-auto"
        / "scripts"
        / "auto_digitize_plot.py"
    )


def iter_images(input_dir: Path, recursive: bool) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    return sorted(
        path
        for path in input_dir.glob(pattern)
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def unique_output_dir(output_root: Path, image_path: Path) -> Path:
    candidate = output_root / image_path.stem
    if not candidate.exists():
        return candidate

    index = 2
    while True:
        candidate = output_root / f"{image_path.stem}-{index}"
        if not candidate.exists():
            return candidate
        index += 1


def process_image(image_path: Path, output_dir: Path, args: argparse.Namespace) -> int:
    print(f"Processing {image_path} ...")
    output_dir.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        str(args.engine_script),
        str(image_path),
        "--output-dir",
        str(output_dir),
        "--max-series",
        str(args.max_series),
        "--split-panels",
        args.split_panels,
    ]

    if args.plan:
        command.extend(["--plan", str(args.plan)])
    if args.description:
        command.extend(["--description", args.description])
    if args.description_file:
        command.extend(["--description-file", str(args.description_file)])
    if args.sample_every:
        command.extend(["--sample-every", str(args.sample_every)])
    if args.smooth_window:
        command.extend(["--smooth-window", str(args.smooth_window)])
    if args.no_excel:
        command.append("--no-excel")

    completed = subprocess.run(command)
    return completed.returncode

def main():
    parser = argparse.ArgumentParser(description='批量自动数字化科研图表图像')
    parser.add_argument('--input-dir', required=True, help='待处理图片文件夹路径')
    parser.add_argument('--output-root', default='digitized-output', help='输出根目录')
    parser.add_argument('--max-series', type=int, default=6)
    parser.add_argument('--split-panels', choices=['auto','off','always'], default='auto')
    parser.add_argument('--recursive', action='store_true', help='递归处理子文件夹中的图片')
    parser.add_argument('--plan', type=Path, help='可选 chart_plan.json，应用到每张图片')
    parser.add_argument('--description', help='可选图表描述，应用到每张图片')
    parser.add_argument('--description-file', type=Path, help='可选 UTF-8 图表描述文件')
    parser.add_argument('--sample-every', type=int, help='传递给单图提取器的采样间隔')
    parser.add_argument('--smooth-window', type=int, help='传递给单图提取器的平滑窗口')
    parser.add_argument('--no-excel', action='store_true', help='跳过 Excel 输出')
    parser.add_argument(
        '--engine-script',
        type=Path,
        default=default_engine_script(),
        help='单图数字化引擎脚本路径',
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_root = Path(args.output_root)
    args.engine_script = Path(args.engine_script)

    if not input_dir.exists():
        raise SystemExit(f"Input directory not found: {input_dir}")
    if not args.engine_script.exists():
        raise SystemExit(f"Digitizer engine not found: {args.engine_script}")

    output_root.mkdir(parents=True, exist_ok=True)

    image_files = iter_images(input_dir, args.recursive)
    if not image_files:
        print(f"No supported images found in {input_dir}")
        return

    failures = 0
    for image_file in image_files:
        image_output_dir = unique_output_dir(output_root, image_file)
        returncode = process_image(image_file, image_output_dir, args)
        if returncode != 0:
            failures += 1
            print(f"Failed: {image_file} exited with code {returncode}")

    if failures:
        raise SystemExit(f"{failures} image(s) failed.")

if __name__ == '__main__':
    main()
