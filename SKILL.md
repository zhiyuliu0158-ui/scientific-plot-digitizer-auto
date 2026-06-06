---
name: scientific-plot-digitizer-auto-batch
description: 批量自动将科研图表图像数字化为近似数值数据，支持多面板、多曲线、多 y 轴、log 轴等复杂图表。处理指定文件夹中所有支持的图片文件，并输出 CSV、Excel、overlay.png、replot.png、chart_plan.resolved.json 和 QA 报告。
---

# Scientific Plot Digitizer Auto - Batch Mode

## 概述
该 Skill 可批量处理文件夹中所有科研图表图像（PNG, JPG, TIFF, PDF 导出图），将每张图数字化，并生成质量检查文件。每张图生成单独子目录，保留可审计信息。

该仓库是完整独立可运行版：`scripts/auto_digitize_plot.py` 会默认调用同目录下的 `scripts/auto_digitize_single.py` 单图数字化引擎，不依赖本机已安装的其他 skill。

首次下载后建议先安装依赖：

```bash
pip install -r requirements.txt
```

## 功能
- 批量处理指定文件夹中所有支持的图像
- 自动生成 `chart_plan.json` 或根据用户文本描述生成计划
- 支持曲线、柱状图、多面板、多曲线、多 y 轴、log 轴、断轴、同色曲线等
- 输出文件包括 `extracted_long.csv`、`extracted.xlsx`、`overlay.png`、`replot.png`、`chart_plan.resolved.json`、`quality_report.json`
- 每张图生成单独子目录以避免覆盖

## 使用示例
```bash
python scripts/auto_digitize_plot.py --input-dir ./figures --output-root ./digitized-output --max-series 6 --split-panels auto
```
参数说明：
- `--input-dir`：待处理图片文件夹路径
- `--output-root`：输出根目录，每张图片单独生成子目录
- `--max-series`：自动检测的最大颜色曲线数量
- `--split-panels`：拆分多面板选项，`auto/off/always`
- `--engine-script`：可选，指定其他单图数字化引擎；默认使用仓库内置 `scripts/auto_digitize_single.py`

## QA 检查
- 每张图生成 `overlay.png`、`replot.png`、`quality_report.json`，用于验证提取是否正确
- 置信度阈值建议：>=0.80 高可信，0.60-0.79 可用但需注意，<0.40 不可靠
- 如发现问题，可调整 ROI、颜色、line_pick 或拆分面板后重新提取
