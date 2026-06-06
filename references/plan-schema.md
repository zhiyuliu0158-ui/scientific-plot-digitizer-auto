# Plan Schema

## chart_plan.json 字段
- chart_type: xy_line, xy_scatter, xy_mixed, bar
- roi: 图像像素坐标 [left, top, right, bottom]
- panels[]: 多面板图的子面板数组
- exclude_regions[]: 忽略区域
- x_axis: {label, unit, scale, range, calibration}
- y_axes[]: {id, side, label, unit, scale, range, calibration}
- series[]: {id, name, color, trace, y_axis, roi, line_pick, guide_points, min_area, tolerance, threshold}

## 示例
```json
{
  "chart_type": "xy_line",
  "roi": [80, 60, 900, 620],
  "x_axis": {"label": "Time", "unit": "s", "scale": "linear", "range": [0, 100]},
  "y_axes": [{"id": "left", "label": "Temperature", "unit": "K", "scale": "linear", "range": [0, 100]}],
  "series": [{"id": "s1", "name": "Curve 1", "color": "blue", "trace": "line", "y_axis": "left"}]
}
```