# Quality Rules

## 置信度分级
- >=0.80: 高可信，仍标记为估算值
- 0.60-0.79: 可用，但需标注警告
- 0.40-0.59: 探索性结果，建议重新提取
- <0.40: 不可靠，不建议直接使用

## 常见问题与解决
- ROI 太小或错误：重新设置 roi
- 同色曲线合并：使用 line_pick 或 guide_points
- 多面板混在一起：使用 panels[] 或 --split-panels auto
- 轴断裂、log轴错误、刻度 OCR 错误：使用显式 calibration 或 baseline

## 迭代策略
- 低置信度或少量点：调整 tolerance、threshold 或拆分面板
- 重叠或虚线曲线：先提取参考曲线，再提取其他曲线
