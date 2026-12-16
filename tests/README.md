# tests/ — 标准案例回归

钉住 `examples/whale-lion`（71.03×91.24 mm 异形板，已写进 EDA）。基准=2026-12-11 修正版；
上一版基准本身带两个真 bug，见 6/7。

## 跑

```bash
python tests/test_example_whale_lion.py   # 不装 pytest，退出码 0 = 全过
pytest tests/ -q                          # 同一批断言，约 2 秒
```

venv：`C:\Users\UserX\.dsh\venvs\pcb-art-board\Scripts\python.exe`。
只 import `make_geometry._ring_area_mm2/_ring_width_mm` 当量具，不改脚本。

## 断言 → 防什么

1. flat 5 色 + palette 逐字节：归层错位
2. 六键 + mm_per_px>0 + height_mm=90：层名拼错、漏层
3. board 1 环、合法、5156.87 ±3%：板框裂块
4. bbox 71.03×91.24 ±1.0：分辨率 / margin
5. 环数 1/130/157/58/43/190（±0）：环被合并或整批丢弃
6. **bug 1 孔没丢**：三层孔合计 >50（实测 201），最大单环 <2200 mm²（实测 1706.6）。
   旧 `_clean` 用 `buffer(0).exterior` 重建 → 1706.6 膨胀成 4665.3（几乎整块板）
7. **bug 2 明暗没反**：浅蓝 148106px < 深蓝 204229px；lblue 1299.5 < navy 1796.3 mm²；
   copper ≈ (gold∪lblue) 栅格 ±12%（实测 -5.3%）。浅蓝当 navy / 铜层取 navy 就整图颠倒
8. 金区 0.3018 ±0.02：沉金超 20% 免费线
9. 每层线宽 ≥0.127 mm（ppm=max(40,1/mm_per_px)=40）：蚀刻烂边
10. ≥3 互异点 / 无重复相邻点 / ≤1 闭合点：keyhole 桥接环重复顶点合法（实测 48 个）
11. 反证：gold×0.5→8 红；`exterior` 重建→6 红（防恒真）

## 红了怎么定位

1. 先看 `metrics.json`（board_mm / layers / areas_mm2 / gold_share）：数据没刷新还是真改坏。
2. 环结构问题（6 / 7 / 10）metrics 看不出来，直接看 `polys/A-90/polys.json`：逐层比矢量净面积
   与像素掩膜面积，偏差 >5% 且某环≈整块板 → 孔被抹平。
3. 最后才怀疑 `make_geometry` 的清理阈值；`GEO_MIN_FEATURE_MM` 不许为过测试调小。
4. 11 挂了 = 度量恒真/恒假，先修度量。
