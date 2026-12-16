# 舞狮鲸娘 · whale-lion

全出血深蓝底的二次元插画 → **71.0 × 91.2 mm** 单件异形艺术板，双面六层已写入嘉立创 EDA 专业版。
读数见 `metrics.json`、`palette.json`。

## ① 证明了什么

- **深蓝能上板**：深蓝底整块切掉只留角色；角色身上的深蓝照样保留——上板是无铜暗档，靠下面没铜压暗。
- **同色相靠“有没有铜”分两档**：浅蓝 `#7188AC` 有铜亮档 / 深蓝 `#213456` 无铜暗档，不靠色差。
- **白必须显式给色值**：白丝印只占主体 0.47%（2543 px），就近锚点会吸走它。

## ② 层映射（4 个物理状态 → EDA 层）

| 物理状态 | 源色 | polys 层 | 环数 | 面积 mm² |
|---|---|---|---|---|
| 露铜沉金（GTS/GBS 开窗） | `#F2E7D2` 奶油 | `gold` | 157 | 1556.2 |
| 有铜盖油 · 亮档 | `#7188AC` 浅蓝 | `lblue` | 190 | 1299.5 |
| 无铜盖油 · 暗档 | `#213456` 深蓝 | `navy` | 43 | 1796.3 |
| 白丝印（GTO/GBO） | `#FAF5F5` | `white` | 58 | 15.0 |

物理：铜上盖哑蓝油成亮蓝，无铜只有油成暗蓝，露铜沉金成奶油金，丝印是唯一能画白的层。铜层 `copper` = `gold ∪ lblue` 内缩 0.30 mm（130 环 / 2868.3 mm²），与 `gold` 重叠是对的——同一块铜，一处开窗一处盖油。

## ③ 实测读数

| 项 | 值 |
|---|---|
| 成品板框 | 71.03 × 91.24 mm（90 mm 长边 + 0.62 mm 板边余量），273 折点单件 |
| 板框面积 | 5156.87 mm²（1 环 valid） |
| 沉金占比 | **30.2%**（1556.2 / 5156.87，双面合算 60.4%）→ 超 20% 免费线 |
| 环数 | board 1 / copper 130 / gold 157 / white 58 / navy 43 / lblue 190 |
| 平涂图 | 754 × 967，**恰好 5 个实色** |
| 源图 | 880 × 1280，sha256 前 16 = `d29b651797f8f0ee` |
| EDA | 大肥鱼艺术板，清空 53 → 写入 **48/48**，按层 `{1:9,2:9,3:4,4:4,5:11,6:11}`，**DRC 0** |

栅格对账（同一份 polys 与掩膜比，含 0.30 mm 铜内缩）：gold −1.7% / navy −1.7% / lblue −2.0% / copper −1.4% / white −10.5%。白只有 1.7 mm² 的绝对差，来自丝印最小线宽 0.127 mm 清理；其余四层 |dev| ≤ 2%。

## ④ 已修的两个缺陷

1. `_clean()` 旧版用 `Polygon(ring).exterior` 重建环——keyhole 单路径在 shapely 里 invalid，`buffer(0)` 后只剩外轮廓，103 个孔全丢、深蓝层 1707 → 4665 mm²；现在 valid 环与 keyhole 原路径都保留，只有真自相交才取最大片。
2. `COLOR_TO_ROLE` 旧版把浅蓝叫成 navy、铜层又取 `gold ∪ lblue`，明暗反了；现在 lblue=浅蓝(有铜亮档)、navy=深蓝(无铜暗档)。

## ⑤ 复现

```bash
python scripts/prep_dark_bg.py --src examples/whale-lion/source.jpg --out examples/whale-lion/flat.png --crop
python scripts/make_geometry.py --src examples/whale-lion/flat.png --out out/whale --height 90 --margin 0.62 \
       --colors "gold:#F2E7D2,navy:#213456,lblue:#7188AC,white:#FFFFFF"
python tests/test_example_whale_lion.py
```

第一步加 `--crop` 与仓库 `flat.png` 逐字节一致。第二步能复现尺寸/板框，但 **`make_geometry` 的环数不能跟 `polys/A-90/polys.json` 对账**：定案几何走 exact 精确色（容差 8）+ 圆滑/内缩/清理，口径不同，只认 `polys/A-90`。

## ⑥ 预览

- `preview/scheme-A.png` 哑蓝阻焊 + 沉金（**定案**）
- `preview/scheme-B.png` 哑黑阻焊 + 沉金
- `preview/scheme-C.png` 白油 + 黑丝印
- `preview/sizes.png` 60 / 75 / 90 mm 三档同比例
- `preview/eda-A90.png` 写板后截图（48 填充 / DRC 0）
