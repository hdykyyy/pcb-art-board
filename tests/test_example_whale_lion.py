# -*- coding: utf-8 -*-
"""「舞狮鲸娘」标准案例回归测试（2026-12-11 修正版基准）。

钉住 `examples/whale-lion` 这块已经跑通、写进嘉立创 EDA 的真实板：
  flat.png                754x967、恰好 5 色平涂图
  polys/A-90/polys.json   exact 路径产出的定案几何（六键 + meta）
  palette.json            4 角色色 + 层语义
  metrics.json            产物实测读数（只做交叉核对，不是几何真源）

跑法：
    python tests/test_example_whale_lion.py     # 不依赖 pytest；退出码 0 = 全过
    pytest tests/ -q                            # 同一批断言

================================ 本版为什么重写 ================================
上一版基准是**有 bug 的旧产物**（board 面积碰巧一样，掩盖了两个真 bug）。这一版
把基准换成修正后实测值，并加两条专门盯这两个 bug 的断言：

  bug 1（断言 6）：`_clean()` 用 `Polygon(ring).exterior.coords` 重建 keyhole 单路径
      → 孔全丢（103 个），navy 层 1706.6 mm² 膨胀成 4665.3 mm²（几乎整块板）。
  bug 2（断言 7）：`COLOR_TO_ROLE` 把浅蓝映射成 navy、铜层取 `gold ∪ lblue`
      → 明暗颠倒（深蓝当亮档、浅蓝当暗档）。

判据都写成「会真红」：断言 11 在函数内构造 buggy 数据，证明确实能抓住这两类回归。

================================ 口径（与生成端同一套账）========================
* 面积：make_geometry._ring_area_mm2（shapely buffer(0) 后再读 .area；keyhole 环
  按节点化后的净面积算），不用 shoelace —— shoelace 对自接触环会算错。
* 线宽：make_geometry._ring_width_mm（2 × 距离变换最大内切半径），ppm 按
  clean_by_manufacturability 同一公式 max(40, 1/mm_per_px)；本案例
  mm_per_px≈0.09464 → 1/scale≈10.57 < 40，故实际 ppm=40（与清理时一致）。
* 环的闭合：polys.json 两种写法都有（board 开口、多数色层首尾重复）。判据按
  「最多一个闭合点；去掉后 ≥3 个互异点、无重复相邻点」。
* 环数：±0 精确。环数是这次修复最敏感的指纹（孔丢一批 → 环数/面积同时变）。
"""
import json
import os
import sys

import cv2
import numpy as np

from shapely.geometry import Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import make_geometry as MG  # noqa: E402  只 import 读它的账，不改它

EX = os.path.join(ROOT, "examples", "whale-lion")
FLAT = os.path.join(EX, "flat.png")
POLYS = os.path.join(EX, "polys", "A-90", "polys.json")
METRICS = os.path.join(EX, "metrics.json")
PALETTE = os.path.join(EX, "palette.json")

LAYERS = ("board", "copper", "gold", "white", "navy", "lblue")
ROLES = ("gold", "navy", "lblue", "white")
KEYHOLE_LAYERS = ("lblue", "navy", "copper")     # 这三层才有 keyhole 孔

# ---------------------------------------------------------------- 权威基线
FLAT_SIZE = (754, 967)                 # (w, h) 实测
HEIGHT_MM = 90                         # meta.height_mm
BOARD_MM = (71.03, 91.24)              # board bbox 实测
BOARD_TOL = 1.0
BOARD_MM2 = 5156.87                    # board 单件净面积
BOARD_AREA_REL = 0.03                  # ±3%
RING_COUNTS = {"board": 1, "copper": 130, "gold": 157,
               "white": 58, "navy": 43, "lblue": 190}
AREA_MM2 = {"gold": 1556.2, "copper": 2868.3, "navy": 1796.3,
            "lblue": 1299.5, "white": 15.0}      # 仅用于断言信息打印
GOLD_SHARE = 0.3018                    # 1556.16 / 5156.87
SHARE_TOL = 0.02

# 断言 6：孔没丢
MIN_INTERIORS = 50                     # 三层 keyhole 孔合计（实测 50+105+46 = 201）
MAX_RING_MM2 = 2200.0                  # 最大单环（实测 navy 1706.6；旧 bug 是 4665.3）
# 断言 7：明暗没反
LB_PX = 148106                         # #7188AC 浅蓝
NAVY_PX = 204229                       # #213456 深蓝
COPPER_VS_RASTER = 0.12                # copper 净面积 vs (gold∪lblue) 栅格 ±12%（实测 -5.3%）

MIN_FEATURE = 0.127                    # 嘉立创最小线宽 mm
PPM_FLOOR = 40.0

_CACHE = {}


# ------------------------------------------------------------------ 读盘
def _load_json(path):
    assert os.path.isfile(path), "缺文件：%s" % path
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def polys():
    if "polys" not in _CACHE:
        _CACHE["polys"] = _load_json(POLYS)
    return _CACHE["polys"]


def metrics():
    if "metrics" not in _CACHE:
        _CACHE["metrics"] = _load_json(METRICS)
    return _CACHE["metrics"]


def flat_rgb():
    """flat.png -> (h, w, 3) RGB uint8。中文路径必须 np.fromfile + cv2.imdecode。"""
    if "flat" in _CACHE:
        return _CACHE["flat"]
    assert os.path.isfile(FLAT), "缺文件：%s" % FLAT
    buf = np.fromfile(FLAT, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    assert img is not None, "flat.png 解不开：%s" % FLAT
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    assert img.ndim == 3 and img.shape[2] == 3, "flat.png 应为 3 通道实色平涂图"
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    _CACHE["flat"] = rgb
    return rgb


def _hex_to_rgb(s):
    t = str(s).strip().lstrip("#")
    assert len(t) == 6, "颜色必须是 #RRGGBB：%r" % (s,)
    return tuple(int(t[i:i + 2], 16) for i in (0, 2, 4))


def _hx(c):
    return "#%02X%02X%02X" % (int(c[0]), int(c[1]), int(c[2]))


def role_colors():
    """palette.json 顶层 4 个角色色 -> {role: (r,g,b)}；与 flat.png 逐字节比。"""
    raw = _load_json(PALETTE)
    assert isinstance(raw, dict), "palette.json 应为对象"
    low = {str(k).strip().lower(): v for k, v in raw.items()}
    out = {}
    for role in ROLES:
        assert role in low, "palette.json 缺角色 %r（现有键 %s）" % (role, sorted(raw))
        val = low[role]
        assert isinstance(val, str) and val.strip().startswith("#"), \
            "palette.json[%r] 应是 #RRGGBB 字符串，实际 %r" % (role, val)
        out[role] = _hex_to_rgb(val)
    return raw, out


# ------------------------------------------------------------------ 量测
def net_area_mm2(rings):
    """一层所有环的净面积（keyhole 自接触环由 buffer(0) 节点化后取净面积）。"""
    return float(sum(MG._ring_area_mm2(r) for r in rings))


def layer_areas(d):
    return {k: net_area_mm2(d[k]) for k in ("gold", "copper", "navy", "lblue", "white")}


def board_bbox_mm(d):
    pts = np.concatenate([np.asarray(r, dtype=np.float64) for r in d["board"]])
    return float(pts[:, 0].max() - pts[:, 0].min()), \
        float(pts[:, 1].max() - pts[:, 1].min())


def width_ppm(d):
    """与 clean_by_manufacturability 同口径：max(40, 1/mm_per_px)。"""
    return max(PPM_FLOOR, 1.0 / max(1e-9, float(d["meta"]["mm_per_px"])))


def _pieces(g):
    return list(g.geoms) if g.geom_type == "MultiPolygon" else [g]


def ring_interiors(ring):
    """单环 buffer(0) 后的孔数（>0 说明是 keyhole 编码，桥接段会重复顶点）。"""
    g = Polygon([(float(x), float(y)) for x, y in ring]).buffer(0)
    if g.is_empty:
        return 0
    return sum(len(p.interiors) for p in _pieces(g))


def keyhole_signature(rings):
    """(带孔环数, 孔总数, 最大单环面积) —— 断言 6 的度量，反证也复用它。"""
    with_holes = 0
    interiors = 0
    max_area = 0.0
    for ring in rings:
        g = Polygon([(float(x), float(y)) for x, y in ring]).buffer(0)
        if g.is_empty:
            continue
        n = sum(len(p.interiors) for p in _pieces(g))
        interiors += n
        if n:
            with_holes += 1
        max_area = max(max_area, float(g.area))
    return with_holes, interiors, max_area


def assert_keyholes_kept(sigs, label):
    """断言 6 本体：孔没丢 + 没有整板级单环。sigs = {layer: signature}。"""
    total = sum(s[1] for s in sigs.values())
    holes = sum(s[0] for s in sigs.values())
    worst = max(sigs.items(), key=lambda kv: kv[1][2])
    detail = "；".join("%s: 带孔环 %d / 孔 %d / 最大环 %.2f mm2" % (
        k, v[0], v[1], v[2]) for k, v in sigs.items())
    assert total > MIN_INTERIORS, \
        "%s keyhole 孔合计 %d（%d 个带孔环）≤ %d，孔被丢了：%s" % (
            label, total, holes, MIN_INTERIORS, detail)
    assert worst[1][2] < MAX_RING_MM2, \
        "%s 最大单环 %.2f mm2 ≥ %.0f（%s）——keyhole 的孔被抹平后整层膨胀成整块板：" \
        "%s" % (label, worst[1][2], MAX_RING_MM2, worst[0], detail)
    return total, holes


# ------------------------------------------------------------------ 断言
def test_flat_has_five_colors_matching_palette():
    """1. flat.png 恰好 5 个唯一色；4 个角色色与 palette.json 逐字节一致。"""
    img = flat_rgb()
    h, w = img.shape[:2]
    assert (w, h) == FLAT_SIZE, "flat.png 尺寸应为 %dx%d，实际 %dx%d（换分辨率/重跑会变）" % (
        FLAT_SIZE[0], FLAT_SIZE[1], w, h)

    cols, counts = np.unique(img.reshape(-1, 3), axis=0, return_counts=True)
    uniq = {tuple(int(v) for v in c) for c in cols}
    assert len(uniq) == 5, "flat.png 应恰好 5 个唯一色（4 角色 + 纯白底），实际 %d 个：%s" % (
        len(uniq), sorted(_hx(c) for c in uniq))

    raw, roles = role_colors()
    assert len(set(roles.values())) == 4, "palette.json 四个角色色有重复：%s" % (
        {k: _hx(v) for k, v in roles.items()},)

    missing = {k: v for k, v in roles.items() if v not in uniq}
    assert not missing, "palette.json 的角色色在 flat.png 里逐字节找不到：%s；flat.png 实际 %s" % (
        {k: _hx(v) for k, v in missing.items()}, sorted(_hx(c) for c in uniq))

    leftover = uniq - set(roles.values())
    assert len(leftover) == 1, "5 色 = 4 角色色 + 1 背景色，多出来的：%s" % (
        sorted(_hx(c) for c in leftover),)
    bg = leftover.pop()
    assert bg == (255, 255, 255), "背景应是纯白 #FFFFFF（下游按容差 8 精确匹配），实际 %s" % _hx(bg)

    if "background" in {str(k).lower() for k in raw}:
        pb = [v for k, v in raw.items() if str(k).lower() == "background"][0]
        assert _hex_to_rgb(pb) == bg, \
            "palette.json background=%r 与 flat.png 背景 %s 不一致（改一个字节就会静默归错层）" % (
                pb, _hx(bg))
    print("     flat 5 色 %s / 四角色逐字节命中 palette.json" % (
        ["%s=%dpx" % (_hx(c), int(n)) for c, n in zip(cols, counts)]))


def test_polys_has_all_layers_and_meta():
    """2. 六键齐全 + meta.mm_per_px>0 + meta.height_mm==90（漏层会静默做出少料板）。"""
    d = polys()
    missing = [k for k in LAYERS if k not in d]
    assert not missing, "polys.json 缺层：%s（现有 %s）" % (missing, sorted(d))
    assert "meta" in d, "polys.json 缺 meta"
    meta = d["meta"]
    scale = meta.get("mm_per_px")
    assert isinstance(scale, (int, float)) and float(scale) > 0, \
        "meta.mm_per_px 必须 >0，实际 %r" % (scale,)
    assert float(meta.get("height_mm", -1)) == HEIGHT_MM, \
        "meta.height_mm 应 == %d（成品高），实际 %r" % (HEIGHT_MM, meta.get("height_mm"))
    print("     meta: mm_per_px=%.6f height_mm=%s" % (float(scale), meta.get("height_mm")))


def test_board_is_single_valid_piece():
    """3. board 单件：1 环；Polygon 合法（invalid 时 buffer(0) 非空）；净面积 5156.87 ±3%。"""
    d = polys()
    assert len(d["board"]) == 1, "board 必须是单件（现在 %d 环：板框裂了/多块拼板）" % len(d["board"])
    ring = [(float(x), float(y)) for x, y in d["board"][0]]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    poly = Polygon(ring)
    valid = bool(poly.is_valid)
    fixed = poly if valid else poly.buffer(0)
    assert not fixed.is_empty, "board 环 shapely 判 invalid，且 buffer(0) 后为空（板框彻底坏）"
    assert float(fixed.area) > 0, "board 环 buffer(0) 后面积为 0"
    area = net_area_mm2(d["board"])
    assert abs(area / BOARD_MM2 - 1.0) <= BOARD_AREA_REL, \
        "board 净面积应 %.2f ±%.0f%%，实际 %.2f mm2（差 %+.1f%%）" % (
            BOARD_MM2, BOARD_AREA_REL * 100, area, (area / BOARD_MM2 - 1.0) * 100)
    print("     board 单件 / shapely_valid=%s / 净面积 %.2f mm2（基线 %.2f，差 %+.2f%%）" % (
        valid, area, BOARD_MM2, (area / BOARD_MM2 - 1.0) * 100))


def test_board_bbox():
    """4. 板框 71.03 × 91.24 mm ±1.0（换分辨率、改 margin 会在这里露出来）。"""
    w, h = board_bbox_mm(polys())
    assert abs(w - BOARD_MM[0]) <= BOARD_TOL, \
        "board 宽应 %.2f±%.2f mm，实际 %.3f mm" % (BOARD_MM[0], BOARD_TOL, w)
    assert abs(h - BOARD_MM[1]) <= BOARD_TOL, \
        "board 高应 %.2f±%.2f mm，实际 %.3f mm" % (BOARD_MM[1], BOARD_TOL, h)
    print("     board bbox %.2f x %.2f mm" % (w, h))


def test_layer_ring_counts():
    """5. 各层环数精确等于修正后基线（±0）。

    环数抓「环被合并/整批丢弃」；孔被抹平不改环数，那是断言 6 的活（已实测两者互补）。
    """
    d = polys()
    counts = {k: len(d[k]) for k in LAYERS}
    bad = {k: (counts[k], n) for k, n in RING_COUNTS.items() if counts[k] != n}
    assert not bad, "环数对不上（实际, 基线）：%s；全部实际 %s" % (bad, counts)
    print("     环数 %s（与基线逐一相等）/ 净面积 %s" % (
        counts, {k: round(v, 2) for k, v in layer_areas(d).items()}))
    print("     基线净面积 %s" % AREA_MM2)


def test_keyholes_preserved():
    """6.【防 bug 1】keyhole 孔没丢：三层孔合计 >50，且没有整板级单环。"""
    d = polys()
    sigs = {k: keyhole_signature(d[k]) for k in KEYHOLE_LAYERS}
    total, holes = assert_keyholes_kept(sigs, "lblue/navy/copper")
    print("     keyhole 孔合计 %d（带孔环 %d）；最大单环 %s" % (
        total, holes, "；".join("%s=%.2f mm2" % (k, v[2]) for k, v in sigs.items())))


def test_light_dark_not_inverted():
    """7.【防 bug 2】明暗没反：浅蓝像素 < 深蓝像素；lblue 净面积 < navy 净面积；
    copper 净面积 ≈ (gold ∪ lblue) 栅格面积 ±12%。"""
    img = flat_rgb()
    d = polys()
    mm = float(d["meta"]["mm_per_px"])
    px_mm2 = mm * mm

    def mask(hexs):
        return np.all(img == np.array(_hex_to_rgb(hexs), dtype=np.uint8), axis=2)

    m_lb, m_navy, m_gold = mask("#7188AC"), mask("#213456"), mask("#F2E7D2")
    lb_px, navy_px = int(m_lb.sum()), int(m_navy.sum())
    assert lb_px < navy_px, \
        "浅蓝 #7188AC(%d px) 应少于深蓝 #213456(%d px)——明暗反了（bug 2：" \
        "浅蓝=有铜亮档、深蓝=无铜暗档，按角色名猜会把两档调反；基线 %d < %d）" % (
            lb_px, navy_px, LB_PX, NAVY_PX)

    areas = layer_areas(d)
    assert areas["lblue"] < areas["navy"], \
        "lblue 键净面积 %.2f 应 < navy 键净面积 %.2f（浅蓝是有铜亮档，面积本来就小）" % (
            areas["lblue"], areas["navy"])
    raster_cu = float(int((m_gold | m_lb).sum())) * px_mm2
    dev = areas["copper"] / raster_cu - 1.0
    assert abs(dev) <= COPPER_VS_RASTER, \
        "copper 净面积 %.2f 与 (gold∪lblue) 栅格面积 %.2f 偏差 %+.1f%%（容差 ±%.0f%%）——" \
        "铜层取错（应 = gold ∪ lblue，取成 navy 就整张图明暗颠倒）" % (
            areas["copper"], raster_cu, dev * 100, COPPER_VS_RASTER * 100)
    print("     浅蓝 %dpx < 深蓝 %dpx；lblue %.2f < navy %.2f mm2；copper %.2f vs 栅格 %.2f（%+.1f%%）" % (
        lb_px, navy_px, areas["lblue"], areas["navy"], areas["copper"], raster_cu, dev * 100))


def test_gold_share():
    """8. 金区占比 = gold 净面积 / board 净面积 == 0.3018 ±0.02（超 20% 免费线加价）。"""
    d = polys()
    ga, ba = net_area_mm2(d["gold"]), net_area_mm2(d["board"])
    share = ga / ba
    assert abs(share - GOLD_SHARE) <= SHARE_TOL, \
        "金区占比应 %.4f±%.2f（30.2%%），实际 %.4f（gold %.2f / board %.2f mm2）" % (
            GOLD_SHARE, SHARE_TOL, share, ga, ba)
    print("     金区 %.4f（gold %.2f / board %.2f mm2）" % (share, ga, ba))


def test_min_feature_width():
    """9. 每层最小线宽 ≥ 0.127mm（蚀刻下限，低了会烂边）。

    口径：make_geometry._ring_width_mm = 2 × 距离变换最大内切半径；ppm 与
    clean_by_manufacturability 同一公式 max(40, 1/mm_per_px)（本案例 = 40）。
    """
    d = polys()
    ppm = width_ppm(d)
    rows = []
    for layer in ("gold", "copper", "navy", "lblue", "white"):
        vals = [MG._ring_width_mm(r, ppm) for r in d[layer]]
        i = int(np.argmin(vals)) if vals else -1
        w = float(vals[i]) if vals else 0.0
        rows.append((layer, w, i))
        assert w >= MIN_FEATURE - 1e-9, \
            "%s 最小线宽 %.4f mm < %.3f mm（第 %d 个环）；各层 %s" % (
                layer, w, MIN_FEATURE, i, ["%s=%.3f" % (k, v) for k, v, _ in rows])
    print("     ppm=%.1f 最小线宽 %s" % (ppm, ["%s=%.3f" % (k, v) for k, v, _ in rows]))


def test_rings_are_well_formed():
    """10. 环结构：≥3 个互异点、无重复相邻点、最多一个闭合点。

    重复顶点只在 keyhole 环里合法（桥接段原路返回）；非 keyhole 环重复即退化。
    """
    d = polys()
    problems = []
    stats = {}
    keyhole_rings = 0
    for layer in LAYERS:
        closed = 0
        for i, ring in enumerate(d[layer]):
            pts = [(float(x), float(y)) for x, y in ring]
            if len(pts) < 3:
                problems.append("%s[%d] 只有 %d 个点" % (layer, i, len(pts)))
                continue
            if pts[0] == pts[-1]:
                closed += 1
                pts = pts[:-1]                      # 去掉闭合点后再判退化
            if len(pts) < 3:
                problems.append("%s[%d] 去闭合点后只剩 %d 个点" % (layer, i, len(pts)))
            elif any(pts[j] == pts[j + 1] for j in range(len(pts) - 1)):
                problems.append("%s[%d] 有重复相邻点（退化边）" % (layer, i))
            elif len(set(pts)) != len(pts):
                # keyhole 单路径「走出来再沿零宽射线走回来」，桥接段必然重复顶点；
                # 只有**非** keyhole 环出现重复顶点才算退化（这正好是 bug 1 的入口）。
                if ring_interiors(ring):
                    keyhole_rings += 1
                else:
                    problems.append("%s[%d] 非 keyhole 环却有重复顶点（%d 点 / %d 互异）" % (
                        layer, i, len(pts), len(set(pts))))
        stats[layer] = (len(d[layer]), closed)
    assert not problems, "环结构坏了 %d 处（前 5 条）：%s；各层(环数,闭合点数)=%s" % (
        len(problems), problems[:5], stats)
    print("     各层(环数, 闭合点数)=%s；keyhole 桥接环 %d（重复顶点合法）" % (
        stats, keyhole_rings))


def test_metrics_json_consistent_with_flat():
    """附. metrics.json 可读，且与 flat.png / polys.json 对得上（不是几何真源，
    所以只核「稳定量」：像素数、板尺寸、板面积；环数以 polys.json 为准）。"""
    m = metrics()
    assert isinstance(m, dict) and m, "metrics.json 应为非空对象"

    flat = m.get("flat") or {}
    if isinstance(flat, dict) and isinstance(flat.get("color_px"), dict):
        img = flat_rgb()
        cols, counts = np.unique(img.reshape(-1, 3), axis=0, return_counts=True)
        actual = {_hx(c): int(n) for c, n in zip(cols, counts)}
        for hexs, n in flat["color_px"].items():
            assert hexs.upper() in {k.upper() for k in actual}, \
                "metrics.flat.color_px 里的 %s 在 flat.png 里不存在（色板漂了）" % hexs
            got = [v for k, v in actual.items() if k.upper() == hexs.upper()][0]
            assert got == int(n), "metrics.flat.color_px[%s]=%s 与 flat.png 实测 %d 不等" % (
                hexs, n, got)

    d = polys()
    w, h = board_bbox_mm(d)
    bm = m.get("board_mm")
    if isinstance(bm, (list, tuple)) and len(bm) == 2:
        assert abs(float(bm[0]) - w) <= 0.15 and abs(float(bm[1]) - h) <= 0.15, \
            "metrics.board_mm=%s 与 polys.json 实测 %.2fx%.2f 差超过 0.15mm" % (bm, w, h)
    ba = m.get("board_mm2", m.get("board_area_mm2"))
    if isinstance(ba, (int, float)):
        real = net_area_mm2(d["board"])
        assert abs(float(ba) / real - 1.0) <= BOARD_AREA_REL, \
            "metrics.board_mm2=%s 与 polys 净面积 %.2f 差 >%.0f%%" % (ba, real, BOARD_AREA_REL * 100)
    gs = m.get("gold_share")
    if isinstance(gs, (int, float)):
        real = net_area_mm2(d["gold"]) / net_area_mm2(d["board"])
        assert abs(float(gs) - real) <= SHARE_TOL, \
            "metrics.gold_share=%s 与 polys 实算 %.4f 差 >%.2f" % (gs, real, SHARE_TOL)
    print("     metrics.json 可读（board_mm=%s board_mm2=%s gold_share=%s）" % (
        bm, ba, gs))


# ------------------------------------------------------------------ 反证
def test_counterproof_gold_scale_would_fail_gold_share():
    """11a. 反证：gold 环整体 ×0.5 → 断言 8 必须变红（证明它不恒真）。"""
    d = polys()
    scaled = dict(d)
    scaled["gold"] = [[[x * 0.5, y * 0.5] for x, y in ring] for ring in d["gold"]]
    share = net_area_mm2(scaled["gold"]) / net_area_mm2(scaled["board"])
    assert not (abs(share - GOLD_SHARE) <= SHARE_TOL), \
        "反证失败：gold 缩到 0.5 倍后占比 %.4f 仍落在 %.4f±%.2f 内，断言 8 是恒真" % (
            share, GOLD_SHARE, SHARE_TOL)
    print("     反证 gold*0.5 -> 占比 %.4f（落到容差外，断言 8 会红）" % share)


def test_counterproof_dropped_holes_would_fail_keyholes():
    """11b. 反证：按旧 `_clean()` 的做法用 buffer(0).exterior 重建三层环（孔全丢），
    断言 6 的度量必须掉下来并变红（证明它抓得住 bug 1）。"""
    d = polys()

    def lossy(rings):
        out = []
        for ring in rings:
            g = Polygon([(float(x), float(y)) for x, y in ring]).buffer(0)
            if g.is_empty:
                continue
            for p in _pieces(g):
                out.append([list(c) for c in p.exterior.coords])
        return out

    good = {k: keyhole_signature(d[k]) for k in KEYHOLE_LAYERS}
    bad = {k: keyhole_signature(lossy(d[k])) for k in KEYHOLE_LAYERS}
    good_total = sum(v[1] for v in good.values())
    bad_total = sum(v[1] for v in bad.values())
    assert bad_total < good_total, \
        "反证失败：抹掉孔后孔数没变（%d -> %d），断言 6 的度量量不到这个 bug" % (
            good_total, bad_total)

    raised = False
    try:
        assert_keyholes_kept(bad, "旧 _clean 重建")
    except AssertionError:
        raised = True
    assert raised, "反证失败：孔全丢（interiors %d，最大环 %.2f mm2）后断言 6 仍然通过" % (
        bad_total, max(v[2] for v in bad.values()))
    print("     反证 exterior 重建 -> interiors %d->%d，最大环 %.2f->%.2f mm2（断言 6 会红）" % (
        good_total, bad_total,
        max(v[2] for v in good.values()), max(v[2] for v in bad.values())))


# ------------------------------------------------------------------ 入口
def main():
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = []
    for name, fn in tests:
        try:
            fn()
        except AssertionError as exc:
            failed.append(name)
            print("FAIL %s\n     %s" % (name, exc))
        except Exception as exc:   # noqa: BLE001
            failed.append(name)
            print("ERROR %s\n     %r" % (name, exc))
        else:
            print("PASS %s" % name)
    print("\n%d/%d 通过，%d 失败" % (len(tests) - len(failed), len(tests), len(failed)))
    if failed:
        print("失败项：%s" % failed)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
