# -*- coding: utf-8 -*-
"""艺术 PCB 几何生成：一张四色平涂图 -> 可直接写进 EDA 的多边形 JSON。

用法：
  python make_geometry.py --src maid.png --out ./out --height 90
  python make_geometry.py --src maid.png --out ./out --colors "gold:#B38E5D,navy:#243053,lblue:#75A1CE,white:#FFFFFF"
  python make_geometry.py --src cat.png  --out ./out --height 60 --single-blue

产物（都在 --out 目录）：
  polys.json     board / copper / gold / white 四组多边形（单位 mm，中心为原点）
  preview.png    成品色模拟
  compare.png    源图 | 成品模拟 并排

v2 更新（借鉴外部开源工程经验，自研重写）：
  1. 亚像素圆滑：矢量环经 shapely 保形简化 + 缓冲往返，磨掉像素阶梯（shapely 缺失时自动降级旧行为）
  2. 碎片清理改为「物理尺寸阈值 + 并回周边主导色」，细长线（bbox 对角 >= 1mm）保留
     ——阈值按 mm 换算，同一张图换分辨率结果不漂移；不再用 MORPH_OPEN（会截断细线）
  3. 自动分色加两簇门槛：k-means 中间两簇亮度差 <18 且小簇 <4% 时并回相邻簇，
     同色系明暗渐变不再被劈成两个颜色（手动 --colors 不受影响）
"""
import argparse
import json
import math
import os

import cv2
import cjk_io  # noqa: E402,F401  中文路径兼容：为 cv2 装上 imread/imwrite
import numpy as np

try:
    from shapely.geometry import LineString as SLineString
    from shapely.geometry import Point as SPoint
    from shapely.geometry import Polygon as SPolygon
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False

ROLES = ("gold", "navy", "lblue", "white")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="四色平涂源图")
    p.add_argument("--out", default="out", help="输出目录")
    p.add_argument("--height", type=float, default=90.0, help="成品主体高度 mm（不含板边余量）")
    p.add_argument("--margin", type=float, default=0.42, help="板边余量 mm")
    p.add_argument("--copper-in", type=float, default=0.42, help="铜内缩 mm")
    p.add_argument("--up", type=int, default=4, help="描边前上采样倍数")
    p.add_argument("--colors", default=None, help="手动指定四色，如 gold:#B38E5D,navy:#243053,lblue:#75A1CE,white:#FFFFFF")
    p.add_argument("--single-blue", dest="two_blue", action="store_false",
                   help="单蓝模式：铜=整个剪影，不做明暗两档（最干净，无细缝）")
    p.add_argument("--speck", default="auto", choices=["auto", "keep", "off"],
                   help="小色块清理策略：auto=按细节密度自适应（细节层豁免），keep=全保留，off=老行为按默认阈值全清")
    p.add_argument("--ppm", type=float, default=12.0, help="预览分辨率 px/mm")
    p.add_argument("--geoclean", default="merge", choices=["merge", "grow", "keep"],
                   help="矢量层工艺下限清理：merge=小件先并回最近的合格件、并不了才丢弃并记账（默认）；"
                        "grow=把小件增宽到最小线宽后保留；keep=不清理（调试/反证用）")
    p.add_argument("--edge-r", dest="edge_r", type=float, default=0.05,
                   help="板框边缘圆滑半径 mm（0=关闭）。单次缓冲往返，尖角会被钉住")
    return p.parse_args()


def hex2bgr(s):
    s = s.strip().lstrip("#")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return (b, g, r)


def build_palette(img, subj, manual):
    """返回 {角色: BGR 主色}。manual 优先；否则 k-means(k=4) + 自动分角色。

    自动模式带「两簇门槛」：中间两簇亮度差 <18 且小簇占比 <4% 时并回相邻簇，
    同色系明暗渐变不会被劈成深浅两个颜色（外部开源工程实测经验，v3.10 口径）。
    """
    if manual:
        pal = {}
        for item in manual.split(","):
            k, v = item.split(":")
            pal[k.strip()] = hex2bgr(v)
        missing = [r for r in ROLES if r not in pal]
        if missing:
            raise SystemExit("--colors 缺少角色: %s" % ",".join(missing))
        return pal, "manual"

    px = img[subj == 1].reshape(-1, 3).astype(np.float32)
    sel = px[np.random.RandomState(0).choice(len(px), min(80000, len(px)), replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, _, cen = cv2.kmeans(sel, 4, None, crit, 8, cv2.KMEANS_PP_CENTERS)
    _, lab_k, _ = cv2.kmeans(sel, 4, None, crit, 8, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(lab_k.ravel(), minlength=4)

    lab = cv2.cvtColor(np.uint8([cen]), cv2.COLOR_BGR2LAB)[0].astype(np.float32)
    order = np.argsort(-lab[:, 0])           # 亮 -> 暗
    pal = {}

    pal["white"] = tuple(int(v) for v in cen[order[0]])
    pal["navy"] = tuple(int(v) for v in cen[order[-1]])
    mid = list(order[1:3])

    # ---- 两簇门槛（只在自动模式生效）----
    # 中间两簇亮度差 <18 且小簇 <4%：只是主色的明暗渐变，小簇锚点并入大簇。
    l_mid = (lab[mid[0], 0], lab[mid[1], 0])
    tot_mid = counts[mid[0]] + counts[mid[1]]
    share = min(counts[mid[0]], counts[mid[1]]) / max(1, tot_mid)
    if abs(l_mid[0] - l_mid[1]) < 18.0 and share < 0.04:
        big = mid[0] if counts[mid[0]] >= counts[mid[1]] else mid[1]
        small = mid[1] if big == mid[0] else mid[0]
        cen[small] = cen[big]
        pal["gold"] = tuple(int(v) for v in cen[big])
        pal["lblue"] = tuple(int(v) for v in cen[big])
        return pal, "auto(k=4, merged-mid)"

    # 剩下两簇：b* 更大（偏黄）的那个当金线
    if lab[mid[0], 2] >= lab[mid[1], 2]:
        pal["gold"], pal["lblue"] = tuple(int(v) for v in cen[mid[0]]), tuple(int(v) for v in cen[mid[1]])
    else:
        pal["gold"], pal["lblue"] = tuple(int(v) for v in cen[mid[1]]), tuple(int(v) for v in cen[mid[0]])
    return pal, "auto(k=4)"


def anchors(pal):
    """每个主色生成 3 档明暗锚点，用来吸收源图的阴影与高光。"""
    out = []
    for role in ROLES:
        base = np.array(pal[role], np.float32)
        for f in (0.6, 0.8, 1.0, 1.2):
            c = np.clip(base * f, 0, 255).astype(np.uint8)
            out.append((role, c))
    return out


def subject_mask(img):
    H, W = img.shape[:2]
    near_white = (img.min(axis=2) > 232).astype(np.uint8)
    bg = near_white.copy()
    ff = np.zeros((H + 2, W + 2), np.uint8)
    for s in [(0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1)]:
        if bg[s[1], s[0]]:
            cv2.floodFill(bg, ff, s, 2)
    bg = cv2.dilate((bg == 2).astype(np.uint8), np.ones((3, 3), np.uint8))
    subj = (1 - bg).astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(subj, 8)
    if n <= 1:
        raise SystemExit("没找到主体，确认背景是纯白且与主体分离")
    subj = (lb == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    subj = cv2.morphologyEx(subj, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    inv = (1 - subj).astype(np.uint8)
    t = inv.copy()
    ff = np.zeros((H + 2, W + 2), np.uint8)
    cv2.floodFill(t, ff, (0, 0), 2)
    return subj | ((inv == 1) & (t != 2)).astype(np.uint8)


def speck_detail_flags(cls, subj, scale, min_area_mm2=0.02, keep_diag_mm=1.0):
    """每层判定是否为「细节层」：按聚集度区分细节装饰与噪点。

    会触发清理的小块（面积<min_area 且对角<keep_diag）里，
    「1mm 半径内有同类同伴」的视为有意细节（星尘、珠链、碎金是成簇的），
    孤立散点视为噪点。有同伴的小块面积占比 >=0.02% 即细节层。
    面积/数量占比都不行：大色块图上撒几十个噪点数量占比照样很高，
    成簇细节的面积占比又往往 <0.05%，只有聚集度能把两者分开。
    """
    flags = {}
    for role in ROLES:
        i = ROLES.index(role) + 1
        m = ((cls == i) & (subj == 1)).astype(np.uint8)
        n, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
        small = []
        for k in range(1, n):
            a = st[k, cv2.CC_STAT_AREA]
            if a * scale * scale >= min_area_mm2:
                continue
            w, h = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
            if math.hypot(w, h) * scale >= keep_diag_mm:
                continue
            small.append((st[k, cv2.CC_STAT_LEFT] + w / 2.0,
                          st[k, cv2.CC_STAT_TOP] + h / 2.0, float(a)))
        if len(small) < 3:
            flags[role] = False
            continue
        pts = np.array([[s[0], s[1]] for s in small])
        dd = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2))
        buddies = (dd <= (1.0 / scale)).sum(axis=1) - 1      # 1mm 半径内同伴数
        detail_area = sum(a for s, b in zip(small, buddies) if b >= 1)
        flags[role] = detail_area / max(1.0, float(m.sum())) >= 0.0002
    return flags


def merge_specks(cls, subj, scale, policy="auto", min_area_mm2=0.02, keep_diag_mm=1.0):
    """把过小色块并回周边主导色（不直接删、不留洞）；细长线保留。

    - 面积阈值按物理尺寸换算：同一张图换分辨率，清理结果不漂移
      （外部开源工程实测：固定像素阈值让同图不同分辨率分色差 79%）
    - 细长块（bbox 对角 >= keep_diag_mm）免删：蕾丝边、睫毛、白挑染都是
      细长条，按面积过滤会整条消失
    - policy=auto：细节层（1mm 内有同伴的小块面积占比 >=0.02%）整层豁免，
      其余层走默认阈值清零星噪点
    - policy=keep：完全不清；policy=off：所有层走默认阈值（老行为）
    - 每个小块的替换色 = 邻域像素投票最多的角色（无邻色时才保持原样）
    """
    detail = {}
    if policy == "auto":
        detail = speck_detail_flags(cls, subj, scale, min_area_mm2, keep_diag_mm)
        names = [r for r in ROLES if detail.get(r)]
        print("碎片清理: auto —— 细节层 %s 全保留，其余层按默认阈值清理" % (names if names else "无"))
    elif policy == "keep":
        print("碎片清理: keep —— 全部保留，不清任何小色块")
    else:
        print("碎片清理: off —— 所有层按默认阈值 %gmm²/%gmm 清理" % (min_area_mm2, keep_diag_mm))

    out = cls.copy()
    for role in ROLES:
        i = ROLES.index(role) + 1
        m = ((cls == i) & (subj == 1)).astype(np.uint8)
        n, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
        if policy == "keep" or (policy == "auto" and detail.get(role)):
            continue
        ma, kd = min_area_mm2, keep_diag_mm
        for k in range(1, n):
            area_mm2 = st[k, cv2.CC_STAT_AREA] * scale * scale
            if area_mm2 >= ma:
                continue
            w, h = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
            if math.hypot(w, h) * scale >= kd:
                continue
            x, y = st[k, cv2.CC_STAT_LEFT], st[k, cv2.CC_STAT_TOP]
            x0, y0 = max(0, x - 1), max(0, y - 1)
            x1, y1 = min(cls.shape[1], x + w + 1), min(cls.shape[0], y + h + 1)
            blk = (lb[y0:y1, x0:x1] == k)
            nb = cv2.dilate(blk.astype(np.uint8), np.ones((3, 3), np.uint8)) & (blk == 0)
            neigh = cls[y0:y1, x0:x1][nb == 1]
            if neigh.size == 0:
                continue
            votes = np.bincount(neigh.ravel(), minlength=5)
            repl = int(votes.argmax())
            out[y0:y1, x0:x1][blk] = repl
    return out


def polys(mask, scale, up, eps_mm, passes, lam, min_mm2, cx, cy, round_r=0.02):
    """轮廓 -> 单路径 keyhole 多边形（mm）。孔保持 findContours 的绕向。

    round_r>0 且 shapely 可用时，每条环在合并 keyhole 前做亚像素圆滑：
    保形简化 + 缓冲往返，磨掉二值轮廓的像素阶梯。
    """
    big = cv2.resize(mask * 255, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    big = cv2.GaussianBlur(big, (0, 0), 1.0)
    big = (big > 127).astype(np.uint8)
    cnts, hier = cv2.findContours(big, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier = hier[0]
    s = scale / up
    delta = 0.0

    def simp(c):
        # 先平滑「稠密」轮廓、再简化。顺序反过来会出事：approxPolyDP 把长直边
        # 压成两个角点后，平滑每 pass 都把这俩角点朝邻边平均，4 pass 能把整条
        # 底边吃掉 5~7mm，导致板框内缩、铜层露到框外、DRC 报 Board Outline to Fill。
        dense = c.reshape(-1, 2).astype(np.float64)
        if len(dense) > 500:
            dense = dense[::max(1, len(dense) // 500)]
        for _ in range(passes):
            dense = (1 - lam) * dense + lam * (np.roll(dense, 1, 0) + np.roll(dense, -1, 0)) / 2
        ap = cv2.approxPolyDP(dense.astype(np.float32).reshape(-1, 1, 2), eps_mm / s, True)
        ap = ap.reshape(-1, 2).astype(np.float64)
        if len(ap) < 3:
            return None
        return ap

    def to_mm(pts_px):
        return np.stack([(pts_px[:, 0] / up - cx) * scale,
                         -(pts_px[:, 1] / up - cy) * scale], axis=1)

    def round_ring(ring_mm, r_mm):
        """shapely 亚像素圆滑：保形简化 + 缓冲往返（join_style=1 圆角）。
        输入 mm 坐标闭合环，返回 mm 坐标闭合环（首尾不重复，绕向与原环一致）；
        失败时原样返回。"""
        if len(ring_mm) < 8 or r_mm <= 0:
            return ring_mm
        try:
            signed = float(np.sum(ring_mm[:, 0] * np.roll(ring_mm[:, 1], -1)
                                  - np.roll(ring_mm[:, 0], -1) * ring_mm[:, 1])) / 2
            p = SPolygon(ring_mm)
            if not p.is_valid:
                p = p.buffer(0)
            if p.is_empty or p.area <= 0:
                return ring_mm
            p = p.simplify(eps_mm, preserve_topology=True)
            if p.is_empty:
                return ring_mm
            # resolution=4：每 1/4 圆只放 4 段，避免小半径缓冲产出海量弧段顶点
            q = p.buffer(r_mm, join_style=1, resolution=4).buffer(-r_mm, join_style=1, resolution=4)
            if q.is_empty:
                return ring_mm
            if q.geom_type == "Polygon":
                ring = np.asarray(q.exterior.coords)[:, :2]
            else:
                parts = [g for g in q.geoms if g.geom_type == "Polygon" and g.area > 0]
                if not parts:
                    return ring_mm
                ring = np.asarray(max(parts, key=lambda g: g.area).exterior.coords)[:, :2]
            # 缓冲往返产生的小弧段再压缩一次，把顶点数压回合理水平
            p2 = SPolygon(ring)
            if p2.is_valid and not p2.is_empty:
                p2 = p2.simplify(eps_mm * 0.75, preserve_topology=True)
                if p2.geom_type == "Polygon":
                    ring = np.asarray(p2.exterior.coords)[:, :2]
                else:
                    pts2 = [g for g in p2.geoms if g.geom_type == "Polygon" and g.area > 0]
                    if pts2:
                        ring = np.asarray(max(pts2, key=lambda g: g.area).exterior.coords)[:, :2]
            if len(ring) >= 4 and np.allclose(ring[0], ring[-1], atol=1e-9):
                ring = ring[:-1]
            if len(ring) < 3:
                return ring_mm
            # shapely 的 buffer 输出 exterior 固定 CCW；把绕向改回与原环一致，
            # 否则 keyhole 单路径的孔绕向反转，shoelace 面积会把孔加成实心。
            new_signed = float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1)
                                     - np.roll(ring[:, 0], -1) * ring[:, 1])) / 2
            if signed != 0 and new_signed != 0 and (signed > 0) != (new_signed > 0):
                ring = ring[::-1]
            return ring
        except Exception:
            return ring_mm

    ring_cache = {}

    def ring_mm(idx):
        """第 idx 条轮廓 -> mm 坐标平滑环（每条环独立圆滑，孔不被填）。"""
        if idx not in ring_cache:
            p = simp(cnts[idx])
            if p is None:
                ring_cache[idx] = None
            else:
                r = to_mm(p)
                ring_cache[idx] = round_ring(r, round_r) if (HAS_SHAPELY and round_r > 0) else r
        return ring_cache[idx]

    out = []
    for i, c in enumerate(cnts):
        if hier[i][3] != -1:
            continue
        if cv2.contourArea(c) * s * s < min_mm2:
            continue
        merged = ring_mm(i)
        if merged is None:
            continue
        for j in range(len(cnts)):
            if hier[j][3] != i or cv2.contourArea(cnts[j]) * s * s < min_mm2 * 0.4:
                continue
            h = ring_mm(j)
            if h is None:
                continue
            k = int(np.argmin(((merged - h[0]) ** 2).sum(1)))
            merged = np.vstack([merged[:k + 1], h, h[:1] + [delta, delta],
                                merged[k:k + 1] + [delta, delta], merged[k + 1:]])
        out.append(merged)
    return out


def shoelace_mm2(p):
    q = np.asarray(p)
    x, y = q[:, 0], q[:, 1]
    return abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) / 2)


# --------------------------------------------------------------- 工艺下限清理
# 嘉立创公开工艺下限（写死在这里，不许为过验收调小）：
#   min_area_mm2=0.05   单块最小面积（低于此值工厂做不出来，只会剩个残点）
#   min_feature_mm=0.127 最小线宽/间隙（蚀刻时窄于此值会烂边）
GEO_MIN_AREA_MM2 = 0.05
GEO_MIN_FEATURE_MM = 0.127


def _ring_area_mm2(ring):
    """环的净面积 mm2。keyhole 单路径（外环 + 零宽射线接进来的孔）在 GEOS 里是
    invalid，直接读 .area 会错；buffer(0) 先把自接触点节点化再读，
    与 polys.json 既有面积对账（shoelace）同口径。shapely 不可用时回退 shoelace。
    """
    if not HAS_SHAPELY:
        return shoelace_mm2(ring)
    try:
        p = SPolygon(np.asarray(ring, np.float64))
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty and p.is_valid:
            return float(p.area)
    except Exception:
        pass
    return shoelace_mm2(ring)


def _ring_width_mm(ring, ppm):
    """单个环的最大内切宽度 mm = 2 * max(distanceTransform)。

    为什么必须量宽度而不是只判面积：0.3mm² 但只有 0.35mm 宽的细件面积达标，
    蚀刻照样烂边；只按面积过滤的清理抓不到它。
    为什么 ppm 下限取 40 而不是 20：0.127mm 在 20px/mm 上只有 2.5px，
    距离变换 ±1px 量化误差折合 ±0.05mm，判据本身会翻来覆去。
    """
    pts = np.asarray(ring, np.float64)
    x0, y0 = pts[:, 0].min() - 0.05, pts[:, 1].min() - 0.05
    x1, y1 = pts[:, 0].max() + 0.05, pts[:, 1].max() + 0.05
    W = int(math.ceil((x1 - x0) * ppm)) + 3
    H = int(math.ceil((y1 - y0) * ppm)) + 3
    m = np.zeros((H, W), np.uint8)
    px = np.stack([(pts[:, 0] - x0) * ppm + 1.0, (y1 - pts[:, 1]) * ppm + 1.0], axis=1)
    cv2.fillPoly(m, [np.round(px).astype(np.int32)], 1)   # even-odd：keyhole 的孔自动挖掉
    if int(m.sum()) == 0:
        return 0.0
    # 补 1px 零边框：若掩膜铺满整幅（没有零像素），cv2.distanceTransform 没有种子点，
    # 会返回未初始化内存（实测出现过 1.7e37 这种脏数）
    dt = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)
    return 2.0 * float(dt.max()) / ppm


def _poly_from_ring(ring):
    if not HAS_SHAPELY:
        return None
    try:
        p = SPolygon(np.asarray(ring, np.float64))
        if not p.is_valid:
            p = p.buffer(0)
        if p.is_empty or not p.is_valid:
            return None
        return p
    except Exception:
        return None


def _poly_parts(geom):
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        return [g for g in geom.geoms if g.geom_type == "Polygon" and g.area > 0]
    return []


def _keyhole_path(poly):
    """(Multi)Polygon -> 单路径 keyhole 环（外环 + 零宽射线接进来的孔），
    与 polys() 拼孔的方式完全一致，下游 EDA 写入不用改。
    """
    ext = np.asarray(poly.exterior.coords)[:, :2]
    if len(ext) > 1 and np.allclose(ext[0], ext[-1]):
        ext = ext[:-1]
    ring = ext
    for h in poly.interiors:
        hp = np.asarray(h.coords)[:, :2]
        if len(hp) > 1 and np.allclose(hp[0], hp[-1]):
            hp = hp[:-1]
        if len(hp) < 3:
            continue
        k = int(np.argmin(((ring - hp[0]) ** 2).sum(1)))
        ring = np.vstack([ring[:k + 1], hp, hp[:1], ring[k:k + 1], ring[k + 1:]])
    return ring


def clean_by_manufacturability(rings_mm, scale_mm_per_px, min_area_mm2=GEO_MIN_AREA_MM2,
                               min_feature_mm=GEO_MIN_FEATURE_MM, policy="merge",
                               merge_gap_mm=0.15, ppm_floor=40.0):
    """一层多边形按「面积 + 形态」双下限清理，返回 (new_rings, report)。

    为什么两个判据都要（这是本函数的全部理由）：
      - 只判面积：0.3mm² 但只有 0.35mm 宽的细件照样算合格，蚀刻会烂边；
      - 只判宽度：大而薄的合法形状（一条 0.2mm 宽的长走线，面积几十 mm²）会被误杀。
      任一条命中即不合格，report 里分开计数（dropped_area_count / dropped_shape_count）。

    处置：
      merge（默认）先把不合格件并回最近的合格件：两者相距 <= merge_gap_mm 时做
        「闭运算桥接」（union -> buffer(+g) -> buffer(-g)）合成一条环；
        桥接后必须包含原件的代表点，否则视为合并失败（例如件落在别人的孔里）
        就走丢弃，避免出现「并了一下结果把件弄没了」却没人知道。
        并不了就丢弃，并在 report['dropped'] 与一行 GEOCLEAN=DROP 里记账——
        绝对不静默删除：丢了哪件、面积多少、多宽，永远可见。
      grow   把小件膨胀到同时满足两个下限为止（步长 0.01mm，上限 1mm）；
             够不到就 grow_failed 记账并原样保留。
      keep   不动（调试/反证用）。

    为什么不直接「删了事」：删掉会在成品上留一个缺角/洞，而并回=该区域归邻件，
    物理上就是「这点铜/金跟旁边一起做出来」。
    """
    rings = [np.asarray(r, np.float64) for r in rings_mm]
    ppm = max(float(ppm_floor), 1.0 / max(1e-9, float(scale_mm_per_px)))
    report = {"policy": policy, "dropped_area_count": 0, "dropped_shape_count": 0,
              "dropped_rings": 0, "dropped_area_mm2": 0.0, "grown": 0,
              "min_area_mm2": float(min_area_mm2), "min_feature_mm": float(min_feature_mm),
              "ppm": round(ppm, 3), "merge_gap_mm": float(merge_gap_mm),
              "parts_in": len(rings), "parts_out": len(rings), "parts_bad": 0,
              "bad_area_count": 0, "bad_shape_count": 0,
              "merged_rings": 0, "merged_area_mm2": 0.0, "grow_failed": 0,
              "dropped": [], "merged": []}
    # 量测放在 keep 早退之前：keep 也要能报「这一层本来有几件不合格」，
    # 否则反证时 keep 的 report 里 parts_bad=0，看着像没问题。
    if rings:
        metrics = [(_ring_area_mm2(r), _ring_width_mm(r, ppm)) for r in rings]
        bad = [i for i, (a, w) in enumerate(metrics) if a < min_area_mm2 or w < min_feature_mm]
    else:
        metrics, bad = [], []
    report["parts_bad"] = len(bad)
    report["bad_area_count"] = sum(1 for i in bad if metrics[i][0] < min_area_mm2)
    report["bad_shape_count"] = sum(1 for i in bad if metrics[i][1] < min_feature_mm)
    if policy == "keep" or not rings:
        return rings, report

    if policy == "grow":
        out = []
        for i, r in enumerate(rings):
            if i not in bad:
                out.append(r)
                continue
            p = _poly_from_ring(r)
            if p is None:
                out.append(r)
                report["grow_failed"] += 1
                continue
            d, done = 0.0, False
            while d < 1.0001:
                parts = sorted(_poly_parts(p.buffer(d, join_style=1, resolution=8)),
                               key=lambda g: -g.area)
                if parts:
                    qw = _ring_width_mm(_keyhole_path(parts[0]), ppm)
                    if float(parts[0].area) >= min_area_mm2 and qw >= min_feature_mm:
                        out.append(_keyhole_path(parts[0]))
                        done = True
                        break
                d += 0.01
            if done:
                report["grown"] += 1
            else:
                report["grow_failed"] += 1
                out.append(r)
    else:
        bad_set, removed, extra = set(bad), set(), []
        for i in bad:
            area, wid = metrics[i]
            gi = _poly_from_ring(rings[i])
            best, best_gap = None, None
            if gi is not None:
                for j in range(len(rings)):
                    if j == i or j in bad_set or j in removed:
                        continue
                    gj = _poly_from_ring(rings[j])
                    if gj is None:
                        continue
                    gap = float(gi.distance(gj))
                    if gap <= merge_gap_mm and (best_gap is None or gap < best_gap):
                        best, best_gap = j, gap
            merged = None
            if best is not None:
                try:
                    gj = _poly_from_ring(rings[best])
                    g = gi.union(gj).buffer(merge_gap_mm, join_style=1, resolution=8)
                    g = g.buffer(-merge_gap_mm, join_style=1, resolution=8)
                    parts = sorted(_poly_parts(g), key=lambda x: -x.area)
                    if parts and parts[0].contains(gi.representative_point()):
                        merged = parts[0]
                        extra.extend(_keyhole_path(x) for x in parts[1:])
                except Exception:
                    merged = None
            if merged is not None:
                rings[best] = _keyhole_path(merged)
                removed.add(i)
                report["merged_rings"] += 1
                report["merged_area_mm2"] += float(area)
                report["merged"].append({"part": i, "into": best,
                                         "gap_mm": round(float(best_gap), 4),
                                         "area_mm2": round(float(area), 4),
                                         "width_mm": round(float(wid), 4)})
                continue
            removed.add(i)
            report["dropped_rings"] += 1
            report["dropped_area_mm2"] += float(area)
            if area < min_area_mm2:
                report["dropped_area_count"] += 1
            if wid < min_feature_mm:
                report["dropped_shape_count"] += 1
            report["dropped"].append({"part": i, "area_mm2": round(float(area), 4),
                                      "width_mm": round(float(wid), 4)})
        out = [rings[i] for i in range(len(rings)) if i not in removed]
        out.extend(extra)

    report["parts_out"] = len(out)
    report["dropped_area_mm2"] = round(report["dropped_area_mm2"], 6)
    report["merged_area_mm2"] = round(report["merged_area_mm2"], 6)
    if report["dropped_rings"]:
        print("  GEOCLEAN=DROP n=%d area=%.4fmm2 policy=%s" % (
            report["dropped_rings"], report["dropped_area_mm2"], policy))
    return out, report


def _find_corners(ring, win_mm, deg):
    """按「沿环固定弧长」取 ±win_mm 的邻点算转角，找尖角。

    为什么按弧长而不是按索引：真实环在像素台阶区顶点密集、在长直边区顶点稀疏，
    按索引取邻点会让直边上的点也被算成大转角（假角点）。
    """
    n = len(ring)
    seg = np.linalg.norm(np.diff(np.vstack([ring, ring[:1]]), axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 4.0 * win_mm or n < 8:
        return []

    def at(idx, delta):
        t = (float(cum[idx]) + delta) % total
        k = max(0, min(int(np.searchsorted(cum, t, side="right") - 1), n - 1))
        L = seg[k] if seg[k] > 1e-12 else 1e-12
        f = (t - float(cum[k])) / L
        return ring[k] + f * (ring[(k + 1) % n] - ring[k])

    found = []
    for i in range(n):
        a, b, c = at(i, -win_mm), ring[i], at(i, +win_mm)
        v1, v2 = b - a, c - b
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        cosa = float(np.dot(v1, v2) / (n1 * n2))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, cosa))))
        if ang >= deg:
            found.append((ang, np.asarray(b, np.float64)))
    found.sort(key=lambda t: -t[0])
    kept = []
    for ang, p in found:
        if all(float(np.linalg.norm(p - q)) > win_mm for _, q in kept):
            kept.append((ang, p))
    return [p for _, p in kept]


def edge_smooth(ring_mm, r_mm=0.05, preserve_corners=True, corner_deg=60.0,
                corner_win_mm=0.25, simplify_mm=0.01):
    """单条闭合环：单次缓冲往返磨掉像素阶梯，尖角钉住，返回 (new_ring, report)。

    这里踩过的坑（外部参考工程实测）：buffer(r).buffer(-r) 往返做多次，每 pass 都把
    被压成两个角点的长直边朝邻边平均，4 pass 能吃掉 5~7mm 底边 —— 板框内缩、
    铜层露到框外、DRC 报 Board Outline to Fill。所以：
      1. 只做一次往返（不做 passes 循环）；
      2. preserve_corners 时先找尖角（±corner_win_mm 弧长邻点的转角 > corner_deg），
         往返后再把尖角点插回环上（插回后必须仍是合法多边形，否则这枚角放弃）；
      3. report['max_dev_mm'] = 新环每点到原环的最大最近距离，这是「有没有吃掉直边」
         的量化判据（吃掉直边 -> 新点落在原环内部，距离就是吃掉的量）。
    """
    ring = np.asarray(ring_mm, np.float64)
    if len(ring) > 1 and np.allclose(ring[0], ring[-1]):
        ring = ring[:-1]
    report = {"corners_kept": 0, "max_dev_mm": 0.0, "n_in": int(len(ring)),
              "n_out": int(len(ring)), "r_mm": float(r_mm), "hausdorff_mm": 0.0,
              "bbox_delta_mm": [0.0, 0.0], "area_in_mm2": 0.0, "area_out_mm2": 0.0,
              "applied": False}
    if len(ring) < 8 or r_mm <= 0 or not HAS_SHAPELY:
        return ring, report
    report["area_in_mm2"] = round(_ring_area_mm2(ring), 6)
    p = _poly_from_ring(ring)
    if p is None:
        return ring, report
    base = SLineString(np.vstack([ring, ring[:1]]))
    corners = _find_corners(ring, corner_win_mm, corner_deg) if preserve_corners else []
    try:
        q = p.buffer(r_mm, join_style=1, resolution=8).buffer(-r_mm, join_style=1, resolution=8)
        parts = sorted(_poly_parts(q), key=lambda g: -g.area)
        if not parts:
            return ring, report
        q = parts[0]
        if simplify_mm > 0:
            sq = q.simplify(simplify_mm, preserve_topology=True)
            if not sq.is_empty and sq.geom_type == "Polygon":
                q = sq
        new = _keyhole_path(q)
    except Exception:
        return ring, report
    if len(new) < 4:
        return ring, report
    pinned = 0
    lost = 0
    pin_tol = max(0.005, 0.2 * float(r_mm))
    for c in corners:
        nl = SLineString(np.vstack([new, new[:1]]))
        if float(nl.distance(SPoint(c))) <= pin_tol:
            continue                      # 往返后本来就还在容差内，算保住
        idx = int(np.argmin(((new - c) ** 2).sum(1)))
        cand, ok = new.copy(), False
        cand[idx] = c                     # 先试「把最近顶点吸附到角点」
        try:
            if SPolygon(cand).is_valid and SPolygon(cand).area > 0:
                new, ok = cand, True
        except Exception:
            ok = False
        if not ok:                        # 吸附不行再插点
            cand = np.insert(new, idx, c, axis=0)
            try:
                if SPolygon(cand).is_valid and SPolygon(cand).area > 0:
                    new, ok = cand, True
            except Exception:
                ok = False
        if ok:
            pinned += 1
        else:
            lost += 1
    report["corners_found"] = int(len(corners))
    report["corners_pinned"] = int(pinned)
    report["corners_lost"] = int(lost)
    report["corners_kept"] = int(len(corners) - lost)
    report["pin_tol_mm"] = round(float(pin_tol), 6)
    report["n_out"] = int(len(new))
    report["applied"] = True
    report["max_dev_mm"] = round(max(float(base.distance(SPoint(pt))) for pt in new), 6)
    newl = SLineString(np.vstack([new, new[:1]]))
    report["hausdorff_mm"] = round(max(report["max_dev_mm"],
                                       max(float(newl.distance(SPoint(pt))) for pt in ring)), 6)
    report["area_out_mm2"] = round(_ring_area_mm2(new), 6)
    bx = (ring[:, 0].max() - ring[:, 0].min(), ring[:, 1].max() - ring[:, 1].min())
    nx = (new[:, 0].max() - new[:, 0].min(), new[:, 1].max() - new[:, 1].min())
    report["bbox_delta_mm"] = [round(float(nx[0] - bx[0]), 6), round(float(nx[1] - bx[1]), 6)]
    return new, report


def edge_smooth_layer(rings_mm, r_mm=0.05, preserve_corners=True, **kw):
    """整层版：逐环 edge_smooth，聚合成一条可写进 meta 的 report。"""
    out, per = [], []
    for r in rings_mm:
        nr, rep = edge_smooth(r, r_mm=r_mm, preserve_corners=preserve_corners, **kw)
        out.append(nr)
        per.append(rep)
    agg = {"r_mm": float(r_mm), "preserve_corners": bool(preserve_corners),
           "rings": len(per),
           "corners_found": int(sum(p.get("corners_found", 0) for p in per)),
           "corners_pinned": int(sum(p.get("corners_pinned", 0) for p in per)),
           "corners_lost": int(sum(p.get("corners_lost", 0) for p in per)),
           "corners_kept": int(sum(p["corners_kept"] for p in per)),
           "max_dev_mm": round(max([p["max_dev_mm"] for p in per], default=0.0), 6),
           "hausdorff_mm": round(max([p["hausdorff_mm"] for p in per], default=0.0), 6),
           "n_in": int(sum(p["n_in"] for p in per)),
           "n_out": int(sum(p["n_out"] for p in per)),
           "bbox_delta_mm": [round(max([p["bbox_delta_mm"][0] for p in per], default=0.0), 6),
                             round(max([p["bbox_delta_mm"][1] for p in per], default=0.0), 6)],
           "per_ring": per}
    return out, agg


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    img = cv2.imread(a.src)
    if img is None:
        raise SystemExit("读不到图片: %s" % a.src)
    H, W = img.shape[:2]
    lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)

    subj = subject_mask(img)
    ys, xs = np.where(subj == 1)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    scale = a.height / max(x1 - x0 + 1, y1 - y0 + 1)      # mm/px
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    print("主体 %dx%d px，%.4f mm/px，成品约 %.1f x %.1f mm" % (
        x1 - x0 + 1, y1 - y0 + 1, scale, (x1 - x0 + 1) * scale, (y1 - y0 + 1) * scale))

    pal, how = build_palette(img, subj, a.colors)
    print("调色板(%s): %s" % (how, {k: "#%02X%02X%02X" % (v[2], v[1], v[0]) for k, v in pal.items()}))

    anch = anchors(pal)
    anch_lab = np.array([cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2LAB)[0, 0] for _, c in anch], np.float32)
    anch_role = np.array([ROLES.index(r) for r, _ in anch], np.int32)
    flat = lab_img.reshape(-1, 3)
    d = ((flat[:, None, :] - anch_lab[None, :, :]) ** 2).sum(axis=2)
    cls = anch_role[d.argmin(axis=1)].reshape(H, W).astype(np.uint8)
    cls = cv2.medianBlur(cls, 3)
    cls[subj == 0] = 0

    # 碎片清理：物理尺寸阈值 + 并回邻色（不做 MORPH_OPEN，避免截断细线）
    # --speck auto 按细节密度自适应：细节层豁免、大色块层照清噪点
    cls = merge_specks(cls, subj, scale, policy=a.speck)
    masks = {r: ((cls == i) & (subj == 1)).astype(np.uint8) for i, r in enumerate(ROLES)}
    print("四色面积 mm2:", {k: round(float(v.sum()) * scale ** 2, 1) for k, v in masks.items()})
    if HAS_SHAPELY:
        print("矢量圆滑: shapely 亚像素（开）")
    else:
        print("矢量圆滑: shapely 缺失，退回旧像素轮廓（pip install shapely 可开启）")

    od = max(1, int(round(a.margin / scale)))
    ic = max(1, int(round(a.copper_in / scale)))
    board_mask = cv2.dilate(subj, np.ones((od * 2 + 1,) * 2, np.uint8))
    if a.two_blue:
        copper_mask = cv2.erode(subj, np.ones((ic * 2 + 1,) * 2, np.uint8))
        copper_mask[masks["navy"] == 1] = 0        # 深蓝 = 无铜
    else:
        copper_mask = cv2.erode(subj, np.ones((ic * 2 + 1,) * 2, np.uint8))

    kw = dict(scale=scale, up=a.up, cx=cx, cy=cy)
    board_p = polys(board_mask, eps_mm=0.05, round_r=0.03, passes=4, lam=0.3, min_mm2=1.0, **kw)
    copper_p = polys(copper_mask, eps_mm=0.02, round_r=0.02, passes=2, lam=0.25, min_mm2=0.15, **kw)
    gold_p = polys(masks["gold"], eps_mm=0.012, round_r=0.015, passes=1, lam=0.2, min_mm2=0.02, **kw)
    white_p = polys(masks["white"], eps_mm=0.015, round_r=0.015, passes=1, lam=0.2, min_mm2=0.02, **kw)
    # navy（挖铜区）单独导出：白阻焊方案需要把它并入开窗数组做「裸基材米黄」
    navy_p = polys(masks["navy"], eps_mm=0.015, round_r=0.015, passes=1, lam=0.2, min_mm2=0.02, **kw)
    # ---- 工艺下限清理（面积 + 形态双判据；默认 merge，不许静默删）----
    clean_rep, layers = {}, {}
    for nm, ps in (("copper", copper_p), ("gold", gold_p), ("white", white_p), ("navy", navy_p)):
        layers[nm], clean_rep[nm] = clean_by_manufacturability(ps, scale, policy=a.geoclean)
        r = clean_rep[nm]
        print("GEOCLEAN=%s %-6s 环 %d->%d 丢弃 %d件/%.4fmm2 并回 %d件 增宽 %d件"
              "（下限 面积%smm2 / 线宽%smm / 判定 %gpx·mm-1）"
              % (a.geoclean, nm, r["parts_in"], r["parts_out"], r["dropped_rings"],
                 r["dropped_area_mm2"], r["merged_rings"], r["grown"],
                 r["min_area_mm2"], r["min_feature_mm"], r["ppm"]))
    copper_p, gold_p, white_p, navy_p = (layers["copper"], layers["gold"],
                                        layers["white"], layers["navy"])
    clean_meta = {
        "policy": a.geoclean, "min_area_mm2": GEO_MIN_AREA_MM2,
        "min_feature_mm": GEO_MIN_FEATURE_MM, "ppm": clean_rep["copper"]["ppm"],
        "dropped_rings": sum(clean_rep[k]["dropped_rings"] for k in clean_rep),
        "dropped_area_mm2": round(sum(clean_rep[k]["dropped_area_mm2"] for k in clean_rep), 6),
        "dropped_area_count": sum(clean_rep[k]["dropped_area_count"] for k in clean_rep),
        "dropped_shape_count": sum(clean_rep[k]["dropped_shape_count"] for k in clean_rep),
        "grown": sum(clean_rep[k]["grown"] for k in clean_rep),
        "merged_rings": sum(clean_rep[k]["merged_rings"] for k in clean_rep),
        "per_layer": clean_rep,
    }
    # ---- 板框边缘平滑：单次缓冲往返 + 尖角钉住 ----
    board_p, edge_meta = edge_smooth_layer(board_p, r_mm=a.edge_r, preserve_corners=True)
    print("EDGE=r%.3fmm 环 %d 尖角钉住 %d 个 最大偏移 %.4fmm 顶点 %d->%d"
          % (edge_meta["r_mm"], edge_meta["rings"], edge_meta["corners_kept"],
             edge_meta["max_dev_mm"], edge_meta["n_in"], edge_meta["n_out"]))
    if clean_meta["dropped_rings"]:
        print("GEOCLEAN=DROP 合计 n=%d area=%.4fmm2（明细见 polys.json meta.clean）"
              % (clean_meta["dropped_rings"], clean_meta["dropped_area_mm2"]))
    print("多边形数量: 板框 %d / 铜 %d / 金 %d / 白 %d" % (
        len(board_p), len(copper_p), len(gold_p), len(white_p)))

    for name, ps, ref in (("copper", copper_p, int(copper_mask.sum()) * scale ** 2),
                          ("gold", gold_p, masks["gold"].sum() * scale ** 2),
                          ("white", white_p, masks["white"].sum() * scale ** 2)):
        got = sum(shoelace_mm2(p) for p in ps)
        if ref > 1:
            print("  面积对账 %-6s 矢量 %.1f / 掩膜 %.1f mm2 （%.1f%%）" % (name, got, ref, 100 * got / ref))

    json.dump({"board": [p.tolist() for p in board_p], "copper": [p.tolist() for p in copper_p],
               "gold": [p.tolist() for p in gold_p], "white": [p.tolist() for p in white_p],
               "navy": [p.tolist() for p in navy_p],
               "meta": {"src": a.src, "mm_per_px": scale, "height_mm": a.height,
                        "two_blue": a.two_blue, "clean": clean_meta, "edge": edge_meta,
                        "palette": {k: [int(x) for x in v] for k, v in pal.items()}}},
              open(os.path.join(a.out, "polys.json"), "w"), default=float)

    ppm = a.ppm
    allp = np.concatenate(board_p)
    axmin, axmax = allp[:, 0].min() - 1.5, allp[:, 0].max() + 1.5
    aymin, aymax = allp[:, 1].min() - 1.5, allp[:, 1].max() + 1.5
    Wd, Hd = int((axmax - axmin) * ppm), int((aymax - aymin) * ppm)

    def td(ps):
        return [np.array([(int(round((x - axmin) * ppm)), int(round((aymax - y) * ppm))) for x, y in p],
                         np.int32) for p in ps]

    im = np.full((Hd, Wd, 3), 246, np.uint8)
    cv2.fillPoly(im, td(board_p), (82, 47, 28))
    cv2.fillPoly(im, td(copper_p), (150, 92, 46))
    cv2.fillPoly(im, td(white_p), (250, 248, 244))
    cv2.fillPoly(im, td(gold_p), (76, 164, 201))
    cv2.imwrite(os.path.join(a.out, "preview.png"), im)

    ref = cv2.resize(img, (Wd, Hd), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(a.out, "compare.png"),
                np.hstack([ref, np.full((Hd, 8, 3), 255, np.uint8), im]))
    print("已输出 %s 与 %s" % (os.path.join(a.out, "preview.png"), os.path.join(a.out, "compare.png")))


if __name__ == "__main__":
    main()
