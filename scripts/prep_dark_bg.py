# -*- coding: utf-8 -*-
r"""深色/全出血底插画 → 白底 4 色平涂图（喂 make_geometry.py / exact 之前的那一步）。

为什么需要它（2026-12-11 舞狮鲸娘板实测）
=========================================
`make_geometry.py::subject_mask()` 只认「近白背景」（min(R,G,B) > 232）。
深蓝全出血底这张图纯白只有 **0.40%**，直接跑会把整幅图判成主体，
板框退化成矩形。

「dev > 阈值 取最大连通域」也不行：角色的深蓝狮头/裙身与深蓝背景**同色**，
dev 判据看不见它，最大连通域只抓到最亮的一条绒毛（实测 bbox 672×214）。

本脚本的做法
============
1. 外侧环带（`--ring` 起、宽 `--ring-w`、四角 `--corner` 方块排除）拟合
   每通道 2 次曲面 → `dev = |像素 − 背景曲面|`（深蓝底带渐晕，单色减不掉）。
2. **`dev < 阈值` = 接近背景色 = 可流通区**，从 (0,0) floodFill。奶油/浅色
   描边 dev 很高，把背景挡在外面；被描边围住的深色身体灌不进来，自动成为
   主体（实测主体 48.37%，bbox 754×967，与逐像素核对一致）。
3. 主体内 LAB 最近邻压 4 色 → 单热 5×5 均值多数表决 → 去碎点。
4. 主体外写纯白 `#FFFFFF`（不属于板）；主体内 4 个角色色**逐字节精确**写回
   —— 下游 `exact.py` 按容差 8 精确匹配，改一个字节就会静默归错层。

角色语义（与 `make_geometry.py` 的 ROLES 一致，按**物理**，不按名字猜）
=====================================================================
    gold   露铜沉金（阻焊开窗、下面必须有铜）
    lblue  阻焊色·亮档（有铜 + 盖阻焊 → 亮）
    navy   阻焊色·暗档（无铜 + 盖阻焊 → 暗，铜层要挖掉）
    white  丝印白（唯一能画白色的层）
⚠ 源图的**浅色**要进 lblue（有铜才亮）、**深色**走 navy（无铜档）；
按「名字像什么」想当然地映射会让整张图明暗颠倒（踩过）。方向对了之后，
铜层 = 沉金 ∪ 亮档 = `gold ∪ lblue`，不是 `navy`。

用法
====
    & C:\\Users\\UserX\\.dsh\\venvs\\pcb-art-board\\Scripts\\python.exe `
        scripts/prep_dark_bg.py --src 图.jpg --out flat.png `
        --colors "gold:#F2E7D2,navy:#213456,lblue:#7188AC,white:#FAF5F5"

退出码：0 正常；1 主体/唯一色数不对（下游会漏层）；2 参数错。
"""
import argparse
import os
import re
import sys

import cv2
import numpy as np

# 中文路径兼容（本机工作路径全含中文，cv2.imread 走窄字符读不到）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cjk_io  # noqa: E402,F401  —— 为 cv2 装上中文路径支持

ROLES = ("gold", "navy", "lblue", "white")
DEFAULT_COLORS = "gold:#F2E7D2,navy:#213456,lblue:#7188AC,white:#FAF5F5"
BG_BGR = (255, 255, 255)          # 主体外纯白：subject_mask 只认这个


def parse_colors(spec):
    """`gold:#F2E7D2,navy:#213456,...` → {role: (B,G,R)}。四色缺一不可。"""
    pal = {}
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError("--colors 项缺少 ':'：%r（应为 role:#RRGGBB）" % tok)
        key, val = tok.split(":", 1)
        key = key.strip().lower()
        val = val.strip()
        if key not in ROLES:
            raise ValueError("未知角色 %r（只能是 %s）" % (key, "/".join(ROLES)))
        if not re.fullmatch(r"#?[0-9A-Fa-f]{6}", val):
            raise ValueError("颜色格式不对：%r（应为 #RRGGBB）" % val)
        h = val.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        if (r, g, b) == (255, 255, 255):
            raise ValueError("角色 %s 用了纯白 #FFFFFF，会和背景撞色" % key)
        pal[key] = (b, g, r)
    missing = [r for r in ROLES if r not in pal]
    if missing:
        raise ValueError("--colors 缺角色：%s（四色必须全给）" % "/".join(missing))
    return pal


def fit_bg(img, ring, ring_w, corner):
    """用外侧环带拟合每通道 2 次曲面，返回 (H,W,3) float32 背景模型。

    ⚠ 坐标必须先归一化到 [-1,1]：像素坐标平方项到 1e6 量级，6 参数二次曲面
    在原始尺度上严重病态（实测 dev>45 覆盖 98.89%，退化成整幅主体）。
    """
    H, W = img.shape[:2]
    ys, xs = np.mgrid[0:H, 0:W]
    u = (xs.astype(np.float64) - W / 2.0) / (W / 2.0)
    v = (ys.astype(np.float64) - H / 2.0) / (H / 2.0)
    edge = ((xs >= ring) & (xs < W - ring) & (ys >= ring) & (ys < H - ring)
            & ((xs < ring + ring_w) | (xs >= W - ring - ring_w)
               | (ys < ring + ring_w) | (ys >= H - ring - ring_w)))
    # 角块 = 两个方向的并集再**取交集**（四个正方形），不是整条边带；
    # 写成整条边带会把环带样本全排除（实测 sel=0）。
    corner_m = (((xs < corner) | (xs >= W - corner))
                & ((ys < corner) | (ys >= H - corner)))
    sel = edge & ~corner_m
    if int(sel.sum()) < 1000:
        raise SystemExit("背景环带样本太少（%d px），调小 --ring/--ring-w/--corner"
                         % int(sel.sum()))

    def basis(uu, vv):
        return np.stack([np.ones_like(uu), uu, vv, uu * uu, uu * vv, vv * vv], axis=-1)

    A = basis(u[sel], v[sel]).reshape(-1, 6)
    Aall = basis(u, v).reshape(-1, 6)
    bg = np.zeros((H, W, 3), np.float32)
    for c in range(3):
        z = img[..., c][sel].astype(np.float64)
        coef, *_ = np.linalg.lstsq(A, z, rcond=None)
        bg[..., c] = (Aall @ coef).reshape(H, W).astype(np.float32)
    return bg, int(sel.sum())


def subject_mask(dev, dev_th):
    """主体 = 从图像四边**灌不进来**的区域。

    「接近背景色」（dev < th）当可流通区，从 (0,0) floodFill；奶油/浅色描边
    dev 很高，把背景挡在外面，被描边围住的深色身体因此不会被灌到。
    随后只留最大连通域（纸纹划痕会留孤立小岛）并填洞（单件板）。
    """
    bg_like = (dev < dev_th).astype(np.uint8)      # 1 = 接近背景色，可流通
    H, W = bg_like.shape
    pad = cv2.copyMakeBorder(bg_like, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    ff = pad.copy()
    m = np.zeros((H + 4, W + 4), np.uint8)
    cv2.floodFill(ff, m, (0, 0), 2)
    filled = (ff[1:-1, 1:-1] == 2)
    subj = (~filled).astype(np.uint8)
    print("  灌底后主体 %.2f%%（背景 %.2f%%）" % (subj.mean() * 100, filled.mean() * 100))

    n, lb, st, _ = cv2.connectedComponentsWithStats(subj, 8)
    if n <= 1:
        raise SystemExit("没找到主体：把 --dev-th 调高，或确认背景不是深色")
    big = (lb == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    ff2 = big.copy()
    hh, ww = ff2.shape
    m2 = np.zeros((hh + 2, ww + 2), np.uint8)
    cv2.floodFill(ff2, m2, (0, 0), 1)
    holes = (ff2 == 0).astype(np.uint8)
    filled_m = (big | holes).astype(np.uint8)
    print("  主体：最大连通域 %.2f%% → 填洞 %.2f%%（补回 %.2f%%）"
          % (big.mean() * 100, filled_m.mean() * 100,
             (filled_m.mean() - big.mean()) * 100))
    return filled_m


def classify(img, pal):
    """LAB 最近邻 → 单热 5×5 均值 → argmax（多数表决，压边界散点）。

    5×5 中值必须放在量化**之前**：源图绒毛上有半调网点，不先去点，量化后
    每色会碎成三四百块（实测 gold 398 / white 381 个多边形，white 只剩 78 mm²）。
    中值保边去点，是这一步的正确工具。
    """
    src = cv2.medianBlur(img, 5)
    lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    anch = np.array([cv2.cvtColor(np.uint8([[pal[r]]]), cv2.COLOR_BGR2LAB)[0, 0]
                     for r in ROLES], np.float32)
    d = ((lab[:, :, None, :] - anch[None, None, :, :]) ** 2).sum(-1)
    lab_idx = d.argmin(axis=2).astype(np.uint8)
    onehot = np.zeros((img.shape[0], img.shape[1], len(ROLES)), np.float32)
    for i in range(len(ROLES)):
        onehot[..., i] = (lab_idx == i).astype(np.float32)
    onehot = cv2.blur(onehot, (5, 5))
    return onehot.argmax(axis=2).astype(np.uint8)


def despeckle(idx, subj, min_px):
    """逐色删 < min_px 的小连通块，并回 5×5 邻域里出现最多的角色（不留洞）。"""
    removed = 0
    for r in range(len(ROLES)):
        m = ((idx == r) & (subj == 1)).astype(np.uint8)
        n, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
        for k in range(1, n):
            a = int(st[k, cv2.CC_STAT_AREA])
            if a >= min_px:
                continue
            y0, y1 = st[k, cv2.CC_STAT_TOP], st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT]
            x0, x1 = st[k, cv2.CC_STAT_LEFT], st[k, cv2.CC_STAT_LEFT] + st[k, cv2.CC_STAT_WIDTH]
            y0, x0 = max(0, y0 - 2), max(0, x0 - 2)
            y1, x1 = min(idx.shape[0], y1 + 2), min(idx.shape[1], x1 + 2)
            ring = idx[y0:y1, x0:x1][lb[y0:y1, x0:x1] != k]
            ring = ring[ring != r]
            if ring.size:
                idx[lb == k] = np.bincount(ring).argmax()
                removed += 1
    return removed


def hexs(bgr):
    return "#%02X%02X%02X" % (bgr[2], bgr[1], bgr[0])


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="深色/全出血底插画 → 白底 4 色平涂图（给 make_geometry.py 用）")
    ap.add_argument("--src", required=True, help="源图（深色/全出血底）")
    ap.add_argument("--out", required=True, help="输出 PNG（主体外纯白）")
    ap.add_argument("--colors", default=DEFAULT_COLORS,
                    help='四角色色，缺一不可，默认 "%s"' % DEFAULT_COLORS)
    ap.add_argument("--dev-th", type=float, default=45.0,
                    help="与背景曲面的偏差阈值；dev<此值算「接近背景色」可流通（默认 45）")
    ap.add_argument("--ring", type=int, default=8,
                    help="背景环带内边界，离图像边多少 px 起（默认 8，避开抗锯齿首行）")
    ap.add_argument("--ring-w", type=int, default=60,
                    help="背景环带宽度 px（默认 60）")
    ap.add_argument("--corner", type=int, default=90,
                    help="四角排除方块边长 px（默认 90，躲开纸角块/水印）")
    ap.add_argument("--pad", type=int, default=8,
                    help="bbox 外扩 px，仅用于打印读数与裁切提示（默认 8）")
    ap.add_argument("--despeckle", type=int, default=12,
                    help="小于这个像素数的同色小块并回邻色（默认 12）")
    ap.add_argument("--crop", action="store_true",
                    help="按 主体 bbox+pad 裁切输出（默认输出整幅，主体外仍为纯白）")
    a = ap.parse_args(argv)

    try:
        pal = parse_colors(a.colors)
    except ValueError as e:
        print("参数错误：%s" % e, file=sys.stderr)
        return 2
    if a.despeckle < 0 or a.dev_th <= 0 or a.ring < 0 or a.ring_w <= 0 or a.corner < 0:
        print("参数错误：--dev-th 必须 >0，--ring/--corner/--despeckle 不能为负，"
              "--ring-w 必须 >0", file=sys.stderr)
        return 2

    img = cv2.imread(a.src, cv2.IMREAD_COLOR)
    if img is None:
        print("读不到源图：%s" % a.src, file=sys.stderr)
        return 2
    H, W = img.shape[:2]
    print("源图 %dx%d  %s" % (W, H, a.src))
    print("调色板: %s" % {r: hexs(pal[r]) for r in ROLES})

    bg, n_sel = fit_bg(img, a.ring, a.ring_w, a.corner)
    dev = np.abs(img.astype(np.float32) - bg).max(axis=2)
    print("  背景曲面：环带样本 %d px  dev<%.0f 覆盖 %.2f%%（归一化坐标 [-1,1] 拟合）"
          % (n_sel, a.dev_th, float((dev < a.dev_th).mean()) * 100))
    if float((dev < a.dev_th).mean()) > 0.95:
        print("  ⚠ dev<%.0f 覆盖超过 95%%，背景模型可能病态（检查 --ring/--corner）"
              % a.dev_th)

    subj = subject_mask(dev, a.dev_th)
    ys, xs = np.where(subj == 1)
    x0, y0 = max(0, int(xs.min()) - a.pad), max(0, int(ys.min()) - a.pad)
    x1, y1 = min(W, int(xs.max()) + 1 + a.pad), min(H, int(ys.max()) + 1 + a.pad)
    print("  主体 %.2f%%（%d px）  bbox(%d,%d,%d,%d) = %dx%d px"
          % (subj.mean() * 100, int(subj.sum()), x0, y0, x1, y1, x1 - x0, y1 - y0))
    if a.crop:
        img = img[y0:y1, x0:x1]
        subj = subj[y0:y1, x0:x1]
        print("  裁切输出 %dx%d（bbox + %dpx）" % (x1 - x0, y1 - y0, a.pad))

    idx = classify(img, pal)
    n_rm = despeckle(idx, subj, a.despeckle)
    print("  去碎点：并回 %d 个 < %d px 的小块" % (n_rm, a.despeckle))

    out = np.empty_like(img)
    out[:] = BG_BGR
    counts = {}
    for i, r in enumerate(ROLES):
        m = (idx == i) & (subj == 1)
        out[m] = pal[r]
        counts[r] = int(m.sum())
    s = max(1, int(subj.sum()))
    npx = out.shape[0] * out.shape[1]
    covered = sum(counts.values())
    print("  主体内覆盖 %d/%d = %.2f%%" % (covered, s, 100.0 * covered / s))
    for r in ROLES:
        print("    %-6s %8d px  %6.2f%%（占全图） %6.2f%%（占主体）  %s"
              % (r, counts[r], 100.0 * counts[r] / npx,
                 100.0 * counts[r] / s, hexs(pal[r])))
    empty = [r for r in ROLES if counts[r] == 0]
    if empty:
        print("  ⚠ 这些角色一个像素都没分到：%s（检查 --colors / 源图是否真有该色）"
              % "/".join(empty))

    d = os.path.dirname(os.path.abspath(a.out))
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
    if not cjk_io.imwrite(a.out, out):
        print("写不出输出：%s" % a.out, file=sys.stderr)
        return 2

    uq = np.unique(out.reshape(-1, 3), axis=0)
    print("  写出 %s  尺寸 %dx%d  唯一色 %d 个" % (a.out, out.shape[1], out.shape[0], len(uq)))
    for c in uq:
        print("    #%02X%02X%02X  %d px"
              % (int(c[2]), int(c[1]), int(c[0]),
                 int((out == c).all(axis=2).sum())))
    if len(uq) != 5:
        print("唯一色不是 5 个（%d）：exact.py 的容差 8 精确匹配会漏层" % len(uq),
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
