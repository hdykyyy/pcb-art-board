# -*- coding: utf-8 -*-
"""线描图（line art）-> PCB 艺术板几何。

和 make_geometry.py 的区别：
  - 线描图的线条是断开的，不能用"最大连通域"取主体，否则丢线
  - 线描图内部是白的，会被误判成白丝印 -> 必须用"闭运算连断口 + 填洞"造实心剪影
  - 语义是反的：黑线 -> 白丝印；白底 -> 阻焊底色；彩色块 -> 露铜沉金

用法：
  python make_lineart.py --src dog.jpg --out out --height 80 --style navy
"""
import argparse
import json
import os
import sys

import cv2
import cjk_io  # noqa: E402,F401  中文路径兼容：为 cv2 装上 imread/imwrite
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import make_geometry as MG

STYLES = {
    # 名字: (预览底色亮档RGB, 预览底色暗档RGB, 金RGB, 丝印RGB)
    # ⚠️ 丝印色跟着阻焊色走：只有白阻焊是特例，丝印必须转黑（嘉立创白油配黑字）；
    # 其余阻焊色（蓝/黑/绿/红）丝印一律白色。别写成"白油丝印看不见"。
    "navy":  ((46, 92, 150), (28, 47, 82), (201, 164, 76), (250, 248, 244)),
    "black": ((70, 70, 74), (32, 32, 35), (201, 164, 76), (250, 248, 244)),
    "white": ((236, 234, 230), (206, 204, 199), (201, 164, 76), (26, 26, 28)),
    "green": ((46, 126, 92), (26, 84, 62), (176, 178, 176), (250, 248, 244)),
}


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", default="out")
    p.add_argument("--height", type=float, default=80.0, help="成品主体高度 mm")
    p.add_argument("--margin", type=float, default=1.0, help="板边余量 mm")
    p.add_argument("--copper-in", type=float, default=0.5, help="铜内缩 mm")
    p.add_argument("--gap", type=int, default=45, help="连接线条断口的闭运算核 px")
    p.add_argument("--style", default="navy", choices=list(STYLES))
    p.add_argument("--up", type=int, default=4)
    p.add_argument("--ppm", type=float, default=12.0)
    p.add_argument("--no-silk-hole", action="store_true", help="丝印不避开金色区")
    return p.parse_args()


def largest(m):
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m
    return (lb == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)


def fill_holes(m):
    inv = (1 - m).astype(np.uint8)
    t = inv.copy()
    ff = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
    cv2.floodFill(t, ff, (0, 0), 2)
    return (m | ((inv == 1) & (t != 2)).astype(np.uint8)).astype(np.uint8)


def main():
    a = args()
    os.makedirs(a.out, exist_ok=True)
    img = cv2.imread(a.src)
    if img is None:
        raise SystemExit("读不到图: %s" % a.src)
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)

    # ⚠️ 阈值必须覆盖"看起来是黑、实测偏灰"的线。原图同一条黑线（比如下嘴唇和
    # 外框）受 JPEG 与抗锯齿影响，灰度能差到 40~50，卡 val<110 会漏掉半条线，
    # 成品就是嘴唇处露底色 + 一圈碎点。放宽到 160、饱和度卡 80，白底(232+)与
    # 粉色(sat≈119)都不受影响。
    ink = ((val < 160) & (sat < 80)).astype(np.uint8)
    colorful = ((sat > 45) & (val > 110)).astype(np.uint8)
    colorful = cv2.morphologyEx(colorful, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # 两条阈值之间必然夹着几像素"谁都不认"的过渡带（黑粉交界处的灰）。这些像素
    # 既不丝印也不露铜，在成品上就是唇边、金心边缘的一圈缺口和碎点。
    # 按到两边的欧氏距离把它们分别归队，交界就严丝合缝。
    noseg = ((ink == 0) & (colorful == 0) & (val <= 205)).astype(np.uint8)
    if noseg.sum():
        d_ink = cv2.distanceTransform((1 - ink).astype(np.uint8), cv2.DIST_L2, 5)
        d_col = cv2.distanceTransform((1 - colorful).astype(np.uint8), cv2.DIST_L2, 5)
        ink = (ink | (noseg & (d_ink <= d_col))).astype(np.uint8)
        colorful = (colorful | (noseg & (d_col < d_ink))).astype(np.uint8)
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        colorful = cv2.morphologyEx(colorful, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    print("墨线 %.2f%%  彩色 %.2f%%" % (100 * ink.mean(), 100 * colorful.mean()))

    # 1) 实心剪影
    # ⚠️ 顺序关键：必须是 dilate -> fill_holes -> erode，不能用 close -> fill_holes。
    # close 内部就是 dilate+erode，桥接完立刻收回，断口重新打开，填洞时内部仍通外部，
    # 结果是一块"线条形状的镂空板"（每条线自己成板），不是饱满剪影。
    # 先膨胀把断口封死并保持封住的状态去填洞，内部才会被真正填实，再腐蚀回原尺寸。
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (a.gap * 2 + 1, a.gap * 2 + 1))
    sealed = cv2.dilate((ink | colorful), k)
    filled = fill_holes(sealed)
    sil = cv2.erode(filled, k)
    sil = largest(sil) if sil.sum() else sil
    cov = float(((ink | colorful) & sil).sum()) / max(1, int((ink | colorful).sum()))
    fillness = float(sil.sum()) / max(1, int(filled.sum()))
    print("剪影覆盖率 %.1f%%  实心度 %.1f%%" % (100 * cov, 100 * fillness))
    if cov < 0.97:
        print("  ⚠️ 有条线没进剪影，加大 --gap")
    if fillness < 0.5:
        print("  ⚠️ 剪影是镂空的（线条各成一块），--gap 不够，断口没封住")
    cv2.imwrite(os.path.join(a.out, "silhouette.png"), sil * 255)

    ys, xs = np.where(sil == 1)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    scale = a.height / max(x1 - x0 + 1, y1 - y0 + 1)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    print("剪影 %dx%d px，%.4f mm/px，成品约 %.1f x %.1f mm" % (
        x1 - x0 + 1, y1 - y0 + 1, scale, (x1 - x0 + 1) * scale, (y1 - y0 + 1) * scale))

    # 2) 三层掩膜
    # 铁律：彩色块（金）要**让出墨线**，不要"吞掉墨线"。
    # 吞墨线看着干净，实际会把紧挨着的鼻子/嘴唇一起吞成金色，剩余墨线又被剔除出
    # 一堆碎点，成品在舌头边缘就是一圈毛刺。让位才是对的：金块缩到线内缘，
    # 墨线完整保留成白丝印，两者天然不重叠，也就没有"丝印压开窗"的矛盾。
    ink_solid = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n_i, lb_i, st_i, _ = cv2.connectedComponentsWithStats(ink_solid, 8)
    keep = np.zeros_like(ink_solid)
    for i in range(1, n_i):
        if st_i[i, cv2.CC_STAT_AREA] >= 40:      # 抗锯齿碎点直接丢掉
            keep[lb_i == i] = 1
    ink_solid = keep

    # 彩色也先收紧：用高饱和"强芯"当种子，只保留与强芯连通的部分，
    # 把黑粉之间的暖色抗锯齿带挡在金块之外。
    core = ((sat > 85) & (val > 120)).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    grow = (colorful & cv2.dilate(core, np.ones((9, 9), np.uint8))).astype(np.uint8)
    colorful = cv2.bitwise_or(grow, core)

    n_c, lb_c, st_c, _ = cv2.connectedComponentsWithStats(colorful, 8)
    gold_mask = np.zeros_like(colorful)
    for i in range(1, n_c):
        area = int(st_c[i, cv2.CC_STAT_AREA])
        if area < 800:
            continue
        m = (lb_c == i).astype(np.uint8)
        if area >= 20000:
            # 大块（爱心）：轮廓要靠它，只能温和处理。
            # 高光孔常常开口朝外（与描边外缘连通），fill_holes 填不到，
            # 先 close 把口封住再填，最后开运算削掉封口留下的毛刺。
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
            m = fill_holes(m)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        else:
            # 小块（舌头、小色点）：形状本来就简单，墨线内缘的 JPEG 阶梯会被
            # 原样带进金块，成品就是一圈锯齿毛刺。小块统一做强平滑，
            # 反正它没有需要保住的小细节。
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            m = fill_holes(m)
        gold_mask |= m
    # 金块主动让出墨线：只让 3px（≈0.25mm）。给多了会在细线两侧同时削掉，
    # 金块与丝印之间留下一圈空隙，看起来就是唇边的深色碎点。
    # ⚠️ 但"让出来的那一圈"必须交给丝印接手（见下面 silk_gain），否则让位后
    # 这圈既不是金也不是丝印，只能露出阻焊色 —— 成品就是金块外描了一道深蓝边。
    gold_pre = gold_mask.copy()
    gold_cut = cv2.dilate(ink_solid, np.ones((5, 5), np.uint8))   # 让 2px
    gold_mask = cv2.bitwise_and(gold_mask, 1 - gold_cut)
    gold_mask = cv2.morphologyEx(gold_mask, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    gold_mask = cv2.morphologyEx(gold_mask, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    # 让位 + 平滑削掉的部分先留着，稍后由"窄缝归队"统一处理，避免直接成孤立白斑

    print("金块 %d 个" % max(0, cv2.connectedComponents(gold_mask, 8)[0] - 1))

    # 金块若被让位削得太碎，剪影仍要把它包住（不能出现板外一块金）
    sil = fill_holes(cv2.bitwise_or(sil, gold_mask))

    # 2b) 让位缝归队：只处理「原本属于金块、被让位削掉、且紧贴墨线」的那一圈。
    # ⚠️ 绝不能用"到墨线和到金块都近"这种距离判据去圈缝。口腔白只有 20px 宽，它两侧
    # 一边是下颌墨线、一边是舌块，边缘 3.5px 内的像素同时满足两个距离条件，于是整块
    # 口腔被补成丝印，舌头变成白底上浮着一块金、上下唇连成一片 —— 这就是"下嘴唇残缺"。
    # 用 gold_pre & ~gold_mask 能精确锁定那一圈，且天然不会碰到口腔/耳内这类合法留白。
    seam = cv2.bitwise_and(gold_pre, 1 - gold_mask)
    seam = cv2.bitwise_and(seam, cv2.dilate(ink_solid, np.ones((7, 7), np.uint8)))
    if seam.sum():
        ink_solid = cv2.bitwise_or(ink_solid, seam).astype(np.uint8)
    print("让位缝归队: %d px 交给丝印" % int(seam.sum()))

    # 2c) 归队之后缝里可能还剩几个像素的"铜屑"，成品上就是舌头/金块边上一排虚线毛刺。
    # 按**连通块面积**清：小块（<40px）并入离得近的一方；大面积空腔（如口腔、耳内白）
    # 是设计要求的留白，必须原样保留成铜面，所以不能用"填洞/闭运算"一刀切。
    dust = ((sil == 1) & (ink_solid == 0) & (gold_mask == 0)).astype(np.uint8)
    n_d, lb_d, st_d, _ = cv2.connectedComponentsWithStats(dust, 8)
    if n_d > 1:
        d_i2 = cv2.distanceTransform((1 - ink_solid).astype(np.uint8), cv2.DIST_L2, 5)
        d_g2 = cv2.distanceTransform((1 - gold_mask).astype(np.uint8), cv2.DIST_L2, 5)
        killed = 0
        for i in range(1, n_d):
            area = int(st_d[i, cv2.CC_STAT_AREA])
            if area >= 40:
                continue
            m = (lb_d == i)
            mi, mg = float(d_i2[m].min()), float(d_g2[m].min())
            if mi <= mg:
                ink_solid[m] = 1
            else:
                gold_mask[m] = 1
            killed += area
        if killed:
            print("铜屑清理: 并入邻近层 %d px" % killed)

    od = max(1, int(round(a.margin / scale)))
    ic = max(1, int(round(a.copper_in / scale)))
    board_mask = cv2.dilate(sil, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (od * 2 + 1,) * 2))
    copper_mask = cv2.erode(sil, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ic * 2 + 1,) * 2))

    # 3) 丝印 = 连成线之后的墨线（金块已让过位，窄缝已归队，几乎不用再剔）
    silk_mask = ink_solid & sil
    # 落在金块内部的黑线（如爱心右耳的那道内轮廓）要删掉，否则金心上会挂一道白弧。
    # 只删"内部"，不删边缘：贴着金块外侧的手臂线必须留着。
    n_g, lb_g, st_g, _ = cv2.connectedComponentsWithStats(gold_mask, 8)
    big_gold = np.zeros_like(gold_mask)
    for i in range(1, n_g):
        if st_g[i, cv2.CC_STAT_AREA] >= 20000:
            big_gold |= (lb_g == i).astype(np.uint8)
    if not a.no_silk_hole:
        # 只让出真实重叠的像素，不做 dilate 剔除：一扩张就在唇边/金心边上
        # 掏出一堆碎洞，看起来就是毛刺。
        silk_mask = (silk_mask & (1 - gold_mask)).astype(np.uint8)

    # 3) 矢量化
    kw = dict(scale=scale, up=a.up, cx=cx, cy=cy)
    board_p = MG.polys(board_mask, eps_mm=0.05, passes=4, lam=0.3, min_mm2=1.0, **kw)
    copper_p = MG.polys(copper_mask, eps_mm=0.02, passes=2, lam=0.25, min_mm2=0.3, **kw)
    gold_p = MG.polys(gold_mask, eps_mm=0.012, passes=1, lam=0.2, min_mm2=0.02, **kw)
    silk_p = MG.polys(silk_mask, eps_mm=0.012, passes=1, lam=0.2, min_mm2=0.02, **kw)
    print("多边形数量: 板框 %d / 铜 %d / 金 %d / 丝印 %d" % (
        len(board_p), len(copper_p), len(gold_p), len(silk_p)))

    for name, ps, ref in (("copper", copper_p, copper_mask.sum() * scale ** 2),
                          ("gold", gold_p, gold_mask.sum() * scale ** 2),
                          ("silk", silk_p, silk_mask.sum() * scale ** 2)):
        got = sum(MG.shoelace_mm2(p) for p in ps)
        if ref > 1:
            print("  面积对账 %-6s 矢量 %.1f / 掩膜 %.1f mm2 （%.1f%%）" % (name, got, ref, 100 * got / ref))

    json.dump({"board": [p.tolist() for p in board_p], "copper": [p.tolist() for p in copper_p],
               "gold": [p.tolist() for p in gold_p], "white": [p.tolist() for p in silk_p],
               "meta": {"src": a.src, "mm_per_px": scale, "height_mm": a.height,
                        "style": a.style, "mode": "lineart"}},
              open(os.path.join(a.out, "polys.json"), "w"), default=float)

    # 4) 成品色预览
    ppm = a.ppm
    allp = np.concatenate(board_p)
    axmin, axmax = allp[:, 0].min() - 1.5, allp[:, 0].max() + 1.5
    aymin, aymax = allp[:, 1].min() - 1.5, allp[:, 1].max() + 1.5
    Wd, Hd = int((axmax - axmin) * ppm), int((aymax - aymin) * ppm)

    def td(ps):
        return [np.array([(int(round((x - axmin) * ppm)), int(round((aymax - y) * ppm))) for x, y in p],
                         np.int32) for p in ps]

    bright, dark, gold_c, white_c = STYLES[a.style]
    bgr = lambda c: (c[2], c[1], c[0])
    im = np.full((Hd, Wd, 3), 246, np.uint8)
    cv2.fillPoly(im, td(board_p), bgr(dark))          # 板边露基材
    cv2.fillPoly(im, td(copper_p), bgr(bright))       # 阻焊亮档
    cv2.fillPoly(im, td(gold_p), bgr(gold_c))         # 沉金
    cv2.fillPoly(im, td(silk_p), bgr(white_c))        # 白丝印
    cv2.imwrite(os.path.join(a.out, "preview.png"), im)

    # 4b) 配色简化稿：只用"工艺示意色"平涂，让用户先确认图形被压成哪几块
    #     底=浅灰（阻焊盖住的板面）、金块=青、墨线=深灰（对应白丝印）
    f_im = np.full((Hd, Wd, 3), 250, np.uint8)
    cv2.fillPoly(f_im, td(board_p), (206, 206, 206))
    cv2.fillPoly(f_im, td(copper_p), (243, 243, 243))
    cv2.fillPoly(f_im, td(gold_p), (150, 170, 60))    # 青(BGR)
    cv2.fillPoly(f_im, td(silk_p), (40, 40, 40))      # 深灰
    cv2.imwrite(os.path.join(a.out, "flat.png"), f_im)
    # 调试用：各层掩膜单独存一张，孔洞问题一眼能看出来（掩膜对而预览错 = 绕向/渲染问题）
    for nm, m in (("board", board_mask), ("copper", copper_mask), ("gold", gold_mask),
                  ("silk", silk_mask), ("ink", ink_solid)):
        cv2.imwrite(os.path.join(a.out, "mask_%s.png" % nm), m * 255)

    ref = cv2.resize(img, (Wd, Hd), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(a.out, "compare.png"),
                np.hstack([ref, np.full((Hd, 8, 3), 255, np.uint8), im]))
    print("已输出 %s 与 %s" % (os.path.join(a.out, "preview.png"), os.path.join(a.out, "compare.png")))


if __name__ == "__main__":
    main()
