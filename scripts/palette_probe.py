#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""量源图的真实主色，给 make_geometry.py 手填 --colors 用。

用法：
  python palette_probe.py --src 你的图.png
  python palette_probe.py --src 你的图.png --k 16 --top 10

为什么要先跑它：make_geometry.py 不带 --colors 时是自动猜主色，只适合标准四色图。
深蓝/浅蓝占比接近时容易猜反，出图会整片串色。先量一遍，再手填，最稳。
"""
import argparse

import cv2
import cjk_io  # noqa: E402,F401  中文路径兼容：为 cv2 装上 imread/imwrite
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="四色平涂源图")
    p.add_argument("--k", type=int, default=12, help="聚类数，默认 12")
    p.add_argument("--top", type=int, default=8, help="打印前 N 个主色，默认 8")
    p.add_argument("--merge", type=float, default=18.0,
                   help="色距小于这个值就并成一簇（0~255 RGB 欧氏距离），默认 18")
    a = p.parse_args()

    img = cv2.imread(a.src, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit("读不到图片: %s" % a.src)

    # 透明底先合成到白底，和 make_geometry.py 的 subject_mask 假定一致
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[..., 3:4].astype(np.float32) / 255.0
        img = (img[..., :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)).astype(np.uint8)
    elif img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    h, w = img.shape[:2]
    print("尺寸 %d x %d px" % (w, h))

    px = img.reshape(-1, 3)
    keep = px.min(axis=1) < 245          # 去掉纯白背景，否则结果全被白色拉偏
    sel = px[keep]
    if len(sel) < 200:
        print("⚠️ 非白像素太少（%d），改为全图统计" % len(sel))
        sel = px

    sel = sel.astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
    _, lab, cen = cv2.kmeans(sel, a.k, None, crit, 6, cv2.KMEANS_PP_CENTERS)
    cnt = np.bincount(lab.ravel(), minlength=a.k)

    # 源图色数少于 k 时，k-means 会给出多个几乎相同的簇（打印成一堆 0.00% 的重复行）。
    # 这里按色距合并：距离 < threshold 的簇并成一个，计数相加。
    groups = []
    for i in range(a.k):
        if cnt[i] == 0:
            continue
        c = np.array(cen[i], np.float64)
        merged = False
        for g in groups:
            if np.linalg.norm(g["c"] - c) < a.merge:
                w0, w1 = g["n"], int(cnt[i])
                g["c"] = (g["c"] * w0 + c * w1) / max(w0 + w1, 1)
                g["n"] = w0 + w1
                merged = True
                break
        if not merged:
            groups.append({"id": i, "c": c, "n": int(cnt[i])})

    total = sum(g["n"] for g in groups) or 1
    print("\n%-3s %-9s %-8s %-18s %s" % ("#", "hex", "占比", "rgb", "bgr"))
    for g in sorted(groups, key=lambda x: -x["n"])[: a.top]:
        b, g_, r = int(g["c"][0]), int(g["c"][1]), int(g["c"][2])   # cen 是 BGR
        print("%-3d #%02X%02X%02X  %6.2f%%  rgb(%3d,%3d,%3d)   (%3d,%3d,%3d)"
              % (g["id"], r, g_, b, 100.0 * g["n"] / total, r, g_, b, b, g_, r))
    print("\n共 %d 个有效主色簇（已合并近似色）" % len(groups))

    print("\n填进 make_geometry.py：")
    print('  --colors "gold:#XXXXXX,navy:#XXXXXX,lblue:#XXXXXX,white:#FFFFFF"')
    print("角色判断：最亮→white，最暗→navy，偏黄棕→gold，剩下的蓝→lblue")
    print("四个角色缺一个都会报错；白一定要写 #FFFFFF（丝印色固定）。")


if __name__ == "__main__":
    main()
