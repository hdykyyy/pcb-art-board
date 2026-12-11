# -*- coding: utf-8 -*-
"""preview.py —— 把一张线稿/贴纸类图按"嘉立创真能做到的颜色"渲染成预览图。

用法：
  python preview.py --src 图.png --out 目录 --mode schemes
  python preview.py --src 图.png --out 目录 --mode sizes --sizes 60,75,90
  python preview.py --src 图.png --out 目录 --mode all

自动分四类像素：墨线(深) / 米黄块 / 彩色点(蓝或其它高饱和) / 纸白。
输出：
  schemes.png  多套配色并排（原图 + 5 套）
  sizes.png    多档尺寸，同一比例尺 + 毫米标尺
只画预览，不写 EDA。
"""
import argparse, os
import numpy as np, cv2
import cjk_io  # noqa: E402,F401  中文路径兼容：为 cv2 装上 imread/imwrite
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/PingFang.ttc",
]

SCHEMES = {
    # key: 名称, 说明, 阻焊暗档/亮档, 丝印, 金属, 米黄, 彩点
    "white": dict(name="白阻焊 + 黑丝印",
                  sub="白=白油  线=黑丝印  米黄块=沉金  彩点=黑丝印",
                  base=(238, 236, 232), bright=(244, 242, 238), silk=(26, 26, 28),
                  gold=(214, 176, 104), cream=(200, 186, 150), tear=(14, 14, 16),
                  face_is_silk=False,
                  note="最像原图的白纸黑线"),
    "black": dict(name="哑黑阻焊 + 白丝印",
                  sub="白=白丝印  线=黑板露底  米黄块=沉金  彩点=黑",
                  base=(38, 38, 41), bright=(52, 52, 56), silk=(246, 244, 240),
                  gold=(214, 176, 104), cream=(200, 186, 150), tear=(22, 22, 24),
                  face_is_silk=True, note="反差最强，白色全靠丝印印出来"),
    "navy": dict(name="哑蓝阻焊 + 白丝印",
                 sub="白=白丝印  线=深蓝板露底  米黄块=沉金  彩点=深蓝",
                 base=(28, 44, 74), bright=(42, 62, 100), silk=(246, 244, 240),
                 gold=(214, 176, 104), cream=(200, 186, 150), tear=(16, 28, 50),
                 face_is_silk=True, note="冷调，明暗差偏小"),
    "green": dict(name="绿板 + 喷锡 + 白丝印",
                  sub="白=白丝印  线=墨绿板露底  米黄块=喷锡  彩点=墨绿",
                  base=(24, 66, 50), bright=(36, 88, 66), silk=(246, 244, 240),
                  gold=(186, 189, 186), cream=(200, 186, 150), tear=(14, 46, 36),
                  face_is_silk=True, note="最便宜，金色变银灰"),
    "bareblue": dict(name="蓝油 + 裸基材 + 沉金边 + 白丝印",
                     sub="彩点=蓝油  米黄块=裸基材  线=沉金  白=白丝印",
                     base=(44, 74, 120), bright=(50, 82, 132), silk=(246, 244, 240),
                     gold=(214, 176, 104), cream=(200, 186, 150), tear=(50, 82, 132),
                     face_is_silk=True, bare=True,
                     note="四色全用上，最贴原图；丝印与开窗间必须留 0.2mm 蓝缝"),
}


def font(size):
    for f in FONT_CANDIDATES:
        if os.path.exists(f):
            try:
                return ImageFont.truetype(f, size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_masks(path):
    im = cv2.imread(path)
    if im is None:
        raise SystemExit("读不到图：%s" % path)
    h, w = im.shape[:2]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    v, s, hu = hsv[:, :, 2].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 0].astype(int)

    ink = (v < 150)
    color = (s >= 110) & (v >= 100) & (~ink)
    sand = (s >= 35) & (s <= 140) & (v >= 160) & (~ink) & (~color)
    white = (~ink) & (~sand) & (~color)

    ff = white.astype(np.uint8).copy()
    mm = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, mm, (0, 0), 128)
    bg = (ff == 128)

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sx = cv2.dilate(sand.astype(np.uint8), k5) > 0
    cx = cv2.dilate(color.astype(np.uint8), k5) > 0
    face = white & ~bg & ~sx & ~cx
    sand = (sand | (white & ~bg & sx)) & ~color
    color = color | (white & ~bg & cx)
    face = face & ~sand & ~color

    content = ink | sand | color
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    d = cv2.dilate(content.astype(np.uint8) * 255, k)
    f2 = d.copy(); m2 = np.zeros((h + 2, w + 2), np.uint8); cv2.floodFill(f2, m2, (0, 0), 128)
    sil = cv2.erode((((d > 0) | (f2 != 128)).astype(np.uint8)) * 255, k) > 0
    cover = (content & sil).sum() / max(1, content.sum()) * 100
    hull = cv2.convexHull(cv2.findContours((sil * 255).astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)[0][0])
    solidity = cv2.contourArea(cv2.findContours((sil * 255).astype(np.uint8), cv2.RETR_EXTERNAL,
                                                cv2.CHAIN_APPROX_SIMPLE)[0][0]) / max(1e-6, cv2.contourArea(hull))
    print("分色：墨线 %.2f%%  米黄 %.2f%%  彩点 %.2f%%  纸白 %.2f%%  剪影覆盖率 %.1f%%  实心度 %.2f"
          % (ink.mean() * 100, sand.mean() * 100, color.mean() * 100, white.mean() * 100, cover, solidity))
    return im, dict(ink=ink, sand=sand, color=color, face=face, sil=sil, bg=bg, h=h, w=w)


def render(scheme, M, seam_mm=0.2, ppm=11.3, margin_mm=0.6):
    h, w = M["h"], M["w"]
    sc = dict(SCHEMES[scheme])
    for kk in ("base", "bright", "silk", "gold", "cream", "tear"):   # RGB -> BGR
        sc[kk] = tuple(sc[kk][::-1])
    sil, ink, sand, color, face = M["sil"], M["ink"], M["sand"], M["color"], M["face"]

    fs = cv2.GaussianBlur(face.astype(np.float32), (0, 0), 2.0) > 0.5
    seam_px = max(1, int(round(seam_mm * ppm)))
    face_silk = cv2.erode(fs.astype(np.uint8),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (seam_px * 2 + 1,) * 2)) > 0

    mpx = max(0, int(round(margin_mm * ppm)))
    if mpx > 0:
        sil_b = cv2.dilate(sil.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mpx * 2 + 1,) * 2)) > 0
    else:
        sil_b = sil
    img = np.full((h, w, 3), (255, 255, 255), np.uint8)
    img[sil_b] = sc["base"]
    if not sc["face_is_silk"]:
        img[sil_b] = sc["bright"]

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = 0.70 + 0.45 * (xx / w * 0.5 + (1 - yy / h) * 0.5)
    g = cv2.GaussianBlur(g, (0, 0), 5)
    goldimg = np.clip(np.array(sc["gold"], np.float32)[None, None, :] * g[:, :, None], 0, 255).astype(np.uint8)

    cream = np.zeros((h, w, 3), np.uint8) + np.array(sc["cream"], np.uint8)
    cream = np.clip(cream.astype(np.int16) + np.random.normal(0, 7, (h, w, 1)).repeat(3, 2), 0, 255).astype(np.uint8)

    # 米黄块：裸基材方案下是基材本色，其余方案统一做沉金
    img[sand] = (cream if sc.get("bare") else goldimg)[sand]
    img[ink] = goldimg[ink]

    if sc.get("bare"):
        img[color] = np.clip(np.array(sc["tear"], np.float32)[None, None, :] * (g[:, :, None] ** 0.35), 0, 255).astype(np.uint8)[color]
    else:
        img[color] = sc["tear"]

    if sc["face_is_silk"]:
        img[face_silk] = sc["silk"]
    else:
        img[ink] = sc["silk"]
        img[face] = sc["bright"]

    sh = np.zeros((h, w), np.uint8); sh[sil_b] = 255
    sh = cv2.GaussianBlur(np.roll(sh, (10, 8), (0, 1)), (0, 0), 16)
    sh = (sh * (~sil_b)).astype(np.float32)
    img = (img.astype(np.float32) * (1 - (sh[:, :, None] / 255.0) * 0.28)).astype(np.uint8)
    return img


def crop_box(M, pad_ratio=0.05):
    ys, xs = np.nonzero(M["sil"])
    h, w = M["h"], M["w"]
    ph = int((ys.max() - ys.min()) * pad_ratio) + 8
    return (max(0, xs.min() - ph), max(0, ys.min() - ph), min(w, xs.max() + ph), min(h, ys.max() + ph))


def mode_schemes(src, outdir, height_mm=80, seam=0.2):
    im, M = build_masks(src)
    box = crop_box(M)
    panels = [("原图", im[box[1]:box[3], box[0]:box[2]])]
    for k in SCHEMES:
        panels.append((k, None))
    imgs = [panels[0][1]]
    for k in SCHEMES:
        imgs.append(render(k, M, seam)[box[1]:box[3], box[0]:box[2]])

    CH = 700
    scaled = []
    for pn in imgs:
        kk = CH / pn.shape[0]
        scaled.append(cv2.resize(pn, (int(pn.shape[1] * kk), CH), interpolation=cv2.INTER_AREA))

    GAP, TITLE_H, CAP_H = 26, 110, 96
    cw = max(p.shape[1] for p in scaled)
    total_w = cw * len(scaled) + GAP * (len(scaled) + 1)
    total_h = TITLE_H + CH + CAP_H
    page = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    dr = ImageDraw.Draw(page)
    f1, f2, f3 = font(31), font(20), font(22)

    titles = [("原图", "四色：白 / 米黄 / 线 / 彩点")]
    for k, sc in SCHEMES.items():
        titles.append((sc["name"], sc["sub"]))
    for i, (pn, (tt, ss)) in enumerate(zip(scaled, titles)):
        x = GAP + i * (cw + GAP)
        px = x + (cw - pn.shape[1]) // 2
        page.paste(Image.fromarray(cv2.cvtColor(pn, cv2.COLOR_BGR2RGB)), (px, TITLE_H))
        dr.text((x + 2, TITLE_H - 62), tt, font=f1, fill=(25, 25, 25))
        dr.text((x + 2, TITLE_H - 24), ss, font=f2, fill=(115, 115, 115))
        note = "" if i == 0 else SCHEMES[list(SCHEMES)[i - 1]]["note"]
        if note:
            dr.text((x + 2, TITLE_H + CH + 20), note, font=f3, fill=(70, 70, 70))

    p = os.path.join(outdir, "schemes.png")
    page.save(p)
    print("已输出", p, page.size)


def mode_sizes(src, outdir, sizes, scheme="bareblue", seam=0.2, ppm_out=8):
    im, M = build_masks(src)
    img = render(scheme, M, seam)
    box = crop_box(M, 0.02)
    master = cv2.resize(img[box[1]:box[3], box[0]:box[2]], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    rows = np.nonzero(M["sil"].any(1))[0]
    sil_h2 = (rows.max() - rows.min() + 1) * 2.0
    panels = [cv2.resize(master, None, fx=(ppm_out * H) / sil_h2, fy=(ppm_out * H) / sil_h2,
                         interpolation=cv2.INTER_AREA) for H in sizes]

    GAP, TITLE_H, LAB_H, RULER_H = 40, 92, 96, 78
    row_h = max(p.shape[0] for p in panels)
    cw = max(p.shape[1] for p in panels)
    total_w = cw * len(panels) + GAP * (len(panels) + 1)
    total_h = TITLE_H + row_h + LAB_H + RULER_H
    page = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    dr = ImageDraw.Draw(page)
    f1, f2 = font(33), font(24)
    dr.text((GAP, 22), "%s：%d 档尺寸（同一比例尺）" % (SCHEMES[scheme]["name"], len(sizes)), font=f1, fill=(25, 25, 25))

    base_y = TITLE_H + row_h
    for i, (pn, H) in enumerate(zip(panels, sizes)):
        x = GAP + i * (cw + GAP)
        page.paste(Image.fromarray(cv2.cvtColor(pn, cv2.COLOR_BGR2RGB)),
                   (x + (cw - pn.shape[1]) // 2, base_y - pn.shape[0]))
        sil_w = np.nonzero(M["sil"].any(0))[0]
        w_mm = (sil_w[-1] - sil_w[0] + 1) * (H / sil_h2 * 2) * 1.0
        dr.text((x + 4, base_y + 18), "高 %dmm" % H, font=f1, fill=(25, 25, 25))
        dr.text((x + 4, base_y + 60), "约 %.0f×%dmm" % (w_mm, H), font=f2, fill=(110, 110, 110))

    ry = base_y + LAB_H + 20
    rx0 = GAP
    dr.line([(rx0, ry), (rx0 + 100 * ppm_out, ry)], fill=(120, 120, 120), width=2)
    for mm10 in range(0, 101, 10):
        X = rx0 + mm10 * ppm_out
        dr.line([(X, ry - 9), (X, ry + 9)], fill=(120, 120, 120), width=2)
        dr.text((X - 10, ry + 12), str(mm10), font=f2, fill=(120, 120, 120))
    dr.text((rx0 + 104 * ppm_out, ry - 12), "mm", font=f2, fill=(120, 120, 120))

    p = os.path.join(outdir, "sizes.png")
    page.save(p)
    print("已输出", p, page.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="all", choices=["schemes", "sizes", "all"])
    ap.add_argument("--sizes", default="60,75,90")
    ap.add_argument("--scheme", default="bareblue", choices=list(SCHEMES))
    ap.add_argument("--seam", type=float, default=0.2, help="丝印与开窗之间的阻焊桥 mm")
    ap.add_argument("--height", type=float, default=80.0, help="成品高度基准 mm，仅用于丝印内缩取整")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.mode in ("schemes", "all"):
        mode_schemes(a.src, a.out, a.height, a.seam)
    if a.mode in ("sizes", "all"):
        sizes = [float(x) for x in a.sizes.split(",") if x.strip()]
        mode_sizes(a.src, a.out, sizes, a.scheme, a.seam)


if __name__ == "__main__":
    main()
