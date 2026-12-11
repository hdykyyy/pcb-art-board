# -*- coding: utf-8 -*-
"""中文路径兼容层：让 cv2.imread / cv2.imwrite 能读写含中文的路径。

为什么必须有这个文件
==================
本机上**所有**工作路径都含中文（`D:\\Users\\陶鑫旺\\…`），而 OpenCV 的
`cv2.imread` / `cv2.imwrite` 在 Windows 下走的是 `fopen` 的窄字符路径分支，
**打不开非 ASCII 路径**（不是权限问题，是编码问题）。实测：

    cv2.imread(r'D:\\pcbprobe\\src.jpg')                      -> ndarray   (能读)
    cv2.imread(r'D:\\Users\\陶鑫旺\\...\\pcb-art\\source.jpg')  -> None        (读不到)

现象是脚本直接 `SystemExit("读不到图片: ...")`，看上去像「文件不存在」，
但文件明明在 —— 这个误导会让人去查路径拼写、查权限，浪费很久。
（`make_geometry.py` 的报错文案就是「读不到图片」，它自己也分不清是哪种。）

做法
====
把 `cv2.imread` / `cv2.imwrite` 换成「先 `np.fromfile` 读字节、再 `cv2.imdecode`
解码」的版本。`np.fromfile` 走 Wide API，中文路径正常。

**用 monkey-patch 而不是改调用点**：四个脚本里共有 4 处 imread、8 处 imwrite，
逐个改会把上游代码 diff 撑大，以后同步上游版本还得再改一遍。这里只在进程内
替换 cv2 的两个属性，调用点一个字都不用动 —— 上游更新时本文件依旧有效。

用法（在任何 `import cv2` 之后加一行）：

    import cjk_io  # noqa: F401  —— 为 cv2 装上中文路径支持

注意：只影响本进程，不影响系统里别的东西。
"""
import os
import sys

import cv2
import numpy as np

_imread_orig = cv2.imread
_imwrite_orig = cv2.imwrite


def _is_ascii(path):
    try:
        os.fsencode(os.fspath(path)).decode("ascii")
        return True
    except (UnicodeDecodeError, UnicodeEncodeError):
        return False


def imread(path, flags=cv2.IMREAD_COLOR):
    """`cv2.imread` 的替代：支持非 ASCII 路径。失败返回 None（与原函数一致）。"""
    try:
        if not _is_ascii(path):
            data = np.fromfile(os.fspath(path), dtype=np.uint8)
            if data.size == 0:
                return None
            return cv2.imdecode(data, flags)
        return _imread_orig(path, flags)
    except (OSError, ValueError):
        return None


def imwrite(path, img, params=None):
    """`cv2.imwrite` 的替代：支持非 ASCII 路径。返回 bool（与原函数一致）。"""
    try:
        if not _is_ascii(path):
            ext = os.path.splitext(os.fspath(path))[1]
            if not ext:
                ext = ".png"
            ok, buf = cv2.imencode(ext, img, params or [])
            if not ok:
                return False
            buf.tofile(os.fspath(path))
            return True
        if params is None:
            return _imwrite_orig(path, img)
        return _imwrite_orig(path, img, params)
    except (OSError, ValueError):
        return False


def install():
    """把 imread/imwrite 装进 cv2 模块（幂等）。"""
    cv2.imread = imread
    cv2.imwrite = imwrite
    # 顺带把 imdecode/imencode 之外的 VideoCapture 之类留给上游，不越界


install()


def selftest():
    """自检：造一张图，用含中文的路径写出去再读回来。返回 True 表示适配生效。"""
    import tempfile

    d = tempfile.mkdtemp(prefix="cjk-io-中文-")
    p = os.path.join(d, "测试图.png")
    img = np.zeros((8, 8, 3), np.uint8)
    img[:, :, 1] = 200
    ok_w = imwrite(p, img)
    back = imread(p)
    ok = bool(ok_w and back is not None and back.shape == img.shape
              and np.array_equal(back, img))
    print("CJK_IO selftest path=%s imwrite=%s imread=%s equal=%s"
          % (p, ok_w, back is not None, ok))
    return ok


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1)
