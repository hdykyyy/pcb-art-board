import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_geometry import classify_pixels, merge_specks, reinforce_silk_strokes  # noqa: E402
from self_update import MANIFEST, STATE, apply_release, checksum, pack, unpack_release  # noqa: E402


def test_flat_cli_preserves_a_printable_one_pixel_stroke(tmp_path):
    art = np.zeros((320, 320, 4), np.uint8)
    art[10:310, 10:310] = [83, 48, 36, 255]
    art[100, 60:260] = [255, 255, 255, 255]
    art[200:202, 60:260] = [255, 255, 255, 255]
    source = tmp_path / "lines.png"
    assert cv2.imwrite(str(source), art)
    subprocess.run([
        sys.executable, str(ROOT / "scripts/make_geometry.py"), "--src", str(source),
        "--out", str(tmp_path), "--input-mode", "flat", "--height", "60",
        "--colors", "gold:#B38E5D,navy:#243053,lblue:#75A1CE,white:#FFFFFF",
    ], capture_output=True, check=True)
    geometry = json.loads((tmp_path / "polys.json").read_bytes())
    assert len(geometry["white"]) == 2
    assert geometry["meta"]["separation"]["white"]["retained_ratio"] > 0.6
    assert geometry["meta"]["geometry_args"]["input_mode"] == "flat"


def test_color_mixture_is_reassigned_and_pure_ink_is_preserved():
    art = np.zeros((12, 12, 3), np.uint8)
    palette = {"gold": (105, 105, 105), "navy": (0, 0, 0),
               "lblue": (99, 15, 100), "white": (240, 240, 240)}
    art[:, :6] = palette["navy"]
    art[:, 6] = (118, 118, 118)
    art[:, 7:] = palette["white"]
    art[4, 6] = palette["gold"]
    labels, report = classify_pixels(art, np.ones(art.shape[:2], np.uint8), palette, "flat")
    assert report["antialias_pixels"] == 11
    assert labels[4, 6] == 0
    assert np.count_nonzero(labels == 0) == 1


def test_speck_cleanup_protects_cluster_without_exempting_its_layer():
    role = np.ones((80, 80), np.uint8)
    role[20, 20] = role[20, 23] = role[23, 20] = 3
    role[50, 50] = 3
    result = merge_specks(role, np.ones_like(role), scale=0.10)
    assert result[20, 20] == result[20, 23] == result[23, 20] == 3
    assert result[50, 50] == 1


def test_silkscreen_reinforcement_respects_openings():
    board = np.array([(0, 0), (10, 0), (10, 10), (0, 10)])
    line = np.array([(2, 4), (6, 4), (6, 4.055), (2, 4.055)])
    window = np.array([(2, 4.08), (6, 4.08), (6, 5), (2, 5)])
    grown, count = reinforce_silk_strokes([line], [board], [], 0.025)
    assert count == 1 and np.ptp(grown[0][:, 1]) > 0.127
    assert reinforce_silk_strokes([line], [board], [window], 0.025)[1] == 0


def test_release_rejects_local_edits_and_preserves_output(tmp_path):
    artifact = tmp_path / "release.zip"
    pack(ROOT, artifact)
    release_version = (ROOT / "VERSION").read_text().strip()
    with pytest.raises(ValueError):
        unpack_release(artifact.read_bytes(), "9.9.9")
    files, manifest = unpack_release(artifact.read_bytes(), release_version)

    installed = tmp_path / "installed"
    (installed / STATE).mkdir(parents=True)
    (installed / "out").mkdir()
    (installed / "out/board.png").write_bytes(b"user output")
    old = b"old skill"
    (installed / "SKILL.md").write_bytes(old)
    previous = {"version": "0.0.1", "files": {"SKILL.md": checksum(old)}}
    (installed / MANIFEST).write_text(json.dumps(previous))
    (installed / "SKILL.md").write_bytes(b"user edit")
    with pytest.raises(ValueError, match="本地修改"):
        apply_release(installed, files, manifest, previous)
    assert (installed / "SKILL.md").read_bytes() == b"user edit"

    (installed / "SKILL.md").write_bytes(old)
    backup = apply_release(installed, files, manifest, previous)
    assert backup.is_file()
    assert (installed / "SKILL.md").read_bytes() == files["SKILL.md"]
    assert (installed / "out/board.png").read_bytes() == b"user output"
