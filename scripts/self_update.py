"""Package and install versioned PCB Art Board releases."""

import argparse
import hashlib
import io
import json
import os
import re
import stat
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "hdykyyy/pcb-art-board"
RELEASE_API = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
MANIFEST = ".pcb-art-board-manifest.json"
STATE = ".pcb-art-board-update"
ASSET = "pcb-art-board.zip"
TOP_LEVEL = {"SKILL.md", "README.md", "LICENSE", "VERSION", ".gitignore"}
REQUIRED = {"SKILL.md", "VERSION", "scripts/self_update.py", "scripts/make_geometry.py"}
MAX_BYTES = 12 * 1024 * 1024
CHECK_INTERVAL = 24 * 60 * 60


def version(value):
    value = value.strip()
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", value):
        raise ValueError(f"版本号无效：{value}")
    return tuple(map(int, value.split(".")))


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def managed_path(name):
    path = PurePosixPath(name)
    return (
        name in TOP_LEVEL
        or (path.as_posix() == name and len(path.parts) >= 2
            and all(re.fullmatch(r"[\w.-]+", part) and part not in (".", "..", "__pycache__")
                    for part in path.parts)
            and ((path.parts[0] == "scripts" and path.suffix in (".py", ".js", ".mjs", ".json"))
                 or (path.parts[0] == "references" and path.suffix == ".md")))
    )


def pack(root, output):
    paths = [root / name for name in TOP_LEVEL]
    for folder in ("scripts", "references"):
        paths.extend((root / folder).rglob("*"))
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(paths)
             if p.is_file() and not p.is_symlink() and managed_path(p.relative_to(root).as_posix())}
    release = files["VERSION"].decode().strip()
    version(release)
    manifest = {"version": release, "files": {n: checksum(data) for n, data in files.items()}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr(MANIFEST, json.dumps(manifest, sort_keys=True) + "\n")
    unpack_release(output.read_bytes(), release)
    print(f"PACKED {release} | {len(files)} files | {output}")


def unpack_release(payload, expected_version):
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if (sum(entry.file_size for entry in entries) > MAX_BYTES
                or len(names) != len(set(names))
                or any(stat.S_ISLNK(entry.external_attr >> 16) for entry in entries)
                or any(name != MANIFEST and not managed_path(name) for name in names)):
            raise ValueError("发布包包含无效文件")
        raw_manifest = archive.read(MANIFEST)
        manifest = json.loads(raw_manifest)
        hashes = manifest["files"]
        if (manifest["version"] != expected_version or not REQUIRED <= hashes.keys()
                or set(names) != {MANIFEST, *hashes}):
            raise ValueError("发布版本或文件清单不匹配")
        files = {name: archive.read(name) for name in hashes}
    if (files["VERSION"].decode().strip() != expected_version
            or any(checksum(data) != hashes[name] for name, data in files.items())):
        raise ValueError("发布文件校验失败")
    return files, raw_manifest


def safe_path(root, name):
    target = root / name
    for path in (target, *target.parents):
        if path == root:
            break
        if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
            raise ValueError(f"更新路径包含链接：{name}")
    if root not in target.resolve().parents:
        raise ValueError(f"更新路径超出技能目录：{name}")
    return target


def replace_bytes(target, data):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".pcb-update-", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        temp.write_bytes(data)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def apply_release(root, files, manifest, previous):
    expected = previous["files"]
    if any(not managed_path(name) for name in expected):
        raise ValueError("本地发布清单包含无效路径")
    targets = {name: safe_path(root, name) for name in sorted(set(expected) | files.keys())}
    originals = {}
    for name, dest in targets.items():
        if dest.exists():
            originals[name] = dest.read_bytes()
            if checksum(originals[name]) != expected.get(name):
                raise ValueError(f"检测到本地修改，保留此版本：{name}")
        elif name in expected:
            raise ValueError(f"检测到本地文件被移除，保留此版本：{name}")
    manifest_path = safe_path(root, MANIFEST)
    originals[MANIFEST] = manifest_path.read_bytes()
    backup = safe_path(root, f"{STATE}/backup-{previous['version']}.zip")
    with zipfile.ZipFile(backup, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in originals.items():
            archive.writestr(name, data)
    changed = []
    try:
        for name, dest in targets.items():
            if name in files:
                if files[name] == originals.get(name):
                    continue
                replace_bytes(dest, files[name])
            else:
                dest.unlink()
            changed.append(name)
        replace_bytes(manifest_path, manifest)
    except BaseException:
        for name in reversed(changed):
            if name in originals:
                replace_bytes(targets[name], originals[name])
            else:
                targets[name].unlink(missing_ok=True)
        raise
    return backup


def retrieve(url, max_bytes, accept):
    request = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "pcb-art-board"})
    with urllib.request.urlopen(request, timeout=5) as response:
        payload = response.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError("发布文件过大")
    return payload


def run_update(root, check, now):
    if os.environ.get("PCB_ART_BOARD_SELF_UPDATE", "").lower().strip() in {"0", "off", "false"}:
        print("SKIPPED 自动更新已关闭")
        return
    local = version((root / "VERSION").read_text(encoding="utf-8"))
    local_manifest = safe_path(root, MANIFEST)
    if not check and ((root / ".git").exists() or not local_manifest.is_file()):
        print("SKIPPED Git 工作目录或未纳入自动更新的副本")
        return
    stamp = safe_path(root, f"{STATE}/last-check")
    if not check and not now and stamp.exists() and time.time() - stamp.stat().st_mtime < CHECK_INTERVAL:
        print("SKIPPED 24 小时内已检查")
        return

    release = json.loads(retrieve(RELEASE_API, 512 * 1024, "application/vnd.github+json"))
    tag = release["tag_name"]
    if not tag.startswith("v") or release.get("draft") or release.get("prerelease"):
        raise ValueError("无正式版本")
    remote = version(tag[1:])
    if remote <= local:
        if not check:
            replace_bytes(stamp, b"")
        print(f"CURRENT {tag}")
        return
    if check:
        print(f"UPDATE_AVAILABLE {tag}")
        return
    asset = next(a for a in release["assets"] if a["name"] == ASSET)
    url = asset["browser_download_url"]
    if url != f"https://github.com/{REPOSITORY}/releases/download/{tag}/{ASSET}":
        raise ValueError("发布包地址不匹配")
    payload = retrieve(url, MAX_BYTES, "application/octet-stream")
    if asset.get("digest") != "sha256:" + checksum(payload):
        raise ValueError("GitHub 发布包 SHA-256 校验失败")
    files, manifest = unpack_release(payload, tag[1:])

    lock = safe_path(root, f"{STATE}/installing")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock.mkdir()
    except FileExistsError:
        print("SKIPPED 正在更新或上次更新中断")
        return
    try:
        previous = json.loads(local_manifest.read_bytes())
        if version(previous["version"]) != local or (root / "VERSION").read_text().strip() != previous["version"]:
            raise ValueError("本地版本已变更或安装不完整")
        backup = apply_release(root, files, manifest, previous)
        replace_bytes(stamp, b"")
    finally:
        lock.rmdir()
    print(f"UPDATED {tag} | 备份 {backup} | 重新读取 SKILL.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="检查正式发布版本")
    modes.add_argument("--now", action="store_true", help="立即检查并应用更新")
    modes.add_argument("--package", type=Path, metavar="ZIP", help="为当前版本构建发布包")
    args = parser.parse_args()
    if args.package:
        pack(ROOT, args.package)
        return
    try:
        run_update(ROOT, args.check, args.now)
    except (OSError, KeyError, ValueError, TypeError, StopIteration, zipfile.BadZipFile) as exc:
        print(f"WARNING 更新未完成，使用本地版本：{exc}")


if __name__ == "__main__":
    main()
