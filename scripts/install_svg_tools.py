"""Install the pinned SVG tools beside Python's scripts."""

import argparse
import hashlib
import io
import platform
import subprocess
import sysconfig
import tarfile
import urllib.request
import zipfile
from pathlib import Path

# The x86-64 binaries in 0.50.0 require glibc 2.43, newer than python:3.13-slim.
_VERSION = "0.49.0"
_HASHES = {
    "linux-x86_64": (
        "216637e75e909e53e3098b0875cd5f7da2fdc8b4359771b4a29b539afff9d3f5",
        "5dd60419d3cf180c79d8c7f73aae50fa207b092e5971e8ebe62c1aa6aa6da3bc",
    ),
    "linux-aarch64": (
        "00356cb6984836d7638fe10597a01ec4776b0c356e164538f165eca067f0d982",
        "3ce2c03e1c84fe88cabbe4fa200cc0dc50a79ca08e98c086a5798825980c7d40",
    ),
    "macos-x86_64": (
        "7c92cba55348f0254707c8d2c61e71651296981f8ccfadf8477782e91db5e171",
        "d28e99c42e5be8ca9691b75fa48bcb9880e33eee62a672e233a0b330248ff4f2",
    ),
    "macos-aarch64": (
        "847acb5210c7c6244b5e8f07dd62fa1ce596108cce8193628ebfd5750504b259",
        "7c7935dad854c704cc22cf1a5b031e06482d39270ffc06b9aae31f9004157f1e",
    ),
    "win-x86_64": (
        "38af9631b37e61118a32a5ef31e6be6af083eda63b4c17ffc4fdc63e449277df",
        "f2db05f416e42844e67086808f515e4cb20566cc5ab813ab1dddf9eef8578956",
    ),
    "win-aarch64": (
        "8fb77a759daecda8e83c40dc0f478ad49e35ce704b97f258f8130409cb77b714",
        "7f34062cb4742c99208113fc343cb3b37e1efcdb3826c6f3877ba6f89e49ec7c",
    ),
}


def download(url: str, digest: str) -> bytes:
    with urllib.request.urlopen(url, timeout=45) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"Checksum did not match for {url}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(sysconfig.get_path("scripts")))
    destination = parser.parse_args().directory
    system = {"Darwin": "macos", "Windows": "win", "Linux": "linux"}.get(platform.system())
    arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower())
    target = f"{system}-{arch}"
    if target not in _HASHES:
        raise SystemExit(f"No bundled SVG tools for {target}")
    destination.mkdir(parents=True, exist_ok=True)
    for tool, digest in zip(("resvg", "usvg"), _HASHES[target], strict=True):
        extension = "tar.gz" if system == "linux" else "zip"
        url = f"https://github.com/linebender/resvg/releases/download/v{_VERSION}/{tool}-{target}.{extension}"
        archive = io.BytesIO(download(url, digest))
        binary = tool + (".exe" if system == "win" else "")
        if extension == "zip":
            with zipfile.ZipFile(archive) as files:
                payload = files.read(binary)
        else:
            with tarfile.open(fileobj=archive, mode="r:gz") as files:
                member = next(member for member in files if member.isfile() and Path(member.name).name == binary)
                with files.extractfile(member) as source:
                    payload = source.read()
        path = destination / binary
        path.write_bytes(payload)
        path.chmod(0o755)
        subprocess.run([str(path.resolve()), "--version"], check=True, timeout=10)
    print(f"Installed resvg {_VERSION} and usvg in {destination}")


if __name__ == "__main__":
    main()
