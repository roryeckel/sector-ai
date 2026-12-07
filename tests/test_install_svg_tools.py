import hashlib
import io
import sys
import tarfile
import zipfile

import pytest

from sector_ai import install_svg_tools


@pytest.mark.parametrize(
    ("platform", "machine", "target"), [("Linux", "aarch64", "linux-aarch64"), ("Windows", "AMD64", "win-x86_64")]
)
def test_installer_verifies_and_extracts_the_pinned_helpers(monkeypatch, tmp_path, platform, machine, target):
    suffix, extension = (".exe", "zip") if platform == "Windows" else ("", "tar.gz")
    archives = {}
    payloads = {}
    for tool in ("resvg", "usvg"):
        binary = tool + suffix
        payload = payloads[binary] = tool.encode()
        with io.BytesIO() as data:
            if extension == "zip":
                with zipfile.ZipFile(data, "w") as archive:
                    archive.writestr(binary, payload)
            else:
                with tarfile.open(fileobj=data, mode="w:gz") as archive:
                    member = tarfile.TarInfo(f"release/bin/{binary}")
                    member.size = len(payload)
                    archive.addfile(member, io.BytesIO(payload))
            archives[f"{tool}-{target}.{extension}"] = data.getvalue()
    monkeypatch.setattr(install_svg_tools.platform, "system", lambda: platform)
    monkeypatch.setattr(install_svg_tools.platform, "machine", lambda: machine)
    monkeypatch.setitem(
        install_svg_tools._HASHES, target, tuple(hashlib.sha256(a).hexdigest() for a in archives.values())
    )
    monkeypatch.setattr(sys, "argv", ["sector-ai-install-svg-tools", "--directory", str(tmp_path)])

    def download(url, *, timeout):
        assert url.startswith(f"https://github.com/linebender/resvg/releases/download/v{install_svg_tools._VERSION}/")
        assert timeout == 45
        return io.BytesIO(archives[url.rsplit("/", 1)[-1]])

    monkeypatch.setattr(install_svg_tools.urllib.request, "urlopen", download)
    commands = []
    monkeypatch.setattr(install_svg_tools.subprocess, "run", lambda command, **_: commands.append(command))

    install_svg_tools.main()

    for binary, payload in payloads.items():
        assert (tmp_path / binary).read_bytes() == payload
    assert commands == [[str((tmp_path / binary).resolve()), "--version"] for binary in payloads]


def test_installer_rejects_an_unverified_download(monkeypatch):
    monkeypatch.setattr(install_svg_tools.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(b"wrong"))
    with pytest.raises(SystemExit, match="Checksum did not match"):
        install_svg_tools.download("https://test.invalid/archive", hashlib.sha256(b"expected").hexdigest())


def test_installer_reports_an_unsupported_platform(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["sector-ai-install-svg-tools"])
    monkeypatch.setattr(install_svg_tools.platform, "system", lambda: "Unknown")
    with pytest.raises(SystemExit, match="No bundled SVG tools"):
        install_svg_tools.main()
