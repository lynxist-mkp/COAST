from __future__ import annotations

import argparse
import platform
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from packaging.version import parse

DEFAULT_FLASH_ATTN_VERSION = "2.8.3"
FLASH_ATTN_RELEASE_BASE = "https://github.com/Dao-AILab/flash-attention/releases/download"


@dataclass(frozen=True)
class FlashAttnWheel:
    version: str
    filename: str
    url: str


def python_tag() -> str:
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def platform_tag() -> str:
    if sys.platform.startswith("linux"):
        return f"linux_{platform.uname().machine}"
    if sys.platform == "darwin":
        mac_version = ".".join(platform.mac_ver()[0].split(".")[:2])
        return f"macosx_{mac_version}_x86_64"
    if sys.platform == "win32":
        return "win_amd64"
    raise ValueError(f"Unsupported platform: {sys.platform}")


def build_flash_attn_wheel(
    *,
    flash_attn_version: str,
    torch_version: str,
    torch_cuda: str,
    cxx11_abi: bool,
    python_tag: str,
    platform_tag: str,
) -> FlashAttnWheel:
    parsed_torch = parse(torch_version)
    parsed_cuda = parse(torch_cuda)
    torch_part = f"{parsed_torch.major}.{parsed_torch.minor}"
    cuda_part = "11" if parsed_cuda.major == 11 else "12"
    abi_part = str(bool(cxx11_abi)).upper()
    filename = (
        f"flash_attn-{flash_attn_version}+cu{cuda_part}torch{torch_part}"
        f"cxx11abi{abi_part}-{python_tag}-{python_tag}-{platform_tag}.whl"
    )
    return FlashAttnWheel(
        version=flash_attn_version,
        filename=filename,
        url=f"{FLASH_ATTN_RELEASE_BASE}/v{flash_attn_version}/{filename}",
    )


def wheel_exists(url: str) -> bool:
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=20):
            return True
    except urllib.error.HTTPError as exc:
        if exc.code == 405:
            try:
                with urllib.request.urlopen(url, timeout=20):
                    return True
            except urllib.error.URLError:
                return False
        return False
    except urllib.error.URLError:
        return False


def detect_torch_inputs() -> tuple[str, str, bool]:
    try:
        import torch  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "torch is required before installing flash-attn. Run "
            "`uv pip install 'torch>=2.7' 'torchvision>=0.22' --torch-backend=auto` first."
        ) from exc
    torch_cuda = getattr(torch.version, "cuda", None)
    if not torch_cuda:
        raise RuntimeError("Installed torch is not a CUDA build; flash-attn prebuilt CUDA wheel cannot be selected.")
    return str(torch.__version__), str(torch_cuda), bool(torch._C._GLIBCXX_USE_CXX11_ABI)


def install_wheel(url: str, *, dry_run: bool) -> int:
    command = ["uv", "pip", "install", url]
    if dry_run:
        print(" ".join(command))
        return 0
    return subprocess.run(command, check=False).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Install official prebuilt FlashAttention wheel for the active torch build.")
    parser.add_argument("--version", default=DEFAULT_FLASH_ATTN_VERSION, help="FlashAttention release version.")
    parser.add_argument("--dry-run", action="store_true", help="Print the selected wheel and command without installing.")
    parser.add_argument("--torch-version", default=None, help="Override torch version for testing.")
    parser.add_argument("--torch-cuda", default=None, help="Override torch CUDA version for testing.")
    parser.add_argument("--cxx11-abi", choices=["TRUE", "FALSE"], default=None, help="Override torch CXX11 ABI for testing.")
    parser.add_argument("--python-tag", default=None, help="Override Python ABI tag for testing.")
    parser.add_argument("--platform-tag", default=None, help="Override platform tag for testing.")
    parser.add_argument("--skip-url-check", action="store_true", help="Skip wheel existence check; intended for dry-run tests.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.torch_version and args.torch_cuda and args.cxx11_abi:
        torch_version = args.torch_version
        torch_cuda = args.torch_cuda
        cxx11_abi = args.cxx11_abi == "TRUE"
    else:
        try:
            torch_version, torch_cuda, cxx11_abi = detect_torch_inputs()
        except RuntimeError as exc:
            print(f"flash-attn: {exc}", file=sys.stderr)
            return 2
    wheel = build_flash_attn_wheel(
        flash_attn_version=args.version,
        torch_version=torch_version,
        torch_cuda=torch_cuda,
        cxx11_abi=cxx11_abi,
        python_tag=args.python_tag or python_tag(),
        platform_tag=args.platform_tag or platform_tag(),
    )
    print(wheel.url)
    if not args.dry_run and not args.skip_url_check and not wheel_exists(wheel.url):
        print(
            "flash-attn: official prebuilt wheel not found for this torch/cuda/python combination; "
            "refusing to build from source automatically.",
            file=sys.stderr,
        )
        return 2
    if args.dry_run:
        return install_wheel(wheel.url, dry_run=True)
    return install_wheel(wheel.url, dry_run=False)


__all__ = [
    "DEFAULT_FLASH_ATTN_VERSION",
    "FLASH_ATTN_RELEASE_BASE",
    "FlashAttnWheel",
    "build_flash_attn_wheel",
    "detect_torch_inputs",
    "main",
    "platform_tag",
    "python_tag",
    "wheel_exists",
]
