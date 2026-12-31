"""Ship the terminal and optional CPU kernels. Neither uses the Python ABI."""

import hashlib
import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext

TUI = Path(__file__).resolve().parent / "tui"
PLATFORM = sysconfig.get_platform()
PREBUILT = PLATFORM in {"linux-x86_64", "linux-aarch64"} and (
    os.environ.get("MOSAIC_TUI_FROM_SOURCE") != "1"
)


def bundled_binary():
    filename = f"prebuilt/{PLATFORM}/mosaic-tui"
    checksums = (TUI / "prebuilt/SHA256SUMS").read_text().splitlines()
    recorded = {name: digest for digest, name in (line.split("  ", 1) for line in checksums)}
    inputs = ["Cargo.lock", "Cargo.toml", filename]
    sources = {p.relative_to(TUI).as_posix() for p in (TUI / "src").rglob("*.rs")}
    if sources != {name for name in recorded if name.startswith("src/")}:
        raise RuntimeError("TUI source list changed. Rebuild with python tui/prepare.py.")
    inputs.extend(sources)
    for name in inputs:
        if hashlib.sha256((TUI / name).read_bytes()).hexdigest() != recorded.get(name):
            raise RuntimeError(f"Stale TUI snapshot ({name}). Rebuild with python tui/prepare.py.")
    return TUI / filename


class BuildTui(build_ext):
    # Use build_ext for its platform-specific install location and editable installs.
    def get_ext_filename(self, fullname):
        path = os.path.join(*fullname.split("."))
        return path + ".so" if fullname.split(".")[-1] == "_kernels" else path

    def build_extension(self, ext):
        if ext.name != "mosaic._mosaic_tui":
            return super().build_extension(ext)
        if PREBUILT:
            binary = bundled_binary()
        else:
            if not shutil.which("cargo"):
                raise RuntimeError(
                    f"Building mosaic-tui for {PLATFORM} requires Cargo and a Rust toolchain."
                )
            target = Path(self.build_temp).resolve() / "cargo"
            subprocess.run(
                ["cargo", "build", "--release", "--locked", "--target-dir", str(target)],
                cwd=TUI,
                check=True,
            )
            binary = target / "release/mosaic-tui"
        dest = Path(self.get_ext_fullpath(ext.name))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(binary, dest)
        dest.chmod(0o755)


class TuiWheel(bdist_wheel):
    def get_tag(self):
        if PREBUILT:
            # Both Linux binaries are statically linked with no ELF interpreter.
            arch = PLATFORM.removeprefix("linux-")
            return "py3", "none", f"manylinux_2_17_{arch}.musllinux_1_2_{arch}"
        if os.name != "posix":
            # Never make a CLI-only build eligible for installation on Linux.
            return "py3", "none", PLATFORM.replace("-", "_").replace(".", "_")
        return "py3", "none", super().get_tag()[2]


extensions = [Extension("mosaic._mosaic_tui", sources=[])] if os.name == "posix" else []
if PLATFORM in {"linux-x86_64", "linux-aarch64"}:
    # Keep the wheel's dual libc tag. A build requiring a C runtime (even
    # implicit compiler helpers) must omit the optional library instead.
    extensions.append(
        Extension(
            "mosaic._accelerate._kernels",
            sources=["mosaic/_accelerate/_kernels.c"],
            optional=True,
            # Wheel tags and the Rust binary follow the target platform. A
            # native compiler on a cross-build host must not slip in its own ABI.
            define_macros=[("MOSAIC_TARGET_" + PLATFORM.split("-")[1].upper(), "1")],
            extra_compile_args=[
                "-std=c11",
                "-O3",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-ffreestanding",
                # Keep C11 counters inline without libgcc atomic helpers.
                *(["-mno-outline-atomics"] if PLATFORM == "linux-aarch64" else []),
            ],
            extra_link_args=["-nostdlib", "-Wl,-z,defs"],
        )
    )


setup(
    ext_modules=extensions,
    cmdclass={"build_ext": BuildTui, "bdist_wheel": TuiWheel},
)
