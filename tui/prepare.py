"""Refresh the Linux binaries in a release checkout. Never runs during pip install."""

import os
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    os.chdir(root)
    cache = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")).resolve()
    output = Path(os.environ.get("CARGO_TARGET_DIR", root / "target")).resolve()
    inputs = [Path("Cargo.lock"), Path("Cargo.toml"), *sorted(Path("src").rglob("*.rs"))]
    for arch in ("x86_64", "aarch64"):
        target = f"{arch}-unknown-linux-musl"
        env = dict(os.environ)
        env[f"CARGO_TARGET_{target.upper().replace('-', '_')}_LINKER"] = "rust-lld"
        env["RUSTFLAGS"] = (
            f"--remap-path-prefix={cache}=/cargo --remap-path-prefix={root}=/src "
            f"--remap-path-prefix={output.parent}=/build"
        )
        subprocess.run(
            ["cargo", "build", "--release", "--locked", "--target", target],
            env=env,
            check=True,
        )
        binary = output / target / "release/mosaic-tui"
        headers = subprocess.check_output(
            ["readelf", "-l", "-d", binary], env=dict(env, LC_ALL="C")
        )
        if b"INTERP" in headers or b"NEEDED" in headers:
            raise RuntimeError(f"{target} is not self-contained")
        dest = Path("prebuilt") / f"linux-{arch}" / "mosaic-tui"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(binary, dest)
        dest.chmod(0o755)
        inputs.append(dest)
    Path("prebuilt/SHA256SUMS").write_text(
        "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in inputs)
    )


if __name__ == "__main__":
    main()
