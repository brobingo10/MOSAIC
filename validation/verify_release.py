"""Check a MOSAIC source snapshot and optionally its Git index and built distributions."""

import argparse
import hashlib
import subprocess
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

from mosaic import __version__

ROOT = Path(__file__).resolve().parents[1]


def require(test, detail):
    if not test:
        raise ValueError(detail)


def read_manifest():
    manifest = (ROOT / "SHA256SUMS").read_bytes()
    records = {"SHA256SUMS": hashlib.sha256(manifest).hexdigest()}
    for row in manifest.decode("utf8").splitlines():
        expected, name = row.split("  ", 1)
        path = ROOT / name
        require(name not in records and path.resolve().is_relative_to(ROOT), f"invalid path {name}")
        require(path.is_file() and not path.is_symlink(), f"missing file or symlink {name}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"changed file {name}")
        records[name] = expected
    return records


def check_package(info):
    metadata = BytesParser().parsebytes(info)
    require(metadata["Name"] == "mosaic-ifc", "unexpected package name")
    require(metadata["Version"] == __version__, "distribution version mismatch")


def check_distributions(directory, records):
    base = f"mosaic_ifc-{__version__}"
    with tarfile.open(directory / f"{base}.tar.gz") as source:
        files = {m.name.removeprefix(base + "/"): m for m in source if m.isfile()}
        check_package(source.extractfile(files["PKG-INFO"]).read())
        for name, sha in records.items():
            blob = source.extractfile(files[name]).read()
            require(
                hashlib.sha256(blob).hexdigest() == sha, f"source distribution differs at {name}"
            )
        for name in files.keys() - records.keys():
            require(
                name.startswith("mosaic_ifc.egg-info/") or name in ("PKG-INFO", "setup.cfg"),
                f"unexpected source distribution file {name}",
            )
    with zipfile.ZipFile(directory / f"{base}-py3-none-any.whl") as wheel:
        require(wheel.testzip() is None, "corrupt wheel")
        info = f"{base}.dist-info/"
        check_package(wheel.read(info + "METADATA"))
        modules = {n for n in records if n.startswith("mosaic/")}
        contents = {n for n in wheel.namelist() if not n.startswith(info)}
        require(contents == modules, f"wheel contents differ at {contents ^ modules}")
        for name in modules:
            require(hashlib.sha256(wheel.read(name)).hexdigest() == records[name], name)
        require(wheel.read(info + "licenses/LICENSE") == (ROOT / "LICENSE").read_bytes(), "license")
    print(f"Verified wheel ({len(modules)} package files) and source distribution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracked", action="store_true", help="require exact Git index coverage")
    parser.add_argument("--dist", type=Path, help="directory containing both built packages")
    args = parser.parse_args()
    records = read_manifest()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    require(project["version"] == __version__, "library version mismatch")
    print(f"MOSAIC {__version__}, verified {len(records) - 1} files")
    print(f"SHA256SUMS  {records['SHA256SUMS']}")
    if args.tracked:
        paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        tracked = set(paths.decode().rstrip("\0").split("\0"))
        diff = records.keys() ^ tracked
        require(not diff, f"Git index and manifest disagree at {diff}")
        print(f"All {len(tracked)} source and data files tracked, including SHA256SUMS")
    if args.dist:
        check_distributions(args.dist, records)


if __name__ == "__main__":
    main()
