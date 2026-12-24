"""Qualify conversion on a pinned reference in two separate environments.

Run "export" in the native environment, then "check" in a graph-only
environment. Pass the exact digest returned by export to the second command.
Additional geometries (--also) share the same weights and model selection.
"""

import argparse
import gc
import json
from importlib.util import find_spec
from pathlib import Path

import torch

from mosaic import IFCs, calculate, convert_model, identify, load_backend, validate
from validation import extended_models, replay_models
from validation.benchmark_compatibility import _compare

EXTENSIONS = {
    name + "-" + case: name
    for name, cases in extended_models.CASES.items()
    if name not in ("graph", "receiver")
    for case in cases
}
CASES = sorted(
    set(EXTENSIONS) | {key for key in replay_models.CASES if not key.endswith(".projections")}
)


def reference(key):
    if key in EXTENSIONS:
        return IFCs.load(extended_models.ROOT / (key + ".ifc.npz"))
    return replay_models.fixture(key)


def export(key, path, checkpoint):
    ref = reference(key)
    meta = ref.metadata
    if key in EXTENSIONS:
        native = extended_models.backend(EXTENSIONS[key], "cpu", checkpoint=checkpoint)
    else:
        if checkpoint is None:
            raise ValueError("provide the matching v0.5.1 checkpoint")
        selection = {
            k: meta[k]
            for k in ("head", "modal", "model_key", "species_map")
            if meta.get(k) is not None
        }
        native = load_backend(checkpoint=checkpoint, sha256=meta["sha256"], **selection)
    if native.sha256 != meta["sha256"]:
        raise ValueError("source model mismatch")
    info = convert_model(native, path, check=ref.crystal)
    return {
        "case": key,
        "native": native.name,
        "source_sha256": native.sha256,
        "portable_sha256": info["sha256"],
        "bytes": path.stat().st_size,
        "versions": info["spec"]["origin"]["versions"],
        "format": native.describe()["checkpoint_format"],
        "probes": info["max_abs"],
        "vs_native": info["native_max_abs"],
        "vs_native_ifcs": info["ifc_max_abs"],
    }


def check(args):
    if args.minimal:
        for pkg in (
            "mace",
            "sevenn",
            "chgnet",
            "nequip",
            "allegro",
            "mattersim",
            "prophet",
            "torch_geometric",
            "tace",
            "e3nn",
        ):
            if find_spec(pkg) is not None:
                raise ValueError(f"{pkg} available in graph-only check")
    if identify(args.path)["backend"] != "graph":
        raise ValueError("unrecognized portable file")
    model = load_backend(checkpoint=args.path, sha256=args.sha256, device=args.device)
    for key in [args.case, *args.also]:
        ref = reference(key)
        expected = model.spec["origin"]
        if expected["sha256"] != ref.metadata["sha256"]:
            raise ValueError("mismatched model origin")
        delta = {}
        for _ in range(args.repeat):
            fc = calculate(ref.crystal, model)
            for k, value in _compare(ref, fc, portable=True).items():
                delta[k] = max(delta.get(k, 0.0), value)
        direct = validate(fc, model)["max_abs"] if key == args.case else None
        yield {
            "case": key,
            "portable_sha256": model.sha256,
            "source_sha256": expected["sha256"],
            "device": args.device,
            "torch": torch.__version__,
            "minimal": args.minimal,
            "repeat": args.repeat,
            "engine": fc.metadata["engine"],
            "vs_reference": delta,
            "vs_portable_energy": direct,
        }
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    write = sub.add_parser("export")
    read = sub.add_parser("check")
    for p in (write, read):
        p.add_argument("case", choices=CASES)
        p.add_argument("path", type=Path)
    write.add_argument("--checkpoint", type=Path)
    read.add_argument("--sha256", required=True)
    read.add_argument("--device", default="cpu")
    read.add_argument("--minimal", action="store_true")
    read.add_argument("--repeat", type=int, default=1)
    read.add_argument("--also", choices=CASES, nargs="+", default=[])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "export":
        records = [export(args.case, args.path, args.checkpoint)]
    else:
        if args.repeat < 1:
            parser.error("--repeat must be positive")
        records = check(args)
    for record in records:
        print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
