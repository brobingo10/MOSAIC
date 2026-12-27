"""Audit and summarize fresh 0,1,2,3 reference/candidate/candidate/reference arms.

Inputs are directories written by release_bench.py. No ML framework required.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median

MIB = 1024**2
STOCK = "0.6.1"
RC = "0.7.0rc1"


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(folder, candidate_version=RC):
    """Reject interrupted or heterogeneous arms, including failed warmups."""
    data = {}
    identity = None
    for arm, version in enumerate((STOCK, candidate_version, candidate_version, STOCK)):
        path = folder / str(arm)
        model = load(path / "model.json")
        ident = tuple(
            model.get(k)
            for k in (
                "task",
                "numpy",
                "torch",
                "device",
                "threads",
                "repeats",
                "warmups",
                "trusted",
                "aggregate",
            )
        ) + tuple(
            model["model"].get(k)
            for k in ("sha256", "head", "modal", "model", "convention", "cutoff_A", "layers")
        )
        if identity is None:
            identity = ident
        if ident != identity or model["version"] != version:
            raise ValueError(f"incompatible arm {path}")
        inputs = set()
        for line in (path / "samples.jsonl").read_text().splitlines():
            t = json.loads(line)
            k = t["case"]
            seen = data.setdefault(k, [[] for _ in range(4)])[arm]
            if t["trial"] != len(seen) or t["warmup"] != (len(seen) < model["warmups"]):
                raise ValueError(f"trial order {path}/{k}")
            tasks = t["builds"] or [t["spectrum"]]
            if len(tasks) != (3 if model["task"] == "cache" else 1):
                raise ValueError("incomplete trial")
            for r in tasks:
                if not math.isfinite(r["ms"]) or r["ms"] <= 0:
                    raise ValueError("nonpositive duration")
                errors = r.get("errors", {"nu2": r.get("nu2")})
                if not all(math.isfinite(x) and 0 <= x < 1e-8 for x in errors.values()):
                    raise ValueError("numerical gate failed")
                if not 0 <= r["nu_THz"] < (2e-6 if model["task"] in ("cache", "spectra") else 0.02):
                    raise ValueError("frequency gate failed")
                if "archive" in r:
                    if r["missing"] or r["extra"] or digest(path / r["archive"]) != r["sha256"]:
                        raise ValueError(f"IFC labels or archive digest {path}")
                else:
                    if not (path / f"{k}-spectrum-{len(seen)}.npy").exists():
                        raise ValueError("missing spectrum")
            seen.append(t)
            inputs.add(k)
        if not inputs or inputs != data.keys():
            raise ValueError("case mismatch")
    for k, arms in data.items():
        if any(len(a) != model["warmups"] + model["repeats"] for a in arms):
            raise ValueError(f"incomplete arms {k}")
        yield summarize(folder, model, k, arms)


def summarize(folder, model, key, arms):
    row = {
        "run": folder.name,
        "case": key,
        "device": model["device"],
        "model": model["model"].get("model", model["model"].get("backend", "")),
        "task": model["task"],
        "samples_per_version": 2 * model["repeats"],
        "warmups_per_arm": model["warmups"],
    }
    for prefix, order in [("old", (0, 3)), ("rc", (1, 2))]:
        trials = [t for i in order for t in arms[i] if not t["warmup"]]
        work = [t["builds"] or [t["spectrum"]] for t in trials]
        runs = [r for w in work for r in w]
        setup = [t["attachment"] for t in trials if "attachment" in t]
        times = [sum(r["ms"] for r in w) for w in work]
        total = [
            d + t.get("attachment", {}).get("ms", 0.0) for t, d in zip(trials, times, strict=True)
        ]
        stats = {
            "engine": "+".join(sorted({r["engine"] for r in runs})),
            "ms": median(times),
            "min_ms": min(times),
            "max_ms": max(times),
            "rss_mib": max(r["rss_kib"] for r in runs + setup) / 1024,
            "allocated_mib": max(r.get("allocated", 0) for r in runs + setup) / MIB,
            "reserved_mib": max(r.get("reserved", 0) for r in runs + setup) / MIB,
            "temporary_mib": max(r.get("temporary", 0) for r in runs + setup) / MIB,
            "total_ms": median(total),
        }
        row.update({prefix + "_" + k: v for k, v in stats.items()})
    plans = load(folder / "1" / (key + "-plan.json"))
    row.update(
        fallback=plans.get("acceleration_fallback", ""),
        speedup=row["old_ms"] / row["rc_ms"],
        including_setup=row["old_ms"] / row["rc_total_ms"],
        attachment_ms=median(x["ms"] for x in setup) if setup else 0.0,
        first_ms=median(w[0]["ms"] for w in work),
        last_ms=median(w[-1]["ms"] for w in work),
        payload_mib=max(r.get("cache", {}).get("payload_bytes", 0) for r in runs) / MIB,
        max_nu_THz=max(x["nu_THz"] for x in runs),
        blocks=max(x.get("blocks", 0) for x in runs),
        missing=sum(x.get("missing", 0) for x in runs),
        extra=sum(x.get("extra", 0) for x in runs),
    )
    for k in ("energy", "force", "ifc", "asr", "reciprocity", "cell", "position", "nu2"):
        row["max_" + k] = max(r.get("errors", r).get(k, 0.0) for r in runs)
    row["max_all"] = max(max(r.get("errors", {"nu2": r.get("nu2")}).values()) for r in runs)
    row["old_reader"] = (folder / "3/compatibility.json").is_file()
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument(
        "--candidate-version",
        choices=(RC, "0.7.0rc2", "0.7.0"),
        default=RC,
        help="required version for both candidate arms (default rc1 for the archived study)",
    )
    a = p.parse_args()
    rows = [row for folder in a.folders for row in read(folder, a.candidate_version)]
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main()
