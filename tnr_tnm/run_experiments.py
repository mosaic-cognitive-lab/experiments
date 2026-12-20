#!/usr/bin/env python3
"""Run deterministic TNR/TNM experiments and write results.json + results.md.

Examples (run from this tnr_tnm folder, or prefix the path from the repo root):
    python run_experiments.py
    python run_experiments.py --task tnr --seed 3
    python run_experiments.py --task tnm --quiet
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from tnm import tnm_forgetting_task, tnm_prediction_task  # noqa: E402
from tnr import tnr_capacity_task, tnr_gating_task  # noqa: E402

DEFAULT_SEEDS = (0, 1, 2, 3, 4)


def use_color(stream=None, no_color: bool = False) -> bool:
    """ANSI color only on a real terminal (or FORCE_COLOR=1); NO_COLOR always wins."""
    if no_color or "NO_COLOR" in os.environ:
        return False
    if os.environ.get("FORCE_COLOR", "") not in ("", "0"):
        return True
    if os.environ.get("TERM") == "dumb":
        return False
    target = stream if stream is not None else sys.stdout
    isatty = getattr(target, "isatty", None)
    return bool(isatty and isatty())


def _paint(text: str, code: str, color: bool) -> str:
    return f"\x1b[{code}m{text}\x1b[0m" if color else text


def _non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"seed must be a whole number, got {value!r}; try --seed 3"
        ) from exc
    if number < 0:
        raise argparse.ArgumentTypeError(
            f"seed must be 0 or greater, got {number}; try --seed 3"
        )
    return number


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_all(seeds: tuple[int, ...] = DEFAULT_SEEDS, task: str = "all") -> dict:
    result: dict = {"seeds": list(seeds), "task": task}
    if task in ("all", "tnr"):
        capacity_runs = [tnr_capacity_task(seed) for seed in seeds]
        by_slots: dict[int, dict] = {}
        for run in capacity_runs:
            for row in run["rows"]:
                slot = row["slots"]
                item = by_slots.setdefault(
                    slot,
                    {
                        "slots": slot,
                        "dim": run["dim"],
                        "capacity_accuracy": [],
                        "overload_accuracy": [],
                        "footprint_bytes": row["footprint_bytes"],
                    },
                )
                item["capacity_accuracy"].append(row["capacity_accuracy"])
                item["overload_accuracy"].append(row["overload_accuracy"])
        capacity_summary = []
        for slot in sorted(by_slots):
            item = by_slots[slot]
            capacity_summary.append(
                {
                    "slots": slot,
                    "dim": item["dim"],
                    "capacity_accuracy_mean": _mean(item["capacity_accuracy"]),
                    "overload_accuracy_mean": _mean(item["overload_accuracy"]),
                    "footprint_bytes": item["footprint_bytes"],
                }
            )
        gate_runs = [tnr_gating_task(seed) for seed in seeds]
        result["tnr_capacity"] = capacity_summary
        result["tnr_gating"] = {
            "seeds": [run["seed"] for run in gate_runs],
            "targets": gate_runs[0]["targets"],
            "dim": gate_runs[0]["dim"],
            "protected_gate": gate_runs[0]["protected_gate"],
            "protected_accuracy_mean": _mean([run["protected_accuracy"] for run in gate_runs]),
            "ungated_gate": gate_runs[0]["ungated_gate"],
            "ungated_accuracy_mean": _mean([run["ungated_accuracy"] for run in gate_runs]),
            "footprint_bytes": gate_runs[0]["footprint_bytes"],
        }
    if task in ("all", "tnm"):
        prediction_runs = [tnm_prediction_task(seed) for seed in seeds]
        result["tnm_prediction"] = {
            "seeds": [run["seed"] for run in prediction_runs],
            "vocab": prediction_runs[0]["vocab"],
            "train_sequences": prediction_runs[0]["train_sequences"],
            "test_sequences": prediction_runs[0]["test_sequences"],
            "length": prediction_runs[0]["length"],
            "accuracy_mean": _mean([run["accuracy"] for run in prediction_runs]),
            "accuracy_min": min(run["accuracy"] for run in prediction_runs),
            "accuracy_max": max(run["accuracy"] for run in prediction_runs),
            "uniform_baseline": prediction_runs[0]["uniform_baseline"],
            "entries_mean": _mean([float(run["entries"]) for run in prediction_runs]),
            "density_mean": _mean([run["density"] for run in prediction_runs]),
            "logical_bytes_mean": _mean([float(run["logical_bytes"]) for run in prediction_runs]),
            "dense_bytes": prediction_runs[0]["dense_bytes"],
        }
        forgetting_runs = [tnm_forgetting_task(seed) for seed in seeds]
        forgetting_summary = {}
        for run in forgetting_runs:
            for row in run["rows"]:
                key = f"decay_{row['decay']}"
                bucket = forgetting_summary.setdefault(
                    key,
                    {"decay": row["decay"], "series": {}},
                )
                point = bucket["series"].setdefault(
                    row["step"],
                    {"retained_mass": [], "entries": [], "accuracy": []},
                )
                point["retained_mass"].append(row["retained_mass"])
                point["entries"].append(row["entries"])
                point["accuracy"].append(row["accuracy"])
        forgetting_rows = []
        for key in sorted(forgetting_summary):
            bucket = forgetting_summary[key]
            for step in sorted(bucket["series"]):
                point = bucket["series"][step]
                forgetting_rows.append(
                    {
                        "decay": bucket["decay"],
                        "step": step,
                        "retained_mass_mean": _mean(point["retained_mass"]),
                        "entries_mean": _mean([float(v) for v in point["entries"]]),
                        "accuracy_mean": _mean(point["accuracy"]),
                    }
                )
        result["tnm_forgetting"] = {
            "seeds": [run["seed"] for run in forgetting_runs],
            "vocab": forgetting_runs[0]["vocab"],
            "epochs": forgetting_runs[0]["epochs"],
            "initial_accuracy_mean": _mean([run["initial_accuracy"] for run in forgetting_runs]),
            "rows": forgetting_rows,
        }
    return result


def render_digest(result: dict, color: bool = False) -> str:
    """Compact one-screen summary for terminals and READMEs."""
    header = f"TNR/TNM digest (seeds: {', '.join(str(seed) for seed in result['seeds'])}; task: {result['task']})"
    lines = [_paint(header, "1", color)]

    def row(label: str, value: str) -> str:
        padded = f"  {label:<19}: "
        return f"{_paint(padded, '1;36', color)}{value}"

    if "tnr_capacity" in result:
        capacity = ", ".join(
            f"{row['slots']} slots={row['capacity_accuracy_mean']:.3f}"
            for row in result["tnr_capacity"]
        )
        overload = result["tnr_capacity"][0]["overload_accuracy_mean"]
        gate = result["tnr_gating"]
        lines.append(row("TNR capacity recall", f"{capacity} (overload 2x={overload:.3f})"))
        lines.append(
            row(
                "TNR gating",
                f"protected={gate['protected_accuracy_mean']:.3f} "
                f"vs ungated={gate['ungated_accuracy_mean']:.3f} "
                f"({gate['footprint_bytes']} B for {gate['targets']}x{gate['dim']})",
            )
        )
    if "tnm_prediction" in result:
        prediction = result["tnm_prediction"]
        forgetting = result["tnm_forgetting"]
        lines.append(
            row(
                "TNM prediction",
                f"accuracy={prediction['accuracy_mean']:.3f} "
                f"(min {prediction['accuracy_min']:.3f}, max {prediction['accuracy_max']:.3f}) "
                f"vs uniform={prediction['uniform_baseline']:.4f}",
            )
        )
        lines.append(
            row(
                "TNM sparsity",
                f"{prediction['entries_mean']:.1f}/{prediction['vocab'] ** 2} entries, "
                f"{prediction['logical_bytes_mean']:.0f} B sparse vs {prediction['dense_bytes']} B dense",
            )
        )
        lines.append(
            row(
                "TNM forgetting",
                f"initial accuracy={forgetting['initial_accuracy_mean']:.3f}, "
                f"decay 0.75 vs 0.95 over {forgetting['epochs']} epochs",
            )
        )
    return "\n".join(lines)


def render_markdown(result: dict) -> str:
    lines = ["# TNR / TNM experiment results", ""]
    lines.append(
        "Deterministic reference models on seeded synthetic tasks. "
        f"Seeds: {', '.join(str(seed) for seed in result['seeds'])}. "
        f"Task filter: `{result['task']}`."
    )
    lines.append("")
    digest = render_digest(result).splitlines()
    if len(digest) > 1:
        lines += ["## At a glance", ""]
        for item in digest[1:]:
            lines.append(f"- {item.strip()}")
        lines.append("")
    if "tnr_capacity" in result:
        lines += ["## TNR task 1: delayed recall capacity", ""]
        lines += ["| slots | dim | capacity accuracy | overload (2x) accuracy | footprint bytes |"]
        lines += ["|---:|---:|---:|---:|---:|"]
        for row in result["tnr_capacity"]:
            lines.append(
                f"| {row['slots']} | {row['dim']} | {row['capacity_accuracy_mean']:.3f} | "
                f"{row['overload_accuracy_mean']:.3f} | {row['footprint_bytes']} |"
            )
        lines += ["", "## TNR task 2: gated distractor writes", ""]
        gate = result["tnr_gating"]
        lines += ["| write gate | target accuracy |", "|---:|---:|"]
        lines.append(f"| {gate['protected_gate']} (protected) | {gate['protected_accuracy_mean']:.3f} |")
        lines.append(f"| {gate['ungated_gate']} (ungated) | {gate['ungated_accuracy_mean']:.3f} |")
        lines += ["", f"Footprint: {gate['footprint_bytes']} bytes for {gate['targets']} slots x {gate['dim']} dims (float32 matrix + gates + occupancy).", ""]
    if "tnm_prediction" in result:
        prediction = result["tnm_prediction"]
        lines += ["## TNM task 1: sequence prediction", ""]
        lines += [
            f"- vocab: {prediction['vocab']}",
            f"- train sequences: {prediction['train_sequences']} x {prediction['length']} tokens",
            f"- test sequences: {prediction['test_sequences']} x {prediction['length']} tokens",
            f"- accuracy: {prediction['accuracy_mean']:.3f} (min {prediction['accuracy_min']:.3f}, max {prediction['accuracy_max']:.3f})",
            f"- uniform baseline: {prediction['uniform_baseline']:.4f}",
            f"- sparse entries: {prediction['entries_mean']:.1f} of {prediction['vocab'] ** 2} possible (density {prediction['density_mean']:.3f})",
            f"- logical footprint: {prediction['logical_bytes_mean']:.0f} bytes sparse vs {prediction['dense_bytes']} bytes dense",
            "",
        ]
        forgetting = result["tnm_forgetting"]
        lines += ["## TNM task 2: forgetting curve", ""]
        lines += [
            f"Vocab {forgetting['vocab']}, {forgetting['epochs']} training epochs, "
            f"initial accuracy {forgetting['initial_accuracy_mean']:.3f}. Decay applied with prune threshold 0.03.",
            "",
        ]
        lines += ["| decay | step | retained mass | entries | accuracy |", "|---:|---:|---:|---:|---:|"]
        for row in forgetting["rows"]:
            lines.append(
                f"| {row['decay']:.2f} | {row['step']} | {row['retained_mass_mean']:.4f} | "
                f"{row['entries_mean']:.1f} | {row['accuracy_mean']:.3f} |"
            )
        lines.append("")
    lines += [
        "## Scope limit",
        "",
        "These are small reference models for Phase 2B (gated slot matrix + sparse "
        "transition memory), not trained neural networks or TinyML. Logical footprint "
        "excludes Python interpreter/dict overhead; TNR counts numpy array bytes and "
        "TNM counts 4-byte token id + 4-byte float weight per sparse entry.",
        "",
    ]
    return "\n".join(lines)


EXAMPLES = """Examples:
  (run from this tnr_tnm folder, or prefix the path from the repo root)
  python run_experiments.py
  python run_experiments.py --task tnr --seed 3
  python run_experiments.py --format digest
  python run_experiments.py --task tnm --format json --quiet
  python run_experiments.py --no-color --format digest
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic TNR/TNM experiments and write results.json + results.md.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--task",
        choices=("all", "tnr", "tnm"),
        default="all",
        help="which module to run (default: all)",
    )
    parser.add_argument(
        "--seed",
        type=_non_negative_int,
        default=None,
        help="run one seed instead of the default seeds 0..4 (whole number >= 0)",
    )
    parser.add_argument("--json-out", type=Path, default=HERE / "results.json", help="JSON output path")
    parser.add_argument("--md-out", type=Path, default=HERE / "results.md", help="Markdown output path")
    parser.add_argument("--quiet", action="store_true", help="do not print the summary table to stdout")
    parser.add_argument(
        "--format",
        choices=("markdown", "digest", "json"),
        default="markdown",
        help="stdout format: full markdown (default), compact digest, or JSON",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="plain digest output even on a terminal (NO_COLOR=1 also disables color)",
    )
    args = parser.parse_args(argv)

    seeds = DEFAULT_SEEDS if args.seed is None else (args.seed,)
    result = run_all(seeds, args.task)
    markdown = render_markdown(result)
    try:
        args.json_out.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        args.md_out.write_text(markdown, encoding="utf-8")
    except OSError as exc:
        print(f"error: cannot write results: {exc}", file=sys.stderr)
        print(
            "fix: pass writable paths with --json-out <file> and --md-out <file>, "
            "or create the parent folder first",
            file=sys.stderr,
        )
        return 2
    if not args.quiet:
        color = use_color(no_color=args.no_color)
        if args.format == "digest":
            print(render_digest(result, color=color))
        elif args.format == "json":
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            print(markdown)
        print(f"Wrote {args.json_out} and {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
