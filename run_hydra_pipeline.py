#!/usr/bin/env python3
"""
Unified pipeline for RevTrack Hydra runs:

- sweep: run experiments (train) for a set of algorithms/seeds and parse metrics from stdout.
- best-epoch-test: given existing Hydra output dirs, pick the best epoch by validation metric,
  run one test for that checkpoint, and aggregate CSV/threshold CSV outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import os
import yaml


def validate_entrypoint(entrypoint: str) -> None:
    if not os.path.exists(entrypoint):
        raise FileNotFoundError(
            f"Entrypoint '{entrypoint}' not found. Please check your working directory."
        )
    if os.path.getsize(entrypoint) == 0:
        raise RuntimeError(
            f"Entrypoint '{entrypoint}' is empty. Training will not run."
        )


def extract_metrics(output_lines: List[str]) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    in_test_results = False

    for line in output_lines:
        if "FINAL TEST RESULTS" in line:
            in_test_results = True
            continue

        if "Model Parameters:" in line:
            match = re.search(r"Total=(\d+),\s*Trainable=(\d+)", line)
            if match:
                metrics["model_params_total"] = match.group(1)
                metrics["model_params_trainable"] = match.group(2)

        if "Inference Time:" in line:
            match = re.search(r"Inference Time:\s+([\d.]+)\s+ms", line)
            if match:
                metrics["inference_time_ms"] = match.group(1)

        if "Training Time:" in line:
            match = re.search(r"Training Time:\s+([\d.]+)", line)
            if match:
                metrics["training_time_s"] = match.group(1)

        if "Training Peak Memory:" in line:
            match = re.search(r"Training Peak Memory:\s+([\d.]+)", line)
            if match:
                metrics["training_memory_mb"] = match.group(1)

        if "Peak GPU Memory:" in line:
            match = re.search(r"Peak GPU Memory:\s+([\d.]+)\s+MB", line)
            if match:
                metrics["peak_gpu_memory_mb"] = match.group(1)

        if in_test_results:
            if "F1-Score (Illicit):" in line:
                match = re.search(r"F1-Score \(Illicit\):\s+([\d.]+)", line)
                if match:
                    metrics["f1_score"] = match.group(1)

            if "recall (Illicit):" in line:
                match = re.search(r"recall \(Illicit\):\s+([\d.]+)", line)
                if match:
                    metrics["recall"] = match.group(1)

            if "Precision (Illicit):" in line:
                match = re.search(r"Precision \(Illicit\):\s+([\d.]+)", line)
                if match:
                    metrics["precision"] = match.group(1)

            if "Accuracy:" in line:
                match = re.search(r"Accuracy:\s+([\d.]+)", line)
                if match:
                    metrics["accuracy"] = match.group(1)

            if "AUROC" in line:
                match = re.search(r"AUROC:\s+([\d.]+)", line)
                if not match:
                    match = re.search(r"AUROC\s+\([^)]+\):\s+([\d.]+)", line)
                if match:
                    metrics["auroc"] = match.group(1)

            if "PRAUC" in line:
                match = re.search(r"PRAUC:\s+([\d.]+)", line)
                if not match:
                    match = re.search(r"PRAUC\s+\([^)]+\):\s+([\d.]+)", line)
                if match:
                    metrics["prauc"] = match.group(1)

        if "final_test/inference_time_ms_per_1k" in line:
            match = re.search(
                r"final_test/inference_time_ms_per_1k\s+([\d.]+)", line
            )
            if match and "inference_time_ms" not in metrics:
                metrics["inference_time_ms"] = match.group(1)

        if "final_test/peak_gpu_memory_mb" in line:
            match = re.search(r"final_test/peak_gpu_memory_mb\s+([\d.]+)", line)
            if match and "peak_gpu_memory_mb" not in metrics:
                metrics["peak_gpu_memory_mb"] = match.group(1)

    return metrics


def write_metrics_to_file(
    output_file: str,
    algo_name: str,
    seed: int,
    metrics: Dict[str, Any],
) -> None:
    with open(output_file, "a", encoding="utf-8") as f:
        f.write(f"\n{'='*60}\n")
        f.write(f"Algorithm: {algo_name}, Seed: {seed}\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"{'-'*60}\n")

        if "model_params_total" in metrics:
            f.write(
                "Model Parameters: Total="
                f"{metrics['model_params_total']}, Trainable="
                f"{metrics['model_params_trainable']}\n"
            )

        if "inference_time_ms" in metrics:
            f.write(f"Inference Time: {metrics['inference_time_ms']} ms / 1k subgraphs\n")

        if "training_time_s" in metrics:
            f.write(f"Training Time: {metrics['training_time_s']} s\n")

        if "training_memory_mb" in metrics:
            f.write(f"Training Peak Memory: {metrics['training_memory_mb']} MB\n")

        if "peak_gpu_memory_mb" in metrics:
            f.write(f"Peak GPU Memory: {metrics['peak_gpu_memory_mb']} MB\n")

        if any(
            key in metrics
            for key in ["f1_score", "recall", "precision", "accuracy", "auroc", "prauc"]
        ):
            f.write("\nFINAL TEST RESULTS:\n")
            if "f1_score" in metrics:
                f.write(f"F1-Score (Illicit):  {metrics['f1_score']}\n")
            if "recall" in metrics:
                f.write(f"recall (Illicit):    {metrics['recall']}\n")
            if "precision" in metrics:
                f.write(f"Precision (Illicit): {metrics['precision']}\n")
            if "accuracy" in metrics:
                f.write(f"Accuracy:            {metrics['accuracy']}\n")
            if "auroc" in metrics:
                f.write(f"AUROC:               {metrics['auroc']}\n")
            if "prauc" in metrics:
                f.write(f"PRAUC:               {metrics['prauc']}\n")

        f.write(f"{'='*60}\n\n")


def run_sweep_experiments(args: argparse.Namespace) -> int:
    import os

    seeds: List[int] = args.seeds
    max_epochs: int = args.max_epochs
    output_file: str = args.output_file

    algorithms: Dict[str, str] = args.algorithms

    entrypoint = "main.py"
    validate_entrypoint(entrypoint)
    base_cmd = [sys.executable, entrypoint]

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("Experiment Metrics Log\n")
        f.write(
            f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        f.write(f"{'='*60}\n\n")

    for algo_name, algo_config in algorithms.items():
        print(f"\n{'='*50}")
        print(f"Running experiments for {algo_name} (config: {algo_config})")
        print(f"{'='*50}\n")

        for seed in seeds:
            print(f"Running {algo_name} with seed {seed}...")

            cmd = base_cmd + [
                f"name={algo_name}_seed{seed}_pos1.5",
                f"algorithm={algo_config}",
                f"seed={seed}",
                "wandb.mode=offline",
                "dataset=elliptic_robust",
                "experiment.training.early_stopping.enabled=false",
                f"experiment.training.max_epochs={max_epochs}",
                "experiment.training.max_steps=-1",
                "experiment.validation.test_during_training=false",
                "experiment.tasks=[training]",
                "experiment.training.checkpointing.save_top_k=-1",
                "experiment.training.checkpointing.every_n_epochs=1",
            ]

            try:
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    bufsize=1,
                    universal_newlines=True,
                    cwd=args.cwd,
                )

                output_lines: List[str] = []
                assert process.stdout is not None
                for line in process.stdout:
                    print(line, end="")
                    output_lines.append(line.rstrip("\n\r"))

                return_code = process.wait()
                if return_code != 0:
                    raise subprocess.CalledProcessError(return_code, cmd)

                if not output_lines:
                    raise RuntimeError(
                        f"No output captured for {algo_name} seed {seed}; run likely did not execute training."
                    )

                metrics = extract_metrics(output_lines)
                if metrics:
                    write_metrics_to_file(output_file, algo_name, seed, metrics)
                    print(f"Metrics saved to {output_file}")
                else:
                    raise RuntimeError(
                        f"No metrics extracted for {algo_name} seed {seed}; run may have exited before training/testing."
                    )

                print(f"Successfully finished {algo_name} with seed {seed}\n")
            except subprocess.CalledProcessError as e:
                print(f"Error running {algo_name} with seed {seed}: {e}\n")
                continue
            except RuntimeError as e:
                print(f"Error running {algo_name} with seed {seed}: {e}\n")
                continue
            except KeyboardInterrupt:
                print("\nInterrupted by user. Exiting...")
                return 1

    print(f"\nAll metrics have been saved to {output_file}")
    return 0


THRESHOLD_CSV_FIELDNAMES = [
    "model_name",
    "seed",
    "best_val_threshold",
    "val_f1_at_best_threshold",
    "val_precision_at_best_threshold",
    "val_recall_at_best_threshold",
    "test_f1_at_0.5",
    "test_precision_at_0.5",
    "test_recall_at_0.5",
    "test_accuracy_at_0.5",
    "test_mcc_at_0.5",
    "test_f1_at_best_threshold",
    "test_precision_at_best_threshold",
    "test_recall_at_best_threshold",
    "test_accuracy_at_best_threshold",
    "test_mcc_at_best_threshold",
    "test_prauc",
    "test_auroc",
    "delta_test_f1",
    "delta_test_precision",
    "delta_test_recall",
    "precision_at_10",
    "recall_at_10",
    "precision_at_20",
    "recall_at_20",
    "precision_at_50",
    "recall_at_50",
    "precision_at_100",
    "recall_at_100",
    "precision_at_1pct",
    "recall_at_1pct",
    "precision_at_5pct",
    "recall_at_5pct",
    "inference_time_ms_per_1k",
    "peak_gpu_memory_mb",
    "best_epoch",
    "best_val_prauc",
]


DEFAULT_RUN_DIRS = [
    "outputs/2026-03-30/15-07-04",
    "outputs/2026-03-30/15-10-31",
    "outputs/2026-03-30/15-13-58",
    "outputs/2026-03-30/15-17-25",
    "outputs/2026-03-30/15-20-53",
    
    "outputs/2026-03-30/15-24-21",
    "outputs/2026-03-30/15-27-51",
    "outputs/2026-03-30/15-31-21",
    "outputs/2026-03-30/15-34-51",
    "outputs/2026-03-30/15-38-24",

    "outputs/2026-03-30/16-18-45",
    "outputs/2026-03-30/16-22-33",
    "outputs/2026-03-30/16-26-18",
    "outputs/2026-03-30/16-30-03",
    "outputs/2026-03-30/16-33-50",

]


def parse_hydra_overrides(overrides_path: Path) -> List[str]:
    raw = yaml.safe_load(overrides_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a YAML list in {overrides_path}")
    return [str(x) for x in raw]


def fallback_overrides_from_hydra(hydra_yaml: Path) -> List[str]:
    data = yaml.safe_load(hydra_yaml.read_text(encoding="utf-8"))
    choices = data.get("hydra", {}).get("runtime", {}).get("choices", {}) or {}
    cfg_path = hydra_yaml.parent / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    name = cfg.get("name")
    seed = cfg.get("seed")
    if not all([choices.get("algorithm"), choices.get("dataset"), name, seed is not None]):
        raise ValueError(f"Cannot build overrides from {hydra_yaml}")
    return [
        f"name={name}",
        f"algorithm={choices['algorithm']}",
        f"dataset={choices['dataset']}",
        f"seed={seed}",
        "wandb.mode=offline",
    ]


def load_epoch_records(metrics_path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        records.append(json.loads(line))
    return records


def best_epoch_by_metric(
    records: List[Dict[str, Any]], metric_key: str, mode: str
) -> Tuple[int, float, int]:
    if not records:
        raise ValueError("No epoch records")
    valid = [r for r in records if metric_key in r and r[metric_key] is not None]
    if not valid:
        raise ValueError(f"No records contain {metric_key!r}")
    if mode == "max":
        best_val = max(float(r[metric_key]) for r in valid)
        candidates = [r for r in valid if float(r[metric_key]) == best_val]
        pick = min(candidates, key=lambda r: int(r["epoch"]))
    elif mode == "min":
        best_val = min(float(r[metric_key]) for r in valid)
        candidates = [r for r in valid if float(r[metric_key]) == best_val]
        pick = min(candidates, key=lambda r: int(r["epoch"]))
    else:
        raise ValueError(f"mode must be max or min, got {mode!r}")
    return int(pick["epoch"]), float(pick[metric_key]), int(pick["global_step"])


def resolve_checkpoint(run_dir: Path, epoch: int) -> Path:
    ckpt_dir = run_dir / "checkpoints"
    pattern = f"epoch={epoch}-*.ckpt"
    matches = sorted(ckpt_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No checkpoint matching {ckpt_dir}/{pattern}")
    if len(matches) > 1:
        raise RuntimeError(f"Ambiguous checkpoints for epoch {epoch}: {matches}")
    return matches[0]


def read_training_metadata(run_dir: Path) -> Tuple[str, int]:
    hydra_dir = run_dir / ".hydra"
    cfg = yaml.safe_load((hydra_dir / "config.yaml").read_text(encoding="utf-8"))
    seed = cfg.get("seed")
    if seed is None:
        raise ValueError(f"No seed in {hydra_dir / 'config.yaml'}")
    hydra_yaml = hydra_dir / "hydra.yaml"
    choices: Dict[str, Any] = {}
    if hydra_yaml.is_file():
        data = yaml.safe_load(hydra_yaml.read_text(encoding="utf-8"))
        choices = data.get("hydra", {}).get("runtime", {}).get("choices", {}) or {}
    algorithm = choices.get("algorithm")
    if not algorithm:
        raise ValueError(f"No algorithm in {hydra_yaml} choices")
    return str(algorithm), int(seed)


def build_test_argv(
    run_dir: Path,
    load_ckpt: Path,
    best_epoch: int,
    base_name: Optional[str],
) -> List[str]:
    hydra_dir = run_dir / ".hydra"
    overrides_path = hydra_dir / "overrides.yaml"
    if overrides_path.is_file():
        olist = parse_hydra_overrides(overrides_path)
    else:
        olist = fallback_overrides_from_hydra(hydra_dir / "hydra.yaml")

    filtered: List[str] = []
    orig_name: Optional[str] = None
    for item in olist:
        if "=" not in item:
            filtered.append(item)
            continue
        key, _, _val = item.partition("=")
        key = key.strip()
        if key == "experiment.tasks":
            continue
        if key == "name":
            orig_name = item.split("=", 1)[1].strip()
            continue
        filtered.append(item)

    name = base_name or orig_name
    if not name:
        cfg = yaml.safe_load((hydra_dir / "config.yaml").read_text(encoding="utf-8"))
        name = cfg.get("name") or f"run_{run_dir.name}"
    test_name = f"{name}_bestEp{best_epoch}_test"

    ckpt_path = str(load_ckpt.resolve()).replace("'", "\\'")
    load_arg = (
        f"load='{ckpt_path}'" if "=" in ckpt_path else f"load={ckpt_path}"
    )

    out = filtered + [
        f"name={test_name}",
        load_arg,
        "experiment.tasks=[test]",
    ]
    return out



def parse_threshold_summary_csv_path(
    out_lines: List[str], project_root: Path
) -> Optional[Path]:
    for line in out_lines:
        if "Threshold summary CSV:" not in line:
            continue
        part = line.split("Threshold summary CSV:", 1)[-1].strip()
        p = Path(part)
        if not p.is_absolute():
            p = (project_root / p).resolve()
        else:
            p = p.resolve()
        if p.is_file():
            return p
    return None


def find_latest_outputs_threshold_csv(project_root: Path) -> Optional[Path]:
    paths: List[Path] = []
    for pattern in (
        "outputs/*/*/per_run_threshold_summary.csv",
        "outputs/*/*/best_epoch_test_summary_with_threshold.csv",
    ):
        paths.extend(project_root.glob(pattern))
    if not paths:
        return None
    return max(paths, key=lambda p: p.stat().st_mtime)


def append_aggregate_threshold_csv(
    dest: Path, source_csv: Path, fieldnames: List[str],
    extra: Optional[Dict[str, str]] = None,
) -> None:
    if source_csv.resolve() == dest.resolve():
        raise ValueError(
            "Per-run threshold CSV path equals aggregate path; refusing to read-append the same file. "
            "Ensure SubgraphAlgo writes under outputs/<date>/<time>/ (absolute path in log)."
        )
    with source_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    src = rows[0]
    row = {k: str(src.get(k, "")) for k in fieldnames}
    if extra:
        row.update(extra)

    write_header = not dest.exists() or dest.stat().st_size == 0
    mode = "a" if not write_header else "w"
    with dest.open(mode, encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow(row)


def append_aggregate_threshold_csv_safe(
    dest: Path, source_csv: Path, fieldnames: List[str],
    extra: Optional[Dict[str, str]] = None,
) -> None:
    """
    Append one row into dest CSV, with header guard.

    If dest already exists with an older header, we will append using the existing
    header to avoid breaking column alignment.
    """
    if source_csv.resolve() == dest.resolve():
        raise ValueError("Per-run threshold CSV path equals aggregate path; refusing self-append.")

    with source_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    src = rows[0]

    existing_header: Optional[List[str]] = None
    if dest.exists() and dest.stat().st_size > 0:
        with dest.open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            try:
                existing_header = next(reader)
            except StopIteration:
                existing_header = None

    write_fieldnames = existing_header or fieldnames
    row_out = {k: str(src.get(k, "")) for k in write_fieldnames}
    if extra:
        row_out.update(extra)

    write_header = not dest.exists() or dest.stat().st_size == 0
    mode = "a" if not write_header else "w"
    with dest.open(mode, encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=write_fieldnames, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow(row_out)


def append_threshold_summary_row(
    project_root: Path,
    source_csv: Path,
    train_run_dir: str,
    dest_path: Path,
) -> None:
    """
    Append one row from a single-run Hydra best_epoch_test_summary_with_threshold.csv
    into the project-level aggregate (create header on first write; never truncate).
    Adds column train_run_dir (training output folder) for disambiguation.
    """
    if not source_csv.is_file():
        print(f"(threshold aggregate) skip: file not found {source_csv}", file=sys.stderr)
        return
    with source_csv.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames_in = reader.fieldnames
        rows = list(reader)
    if not rows or not fieldnames_in:
        print(f"(threshold aggregate) skip: empty {source_csv}", file=sys.stderr)
        return
    row = dict(rows[0])
    extra = "train_run_dir"
    fieldnames = list(fieldnames_in)
    if extra not in fieldnames:
        fieldnames.append(extra)
    row[extra] = train_run_dir

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not dest_path.is_file() or dest_path.stat().st_size == 0
    with dest_path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerow(row)
    print(f"Appended row to {dest_path}")


def best_epoch_test_pipeline(args: argparse.Namespace) -> int:
    project_root: Path = args.project_root.resolve()
    main_py = project_root / "main.py"
    if not main_py.is_file():
        print(f"main.py not found under {project_root}", file=sys.stderr)
        return 1

    summary_rows: List[Dict[str, Any]] = []

    threshold_aggregate_path: Optional[Path] = None
    if not args.no_threshold_summary_append:
        threshold_aggregate_path = (
            args.threshold_summary_csv.resolve()
            if args.threshold_summary_csv is not None
            else (project_root / "best_epoch_test_summary_with_threshold.csv").resolve()
        )

    for rel in args.runs:
        run_dir = (project_root / rel).resolve() if not Path(rel).is_absolute() else Path(rel)
        metrics_path = run_dir / "epoch_metrics.jsonl"
        if not metrics_path.is_file():
            print(f"Skip (no epoch_metrics.jsonl): {run_dir}", file=sys.stderr)
            continue

        try:
            records = load_epoch_records(metrics_path)
            epoch, metric_val, step = best_epoch_by_metric(records, args.metric, args.mode)
            ckpt = resolve_checkpoint(run_dir, epoch)
        except (ValueError, FileNotFoundError, RuntimeError) as e:
            print(f"Error for {run_dir}: {e}", file=sys.stderr)
            return 1

        try:
            algorithm, seed = read_training_metadata(run_dir)
        except (ValueError, KeyError, OSError) as e:
            print(f"Error reading metadata for {run_dir}: {e}", file=sys.stderr)
            return 1

        safe_dir = project_root / "tmp_eval_ckpts"
        safe_name = f"{run_dir.name}_{algorithm}_seed{seed}_best{epoch}.ckpt"
        safe_ckpt_path = safe_dir / safe_name

        load_for_hydra = ckpt
        if not args.dry_run:
            safe_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ckpt, safe_ckpt_path)
            load_for_hydra = safe_ckpt_path

        extra = build_test_argv(run_dir, load_for_hydra, epoch, base_name=None)
        cmd = [sys.executable, str(main_py), *extra]

        row = {
            "run_dir": str(run_dir),
            "best_epoch": epoch,
            "global_step": step,
            "metric": args.metric,
            "metric_value": metric_val,
            "checkpoint": str(ckpt.resolve()),
            "command": cmd,
        }
        summary_rows.append(row)

        print(f"\n=== {run_dir.name} ===")
        print(f"Best epoch (by {args.mode} {args.metric}): {epoch} ({args.metric}={metric_val})")
        print(f"Checkpoint: {ckpt}")
        if not args.dry_run:
            print(f"Safe copy (load=): {safe_ckpt_path}")
        print("Command:", " ".join(cmd))

        if args.dry_run:
            continue

        proc = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding="utf-8",
        )
        assert proc.stdout is not None
        out_lines: List[str] = []
        for line in proc.stdout:
            print(line, end="")
            out_lines.append(line.rstrip("\n\r"))
        proc.wait()
        rc = proc.returncode
        if rc is None:
            rc = 1

        row["returncode"] = rc
        if rc == 0:
            extra_inject = {
                "best_epoch": str(epoch),
                "best_val_prauc": f"{metric_val:.6f}",
            }
            if threshold_aggregate_path is not None:
                thr_src = parse_threshold_summary_csv_path(out_lines, project_root)
                if thr_src is None or thr_src.resolve() == threshold_aggregate_path.resolve():
                    fallback = find_latest_outputs_threshold_csv(project_root)
                    if fallback is not None and fallback.resolve() != threshold_aggregate_path.resolve():
                        thr_src = fallback
                        print(f"(threshold aggregate) using latest run file: {thr_src}", file=sys.stderr)
                    else:
                        thr_src = None
                if thr_src is not None:
                    try:
                        append_aggregate_threshold_csv(
                            threshold_aggregate_path, thr_src, THRESHOLD_CSV_FIELDNAMES,
                            extra=extra_inject,
                        )
                        print(f"Appended threshold row to {threshold_aggregate_path}", file=sys.stderr)
                    except (OSError, ValueError) as e:
                        print(f"Warning: could not append threshold CSV: {e}", file=sys.stderr)

        else:
            print(f"main.py failed with exit code {rc}", file=sys.stderr)

        if rc != 0:
            if args.summary:
                args.summary.write_text(
                    json.dumps(summary_rows, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            return rc

    if args.summary and summary_rows:
        args.summary.write_text(
            json.dumps(summary_rows, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nWrote JSON summary to {args.summary}")

    return 0


def parse_algorithm_list(items: List[str]) -> Dict[str, str]:
    # items are "name:config"
    out: Dict[str, str] = {}
    for it in items:
        if ":" not in it:
            raise ValueError(f"Invalid --algorithms entry: {it!r} (expected name:config)")
        name, cfg = it.split(":", 1)
        out[name.strip()] = cfg.strip()
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    p_sweep = subparsers.add_parser("sweep", help="Run training sweep and parse metrics from stdout.")
    p_sweep.add_argument(
        "--cwd",
        type=str,
        default=str(Path(__file__).resolve().parent),
        help="Working directory for executing main.py",
    )
    p_sweep.add_argument(
        "--seeds",
        nargs="*",
        type=int,
        default=[8888, 2024, 1024, 123, 42],
    )
    p_sweep.add_argument("--max-epochs", type=int, default=50)
    p_sweep.add_argument(
        "--output-file",
        type=str,
        default="experiment_metrics-all-jiashuchuzhi.txt",
    )
    p_sweep.add_argument(
        "--algorithms",
        nargs="*",
        default=["ToBIN:sabin", "RevClassify-BP:bipartite_gnn", "RevClassify-DS:deepsets"],
        help="List of name:config pairs",
    )

    p_best = subparsers.add_parser(
        "best-epoch-test",
        help="Pick best epoch from each run dir, run one test, and aggregate CSVs.",
    )
    p_best.add_argument(
        "runs",
        nargs="*",
        default=DEFAULT_RUN_DIRS,
        help="Hydra output directories (default: last few 2026-03-30 runs)",
    )
    p_best.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="RevTrack project root (main.py directory)",
    )
    p_best.add_argument("--metric", default="validation/prauc", help="Metric key in epoch_metrics.jsonl")
    p_best.add_argument(
        "--mode",
        choices=("max", "min"),
        default="max",
        help="Whether best is max or min of the metric",
    )
    p_best.add_argument("--dry-run", action="store_true", help="Only print commands; do not run tests.")
    p_best.add_argument("--summary", type=Path, default=None, help="Write JSON summary to this path")
    p_best.add_argument(
        "--threshold-summary-csv",
        type=Path,
        default=None,
        help="Append threshold-tuning rows to this file (default: <project-root>/best_epoch_test_summary_with_threshold.csv).",
    )
    p_best.add_argument(
        "--no-threshold-summary-append",
        action="store_true",
        help="Do not append to best_epoch_test_summary_with_threshold.csv after each test",
    )

    args = parser.parse_args(argv)
    if args.cmd == "sweep":
        args.algorithms = parse_algorithm_list(args.algorithms)
        return run_sweep_experiments(args)

    return best_epoch_test_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())

