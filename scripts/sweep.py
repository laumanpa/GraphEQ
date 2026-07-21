#!/usr/bin/env python3
"""CLI: train and evaluate a sweep of configurations.

A sweep is a YAML file declaring a list of trials.  Each trial has a name
and a set of training-config overrides (which keys mirror configs/default.yaml).
The orchestrator trains each trial, evaluates it on a held-out dataset,
optionally runs a real-data spot-check, and writes a master report.

Usage
-----
::

    # Phase 1: 8 plugin ablations
    python scripts/sweep.py --config configs/sweep_phase1.yaml

    # Phase 2: 12 random-search hyperparameter trials
    python scripts/sweep.py --config configs/sweep_phase2.yaml

    # Phase 3: real-data validation of the top-N from a previous phase
    python scripts/sweep.py --config configs/sweep_phase3.yaml

Each trial gets its own subdirectory under ``sweep.out_dir/<trial.name>/``.
Trials that already finished are skipped on re-run (resumable).  A
``sweep_results.json`` and ``sweep_report.md`` are written at the end.

Sweep-spec schema
-----------------
::

    sweep:
      out_dir: ./sweeps/phase1
      base_config: configs/default.yaml      # inherited by every trial
      dataset_dir: ./dataset_v4              # required if not in base_config
      val_dataset_dir: ./dataset_v4_val      # for evaluation; falls back to dataset_dir
      epochs: 30                             # global override
      device: auto
      seed: 0
      jobs: 1                                # parallel processes (>=1)
      objective: combined                    # which metric to rank by

      # Optional: real-data spot-check on the top-N trials
      spotcheck:
        enabled: false
        top_n: 3
        sds_root: /home/.../data_copy
        inventory: "/home/.../metadata2/*.xml"
        start: 2018-01-13T04:00:00
        end:   2018-01-13T05:30:00
        catalogs:
          - "dlf:/home/.../DLF_all.dat"
        match_tol_s: 10.0
        threshold_from_eval: true            # use evaluate.py threshold

    trials:
      - name: baseline
        overrides:
          features: {edge: [geodesic]}
          model: {heads: [{name: classify}, {name: p_onset}]}
      - name: coherence
        overrides:
          features: {edge: [geodesic, coherence_cc]}
      # ... etc.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import datetime
import json
import os
import queue
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import yaml

from grapheq._config import load as load_yaml


# ---------------------------------------------------------------------------
# Trial config materialisation
# ---------------------------------------------------------------------------

def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursive dict merge; override wins on leaf collision.  Lists are
    replaced wholesale (not concatenated) because the meaningful unit in
    our config is a list (e.g. edge features, heads, loss_terms)."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if (k in out and isinstance(out[k], dict) and isinstance(v, dict)):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _materialise_trial_config(sweep_cfg: Dict, trial: Dict) -> Dict:
    """Combine sweep-level defaults + base_config + trial overrides into a
    single training config dict, ready to be written as the trial's YAML."""
    base_path = sweep_cfg.get("base_config")
    base = load_yaml(base_path) if base_path and os.path.exists(base_path) else {}

    # Sweep-level overrides applied to every trial
    sweep_overrides: Dict[str, Any] = {}
    if "dataset_dir" in sweep_cfg:
        sweep_overrides.setdefault("dataset", {})["dir"] = sweep_cfg["dataset_dir"]
    if "epochs" in sweep_cfg:
        sweep_overrides.setdefault("training", {})["epochs"] = sweep_cfg["epochs"]
    if "device" in sweep_cfg:
        sweep_overrides["device"] = sweep_cfg["device"]
    if "seed" in sweep_cfg:
        sweep_overrides.setdefault("training", {})["seed"] = sweep_cfg["seed"]

    merged = _deep_merge(base, sweep_overrides)
    merged = _deep_merge(merged, trial.get("overrides", {}))
    return merged


# ---------------------------------------------------------------------------
# Individual trial execution (single subprocess)
# ---------------------------------------------------------------------------

def _train_one(trial_dir: str, trial_config_path: str, ckpt_path: str,
                python: str, gpu_id: int = 0) -> Tuple[bool, str]:
    """Run training as a subprocess so each trial is fully isolated.

    Subprocess isolation costs us ~1s of Python startup overhead per trial
    but buys us crash-resistance (OOM in one trial doesn't kill the sweep)
    and clean memory state (no stale CUDA caches across trials).
    """
    cmd = [python, os.path.join(os.path.dirname(__file__), "train.py"),
           "--config", trial_config_path, "--out", ckpt_path]
    log_path = os.path.join(trial_dir, "train.log")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)}
    with open(log_path, "w") as logf:
        try:
            subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT,
                           check=True, env=env)
        except subprocess.CalledProcessError as e:
            return False, f"training failed (exit {e.returncode}); see {log_path}"
    return True, "ok"


def _evaluate_one(trial_dir: str, ckpt_path: str, val_dataset_dir: str,
                   target_fpr: float, python: str, gpu_id: int = 0) -> Tuple[bool, str]:
    """Run evaluate.py on the trained checkpoint.

    Always passes --include-picks --include-mdn-class: cheap when the
    checkpoint has neither head (evaluate_one just records "unavailable"),
    and required for trials that vary pick_sequence/source_physics/
    stf_params/mdn_posterior to be ranked on what they actually changed
    (see _objective_score's pick_calibration/mdn_calibration/
    separation_recall objectives) instead of only on classify accuracy.
    """
    eval_out = os.path.join(trial_dir, "eval")
    cmd = [python, os.path.join(os.path.dirname(__file__), "evaluate.py"),
           "--ckpt", ckpt_path,
           "--dataset-dir", val_dataset_dir,
           "--out-dir", eval_out,
           "--target-fpr", str(target_fpr),
           "--include-picks", "--include-mdn-class"]
    log_path = os.path.join(trial_dir, "eval.log")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)}
    with open(log_path, "w") as logf:
        try:
            subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT,
                           check=True, env=env)
        except subprocess.CalledProcessError as e:
            return False, f"evaluation failed (exit {e.returncode}); see {log_path}"
    return True, "ok"


def _spotcheck_one(trial_dir: str, ckpt_path: str, sc: Dict,
                    python: str) -> Tuple[bool, str]:
    """Run scripts/detect.py for a real-data spot-check."""
    detect_out = os.path.join(trial_dir, "spotcheck")

    # Threshold: either from the trial's eval/metrics.json or explicit
    threshold = sc.get("threshold")
    if sc.get("threshold_from_eval", True):
        eval_metrics = os.path.join(trial_dir, "eval", "metrics.json")
        if os.path.exists(eval_metrics):
            with open(eval_metrics) as fh:
                loaded = json.load(fh)
            m = loaded[0] if isinstance(loaded, list) and loaded else loaded
            if isinstance(m, dict) and "threshold" in m:
                threshold = m["threshold"]

    cmd = [python, os.path.join(os.path.dirname(__file__), "detect.py"),
           "--ckpt", ckpt_path,
           "--sds-root", sc["sds_root"],
           "--inventory", sc["inventory"],
           "--start", sc["start"].isoformat() if hasattr(sc["start"], "isoformat") else str(sc["start"]),
           "--end",   sc["end"].isoformat()   if hasattr(sc["end"],   "isoformat") else str(sc["end"]),
           "--threshold", str(threshold),
           "--out-dir", detect_out]
    for spec in sc.get("catalogs", []):
        cmd += ["--catalog", spec]
    if "match_tol_s" in sc:
        cmd += ["--match-tol-s", str(sc["match_tol_s"])]
    if "step_s" in sc:
        cmd += ["--step-s", str(sc["step_s"])]
    if "target_sps" in sc:
        cmd += ["--target-sps", str(sc["target_sps"])]
    if "knn_k" in sc:
        cmd += ["--knn-k", str(sc["knn_k"])]

    log_path = os.path.join(trial_dir, "detect.log")
    with open(log_path, "w") as logf:
        try:
            subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as e:
            return False, f"spotcheck failed (exit {e.returncode}); see {log_path}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Results extraction (read from artifacts of train.py / evaluate.py / detect.py)
# ---------------------------------------------------------------------------

def _read_training_summary(ckpt_path: str) -> Optional[Dict[str, Any]]:
    """Pull best_epoch / best_score / per-epoch curves from the history JSON."""
    base = os.path.splitext(ckpt_path)[0]
    for candidate in (base + "_history.json", ckpt_path + "_history.json"):
        if os.path.exists(candidate):
            with open(candidate) as fh:
                log = json.load(fh)
            meta = log.get("metadata", {})
            hist = log.get("history", [])
            best_epoch = meta.get("best_epoch")
            best_entry = next((h for h in hist if h.get("epoch") == best_epoch), None)
            return {
                "best_epoch": best_epoch,
                "best_metric": meta.get("best_metric"),
                "best_score": meta.get("best_score"),
                "n_params": meta.get("n_params"),
                "best_val": (best_entry or {}).get("val", {}),
                "n_epochs_trained": len(hist),
            }
    return None


def _read_evaluation_summary(trial_dir: str) -> Optional[Dict[str, Any]]:
    """Pull headline numbers from eval/metrics.json.

    evaluate.py stores a list (one entry per --compare model).  Sweep
    trials only have one model per trial, so we take the first entry.
    """
    p = os.path.join(trial_dir, "eval", "metrics.json")
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        loaded = json.load(fh)
    m = loaded[0] if isinstance(loaded, list) and loaded else loaded
    if not isinstance(m, dict):
        return None
    out = {
        "threshold": m.get("threshold"),
        "average_precision": m.get("average_precision"),
        "per_class_recall": m.get("per_class_recall"),
        "detection_at_threshold": m.get("detection_at_threshold"),
        "magnitude": m.get("magnitude"),
    }

    picks = m.get("picks") or {}
    if picks.get("available"):
        rel = picks.get("reliability") or {}
        diffs = [abs(v["observed"] - v["theoretical"]) for v in rel.values()]
        out["pick_calibration_error"] = (sum(diffs) / len(diffs)) if diffs else None
        out["pick_n_matched"] = picks.get("n_matched")
        sep_recall = (picks.get("separation_curve") or {}).get("recall") or []
        out["separation_recall_mean"] = (
            sum(sep_recall) / len(sep_recall)) if sep_recall else None
    else:
        out["pick_calibration_error"] = None
        out["separation_recall_mean"] = None

    mdn = m.get("mdn_class") or {}
    out["mdn_ece"] = mdn.get("ece") if mdn.get("available") else None

    return out


def _read_spotcheck_summary(trial_dir: str) -> Optional[Dict[str, Any]]:
    """Pull recall numbers from spotcheck/comparison.json."""
    p = os.path.join(trial_dir, "spotcheck", "comparison.json")
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        rep = json.load(fh)
    return {
        "n_detections": rep.get("n_detections"),
        "catalogs": {name: {"recall": d["recall"],
                            "recalled": d["recalled"],
                            "n_events": d["n_events"]}
                     for name, d in rep.get("catalogs", {}).items()},
        "n_new_candidates": rep.get("n_new_candidates"),
    }


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def _objective_score(result: Dict[str, Any], objective: str) -> Optional[float]:
    """Compute a single number to rank trials by, given the objective name.

    Available objectives (all "higher is better", so error/ECE-style metrics
    are returned negated):
      * ``combined``           — best_score from training (whatever metric
                                 the trial used; default is the combined formula)
      * ``acc_class``          — best validation class accuracy
      * ``average_precision``  — evaluation AP (event vs noise PR curve)
      * ``dlf_recall``         — recall on the DLF catalog from the spot-check
                                 (only meaningful if spotcheck ran)
      * ``pick_calibration``   — negative mean |observed-theoretical| coverage
                                 (evaluate.metrics.pick_reliability); 0 = perfect.
                                 None if the checkpoint has no pick_sequence head.
      * ``separation_recall``  — mean recall across the separation-recall curve
                                 (evaluate.metrics.separation_recall_curve) --
                                 directly "can it tell two nearby events apart."
      * ``mdn_calibration``    — negative MDN class-posterior ECE
                                 (evaluate.posterior.mdn_class_reliability);
                                 0 = perfect. None if no mdn_posterior head.
    """
    tr = result.get("training") or {}
    ev = result.get("evaluation") or {}
    sc = result.get("spotcheck") or {}

    if objective == "combined":
        return tr.get("best_score")
    if objective == "acc_class":
        return (tr.get("best_val") or {}).get("acc_class")
    if objective == "average_precision":
        return ev.get("average_precision")
    if objective == "dlf_recall":
        cats = sc.get("catalogs") or {}
        return (cats.get("dlf") or {}).get("recall")
    if objective == "pick_calibration":
        err = ev.get("pick_calibration_error")
        return -err if err is not None else None
    if objective == "separation_recall":
        return ev.get("separation_recall_mean")
    if objective == "mdn_calibration":
        ece = ev.get("mdn_ece")
        return -ece if ece is not None else None
    return None


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _format_report(sweep_cfg: Dict, results: List[Dict[str, Any]]) -> str:
    """Render a Markdown table of all trials, sorted by the chosen objective."""
    objective = sweep_cfg.get("objective", "combined")
    ranked = sorted(
        results,
        key=lambda r: (_objective_score(r, objective) if _objective_score(r, objective) is not None else -1e9),
        reverse=True,
    )

    lines: List[str] = []
    lines.append(f"# Sweep results — {sweep_cfg.get('out_dir', '?')}")
    lines.append("")
    lines.append(f"Generated: {datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()}")
    lines.append("")
    lines.append(f"**Objective:** `{objective}`  "
                 f"**Trials:** {len(results)}  "
                 f"**Completed:** {sum(1 for r in results if r.get('status') == 'ok')}")
    lines.append("")

    # Headline table -- pull out the columns we care most about
    lines.append("| # | trial | best_ep | best_score | val acc_cls | val acc_det | AP | "
                 "pick cal.err | sep.recall | mdn ECE | DLF recall | status |")
    lines.append("|---|-------|---------|------------|-------------|-------------|-----|"
                 "-------------|------------|---------|-----------|--------|")
    for i, r in enumerate(ranked, 1):
        tr = r.get("training") or {}
        ev = r.get("evaluation") or {}
        sc = r.get("spotcheck") or {}
        val = tr.get("best_val") or {}
        dlf = ((sc.get("catalogs") or {}).get("dlf") or {})
        lines.append(
            f"| {i} | `{r['name']}` "
            f"| {tr.get('best_epoch', '-')} "
            f"| {_fmt(tr.get('best_score'))} "
            f"| {_fmt(val.get('acc_class'))} "
            f"| {_fmt(val.get('acc_detect'))} "
            f"| {_fmt(ev.get('average_precision'))} "
            f"| {_fmt(ev.get('pick_calibration_error'))} "
            f"| {_fmt(ev.get('separation_recall_mean'))} "
            f"| {_fmt(ev.get('mdn_ece'))} "
            f"| {_fmt(dlf.get('recall'))} "
            f"| {r.get('status', '-')} |"
        )

    # Per-class recall table (eval) for the top-5 trials
    lines.append("")
    lines.append("## Per-class recall (top 5 by objective)")
    lines.append("")
    lines.append("| trial | NOISE | VT | LF | DLF | HYBRID |")
    lines.append("|-------|-------|-----|-----|-----|--------|")
    for r in ranked[:5]:
        pcr = ((r.get("evaluation") or {}).get("per_class_recall") or {})
        lines.append(
            f"| `{r['name']}` "
            f"| {_fmt(pcr.get('NOISE'))} "
            f"| {_fmt(pcr.get('VT'))} "
            f"| {_fmt(pcr.get('LF'))} "
            f"| {_fmt(pcr.get('DLF'))} "
            f"| {_fmt(pcr.get('HYBRID'))} |"
        )

    return "\n".join(lines) + "\n"


def _fmt(x):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.3f}"
    return str(x)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(
        description="Train and evaluate a sweep of configurations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", required=True,
                   help="Path to a sweep YAML spec (see header docstring).")
    p.add_argument("--only", default=None,
                   help="Run only trials whose name matches this prefix.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print what would run, then exit.")
    args = p.parse_args(argv)

    spec = load_yaml(args.config)
    sweep_cfg = spec.get("sweep", {})
    trials = spec.get("trials", [])
    if not trials:
        p.error("no trials in sweep spec")

    out_dir = sweep_cfg.get("out_dir", "./sweep_out")
    os.makedirs(out_dir, exist_ok=True)
    jobs = int(sweep_cfg.get("jobs", 1))
    python = sys.executable

    val_ds = sweep_cfg.get("val_dataset_dir") or sweep_cfg.get("dataset_dir")
    target_fpr = float(sweep_cfg.get("target_fpr", 0.01))
    sc = sweep_cfg.get("spotcheck") or {}
    spotcheck_enabled = bool(sc.get("enabled", False))
    spotcheck_top_n = int(sc.get("top_n", 3))

    if args.only:
        trials = [t for t in trials if t["name"].startswith(args.only)]
        print(f"[sweep] filter '{args.only}' -> {len(trials)} trials")

    # --- Materialise trial configs and stage directories --------------
    staged: List[Dict[str, Any]] = []
    for t in trials:
        name = t["name"]
        trial_dir = os.path.join(out_dir, name)
        os.makedirs(trial_dir, exist_ok=True)
        cfg = _materialise_trial_config(sweep_cfg, t)
        cfg_path = os.path.join(trial_dir, "config.yaml")
        with open(cfg_path, "w") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)
        ckpt_path = os.path.join(trial_dir, "model.pt")
        staged.append({
            "name": name, "trial_dir": trial_dir,
            "cfg_path": cfg_path, "ckpt_path": ckpt_path,
        })

    if args.dry_run:
        print(f"[dry-run] would run {len(staged)} trials in {out_dir}")
        for s in staged:
            print(f"  - {s['name']}  ->  {s['trial_dir']}")
        return

    # --- Phase A: train + eval each trial -----------------------------
    skip_training = bool(sweep_cfg.get("skip_training", False))

    # GPU-slot pool: each parallel worker claims one ID and returns it when done.
    # With jobs=1 (sequential) gpu_id is always 0.
    gpu_pool: queue.Queue[int] = queue.Queue()
    for _i in range(jobs):
        gpu_pool.put(_i)

    def _run_trial(s: Dict[str, Any]) -> Dict[str, Any]:
        gpu_id = gpu_pool.get()
        try:
            return _run_trial_inner(s, gpu_id)
        finally:
            gpu_pool.put(gpu_id)

    def _run_trial_inner(s: Dict[str, Any], gpu_id: int) -> Dict[str, Any]:
        name = s["name"]
        trial_dir = s["trial_dir"]
        ckpt = s["ckpt_path"]
        t0 = time.time()

        # Skip-training mode (phase 3): trial dirs are expected to already
        # contain trained checkpoints (e.g. copied from a phase-1 run).
        if skip_training:
            if not os.path.exists(ckpt):
                return {"name": name,
                        "status": f"skip_training: ckpt missing at {ckpt}",
                        "elapsed_s": 0.0}
            return {"name": name, "status": "ok (skip_training)",
                    "elapsed_s": 0.0}

        # Resume: skip if model + eval/metrics.json already exist
        eval_metrics_path = os.path.join(trial_dir, "eval", "metrics.json")
        if os.path.exists(ckpt) and os.path.exists(eval_metrics_path):
            return {"name": name, "status": "skipped (resumed)",
                    "elapsed_s": 0.0}

        # Train
        if not os.path.exists(ckpt):
            ok, msg = _train_one(trial_dir, s["cfg_path"], ckpt, python,
                                 gpu_id=gpu_id)
            if not ok:
                return {"name": name, "status": f"train_failed: {msg}",
                        "elapsed_s": time.time() - t0}

        # Evaluate
        if val_ds is None:
            return {"name": name, "status": "no val_dataset_dir configured",
                    "elapsed_s": time.time() - t0}
        ok, msg = _evaluate_one(trial_dir, ckpt, val_ds, target_fpr, python,
                                gpu_id=gpu_id)
        if not ok:
            return {"name": name, "status": f"eval_failed: {msg}",
                    "elapsed_s": time.time() - t0}

        return {"name": name, "status": "ok",
                "elapsed_s": time.time() - t0}

    print(f"[sweep] starting {len(staged)} trials "
          f"(jobs={jobs}, gpus={list(range(jobs))}) -> {out_dir}")
    statuses: Dict[str, Dict[str, Any]] = {}
    if jobs > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(_run_trial, s): s for s in staged}
            for fut in concurrent.futures.as_completed(futures):
                r = fut.result()
                print(f"[sweep] {r['name']}: {r['status']} "
                      f"({r['elapsed_s']:.0f}s)")
                statuses[r["name"]] = r
    else:
        for s in staged:
            r = _run_trial(s)
            print(f"[sweep] {r['name']}: {r['status']} ({r['elapsed_s']:.0f}s)")
            statuses[r["name"]] = r

    # --- Phase B: aggregate results before any spot-check -------------
    results: List[Dict[str, Any]] = []
    for s in staged:
        name = s["name"]
        results.append({
            "name": name,
            "trial_dir": s["trial_dir"],
            "status": statuses.get(name, {}).get("status", "unknown"),
            "elapsed_s": statuses.get(name, {}).get("elapsed_s"),
            "training": _read_training_summary(s["ckpt_path"]),
            "evaluation": _read_evaluation_summary(s["trial_dir"]),
            "spotcheck": _read_spotcheck_summary(s["trial_dir"]),
        })

    # --- Phase C: optional real-data spot-check on top-N --------------
    if spotcheck_enabled:
        objective = sweep_cfg.get("objective", "combined")
        ranked = sorted(
            [r for r in results if r["status"] == "ok"
             or r["status"].startswith("skipped")],
            key=lambda r: (_objective_score(r, objective)
                            if _objective_score(r, objective) is not None
                            else -1e9),
            reverse=True,
        )
        top = ranked[:spotcheck_top_n]
        print(f"\n[sweep] real-data spot-check for top-{len(top)} "
              f"by '{objective}':")
        for r in top:
            name = r["name"]
            trial_dir = r["trial_dir"]
            ckpt = os.path.join(trial_dir, "model.pt")
            print(f"[sweep] spotcheck: {name}")
            ok, msg = _spotcheck_one(trial_dir, ckpt, sc, python)
            if not ok:
                print(f"  -> {msg}")
                continue
            r["spotcheck"] = _read_spotcheck_summary(trial_dir)
            print(f"  -> {(r['spotcheck'] or {}).get('catalogs')}")

    # --- Write master report files ------------------------------------
    json_path = os.path.join(out_dir, "sweep_results.json")
    with open(json_path, "w") as fh:
        json.dump({"sweep_config": sweep_cfg,
                   "objective": sweep_cfg.get("objective", "combined"),
                   "n_trials": len(results),
                   "results": results}, fh, indent=2, default=str)
    print(f"\n[sweep] {json_path}")

    md_path = os.path.join(out_dir, "sweep_report.md")
    with open(md_path, "w") as fh:
        fh.write(_format_report(sweep_cfg, results))
    print(f"[sweep] {md_path}")

    # Headline
    objective = sweep_cfg.get("objective", "combined")
    ok_trials = [r for r in results
                 if _objective_score(r, objective) is not None]
    if ok_trials:
        ok_trials.sort(key=lambda r: _objective_score(r, objective),
                        reverse=True)
        best = ok_trials[0]
        print(f"\n[sweep] BEST by '{objective}': "
              f"{best['name']} = {_fmt(_objective_score(best, objective))}")


if __name__ == "__main__":
    main()
