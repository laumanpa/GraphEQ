"""Re-run spotcheck for the top-N phase2 models after the build_inference_graph fix.

Usage:
    python scripts/respot.py [--sweep-dir sweeps/phase2] [--top 3] [--dry-run]
"""
import argparse
import json
import os
import subprocess
import sys


def _load_results(sweep_dir):
    with open(os.path.join(sweep_dir, "sweep_results.json")) as f:
        return json.load(f)


def _top_trials(data, top_n):
    results = data["results"]
    ranked = sorted(results, key=lambda r: r["evaluation"]["average_precision"], reverse=True)
    return ranked[:top_n]


def _threshold_for_trial(trial_dir):
    p = os.path.join(trial_dir, "eval", "metrics.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        m = json.load(f)
    m = m[0] if isinstance(m, list) and m else m
    return m.get("threshold")


def _run_one(trial_dir, ckpt_path, sc, threshold, python, dry_run):
    detect_out = os.path.join(trial_dir, "spotcheck")
    os.makedirs(detect_out, exist_ok=True)

    start = sc["start"].isoformat() if hasattr(sc["start"], "isoformat") else str(sc["start"])
    end   = sc["end"].isoformat()   if hasattr(sc["end"],   "isoformat") else str(sc["end"])

    cmd = [python,
           os.path.join(os.path.dirname(__file__), "detect.py"),
           "--ckpt",       ckpt_path,
           "--sds-root",   sc["sds_root"],
           "--inventory",  sc["inventory"],
           "--start",      start,
           "--end",        end,
           "--threshold",  str(threshold),
           "--out-dir",    detect_out]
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

    if dry_run:
        print("  [dry-run] " + " ".join(cmd))
        return True, "dry-run"

    log_path = os.path.join(trial_dir, "respot.log")
    print(f"  log → {log_path}")
    with open(log_path, "w") as logf:
        try:
            subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as e:
            return False, f"exit {e.returncode}; see {log_path}"
    return True, "ok"


def _read_summary(trial_dir):
    p = os.path.join(trial_dir, "spotcheck", "comparison.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--sweep-dir", default="sweeps/phase2")
    pa.add_argument("--top", type=int, default=3)
    pa.add_argument("--dry-run", action="store_true")
    pa.add_argument("--python", default=sys.executable)
    args = pa.parse_args()

    sweep_dir = os.path.abspath(args.sweep_dir)
    data = _load_results(sweep_dir)
    sc_cfg = data["sweep_config"].get("spotcheck", {})

    if not sc_cfg:
        sys.exit("[respot] No spotcheck config in sweep_results.json.")

    trials = _top_trials(data, args.top)
    print(f"[respot] Re-running spotcheck for top {args.top} trials in {sweep_dir}\n")

    for r in trials:
        name      = r["name"]
        trial_dir = os.path.abspath(os.path.join(sweep_dir, os.path.basename(r["trial_dir"])))
        ckpt_path = os.path.join(trial_dir, "model.pt")
        ap        = r["evaluation"]["average_precision"]
        threshold = _threshold_for_trial(trial_dir)
        if threshold is None:
            threshold = sc_cfg.get("threshold", 0.5)

        print(f"  {name}  (AP={ap:.4f}  threshold={threshold:.6g})")
        ok, msg = _run_one(trial_dir, ckpt_path, sc_cfg, threshold,
                           args.python, args.dry_run)
        if not ok:
            print(f"    FAILED: {msg}")
            continue
        if not args.dry_run:
            summary = _read_summary(trial_dir)
            if summary:
                nd = summary.get("n_detections", "?")
                for cat, info in summary.get("catalogs", {}).items():
                    rec = info.get("recall", "?")
                    n   = info.get("n_events", "?")
                    print(f"    [{cat}] {info.get('recalled','?')}/{n} events recalled  "
                          f"(recall={rec:.3f})" if isinstance(rec, float) else
                          f"    [{cat}] {info.get('recalled','?')}/{n}")
                print(f"    total detections: {nd}")
            else:
                print(f"    comparison.json not produced")
        print()

    # Update sweep_results.json with new spotcheck data
    if not args.dry_run:
        for r in data["results"]:
            td = os.path.abspath(os.path.join(sweep_dir, os.path.basename(r["trial_dir"])))
            summary = _read_summary(td)
            if summary is not None:
                r["spotcheck"] = summary

        out_path = os.path.join(sweep_dir, "sweep_results.json")
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"[respot] sweep_results.json updated.")


if __name__ == "__main__":
    main()
