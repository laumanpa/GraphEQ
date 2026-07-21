#!/usr/bin/env python3
"""CLI: train the GNN detector.

Primary usage (config-driven):
    python scripts/train.py --config configs/default.yaml

Individual values can be overridden on the command line:
    python scripts/train.py --config configs/default.yaml --epochs 60 --lr 3e-4
"""
from __future__ import annotations

import argparse
import datetime
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch

from grapheq._config import load, get, resolve_device
from grapheq.data.io import SeismoGraphDataset
from grapheq.data.schema import CLASSES
from grapheq.models.gnn import SeismoGNN
from grapheq.train.loop import run_epoch, save_training_log, split_loaders
from grapheq.viz.figures import plot_history

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import (
        BarColumn, MofNCompleteColumn, Progress, SpinnerColumn,
        TaskProgressColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn,
    )
    from rich.table import Table
    _RICH = True
    console = Console()
except ImportError:
    _RICH = False
    console = None


def _score(va_metrics: dict, metric: str) -> float:
    """Best-checkpoint score for one validation epoch.

    Higher is always better (val_loss is negated so the same ">"
    comparison works for all four options).

    Why a "combined" default: in epoch 1 the model already separates
    NOISE from non-NOISE near-perfectly on synthetic data, so
    ``acc_detect`` saturates to 1.0 and the best-checkpoint never updates
    again, freezing an untrained model.  ``acc_class`` keeps improving
    over the full training run (the actual class-discrimination signal),
    and weighting it with a small ``acc_detect`` component breaks ties
    without re-introducing the saturation trap.
    """
    if metric == "acc_class":
        return float(va_metrics["acc_class"])
    if metric == "acc_detect":
        return float(va_metrics["acc_detect"])
    if metric == "val_loss":
        return -float(va_metrics["loss"])    # minimise -> negate
    # "combined" (default)
    return 0.8 * float(va_metrics["acc_class"]) + 0.2 * float(va_metrics["acc_detect"])


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Train the GNN seismicity detector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None,
                   help="YAML config file (default: configs/default.yaml).")

    # All flags below are optional overrides — they take precedence over the
    # config file when provided explicitly on the command line.
    g = p.add_argument_group("overrides")
    g.add_argument("--dataset-dir",      default=None)
    g.add_argument("--val-frac",         type=float, default=None)
    g.add_argument("--n-samples",        type=int,   default=None,
                   help="Fixed window length T (null = infer from data).")
    g.add_argument("--emb-dim",          type=int,   default=None)
    g.add_argument("--layers",           type=int,   default=None)
    g.add_argument("--use-coherence",    action="store_true", default=None)
    g.add_argument("--use-wst",          action="store_true", default=None)
    g.add_argument("--use-mag",          action="store_true", default=None)
    g.add_argument("--wst-sampling-rate", type=float, default=None)
    g.add_argument("--wst-dim",          type=int,   default=None)
    g.add_argument("--epochs",           type=int,   default=None)
    g.add_argument("--batch-size",       type=int,   default=None)
    g.add_argument("--lr",               type=float, default=None)
    g.add_argument("--aux-weight",       type=float, default=None)
    g.add_argument("--mag-weight",       type=float, default=None)
    g.add_argument("--seed",             type=int,   default=None)
    g.add_argument("--best-metric",      default=None,
                   choices=[None, "combined", "acc_class", "val_loss", "acc_detect"],
                   help="Which validation metric to track for the best "
                        "checkpoint. 'combined' = 0.8*acc_class + 0.2*acc_detect "
                        "(recommended default). 'acc_detect' is kept for "
                        "compatibility with old runs but typically saturates "
                        "to 1.0 in epoch 1 and never updates after that.")
    g.add_argument("--device",           default=None)
    g.add_argument("--out",              default=None)
    g.add_argument("--plot",             action="store_true", default=None)
    g.add_argument("--plot-show",        action="store_true", default=None)
    args = p.parse_args(argv)

    # ------------------------------------------------------------------
    # Load config, then apply non-None CLI overrides
    # ------------------------------------------------------------------
    cfg_path = args.config or os.path.join(
        os.path.dirname(__file__), "..", "configs", "default.yaml")
    cfg = load(cfg_path) if os.path.exists(cfg_path) else {}

    def o(section, key, override, default):
        return get(cfg, section, key, override=override, default=default)

    dataset_dir  = o("dataset",  "dir",              args.dataset_dir,       None)
    val_frac     = o("dataset",  "val_frac",          args.val_frac,          0.15)
    n_samples    = o("dataset",  "n_samples",         args.n_samples,         None)
    ds_cache     = get(cfg, "dataset", "cache",       override=None, default=True)
    num_workers  = get(cfg, "dataset", "num_workers", override=None, default=0)
    encoder_name = o("model", "encoder",           None,                   "wave")
    emb_dim      = o("model", "emb_dim",           args.emb_dim,           64)
    layers       = o("model", "layers",            args.layers,            3)
    use_wst      = o("model", "use_wst",           args.use_wst,           False)
    wst_sr       = o("model", "wst_sampling_rate", args.wst_sampling_rate, 40.0)
    wst_dim      = o("model", "wst_dim",           args.wst_dim,           32)
    mp_aggregation = o("model", "mp_aggregation",  None,                   "mean")

    # Heads: new format preferred; legacy --use-mag / use_coherence as fallback.
    head_specs = get(cfg, "model", "heads", override=None, default=None)
    if head_specs is None:
        use_mag = o("model", "use_mag", args.use_mag, False)
        head_specs = [{"name": "classify"}, {"name": "p_onset"}]
        if use_mag:
            head_specs.append({"name": "magnitude"})
    # Derived convenience flag (used for display and loss-term construction)
    use_mag = any((h["name"] if isinstance(h, dict) else h) == "magnitude"
                  for h in head_specs)
    use_pick_seq = any((h["name"] if isinstance(h, dict) else h) == "pick_sequence"
                       for h in head_specs)
    epochs       = o("training", "epochs",            args.epochs,            30)
    batch_size   = o("training", "batch_size",        args.batch_size,        16)
    lr           = o("training", "lr",                args.lr,                1e-3)
    seed         = o("training", "seed",              args.seed,              0)
    best_metric  = o("training", "best_metric",       args.best_metric,       "combined")
    lr_schedule  = get(cfg, "training", "lr_schedule", override=None, default=None)
    device       = resolve_device(get(cfg, "device", override=args.device, default="auto"))
    out          = get(cfg, "output",    override=args.out,       default="gnn_detector.pt")
    do_plot      = get(cfg, "plot",      override=args.plot,      default=False)
    do_plot_show = get(cfg, "plot_show", override=args.plot_show, default=False)

    # ---- Feature config --------------------------------------------------
    # New format: features.edge list.  Legacy fallback: model.use_coherence.
    edge_features = get(cfg, "features", "edge", override=None, default=None)
    if edge_features is None:
        use_coherence = o("model", "use_coherence", args.use_coherence, False)
        edge_features = ["geodesic", "coherence_cc"] if use_coherence else ["geodesic"]
    node_normalizer = get(cfg, "features", "node_normalizer",
                          override=None, default="waveform_mad")

    # ---- Loss spec -------------------------------------------------------
    # New format: training.loss_terms list.  Legacy fallback: aux/mag weights.
    loss_terms = get(cfg, "training", "loss_terms", override=None, default=None)
    if loss_terms is None:
        aux_weight = o("training", "aux_weight", args.aux_weight, 0.2)
        mag_weight = o("training", "mag_weight", args.mag_weight, 0.5)
        loss_terms = [{"name": "cross_entropy", "weight": 1.0}]
        if aux_weight > 0:
            loss_terms.append({"name": "p_onset_mse", "weight": aux_weight})
        if mag_weight > 0 and use_mag:
            loss_terms.append({"name": "magnitude_nll", "weight": mag_weight})

    if dataset_dir is None:
        p.error("dataset dir is required — set dataset.dir in the config or pass --dataset-dir.")

    # ------------------------------------------------------------------
    torch.manual_seed(seed)
    np.random.seed(seed)

    if _RICH:
        cfg_tbl = Table(show_header=False, box=None, padding=(0, 1))
        cfg_tbl.add_column("Key",   style="bold cyan")
        cfg_tbl.add_column("Value", style="white")
        cfg_tbl.add_row("config",          cfg_path if args.config else "(defaults)")
        cfg_tbl.add_row("dataset",         dataset_dir)
        cfg_tbl.add_row("device",          device)
        cfg_tbl.add_row("epochs",          str(epochs))
        cfg_tbl.add_row("batch_size",      str(batch_size))
        cfg_tbl.add_row("lr",              str(lr))
        cfg_tbl.add_row("encoder",         encoder_name)
        cfg_tbl.add_row("emb_dim/layers",  f"{emb_dim} / {layers}")
        cfg_tbl.add_row("mp_aggregation",  mp_aggregation)
        cfg_tbl.add_row("edge_features",   str(edge_features))
        cfg_tbl.add_row("node_normalizer", node_normalizer)
        cfg_tbl.add_row("heads",           str([h["name"] if isinstance(h, dict) else h for h in head_specs]))
        cfg_tbl.add_row("loss_terms",      str([(t["name"], t["weight"]) for t in loss_terms]))
        cfg_tbl.add_row("best_metric",     best_metric)
        cfg_tbl.add_row("wst",             str(use_wst))
        cfg_tbl.add_row("output",          out)
        console.print(Panel(cfg_tbl, title="[bold]GNN Detector — Training",
                            border_style="blue"))

    ds = SeismoGraphDataset(dataset_dir, T=n_samples,
                            edge_features=edge_features,
                            node_normalizer=node_normalizer,
                            cache=ds_cache,
                            num_workers=num_workers)
    train_loader, val_loader = split_loaders(ds, val_frac, batch_size, seed=seed)

    model = SeismoGNN(
        emb_dim=emb_dim, n_layers=layers, edge_dim=ds.edge_dim,
        heads=head_specs,
        encoder=encoder_name,
        use_wst=use_wst, wst_sampling_rate=wst_sr,
        wst_n_samples=ds.T, wst_dim=wst_dim,
        mp_aggregation=mp_aggregation,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    scheduler = None
    if lr_schedule:
        stype = lr_schedule.get("type", "cosine")
        if stype == "onecycle":
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=lr, epochs=epochs,
                steps_per_epoch=len(train_loader),
                pct_start=float(lr_schedule.get("pct_start", 0.1)),
                anneal_strategy="cos",
                div_factor=float(lr_schedule.get("div_factor", 10.0)),
                final_div_factor=float(lr_schedule.get("final_div_factor", 1e4)),
            )
        elif stype == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=epochs,
                eta_min=float(lr_schedule.get("eta_min", 1e-6)),
            )
        elif stype == "reduce_on_plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="max", patience=int(lr_schedule.get("patience", 5)),
                factor=float(lr_schedule.get("factor", 0.5)),
            )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if _RICH:
        console.print(
            f"[bold]Model:[/bold] {n_params:,} trainable parameters | "
            f"train={len(train_loader.dataset)} / val={len(val_loader.dataset)} graphs"
        )
        console.rule("[bold blue]Training")
    else:
        print(f"[model] {n_params:,} parameters | "
              f"train={len(train_loader.dataset)} val={len(val_loader.dataset)}")

    # -inf, not -1.0: acc_class/acc_detect/combined live in [0, 1] so -1.0
    # would work for those, but val_loss is negated-and-unbounded (_score()
    # returns -loss) and routinely exceeds 1.0 in magnitude -- a -1.0
    # sentinel then never gets beaten, no checkpoint ever saves, and the
    # final "Model saved to ..." message prints regardless (checkpoint file
    # never actually created). -inf is correct for all four metrics.
    best_val = float("-inf")
    best_epoch = 0
    history = []
    counts = np.bincount([g.y for g in ds.graphs], minlength=len(CLASSES))
    class_counts = {CLASSES[i]: int(counts[i]) for i in range(len(CLASSES))}

    if _RICH:
        batch_prog = Progress(
            TextColumn("  {task.description}"),
            BarColumn(bar_width=28), MofNCompleteColumn(),
            TextColumn("loss=[cyan]{task.fields[loss]}[/cyan]"
                       " acc=[green]{task.fields[acc]}[/green]"),
            console=console, transient=True,
        )
        epoch_prog = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]Epoch {task.fields[ep]:>3}/{task.fields[n_ep]}"),
            BarColumn(), TaskProgressColumn(),
            TimeElapsedColumn(), TimeRemainingColumn(),
            console=console,
        )
        with epoch_prog, batch_prog:
            ep_task = epoch_prog.add_task(
                "Training", total=epochs, ep=0, n_ep=epochs)
            for ep in range(1, epochs + 1):
                epoch_prog.update(ep_task, ep=ep)
                tr_task = batch_prog.add_task(
                    f"[cyan]train ep {ep}", total=len(train_loader),
                    loss="?.???", acc="?.???")
                _per_batch = scheduler if isinstance(
                    scheduler, torch.optim.lr_scheduler.OneCycleLR) else None
                tr = run_epoch(model, train_loader, opt, device,
                               loss_spec=loss_terms, train=True,
                               per_batch_scheduler=_per_batch,
                               _progress=batch_prog, _task=tr_task)
                batch_prog.remove_task(tr_task)
                va_task = batch_prog.add_task(
                    f"[green]val   ep {ep}", total=len(val_loader),
                    loss="?.???", acc="?.???")
                with torch.no_grad():
                    va = run_epoch(model, val_loader, opt, device,
                                   loss_spec=loss_terms,
                                   train=False, _progress=batch_prog, _task=va_task)
                batch_prog.remove_task(va_task)
                epoch_prog.advance(ep_task)

                if scheduler is not None and not isinstance(
                        scheduler, torch.optim.lr_scheduler.OneCycleLR):
                    if isinstance(scheduler,
                                  torch.optim.lr_scheduler.ReduceLROnPlateau):
                        scheduler.step(_score(va, best_metric))
                    else:
                        scheduler.step()

                cur_score = _score(va, best_metric)
                saved = cur_score > best_val
                if saved:
                    best_val = cur_score
                    best_epoch = ep
                    torch.save({"model": model.state_dict(), "classes": CLASSES,
                                "T": ds.T, "args": {
                                    "encoder": encoder_name,
                                    "emb_dim": emb_dim, "layers": layers,
                                    "heads": head_specs,
                                    "edge_features": edge_features,
                                    "node_normalizer": node_normalizer,
                                    "loss_terms": loss_terms,
                                    "use_wst": use_wst,
                                    "wst_sampling_rate": wst_sr,
                                    "wst_dim": wst_dim,
                                    "mp_aggregation": mp_aggregation,
                                },
                                "best_epoch": best_epoch,
                                "best_metric": best_metric,
                                "best_score": best_val,
                                # legacy field kept so old tools that read
                                # "best_val_acc_detect" don't crash
                                "best_val_acc_detect": float(va["acc_detect"]),
                                "val_metrics": va}, out)
                history.append({"epoch": ep, "train": tr, "val": va,
                                "best": saved, "score": cur_score})

                mag_str = (f"  mag_mae [yellow]{tr['mag_mae']:.2f}[/yellow]/"
                           f"[yellow]{va['mag_mae']:.2f}[/yellow]"
                           if use_mag else "")
                pick_str = (f"  pick_nll [magenta]{tr.get('loss_pick_seq_nll', 0.0):.3f}[/magenta]/"
                           f"[magenta]{va.get('loss_pick_seq_nll', 0.0):.3f}[/magenta]"
                           if use_pick_seq else "")
                saved_str = "  [bold green]** best **[/bold green]" if saved else ""
                console.print(
                    f"Ep [bold]{ep:3d}[/bold]  "
                    f"train loss [white]{tr['loss']:.3f}[/white] "
                    f"acc_cls [white]{tr['acc_class']:.3f}[/white] "
                    f"acc_det [white]{tr['acc_detect']:.3f}[/white]  "
                    f"val loss [cyan]{va['loss']:.3f}[/cyan] "
                    f"acc_cls [cyan]{va['acc_class']:.3f}[/cyan] "
                    f"acc_det [bold cyan]{va['acc_detect']:.3f}[/bold cyan]"
                    f"{mag_str}{pick_str}{saved_str}"
                )
        console.print(Panel(
            f"[bold green]Best val {best_metric} = {best_val:.3f}[/bold green] "
            f"(epoch {best_epoch})\nModel saved to [bold]{out}[/bold]",
            title="[bold]Done", border_style="green",
        ))
    else:
        for ep in range(1, epochs + 1):
            _per_batch = scheduler if isinstance(
                scheduler, torch.optim.lr_scheduler.OneCycleLR) else None
            tr = run_epoch(model, train_loader, opt, device,
                           loss_spec=loss_terms, train=True,
                           per_batch_scheduler=_per_batch)
            with torch.no_grad():
                va = run_epoch(model, val_loader, opt, device,
                               loss_spec=loss_terms, train=False)
            if scheduler is not None and not isinstance(
                    scheduler, torch.optim.lr_scheduler.OneCycleLR):
                if isinstance(scheduler,
                               torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(_score(va, best_metric))
                else:
                    scheduler.step()
            mag_str = (f" mag_mae {tr['mag_mae']:.2f}/{va['mag_mae']:.2f}"
                       if use_mag else "")
            pick_str = (f" pick_nll {tr.get('loss_pick_seq_nll', 0.0):.3f}/"
                       f"{va.get('loss_pick_seq_nll', 0.0):.3f}"
                       if use_pick_seq else "")
            print(f"ep {ep:3d} | train loss {tr['loss']:.3f} "
                  f"acc_cls {tr['acc_class']:.3f} acc_det {tr['acc_detect']:.3f} "
                  f"|| val loss {va['loss']:.3f} acc_cls {va['acc_class']:.3f} "
                  f"acc_det {va['acc_detect']:.3f}{mag_str}{pick_str}")
            cur_score = _score(va, best_metric)
            saved = cur_score > best_val
            if saved:
                best_val = cur_score
                best_epoch = ep
                torch.save({"model": model.state_dict(), "classes": CLASSES,
                            "T": ds.T, "args": {
                                "encoder": encoder_name,
                                "emb_dim": emb_dim, "layers": layers,
                                "heads": head_specs,
                                "edge_features": edge_features,
                                "node_normalizer": node_normalizer,
                                "loss_terms": loss_terms,
                                "use_wst": use_wst,
                                "wst_sampling_rate": wst_sr,
                                "wst_dim": wst_dim,
                                "mp_aggregation": mp_aggregation,
                            },
                            "best_epoch": best_epoch,
                            "best_metric": best_metric,
                            "best_score": best_val,
                            "best_val_acc_detect": float(va["acc_detect"]),
                            "val_metrics": va}, out)
            history.append({"epoch": ep, "train": tr, "val": va,
                            "best": saved, "score": cur_score})
        print(f"[done] best val {best_metric}={best_val:.3f} "
              f"(epoch {best_epoch}) -> {out}")

    metadata = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "config": cfg_path,
        "n_params": n_params,
        "T": ds.T,
        "classes": CLASSES,
        "class_counts": class_counts,
        "train_size": len(train_loader.dataset),
        "val_size": len(val_loader.dataset),
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "best_score": best_val,
        # legacy key kept so existing log-readers don't break; value matches
        # best_score when best_metric == acc_detect, otherwise it's still the
        # value of the metric we actually optimised
        "best_val_acc_detect": best_val,
    }
    log_path = save_training_log(out, metadata, history)
    if _RICH:
        console.print(f"[green]Training log:[/green] {log_path}")
    else:
        print(f"[done] training log: {log_path}")

    if do_plot or do_plot_show:
        plot_history(log_path, save_png=do_plot, show=do_plot_show)


if __name__ == "__main__":
    main()