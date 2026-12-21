"""Gradient sensitivity of the one-step prediction to the inputs (states and forcing).

For each model, start date and output group, random-probe estimates of the squared
Frobenius norm of the Jacobian block d(increment heads of the group) / d(input channel)
(`utils.sensitivity`), in normalized units and over ocean cells only. The outputs are the
network's two normalized-increment heads, not the next states (those contain the input
state itself). Inputs: OM4 states of the inference period and real or noise forcing.

    python scripts/gradient_sensitivity.py configs/eval.yaml OUT_DIR
        "label=checkpoint:real" "label=checkpoint:noise" ... [--dates 8] [--probes 16]

Outputs in OUT_DIR: sensitivity.npz (per model: maps and per-probe totals), shares.csv,
heatmap, forcing-share bars and forcing-sensitivity maps (PNG, PDF); a W&B run unless
--no-wandb.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import wandb

from ocean_emulators.config import EvalConfig
from ocean_emulators.constants import BOUNDARY_VARS, PROGNOSTIC_VARS
from ocean_emulators.eval import Eval
from ocean_emulators.utils.multiton import MultitonScope
from ocean_emulators.utils.sensitivity import jacobian_block_norms

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"


def var_groups() -> dict[str, list[int]]:
    """Groups of the 77 state channels."""
    idx = {v: i for i, v in enumerate(PROGNOSTIC_VARS)}
    return {
        "SST": [idx["thetao_0"]],
        "T 5–650 m": [idx[f"thetao_{k}"] for k in range(1, 10)],
        "T >650 m": [idx[f"thetao_{k}"] for k in range(10, 19)],
        "SSS": [idx["so_0"]],
        "S >5 m": [idx[f"so_{k}"] for k in range(1, 19)],
        "u, v": [idx[f"{v}_{k}"] for v in ("uo", "vo") for k in range(19)],
        "SSH": [idx["zos"]],
    }


def input_groups() -> dict[str, list[int]]:
    """Groups of the 162 input channels: 2 states (time-major), then 2 x 4 forcing."""
    n, groups = len(PROGNOSTIC_VARS), {}
    for t, when in enumerate(("t−1", "t")):
        for name, chans in var_groups().items():
            groups[f"{name} ({when})"] = [t * n + c for c in chans]
    for t, when in enumerate(("t−1", "t")):
        for j, v in enumerate(BOUNDARY_VARS):
            groups[f"{v} ({when})"] = [2 * n + t * len(BOUNDARY_VARS) + j]
    return groups


FORCING_GROUPS = [g for g in input_groups() if g.split(" ")[0] in BOUNDARY_VARS]


def analyse(config, ckpt, forcing, dates, probes, seed, out_dir):
    """Maps (n_out_groups, 162, H, W) averaged over dates, totals (date, probe, group, 162)."""
    cfg = EvalConfig.from_yaml_and_cli(
        [
            config,
            f"--ckpt_path={ckpt}",
            f"--data.forcing={str(forcing == 'real').lower()}",
            f"--experiment.rand_seed={seed}",
            "--experiment.wandb.mode=disabled",
            f"--experiment.base_output_dir={out_dir}",
            "--experiment.name=eval_setup",
            "--save_zarr=false",
        ]
    )
    with MultitonScope():
        ev = Eval(cfg)
        model, ds, dev = ev.model, ev.inference_dataset, ev.device
        model.requires_grad_(False)
        wet_out = model.wet.bool()  # (154, H, W)
        n = len(PROGNOSTIC_VARS)
        out_groups = []
        for chans in var_groups().values():
            sel = torch.zeros(2 * n, dtype=torch.bool, device=dev)
            sel[chans] = True
            sel[[n + c for c in chans]] = True  # both heads
            out_groups.append(wet_out & sel[:, None, None])
        in_mask = torch.cat(
            (
                ev.src.masks.prognostic_with_hist().to(dev),
                ev.src.masks.boundary.to(dev).expand(2 * len(BOUNDARY_VARS), -1, -1),
            )
        ).bool()
        steps = np.linspace(0, len(ds) - 1, dates).round().astype(int)
        gen = torch.Generator(device=dev).manual_seed(seed)
        maps, totals, when = None, [], []
        for k in steps:
            x, _ = ds[int(k)]
            m, t = jacobian_block_norms(
                model.forward_once, x.to(dev), out_groups, in_mask, probes, gen
            )
            maps = m if maps is None else maps + m
            totals.append(t.cpu().numpy())
            when.append(str(ds._times.values[2 * int(k)])[:10])
            print(f"  {forcing} forcing, start {when[-1]}: done", flush=True)
    assert maps is not None
    return (maps / len(steps)).float().cpu().numpy(), np.stack(totals), when


def grouped(totals: np.ndarray) -> np.ndarray:
    """(..., 162) per channel -> (..., n_input_groups)."""
    return np.stack([totals[..., c].sum(-1) for c in input_groups().values()], -1)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("config")
    p.add_argument("out_dir", type=Path)
    p.add_argument("models", nargs="+", help='"label=checkpoint:real|noise"')
    p.add_argument("--dates", type=int, default=8)
    p.add_argument("--probes", type=int, default=16)
    p.add_argument("--seed", type=int, default=15)
    p.add_argument("--name", default="gradient_sensitivity")
    p.add_argument("--group", help="W&B group (default: the config's)")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if len(a.models) > len(SERIES):
        p.error(f"at most {len(SERIES)} models")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    out_names, in_names = list(var_groups()), list(input_groups())
    results, saved = {}, {}
    for item in a.models:
        label, sep, rest = item.partition("=")
        ckpt, sep2, forcing = rest.rpartition(":")
        if not (sep and sep2) or forcing not in ("real", "noise"):
            p.error(f'expected "label=checkpoint:real|noise", got {item!r}')
        print(f"{label}: {ckpt} with {forcing} forcing", flush=True)
        maps, totals, when = analyse(
            a.config, ckpt, forcing, a.dates, a.probes, a.seed, a.out_dir
        )
        g = grouped(totals)  # (date, probe, out, in_group)
        per_date = g.mean(1)  # (date, out, in_group)
        share = per_date / per_date.sum(-1, keepdims=True)
        results[label] = dict(
            norm2=per_date.mean(0), share=share.mean(0), share_dates=share, when=when
        )
        saved[f"{label}/maps"] = maps
        saved[f"{label}/totals"] = totals
    np.savez_compressed(
        a.out_dir / "sensitivity.npz",
        **saved,
        out_groups=np.array(out_names),
        in_groups=np.array(in_names),
    )
    rows = []
    for label, r in results.items():
        for i, o in enumerate(out_names):
            for j, n in enumerate(in_names):
                rows.append(
                    dict(
                        model=label,
                        output=o,
                        input=n,
                        norm2=r["norm2"][i, j],
                        share=r["share"][i, j],
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(a.out_dir / "shares.csv", index=False)
    is_forcing = np.array([n in FORCING_GROUPS for n in in_names])

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "semibold",
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "figure.facecolor": "#fcfcfb",
            "axes.facecolor": "#fcfcfb",
        }
    )
    figs = {}

    # 1. heat maps of the shares, log scale, one panel per model
    fig, axs = plt.subplots(
        len(results),
        1,
        figsize=(13, 2.9 * len(results) + 0.8),
        constrained_layout=True,
        squeeze=False,
    )
    for ax, (label, r) in zip(axs[:, 0], results.items()):
        im = ax.imshow(
            np.log10(np.maximum(r["share"], 1e-10)),
            cmap="Blues",
            vmin=-9,
            vmax=0,
            aspect="auto",
        )
        ax.set_yticks(range(len(out_names)), out_names)
        ax.set_xticks(range(len(in_names)), in_names, rotation=60, ha="right")
        ax.axvline(is_forcing.argmax() - 0.5, color=INK, lw=1)
        ax.set_title(f"{label}: share of each input in the sensitivity of each output")
        style(ax)
    fig.colorbar(im, ax=axs[:, 0], label="log10 share (rows sum to 1)", shrink=0.8)
    fig.suptitle(
        "One-step input-gradient sensitivity, ‖∂ increment / ∂ input‖²_F, normalized units; "
        f"mean over {a.dates} start dates; right of the line: forcing",
        color=INK,
    )
    figs["sensitivity_heatmap"] = fig

    # 2. forcing share per output group, one bar per model, log axis, spread over dates
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    width = 0.8 / len(results)
    x = np.arange(len(out_names))
    for i, ((label, r), color) in enumerate(zip(results.items(), SERIES)):
        f_dates = r["share_dates"][..., is_forcing].sum(-1)  # (date, out)
        mean = f_dates.mean(0)
        ax.bar(
            x + (i - (len(results) - 1) / 2) * width,
            mean,
            width * 0.92,
            color=color,
            label=label,
        )
        ax.errorbar(
            x + (i - (len(results) - 1) / 2) * width,
            mean,
            yerr=[mean - f_dates.min(0), f_dates.max(0) - mean],
            fmt="none",
            ecolor=INK2,
            lw=0.8,
            capsize=2,
        )
    ax.set_yscale("log")
    ax.set_xticks(x, out_names)
    ax.set_ylabel("forcing share of the sensitivity")
    ax.set_title(
        "How much each output's one-step increment depends on the forcing "
        "(bars: mean over start dates, whiskers: min–max)"
    )
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    style(ax)
    figs["forcing_share"] = fig

    # 3. maps: sensitivity of all outputs to the heat flux and to the wind stress
    idx = input_groups()
    pick = {
        "heat flux (hfds, both times)": [*idx["hfds (t−1)"], *idx["hfds (t)"]],
        "wind stress (tauuo, tauvo, both times)": [
            *idx["tauuo (t−1)"],
            *idx["tauuo (t)"],
            *idx["tauvo (t−1)"],
            *idx["tauvo (t)"],
        ],
    }
    fields = {
        (label, name): np.sqrt(saved[f"{label}/maps"].sum(0)[chans].sum(0))
        for label in results
        for name, chans in pick.items()
    }
    positive = np.concatenate([f[f > 0] for f in fields.values()])
    lo, hi = np.percentile(positive, [1, 99.9])
    fig, axs = plt.subplots(
        len(results),
        len(pick),
        figsize=(12, 2.9 * len(results) + 0.6),
        constrained_layout=True,
        squeeze=False,
    )
    for r_i, label in enumerate(results):
        for c_i, name in enumerate(pick):
            ax = axs[r_i, c_i]
            f = np.where(fields[(label, name)] > 0, fields[(label, name)], np.nan)
            im = ax.imshow(
                f,
                origin="lower",
                cmap="Blues",
                norm=matplotlib.colors.LogNorm(vmin=lo, vmax=hi),
            )
            ax.set_title(f"{label}: {name}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.colorbar(
        im, ax=axs, label="‖∂ all increments / ∂ input at the cell‖ (log)", shrink=0.8
    )
    fig.suptitle(
        "Where the forcing matters: gradient norm per input cell, same scale "
        "for all panels; white: land or zero",
        color=INK,
    )
    figs["forcing_maps"] = fig

    for name, fig in figs.items():
        fig.savefig(a.out_dir / f"{name}.png", dpi=150)
        fig.savefig(a.out_dir / f"{name}.pdf")
    print("wrote", a.out_dir)

    summary = {
        f"forcing_share/{label}/{o}": float(r["share"][i, is_forcing].sum())
        for label, r in results.items()
        for i, o in enumerate(out_names)
    }
    for k, v in summary.items():
        print(f"{k}: {v:.3e}")
    if not a.no_wandb:
        cfg = EvalConfig.from_yaml_and_cli([a.config])
        wb_cfg = cfg.experiment.wandb.model_dump()
        if a.group:
            wb_cfg["group"] = a.group
        run = wandb.init(
            **wb_cfg,
            name=a.name,
            dir=a.out_dir,
            job_type="gradient_sensitivity",
            config={
                "models": a.models,
                "dates": a.dates,
                "probes": a.probes,
                "seed": a.seed,
                "start_dates": {lab: r["when"] for lab, r in results.items()},
            },
        )
        run.log(
            {
                **{n: wandb.Image(str(a.out_dir / f"{n}.png")) for n in figs},
                "shares": wandb.Table(dataframe=table),
            }
        )
        run.summary.update(summary)
        run.finish()
        print("logged to W&B run", run.id)


if __name__ == "__main__":
    main()
