"""Plot the heat content of a long rollout (ohc.csv of long_rollout.py) against OM4.

Panels: (1) OHC / OHC0 with the flag limits, (2) global OHC anomaly, (3) anomaly by layer,
(4) volume-mean and surface-mean temperature. OM4 covers the forcing window only; its values
are cached in om4_ohc.csv in the run folder.

    python scripts/plot_long_rollout.py configs/eval.yaml <run folder> [--no-wandb]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wandb

from ocean_emulators.config import EvalConfig
from ocean_emulators.constants import CP_SW, DEPTH_THICKNESS, RHO_0
from ocean_emulators.utils.data import spherical_area

DZ = np.array(DEPTH_THICKNESS)

LAYERS = {
    "0–650 m": slice(0, 10),
    "650–2100 m": slice(10, 14),
    "2100 m–bottom": slice(14, 19),
}
LAYER_COLS = ["ohc_0_650m", "ohc_650_2100m", "ohc_2100m_bottom"]
# reference categorical palette (dataviz skill), fixed order
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
DAYS_PER_YEAR = 365.25


def om4_reference(data_cfg, run_dir, meta):
    cache = run_dir / "om4_ohc.csv"
    if cache.exists():
        return pd.read_csv(cache)
    ds = data_cfg.open(use_dask=True).data.sel(time=slice(meta["start"], meta["end"]))
    area = spherical_area(ds).numpy()
    nt = ds.sizes["time"]
    per_lev = np.zeros((nt, 19))
    vol, sst = 0.0, None
    for k in range(19):
        wet = ds[f"mask_{k}"].values.astype(bool)
        T = ds[f"thetao_{k}"].values.astype(np.float64)
        T = np.where(wet[None] & np.isfinite(T), T, 0.0)
        per_lev[:, k] = RHO_0 * CP_SW * DZ[k] * (T * area).sum(axis=(-2, -1))
        vol += DZ[k] * (area * wet).sum()
        if k == 0:
            sst = (T * area).sum(axis=(-2, -1)) / (area * wet).sum()
    df = pd.DataFrame(
        {
            "model_day": 5 * np.arange(nt),
            "ohc": per_lev.sum(1),
            **{c: per_lev[:, s].sum(1) for c, s in zip(LAYER_COLS, LAYERS.values())},
            "t_vol_mean": per_lev.sum(1) / (RHO_0 * CP_SW * vol),
            "sst_mean": sst,
        }
    )
    df["model_year"] = df.model_day / DAYS_PER_YEAR
    df.to_csv(cache, index=False)
    return df


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "config", help="the config used for the rollout (data and W&B settings)"
    )
    p.add_argument("run_dir", type=Path)
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    cfg = EvalConfig.from_yaml_and_cli([a.config])
    meta = json.loads((a.run_dir / "meta.json").read_text())
    summary = (
        json.loads((a.run_dir / "summary.json").read_text())
        if (a.run_dir / "summary.json").exists()
        else {}
    )
    em = pd.read_csv(a.run_dir / "ohc.csv").sort_values("model_day")
    ref = om4_reference(cfg.data, a.run_dir, meta)
    ohc0 = meta["ohc0_J"]
    ref0 = ref.iloc[0]

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "figure.facecolor": "#fcfcfb",
            "axes.facecolor": "#fcfcfb",
        }
    )
    fig, axs = plt.subplots(
        4, 1, figsize=(10, 12.5), sharex=True, constrained_layout=True
    )
    yrs = em.model_year.to_numpy()
    end = yrs.max()

    # 1. ratio, log axis with the flag limits
    ax = axs[0]
    log_axis = bool((em.ohc_ratio > 0).all())
    lo = min(em.ohc_ratio.min(), 1 / meta["ratio"])
    hi = max(em.ohc_ratio.max(), 1.0)
    for r in (1 / meta["ratio"], meta["ratio"]):
        if not log_axis and not lo <= r <= hi:
            continue  # off the linear axis
        ax.axhline(r, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.text(
            end, r, f"  flag at {r:g}×", va="center", ha="left", color=INK2, fontsize=9
        )
    ax.axhline(1, color=GRID, lw=1)
    ax.plot(yrs, em.ohc_ratio, color=BLUE, lw=2, label="Residual emulator")
    ax.plot(
        ref.model_year,
        ref.ohc / ref0.ohc,
        color=ORANGE,
        lw=2,
        label="OM4 (forcing window)",
    )
    # a log axis cannot show a ratio <= 0 (temperatures in °C can make OHC negative)
    if log_axis:
        ax.set_yscale("log")
        ax.set_ylim(0.05, 20)
        ax.set_title("Global ocean heat content relative to the initial state")
    else:
        pad = 0.05 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(
            "Global ocean heat content relative to the initial state "
            "(linear axis: the ratio falls to 0 or below)"
        )
    ax.set_ylabel("OHC / OHC$_0$")
    ax.legend(frameon=False, loc="best")

    # 2. total anomaly
    ax = axs[1]
    ax.axhline(0, color=GRID, lw=1)
    ax.plot(yrs, (em.ohc - ohc0) / 1e21, color=BLUE, lw=2, label="Residual emulator")
    ax.plot(
        ref.model_year,
        (ref.ohc - ref0.ohc) / 1e21,
        color=ORANGE,
        lw=2,
        label="OM4 (forcing window)",
    )
    ax.set_ylabel("OHC anomaly [ZJ]")
    ax.set_title(
        "Global OHC anomaly (net-zero surface heat flux forcing)"
        if meta["hf_shift_W_m2"]
        else "Global OHC anomaly"
    )
    ax.legend(frameon=False, loc="best")

    # 3. layers
    ax = axs[2]
    ax.axhline(0, color=GRID, lw=1)
    first = em.iloc[0]
    for col, name, colr in zip(LAYER_COLS, LAYERS, (BLUE, ORANGE, AQUA)):
        y = (em[col] - first[col]) / 1e21
        ax.plot(yrs, y, color=colr, lw=2, label=name)
        ax.annotate(
            name,
            (yrs[-1], y.iloc[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=INK2,
            fontsize=9,
        )
    ax.set_ylabel("OHC anomaly [ZJ]")
    ax.set_title("Emulator OHC anomaly by layer")
    ax.legend(frameon=False, loc="best")

    # 4. temperatures (same unit, one axis)
    ax = axs[3]
    ax.plot(yrs, em.t_vol_mean, color=BLUE, lw=2, label="Volume mean (emulator)")
    ax.plot(yrs, em.sst_mean, color=AQUA, lw=1.2, label="Surface mean (emulator)")
    ax.plot(
        ref.model_year, ref.t_vol_mean, color=ORANGE, lw=2, label="Volume mean (OM4)"
    )
    ax.plot(
        ref.model_year, ref.sst_mean, color=YELLOW, lw=1.2, label="Surface mean (OM4)"
    )
    ax.set_ylabel("Temperature [°C]")
    ax.set_xlabel(f"Model years since the {meta['start']} initial condition")
    ax.set_title("Global mean temperature")
    ax.legend(frameon=False, loc="best", ncol=2)

    for ax in axs:
        style(ax)
    if meta.get("forcing", "repeated window").startswith("noise"):
        forcing = f"N(0, 1) noise in place of the forcing ({meta['forcing']})"
    else:
        forcing = (
            f"{meta['start'][:4]}–{meta['end'][:4]} forcing cycled, "
            f"HF shift {-meta['hf_shift_W_m2']:+.3f} W m$^{{-2}}$"
        )
    flags = ", ".join(
        f"{k} from year {v:.1f}"
        for k, v in summary.get("first_flag_year", {}).items()
        if v is not None
    )
    fig.suptitle(
        f"1° residual Samudra 2, long rollout {a.run_dir.name}\n{forcing}\n"
        f"checkpoint …/{'/'.join(Path(meta.get('ckpt', '?')).parts[-3:])}\n"
        f"OHC$_0$ = {ohc0:.4e} J; {end:.1f} model years; flags: {flags or 'none'}",
        color=INK,
        fontsize=11,
    )
    out = a.run_dir / "ohc_long_rollout"
    fig.savefig(out.with_suffix(".png"), dpi=150)
    fig.savefig(out.with_suffix(".pdf"))
    print("wrote", out.with_suffix(".png"), out.with_suffix(".pdf"))

    if not a.no_wandb and summary.get("wandb_id"):
        run = wandb.init(
            **cfg.experiment.wandb.model_dump(),
            id=summary["wandb_id"],
            resume="allow",
            dir=a.run_dir,
        )
        run.log({"ohc_figure": wandb.Image(str(out.with_suffix(".png")))})
        run.finish()
        print("logged figure to W&B run", summary["wandb_id"])


if __name__ == "__main__":
    main()
