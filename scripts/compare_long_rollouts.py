"""Compare long rollouts (ohc.csv of long_rollout.py) in one figure, as annual means.

Panels: OHC / OHC0, volume-mean temperature, surface means of temperature, salinity and
sea surface height, and the annual maximum of |T| anywhere. One line per run, in the order
given. The figure is saved as PNG and PDF and, unless --no-wandb, logged to a new W&B run.

    python scripts/compare_long_rollouts.py configs/eval.yaml OUT_DIR
        "label=run folder" "label=run folder" ... [--max-years 200] [--name NAME] [--group G]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import wandb

from ocean_emulators.config import EvalConfig

# reference categorical palette (dataviz skill), fixed order; text in ink colors
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"

# column of ohc.csv, panel title, unit, annual reduction
PANELS = [
    ("ohc_ratio", "Global ocean heat content / initial", "OHC / OHC$_0$", "mean"),
    ("t_vol_mean", "Volume-mean temperature", "°C", "mean"),
    ("sst_mean", "Surface-mean temperature", "°C", "mean"),
    ("sss_mean", "Surface-mean salinity", "psu", "mean"),
    ("zos_mean", "Mean sea surface height", "m", "mean"),
    ("t_absmax", "Largest |T| in any ocean cell (annual max)", "°C", "max"),
]


def annual(df: pd.DataFrame, max_years: float) -> pd.DataFrame:
    """Annual means (annual max for t_absmax) of the states in [0, max_years)."""
    df = df[(df.model_year >= 0) & (df.model_year < max_years)].copy()
    df["year"] = df.model_year.astype(int)
    g = df.groupby("year")
    out = g[[c for c, *_, how in PANELS if how == "mean"]].mean()
    out["t_absmax"] = g.t_absmax.max()
    return out


def end_labels(ax, annual_by_label, col, gap_pt=11.0):
    """Direct labels at the line ends, in ink, pushed apart vertically so they do not overlap."""
    ax.figure.canvas.draw()  # final axis limits
    to_px = ax.transData.transform
    gap = gap_pt * ax.figure.dpi / 72
    ends = sorted(
        (to_px((ann.index[-1] + 0.5, ann[col].iloc[-1]))[1], label, ann)
        for label, ann in annual_by_label.items()
    )
    placed: list[float] = []
    for y, *_ in ends:
        placed.append(max(y, placed[-1] + gap) if placed else y)
    shift = (placed[-1] - ends[-1][0]) / 2 if len(placed) > 1 else 0.0
    for y_new, (y, label, ann) in zip(placed, ends):
        ax.annotate(
            label,
            (ann.index[-1] + 0.5, ann[col].iloc[-1]),
            xytext=(4, (y_new - shift - y) * 72 / ax.figure.dpi),
            textcoords="offset points",
            va="center",
            color=INK2,
            fontsize=8,
        )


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
    p.add_argument("config", help="evaluation config (W&B settings)")
    p.add_argument("out_dir", type=Path)
    p.add_argument("runs", nargs="+", help='"label=run folder", in plotting order')
    p.add_argument("--max-years", type=float, default=200.0)
    p.add_argument("--name", default="long_rollout_comparison")
    p.add_argument("--group", help="W&B group (default: the config's)")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if len(a.runs) > len(SERIES):
        p.error(f"at most {len(SERIES)} runs in one figure")

    runs = {}
    for item in a.runs:
        label, sep, folder = item.partition("=")
        if not sep:
            p.error(f'expected "label=run folder", got {item!r}')
        run_dir = Path(folder)
        df = pd.read_csv(run_dir / "ohc.csv").sort_values("model_day")
        if df.model_year.max() < a.max_years - 1:
            raise ValueError(
                f"{run_dir} reaches {df.model_year.max():.1f} years, less than {a.max_years}"
            )
        meta = json.loads((run_dir / "meta.json").read_text())
        runs[label] = (annual(df, a.max_years), meta, run_dir)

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
        3, 2, figsize=(13, 11), sharex=True, constrained_layout=True
    )
    for ax, (col, title, unit, how) in zip(axs.flat, PANELS):
        first = next(iter(runs.values()))[0][col].iloc[0]
        if col == "ohc_ratio":
            ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
        for (label, (ann, _, _)), color in zip(runs.items(), SERIES):
            ax.plot(ann.index + 0.5, ann[col], color=color, lw=2, label=label)
        if col != "ohc_ratio":
            ax.axhline(first, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.set_xlim(0, a.max_years * 1.18)  # room for the end labels
        style(ax)
    for ax in axs[-1]:
        ax.set_xlabel("Model year")
    axs[0, 0].legend(frameon=False, loc="upper left")
    start = {m["start"] for _, m, _ in runs.values()}
    fig.suptitle(
        f"Long rollouts of the 1° residual Samudra 2, annual means; initial state OM4 "
        f"{', '.join(sorted(start))}; dashed: initial value",
        color=INK,
        fontsize=12,
    )

    # after the layout is complete, so the label spacing is right
    for ax, (col, *_) in zip(axs.flat, PANELS):
        end_labels(ax, {lab: r[0] for lab, r in runs.items()}, col)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / a.name
    fig.savefig(out.with_suffix(".png"), dpi=150)
    fig.savefig(out.with_suffix(".pdf"))
    print("wrote", out.with_suffix(".png"), out.with_suffix(".pdf"))
    table = pd.concat(
        {label: ann for label, (ann, _, _) in runs.items()}, names=["run", "year"]
    )
    table.to_csv(out.with_suffix(".csv"))

    if not a.no_wandb:
        cfg = EvalConfig.from_yaml_and_cli([a.config])
        wb_cfg = cfg.experiment.wandb.model_dump()
        if a.group:
            wb_cfg["group"] = a.group
        run = wandb.init(
            **wb_cfg,
            name=a.name,
            dir=a.out_dir,
            job_type="long_rollout_comparison",
            config={
                "runs": {label: str(d) for label, (_, _, d) in runs.items()},
                "ckpts": {label: m.get("ckpt") for label, (_, m, _) in runs.items()},
                "max_years": a.max_years,
            },
        )
        run.log(
            {
                "comparison_figure": wandb.Image(str(out.with_suffix(".png"))),
                "annual_means": wandb.Table(dataframe=table.reset_index()),
            }
        )
        run.finish()
        print("logged to W&B run", run.id)


if __name__ == "__main__":
    main()
