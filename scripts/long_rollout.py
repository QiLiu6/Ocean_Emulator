"""Long rollout of the residual model under repeated forcing, tracking ocean heat content (OHC).

Protocol of the original Samudra multi-century runs: a 10-year forcing window (default
2002-01-03 .. 2011-12-29) is repeated, and hfds / hfds_anomalies are shifted by one
constant so that the net surface heat flux over the window is zero. The initial condition
is the OM4 state at the start of the window.

With --data.forcing=false the forcing is replaced by noise: model step k gets the same
N(0, 1) draw as in eval.py (`noise_forcing`, seed experiment.rand_seed), new in every step.
The window then only sets the initial condition; no heat flux is removed.

The rollout never stops early. OHC/OHC0 outside [1/ratio, ratio] and non-finite values are
only flagged (summary.json and W&B). OHC = rho0 * cp * sum(T * dz * area) over ocean cells,
with T in degrees C.

    python scripts/long_rollout.py configs/eval.yaml              # 200 years
    python scripts/long_rollout.py configs/eval.yaml --resume     # continue from the last restart
    python scripts/long_rollout.py configs/eval.yaml --ckpt_path=<ckpt> --data.forcing=false
                        # other arguments are options of the evaluation config
    python scripts/long_rollout.py configs/eval.yaml --validate runs/<eval>/predictions.zarr
                        # 5 steps from 2014-10-05, compared to a forecast made by eval.py

Outputs in <base_output_dir>/<name>: ohc.csv (every state), snapshots/ (one state per year),
restart.pt, final_state.pt, meta.json, summary.json.
"""

import argparse
import csv
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
import wandb
import xarray as xr

from ocean_emulators.config import EvalConfig
from ocean_emulators.constants import (
    BOUNDARY_VARS,
    CP_SW,
    DEPTH_THICKNESS,
    PROGNOSTIC_VARS,
    RHO_0,
    TensorMap,
)
from ocean_emulators.datasets import noise_forcing
from ocean_emulators.eval import Eval
from ocean_emulators.utils.data import spherical_area
from ocean_emulators.utils.logging import handle_logging, handle_warnings

# level interfaces (m): 5, 15, ..., 650 (lev 9), ..., 2100 (lev 13), ..., 6500
LAYERS = {
    "ohc_0_650m": slice(0, 10),
    "ohc_650_2100m": slice(10, 14),
    "ohc_2100m_bottom": slice(14, 19),
}
SET_BY_SCRIPT = (
    "--experiment.name",
    "--inference_time.start",
    "--inference_time.end",
)
DAYS_PER_YEAR = 365.25
STEP_DAYS = 5

log = logging.getLogger("long_rollout")


def parse():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    p.add_argument(
        "config",
        help="evaluation config: data, checkpoint, output folder and W&B settings",
    )
    p.add_argument(
        "--name", default="long_rollout_2002_netzero", help="name of the run"
    )
    p.add_argument(
        "--start",
        default="2002-01-03",
        help="first state of the forcing window (= initial condition)",
    )
    p.add_argument(
        "--end", default="2011-12-29", help="last state of the forcing window"
    )
    p.add_argument(
        "--no-shift",
        action="store_true",
        help="do not remove the net heat flux of the window",
    )
    p.add_argument("--max-years", type=float, default=200.0)
    p.add_argument(
        "--max-steps", type=int, help="number of model steps (overrides --max-years)"
    )
    p.add_argument(
        "--ratio",
        type=float,
        default=10.0,
        help="flag when OHC/OHC0 > ratio or < 1/ratio",
    )
    p.add_argument(
        "--restart-years", type=float, default=50.0, help="time between restart files"
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument(
        "--validate",
        type=Path,
        metavar="ZARR",
        help="compare 5 steps from 2014-10-05 to this forecast",
    )
    args, overrides = p.parse_known_args()
    for o in overrides:
        if not o.startswith("--") or o.split("=")[0] in SET_BY_SCRIPT:
            p.error(f"not an option of the evaluation config this script can set: {o}")
    args.overrides = overrides
    if args.validate:
        args.name, args.start, args.end = (
            "long_rollout_validate",
            "2014-10-05",
            "2015-02-07",
        )
        args.no_shift, args.max_steps, args.no_wandb = True, 5, True
    return args


def build_eval(args):
    """The model and the data of the forcing window, plus the W&B settings of the config."""
    # States past the window end, so that the last forcing pair also has a target
    end = np.datetime64(args.end) + np.timedelta64(15, "D")
    cfg = EvalConfig.from_yaml_and_cli(
        [
            args.config,
            *args.overrides,
            f"--experiment.name={args.name}",
            f"--inference_time.start={args.start}",
            f"--inference_time.end={end}",
        ]
    )
    if cfg.data.time_reversed:
        raise NotImplementedError(
            "long rollouts of a time-reversed model (forcing window and net heat flux "
            "are set up for forward time)"
        )
    wandb_cfg = cfg.experiment.wandb.model_dump()
    cfg.experiment.wandb.mode = "disabled"  # this script logs its own run
    cfg.experiment.output_dir.mkdir(parents=True, exist_ok=True)
    handle_logging(False, cfg.experiment.output_dir)
    handle_warnings()
    return Eval(cfg), wandb_cfg


def window_length(ds, start, end):
    """Number of forcing pairs (= model steps per cycle) between start and end inclusive."""
    t = ds._times.values
    i0 = int(np.where([str(x)[:10] == start for x in t])[0][0])
    i1 = int(np.where([str(x)[:10] == end for x in t])[0][0])
    assert i0 == 0, (
        f"window start {start} must be the first time of the sliced source, got index {i0}"
    )
    n_states = i1 - i0 + 1
    assert n_states % 2 == 0, (
        f"window must hold an even number of 5-day states, got {n_states}"
    )
    return n_states // 2, t


@torch.no_grad()
def load_forcing(ds, n_pairs, device):
    """Normalized forcing (n_pairs, 8, H, W) at the input times of each model step."""
    blocks = [
        ds.boundary(slice(k, min(k + 73, n_pairs))) for k in range(0, n_pairs, 73)
    ]
    forcing = torch.cat(blocks).to(device)
    assert len(forcing) == n_pairs
    return forcing


def net_zero_shift(ev, t_sel, n_states):
    """Constant c [W m-2] with sum_t sum_xy (hfds - c) A = 0 over wet surface cells of the window."""
    hfds = ev.src.data["hfds"].sel(time=slice(t_sel[0], t_sel[n_states - 1]))
    assert hfds.sizes["time"] == n_states, (hfds.sizes, n_states)
    hfds = hfds.values.astype(np.float64)
    wet = ev.src.masks.boundary.numpy()
    area = spherical_area(ev.src.data).numpy()
    a = np.where(wet, area, 0.0)
    flux = np.nansum(np.where(wet, hfds, 0.0) * a, axis=(1, 2))  # W per state
    return float(flux.sum() / (a.sum() * n_states))


def repeated_forcing(args, ev, ds, n_pairs, times, dev):
    """Forcing of one window cycle on the device, net heat flux removed unless --no-shift."""
    n_states = 2 * n_pairs
    net_flux = net_zero_shift(ev, times, n_states)
    c = 0.0 if args.no_shift else net_flux
    log.info(
        f"net heat flux over the window: {net_flux:.6f} W m-2; removed: {c:.6f} W m-2"
    )
    forcing = load_forcing(ds, n_pairs, dev)
    wet_surf = ev.src.masks.boundary.to(dev)
    boundary = ev.src.filter(BOUNDARY_VARS)
    bmean, bstd = (
        {v: float(stat[v]) for v in BOUNDARY_VARS}
        for stat in (boundary.means, boundary.stds)
    )
    # Check the channel order: the first forcing pair must give back the raw fields
    raw = boundary.data.sel(time=slice(times[0], times[1]))
    for j, v in enumerate(BOUNDARY_VARS):
        for t in range(2):
            fv = forcing[0, 4 * t + j].double().cpu().numpy() * bstd[v] + bmean[v]
            rv = raw[v].isel(time=t).values
            m = wet_surf.cpu().numpy() & np.isfinite(rv)
            assert np.allclose(
                fv[m], rv[m], rtol=1e-4, atol=1e-4 * np.abs(rv[m]).max()
            ), f"wrong forcing {v} t={t}"
    for v in ("hfds", "hfds_anomalies"):
        for ch in (BOUNDARY_VARS.index(v), 4 + BOUNDARY_VARS.index(v)):
            forcing[:, ch] = torch.where(
                wet_surf, forcing[:, ch] - c / bstd[v], forcing[:, ch]
            )
    log.info(
        f"forcing tensor {tuple(forcing.shape)} on {dev}, {forcing.numel() * 4 / 2**30:.2f} GiB"
    )
    return forcing, c


class OHC:
    def __init__(self, ev, device):
        tm = TensorMap.get_instance()
        self.norm = ev.normalize
        self.it = tm.VAR_3D_IDX["thetao"].long().to(device)
        self.is_ = tm.VAR_3D_IDX["so"].long().to(device)
        self.iz = PROGNOSTIC_VARS.index("zos")
        area = spherical_area(ev.src.data).to(device, torch.float64)
        dz = torch.tensor(DEPTH_THICKNESS, dtype=torch.float64, device=device)
        self.w3 = dz[:, None, None] * area  # (19, H, W) cell volume
        self.area = area
        self.wet = ev.src.masks.prognostic.to(device)  # (77, H, W)
        self.wet_t = self.wet[self.it]
        self.wet_s = self.wet[self.is_[0]]
        self.vol = (self.w3 * self.wet_t).sum()
        self.area_wet = (area * self.wet_s).sum()

    def unnorm(self, z):  # z: (2, 77, H, W) normalized -> physical, NaN on land
        return self.norm.unnormalize_tensor_prognostic(z, fill_value=float("nan"))

    def diagnostics(self, z):
        """z: (n, 77, H, W) normalized states -> (n, k) float64 tensor of diagnostics (see COLUMNS)."""
        x = self.unnorm(z)
        T = torch.where(self.wet_t, x[:, self.it].double(), 0.0)
        per_lev = RHO_0 * CP_SW * (T * self.w3).sum(dim=(-2, -1))  # (n, 19) J
        ohc = per_lev.sum(1)
        layers = [per_lev[:, s].sum(1) for s in LAYERS.values()]
        tvol = (T * self.w3).sum(dim=(1, 2, 3)) / self.vol
        sst = (T[:, 0] * self.area).sum(dim=(-2, -1)) / self.area_wet
        S0 = torch.where(self.wet_s, x[:, self.is_[0]].double(), 0.0)
        sss = (S0 * self.area).sum(dim=(-2, -1)) / self.area_wet
        Z = torch.where(self.wet_s, x[:, self.iz].double(), 0.0)
        zos = (Z * self.area).sum(dim=(-2, -1)) / self.area_wet
        tmax = torch.where(self.wet_t, x[:, self.it].double().abs(), 0.0).amax(
            dim=(1, 2, 3)
        )
        finite = (
            torch.where(self.wet, torch.isfinite(x), True).all(dim=(1, 2, 3)).double()
        )
        return torch.stack([ohc, *layers, tvol, sst, sss, zos, tmax, finite], dim=1)

    def snapshot(
        self, z
    ):  # one normalized state (77, H, W) -> dict of float32 numpy fields
        x = self.unnorm(z[None])[0]
        T = x[self.it]
        zonal = torch.nanmean(T, dim=-1)  # (19, H)
        return {
            "sst": T[0].float().cpu().numpy(),
            "sss": x[self.is_[0]].float().cpu().numpy(),
            "zos": x[self.iz].float().cpu().numpy(),
            "thetao_zonal": zonal.float().cpu().numpy(),
        }


COLUMNS = [
    "ohc",
    *LAYERS,
    "t_vol_mean",
    "sst_mean",
    "sss_mean",
    "zos_mean",
    "t_absmax",
    "finite",
]
HEADER = [
    "step",
    "slot",
    "model_day",
    "model_year",
    "cycle",
    "forcing_date",
    *COLUMNS,
    "ohc_ratio",
    "ohc_anom",
]


def save_restart(path, z, k, state):
    tmp = path.with_suffix(".tmp")
    torch.save({"z": z.cpu(), "k": k, **state}, tmp)
    tmp.replace(path)


def main():
    args = parse()
    t0 = time.perf_counter()
    ev, wandb_cfg = build_eval(args)
    out_dir, dev, model = ev.output_dir, ev.device, ev.model
    ds = ev.inference_dataset
    n_pairs, times = window_length(ds, args.start, args.end)
    n_states = 2 * n_pairs
    log.info(
        f"forcing window {args.start} .. {args.end}: {n_states} states, {n_pairs} model steps per cycle"
    )

    noise = not ev.cfg.data.forcing
    seed = ev.cfg.experiment.rand_seed
    if noise:
        forcing, c = None, None
        log.info(f"forcing: N(0, 1) noise, new every step, seed {seed}")
    else:
        forcing, c = repeated_forcing(args, ev, ds, n_pairs, times, dev)
    wet_surf_cpu = ev.src.masks.boundary
    diag = OHC(ev, dev)
    max_steps = args.max_steps or int(
        math.ceil(args.max_years * DAYS_PER_YEAR / (2 * STEP_DAYS))
    )
    restart_every = max(
        1, int(round(args.restart_years * DAYS_PER_YEAR / (2 * STEP_DAYS)))
    )
    restart_path = out_dir / "restart.pt"
    csv_path = out_dir / "ohc.csv"
    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(exist_ok=True)
    win_dates = [str(x)[:10] for x in times[:n_states]]

    # ---------------------------------------------------------------- initial state / resume
    if args.resume and restart_path.exists():
        r = torch.load(restart_path, map_location="cpu", weights_only=False)
        z, k_start, ohc0, run_id = r["z"].to(dev), r["k"], r["ohc0"], r.get("wandb_id")
        rows = [
            row for row in csv.DictReader(open(csv_path)) if int(row["step"]) < k_start
        ]
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerows(
                [HEADER, *([row[name] for name in HEADER] for row in rows)]
            )
        log.info(
            f"resumed at step {k_start} ({k_start * 2 * STEP_DAYS / DAYS_PER_YEAR:.1f} model years)"
        )
    else:
        z = ds.initial_prognostic.to(dev)  # (1, 154, H, W) normalized, times 0 and 1
        k_start, run_id = 0, None
        d0 = diag.diagnostics(z.view(2, 77, *z.shape[-2:])).cpu().numpy()
        ohc0 = float(d0[0, 0])
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            for slot in range(2):
                w.writerow(
                    [
                        -1,
                        slot,
                        STEP_DAYS * slot,
                        STEP_DAYS * slot / DAYS_PER_YEAR,
                        0,
                        win_dates[slot],
                        *d0[slot],
                        d0[slot, 0] / ohc0,
                        d0[slot, 0] - ohc0,
                    ]
                )
        np.savez_compressed(
            snap_dir / "initial.npz", **diag.snapshot(z.view(2, 77, *z.shape[-2:])[0])
        )
    log.info(
        f"OHC0 = {ohc0:.6e} J; flag if ratio outside [{1 / args.ratio}, {args.ratio}] or non-finite (no stop); "
        f"cap {max_steps} steps ({max_steps * 2 * STEP_DAYS / DAYS_PER_YEAR:.0f} years)"
    )

    meta = {
        "start": args.start,
        "end": args.end,
        "n_pairs": n_pairs,
        "forcing": f"noise, seed {seed}" if noise else "repeated window",
        "hf_shift_W_m2": c,
        "ohc0_J": ohc0,
        "ckpt": str(ev.cfg.ckpt_path),
        "ratio": args.ratio,
        "max_steps": max_steps,
        "rho0": RHO_0,
        "cp": CP_SW,
        "dz": DEPTH_THICKNESS,
        "layers": {k: [v.start, v.stop] for k, v in LAYERS.items()},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))

    wb = None
    if not args.no_wandb:
        wb = wandb.init(
            **wandb_cfg,
            name=args.name,
            id=run_id,
            resume="allow",
            config=meta,
            dir=out_dir,
            job_type="long_rollout",
        )
        run_id = wb.id
        wb.define_metric("model_year")
        wb.define_metric("*", step_metric="model_year")

    # ---------------------------------------------------------------- rollout
    if args.validate:
        val_preds = []
    f = open(csv_path, "a", newline="")
    w = csv.writer(f)
    snaps: dict[str, list] = {}
    snap_block = 0
    k = k_start - 1
    first: dict[str, float | None] = {"ohc_ratio": None, "nonfinite": None}
    t_loop = time.perf_counter()
    H, W = z.shape[-2:]
    with torch.no_grad():
        for k in range(k_start, max_steps):
            if forcing is None:
                f_k = noise_forcing(seed, [k], wet_surf_cpu).to(dev)
            else:
                f_k = forcing[k % n_pairs][None]
            x_in = torch.cat((z, f_k), dim=1)
            z = model.decode_prediction(x_in, model.forward_once(x_in))
            zz = z.view(2, 77, H, W)
            d = diag.diagnostics(zz).cpu().numpy()
            if args.validate:
                val_preds.append(diag.unnorm(zz).cpu())
            hit = {"ohc_ratio": False, "nonfinite": False}
            for slot in range(2):
                day = 2 * STEP_DAYS * (k + 1) + STEP_DAYS * slot
                yr = day / DAYS_PER_YEAR
                ratio = d[slot, 0] / ohc0
                w.writerow(
                    [
                        k,
                        slot,
                        day,
                        yr,
                        (2 * (k + 1) + slot) // n_states,
                        "noise"
                        if noise
                        else win_dates[(2 * (k + 1) + slot) % n_states],
                        *d[slot],
                        ratio,
                        d[slot, 0] - ohc0,
                    ]
                )
                hit["nonfinite"] |= bool(d[slot, -1] < 1 or not np.isfinite(ratio))
                hit["ohc_ratio"] |= bool(ratio > args.ratio or ratio < 1 / args.ratio)
            yr = (2 * STEP_DAYS * (k + 1) + STEP_DAYS) / DAYS_PER_YEAR
            for rule, h in hit.items():  # flags only, never a stop
                if h and first[rule] is None:
                    first[rule] = yr
                    log.warning(
                        f"FLAG {rule} first at step {k} (year {yr:.2f}): OHC ratio {d[1, 0] / ohc0:.4g}; "
                        "continuing"
                    )
            if wb is not None:
                wb.log(
                    {
                        "model_year": yr,
                        "ohc_J": d[1, 0],
                        "ohc_ratio": d[1, 0] / ohc0,
                        "ohc_anom_ZJ": (d[1, 0] - ohc0) / 1e21,
                        **{f"{n}_ZJ": d[1, 1 + i] / 1e21 for i, n in enumerate(LAYERS)},
                        "t_vol_mean": d[1, 4],
                        "sst_mean": d[1, 5],
                        "sss_mean": d[1, 6],
                        "zos_mean": d[1, 7],
                        "t_absmax": d[1, 8],
                        **{f"flag/{r}": int(h) for r, h in hit.items()},
                    }
                )
            # one snapshot per model year (the state that crosses each integer year), grouped in 50-year files
            if int(yr) != int(yr - 2 * STEP_DAYS / DAYS_PER_YEAR):
                block = int(yr) // 50
                if block != snap_block and snaps:
                    np.savez_compressed(
                        snap_dir / f"years_{snap_block * 50:04d}.npz", **_stack(snaps)
                    )
                    snaps = {}
                snap_block = block
                s = diag.snapshot(zz[1])
                s["year"] = np.float64(yr)
                for kk, v in s.items():
                    snaps.setdefault(kk, []).append(v)
            if (k + 1) % 365 == 0:
                f.flush()
                rate = (k + 1 - k_start) / (time.perf_counter() - t_loop)
                log.info(
                    f"step {k + 1}: year {yr:.1f}, OHC ratio {d[1, 0] / ohc0:.6f}, "
                    f"T_vol {d[1, 4]:.4f} C, SST {d[1, 5]:.3f} C, {rate:.2f} steps/s"
                )
            if (k + 1) % restart_every == 0:
                save_restart(restart_path, z, k + 1, {"ohc0": ohc0, "wandb_id": run_id})
                if snaps:
                    np.savez_compressed(
                        snap_dir / f"years_{snap_block * 50:04d}.npz", **_stack(snaps)
                    )
    f.close()
    if snaps:
        np.savez_compressed(
            snap_dir / f"years_{snap_block * 50:04d}.npz", **_stack(snaps)
        )
    if k + 1 > k_start:
        save_restart(restart_path, z, k + 1, {"ohc0": ohc0, "wandb_id": run_id})
        torch.save({"z": z.cpu(), "k": k}, out_dir / "final_state.pt")
    years = (k + 1) * 2 * STEP_DAYS / DAYS_PER_YEAR
    summary = {
        "steps": k + 1,
        "first_flag_year": first,
        "model_years": years,
        "wall_seconds": time.perf_counter() - t0,
        "wandb_id": run_id,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    log.info(
        f"DONE: {k + 1} steps = {years:.1f} model years; {summary['wall_seconds']:.0f} s"
    )
    if wb is not None:
        wb.summary.update(summary)
        wb.finish()
    if args.validate:
        validate(torch.cat(val_preds), args.validate)


def _stack(snaps):
    return {k: np.stack(v) for k, v in snaps.items()}


def validate(pred, forecast_path):
    """Compare the first steps to a forecast of eval.py (same checkpoint, same start).

    Metric per field and state: RMS difference / standard deviation over ocean cells. A wrong
    forcing, normalization or channel order gives 1e-2 or more; GPU rounding gives about 1e-4.
    """
    ref = xr.open_zarr(forecast_path)
    n = pred.shape[0]
    worst0 = 0.0
    for v in (
        "thetao_0",
        "so_0",
        "uo_0",
        "vo_0",
        "zos",
        "thetao_10",
        "so_10",
        "thetao_18",
    ):
        r = torch.from_numpy(ref[v].isel(time=slice(0, n)).values).double()
        p = pred[:, PROGNOSTIC_VARS.index(v)].double()
        rel = []
        for t in range(n):
            m = torch.isfinite(r[t]) & torch.isfinite(p[t])
            rel.append(((p[t] - r[t])[m].pow(2).mean().sqrt() / r[t][m].std()).item())
        worst0 = max(worst0, rel[0])
        print(
            f"VALIDATE {v:10s} rms diff / field std per state: "
            + " ".join(f"{x:.1e}" for x in rel)
        )
    ok = worst0 < 1e-3
    print(
        "VALIDATE",
        "PASS" if ok else "FAIL",
        f"worst first-state relative rms diff {worst0:.2e} (threshold 1e-3)",
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
