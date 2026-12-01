#!/usr/bin/env python3
"""Knob-by-knob fractional uncertainty on the selected MC event rate.

For every plotted variable, two figures:
  knobs_flux_<var>.png   : Flux total + every flux knob
  knobs_genie_<var>.png  : GENIE total (all knobs) + the TOP_N largest GENIE knobs
plus knob_ranking.csv with the integrated uncertainty of every knob.

  python knob_breakdown.py --batches <dir with mc__batch_*.pkl> --out <plot dir>
"""
import argparse, csv, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================ EDIT HERE ============================
STYLE = dict(
    figsize=(9, 4.8),
    ymax_flux=20,              # y-axis top for the flux plots [%]; None = automatic
    ymax_genie=50,             # y-axis top for the GENIE plots [%]; None = automatic
    ylabel="Fractional uncertainty [%]",
    top_n_genie=10,            # how many individual GENIE knobs to draw
    total_color="black",
    total_linewidth=2.5,
    knob_linewidth=1.3,
    legend_fontsize=7.5,
    legend_ncol=1,
    legend_outside=True,       # True: legend to the right of the axes, so it never covers the lines
    title_flux="Flux",
    title_genie="GENIE (total = all knobs; top {n} shown)",
    dpi=200,
)
# x-axis labels: by default the same as the selection plots (var_labels[0] in config/plots.py);
# put an entry here to override, e.g. "electron-e": r"$E_e$ [GeV]"
XLABELS = {
}
# ==================================================================

sys.path.insert(0, os.environ.get("CAFPYANA_WD", os.getcwd()))
from pyanalib.chunked_selection import aggregate_chunk_files

p = argparse.ArgumentParser()
p.add_argument("--batches", required=True)
p.add_argument("--out", required=True)
p.add_argument("--stage", default="")
p.add_argument("--vars", default="", help="comma-separated variables (default: all)")
p.add_argument("--rebin", type=int, default=1, help="merge every N adjacent bins")
p.add_argument("--min_per_bin", type=float, default=0.0, help="merge bins until each has this many events")
p.add_argument("--min_events", type=float, default=0.0, help="blank bins with fewer events than this")
p.add_argument("--top", type=int, default=None, help="override STYLE['top_n_genie']")
p.add_argument("--ymax_flux", default=None,
               help="y-axis top for the flux plots [%%]: a number, or 'auto' (fits the tallest line); "
                    "default STYLE['ymax_flux']")
p.add_argument("--ymax_genie", default=None,
               help="y-axis top for the GENIE plots [%%]: a number, or 'auto'; default STYLE['ymax_genie']")
args = p.parse_args()


def ymax_setting(cli, style):
    """None/'auto' -> automatic, otherwise a number. The command line wins over STYLE."""
    v = cli if cli is not None else style
    if v is None or str(v).lower() == "auto":
        return None
    return float(v)
top_n = args.top if args.top is not None else STYLE["top_n_genie"]


def default_xlabels():
    try:
        from analysis_village.nueNp0Pi.config import stages
        out = {}
        for vc in stages.EVT_BREAKDOWN_VARS:
            labs = getattr(vc, "var_labels", None) or []
            if labs:
                out[vc.var_save_name] = labs[0]   # same label as the selection plots
        return out
    except Exception as e:
        print("note: could not read axis labels from the config (%s); using variable names" % e)
        return {}


def bin_groups(cv):
    n = len(cv)
    groups = [list(range(i, min(i + args.rebin, n))) for i in range(0, n, max(args.rebin, 1))]
    if args.min_per_bin > 0:
        merged, cur, tot = [], [], 0.0
        for g in groups:
            cur += g; tot += cv[g].sum()
            if tot >= args.min_per_bin:
                merged.append(cur); cur, tot = [], 0.0
        if cur:
            if merged: merged[-1] += cur
            else: merged.append(cur)
        groups = merged
    return groups


def frac_unc(cv0, univ0, groups):
    cv = np.array([cv0[g].sum() for g in groups])
    univ = np.stack([univ0[:, g].sum(axis=1) for g in groups], axis=1)
    rms = np.sqrt(np.mean((univ - cv[None, :]) ** 2, axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(cv > 0, rms / cv, np.nan)
    if args.min_events > 0:
        f = np.where(cv >= args.min_events, f, np.nan)
    tot = cv.sum()
    integ = np.sqrt(np.mean((univ.sum(axis=1) - tot) ** 2)) / tot if tot > 0 else np.nan
    return f, integ


def nice(tag):
    return tag[2:] if tag[:2] in ("F_", "G_") else tag


files = sorted(glob.glob(os.path.join(args.batches, "mc__batch_*.pkl")))
if not files:
    sys.exit(f"no mc__batch_*.pkl in {args.batches}")
merged = aggregate_chunk_files(files)
with_univ = {k: hd for k, hd in merged["histdata"].items() if getattr(hd, "mc_univ_hist", None)}
if not with_univ:
    sys.exit("no universe histograms found")
stages_present = [s for s in merged["stage_keys"] if any(k[0] == s for k in with_univ)]
stage = args.stage or stages_present[-1]
wanted = set(v.strip() for v in args.vars.split(",") if v.strip())
xlabels = default_xlabels(); xlabels.update(XLABELS)
os.makedirs(args.out, exist_ok=True)
print(f"merged {len(files)} batches | stage: {stage}")

rows, done, printed = [], set(), False
for (stg, _), hd in sorted(with_univ.items()):
    var = hd.var_save_name
    if stg != stage or var in done or (wanted and var not in wanted):
        continue
    done.add(var)
    cv0 = hd.mc_hist.sum(axis=0)
    edges0 = np.asarray(hd.bins, dtype=float)
    groups = bin_groups(cv0)
    edges = np.array([edges0[g[0]] for g in groups] + [edges0[groups[-1][-1] + 1]])
    res = {}
    # totals use the same universes as the knobs (like-for-like comparison)
    n_knob = min([np.asarray(v).shape[0] for t, v in hd.mc_univ_hist.items() if t[:2] in ("F_", "G_")] or [0])
    for tag, uh in hd.mc_univ_hist.items():
        u = np.asarray(uh, dtype=float)
        if n_knob and tag in ("Flux", "GENIE"):
            u = u[:n_knob]
        res[tag] = frac_unc(cv0, u.sum(axis=1), groups)
        grp = "Flux" if tag == "Flux" or tag.startswith("F_") else "GENIE" if tag == "GENIE" or tag.startswith("G_") else "other"
        rows.append(dict(variable=var, group=grp, knob=tag, integrated_pct=round(100 * res[tag][1], 3)))

    for grp, prefix, title in (("Flux", "F_", STYLE["title_flux"]), ("GENIE", "G_", STYLE["title_genie"].format(n=top_n))):
        knobs = sorted([t for t in res if t.startswith(prefix)], key=lambda t: -np.nan_to_num(res[t][1]))
        shown = knobs if grp == "Flux" else knobs[:top_n]
        if not printed and knobs:
            quad = np.sqrt(np.nansum([res[t][1] ** 2 for t in knobs]))
            tot_txt = "%.2f%%" % (100 * res[grp][1]) if grp in res else "n/a"
            print(f"\n[{var}] {grp}: total {tot_txt} | quadrature sum of {len(knobs)} knobs {100 * quad:.2f}%")
            for t in knobs[:max(top_n, 13)]:
                print(f"   {nice(t):30s} {100 * res[t][1]:6.2f}%")
        fig, ax = plt.subplots(figsize=STYLE["figsize"])
        cmap = plt.get_cmap("tab20")
        tallest = 0.0
        if grp in res:
            y = 100 * np.nan_to_num(res[grp][0])
            tallest = max(tallest, float(np.max(y)) if y.size else 0.0)
            ax.stairs(y, edges, color=STYLE["total_color"],
                      linewidth=STYLE["total_linewidth"], label="Total")
        for i, t in enumerate(shown):
            y = 100 * np.nan_to_num(res[t][0])
            tallest = max(tallest, float(np.max(y)) if y.size else 0.0)
            ax.stairs(y, edges, color=cmap(i % 20),
                      linewidth=STYLE["knob_linewidth"], label=nice(t))
        ax.set_xlabel(xlabels.get(var, var))
        ax.set_ylabel(STYLE["ylabel"])
        ymax = (ymax_setting(args.ymax_flux, STYLE["ymax_flux"]) if grp == "Flux"
                else ymax_setting(args.ymax_genie, STYLE["ymax_genie"]))
        if ymax is None:                      # automatic: 10% above the tallest line
            ymax = 1.1 * tallest if tallest > 0 else 1.0
        if tallest > ymax:
            print(f"   note: {grp} {var}: tallest line {tallest:.1f}% is above the y-axis top {ymax:g}%")
        ax.set_ylim(0, ymax)
        ax.set_title(title, fontsize=10)
        if STYLE["legend_outside"]:
            ax.legend(frameon=False, fontsize=STYLE["legend_fontsize"], ncol=STYLE["legend_ncol"],
                      loc="upper left", bbox_to_anchor=(1.01, 1.0))
        else:
            ax.legend(frameon=False, fontsize=STYLE["legend_fontsize"], ncol=STYLE["legend_ncol"])
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"knobs_{grp.lower()}_{var}.png"), dpi=STYLE["dpi"])
        plt.close(fig)
    printed = True

with open(os.path.join(args.out, "knob_ranking.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["variable", "group", "knob", "integrated_pct"])
    w.writeheader(); w.writerows(rows)
print("\nplots and knob_ranking.csv written to", args.out)
