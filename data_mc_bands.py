#!/usr/bin/env python3
"""Selected-event distributions: prediction stacked by topology with stat., flux and GENIE
uncertainty bands, and data overlaid.

Top panel   : stack (BNB MC by topology, + off-beam cosmics and dirt if given)
              + hatched total band (stat. + flux + GENIE) + data points
Bottom panel: Data/prediction with the three bands nested around 1
              (stat.; stat. + flux; stat. + flux + GENIE)

Inputs are the batch pickles written by run_event_selection_map.py (all with the same
-selection and NUENP0PI_PLOT_VARS):
  --mc_batches       dir with mc__batch_*.pkl      (run with -mc_univ_syst including Flux,GENIE)
  --data_batches     dir with data__batch_*.pkl
  --offbeam_batches  dir with offbeam__batch_*.pkl (optional: cosmics from off-beam data)
  --dirt_batches     dir with dirt__batch_*.pkl    (optional)

Scaling (as in the branch's event_selection_aggregate.py): BNB MC and dirt to the data POT;
off-beam to the data BNB gates x (1 - f_offbeam). Flux/GENIE vary the BNB MC only (no weights
for dirt; off-beam is data); the stat. band includes the MC, dirt and off-beam statistics.

Normalization (--norm):
  area (default): the prediction scaled to the data integral. The flux/GENIE bands are then
                  shape-only: every universe is scaled to the CV integral before taking the
                  spread, so the overall normalization uncertainty (removed by area
                  normalization) is not counted.
  pot           : prediction scaled to the data exposure; full flux/GENIE uncertainty.

  python data_mc_bands.py --mc_batches <dir> --data_batches <dir> --out <dir> [--norm area|pot]
         [--offbeam_batches <dir>] [--dirt_batches <dir>] [--ratio_ylim 0,3]
"""
import argparse, glob, os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ============================ EDIT HERE ============================
STYLE = dict(
    figsize=(8, 7),
    height_ratios=(3, 1),
    ratio_ylim=None,            # None = automatic (0 up to 2-4, from the data); or e.g. (0.0, 3.0)
    ymax_scale=1.5,             # top of the y axis = this x the highest point (room for the legend)
    band_colors=("#bdbdbd", "#9ecae1", "#fdd49e"),   # stat. | + flux | + GENIE (ratio panel)
    band_alpha=1.0,
    total_hatch="xxx",
    data_label="Data",
    offbeam_label="Cosmics (off-beam)",
    offbeam_color="#cab2d6",
    dirt_label="Dirt",
    dirt_color="black",
    show_chi2=False,            # chi2/ndf (full covariance) in the legend title
    hide_empty_data=True,       # no data point in bins with 0 data events (still used in chi2)
    experiment_text="SBND Internal",
    header_fontsize=11,         # "SBND Internal" (left) and POT note (right), above the frame
    legend_fontsize=8,
    legend_ncol=2,
    dpi=200,
)
XLABELS = {            # override x-axis labels here, e.g. "electron-e": r"$E_e$ [GeV]"
}
XLIMS = {              # x range to draw (zoom); variables not listed use the full bin range
    "electron-softmax-score": (0.90, 1.0),
    "electron-primary-score": (0.99, 1.0),
}
EQUAL_WIDTH = {        # uneven bins drawn with equal width, ticks labelled with the bin edges
    "electron-primary-score",
}
# ==================================================================

sys.path.insert(0, os.environ.get("CAFPYANA_WD", os.getcwd()))
from pyanalib.chunked_selection import aggregate_chunk_files

p = argparse.ArgumentParser()
p.add_argument("--mc_batches", required=True)
p.add_argument("--data_batches", required=True)
p.add_argument("--offbeam_batches", default="")
p.add_argument("--dirt_batches", default="")
p.add_argument("--out", required=True)
p.add_argument("--norm", choices=("area", "pot"), default="area")
p.add_argument("--f_offbeam", type=float, default=0.08,
               help="off-beam scaling factor (1 - f); same default as event_selection_aggregate.py")
p.add_argument("--stage", default="", help="default: last stage with universe histograms")
p.add_argument("--vars", default="", help="comma-separated variables (default: all)")
p.add_argument("--flux_tag", default="Flux")
p.add_argument("--genie_tag", default="GENIE")
p.add_argument("--ratio_ylim", default="", help="Data/MC panel range, e.g. 0,3 (default: automatic)")
args = p.parse_args()

try:
    plt.style.use(os.path.join("analysis_village", "nueNp0Pi", "notebooks", "presentation.mplstyle"))
except Exception:
    pass

META_KEYS = ("chunk_pot", "chunk_gates_bnb", "chunk_cosmic_gates_offbeam")


def load(d, sample):
    files = sorted(glob.glob(os.path.join(d, sample + "__batch_*.pkl")))
    if not files:
        sys.exit("no %s__batch_*.pkl in %s" % (sample, d))
    meta = dict.fromkeys(META_KEYS, 0.0)
    for f in files:
        with open(f, "rb") as fh:
            m = pickle.load(fh).get("meta") or {}
        for k in META_KEYS:
            meta[k] += float(m.get(k, 0.0))
    return aggregate_chunk_files(files), meta, len(files)


def labels_colors(breakdown_type, n_cat):
    try:
        from analysis_village.nueNp0Pi.config import settings
        lab, col = getattr(settings, breakdown_type + "_labels"), getattr(settings, breakdown_type + "_colors")
        if len(lab) == n_cat:
            return list(lab), list(col)
    except Exception:
        pass
    cmap = plt.get_cmap("tab20")
    return ["Category %d" % i for i in range(n_cat)], [cmap(i % 20) for i in range(n_cat)]


def default_xlabels():
    try:
        from analysis_village.nueNp0Pi.config import stages
        return {vc.var_save_name: vc.var_labels[0] for vc in stages.EVT_BREAKDOWN_VARS
                if getattr(vc, "var_labels", None)}
    except Exception:
        return {}


def data_errors(n):
    try:
        from pyanalib.stat_helpers import return_data_stat_err
        lo, hi = return_data_stat_err(np.asarray(n, dtype=float))
        return np.where(n > 0, lo, 0.0), hi   # empty bins keep the 68% upper limit (1.8)
    except Exception:
        e = np.sqrt(n)
        return e, e


def pot_text(pot):
    if pot <= 0:
        return ""
    e = int(np.floor(np.log10(pot)))
    return r"%.2f$\times10^{%d}$ POT" % (pot / 10 ** e, e)


def univ_cov(univ, cv, shape_only):
    """Absolute covariance from universes (n_univ, n_bin) around the CV (n_bin)."""
    if shape_only:
        tot = univ.sum(axis=1, keepdims=True)
        univ = univ * np.where(tot > 0, cv.sum() / tot, 1.0)
    d = univ - cv[None, :]
    return d.T @ d / univ.shape[0]


def ratio(a, b):
    return a / b if b > 0 else 0.0


mc, mmc, n_mc = load(args.mc_batches, "mc")
data, mdata, n_data = load(args.data_batches, "data")
off = load(args.offbeam_batches, "offbeam") if args.offbeam_batches else None
dirt = load(args.dirt_batches, "dirt") if args.dirt_batches else None
print("MC: %d batches, %.3e POT | data: %d batches, %.3e POT, %.3e BNB gates"
      % (n_mc, mmc["chunk_pot"], n_data, mdata["chunk_pot"], mdata["chunk_gates_bnb"]))

# exposure scale factors (relative normalization of the components)
s_mc = ratio(mdata["chunk_pot"], mmc["chunk_pot"])
s_dirt = ratio(mdata["chunk_pot"], dirt[1]["chunk_pot"]) if dirt else 0.0
s_off = (1 - args.f_offbeam) * ratio(mdata["chunk_gates_bnb"], off[1]["chunk_cosmic_gates_offbeam"]) if off else 0.0
if off:
    print("off-beam: %d batches, %.3e gates -> scale %.4g" % (off[2], off[1]["chunk_cosmic_gates_offbeam"], s_off))
if dirt:
    print("dirt: %d batches, %.3e POT -> scale %.4g" % (dirt[2], dirt[1]["chunk_pot"], s_dirt))
needs_exposure = args.norm == "pot" or off or dirt
if needs_exposure and (s_mc <= 0 or (off and s_off <= 0) or (dirt and s_dirt <= 0)):
    sys.exit("POT/gate metadata missing in the batch pickles, which this needs (POT normalization, "
             "or combining off-beam/dirt with the MC)")
if not needs_exposure:
    s_mc = 1.0   # area normalization of the MC alone: the absolute scale does not matter

with_univ = {k: h for k, h in mc["histdata"].items() if getattr(h, "mc_univ_hist", None)}
if not with_univ:
    sys.exit("no universe histograms in the MC batches")
stages_present = [s for s in mc["stage_keys"] if any(k[0] == s for k in with_univ)]
stage = args.stage or stages_present[-1]
wanted = set(v.strip() for v in args.vars.split(",") if v.strip())
xlabels = default_xlabels(); xlabels.update(XLABELS)
shape_only = args.norm == "area"
os.makedirs(args.out, exist_ok=True)
print("stage: %s | normalization: %s%s\n" % (stage, args.norm, " (flux/GENIE shape only)" if shape_only else ""))
print("bin-averaged fractional uncertainty (sum over bins of sigma / sum of prediction):")
print("%-20s %7s %9s %7s %7s %8s %8s %8s %8s %11s" % ("variable", "data", "pred.", "cosmic", "dirt",
                                                    "stat", "flux", "GENIE", "total", "chi2/ndf"))


def component(sample, key, hist_attr, err_attr):
    if sample is None:
        return None, None
    h = sample[0]["histdata"].get(key)
    if h is None or getattr(h, hist_attr, None) is None:
        return None, None
    return np.asarray(getattr(h, hist_attr), dtype=float), np.asarray(getattr(h, err_attr), dtype=float)


done = set()
for key, hd in sorted(with_univ.items()):
    stg, _ = key
    var = hd.var_save_name
    if stg != stage or var in done or (wanted and var not in wanted) or var.endswith(("-diff", "-res")):
        continue
    done.add(var)
    dh = data["histdata"].get(key)
    if dh is None or dh.data_hist is None or np.sum(dh.data_hist) <= 0:
        print("%-20s no data events (truth-level variable?); skipped" % var)
        continue
    for tag in (args.flux_tag, args.genie_tag):
        if tag not in hd.mc_univ_hist:
            sys.exit("%s universes missing for %s" % (tag, var))

    edges = np.asarray(hd.bins, dtype=float)
    nb = len(edges) - 1
    equal_width = var in EQUAL_WIDTH
    # drawing coordinates: the bin edges, or the bin index for equal-width display
    xedges = np.arange(nb + 1, dtype=float) if equal_width else edges
    centers, widths = 0.5 * (xedges[1:] + xedges[:-1]), np.diff(xedges)
    nd = np.asarray(dh.data_hist, dtype=float)
    cat = np.asarray(hd.mc_hist, dtype=float) * s_mc
    stat2 = np.asarray(hd.mc_err2, dtype=float).sum(axis=0) * s_mc ** 2
    oh, oe = component(off, key, "offbeam_hist", "offbeam_err2")
    dhh, de = component(dirt, key, "dirt_hist", "dirt_err2")
    oh = oh * s_off if oh is not None else np.zeros(nb)
    stat2 = stat2 + (oe * s_off ** 2 if oe is not None else 0.0)
    dhh = dhh * s_dirt if dhh is not None else np.zeros(nb)
    stat2 = stat2 + (de * s_dirt ** 2 if de is not None else 0.0)
    fixed = oh + dhh                      # components without flux/GENIE universes
    pred = cat.sum(axis=0) + fixed
    a = nd.sum() / pred.sum() if args.norm == "area" else 1.0
    cat, oh, dhh, fixed, pred, stat2 = cat * a, oh * a, dhh * a, fixed * a, pred * a, stat2 * a ** 2
    cov = {t: univ_cov(np.asarray(hd.mc_univ_hist[t], dtype=float).sum(axis=1) * s_mc * a + fixed[None, :],
                       pred, shape_only)
           for t in (args.flux_tag, args.genie_tag)}
    var_f, var_g = np.diag(cov[args.flux_tag]), np.diag(cov[args.genie_tag])
    s1 = np.sqrt(stat2)
    s2 = np.sqrt(stat2 + var_f)
    s3 = np.sqrt(stat2 + var_f + var_g)

    # chi2 with the full covariance (stat. + flux + GENIE + data stat., CNP)
    ok = (pred > 0) | (nd > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cnp = np.where((nd > 0) & (pred > 0),
                       3.0 / (1.0 / np.maximum(nd, 1e-12) + 2.0 / np.maximum(pred, 1e-12)), pred)
    C = cov[args.flux_tag] + cov[args.genie_tag] + np.diag(stat2 + cnp)
    r = (nd - pred)[ok]
    try:
        chi2 = float(r @ np.linalg.solve(C[np.ix_(ok, ok)], r))
    except np.linalg.LinAlgError:
        chi2 = float("nan")
    ndf = int(ok.sum()) - (1 if args.norm == "area" else 0)

    def avg(s):
        return 100 * np.sum(s) / pred.sum() if pred.sum() > 0 else np.nan
    print("%-20s %7.0f %9.1f %6.1f%% %6.1f%% %7.2f%% %7.2f%% %7.2f%% %7.2f%% %7.1f/%d" % (
        var, nd.sum(), pred.sum(), 100 * oh.sum() / pred.sum(), 100 * dhh.sum() / pred.sum(),
        avg(s1), avg(np.sqrt(var_f)), avg(np.sqrt(var_g)), avg(s3), chi2, ndf))

    labels, colors = labels_colors(hd.breakdown_type, cat.shape[0])
    fig, (ax, rx) = plt.subplots(2, 1, figsize=STYLE["figsize"], sharex=True,
                                 gridspec_kw=dict(height_ratios=STYLE["height_ratios"], hspace=0.05))
    bottom = np.zeros(nb)
    extra = []
    if off:
        extra.append((oh, STYLE["offbeam_color"], STYLE["offbeam_label"]))
    if dirt:
        extra.append((dhh, STYLE["dirt_color"], STYLE["dirt_label"]))
    for h, c, _ in extra:                             # cosmics and dirt at the bottom
        ax.bar(centers, h, width=widths, bottom=bottom, color=c, linewidth=0, zorder=2)
        bottom = bottom + h
    for i in range(cat.shape[0] - 1, -1, -1):        # signal (index 0) drawn last, on top
        ax.bar(centers, cat[i], width=widths, bottom=bottom, color=colors[i], linewidth=0, zorder=2)
        bottom = bottom + cat[i]
    handles = []
    for i in range(cat.shape[0]):
        handles.append(Patch(color=colors[i], label="%s (%.1f%%)" % (labels[i], 100 * cat[i].sum() / pred.sum())))
    for h, c, lab in extra[::-1]:
        handles.append(Patch(color=c, label="%s (%.1f%%)" % (lab, 100 * h.sum() / pred.sum())))
    ax.bar(centers, 2 * s3, width=widths, bottom=pred - s3, facecolor="none", edgecolor="dimgray",
           hatch=STYLE["total_hatch"], linewidth=0, zorder=3)
    handles.append(Patch(facecolor="none", edgecolor="dimgray", hatch=STYLE["total_hatch"],
                         label="Stat. + flux + GENIE"))
    lo, hi = data_errors(nd)
    show = nd > 0 if STYLE["hide_empty_data"] else np.ones(nb, dtype=bool)
    eb = ax.errorbar(centers[show], nd[show], yerr=[lo[show], hi[show]], fmt="o", color="black",
                     markersize=4, zorder=5, label="%s (%d)" % (STYLE["data_label"], nd.sum()))
    handles.insert(0, eb)
    ymax = max(np.max(pred + s3), np.max((nd + hi)[show]) if show.any() else 0.0) * STYLE["ymax_scale"]
    ax.set_ylim(0, ymax if ymax > 0 else 1)
    ax.set_ylabel("Events / bin")
    title = r"$\chi^2$/ndf = %.1f/%d" % (chi2, ndf) if STYLE["show_chi2"] else None
    ax.legend(handles=handles, loc="upper right", fontsize=STYLE["legend_fontsize"],
              ncol=STYLE["legend_ncol"], frameon=False, title=title, title_fontsize=STYLE["legend_fontsize"])
    note = pot_text(mdata["chunk_pot"]) + (" (Area normalized)" if args.norm == "area" else "")
    ax.text(0.0, 1.01, STYLE["experiment_text"], transform=ax.transAxes, ha="left", va="bottom",
            fontweight="bold", fontsize=STYLE["header_fontsize"])
    ax.text(1.0, 1.01, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=STYLE["header_fontsize"])

    with np.errstate(divide="ignore", invalid="ignore"):
        f1, f2, f3 = (np.where(pred > 0, s / pred, 0.0) for s in (s1, s2, s3))
        rat = np.where(pred > 0, nd / pred, np.nan)
        rlo, rhi = np.where(pred > 0, lo / pred, 0.0), np.where(pred > 0, hi / pred, 0.0)
    names = ("Stat.", "Stat. + flux", "Stat. + flux + GENIE")
    for f, c, n in zip((f3, f2, f1), STYLE["band_colors"][::-1], names[::-1]):
        rx.bar(centers, 2 * f, width=widths, bottom=1 - f, color=c, alpha=STYLE["band_alpha"],
               linewidth=0, label=n)
    rx.axhline(1, color="black", linewidth=1)
    if args.ratio_ylim:
        rlim = tuple(float(x) for x in args.ratio_ylim.split(","))
    elif STYLE["ratio_ylim"]:
        rlim = tuple(STYLE["ratio_ylim"])
    else:
        fin = np.isfinite(rat) & show
        top = float(np.max((rat + rhi)[fin])) if fin.any() else 2.0
        rlim = (0.0, float(np.clip(np.ceil(2.2 * top) / 2.0, 2.0, 4.0)))
    rx.errorbar(centers[show], rat[show], yerr=[rlo[show], rhi[show]], fmt="o", color="black", markersize=4)
    above = show & np.isfinite(rat) & (rat > rlim[1])
    if above.any():   # points above the range: arrow at the top edge
        rx.plot(centers[above], np.full(above.sum(), rlim[1] - 0.07 * (rlim[1] - rlim[0])), "^",
                color="black", markersize=7)
    rx.set_ylim(*rlim)
    rx.set_ylabel("Data / pred.")
    rx.set_xlabel(xlabels.get(var, var) + (" (bins not to scale)" if equal_width else ""))
    h, l = rx.get_legend_handles_labels()
    rx.legend(h[::-1], l[::-1], loc="lower left", fontsize=STYLE["legend_fontsize"] - 1, ncol=3, frameon=False)
    x0, x1 = XLIMS.get(var, (edges[0], edges[-1]))
    if equal_width:
        # value -> drawing coordinate; ticks at the bin edges inside the drawn range
        x0, x1 = np.interp([x0, x1], edges, xedges)
        tk = (xedges >= x0 - 1e-9) & (xedges <= x1 + 1e-9)
        rx.set_xticks(xedges[tk])
        rx.set_xticklabels(["%g" % e for e in edges[tk]], rotation=45, ha="right",
                           fontsize=STYLE["legend_fontsize"] + 1)
    rx.set_xlim(x0, x1)
    fig.align_ylabels([ax, rx])
    fig.savefig(os.path.join(args.out, "data_mc_%s.png" % var), dpi=STYLE["dpi"], bbox_inches="tight")
    plt.close(fig)

print("\nplots written to", args.out)
