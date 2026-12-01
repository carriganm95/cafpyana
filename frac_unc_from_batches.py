#!/usr/bin/env python3
"""Fractional flux / GENIE uncertainty on the selected MC event rate, from the MC batch
pickles written by run_event_selection_map.py when run with -mc_univ_syst Flux,GENIE."""
import argparse, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.environ.get("CAFPYANA_WD", os.getcwd()))
from pyanalib.chunked_selection import aggregate_chunk_files

p = argparse.ArgumentParser()
p.add_argument("--batches", required=True, help="dir with mc__batch_*.pkl")
p.add_argument("--out", required=True, help="output dir for plots")
p.add_argument("--stage", default="", help="stage key (default: last stage that has universe histograms)")
p.add_argument("--min_events", type=float, default=0.0, help="blank bins with fewer nominal MC entries than this")
args = p.parse_args()


def selection_xlabels():
    """x-axis labels exactly as in the selection plots (var_labels[0] of each variable)."""
    try:
        from analysis_village.nueNp0Pi.config import stages
        return {vc.var_save_name: vc.var_labels[0] for vc in stages.EVT_BREAKDOWN_VARS
                if getattr(vc, "var_labels", None)}
    except Exception as e:
        print("note: could not read labels from the config (%s); using variable names" % e)
        return {}


XLABELS = selection_xlabels()

files = sorted(glob.glob(os.path.join(args.batches, "mc__batch_*.pkl")))
if not files:
    sys.exit(f"no mc__batch_*.pkl in {args.batches}")
merged = aggregate_chunk_files(files)
print(f"merged {len(files)} MC batch pickle(s)")

with_univ = {k: hd for k, hd in merged["histdata"].items() if getattr(hd, "mc_univ_hist", None)}
if not with_univ:
    sys.exit("no universe histograms found: was the selection run with -mc_univ_syst Flux,GENIE "
             "on dataframes that contain the weights?")
stages_present = [s for s in merged["stage_keys"] if any(k[0] == s for k in with_univ)]
stage = args.stage or stages_present[-1]
print("stages with universe histograms:", stages_present, "| using:", stage)

os.makedirs(args.out, exist_ok=True)
print(f"\n{'variable':32s} {'syst':6s} {'n_univ':>6s} {'N selected':>11s} {'integrated frac. unc.':>22s}")
done = set()
for (stg, _), hd in sorted(with_univ.items()):
    if stg != stage or hd.var_save_name in done:
        continue
    done.add(hd.var_save_name)
    if hd.var_save_name.endswith(("-diff", "-res")):
        continue
    cv = hd.mc_hist.sum(axis=0)
    edges = np.asarray(hd.bins, dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for syst, uh in hd.mc_univ_hist.items():
        if syst not in ("Flux", "GENIE"):
            continue
        univ = np.asarray(uh, dtype=float).sum(axis=1)
        rms = np.sqrt(np.mean((univ - cv[None, :]) ** 2, axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(cv > 0, rms / cv, np.nan)
        if args.min_events > 0:
            frac = np.where(cv >= args.min_events, frac, np.nan)
        tot_cv, tot_u = cv.sum(), univ.sum(axis=1)
        integ = np.sqrt(np.mean((tot_u - tot_cv) ** 2)) / tot_cv if tot_cv > 0 else np.nan
        print(f"{hd.var_save_name:32s} {syst:6s} {univ.shape[0]:6d} {tot_cv:11.1f} {100 * integ:21.2f}%")
        ax.stairs(100 * np.nan_to_num(frac), edges, label=syst, linewidth=2)
    ax.set_xlabel(XLABELS.get(hd.var_save_name, hd.var_save_name))
    ax.set_ylabel("Fractional uncertainty [%]")
    ax.set_ylim(0, 70)
    ax.legend(frameon=False)
    #ax.set_title(f"stage: {stage}", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"frac_unc_{stage}_{hd.var_save_name}.png"), dpi=200)
    plt.close(fig)
print("\nplots written to", args.out)
