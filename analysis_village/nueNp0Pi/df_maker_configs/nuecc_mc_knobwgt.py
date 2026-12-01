# Same tables as nuecc_mc_systwgt.py, plus per-knob universes in mcnu:
# "Flux" total (FLUX_TOTAL_NUNIV), "GENIE" total (GENIE_TOTAL_NUNIV) and
# "F_<knob>"/"G_<knob>" groups (KNOB_NUNIV each, float32).
from analysis_village.nueNp0Pi.makedf.make_nueccdf import *
from analysis_village.nueNp0Pi.makedf import fast_slim_syst
from pyanalib.pandas_helpers import multicol_concat
fast_slim_syst.install()

FLUX_TOTAL_NUNIV = 1000   # flux knobs store 1000 universes
GENIE_TOTAL_NUNIV = 100   # GENIE multisim knobs store only 100
KNOB_NUNIV = 100


def make_mcnudf_nuecc_knobwgt(f):
    mcdf = make_mcnudf_nuecc(f, include_weights=True, slim=True, wgt_types=["bnb", "genie"],
                             multisim_nuniv=FLUX_TOTAL_NUNIV, genie_multisim_nuniv=GENIE_TOTAL_NUNIV)
    ind = mcdf[[c for c in mcdf.columns if c[0] == "ind"]].iloc[:, 0]
    knobdf = fast_slim_syst.fast_knob_syst(f, fast_slim_syst.knob_tags(), ind, nuniv=KNOB_NUNIV)
    return multicol_concat(mcdf, knobdf)


DFS   = [make_nueNp0Pi_df, make_spine_part_df, make_hdrdf, make_potdf_bnb, make_mcnudf_nuecc_knobwgt]
NAMES = ["evt", "trk", "hdr", "pot", "mcnu"]
