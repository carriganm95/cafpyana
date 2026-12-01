# Per-knob production: same GENIE list as before, except
#  - ZExpA1-A4 replaced by the PCA-decorrelated ZExpPCA b1-b4 (as in the nueCC inclusive analysis)
#  - FSI_pi/N_VariationResponse removed: they are joint variations of the individual MFP and
#    fate (FrCEx, FrInel, FrAbs, FrPiProd) knobs, which stay, so keeping both double counts FSI.
# Flux unchanged.
# Totals: Flux 1000 universes, GENIE 100; each knob 100 universes (float32).
from analysis_village.nueNp0Pi.makedf.make_nueccdf import *
from analysis_village.nueNp0Pi.makedf import fast_slim_syst
from pyanalib.pandas_helpers import multicol_concat
from makedf import geniesyst
fast_slim_syst.install()

FLUX_TOTAL_NUNIV = 1000
GENIE_TOTAL_NUNIV = 100
KNOB_NUNIV = 100

_P = "GENIEReWeight_SBN_v1_"
_DROP = ([_P + "multisigma_ZExpA%dCCQE" % i for i in (1, 2, 3, 4)]
         + [_P + "multisim_FSI_pi_VariationResponse", _P + "multisim_FSI_N_VariationResponse"])
_ADD = ["ZExpPCAWeighter_SBNNuSyst_ZExpPCA_multisigma_b%d" % i for i in (1, 2, 3, 4)]
assert all(k in geniesyst.regen_systematics for k in _DROP)
GENIE_KNOBS = [k for k in geniesyst.regen_systematics if k not in _DROP] + _ADD
assert len(GENIE_KNOBS) == 52


def knob_tags():
    return fast_slim_syst.knob_tags(genie=GENIE_KNOBS)


def make_mcnudf_nuecc_knobwgt_pca(f):
    mcdf = make_mcnudf_nuecc(f, include_weights=True, slim=True, wgt_types=["bnb", "genie"],
                             multisim_nuniv=FLUX_TOTAL_NUNIV, genie_multisim_nuniv=GENIE_TOTAL_NUNIV,
                             genie_systematics=GENIE_KNOBS)
    ind = mcdf[[c for c in mcdf.columns if c[0] == "ind"]].iloc[:, 0]
    knobdf = fast_slim_syst.fast_knob_syst(f, knob_tags(), ind, nuniv=KNOB_NUNIV)
    return multicol_concat(mcdf, knobdf)


DFS   = [make_nueNp0Pi_df, make_spine_part_df, make_hdrdf, make_potdf_bnb, make_mcnudf_nuecc_knobwgt_pca]
NAMES = ["evt", "trk", "hdr", "pot", "mcnu"]
