from analysis_village.nueNp0Pi.makedf.make_nueccdf import *
from analysis_village.nueNp0Pi.makedf import fast_slim_syst
fast_slim_syst.install()

def make_mcnudf_nuecc_wgt(f):
    return make_mcnudf_nuecc(f, include_weights=True, slim=True,
                             wgt_types=["bnb", "genie"])

DFS   = [make_nueNp0Pi_df, make_spine_part_df, make_hdrdf, make_potdf_bnb, make_mcnudf_nuecc_wgt]
NAMES = ["evt", "trk", "hdr", "pot", "mcnu"]
