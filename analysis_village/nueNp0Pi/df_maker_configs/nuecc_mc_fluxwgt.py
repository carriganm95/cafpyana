from analysis_village.nueNp0Pi.makedf.make_nueccdf import *

def make_mcnudf_nuecc_fluxwgt(f):
    return make_mcnudf_nuecc(f, include_weights=True, slim=True, wgt_types=["bnb"])

DFS   = [make_nueNp0Pi_df, make_spine_part_df, make_hdrdf, make_potdf_bnb, make_mcnudf_nuecc_fluxwgt]
NAMES = ["evt", "trk", "hdr", "pot", "mcnu"]
