"""Low-memory, fast replacement for makedf.getsyst.getsyst in slim mode.
+/- n sigma knobs: weight read off a cubic spline through all stored points
(SIGMA_MODE = "spline" | "linear" | "linear_ps1" = old +1-sigma-only method)."""
import zlib
import numpy as np
import pandas as pd
import awkward as ak

WGT_BRANCH = "rec.mc.nu.wgt.univ"
CHUNK_ENTRIES = 1000
SIGMA_MODE = "linear"
SIGMA_ORDER = (+1, -1, +2, -2, +3, -3)
_stock_getsyst = None

# Model-switch knobs stored as [nominal (=1), alternative model]: the alternative is used as a
# 1-sigma shift. SWITCH_MODE "symmetric": w = 1 + z (w_alt - 1), z ~ N(0,1) (RMS = full difference);
# "morph": the branch's convention for model switches, w = 1 + 2|z| (w_alt - 1).
SWITCH_KEYS = ("FSIReweight_SBNNuSyst_",)
SWITCH_MODE = "symmetric"


def _is_switch(name):
    return any(k in name for k in SWITCH_KEYS)


def _switch_z(name, nuniv):
    z = _throws(name, nuniv)
    return 2.0 * np.abs(z) if SWITCH_MODE == "morph" else z


def _throws(name, nuniv):
    return np.array([np.random.RandomState(zlib.crc32((name + str(i)).encode())).normal(0, 1)
                     for i in range(nuniv)])


def _sigma_response(stored, z, mode):
    n_nu, n_st = stored.shape
    sig = np.asarray(SIGMA_ORDER[:n_st], dtype=float)
    if mode == "linear_ps1":
        return 1.0 + (stored[:, [0]] - 1.0) * z[None, :]
    x = np.concatenate([sig, [0.0]])
    y = np.concatenate([stored, np.ones((n_nu, 1))], axis=1)
    order = np.argsort(x)
    x, y = x[order], y[:, order]
    lo, hi = x[0], x[-1]
    if mode == "linear":
        idx = np.clip(np.searchsorted(x, z, side="right") - 1, 0, len(x) - 2)
        t = (z - x[idx]) / (x[idx + 1] - x[idx])
        return y[:, idx] + t[None, :] * (y[:, idx + 1] - y[:, idx])
    if mode == "spline":
        from scipy.interpolate import CubicSpline
        cs = CubicSpline(x, y, axis=1)
        out = cs(np.clip(z, lo, hi))
        below, above = z < lo, z > hi
        if below.any():
            out[:, below] += cs(lo, 1)[:, None] * (z[below] - lo)[None, :]
        if above.any():
            out[:, above] += cs(hi, 1)[:, None] * (z[above] - hi)[None, :]
        return out
    raise ValueError("unknown SIGMA_MODE %r" % mode)


def fast_getsyst(f, systematics, nuind, multisim_nuniv=100, slim=False, slimname="slim"):
    if not slim:
        return _stock_getsyst(f, systematics, nuind, multisim_nuniv=multisim_nuniv,
                              slim=slim, slimname=slimname)
    if "globalTree" not in f:
        return pd.DataFrame(index=nuind.index)
    g = f["globalTree"]
    names = [n for n in g["global/wgts/wgts.name"].arrays(library="np")["wgts.name"][0]]
    types = np.asarray(g["global/wgts/wgts.type"].arrays(library="np")["wgts.type"][0])
    nunivs = np.asarray(g["global/wgts/wgts.nuniv"].arrays(library="np")["wgts.nuniv"][0]).astype(int)
    offsets = np.concatenate([[0], np.cumsum(nunivs)])
    ntot = int(nunivs.sum())

    plan = []
    for s in systematics:
        k = names.index(s)
        off, t, n = int(offsets[k]), int(types[k]), int(nunivs[k])
        if _is_switch(s):
            plan.append(("morph", off + 1, n, _switch_z(s, multisim_nuniv)))
            continue
        if t == 0:
            if n < multisim_nuniv:
                raise Exception("%s has %d universes, fewer than the %d requested" % (s, n, multisim_nuniv))
            plan.append(("multisim", off, n, None))
        elif t == 3 and n == 1:
            plan.append(("morph", off, n, 2.0 * np.abs(_throws(s, multisim_nuniv))))
        elif t == 3 and n > 1:
            if n > len(SIGMA_ORDER):
                raise Exception("%s has %d stored shifts, more than SIGMA_ORDER covers" % (s, n))
            plan.append(("sigma", off, n, _throws(s, multisim_nuniv)))
        else:
            raise Exception("Cannot decode systematic uncertainty: %s" % s)

    tree = f["recTree"]
    branch = tree[WGT_BRANCH]
    nentries = int(tree.num_entries)
    ent_parts, inu_parts, w_parts = [], [], []
    for start in range(0, nentries, CHUNK_ENTRIES):
        stop = min(start + CHUNK_ENTRIES, nentries)
        arr = branch.array(entry_start=start, entry_stop=stop, library="ak")
        while arr.ndim > 2:
            arr = ak.flatten(arr, axis=2)
        counts = ak.to_numpy(ak.num(arr, axis=1)).astype(np.int64)
        if counts.sum() == 0:
            continue
        if np.any(counts % ntot):
            raise Exception("weight vector length is not a multiple of the %d universes per neutrino" % ntot)
        nnu = counts // ntot
        mat = ak.to_numpy(ak.flatten(arr, axis=1)).reshape(-1, ntot)
        prod = np.ones((mat.shape[0], multisim_nuniv), dtype=np.float64)
        for kind, off, n, z in plan:
            if kind == "multisim":
                prod *= mat[:, off:off + multisim_nuniv]
            elif kind == "morph":
                w = mat[:, off].astype(np.float64)
                prod *= np.maximum(1.0 + (w[:, None] - 1.0) * z[None, :], 0.0)
            else:
                stored = mat[:, off:off + n].astype(np.float64)
                prod *= np.maximum(_sigma_response(stored, z, SIGMA_MODE), 0.0)
        ent_parts.append(np.repeat(np.arange(start, stop, dtype=np.int64), nnu))
        inu_parts.append(np.concatenate([np.arange(c, dtype=np.int64) for c in nnu if c > 0]))
        w_parts.append(prod)
        del arr, mat

    cols = pd.MultiIndex.from_product([[slimname], ["univ_%d" % i for i in range(multisim_nuniv)]])
    out = np.ones((len(nuind), multisim_nuniv), dtype=np.float64)
    if w_parts:
        have = pd.MultiIndex.from_arrays([np.concatenate(ent_parts), np.concatenate(inu_parts)])
        want = pd.MultiIndex.from_arrays([np.asarray(nuind.index.get_level_values(0), dtype=np.int64),
                                          np.asarray(nuind.values, dtype=np.int64)])
        pos = have.get_indexer(want)
        allw = np.concatenate(w_parts)
        ok = pos >= 0
        out[ok] = allw[pos[ok]]
    return pd.DataFrame(out, index=nuind.index, columns=cols)


def install():
    global _stock_getsyst
    from makedf import getsyst as _mod
    if _mod.getsyst is not fast_getsyst:
        _stock_getsyst = _mod.getsyst
        _mod.getsyst = fast_getsyst


# ---------------------------------------------------------------------------
# Per-knob universes (for knob-by-knob uncertainty breakdowns)
# ---------------------------------------------------------------------------
def knob_tag(name):
    """'expskin_Flux' -> 'F_expskin', 'GENIEReWeight_SBN_v1_multisigma_MaCCRES' -> 'G_MaCCRES',
    'ZExpPCAWeighter_SBNNuSyst_ZExpPCA_multisigma_b1' -> 'G_ZExpPCA_b1',
    'FSIReweight_SBNNuSyst_FSI_G4BCReweight_multisigma_FSIReweight' -> 'G_FSI_G4BCReweight'."""
    if name.endswith("_Flux"):
        return "F_" + name[:-len("_Flux")]
    if "_SBNNuSyst_" in name:
        tail = name.split("_SBNNuSyst_", 1)[1]
        for kind in ("_multisigma_", "_multisim_"):
            if kind in tail:
                head, last = tail.split(kind, 1)
                tail = head if last == name.split("_", 1)[0] else head + "_" + last
        return "G_" + tail
    return "G_" + name.split("_", 4)[-1]


def knob_tags(genie=None):
    """{tag: knob name} for every flux knob and every GENIE knob (default: the branch's list)."""
    from makedf import bnbsyst, geniesyst
    knobs = list(bnbsyst.regen_systematics) + list(genie if genie is not None else geniesyst.regen_systematics)
    tags = {knob_tag(k): k for k in knobs}
    if len(tags) != len(knobs):
        raise Exception("knob tags are not unique")
    return tags


def fast_knob_syst(f, groups, nuind, nuniv=50, cap=10.0):
    """One pass over the weights; returns (tag, univ_i) float32 columns, one group per knob.
    Universe i of each knob uses the same throw as universe i of the Flux/GENIE totals."""
    if "globalTree" not in f:
        return pd.DataFrame(index=nuind.index)
    g = f["globalTree"]
    names = [n for n in g["global/wgts/wgts.name"].arrays(library="np")["wgts.name"][0]]
    types = np.asarray(g["global/wgts/wgts.type"].arrays(library="np")["wgts.type"][0])
    nunivs = np.asarray(g["global/wgts/wgts.nuniv"].arrays(library="np")["wgts.nuniv"][0]).astype(int)
    offsets = np.concatenate([[0], np.cumsum(nunivs)])
    ntot = int(nunivs.sum())

    plan = []
    for tag, s in groups.items():
        k = names.index(s)
        off, t, n = int(offsets[k]), int(types[k]), int(nunivs[k])
        if _is_switch(s):
            plan.append((tag, "morph", off + 1, n, _switch_z(s, nuniv)))
            continue
        if t == 0:
            if n < nuniv:
                raise Exception("%s has %d universes, fewer than the %d requested" % (s, n, nuniv))
            plan.append((tag, "multisim", off, n, None))
        elif t == 3 and n == 1:
            plan.append((tag, "morph", off, n, 2.0 * np.abs(_throws(s, nuniv))))
        elif t == 3 and n > 1:
            plan.append((tag, "sigma", off, n, _throws(s, nuniv)))
        else:
            raise Exception("Cannot decode systematic uncertainty: %s" % s)

    tree = f["recTree"]
    branch = tree[WGT_BRANCH]
    nentries = int(tree.num_entries)
    ent_parts, inu_parts, w_parts = [], [], []
    for start in range(0, nentries, CHUNK_ENTRIES):
        stop = min(start + CHUNK_ENTRIES, nentries)
        arr = branch.array(entry_start=start, entry_stop=stop, library="ak")
        while arr.ndim > 2:
            arr = ak.flatten(arr, axis=2)
        counts = ak.to_numpy(ak.num(arr, axis=1)).astype(np.int64)
        if counts.sum() == 0:
            continue
        if np.any(counts % ntot):
            raise Exception("weight vector length is not a multiple of the %d universes per neutrino" % ntot)
        nnu = counts // ntot
        mat = ak.to_numpy(ak.flatten(arr, axis=1)).reshape(-1, ntot)
        block = np.empty((mat.shape[0], len(plan) * nuniv), dtype=np.float32)
        for j, (tag, kind, off, n, z) in enumerate(plan):
            if kind == "multisim":
                w = mat[:, off:off + nuniv].astype(np.float64)
            elif kind == "morph":
                w = 1.0 + (mat[:, off].astype(np.float64)[:, None] - 1.0) * z[None, :]
            else:
                w = _sigma_response(mat[:, off:off + n].astype(np.float64), z, SIGMA_MODE)
            block[:, j * nuniv:(j + 1) * nuniv] = np.clip(w, 0.0, cap)
        ent_parts.append(np.repeat(np.arange(start, stop, dtype=np.int64), nnu))
        inu_parts.append(np.concatenate([np.arange(c, dtype=np.int64) for c in nnu if c > 0]))
        w_parts.append(block)
        del arr, mat

    cols = pd.MultiIndex.from_product([[p[0] for p in plan], ["univ_%d" % i for i in range(nuniv)]])
    out = np.ones((len(nuind), len(plan) * nuniv), dtype=np.float32)
    if w_parts:
        have = pd.MultiIndex.from_arrays([np.concatenate(ent_parts), np.concatenate(inu_parts)])
        want = pd.MultiIndex.from_arrays([np.asarray(nuind.index.get_level_values(0), dtype=np.int64),
                                          np.asarray(nuind.values, dtype=np.int64)])
        pos = have.get_indexer(want)
        allw = np.concatenate(w_parts)
        ok = pos >= 0
        out[ok] = allw[pos[ok]]
    return pd.DataFrame(out, index=nuind.index, columns=cols)
