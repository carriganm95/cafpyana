"""Low-memory, fast replacement for makedf.getsyst.getsyst in slim mode."""
import zlib
import numpy as np
import pandas as pd
import awkward as ak

WGT_BRANCH = "rec.mc.nu.wgt.univ"
CHUNK_ENTRIES = 1000
_stock_getsyst = None


def _throws(name, nuniv):
    """One standard-normal throw per universe, reproducible from (knob name, universe)."""
    return np.array([np.random.RandomState(zlib.crc32((name + str(i)).encode())).normal(0, 1)
                     for i in range(nuniv)])


def fast_getsyst(f, systematics, nuind, multisim_nuniv=100, slim=False, slimname="slim"):
    if not slim:                      # per-knob output: leave to the stock reader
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
        if t == 0:                                   # true multisim
            if n < multisim_nuniv:
                raise Exception("%s has %d universes, fewer than the %d requested" % (s, n, multisim_nuniv))
            plan.append(("multisim", off, None))
        elif t == 3 and n == 1:                      # morph unisim
            plan.append(("morph", off, 2.0 * np.abs(_throws(s, multisim_nuniv))))
        elif t == 3 and n > 1:                       # +/- sigma knob: first weight is +1 sigma
            plan.append(("sigma", off, _throws(s, multisim_nuniv)))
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
        for kind, off, z in plan:
            if kind == "multisim":
                prod *= mat[:, off:off + multisim_nuniv]
            else:
                w = mat[:, off].astype(np.float64)
                prod *= np.maximum(1.0 + (w[:, None] - 1.0) * z[None, :], 0.0)
        ent_parts.append(np.repeat(np.arange(start, stop, dtype=np.int64), nnu))
        inu_parts.append(np.concatenate([np.arange(n, dtype=np.int64) for n in nnu if n > 0]))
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
    """Make makedf.bnbsyst / makedf.geniesyst use the fast reader for slim weights."""
    global _stock_getsyst
    from makedf import getsyst as _mod
    if _mod.getsyst is not fast_getsyst:
        _stock_getsyst = _mod.getsyst
        _mod.getsyst = fast_getsyst
