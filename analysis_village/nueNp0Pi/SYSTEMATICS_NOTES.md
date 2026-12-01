# nueNp0Pi: flux/GENIE systematics and plotting (Promita, Nov 2026)

Branch `feature/nueNp0Pi`. Everything below sits on top of `6fdd248` (pi0 sideband selection mode).

## Commits

| Commit | What |
|---|---|
| `b025ddd` | MC df config with flux and GENIE weights (`nuecc_mc_systwgt.py`) |
| `e0b68e2` | Flux-only weights config (`nuecc_mc_fluxwgt.py`) |
| `1efcd23` | `makedf/fast_slim_syst.py`: faster, low-memory replacement for `getsyst` in slim mode |
| `47b69cf` | Linear interpolation for the GENIE ±nσ knobs; GeV/MeV fix in the true particle counts |
| `f7e312f` | Per-knob flux/GENIE universes for the knob breakdown (`nuecc_mc_knobwgt.py`) |
| `b801e52` | 100 universes per knob; flux total with 1000 universes |
| `fb2958d` | `nuecc_mc_knobwgt_pca.py`: ZExpPCA b1-b4 instead of ZExpA1-A4, FSI VariationResponse dropped |
| latest | Plotting scripts, finer softmax bins, `NUENP0PI_PLOT_VARS` filter, `run_sel.sh` |

The results shown on 30 Nov were made with `nuecc_mc_knobwgt_pca.py` (MC dfs `2026_11_28_150949__mc1e20_knob100_pca`, 5.97e20 POT).

## How the universes are built (`fast_slim_syst.py`)

`fast_slim_syst.install()` replaces `getsyst` in slim mode. It reads only the weight branches it needs, which is what keeps the memory down.

**Flux:** 13 knobs, all multisim, 1000 universes stored per knob in the CAF. The flux total multiplies the knob weights universe by universe and uses all 1000.

**GENIE:** 52 knobs, taken from `makedf/geniesyst.regen_systematics` with two changes (see below). The GENIE total multiplies all knob weights in each universe and uses 100 universes, which is all the multisim knobs store. How each knob becomes a universe depends on what the CAF stores:

- **22 multisim** (100 stored universes): RPA_CCQE, CoulombCCQE, NormCCMEC, NormNCMEC, RDecBR1gamma, RDecBR1eta and the 16 NonRESBG knobs. The stored universes are used directly.
- **26 ±nσ** (6 stored weights at ±1, 2, 3σ), e.g. MaCCRES, MvCCRES, ZExpPCA b1-b4, the FSI knobs. Each universe throws z ~ N(0,1), and the weight is read off a piecewise-linear curve through the stored points, with w = 1 at 0σ (`SIGMA_MODE = "linear"`). Stock `getsyst` uses only the +1σ point, w = 1 + z(w+1 - 1), so it misses any asymmetry. The old behaviour is still there as `"linear_ps1"`, and there is an unused cubic `"spline"` option.
- **4 one-sided model switches** (1 stored weight): VecFFCCQEshape, DecayAngMEC, Theta_Delta2Npi, ThetaDelta2NRad. They use w = 1 + 2|z|(w1 - 1), the same convention as `getsyst`. With the RMS taken around the CV, this gives twice the full nominal-to-alternative difference. For example, DecayAngMEC shows up as 6.3%, which corresponds to a 3.1% model difference.

Negative weights are set to 0.

**GENIE list changes in `nuecc_mc_knobwgt_pca.py`:**

- ZExpA1-A4 are replaced by the PCA-decorrelated ZExpPCA b1-b4, as in the nueCC inclusive analysis. This brought the GENIE total on Eν from 18.8% to 15.8%.
- FSI_pi/N_VariationResponse are removed. They are joint variations of the individual MFP and fate knobs (FrCEx, FrInel, FrAbs, FrPiProd), which stay in the list, so keeping both would double count FSI.

**Output in `mcnu`:** columns `Flux` (1000 universes) and `GENIE` (100), plus one group per knob, `F_<knob>` and `G_<knob>`, each with 100 universes stored as float32.

**GeV/MeV fix (`47b69cf`):** the true particle counts in `make_nueccdf.py` compared kinetic energies in GeV with thresholds in MeV. They now use `threshold / 1000.`.

## Scripts (cafpyana top folder, run from there)

- **`run_sel.sh`:** wrapper around `run_event_selection_map.py`.
  `bash run_sel.sh SAMPLE SELECTION INPUT_DIR WORK_DIR NPAR [TAGS]`, where SELECTION is `signal`, `pi0_sideband` or `both`, and TAGS are universe tags for MC, e.g. `Flux,GENIE`.
- **`data_mc_bands.py`:** data/MC plots.
  - The prediction is MC + off-beam + dirt, each scaled to the data exposure. The bands show MC stat, then + flux, then + GENIE.
  - `--norm area` (default) scales the prediction to the data total. It also scales every universe to the CV total before taking the spread, so the bands are shape-only. `--norm pot` gives the full rate + shape uncertainty.
  - Data errors are 68% Poisson (Garwood) intervals, so they are asymmetric at low counts. The chi2 is CNP.
- **`knob_breakdown.py`:** fractional uncertainty per knob for each variable, plus `knob_ranking.csv` with the integrated value of every knob.
  - The integrated value is RMS(N_u - N_CV)/N_CV on the total selected rate, using 100 universes. The totals in the ranking also use these 100 universes.
  - `--ymax_flux` and `--ymax_genie` set the y axis (a number, or `auto`).
- **`frac_unc_from_batches.py`:** per-bin fractional uncertainty of the Flux and GENIE totals, read from the batch pickles.

## Config changes

- `config/plots.py`: finer electron softmax and electron primary score bins near 1.
- `config/stages.py`: if the env var `NUENP0PI_PLOT_VARS` is set (comma-separated `var_save_name`s), only those variables are histogrammed and the breakdown is topology only. This was used to rerun just the softmax plots. If it isn't set, nothing changes.

## Numbers (signal selection, integrated over the selected rate)

- Signal: flux 6.48%, GENIE 15.83%.
  - Flux: kzero 3.9%, kplus 3.1%, nucleonqexsec 2.6%.
  - GENIE: NormCCMEC 8.9%, DecayAngMEC 6.3%, ZExpPCA 3.4-4.0% each.
- pi0 sideband: flux 8.78%, GENIE 23.39%.
  - GENIE: MaCCRES 11.8%, FrCEx_pi 9.8%, MvCCRES 9.7%.

## Not pushed: local changes on my side

- **`run_df_maker.py` grid resources:** `--disk 100GB` -> `10GB`, `--memory 10GB` -> `6GB`.
  - My weight production jobs ran with these settings using the slim reader, and the knob100_pca production has no missing output files.
  - I haven't checked the actual usage in the HTCondor logs yet (Usage vs Request in the job .log).
  - I didn't push this because someone running non-slim weights or more universes may need more. If the usage turns out well below the request, the defaults could come down, which should get jobs onto slots faster. Your call.
- **`config/stages.py`:** I switched off the N-1 plots (`N_MINUS_1_STAGE_KEYS = ()`) locally to keep my reruns light. The pushed version still has them on.

## Known issues / to do

- **pi0 sideband cutflow:** "signal" there is topology categories 6 + 9.
  - Category 9 is every NC interaction, with no true FV or pi0 requirement. The denominator is therefore about 1.8M events, and the cumulative efficiency prints as 0.0% because of the `.1%` format.
  - Category 6 also picks up nue CC + gamma events outside the FV, because `bkgd_oofv` excludes events with photons.
  - The sideband needs its own truth definition, e.g. true FV + (nue CC gamma or NC) + at least one true pi0.
- **"Total (1000 universes)" label:** on the signal knob-ranking slide and in the tech note it should read 100, to match `knob_breakdown.py`.
- **Eν in the knob plots** is the true neutrino energy (`mc.E`). The axis label should say so.
- **Scratch files:** the knob100_pca MC dfs are on `/pnfs/.../scratch` and should be copied to persistent storage.
