# CWT Rayleigh-Wave Dispersion Picking

Group- and phase-velocity dispersion measurement from ambient-noise cross-correlations, using a Morlet continuous wavelet transform (CWT). It picks group velocity on a CWT-FTAN image, measures phase velocity at those picks (Bensen et al. 2007), runs every pick through a QC pipeline and exports one median curve per CWT period per station pair, ready for inversion. Built for dense seismic arrays and SLURM batch processing.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ftan_explainer_black.gif">
    <img src="assets/ftan_explainer_white.gif" alt="Animated explainer: a dispersed wave arrives smeared out, each period travels at its own speed, filtering by period builds the FTAN image, and the dispersion curve is picked along its brightest path" width="720">
  </picture>
</p>

<p align="center"><sub>FTAN and dispersion picking in 30 seconds, on a synthetic dispersive wave.</sub></p>

## The pipeline

Configure · Pick (SLURM array) · Build the phase reference · Merge · Plot · Cycle-skip check · MAD filter

## What's inside

- **`pick_dispersion.py`**: main per-pair script. Reads the H5 stacks, runs the CWT, picks, filters by COI, measures phase, runs QC, exports and plots.
- **`cwt_dispersion.py`**: CWT-FTAN engine (Morlet CWT, Tukey windowing, RegularGridInterpolator, COI, argmax and topology pickers, narrowband SNR with gap).
- **`phase_velocity.py`**: Bensen phase velocity (phase at the group arrival, centroid period, unwrapping with a fallback reference, Hankel correction).
- **`quality_control.py`**: QC pipeline (8 gates) and export aggregation (median per CWT period).
- **`plotting.py`**: diagnostic FTAN figures.
- **`config.py`**: default parameters and the YAML loader (`load_yaml()`).
- **`configs/`**: per-project YAML configs (e.g. `geonat.yaml`).
- **`refs/`**: reference phase-velocity curves.
- **`step0_phase_pass2.py`**: phase reference curves, either a first guess from group picks (`--from-group`) or the median of the QC-passed pass-1 phase (pass 2).
- **`step1_merge_picks.py`**: merges the per-pair CSVs into one table with QC.
- **`step3_post_plots.py`**: density histograms, ray-path maps, overlaid curves, group and phase median envelopes.
- **`step4_phase_check.py`**: cycle-skip check, phase velocity vs distance with the N = ±1, ±2 branches.
- **`step5_mad_filter.py`**: median ± MAD filter across pairs, per period, of the QC-passed picks and exported curves.
- **`count_picks_per_period.py`**: picks per period (all, QC-passed, after MAD) for one component and lag, binned by CWT scale period (`T_scale`, default) or the 0.1 s nominal grid.
- **`create_filelist.sh`**: writes the H5 file list from the YAML and prints or submits the sbatch command.
- **`run_picking.slurm`**: SLURM array job for the picking.
- **`run_post_plots.slurm`**: step1 → step3 → step4 → step5.

## Install

```sh
conda create -n picking python numpy scipy matplotlib pandas h5py pyyaml
conda activate picking
pip install pyasdf pycwt findpeaks
```

Requires Python 3.7+, numpy, scipy, matplotlib, pandas, h5py, pyasdf, pycwt (Morlet wavelet transform), findpeaks (topology-based peak detection) and PyYAML.

## Use it

### 1. Configure

Create a YAML config for your project, using `configs/geonat.yaml` as a template:

```yaml
project_root: /path/to/your/project
cc_path: /path/to/stacked/h5/files
stationxml: /path/to/stations.xml

output_root: ${project_root}/post/picking_CWT
output_disp: ${output_root}/dispersion_csv
output_phase: ${output_root}/disp_phase
output_export: ${output_root}/export
output_figs: ${output_root}/ftan_figures
output_merged: ${output_root}/merged

vg_max: 4.0
plot_ftan: true
do_phase: true
```

`${var}` references another YAML key. Every parameter in `config.py` has a default, so the YAML only needs to override what differs.

Group velocity is picked on `stack_type` (e.g. `Allstack_pws`). Phase velocity is measured on `phase_stack_type` (default `Allstack_linear`) at those group picks, because phase-weighted stacking distorts the phase.

### 2. Build the file list and submit

```sh
bash create_filelist.sh configs/geonat.yaml            # dry run: list + printed sbatch command
bash create_filelist.sh configs/geonat.yaml --submit   # submit
```

Array size, resources and conda env come from the YAML `slurm:` block. `run_picking.slurm` and `run_post_plots.slurm` send mail on BEGIN and FAIL (`#SBATCH --mail-type` / `--mail-user`); edit the address there. Run the script with a python that has PyYAML (e.g. after `source activate picking`).

### 3. Pick

Picking needs a reference curve in `phase_ref_file` (see step 4). It writes:

- `dispersion_csv/`: raw group-velocity picks, one CSV per pair.
- `disp_phase/`: every pick (argmax and topology) with raw phase velocity and its QC verdict (`group_ok`, `phase_ok`, `group_killer` / `phase_killer`), one CSV per pair.
- `export/`: exported phase and group curves, one median per CWT period (see [Export aggregation](#export-aggregation)). `kept=0` rows carry the `dropped_by` reason.
- `ftan_figures/`: diagnostic FTAN, SNR and phase figures.

Both per-pick CSVs write periods, velocities, score, SNR and `ratio_d_lambda` with 5 decimals, so a threshold recomputed from the CSV gives the same verdict as QC.

### 4. Build the phase reference

The reference only chooses the 2π cycle count. Without a model, build a first guess from existing group picks:

```sh
python step0_phase_pass2.py --config configs/geonat.yaml --from-group [--ratio 1.25]
```

This writes `c_ref_from_group.dat`: the median ZZ group curve integrated to phase (k = k0 + ∫dω/U), anchored at the longest period with c = ratio·U. An anchor error shifts k by the same amount at every period, so the curve stays valid as a cycle reference for paths r < π/|Δk0|.

After a run, refine it (pass 2) from the QC-passed phase picks:

```sh
python step0_phase_pass2.py --config configs/geonat.yaml   # writes c_ref.dat
```

Only the `phase_components` (GLR0 by default) build it, so Love TT cannot bias it (`--components` to override). Set `phase_ref_file` to the new curve and re-run. For lateral contrast, also set `phase_ref_fallback` to a second reference curve.

### 5. Merge, plot, check, filter

All four run in sequence with `sbatch run_post_plots.slurm configs/geonat.yaml`, or one by one:

```sh
python step1_merge_picks.py --config configs/geonat.yaml
python step3_post_plots.py  --config configs/geonat.yaml [--tmax 3.0]
python step4_phase_check.py --config configs/geonat.yaml [--periods 1 2 3 4]  [--component ZZ]
python step5_mad_filter.py  --config configs/geonat.yaml [--mad_upper 2] [--mad_lower 2] [--min_count 10] [--outdir mad2-2] \
    [--no_plots] [step3 options: --tmax 3.0 --lag sym --method argmax]
```

**step1** writes to `merged/`:

- `CWT_export_merged.csv`: all exported curves, the inversion input (filter `kept == 1`).
- `CWT_phase_qc_merged.csv`: every pick with phase velocity and QC verdict.
- `CWT_snr*_dlambda*.csv`: raw group picks, including the component products.

**step3** draws, into `merged/`:

- `histograms_density.png`, `histograms_ZZ_by_distance.png`: group pick density per component, and ZZ per distance quartile.
- `map_GLR0_group_velocity.png`, `map_GLR0_group_velocity_outliers.png`: GLR0 ray paths coloured by group velocity at fixed periods, all and > 1 std (ZZ when the run has no GLR0).
- `curves_overlaid_<comp>.png`: QC-passed group picks (left) and exported phase curves, the inversion input (right), on the same axes, coloured by distance. At most 5000 random pairs are drawn; the title gives "n of N pairs shown".
- `median_envelope.png`: median and 5–95 % band for group (left), and for QC-passed phase picks, exported curve medians and the reference (right).

**step4** plots phase velocity against distance at fixed periods with the cycle-skip branches c_N = 1/(1/c0 ± N·T/r). Points on those curves mean the reference chose the wrong cycle. It uses GLR0 by default, ZZ if GLR0 has no phase rows.

**step5** filters `CWT_phase_qc_merged.csv` and `CWT_export_merged.csv` across all pairs:

- For each component, lag and pick method, at each period, a QC-passed pick (group and phase separately) or kept export row survives only within median − `mad_lower`·MAD … median + `mad_upper`·MAD (MAD unscaled). Periods with fewer than `--min_count` picks are rejected.
- Rejected picks get `group_ok` / `phase_ok` = 0 and killer `mad`; rejected export rows get `kept = 0` and `dropped_by = mad`.
- Both tables are written with the same names and columns to `merged/mad2-2/`. The filtered `mad2-2/CWT_export_merged.csv` is the inversion input after filtering.
- It then draws the step3 figures from the filtered tables into the same folder, named `<figure>_mad2-2.png` and topped with a red `POST-FILTER: median ± 2 MAD` banner, so they never overwrite or get confused with the unfiltered ones in `merged/` (an `--outdir` equal to `merged/` is refused). Product components still come from the raw table, unfiltered. `--no_plots` skips the figures; step3 options given to step5 are passed through.

Unscaled, ±2 MAD is about ±1.35σ for normally distributed values. On GEONAT v2 it removed 18 % of the group picks, 19 % of the phase picks and 18 % of the exported rows, including real lateral variation at the edges, so compare with `--mad_upper 3 --mad_lower 3`.

To count picks per period after filtering:

```sh
python count_picks_per_period.py --config configs/geonat.yaml \
    [--component GLR0] [--lag sym] [--by T_scale] [--mad_dir mad2-2] [--out F]
```

## How it works

### Group velocity (CWT-FTAN)

Morlet wavelet transform following Levshin et al. (1989, 1992):

1. **CWT**: the cross-correlation is windowed between dist/vmax and dist/vmin with a Tukey taper (5 % cosine edges), then transformed with a Morlet CWT (12 sub-octaves per octave via pycwt). The squared amplitude is interpolated onto a regular period-velocity grid with RegularGridInterpolator, and each row is normalised to its maximum.
2. **Picking**: two independent methods run on the same FTAN image.
   - **Argmax**: ridge tracking at the global maximum per period, with continuity enforcement (max jump between adjacent periods, minimum segment length) and far-field wavelength filtering.
   - **Topology**: all significant peaks via topological persistence (findpeaks).
3. **COI filtering**: picks affected by CWT edge effects (cone of influence) are removed before further processing. The COI is interpolated onto the velocity grid; a pick with T > COI(U) is dropped, and so is every longer period after the first one dropped.
4. **G_LR0 (optional)**: add `GLR0` to `components` for the Rayleigh fundamental-mode trace of Nayak & Thurber (2020). It is a phase-weighted stack (power `glr0_pws_power`, default 2) of ZZ, RR and the 90°-shifted ZR, RZ, built from the full two-sided traces before the lag split, once per stack. Group picks, SNR and FTAN figures use the `stack_type` (PWS) G_LR0, and phase uses the `phase_stack_type` (linear) G_LR0, as for ZZ.
   - Shift signs (NoisePy naming: first letter = virtual source, R along source→receiver; retrograde Rayleigh): ZR = −e·H[ZZ], RZ = +e·H[ZZ] on the causal lag, both flipped on the acausal lag, so the aligned traces are +sign(t)·H[ZR] and −sign(t)·H[RZ] (H = Hilbert transform).
   - Checked on 40 GEONAT linear stacks (0.3–1 Hz, window dist/4–dist/1 s): mean correlation with ZZ is +0.29 with these signs, −0.29 with the opposite ones.
   - If one of the four inputs is missing from a stack, GLR0 is skipped for that stack with a warning.
5. **Component products**: geometric mean of FTAN images across components: (ZZ·ZR·RZ·RR)^(1/8) from pos + neg lags, (ZZ·ZR)^(1/2) and (RR·RZ)^(1/2) from symmetric lags.
6. **SNR**: narrowband Gaussian filtering at each period. Signal window: [dist/vmax, dist/vmin]. The noise window starts 2 periods after the signal end (to avoid coda contamination), with a minimum duration requirement.

### Phase velocity (Bensen et al. 2007)

Phase velocity is measured at the group arrival, with cycle-count resolution:

1. **Phase measurement**: at each group pick, the CWT phase is read at the envelope maximum (parabolic refinement). The instantaneous period (from d(phase)/dt) and the centroid period (Shapiro & Singh 1999, energy-weighted mean frequency correction) are also computed.
2. **Cycle resolution**: the wavenumber-distance product k·r = ω·dist/U − φ + π/4 + 2πN is unwrapped along frequency using group slowness as predictor. One integer N per continuous segment is chosen by minimising the misfit to a reference curve. A fallback reference handles lateral contrast (e.g. Rhine Graben).
3. **Reference curve**: the cycle choice needs a model reference c(T) (`phase_ref_file`, two-column period/c text or CSV); without one every phase velocity is NaN. Phase is measured for both argmax and topology picks. `step0_phase_pass2.py` can build a data-driven median reference from the QC-passed pass-1 picks for a second pass.
4. **Components**: phase is measured only on `phase_components` (default `[GLR0]`). The other components keep group picks, group QC and the group export; their rows in `disp_phase/` have `phase_velocity` NaN and `phase_ok` 0. The π/4 term is the ZZ/G_LR0 one: ZR and RZ carry an extra ±90° (see G_LR0) and TT is Love, so neither should be used for phase without changes.
5. **Hankel correction**: the far-field π/4 approximation is corrected for finite kr by fixed-point iteration on the exact Hankel function H_0^(2)(kr). It lowers c by about 0.26 % at 1.1 wavelengths (0.14 % at 1.5, 0.04 % at 3).

### Quality control

Gates are applied in sequence:

| Gate | Description | Applies to |
|------|-------------|------------|
| **SNR** | Narrowband SNR >= threshold | Group + Phase |
| **Velocity bounds** | U and c within plausible range | Group / Phase |
| **Far-field** | `qc_farfield` = [ff_min, ff_max]: ff_min <= d/(T*U) <= ff_max wavelengths with each pick's own U (Bensen et al. 2007; [1.5, 20] in `geonat.yaml`), killer `farfield` | Group |
| **Band edge** | Reject periods within N CWT rungs of d/vave (the longest period that fits in the trace) | Group + Phase |
| **c > U** | Phase velocity must exceed group velocity | Phase |
| **Scale deduplication** | One phase value per CWT scale (argmax wins) | Phase |
| **Phase jump** | Optional: remove the short-period side where c rises > threshold | Phase |
| **Phase ridge** | Optional: drop pieces on the wrong 2π crest | Phase |

The far-field test is per pick, as in the legacy phase code: each group pick is tested with its own measured U. Phase picks get their far-field cut at export: `export_phase_ff_min` = 1.5 phase wavelengths, d/(c·T) >= 1.5 with the measured c.

There is no per-pair period window: the reference curve only chooses the 2π branch of the phase.

### Export aggregation

After QC, picks are aggregated to one median value per CWT period: Hankel-corrected phase, export velocity bounds, `max_std` branch check, `export_phase_ff_min` phase wavelengths, optional k3 bounds JSONs, and the optional `in_arm_band` flag. Dropped periods are kept with `kept=0` and the `dropped_by` reason.

### Diagnostic figures

For the components in `plot_components` (ZZ, TT, GLR0 in `geonat.yaml`), each station pair gets figures, up to `max_figs` for the whole run (PNGs already in `ftan_figures/` count):

- CWT/FTAN image with raw argmax (blue ×) and topology (cyan +) picks and the QC-passed group curve (red).
- Cone of influence: white dotted line, hatched where T > COI(U).
- Far-field limits of the per-pick test: d = ff_min·λ (yellow dashed; picks above are too close) and d = ff_max·λ (yellow dash-dot; picks below are too far).
- Phase velocity (QC-passed) alongside group velocity, with the export limit d = 1.5 λ_c (grey dashed; phase above is dropped at export).
- `<pair>_summary.png`: all plotted components side by side, with QC-passed phase on GLR0 and one shared legend (`plot_summary: true`).

## References

- Bensen, G. D., et al. (2007). Processing seismic ambient noise data to obtain reliable broad-band surface wave dispersion measurements. GJI, 169, 1239-1260.
- Levshin, A. L., et al. (1989). Seismic Surface Waves in a Laterally Inhomogeneous Earth. Kluwer.
- Levshin, A. L., et al. (1992). Making and validating broadband surface wave dispersion measurements. Ann. Geofis., 35, 17-27.
- Nayak, A. & Thurber, C. H. (2020). Using multicomponent ambient seismic noise cross-correlations to identify higher mode Rayleigh waves and improve dispersion measurements. GJI, 222, 1590-1605.
- Shapiro, N. M. & Singh, S. K. (1999). A systematic error in estimating surface-wave group-velocity dispersion curves. BSSA, 89, 1138-1142.
