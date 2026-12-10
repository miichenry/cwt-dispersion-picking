# CWT Rayleigh-Wave Dispersion Picking

Group- and phase-velocity dispersion measurement from ambient-noise cross-correlations, using a Morlet continuous wavelet transform (CWT). It picks group velocity on a CWT-FTAN image, measures phase velocity at those picks (Bensen et al. 2007), runs every pick through a QC pipeline and exports one median curve per CWT period per station pair, ready for inversion. Built for dense seismic arrays and SLURM batch processing.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ftan_explainer_black.gif">
    <img src="assets/ftan_explainer_white.gif" alt="Animated explainer: a dispersed wave arrives smeared out, each period travels at its own speed, filtering by period builds the FTAN image, and the dispersion curve is picked along its brightest path" width="720">
  </picture>
</p>

<p align="center"><sub>FTAN and dispersion picking in 30 seconds, on a synthetic dispersive wave.</sub></p>

## Repository layout

```
pick_dispersion.py          per-pair picking (run as a SLURM array)
step0_phase_pass2.py        build or refine the phase reference curve
step1_merge_picks.py        merge per-pair CSVs
step3_post_plots.py         summary figures
step4_phase_check.py        cycle-skip check
step5_mad_filter.py         median ± MAD filter across pairs
count_picks_per_period.py   picks per period, before and after filtering

cwt_picking/                library code used by the scripts above
  cwt_dispersion.py           CWT-FTAN engine and pickers
  phase_velocity.py           phase velocity, cycle resolution, Hankel correction
  quality_control.py          QC gates and export aggregation
  plotting.py                 per-pair FTAN figures
  config.py                   default parameters and YAML loader
slurm/                      cluster job scripts
configs/                    per-project YAML configs (geonat.yaml)
refs/                       reference phase-velocity curves
docs/method.md              method, QC gates and output files in detail
```

## Install

```sh
conda create -n picking python numpy scipy matplotlib pandas h5py pyyaml
conda activate picking
pip install pyasdf pycwt findpeaks
```

Python 3.7+. pycwt does the Morlet wavelet transform, findpeaks the topology-based peak detection.

## Quick start

Run everything from the repo root.

**1. Configure.** Copy `configs/geonat.yaml` and set your paths. Every parameter has a default in `cwt_picking/config.py`, so the YAML only overrides what differs.

```yaml
project_root: /path/to/your/project
cc_path: /path/to/stacked/h5/files
stationxml: /path/to/stations.xml
output_root: ${project_root}/post/picking_CWT
phase_ref_file: /path/to/reference_phase_curve.dat   # see step 3
```

**2. Pick** (SLURM array, one task per batch of station pairs):

```sh
bash slurm/create_filelist.sh configs/geonat.yaml            # dry run
bash slurm/create_filelist.sh configs/geonat.yaml --submit
```

**3. Build the phase reference and re-pick.** The reference only chooses the 2π cycle count; without one, phase velocities are NaN but group picks are still made. With no model, build a first guess from the group picks, set `phase_ref_file` to it and re-run step 2. Refine it once from the QC-passed phase (pass 2):

```sh
python step0_phase_pass2.py --config configs/geonat.yaml --from-group   # writes c_ref_from_group.dat
python step0_phase_pass2.py --config configs/geonat.yaml                # pass 2, writes c_ref.dat
```

**4. Merge, plot, check, filter:**

```sh
sbatch slurm/run_post_plots.slurm configs/geonat.yaml
```

This runs step1 → step3 → step4 → step5 (±2 MAD). The input for the inversion is `merged/mad2-2/CWT_export_merged.csv` (rows with `kept == 1`).

Each step also runs on its own; see `--help` and [docs/method.md](docs/method.md).

## How it works, in short

- **Group velocity**: Morlet CWT of the windowed cross-correlation gives an FTAN image; picks follow the energy ridge (argmax) or its persistent peaks (topology), minus the cone of influence.
- **Phase velocity**: the CWT phase at each group pick, cycle count chosen against the reference curve (Bensen et al. 2007), Hankel-corrected.
- **QC**: SNR, velocity bounds, far-field, band edge, c > U and more; then one median per CWT period per pair, and a median ± MAD filter across pairs.

Full description, QC table and every output file: [docs/method.md](docs/method.md).

## References

- Bensen, G. D., et al. (2007). Processing seismic ambient noise data to obtain reliable broad-band surface wave dispersion measurements. GJI, 169, 1239-1260.
- Levshin, A. L., et al. (1989). Seismic Surface Waves in a Laterally Inhomogeneous Earth. Kluwer.
- Levshin, A. L., et al. (1992). Making and validating broadband surface wave dispersion measurements. Ann. Geofis., 35, 17-27.
- Nayak, A. & Thurber, C. H. (2020). Using multicomponent ambient seismic noise cross-correlations to identify higher mode Rayleigh waves and improve dispersion measurements. GJI, 222, 1590-1605.
- Shapiro, N. M. & Singh, S. K. (1999). A systematic error in estimating surface-wave group-velocity dispersion curves. BSSA, 89, 1138-1142.
