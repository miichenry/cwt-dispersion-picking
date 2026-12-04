# CWT Rayleigh-Wave Dispersion Picking

Group- and phase-velocity dispersion measurement from ambient-noise cross-correlations using Morlet CWT (continuous wavelet transform). Designed for dense seismic arrays and SLURM batch processing.

## Method

### Group velocity (CWT-FTAN)

Morlet wavelet transform following Levshin et al. (1989, 1992):

1. **CWT** -- The cross-correlation is windowed between dist/vmax and dist/vmin with a Tukey taper (5% cosine edges), then transformed with a Morlet CWT (12 sub-octaves per octave via pycwt). The squared amplitude is interpolated onto a regular period-velocity grid using RegularGridInterpolator and each row is normalised to its maximum.

2. **Picking** -- Two independent methods run on the same FTAN image:
   - **Argmax**: ridge tracking at the global maximum per period with continuity enforcement (max jump between adjacent periods, minimum segment length) and far-field wavelength filtering.
   - **Topology**: all significant peaks via topological persistence (findpeaks package).

3. **COI filtering** -- Picks affected by CWT edge effects (cone of influence) are removed before further processing.

4. **Component products** -- Geometric mean of FTAN images across components: (ZZ * ZR * RZ * RR)^(1/8) from pos+neg lags, (ZZ * ZR)^(1/2) and (RR * RZ)^(1/2) from symmetric lags.

5. **SNR** -- Narrowband Gaussian filtering at each period. Signal window: [dist/vmax, dist/vmin]. Noise window starts 2 periods after the signal end (to avoid coda contamination) with a minimum duration requirement.

### Phase velocity (Bensen et al. 2007)

Phase-velocity measurement at the group arrival, with cycle-count resolution:

1. **Phase measurement** -- At each group pick, the CWT phase is read at the envelope maximum (parabolic refinement). The instantaneous period (from d(phase)/dt) and centroid period (Shapiro & Singh 1999, energy-weighted mean frequency correction) are also computed.

2. **Cycle resolution** -- The wavenumber-distance product k*r = omega * dist/U - phi + pi/4 + 2*pi*N is unwrapped along frequency using group slowness as predictor. One integer N per continuous segment is chosen by minimising misfit to a reference curve. Supports a fallback reference for lateral contrast (e.g. Rhine Graben).

3. **Two-pass workflow** -- Pass 1 runs without a reference (or with a user-supplied one). After all pairs finish, `step0_phase_pass2.py` builds a median reference from pass-1 results for a second pass.

4. **Hankel correction** -- The far-field pi/4 approximation is corrected for finite kr via fixed-point iteration on the exact Hankel function H_0^(2)(kr). Correction is about +0.26% at 1.1 wavelengths.

### Quality control

Full QC pipeline applied sequentially:

| Gate | Description | Applies to |
|------|-------------|------------|
| **SNR** | Narrowband SNR >= threshold | Group + Phase |
| **Velocity bounds** | U and c within plausible range | Group / Phase |
| **Far-field** | 3 <= d/(T*U) <= 10 wavelengths (Bensen et al. 2007) | Group |
| **Band edge** | Reject periods within N CWT rungs of Tmax | Group + Phase |
| **c > U** | Phase velocity must exceed group velocity | Phase |
| **Scale deduplication** | One phase value per CWT scale (argmax wins) | Phase |
| **Phase jump** | Optional: remove short-period side where c rises > threshold | Phase |
| **Phase ridge** | Optional: drop pieces on wrong 2pi crest | Phase |

### Export aggregation

After QC, picks are aggregated to one median value per CWT period. Periods where the standard deviation exceeds a threshold are flagged as disagreement.

### Diagnostic figures

Each station pair produces detailed multi-panel figures showing:
- CWT/FTAN image with both raw argmax and topology picks
- Far-field boundary (3 wavelengths line)
- QC-filtered dispersion curve
- Narrowband SNR curve with pass/fail regions
- Phase velocity picks alongside group velocity
- Summary figure with all components side by side

## File overview

| File | Description |
|------|-------------|
| `config.py` | Default parameters + YAML loader (`load_yaml()`) |
| `configs/` | Per-project YAML configs (e.g. `geonat.yaml`) |
| `cwt_dispersion.py` | CWT FTAN engine (Morlet CWT, Tukey windowing, RegularGridInterpolator, COI, argmax/topology pickers, narrowband SNR with gap) |
| `phase_velocity.py` | Bensen phase velocity (phase at group arrival, centroid period, unwrapping with fallback reference, Hankel correction) |
| `quality_control.py` | Full QC pipeline (8 gates) and export aggregation (median per CWT period) |
| `plotting.py` | Detailed diagnostic FTAN figure generation |
| `pick_dispersion.py` | Main per-pair script: read H5, CWT, pick, COI filter, phase, QC, export, plot |
| `step0_phase_pass2.py` | Build median reference curve from pass 1, prepare pass 2 |
| `step1_merge_picks.py` | Merge per-pair CSVs into one table with QC |
| `step2_plot_histograms.py` | Pick-density histograms per component |
| `create_filelist.sh` | Generate H5 file list for SLURM |
| `run_picking.slurm` | SLURM array job script |

## Quick start

### 1. Configure

Create a YAML config for your project (see `configs/geonat.yaml` as a template):

```yaml
project_root: /path/to/your/project
cc_path: /path/to/stacked/h5/files
stationxml: /path/to/stations.xml

output_root: ${project_root}/post/picking_CWT
output_disp: ${output_root}/dispersion_csv
output_phase: ${output_root}/disp_phase
output_figs: ${output_root}/ftan_figures
output_merged: ${output_root}/merged

vg_max: 4.0
plot_ftan: true
do_phase: true
```

The `${var}` syntax references other YAML keys. All parameters in `config.py` have defaults; the YAML only needs to override what differs.

### 2. Generate file list

```bash
bash create_filelist.sh configs/geonat.yaml
```

### 3. Submit picking (pass 1)

```bash
sbatch run_picking.slurm configs/geonat.yaml
```

Output:
- `dispersion_csv/` -- raw group-velocity picks (one CSV per pair)
- `disp_phase/` -- raw phase-velocity picks (one CSV per pair)
- `ftan_figures/` -- diagnostic FTAN + SNR + phase figures

### 4. Phase pass 2

```bash
python step0_phase_pass2.py --config configs/geonat.yaml
```

Builds `c_ref.dat`, then set `phase_ref_file` in the YAML and re-run.

For lateral contrast, also set `phase_ref_fallback` to a second reference curve.

### 5. Merge picks

```bash
python step1_merge_picks.py --config configs/geonat.yaml
```

### 6. Plot histograms

```bash
python step2_plot_histograms.py --config configs/geonat.yaml [--tmax 3.0]
```

## Dependencies

- Python 3.7+
- numpy, scipy, matplotlib, pandas, h5py, pyasdf
- pycwt (Morlet wavelet transform)
- findpeaks (topology-based peak detection)
- PyYAML

## References

- Bensen, G. D., et al. (2007). Processing seismic ambient noise data to obtain reliable broad-band surface wave dispersion measurements. GJI, 169, 1239-1260.
- Levshin, A. L., et al. (1989). Seismic Surface Waves in a Laterally Inhomogeneous Earth. Kluwer.
- Levshin, A. L., et al. (1992). Making and validating broadband surface wave dispersion measurements. Ann. Geofis., 35, 17-27.
- Shapiro, N. M. & Singh, S. K. (1999). A systematic error in estimating surface-wave group-velocity dispersion curves. BSSA, 89, 1138-1142.
