# CWT Rayleigh-Wave Dispersion Picking

Group- and phase-velocity dispersion measurement from ambient-noise cross-correlations using Morlet CWT (continuous wavelet transform). Designed for dense seismic arrays and SLURM batch processing.

## Method

### Group velocity (CWT-FTAN)

Morlet wavelet transform following Levshin et al. (1989, 1992):

1. **CWT** -- The cross-correlation is windowed between dist/vmax and dist/vmin, then transformed with a Morlet CWT (12 sub-octaves per octave via pycwt). The squared amplitude is interpolated onto a regular period-velocity grid and each row is normalised to its maximum.

2. **Picking** -- Two independent methods run on the same FTAN image:
   - **Argmax**: ridge tracking at the global maximum per period with continuity enforcement (max jump, min segment length) and far-field wavelength filtering.
   - **Topology**: all significant peaks via topological persistence (findpeaks package).

3. **Component products** -- Geometric mean of FTAN images across components: (ZZ*ZR*RZ*RR)^(1/8) from pos+neg lags, (ZZ*ZR)^(1/2) and (RR*RZ)^(1/2) from symmetric lags.

4. **SNR** -- Narrowband Gaussian filtering at each period. Signal window: [dist/vmax, dist/vmin]. Noise from the trace tail.

### Phase velocity (Bensen et al. 2007)

Phase-velocity measurement at the group arrival, with cycle-count resolution:

1. **Phase measurement** -- At each group pick, the CWT phase is read at the envelope maximum (parabolic refinement). The instantaneous period (from d(phase)/dt) and centroid period (Shapiro & Singh 1999) are also computed.

2. **Cycle resolution** -- The wavenumber-distance product k*r = omega*dist/U - phi + pi/4 + 2*pi*N is unwrapped along frequency using group slowness as predictor. One integer N per continuous segment is chosen by minimising misfit to a reference curve.

3. **Two-pass workflow** -- Pass 1 runs without a reference (or with a user-supplied one). After all pairs finish, `step0_phase_pass2.py` builds a median reference from pass-1 results for a second pass.

4. **Hankel correction** -- The far-field pi/4 approximation is corrected for finite kr via fixed-point iteration on the exact Hankel function H_0^(2)(kr).

### Diagnostic figures

Each station pair produces detailed multi-panel figures showing:
- CWT/FTAN image with both raw argmax and topology picks
- Far-field boundary (wavelength = distance)
- QC-filtered dispersion curve
- Narrowband SNR curve with pass/fail regions
- Phase velocity picks alongside group velocity
- Summary figure with all components side by side

## File overview

| File | Description |
|------|-------------|
| `config.py` | All paths and parameters -- edit this first |
| `cwt_dispersion.py` | CWT FTAN engine (Morlet CWT, argmax/topology pickers, narrowband SNR) |
| `phase_velocity.py` | Bensen phase velocity (phase at group arrival, unwrapping, Hankel correction) |
| `plotting.py` | Detailed diagnostic FTAN figure generation |
| `pick_dispersion.py` | Main per-pair script: read H5, CWT, pick, phase, plot, write CSV |
| `step0_phase_pass2.py` | Build median reference curve from pass 1, prepare pass 2 |
| `step1_merge_picks.py` | Merge per-pair CSVs into one table with QC |
| `step2_plot_histograms.py` | Pick-density histograms per component |
| `create_filelist.sh` | Generate H5 file list for SLURM |
| `run_picking.slurm` | SLURM array job script |

## Quick start

### 1. Configure

Edit `config.py`:

```python
PROJECT_ROOT = '/path/to/your/project'
CC_PATH = os.path.join(PROJECT_ROOT, 'stacked/h5/files')
TMIN = 0.1       # shortest period (s)
VG_MIN = 0.2     # group velocity min (km/s)
VG_MAX = 2.0     # group velocity max (km/s)
PLOT_FTAN = True  # generate diagnostic figures
DO_PHASE = True   # measure phase velocity
```

### 2. Generate file list

```bash
bash create_filelist.sh
```

### 3. Submit picking (pass 1)

```bash
sbatch run_picking.slurm
```

Output:
- `dispersion_csv/` -- group-velocity picks (one CSV per pair)
- `disp_phase/` -- phase-velocity picks (one CSV per pair)
- `ftan_figures/` -- diagnostic FTAN+SNR+phase figures

### 4. Phase pass 2

```bash
python step0_phase_pass2.py
```

Builds `c_ref.dat`, then set `PHASE_REF_FILE` in config and re-run.

### 5. Merge picks

```bash
python step1_merge_picks.py
```

### 6. Plot histograms

```bash
python step2_plot_histograms.py [--tmax 3.0]
```

## Dependencies

- Python 3.7+
- numpy, scipy, matplotlib, pandas, h5py, pyasdf
- pycwt (Morlet wavelet transform)
- findpeaks (topology-based peak detection)

## References

- Bensen, G. D., et al. (2007). Processing seismic ambient noise data to obtain reliable broad-band surface wave dispersion measurements. GJI, 169, 1239-1260.
- Levshin, A. L., et al. (1989). Seismic Surface Waves in a Laterally Inhomogeneous Earth. Kluwer.
- Levshin, A. L., et al. (1992). Making and validating broadband surface wave dispersion measurements. Ann. Geofis., 35, 17-27.
- Shapiro, N. M. & Singh, S. K. (1999). A systematic error in estimating surface-wave group-velocity dispersion curves. BSSA, 89, 1138-1142.
