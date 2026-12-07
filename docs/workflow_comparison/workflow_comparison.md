# Group- and phase-velocity picking for GEONAT: old NANT workflow vs. this repository

*Scientific description and comparison. December 2026.*

| | Old workflow | New workflow |
|---|---|---|
| Code | `NoisePy-ant-main/noisepy/dispersion.py` + `scripts/picking/dispersion_curves_V2.py`, `step1_merge_picks.py` (GEONAT variant `NANT_codes/picking/GEONAT/dispersion_curves_GEONAT.py`) | this repo, branch `phase-velocity-hs-port` (`cwt_dispersion.py`, `phase_velocity.py`, `quality_control.py`, `pick_dispersion.py`, `step0`–`step4`) |
| Lineage | NoisePy (Jiang & Denolle 2020) FTAN, adapted by G. Savard (2023) | old workflow + Haute-Sorne `phase_dispersion.py` (phase velocity, QC, export) |
| Measures | group velocity U(T) | group velocity U(T) **and** phase velocity c(T) |
| GEONAT run | `picking_CWT/` | `picking_CWT_v2/` (job 4961077, 36,313 pairs) |

All figures are PNG files in [`figures/`](figures/). They are produced by [`make_figures.py`](make_figures.py), which loads the **old** module (`noisepy/dispersion.py`) and the **new** functions and runs both on the same trace, so every old/new difference shown comes from the code. The example is the Haute-Sorne pair SS.21109–SS.22251 (d = 19.64 km), the reference pair this repository reproduces exactly (29/29 phase and 16/16 group periods).

```
python docs/workflow_comparison/make_figures.py
```

---

## 1. Physical background

### 1.1 Empirical Green's functions from ambient noise

For a diffuse wavefield, the time derivative of the cross-correlation of the noise recorded at stations A and B is, up to amplitude, the Green's function between them (Lobkis & Weaver 2001; Snieder 2004):

$$
\frac{d}{dt}\,C_{AB}(t) \;\propto\; -\,G_{AB}(t) + G_{AB}(-t).
$$

The positive lag (`pos`) holds the wave travelling A → B, the negative lag (`neg`) B → A, and the symmetric lag (`sym`) their average, which raises the signal-to-noise ratio when the noise sources are unevenly distributed. In the 0.2–5 s band used here, the vertical (Z) and radial (R) components hold Rayleigh waves and the transverse component (T) holds Love waves. The nine-component tensor (ZZ, ZR, RZ, RR, TT, …) comes from NoisePy, stacked either linearly or with a phase-weighted stack (PWS; Schimmel & Paulssen 1997).

### 1.2 Dispersion

In a layered medium, surface waves are dispersive. Each frequency travels with:

* **phase velocity** $c(\omega) = \omega / k(\omega)$, the speed of a single crest;
* **group velocity** $U(\omega) = d\omega/dk$, the speed of the energy envelope.

Writing $k = \omega/c$ and differentiating gives

$$
\frac{1}{U} = \frac{1}{c} - \frac{\omega}{c^2}\frac{dc}{d\omega}
\quad\Longleftrightarrow\quad
U(T) = \frac{c(T)}{1 + \dfrac{T}{c}\dfrac{dc}{dT}} .
\tag{1}
$$

For normal dispersion ($dc/dT > 0$), $U < c$. Equation (1) is implemented in `phase_velocity.group_from_phase`. Its inverse, $k(\omega) = k_0 + \int d\omega/U$ (`phase_from_group`), turns a group curve into a phase curve, up to a constant.

Group and phase velocity have different sensitivity kernels in depth; using both constrains the S-wave velocity better than either alone.

### 1.3 Far-field form of the Green's function

For a vertical point force in a laterally homogeneous half-space, the Rayleigh-wave Green's function in the frequency domain is (Aki & Richards 2002)

$$
G(r,\omega) \propto H_0^{(2)}(kr)
\;\xrightarrow{kr \gg 1}\;
\sqrt{\frac{2}{\pi k r}}\; e^{-i\left(kr - \pi/4\right)} .
\tag{2}
$$

The $\pi/4$ term comes from the far-field (asymptotic) form of the Hankel function. Eq. (2) holds when the station spacing is a few wavelengths. This is the origin of the far-field criterion $d \geq n\lambda$ (Bensen et al. 2007 used 3λ, many array studies 1.5–2λ). Section 4.5 shows the error for finite $kr$.

---

## 2. Common core: Morlet CWT frequency–time analysis (FTAN)

Both workflows build the dispersion image the same way, based on the multiple-filter analysis of Dziewonski et al. (1969) and Levshin et al. (1989), but with a continuous wavelet transform instead of a bank of Gaussian filters.

### 2.1 Morlet CWT

With the Morlet mother wavelet ($\omega_0 = 6$)

$$
\psi(\eta) = \pi^{-1/4}\, e^{i\omega_0 \eta}\, e^{-\eta^2/2},
\qquad
W(s,t) = \sum_{t'} x(t')\, \frac{1}{\sqrt{s}}\,\psi^{*}\!\left(\frac{t'-t}{s}\right)\Delta t ,
\tag{3}
$$

computed with `pycwt` using 12 voices per octave ($s_j = s_0\,2^{j\,\delta j}$, $\delta j = 1/12$). The Fourier period of scale $s$ is $T = 4\pi s / (\omega_0 + \sqrt{2+\omega_0^2}) \approx 1.03\,s$ (Torrence & Compo 1998). The scalogram $|W(s,t)|^2$ gives the energy at each period and lag time.

### 2.2 From time to group velocity

At distance $d$, an arrival at lag time $t$ has group velocity $U = d/t$. The energy $|W(T, d/U)|^2$ is interpolated onto a regular grid ($T$ from $T_\text{min} = 0.1$ s to $T_\text{max} = d/3$ km/s in steps of 0.1 s; $U$ from 0.2 to 5 km/s in steps of 0.01 km/s), and each period row is normalised to its maximum:

$$
A(T,U) = \frac{|W(T,\, d/U)|^2}{\max_U |W(T,\, d/U)|^2}.
\tag{4}
$$

The group velocity at period $T$ is the $U$ of a ridge of $A$.

![Fig. 2](figures/fig02_ftan_image.png)

**Fig. 2.** (a) The ZZ trace and the time window. (b) Image from the old code. (c) Image from the new code, with the cone of influence (Section 4.2). The two images are almost identical where the CWT has data. The differences are at the image edges (Section 3.1).

---

## 3. Group velocity: what changed

![Fig. 1](figures/fig01_pipeline_comparison.png)

**Fig. 1.** The two pipelines step by step.

### 3.1 Trace window and image edges

| | Old (`get_disp_image`, L35–62) | New (`cwt_dispersion.get_disp_image`) |
|---|---|---|
| Window | trace **cut** to samples $[d/v_\max,\, d/v_\min]$ before the CWT | trace kept from $t=0$, multiplied by a 5 % Tukey taper over $[d/v_\max,\, d/v_\min]$ |
| Interpolation | `scipy.interpolate.interp2d` (removed in SciPy 1.14) | `RegularGridInterpolator` (linear) |
| Outside the CWT period range | edge values held (`interp2d` clamps) | set to 0 |

Cutting the trace makes the CWT see a discontinuity at both ends of the window, which spreads energy across scales near those times. The taper avoids that. Where the requested grid extends beyond the CWT's longest period, the old image repeats the last computed row. A pick there (such as the 6.5 s pick in the Haute-Sorne legacy output) is not measured, so the new code leaves those rows empty. This is a deliberate difference from Haute-Sorne, which extrapolates.

### 3.2 Argmax ridge picker

At each period the pick is $\hat U(T) = \arg\max_U A(T,U)$, with these rejections:

| | Old (`extract_dispersion`, L104–147) | New |
|---|---|---|
| Near the velocity limit | $\lvert\hat U - v_\max\rvert < 3\,\delta v$ | same |
| Wavelengths | $d / (T\hat U) < $ `minlambda` (1.0 on GEONAT) | same |
| Continuity | pick kept only if each of the **next 15** steps differs by $\le$ `maxgap`·δv = 3 × 0.01 = **0.03 km/s**; the last 15 periods and the first one are never tested | pick kept if it is in a continuous run of $\ge 5$ periods with steps $\le$ 20 × 0.01 = **0.2 km/s** |
| Spikes | remove $i$ if $\hat U_i > \hat U_{i-1} + (\hat U_{i+1} - \hat U_{i-1})$, i.e. $\hat U_i > \hat U_{i+1}$ | remove $i$ if $\lvert\hat U_i - \tfrac12(\hat U_{i-1}+\hat U_{i+1})\rvert >$ `maxgap`·δv, only when both neighbours are adjacent periods (Haute-Sorne rule) |

The old spike test, $\hat U_i > \hat U_{i+1}$, removes every pick on a **falling** branch. A normal Rayleigh group curve has an Airy-phase minimum, so it falls between the maximum and the Airy phase. The 15-step, 0.03 km/s continuity test also removes most picks where the curve is steep.

![Fig. 3](figures/fig03_argmax_picker.png)

**Fig. 3.** (a) Both pickers on the same image. The old picker keeps 21 points (9 on its own image), the new one 51. (b) A synthetic ridge with a hump, a falling branch and a one-period spike at 3.4 s. The old picker keeps 7 of 48 points: the falling branch is removed entirely and the tail at 4.4–5 s survives only because the last 15 periods are never tested. The new picker keeps 47 and removes only the spike.

### 3.3 Topology picker

Both use `findpeaks` (topological persistence; Edelsbrunner et al. 2002) on each period row and keep peaks with persistence above a threshold: 0.3 (old), **0.6** (new). With rows normalised to 1, 0.6 keeps only clearly separated maxima. Note that `findpeaks` adds random noise up to 0.1 to each row before ranking, so topology picks and scores change slightly between runs (both workflows).

### 3.4 Narrowband SNR

At each picked period $T_n = 2\pi/\omega_n$, the trace is filtered with a Gaussian

$$
F_n(\omega) = \exp\!\left[-\alpha\left(\frac{\omega-\omega_n}{\omega_n}\right)^2\right],
\tag{5}
$$

the envelope $e_n(t)$ is taken from the analytic signal, and

$$
\mathrm{SNR}(T_n) = \frac{\max_{t\in S} e_n(t)}{\sqrt{\frac{1}{|N|}\sum_{t\in N} e_n^2(t)}} .
\tag{6}
$$

| | Old (`nb_filt_gauss`, L228–260) | New |
|---|---|---|
| α | 10 (`dispersion_curves_V2.py`) | 5 (`snr_alpha`) |
| Signal window $S$ | $[d/4.5,\, d/0.5]$ (fixed defaults) | $[d/v_\max,\, d/v_\min]$ of the image |
| Noise window $N$ | same length as $S$, ending one window-length before the trace end | starts $2T$ after $S$ ends, length of $S$, at least $\max(10\text{ s}, 5T)$, otherwise SNR = NaN |

A smaller α widens the filter band ($\Delta\omega/\omega \approx 1/\sqrt{\alpha}$), giving a shorter envelope. The $2T$ gap keeps the coda of the signal itself out of the noise window, which otherwise lowers the SNR at long periods.

![Fig. 4](figures/fig04_snr_windows.png)

**Fig. 4.** (a, b) Envelopes and windows at 0.5 and 2 s. (c) SNR(T) from both functions on the same trace. The overall level is similar. The narrower old filter (α = 10) gives a sharper peak near 3 s and lower values at 1.5–2.5 s.

---

## 4. New steps

### 4.1 G_LR0: a Rayleigh-only trace

Following Nayak & Thurber (2020), the four Rayleigh-wave components are combined into one trace. For a retrograde Rayleigh wave, ZR and RZ are the Hilbert transform of ZZ with opposite signs, flipped between causal and acausal lags. After alignment

$$
G_{LR0}(t) = \mathrm{PWS}_{\nu=2}\Big\{\,ZZ,\; RR,\; +\operatorname{sgn}(t)\,\mathcal H[ZR],\; -\operatorname{sgn}(t)\,\mathcal H[RZ]\,\Big\},
\tag{7}
$$

$$
\mathrm{PWS}_\nu\{x_j\}(t) = \frac{1}{M}\sum_{j=1}^{M} x_j(t)\;\left|\frac{1}{M}\sum_{j=1}^{M} e^{i\phi_j(t)}\right|^{\nu},
$$

where $\phi_j$ is the instantaneous phase of $x_j$ (Schimmel & Paulssen 1997). Energy that is coherent across the four components (the Rayleigh wave) is kept; energy present in only some of them (body waves, Love-wave leakage into R, noise) is suppressed. On 40 GEONAT pairs, the aligned ZR and RZ traces correlate with ZZ at +0.29 with these signs and −0.29 with the opposite ones.

G_LR0 is built separately from each stack: the PWS G_LR0 for group velocity, the linear G_LR0 for phase velocity.

![Fig. 7](figures/fig07_glr0.png)

**Fig. 7.** ZZ and G_LR0 for the example pair. On ZZ the picker follows a fast arrival at 2.7–2.9 km/s near 1.2 s and a break at 2.2 s. G_LR0 has a single continuous ridge rising from 1.6 to 2.9 km/s. On GEONAT the same fast ZZ population (≥ 3 km/s at 0.6–1.8 s) disappeared on G_LR0, and with it the cycle skips it caused.

### 4.2 Cone of influence

Near the ends of a finite trace, the wavelet extends past the data, and $W(s,t)$ is unreliable. For the Morlet wavelet, the e-folding time of the edge effect is $\sqrt2\,s$ (Torrence & Compo 1998). At lag $t$, periods longer than

$$
T_\text{COI}(t) \approx 1.03\,\frac{\min(t,\; t_\text{end}-t)}{\sqrt2}
\tag{8}
$$

are inside the cone. The new code reads the COI on the velocity grid ($t = d/U$) and applies the Haute-Sorne rule: a pick with $T > T_\text{COI}(U)$ is removed **together with every longer period**, so the curve stops at the first period that enters the cone. The old workflow has no COI test.

![Fig. 5](figures/fig05_coi.png)

**Fig. 5.** The picks from 5.9 s on fall inside the cone and are removed.

### 4.3 Per-pair far-field window

The old workflow tests $d/\lambda > 1$ for each pick with **its own** velocity, $\lambda = T\hat U$. A slow, wrong pick has a short wavelength and so passes more easily at long periods. The new code sets one period window per pair from a reference curve:

$$
\lambda_\text{ref}(T) = T\,U_\text{ref}(T),\qquad U_\text{ref} \text{ from } c_\text{ref} \text{ by Eq. (1)},
$$

$$
T_\max^{\text{pair}} = \max\{T : d \ge 2\,\lambda_\text{ref}(T)\},\qquad
T_\min^{\text{pair}} = \min\{T : d \le 10\,\lambda_\text{ref}(T)\}.
\tag{9}
$$

All group and phase picks outside $[T_\min^\text{pair}, T_\max^\text{pair}]$ are rejected, and both limits are written to the export file. The 2λ minimum follows Ivan's suggestion (earlier 3λ). The 10λ maximum removes short periods on long paths, where attenuation and phase-branch crowding (Section 4.4) make measurements unreliable.

![Fig. 6](figures/fig06_farfield_window.png)

**Fig. 6.** (a) Period window as a function of distance. (b) Reference phase velocity, the group velocity derived from it, and 2λ.

> **Finding.** $U_\text{ref}$ is computed by differentiating $c_\text{ref}$ (Eq. 1). The current reference is a median of picks with small kinks, and its derivative is noisy: $U_\text{ref}$ is 1.4–1.7 km/s over most of the band but jumps to **3.6 km/s at 3.9–4.1 s**, where $c_\text{ref}$ decreases slightly, and drops to 1.0–1.2 km/s above 4.6 s. As a result, $T_\max^\text{pair}$ jumps from 3.16 s at 9.5 km to 4.70 s at 10 km. Smoothing $c_\text{ref}$ (or fitting a low-order curve) before Eq. (1) would remove these steps. This affects the current run.

### 4.4 Phase velocity (Bensen et al. 2007)

At each group pick $(T, U)$, the CWT phase $\phi$ is read at the envelope maximum ($t_g = d/U$). With Eq. (2), the phase of the empirical Green's function satisfies

$$
k\,d \;=\; \omega\,\frac{d}{U} \;-\; \phi \;+\; \frac{\pi}{4} \;+\; 2\pi N,
\qquad
c = \frac{\omega\,d}{k\,d},
\tag{10}
$$

with an unknown integer $N$ (Bensen et al. 2007, eqs. 9–11). The phase is measured on the **linear** stack, whose phase is not distorted by the PWS weights, at the times of the PWS group picks.

**Choosing N.** $kd$ is unwrapped along frequency, using the group slowness as predictor ($d(kd)/d\omega = d/U$). In each continuous segment, a single $N$ is chosen to minimise the misfit to a reference $c_\text{ref}(T)$. Adjacent choices of $N$ give the branches

$$
c_N(T) = \left(\frac{1}{c_0(T)} + \frac{N\,T}{d}\right)^{-1},
\qquad
\Delta c \approx \frac{c^2\,T}{d}.
\tag{11}
$$

![Fig. 8](figures/fig08_phase_branches.png)

**Fig. 8.** (a) Branches $c_N$ for the example pair and the measured phase velocities (red: after QC). (b) Branch spacing for GEONAT distances. At short periods on long paths, the branches are less than 0.1 km/s apart, so a small reference error picks the wrong $N$. This is why the reference must be close to the true curve, and why the 10λ limit is useful.

**Reference curves.** The reference only has to be within half a branch spacing of the truth. Three were used (Fig. 11):

1. Haute-Sorne fundamental-mode phase velocity (VSG stack), used to start;
2. GEONAT pass 1: median of all components on 200 random pairs (contaminated by ZR/RZ phase offsets and TT);
3. **GEONAT G_LR0 (current)**: median of 5,052 QC-passed G_LR0 phase picks on 200 pairs, 0.21–5.16 s.

![Fig. 11](figures/fig11_reference_curves.png)

**Fig. 11.** The current reference is 0.06–0.25 km/s slower than the all-component one. The dashed line is $U_\text{ref}$ from Eq. (1), with the 3.9–4.1 s spike discussed in Section 4.3.

### 4.5 Hankel correction

Using the far-field form (2) at finite $kr$ introduces a phase error

$$
\delta\phi(kr) = \arg\!\left[\sqrt{\tfrac{2}{\pi kr}}\,e^{-i(kr-\pi/4)}\;\overline{H_0^{(2)}(kr)}\right] \;\approx\; \frac{1}{8kr}.
\tag{12}
$$

It is removed by fixed-point iteration $kr \leftarrow kr_\text{est} - \delta\phi(kr)$, then $c_\text{corr} = c\,kr_\text{est}/kr$ (`hankel_correction`).

![Fig. 9](figures/fig09_hankel.png)

**Fig. 9.** The correction lowers $c$ by 0.26 % at 1.1λ, 0.14 % at 1.5λ, 0.08 % at 2λ and 0.04 % at 3λ. At the 2λ minimum it is small but systematic.

### 4.6 Quality control and export

Each pick is tested in order, and the first failing gate is recorded (`group_killer`, `phase_killer`):

1. narrowband SNR ≥ 5;
2. velocity bounds (group 0.2–3.6 km/s, phase 0.2–4.5 km/s);
3. per-pair far-field window, Eq. (9);
4. band edge (periods too close to the image limit $T_\max = d/3$ km/s);
5. phase only: $c > U$ (normal dispersion), and one measurement per CWT scale when argmax and topology land on the same scale (`scale_dedupe`).

For each pair, the export file holds the median curve per period over lags and pickers, with its standard deviation and count. Points with a spread above `export_max_std` or outside the band are flagged, not deleted (`kept` column).

![Fig. 10](figures/fig10_qc_gates.png)

**Fig. 10.** Example pair: (a) group picks, (b) phase measurements, coloured by the first gate they failed. Most phase rejections are `scale_dedupe` duplicates (topology picks at the same scale as argmax), not bad data.

---

## 5. Parameters (GEONAT)

| Parameter | Old | New | Why |
|---|---|---|---|
| T range | 0.1 s – d/3 | same | |
| U range | 0.2–5 km/s | same (`vg_max` 5) | |
| Argmax `maxgap` | 3·δv, 15-step look-ahead | 20·δv, segments ≥ 5 | keeps falling branches (Fig. 3) |
| Spike test | $\hat U_i > \hat U_{i+1}$ | deviation from neighbour mean > 20·δv | |
| Topology limit | 0.3 | 0.6 | fewer weak secondary peaks |
| SNR α | 10 | 5 | Haute-Sorne value |
| SNR noise window | at trace end | 2T after signal | no coda leakage |
| COI | none | stop at first COI period | |
| Far field | d/λ > 1 per pick (merge) | 2λ ≤ d ≤ 10λ per pair | Section 4.3 |
| Components | ZZ RR RZ ZR TT + 3 products | + G_LR0 | Section 4.1 |
| Stacks | PWS and linear, each picked | PWS → group, linear → phase | |
| Phase velocity | – | on G_LR0 only, Hankel-corrected | |
| Output | one raw pick table | per-pair export, QC table, raw table | |

---

## 6. Results on GEONAT (new workflow, full run)

* 36,313 pairs processed; 358 give no picks.
* Export: 8.6 M rows, 8.2 M kept. QC table: 21.6 M picks, of which 15.1 M pass group QC and 775 k pass phase QC.
* Phase velocity on G_LR0 versus the reference (`phase_cycle_skip_GLR0_picks.png`):

| T (s) | Picks | Median c (km/s) | Reference | Closer to N = ±1 |
|---|---|---|---|---|
| 1 | 8,748 | 1.725 | 1.716 | 27 % |
| 2 | 14,088 | 1.995 | 2.009 | 3 % |
| 3 | 9,957 | 2.249 | 2.293 | 0.1 % |
| 4 | 4,341 | 2.435 | 2.434 | 0 % |

At 2–4 s, the picks form one band around the reference with no branch jumps. At 1 s, picks at 10–14 km drift upward with distance towards the N = −1 branch: a systematic cycle-skip on the longer paths, where the branches are less than 0.2 km/s apart (Fig. 8b).

A quantitative comparison with the old run's merged table (`picking_CWT/`) is not included: the cluster was unavailable while this was written.

---

## 7. Open points

1. **Noisy $U_\text{ref}$** (Section 4.3): smooth $c_\text{ref}$ before computing $T_\max^\text{pair}$.
2. **Cycle skips at 1 s beyond ~9 km**: lower the far-field maximum (e.g. 6λ) or refine the reference at short periods.
3. **No phase below ~0.6 s and a gap near 0.7–0.8 s** in the exported phase curves: not yet explained.
4. **Topology picker randomness** (`findpeaks`): accepted, documented.

---

## References

* Aki, K. & Richards, P. G. (2002). *Quantitative Seismology*, 2nd ed. University Science Books.
* Bensen, G. D. et al. (2007). Processing seismic ambient noise data to obtain reliable broad-band surface wave dispersion measurements. *GJI* 169, 1239–1260.
* Dziewonski, A., Bloch, S. & Landisman, M. (1969). A technique for the analysis of transient seismic signals. *BSSA* 59, 427–444.
* Edelsbrunner, H., Letscher, D. & Zomorodian, A. (2002). Topological persistence and simplification. *Discrete Comput. Geom.* 28, 511–533.
* Jiang, C. & Denolle, M. A. (2020). NoisePy: a new high-performance Python tool for ambient-noise seismology. *SRL* 91, 1853–1866.
* Levshin, A. L. et al. (1989). *Seismic Surface Waves in a Laterally Inhomogeneous Earth*. Kluwer.
* Lobkis, O. I. & Weaver, R. L. (2001). On the emergence of the Green's function in the correlations of a diffuse field. *JASA* 110, 3011–3017.
* Nayak, A. & Thurber, C. H. (2020). Using multicomponent ambient seismic noise cross-correlations to identify higher mode Rayleigh waves and improve dispersion measurements. *GJI* 222, 1590–1605.
* Schimmel, M. & Paulssen, H. (1997). Noise reduction and detection of weak, coherent signals through phase-weighted stacks. *GJI* 130, 497–505.
* Shapiro, N. M. & Singh, S. K. (1999). A systematic error in estimating surface-wave group-velocity dispersion curves and a procedure for its correction. *BSSA* 89, 1138–1142.
* Snieder, R. (2004). Extracting the Green's function from the correlation of coda waves. *Phys. Rev. E* 69, 046610.
* Torrence, C. & Compo, G. P. (1998). A practical guide to wavelet analysis. *BAMS* 79, 61–78.
