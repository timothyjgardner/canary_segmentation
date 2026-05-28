# Syllable segmentation of repeated birdsong notes

This project segments the individual repeated syllables in a birdsong recording
and visualizes the result. The core idea: the song is a **trill** — the same
note repeated at a steady rate — so we can find the repetition rate from the
**pitch contour** and use it to locate the silent gaps in the **power** trace
that separate successive syllables.

The main deliverable is `syllable_segmentation.png`, produced by
`segment_syllables.py`.

---

## Input data

A single CSV of time-binned acoustic features:

```
USA5288_label17_early_post_pitch_derivative_wiener_entropy.csv
```

- One animal (`USA5288`), syllable `label` 17, `early_post` period.
- ~24,500 time bins, uniformly sampled at **2.7 ms** (sampling rate
  `fs ≈ 370 Hz`).
- The data is organized into 8 `row`s. **Each `row` is an independent ~8 s
  timeline** containing many renditions of the syllable. Rows are segmented
  separately.
- Columns used by the pipeline:
  - `row` — which timeline a bin belongs to.
  - `time_s` — bin time within the row.
  - `pitch_khz` — fundamental pitch (drives the periodicity estimate).
  - `total_power` — acoustic energy (its minima define the boundaries).
  - `is_separator` — layout marker; separator rows carry NaN features.
- A handful of NaNs (separators / dropped frames) are linearly interpolated
  before processing.

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.9+ and `numpy`, `pandas`, `scipy`, `matplotlib`.

---

## Quick start

```bash
source .venv/bin/activate
python segment_syllables.py
```

This writes:

- **`syllable_segmentation.png`** — per-row diagnostic figure (see below).
- **`syllable_boundaries.csv`** — every detected boundary as
  `row, f0_hz, period_ms, boundary_s`.

and prints a per-row summary (repetition rate `f0`, period, number of
syllables).

---

## The segmentation algorithm

For each `row` independently (`segment_row` in `segment_syllables.py`):

### 1. Build clean, uniform traces
Sort by `time_s`, compute `fs = 1 / median(diff(time_s))`, and linearly
interpolate the few NaNs in `pitch_khz` and `total_power`
(`interp_nans`).

### 2. Find the syllable repetition rate from the pitch FFT
`dominant_freq` removes the mean from the pitch contour, applies a Hann window,
takes the real FFT, and picks the **strongest spectral peak inside the
plausible syllable-rate band** `RATE_BAND = (2, 50) Hz` (canary syllables span
a wide tempo range; fast trills can exceed 30 Hz). That peak frequency
`f0` is the repetition rate (≈ 6–6.6 Hz here, i.e. a ~150–167 ms period).

Pitch is used for the *rate* estimate because it oscillates cleanly once per
syllable, giving a sharp spectral peak.

### 3. Bandpass the power trace around `f0` (zero-phase)
`bandpass` builds a 2nd-order Butterworth bandpass spanning `f0 ± frac·f0`
(`frac = 0.5` by default) and applies it with **`scipy.signal.filtfilt`**,
which filters **forward then backward** so the group delay cancels exactly —
**no time lag** is introduced. This isolates the once-per-syllable amplitude
modulation from the busier raw power.

**Edge-transient guard:** before filtering, the trace is **reflection-padded by
`pad_periods` cycles** (default 3) and the padding is trimmed afterward, so the
filter's start/end transients fall in the discarded pad rather than in the real
data. `filtfilt`'s own internal padding is disabled (`padtype=None`) so the
reflection pad is the only one in play.

### 4. Boundaries = minima of the filtered power
`find_peaks(-filtered, distance=0.6·fs/f0)` locates the troughs (the silent
gaps between syllables), with a minimum spacing of 0.6 periods to reject
spurious dips.

### 5. Edge guard on the boundaries
Any boundary within `edge_guard_periods` (default 0.5) of either end of the row
is discarded, since the first/last cycle is the least reliable.

### 6. Snap to the true power trough
The narrowband filter is zero-phase but **symmetrizes** the asymmetric power
bursts, so its minima sit ~30–40 ms off the real (sharp) power gaps. Each
boundary is therefore **snapped to the lowest raw-power sample within
`±snap_periods` of `f0`** (default 0.5 period). Procedure (`snap`):

```
half = snap_periods * fs / f0          # search half-window, in samples
for each boundary index bi:
    window = raw_power[bi-half : bi+half+1]
    snapped = (bi-half) + argmin(window)
boundaries = unique(snapped)
```

After snapping, boundaries land in the true silent gaps (verified offset:
median 0.0 ms vs. independently detected raw-power minima). The snap uses the
**raw** power for precise placement; the filtered signal is only used for
robust, periodicity-guided *detection*.

---

## Reading `syllable_segmentation.png`

One row of panels per song `row`:

- **Left — pitch FFT spectrum.** Purple curve is `|FFT|` of the pitch contour;
  the red dashed line marks the picked `f0`. The title shows `f0` and the
  period.
- **Right — segmentation (first 2 s shown).**
  - **Blue** — pitch contour (left axis, kHz).
  - **Gray (faint)** — raw, mean-subtracted power (debug overlay).
  - **Orange** — zero-phase bandpassed power.
  - **Dotted purple** — filtered-power minima *before* snapping.
  - **Solid green** — final boundaries *after* snapping to the raw-power trough.

The small left shift from each dotted purple line to its green partner is the
snap correction (step 6).

---

## Command-line options

```bash
python segment_syllables.py [options]
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--csv PATH` | the bundled CSV | input file |
| `--frac F` | `0.5` | bandpass half-width as a fraction of `f0` (smaller = more sinusoidal/tighter) |
| `--pad-periods P` | `3.0` | reflection-pad length (in `f0` periods) for the edge-transient guard |
| `--edge-guard P` | `0.5` | drop boundaries within this many periods of either end |
| `--no-snap` | off | keep boundaries at the filtered-power minima (skip step 6) |
| `--snap-periods P` | `0.5` | snap search half-window, in `f0` periods |
| `--out-fig PATH` | `syllable_segmentation.png` | output figure |
| `--out-csv PATH` | `syllable_boundaries.csv` | output boundary table |

Examples:

```bash
# tighter bandpass + more conservative edges
python segment_syllables.py --frac 0.3 --edge-guard 1.0

# leave boundaries on the filtered minima (no snap correction)
python segment_syllables.py --no-snap
```

---

## Outputs

| File | Description |
|------|-------------|
| `syllable_segmentation.png` | per-row FFT + segmentation diagnostic |
| `syllable_boundaries.csv` | all boundaries: `row, f0_hz, period_ms, boundary_s` |

Typical result: ~49–58 syllables per row, repetition rate ~6.0–6.6 Hz
(150–167 ms period), ~406 syllables total across the 8 rows.

---

## Results

### Per-row segmentation

`segment_syllables.py` finds a sharp pitch-FFT peak at **~6.0–6.6 Hz**
(150–167 ms period) in every row and places boundaries in the silent power gaps.
Across the 8 rows this yields **~406 syllables** (49–58 per row).

![Per-row FFT + segmentation diagnostic](syllable_segmentation.png)

*Left: pitch FFT with the picked `f0` (red dashed). Right: pitch (blue), raw
power (gray), zero-phase bandpassed power (orange), pre-snap filtered minima
(dotted purple), and final snapped boundaries (green).*

### Verifying the zero-phase filter

`filtfilt` (forward + backward) introduces **no time lag**: the bandpassed
power (orange) peaks sit exactly on the raw-power (gray) peaks, whereas a
one-way filter would be visibly shifted. The green boundaries land in the true
raw-power troughs after the snap step.

![Zero-phase vs raw power](lag_diagnostic.png)

### Overlaid syllable pitch contours

Slicing each syllable between consecutive boundaries and overlaying the pitch
contours shows a highly stereotyped motif: a sharp early dip to ~5 kHz followed
by a steady sweep up to ~8.5–9.5 kHz.

![Pitch contours overlaid (snapped boundaries)](syllable_pitch_overlay.png)

*Onset-aligned (left) and time-normalized with mean ± 1 SD (right), using the
snapped boundaries.*

For comparison, using the un-snapped filtered-power troughs cuts each syllable
at a non-physical phase (mid-sweep). The snapped version is also tighter once
time-normalized (mean SD across phase 1.09 vs 1.15 kHz).

![Pitch contours overlaid (no snap)](syllable_pitch_overlay_nosnap.png)

---

## Related scripts

- **`overlay_syllables.py`** — segments every row, slices each syllable between
  consecutive boundaries, and overlays all pitch contours (onset-aligned and
  time-normalized, with mean ± SD). Produces `syllable_pitch_overlay.png` and,
  for comparison, `syllable_pitch_overlay_nosnap.png`.

---

## Notes & caveats

- **Zero-phase, but not magic.** `filtfilt` cancels phase delay, but a
  narrowband filter still symmetrizes asymmetric bursts — hence the snap step.
- **`filtfilt` doubles the effective filter order** (a 2nd-order design behaves
  like 4th order) and needs a signal several periods long; both are fine here
  (~3000 samples/row).
- **Sub-sample precision** is one bin (~2.7 ms); boundaries in flat-bottomed
  gaps can jitter by a few ms. Use a narrower `--snap-periods`, or extend the
  snap to a trough centroid / parabolic interpolation, if you need steadier
  placement.
- Rows are processed independently, so `f0` adapts to each row's tempo.
