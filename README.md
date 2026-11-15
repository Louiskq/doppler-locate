# geo-locator (`doppler-locate`)

Estimate where an audio/video recording was made by matching the Doppler curves of passing
aircraft heard in it against historical ADS-B flight tracks.

Status: **Stage 2 of 7** done (audio -> spectrogram -> Doppler curve extraction and fitting).
Stages 3-7 (ADS-B forward model, data loaders, location search, output, validation) are next.

## Quick start
```bash
uv sync
uv run doppler-locate spectrogram recording.mp4 -o out/ --duration 600   # spectrogram PNG
uv run doppler-locate extract recording.mp4 -o out/ --temp 18            # curves + fits
uv run pytest
```

## Stage 2: what `extract` does
1. **Ridges.** Peaks are detected on a whitened spectrogram, located to ~0.03 Hz by a parabola
   on the raw dB values, and linked into continuous tracks. Near-static tones (mains hum,
   machinery) are rejected because they do not shift in frequency.
2. **Harmonic groups.** Tracks whose frequency *ratio stays constant in time* and is a ratio of
   small integers are grouped (all harmonics of a moving source share one Doppler factor).
   Harmonic numbers are relative to the lowest detected track.
3. **Fit.** Each group is fitted with the exact straight-flyover model (retarded time solved,
   not approximated): closest-approach time, ground speed, closest-approach (slant) distance and
   source fundamental, each with a 1-sigma uncertainty. Orphan fragments (ridges often break at
   closest approach, where the curve is steepest) are absorbed into a well-fitted group by
   refitting with each candidate harmonic number.
4. **Manual mode** for faint curves: `--box "30-60,200-260"` (seconds, Hz) or
   `--path "30,235;45,200;60,150" --tol 10`, optionally with `--manual-only`.

Outputs: `<name>_curves.json`, `<name>_curves.png` (ridges + fitted curves over the spectrogram)
and `<name>_curve<i>.png` (observed vs model with residuals).

Reported times: `t_emit_cpa_s` is when the aircraft was at closest approach, i.e. the time to
compare with ADS-B; `t_heard_cpa_s` adds the sound travel time (`d / c`, often 1-3 s).

## Known limitations (be sceptical of the numbers)
* The fit assumes a **straight, constant-speed** path and a uniform speed of sound (set `--temp`).
  Turning or climbing aircraft, wind, and refraction create systematic errors that the reported
  sigmas do **not** include. Sigmas are statistical, inflated for overlapping windows.
* The distance is the 3-D slant range, so altitude and ground distance are not separated here.
* **Faint tails are lost.** Per-frame peak picking cannot recover parts of a curve whose
  per-frame SNR is at noise level (typically the far asymptotes), which weakens the speed
  estimate. Use manual mode or lower `--snr`.
* A curve seen on only one side of closest approach is flagged (`one_sided_coverage`,
  `poorly_constrained_speed`); treat those speeds as unreliable.
* The fundamental is relative to the lowest *detected* harmonic; a missing fundamental cannot
  be told apart from a harmonic series starting higher.
* Validated so far on synthetic signals only (see `tests/`); real recordings are still to come.
