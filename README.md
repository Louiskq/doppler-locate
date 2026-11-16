# geo-locator (`doppler-locate`)

Estimate where an audio/video recording was made by matching the Doppler curves of passing
aircraft heard in it against historical ADS-B flight tracks.

Status: **Stage 6 of 7** done (audio -> ridges -> forward model -> ADS-B -> location -> report).
Stage 7 (validation on recordings made at known places) is next.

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

## Stage 3: forward physics model (`doppler_locate.physics`)
Given an aircraft track and a listener position, predict the frequency ratio `f_rx / f0` over time.
* `geo.py`: WGS84 geodetic <-> ECEF and local ENU frames (checked against pyproj).
* `track.py`: `AircraftTrack`, a cubic Hermite interpolant in ECEF through the ADS-B positions *and*
  velocities (exact for cubic paths). Gaps longer than `max_gap_s` and times outside the track are
  reported as invalid (NaN), never extrapolated or guessed.
* `doppler.py`: solves the emission time exactly, `|r_obs - r_ac(t_e) - w (t_rx - t_e)| = c (t_rx - t_e)`
  (Newton), then `f_rx/f0 = (c + n.w) / (c - n.(v_ac - w))`, exact for a uniform wind `w`
  and reducing to `c / (c - v_radial)` in calm air. One numba kernel evaluates many candidate
  listener positions at once (~370 ns per evaluation per core).
* `nuisance.py`: per-candidate nuisance fit: source frequency `f0` in closed form and the recording
  clock offset by a 1-D search.
* `dem.py`: ground height from the Copernicus GLO-30 DEM (free anonymous AWS bucket, cached) plus
  the EGM2008 geoid, giving *ellipsoidal* heights that match ADS-B geometric altitude. Attribution:
  "Produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space
  GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved."

Verified against: the Stage 2 analytic model (1e-10), a brute-force root solve on a curved-Earth
great-circle track with wind (1e-8), a closed-form collinear wind case, and the pure-Python
twin of the compiled kernel. Stage 2 decodes audio synthesised from this model.

Practical consequences: sound heard now was emitted earlier, and for an approaching aircraft the
heard range is stretched by `1/(1 - M)` (about 3.4x at 0.7 Mach), so ADS-B windows must be loaded
with a generous time pad (minutes) around the recording.

## Stage 4: historical ADS-B (`doppler_locate.adsb`)
```bash
uv run doppler-locate fetch-adsb --time "2026-11-14T12:00Z" --time-window 30m --duration 10m \
    --bbox "55.7,-3.9,56.1,-3.0" --margin-km 40
```
* **Source: adsb.lol** (`adsblol/globe_history_<year>` GitHub releases, free, no account). Licence
  **ODbL 1.0**: attribute adsb.lol, and share any derived database you redistribute under the same
  licence. One release per UTC day per instance (`prod-0`, `staging-0`, ...), ~3 GB, covering Dec 2025
  onwards for the 2026 repo (older years in their own repos).
* The tar has no index, so each day is **streamed** (resumable on dropped connections) and filtered
  as it goes: ~4 minutes and ~3 GB of traffic per day on one VM core, ~0.5 MB stored. Points are kept
  only inside the time window and the bbox grown by `--margin-km` (+1 neighbour each side for
  interpolation). Results are cached as Parquet; any cached extract that covers a later request is
  reused without downloading.
* Stored per point: time, lat, lon, baro and **geometric** altitude, ground speed, track, vertical
  rates, flags, source (`adsb_icao`, `mlat`, `tisb_*`, ...). Stale-position and on-ground points are
  dropped by default.
* `tracks_from_table` builds `AircraftTrack`s in SI units: geometric altitude (already ellipsoidal) is
  used; holes are filled from the baro offset; aircraft with none fall back to baro + geoid and are
  marked `alt_source = "baro+geoid"` (can be ~100 m off). TIS-B sources are excluded by default.
* **OpenSky Network is not implemented**: its historical database (Trino) needs an OpenSky account
  plus an approved data-access request, and is research/non-commercial only. adsb.lol covers the
  need without one; tell me if you want OpenSky added once you have access.
* Data window: load generously. Sound heard now was emitted earlier (an approaching aircraft's heard
  range is stretched by `1/(1-M)`), so the default `--pad` is 10 minutes either side.

## Stage 5: location search (`doppler_locate.search`) and `analyze`
```bash
# on the machine doing the search (e.g. a laptop); the big data stays on the VM
uv run doppler-locate analyze recording.mp4 --time "2026-11-14T12:00Z" --time-window 5m \
    --bbox "55.85,-3.60,56.00,-3.20" --remote vm --decoys 8 -o out/
```
1. **Coarse pass.** For every flight and every node of a ~1 km grid the geometric closest approach gives
   (distance, time, speed). A (flight, node) pair is plausible for a curve if these match the curve's
   Stage 2 hints within loose tolerances (the straight-line fit is biased on real tracks, so these are
   hints, not measurements). The curves must also imply the same recording-clock offset, i.e. the time
   gaps between flyovers must match the flights' gaps (at least two curves, unless `--explore`).
2. **Fine pass** (default 200 m grid inside and around the surviving cells). A cheap pre-screen, then the
   full forward model per (location, flight, curve); each curve's source frequency is solved in closed
   form and the shared clock offset by a +/-6 s search. **Outlier-tolerant:** a curve that no flight explains
   is left unexplained at a fixed cost (aircraft without ADS-B, false ridges), and the best location is the
   one explaining the most curves well.
3. **Refinement** of each posterior mode with Nelder-Mead; **modes**, not grid points, are the candidates,
   each with a share of the posterior and 68 % / 95 % radii. Likelihood is tempered (capped effective
   sample size, 1 Hz noise floor) because model errors are systematic.
4. **Verdict**: `no_confident_match` (poor fit, a matched flight covering < 70 % of its curve, only one
   of several curves explained, or indistinguishable from chance), `ambiguous` (several plausible
   locations, or one aircraft only), `likely` (every check passes, but **not tested against chance**) and
   `confident` (passed a powered chance test). The chance test (`--decoys N`, needs >= 9) repeats the
   search with the clock window shifted to times where the real flyovers cannot appear, which measures
   how good a luck-match is. **A good fit alone is not evidence**: free location, clock offset and per-ridge
   frequency let distractor flights fit one or two curves by chance (seen in the tests), so `search()`
   never says `confident` without decoys.

**Ridge-level matching (default, `--matching ridges`).** Every detected ridge is matched on its own, so no
grouping step can scramble overlapping aircraft (the failure of harmonic-ratio grouping in a crowded
scene). A ridge's unknown harmonic number and source frequency enter only as a product, solved in closed
form. Hints from a per-ridge straight-line fit are used only if that fit is reliable; **a ridge that is a
recede tail has an unreliable closest-approach time** (it can be minutes off), so for those the clock offset
is searched widely, but only on the coarse grid and ranked rather than thresholded (the true location
ranks #1 of 425 coarse nodes even at 1 km spacing, while 64 % of all nodes score under 8 Hz), seeding the
fast narrow-window fine pass. The clock offset and along-track position trade off, so seeded nodes shift
their reference offset by the change in the flight's closest-approach time. `--matching groups` keeps the
Stage 2 harmonic-group curves.

What the answer looks like depends on how much the data constrain it: with the clock known only to
+/-W, one curve fixes a *stripe* along the flight track on either side of it (left/right mirror images are
indistinguishable); several flyovers by different flights pin a point because they must share one clock
offset. The tool reports that honestly (`ambiguous`, mode masses) rather than picking a spot.

**Where things run.** `--remote vm` runs the heavy-data steps on the VM and copies back only small files:
the ADS-B download/filter (3 GB per UTC day, streamed, cached on the VM as Parquet) returns a filtered slice
(typically < 5 MB), and the DEM (30 MB tiles, on the VM) returns a ~100 m ground-height grid (< 5 MB).
Nothing large is stored on the machine running the search.

## Stage 6: output (`doppler_locate.output`)
`analyze` writes, into `--out-dir`:
* `analysis.json`: the verdict and reasons, ranked candidates (lat/lon, ground height, rms, clock offset,
  posterior share, 68 % / 95 % radii, and **which flight (callsign / ICAO hex) each curve was matched to**),
  the curves used, the chance-test result, the search statistics, the ADS-B licence and the limitations.
* `map.html`: an interactive map (folium / Leaflet) with the posterior heatmap, each candidate with its
  68 % / 95 % circles and a popup, the matched flight tracks (and, as an optional layer, every aircraft in
  the data), and a banner with the verdict wording, the reasons and the limitations. The map tiles load from
  OpenStreetMap when the file is opened in a browser.
* `match_curves.png`: for candidate #1, each observed ridge (dots) against the curve the forward model
  predicts for the matched flight (line), with its rms and how much of it the track covers.

When no location can be claimed (`no_confident_match`) the map and JSON say so and show no marker.
The CLI prints the verdict wording, the ranked candidates and the first caveats.

## Known limitations (be sceptical of the numbers)
* The fit assumes a **straight, constant-speed** path and a uniform speed of sound (set `--temp`).
  Turning or climbing aircraft, wind, and refraction create systematic errors that the reported
  sigmas do **not** include (`uncertainty_kind: statistical_only`). **Measured on real tracks** (audio
  synthesised from 11 real airport departures at Edinburgh, 2026-11-14): speed was 10-26% low and
  distance 10-37% low while the reported sigma was ~1.5%. Closest-approach time was good to ~1.5 s.
  Use speed/distance only as loose hints to prune candidates; final scoring (Stage 5) uses the full
  forward model on the real track, not these fits.
* Airborne data only: on-ground points are dropped, so a departure's ground roll and an arrival's
  rollout are not modelled (an arrival's track ends at touchdown, a departure's starts at lift-off).
* The distance is the 3-D slant range, so altitude and ground distance are not separated here.
* **Faint tails are lost.** Per-frame peak picking cannot recover parts of a curve whose
  per-frame SNR is at noise level (typically the far asymptotes), which weakens the speed
  estimate. Use manual mode or lower `--snr`.
* A curve seen on only one side of closest approach is flagged (`one_sided_coverage`,
  `poorly_constrained_speed`); treat those speeds as unreliable.
* The fundamental is relative to the lowest *detected* harmonic; a missing fundamental cannot
  be told apart from a harmonic series starting higher.
* Wind is a single uniform vector (no shear/refraction); the speed of sound is one value at the
  listener. Real propagation over many km differs, especially for high-altitude jets.
* ADS-B altitude must be *geometric* (ellipsoidal). Barometric altitude can be off by 100 m or more
  and would bias the distance; the Stage 4 loader must convert or flag it.
* GLO-30 is a surface model (tree tops, buildings) so ground height is only good to a few metres.
* **Real-data check (Edinburgh, audio synthesised from real ADS-B, 600 s, 5 aircraft audible within
  8 km, start time given 77 s wrong, +/-5 min allowed).** Grouped matching failed (Stage 2 merged unrelated
  ridges; no group matched a real flyover) and correctly returned `no_confident_match`. **Ridge-level
  matching located the listener to ~3 m, recovered the clock offset (-77.3 s, truth -77.3 s) and
  identified the flights (4 of 5 ridges explained by 2 flights); verdict `likely`** (no chance test in that
  run). The reported 68 % / 95 % radii were 4.7 / 9.5 km: wide because the likelihood is deliberately
  tempered and the clock is only known to +/-5 min. This is audio *synthesised from the same ADS-B
  model*, so it tests the pipeline, not real acoustics.
* Stage 5 assumes a single uniform clock offset; the posterior is tempered but **not yet calibrated on
  real recordings**, so treat the credible radii as rough. Wind and refraction are ignored in the search.
* A recording that contains only one extractable flyover cannot be located (the verdict says so).
* Validated on synthetic signals and on audio synthesised from real ADS-B tracks; real recordings
  made at known places are still to come.
