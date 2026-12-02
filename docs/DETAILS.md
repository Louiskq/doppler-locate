# doppler-locate: full technical notes and results

Estimate where an audio/video recording was made by matching the Doppler curves of passing
aircraft heard in it against historical ADS-B flight tracks.

Status: **all 7 stages built.** Audio -> ridges -> forward model -> ADS-B -> location -> report, a
country-scale tiled search, and validation on real recordings. **It does not locate single real
recordings** (see "Stage 7" and "Conclusions" below): on every one tried it declined to name a place, and
it is built to decline rather than guess. The best single result (central London) identified the right
flight and put the right answer second, about 2 km off. Combining 37 recordings made at one spot did find
that spot. It is a research prototype, not a finished product.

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
   machinery) are rejected because they do not shift in frequency. Optionally, before peak picking the
   image is **integrated along short sloped lines** (slopes up to +/-60 Hz/s, best slope kept;
   `RidgeConfig.line_s`, **off by default**, 1.0 = 1 s). It is off because on noisy recordings it made
   junk ridges (Dublin: 11 ridges became 207, and its top candidate moved from 4.7 to 11.5 km from the
   truth); on the other benchmark cases it was mixed (see "Benchmark"). On the Livermore phone recordings a real aircraft tone is only a robust z of about
   2 per frame (detection threshold 3), so it gave peaks in 12-42 % of frames and broke into fragments;
   with the line integration the ridge time lying on the aircraft went from 5 to 42 s (N748SP), 102 to
   178 s (N60RS) and 10 to 38 s (N456CS), at about 5 % of real time. Steeper parts of a curve keep their
   per-frame score. Where two lines cross nearly tangentially a ridge can run on along the other one;
   the fit rejects those points, and **only the points a fit keeps are passed to the location search**.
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
    --bbox "55.85,-3.60,56.00,-3.20" --remote vm -o out/
# a whole country (tiled, resumable; see "Country-scale search")
uv run doppler-locate analyze recording.m4a --time "2026-11-18T11:19Z" --time-window 60s \
    --country IE --remote vm -o out/ireland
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
   locations, or only one aircraft matched well), `likely` (every check passes, >= 2 flights matched well,
   but **not tested against chance**) and
   `confident` (passed a powered chance test). The chance test (`--decoys N`, **on by default with 9**;
   needs >= 9 to be able to reach p < 0.1, `0` switches it off) repeats the search with the clock window
   shifted to times where the real flyovers cannot appear, which measures how good a luck-match is.
   **A good fit alone is not evidence**: free location, clock offset and per-ridge frequency let
   distractor flights fit one or two curves by chance (seen in the tests and on real recordings; a
   `likely` verdict without the chance test was wrong three times), so `search()` never says `confident`
   without decoys. **A decoy within 10 % of the real score counts as matching as well** (a tie, not a
   win): counting only strict wins let a real 0.83 Hz beat nine decoys at 0.86-0.89 Hz and pass at p = 0.10
   with the wrong flights (Livermore N748SP, see Stage 7).
5. **Harmonics of one source are one source.** Ridges that overlap in time and keep a small-integer
   frequency ratio (p/q, p, q <= 8, within 0.7 %) while they bend are linked into a *family*; the search
   must explain a family with one flight, and families, not ridges, count as independent sources. Without
   this, four harmonics of one aircraft were each matched to a different flight and counted as four matched
   flights. A wrong link can only make a match harder, never easier.
6. **The clock window is enforced.** `--time` +/- `--time-window` is the stated uncertainty of the recording
   start; no candidate may need a clock offset outside it (plus 6 s). Before this, ridges with an unreliable
   closest-approach time were allowed offsets of window + 150 s, which produced candidates needing the
   recording to start 90 s outside the stated window.

**Ridge-level matching (default, `--matching ridges`).** Every detected ridge is matched on its own, so no
grouping step can scramble overlapping aircraft (the failure of harmonic-ratio grouping in a crowded
scene). A ridge's unknown harmonic number and source frequency enter only as a product, solved in closed
form. (The family link in step 5 only ties ridges whose ratio is measured to stay constant, so it cannot
mix up overlapping aircraft the way ratio grouping did; at worst it makes a match harder.) Hints from a
per-ridge straight-line fit are used only if that fit is reliable; **a ridge that is a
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

## Country-scale search (`doppler_locate.search.country`, `--country` / `--tile-km`)
`--country IE` (or `--bbox` of any size with `--tile-km 60`) runs the same physics tile by tile instead of
over one box. Rough per-country boxes are in `doppler_locate/regions.py`; they are boxes, not borders.
1. The region is cut into overlapping tiles (~60 km, searched 12 km beyond their edges).
2. **Flight-first pruning.** A tile only considers aircraft that were airborne at about the right time and
   came within audible reach (40 km, or the curves' own distance bound if smaller). Most tiles have nothing
   plausible and are dismissed at once.
3. **Quick scan** of every surviving tile (coarse -> fine grid, no refinement). Each result is appended to
   `checkpoint.jsonl` in the output directory, keyed by a signature of the data, curves and settings, so an
   interrupted run resumes where it stopped and a changed problem never reuses stale results.
4. The best few tiles (`--tile-top`) are refined in full. Another region that fits nearly as well (within 20 %
   plus the 1 Hz model-error floor, at least 15 km away) is reported as a **rival** and turns `likely`
   into `ambiguous`.
5. **The chance test searches the same area.** Searching a country gives chance more places to produce
   a good fit than searching a town, so each decoy repeats the whole-region scan with a shifted clock and the
   best score anywhere is compared with the real one.

Limits: tiles are scored with the same uncalibrated machinery as a single box, aircraft farther than the
reach are ignored, the height grid is coarsened for big regions (>= ~12 M nodes), and a country run costs
roughly (tiles with aircraft) x (1 + decoys) quick scans. The 7 country tests use synthetic worlds.
**Real run:** `recording2.m4a` over all of Ireland (48 tiles, 9 region-wide decoys, 93 minutes on a laptop with the
data on the VM) narrowed 48 tiles to the four overlapping ones around Dublin (about 1.77 Hz against 3-5 Hz
elsewhere) and returned the same candidates as the Dublin-box run: `no_confident_match`, p = 0.30 (2 of 9
decoys fit as well), top candidate 11 km from the real spot.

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

## Stage 7: validation on real recordings
All of this was run; no single real recording was located with a confident verdict. (The posterior masses quoted here come
from runs made before a fix: mass used to be shared out over the reported modes only, at most 8, so where
a run had more modes these percentages are somewhat too high.)
* **Own recording (`recording2.m4a`, a phone recording in west Dublin, 2026-11-18 ~11:19 UTC).** Searching a Dublin box with the clock known to +/-60 s: **the first
  run (no chance test, clock window not yet enforced) returned a wrong `likely`**: top candidate 20.7 km
  from the real spot holding 69 % of the posterior, with a recording start 70 s from the stated time,
  outside the +/-60 s window. The second run, with decoys, returned `ambiguous` (top candidate 19.4 km
  away, start 92 s off). Those two failures are why the clock window is now enforced and the chance test
  is on by default. With the clock window enforced and the chance test on by default
  the result is `no_confident_match` (p = 0.20; 1 of 9 decoys fit as well). The top candidate is 11.3 km
  away (63 % of the posterior); a 4.6 km candidate holds 18 %. **The 95 % radius of the top candidate was
  6.9 km and the real miss was 11 km: the radii are not calibrated.** The recording is probably
  dominated by machinery or ventilation tones with slow wobble, which the ridge tracker mistakes for
  distant-aircraft curves; the tool does not yet reject them (a persistence-based filter did not separate
  them from real aircraft ridges, so none was shipped). With line integration on (see Stage 2) the
  extractor made 207 ridges and the top candidate moved to 11.5 km; with it off, 11 ridges, and the same
  candidate wins every run, 4.7 km from the approximate spot (p = 0.30; with a smaller west-Dublin box,
  p = 0.20, same place). The file's own timestamp (19:03 UTC) does not match the stated start; a run at
  the start that timestamp implies (18:28 UTC) fitted worse (2.4-2.9 Hz against 1.7 Hz, candidates
  scattered around Dublin Airport), so 11:19 stands and the file time is when it was saved.
* **Own recording (`Nextr.m4a`, central London, 2026-12-01, start 13:34 UTC to the minute, 594 s).** One
  airliner, clearly heard: two tones (about 1720 -> 1290 Hz and 655 -> 450 Hz) that fit independently to
  the same pass, 73 m/s at about 2 km slant range. The automatic detector missed one tone and broke the
  other into pieces that fitted as road traffic, so both were traced by hand (`extract --path`). Searching
  all of Greater London (508 tracks), **both tones matched the right flight**, BAW45EM, an A321neo on
  Heathrow approach at about 4300 ft, and the predicted curves follow the observed ones closely, kink
  included. The two candidates are the two sides of its track: #1 (72 %) was on the wrong side, about
  3.2 km from the recorder; **#2 (16 %) was on the right side, about 2.1 km away**, almost all of it along
  the track (about 30 s of clock at 70 m/s). The verdict was `no_confident_match`, for two reasons: one
  aircraft cannot say which side, and the fit rms (4.2-4.3 Hz) failed the flat 2 Hz "good match" rule,
  which is too strict for tones at 450-1700 Hz with a few Hz of tracing scatter (it should scale with
  frequency). The 95 % radius of #2 was 758 m against a 2.1 km miss: again not calibrated. This is the best
  real single-recording result: right flight, right distance from its track, wrong side ranked first.
* **Eclipse Soundscapes (public, Zenodo, CC BY 4.0, AudioMoth WAVs with UTC filenames and published site
  coordinates): 11 windows at 5 sites near airports.** No confident results. One window produced a false
  `likely`, which the chance test caught. Nothing here shows the method working on real sound.
* **Livermore smartphone passages (Zenodo 23424278, CC BY 4.0; phone recordings of single aircraft passes
  with an ADS-B KML and the authors' own frequency tracks).** The dataset states no recorder position, so
  I triangulated one from the passages' own closest-approach geometry: 37.6632 N, 121.7818 W, ground about
  152.7 m above mean sea level, with about 2 m residual. Four passages were run against all Bay Area
  adsb.lol traffic (about 630 tracks each). Each passage was run twice: first with per-frame ridge
  detection, then again with the line-integrated ridges, inlier-only curves, harmonic families and the
  10 % chance margin (Stages 2 and 5):

  | passage | curves (sound sources) | verdict | top candidate from truth | nearest of top 5 from truth | true aircraft among the 8 candidates | runtime |
  |---|---|---|---|---|---|---|
  | N748SP_R36, first | 1 | `no_confident_match` (p = 0.70) | 54 km | 17 km | no | 447 s |
  | N748SP_R36, now | 6 (3) | `no_confident_match` (p = 1.00) | 16 km | 16 km (#1) | no | 5685 s |
  | N60RS_R11, first | 6 | `ambiguous` (p = 0.10) | 22 km | 5.7 km (#3) | yes, in #3 | 4501 s |
  | N60RS_R11, now | 8 (4) | `no_confident_match` (p = 1.00) | 42 km | 6.7 km (#5) | yes, in #5 | 5791 s |
  | N814SR_R07, first | 2 | `no_confident_match` | 39 km | 18 km | no | 413 s |
  | N814SR_R07, now | 3 (1) | `no_confident_match` (p = 1.00) | 21 km | 21 km (#1) | no | 568 s |
  | N456CS_R38, first | 1 | `no_confident_match` (p = 0.40) | 32 km | 6.2 km (#5) | yes, in #5 | 615 s |
  | N456CS_R38, now | 3 (2) | `no_confident_match` (p = 1.00) | 13 km | 13 km (#1) | no | 3424 s |

  Nothing was located in either round. An intermediate rerun of N748SP, with the line integration but
  before the harmonic families and the chance margin, returned a wrong `confident` (5 flights for one
  aircraft's harmonics, real 0.83 Hz against decoys at 0.86-0.89 Hz); that is what the margin and the
  families were added for. The `--time` given was the dataset's `received_start_utc`, which is the first
  point of its frequency track; the audio appears to start some seconds earlier, still inside the
  +/-12 s window used. Findings:
  1. **More ridge on the aircraft did not make the search better.** The line integration put 1.7-8x more
     ridge time on the true aircraft, but every passage now ends at p = 1.00: in all four, all nine
     shifted-clock decoys fit to within 10 % of the real clock (N60RS 2.07-2.11 Hz against 2.13 Hz,
     N456CS 1.20-1.37 Hz against 1.26 Hz). The true aircraft dropped from #3 to #5 on N60RS and out of the
     candidates on N456CS. This is mostly geometry, not a search defect.
     Each passage records **one aircraft**, and one aircraft only pins the listener to two lines along
     its track (left or right, at the closest-approach distance). With a free clock offset and about 630
     tracks, other flights at other places produce the same few seconds of Doppler shape. Scoring the true
     flight at the true spot, curve by curve, shows the extracted curves really are the aircraft: N814SR's
     3 curves fit at 0.5-1.6 Hz with consistent clocks (-3 to -4 s), and N60RS's main family at 0.7-1.7 Hz
     (its 3 other "sources" do not fit the true flight at a consistent clock, so they are probably other
     sounds). Those fits are no better than the top wrong candidates or the decoys. The extra "sources"
     let a candidate look like several aircraft, but the chance test rejects that. Runtime also grew up to
     13x, because more curves and one-flight-per-family make the fine search slower.
  2. **The fit thresholds were not what stopped these runs.** In the first round, where the true aircraft
     was found, its ridges fit well (N60RS 1.47 Hz, N456CS 0.73 Hz, both under `good_match_rms_hz = 2.0`).
     The runs failed because wrong places fit as well (or decoys did), not because a true match was
     labelled poor.
  3. **Real model error depends on the passage.** Feeding the dataset's own frequency tracks into the
     forward model at the triangulated spot gave 3.2-3.7 Hz rms for N60RS and N456CS, but those tracks
     have 2.3-2.8 Hz of point-to-point scatter of their own, so the model error there is only about 2 Hz.
     N748SP fits at 10 Hz against 1.2 Hz of scatter (mostly ADS-B track glitches, see "Known limitations"),
     and N814SR at 13 Hz against about 9 Hz of scatter (the remainder not explained).
  4. **Many passages from one spot do locate it.** All 40 passages of the dataset share one recorder, so
     they can be scored together (`bench/joint_passes.py`, not part of the CLI): for each passage, a
     free-clock score map of its largest harmonic family (one flight, clock within +/-18 s) on a 400 m
     grid over the Bay Area box, then J = mean over passages of min((rms / best rms of that passage)^2, 25).
     37 passages gave curves. **With the real clocks the true cell ranks 1 of 55,471 (J = 4.43; the top 8
     cells are all within 0.9 km).** With every passage's clock shifted by the same decoy offset
     (+/-144, +/-288, +/-432, +/-576, +720 s), the best J is 5.05-7.10, always at a place 28-49 km
     away, and the true cell drops to rank 9,133-52,451. The closest decoy is 14 % worse than the real
     clock: past the 10 % margin, but not by much, and with 9 decoys p cannot go below 0.10. Caveat: the
     "true" spot was itself triangulated from these passages (from the ADS-B geometry and the dataset's
     frequency tracks, not from this score).
* **Other public sets:** AeroSonicDB exists (CC BY-NC 4.0); it has not been run.
* **Comparison with DOPPLERGEIST** (a separate public project, PolyForm Noncommercial 1.0.0, v0.1.3;
  installed only for personal testing, nothing copied). Run on the 48 US recordings above (40 Livermore
  passages with the Bay Area box, 8 Eclipse windows with their site boxes, `--online`): **0 located**.
  38 stopped before searching (`unreconciled_discovery_group`: its harmonic grouping rejected the
  detected ridges), 5 found no supported events, 4 had too few independent events, 1 failed on a
  decompression error. On `recording2.m4a` it reported `no_supported_events`. Its documentation makes no
  accuracy claim: its demo is one Livermore passage in a small city box with a hand-picked band, where
  its top candidates were 110-481 m away and still not accepted. Our boxes were larger than its demo's,
  but 38 of the 48 stopped before the search, where the box does not matter.

## Benchmark
`bench/run.py TAG` reruns every real recording with a known position (`bench/cases.json`: 8 Eclipse
windows and 4 Livermore passages; private recordings go in `bench/cases.local.json`, not in git) and
writes `out/bench/TAG/summary.md`: verdict, p, curves, best rms, distance of the top candidate and the
nearest of the top 5, and whether any claim is false. Results on the 10 fast cases (Dublin, 8 Eclipse,
N814SR), line integration on / off: **0 located and 0 false claims either way.** With it off the top
candidate was closer on Dublin (4.7 against 11.5 km), Eclipse 757 12:00 (16.5 against 46 km) and 806
15:00 (16.7 against 20.6 km; its #2 at 1.8 km), further on three others, and three Eclipse windows gave
no curves at all.

## Conclusions
* **One recording with one aircraft cannot be located**, and that is geometry, not a tool defect: one
  pass fixes the distance from the track and, with an exact clock, the position along it, but not the
  side. With a free clock it is two lines, and among hundreds of flights some other place fits as well.
  The London recording is the clean case of this: right flight, right distance, wrong side first.
* **Several aircraft heard from one spot is what makes a fix possible.** 37 Livermore passages, each a
  single aircraft, located their recorder to under 1 km and beat every decoy clock. One recording with
  two or three clear, close aircraft in different directions should do the same; none of the real
  recordings tried here had that.
* **What would help most, in order:** the exact start time (to the second), a curve detector that does
  not need hand tracing on phone audio, a fit threshold proportional to frequency, calibrated radii, and
  a built-in multi-recording mode with its own chance test.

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
  matching put the listener within ~20 m of the truth and recovered the clock offset (-77.2 s, truth
  -77.3 s).** Be precise about the evidence: three ridges matched the true aircraft (EAI52NE) at 0.28-0.37 Hz,
  and their source-frequency products are in the ratio 2:3:4 (real harmonics). A fourth short ridge was
  matched to a different, distant flight at 2.7 Hz: **not a real match** (the plot shows it). Earlier
  versions counted it as a second flight and called the result `confident`; now only curves that fit
  within 2 Hz count toward the number of matched flights, so this run is one well-matched aircraft, which
  by design cannot pin a position on its own. The result is a correct location backed by one aircraft and
  a decoy test, not by two independent flights. This is audio *synthesised from the same ADS-B model*, so
  it tests the pipeline, not real acoustics.
* Stage 5 assumes a single uniform clock offset; the posterior is tempered but **not calibrated**: in
  Dublin the best candidate was ~11-20 km away against a 95 % radius of 3-8 km, and in London the right-side
  candidate was 2.1 km away against a 95 % radius of 758 m.
* The "good match" rule is a flat 2 Hz rms. That is too strict for high tones (in London, a right-flight
  fit at 1300-1700 Hz scored 4.3 Hz) and too loose for low ones; it should scale with frequency.
  Treat the radii as statistical only. Wind and refraction are ignored in the search.
* **Machinery, ventilation and other steady tones with a slow wobble can be mistaken for the Doppler curve
  of a distant aircraft.** The tool does not yet reject them; the chance test is the only guard.
* **Real ADS-B tracks are noisier than the model assumes.** The Doppler curve is predicted from the track's
  positions and velocities, interpolated exactly. On the Livermore passage N748SP, glitchy velocity
  fields and a few metres of position jitter put spurious 5-10 % wiggles into the predicted frequency
  curve, which the real sound does not show. Fitting the dataset's own frequency track, a smoothing spline
  through the positions (about 2-7 m residual) cut the rms for that passage from 10.2 to 5.7 Hz and
  made little or no difference for the other three (3.65 to 3.21, 3.25 to 3.23, 13.5 to 13.1 Hz).
  Smoothing is not in the tool: it was not shown to change any search result, because the extractor
  gave that passage only one ridge. One passage (N814SR) still fits at 13 Hz for a reason I have not found.
* A recording that contains only one extractable flyover cannot be located (the verdict says so).
* Validated on synthetic signals and on audio synthesised from real ADS-B tracks. On real single
  recordings (Stage 7 above) it has always declined; at best (London) the right place was its second
  candidate.

## Data and licences
ADS-B history is from adsb.lol (ODbL); keep that attribution on anything derived from it. Ground heights are
Copernicus GLO-30 with EGM2008. The Eclipse Soundscapes recordings and the Livermore smartphone passages
used for testing are CC BY 4.0. The code is MIT-licensed (`LICENSE`).
