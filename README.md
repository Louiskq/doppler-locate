# doppler-locate

Estimate where a recording was made by matching the Doppler curves of aircraft heard in it against
historical ADS-B flight tracks ([adsb.lol](https://adsb.lol)). It is built to say "no confident match"
rather than guess. **Research prototype: it has not confidently located any single real recording.**

![An airliner's two tones in a London phone recording, with the pitch predicted from its ADS-B track](docs/img/london.png)

## How it works
1. **Curves.** Find tones in the spectrogram whose pitch slides down as an aircraft passes; fit speed,
   closest-approach distance and time.
2. **Flights.** Load every ADS-B track in the area and time window.
3. **Search.** For each candidate location, predict what each flight would have sounded like there and
   score it against the observed curves, allowing for an unknown recording-clock offset.
4. **Chance test.** Repeat with deliberately wrong clocks (decoys). If a decoy fits about as well, nothing
   is claimed.

## Quick start
```bash
uv sync
uv run doppler-locate extract recording.m4a -o out/            # spectrogram + detected curves
uv run doppler-locate analyze recording.m4a --time 2026-12-01T13:34Z --time-window 60s \
    --bbox 51.25,-0.60,51.75,0.35 -o out/                       # search a box (lat,lon,lat,lon)
uv run pytest
```
Faint curves can be traced by hand with `extract --path "t,f;t,f;..."`. `--country IE` runs a tiled search
over a whole country, and `--remote HOST` keeps the large ADS-B and terrain downloads on another machine.

## Results
| Test | Result |
|---|---|
| London, one airliner on Heathrow approach, start time known to the minute | Right flight found. The right spot was the **second** candidate, about 2 km off; the first was on the wrong side of the flight path. Declined. |
| Dublin, phone recording | Declined. The same candidate, 4.7 km from the spot, won every run but never beat chance. |
| Eclipse Soundscapes, 11 windows at 5 US sites | Declined. One early false `likely` was caught by the chance test. |
| Livermore, 4 single-aircraft recordings | Declined (correct: one aircraft cannot fix a point). |
| **Livermore, 37 recordings from one spot, scored together** | **True spot ranked 1st of 55,471 grid cells, within 0.1 km, and beat all 9 decoy clocks (nearest decoy 14 % worse).** |
| DOPPLERGEIST (another public tool) on the same 48 US recordings | 0 located. |

![37 Livermore recordings scored together: the real clock finds the recorder, every decoy clock lands 28-49 km away](docs/img/livermore.png)

## Conclusions
* **One aircraft cannot locate a recording.** It fixes your distance from its track, but not which side
  you were on, and with an uncertain clock not where along it. Among hundreds of flights, some other
  place fits as well.
* **Several aircraft heard from one spot can.** Two or three clear, close aircraft from different
  directions, or many recordings from the same place, are what make a fix possible.
* **Would help most:** an exact start time, a curve detector that works on noisy phone audio without hand
  tracing, a fit threshold that scales with frequency, and calibrated uncertainty radii (the reported
  radii are currently too small).

Full method, every run, and all caveats: [docs/DETAILS.md](docs/DETAILS.md). Benchmark: `bench/run.py`.

## Data and licence
Code: MIT (`LICENSE`). ADS-B: adsb.lol (ODbL; keep the attribution). Terrain: Copernicus GLO-30 with
EGM2008. Test recordings: Eclipse Soundscapes and the Livermore smartphone passages (Zenodo 23424278),
both CC BY 4.0.
