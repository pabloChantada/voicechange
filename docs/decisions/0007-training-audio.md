# ADR 0007 — Audio to train character voices

- **Status:** proposed (2026-12-22), waiting for Chantada
- **Milestone:** M5
- **Training itself:** ADR 0008

## Context

An RVC character model needs clean speech from one character: no music, no effects, no other voices. SPEC §8 sets the limits: the audio and characters belong to Riot and the voices to real actors. Models may be passed **in private to friends**, and are **never** published.

voicechange does not download, scrape or extract audio. `voicechange dataset` starts from a folder the user already has.

## Options for the source

| | The user's own game files | Videos (compilations, streams) | Chantada's own voice |
|---|---|---|---|
| Music and effects | Each line is usually a separate file, but some have effects built in | Often mixed under the voice | None |
| Quality | Compressed once | Compressed again by the site | As good as the micro |
| Which character | Usually known from the file or folder | Has to be separated by hand | Clear |
| Rights | Riot's and the actor's. Extracting files may be against the game's terms | The same, plus the author's and the site's terms | No problem |
| Can be published | Never | Never | Yes: use it for demos |

The quality rows are what is expected, not something measured here.

**Not verified:** Riot's fan content policy ([Legal Jibber Jabber](https://www.riotgames.com/en/legal)) could not be opened from the development environment. Search excerpts say that it allows free community projects, that Riot can withdraw the permission, and that it does not allow its IP in games and apps. They say nothing about training voices. Private use is this project's own limit, **not a permission from Riot**: Chantada should read the current policy before training. This is not legal advice.

## Decision (proposed)

1. **Source:** the user's own game files, one folder per character. Videos only if a character has no other source, because `dataset` cannot remove music, only reject what has it.
2. **Cleaning:** `voicechange dataset IN_DIR OUT_DIR`, then **listening to the clips**. Rejecting is preferred to separating voice and music: separation leaves traces that the model would learn, and needs another model and new dependencies.
3. **Privacy:** audio and models stay in folders that git ignores (`in/`, `out/`, `models/`). `report.csv` contains file names, so it is as private as the audio. A model is passed directly to a friend, never through a public link.
4. Real people (streamers, friends) are out, unless they agree.

### How `dataset` works

1. Reads wav, flac, ogg, mp3 and others that `soundfile` opens, as mono 48 kHz. Others (`.mp4`, `.wem`...) are listed as "convert it to wav first".
2. Removes silences longer than 0.4 s and cuts long phrases at quiet moments.
3. Rejects each piece for one reason, by three measures with adjustable limits:

| Reason | Measure | Option (default) |
|---|---|---|
| `music` | Share of time with a tone that stays still: a voice always moves | `--max-steady` (0.28) |
| `no voice` | Share of loud sound with a voice pitch | `--min-voiced` (0.25) |
| `background` | Level of the quietest moments against the loud ones | `--max-background-db` (-22) |

4. Joins the good pieces into clips of 3-10 s, only within one folder. What does not reach 3 s is rejected as `too short`.
5. Writes `clips/`, `rejected/` and `report.csv` (source, times, reason and measures of every piece), so a wrong rejection can be copied back.

It never changes the input. It refuses an output folder that is not empty. It adds no dependencies.

`--overwrite` removes only the files listed in the `report.csv` of an earlier run, and only if their content is still the one recorded there (size and SHA-256): a clip trimmed in an editor stops it. If that report was edited or lists strange names, or if `clips/` or `rejected/` is a link or a Windows junction, it stops and touches nothing. The new run is written completely in a temporary folder (`.dataset-...`) before the old one is replaced; if a file is open in another program, everything goes back. After a power cut, or a second Ctrl+C while files go back, that folder can stay: if it happens during the replacement, the old clips are inside, in `old/`.

## Measured detection

`uv run python scripts/measure_dataset.py`. The voice is the project's only real one, 4.8 s, as it is and shifted ±3 semitones; 10 random versions of each sound, so 30 mixes per number. "Detected" = nothing of the mix is kept. The limits were set with the first group and not touched after measuring the second.

| Sound under the voice | Voice 5 dB louder | 10 dB | 15 dB | 20 dB | 25 dB |
|---|---|---|---|---|---|
| *Used to set the limits* | | | | | |
| Long chords | 100 % | 100 % | 100 % | 100 % | 97 % |
| Chords and drums | 100 % | 100 % | 100 % | 100 % | 100 % |
| White noise | 100 % | 100 % | 100 % | 0 % | 0 % |
| *Only to measure* | | | | | |
| Plucked chords | 100 % | 100 % | 100 % | 100 % | 100 % |
| Melody | 100 % | 100 % | 100 % | 33 % | 7 % |
| Bass and drums | 100 % | 100 % | 77 % | 43 % | 13 % |
| Hum | 100 % | 100 % | 100 % | 0 % | 0 % |
| Crowd | 100 % | 97 % | 60 % | 7 % | 0 % |

| Short effect (0.8 s) | Alone | Over the voice |
|---|---|---|
| Explosion, whoosh (used to set the limits) | 100 % | **0 %** |
| Steps, sword | 100 % | **0 %** |
| Laser | **0 %** | **0 %** |

**Clean voice wrongly rejected:** 11 of 225 fragments (5 %), all as `music`; 7 of them are the 25 shifted down 5 semitones (28 %). Low voices suffer more.

How far to trust this:

- **Effects over the voice are not detected at all.** Only listening finds them.
- The sounds are synthetic and the voice is one person's. Real music, reverb and shouting can give very different numbers. The pitch measure of the second group had been seen once before the limits were set.
- Whispers, breaths and robotic voices are probably rejected: they have little pitch or a pitch that does not move.
- The reason can be wrong even if the rejection is right (hum as loud as the voice comes out as `no voice`).

## Consequences

- The command saves time, but does not replace listening. It says so when it ends.
- For low voices, try `--max-steady 0.4` if good clips appear in `rejected/` as `music`.
- After editing a clip, `--overwrite` refuses that folder and names the file: move the clip to another folder, or use a new output folder. Reports without size and SHA-256 (first versions) are refused too.
- Saving `report.csv` from Excel can change its format, and then `--overwrite` refuses that folder: use a new one.
- Files are read in blocks, twice: 11 minutes of 44.1 kHz stereo went from 1239 MB of memory to 171 MB, with identical output.
- A file with less than about 5 % of sound is reported as "is silent": cut it by hand first.

## Questions for Chantada

1. Are your own game files the source, once you have read Riot's policy?
2. Which character first? One with a natural voice and many lines is the easiest.
3. Is it right to prefer losing some good clips to keeping dirty ones?
