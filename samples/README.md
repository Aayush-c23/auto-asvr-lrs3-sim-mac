# Bundled sample clips

These four small clips are built-in demo inputs for the Auto-AVSR Visual Speech Studio. They are real,
frontal, direct-to-camera speech clips (plus one silent copy) so the lip-reading pipeline can be
demonstrated without recording a webcam clip live.

## Speech clips (with audio)

All speech clips are cut from official White House "Weekly Address" videos hosted on Wikimedia
Commons (works of the U.S. federal government, public domain):

| File | Source | Segment | Notes |
|---|---|---|---|
| `sample_families_challenges.mp4` | [Weekly Address – Cutting the Deficit and Creating Jobs](https://commons.wikimedia.org/wiki/File:Weekly_Address-_Cutting_the_Deficit_and_Creating_Jobs.webm) | 0:20–0:23 (3 s) | Clear frontal speech; used as the "silent" source too |
| `sample_good_news.mp4` | [Weekly Address – Cutting the Deficit and Creating Jobs](https://commons.wikimedia.org/wiki/File:Weekly_Address-_Cutting_the_Deficit_and_Creating_Jobs.webm) | 0:56–1:04 (8 s) | Clear frontal speech |
| `sample_thanksgiving.mp4` | [Weekly Address – Coming Together On Thanksgiving](https://commons.wikimedia.org/wiki/File:Weekly_Address-_Coming_Together_On_Thanksgiving.webm) | 1:46–1:54 (8 s) | Clear frontal speech |

## Silent clip

| File | Source | Notes |
|---|---|---|
| `sample_silent.mp4` | Same 0:20–0:23 segment, audio removed | Demonstrates the `SILENT INPUT` evaluation state (lip-reading still runs; no audio track to compare) |

## Replacing or adding clips

Drop any `.mp4`, `.mov`, or `.webm` clip into this folder (with a clear face and synced audio,
25 fps, ideally under 20 s). The app lists it automatically under **Sample Clips**. For best
lip-reading accuracy use a steady camera, a frontal face, good lighting, and minimal head motion.
