# Separate12

Separate any song into 12 instrument stems locally on GPU, with a Gradio mixer.

## Stems
Lead Vocals, Backing Vocals, Kick, Snare, Toms, HiHat, Ride, Crash, Bass, Guitar, Piano, Other (Synth/Strings)

## Pipeline
1. BS-RoFormer - Vocals / Instrumental
2. UVR MDXNET Karaoke - Lead / Backing Vocals
3. HTDemucs 6s - Drums / Bass / Guitar / Piano / Other
4. MDX23C DrumSep - Kick / Snare / Toms / HiHat / Ride / Crash

## Features
- Gradio UI with 12 players, Volume / Mute / Solo mixer
- Presets: Karaoke, Instrumental, Acapella, Drums+Bass, No Drums
- Export Remix.wav, Download all stems as ZIP
- BPM + Key detection

## Run
```bash
pip install -r requirements.txt
python separate12.py