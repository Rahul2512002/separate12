# separate12.py - 12 stems + mixer + presets + zip + BPM/Key
import os, shutil
from pathlib import Path
try:
    import imageio_ffmpeg
    os.environ["PATH"] = str(Path(imageio_ffmpeg.get_ffmpeg_exe()).parent) + os.pathsep + os.environ["PATH"]
    print("Using ffmpeg:", imageio_ffmpeg.get_ffmpeg_exe())
except Exception: pass

import torch, numpy as np, soundfile as sf, gradio as gr
print("Using:", "cuda" if torch.cuda.is_available() else "cpu")
from audio_separator.separator import Separator

BASE = Path(__file__).parent
OUT, TMP, MODELS = BASE/"stems_12", BASE/"stems_tmp", BASE/"models"
print("Stems folder:", OUT, "| exists:", OUT.exists(), "| files:", len(list(OUT.glob('*.wav'))) if OUT.exists() else 0)
for d in [OUT, TMP, MODELS]: d.mkdir(exist_ok=True)

STEMS = ["01_lead_vocals.wav","02_backing_vocals.wav","03_kick.wav","04_snare.wav",
"05_toms.wav","06_hihat.wav","07_ride.wav","08_crash.wav",
"09_bass.wav","10_guitar.wav","11_piano.wav","12_other_synth_strings.wav"]
LABELS = [s[3:-4].replace("_"," ").title() for s in STEMS]
# index: 0 lead,1 backing,2 kick,3 snare,4 toms,5 hihat,6 ride,7 crash,8 bass,9 guitar,10 piano,11 other

def run_separator(input_file, model_filename, out_dir):
    sep = Separator(output_dir=str(out_dir), model_file_dir=str(MODELS), output_format="WAV",
        normalization_threshold=0.9, use_autocast=True,
        mdx_params={"hop_length":1024,"segment_size":256,"overlap":0.25,"batch_size":2,"enable_denoise":False},
        demucs_params={"segment_size":"Default","shifts":1,"overlap":0.25,"segments_enabled":True},
        mdxc_params={"segment_size":512,"override_model_segment_size":True,"batch_size":2,"overlap":2,"pitch_shift":0})
    sep.load_model(model_filename=model_filename)
    outputs = sep.separate(str(input_file))
    full=[]
    for o in outputs:
        p=Path(o)
        if not p.exists(): p=out_dir/p.name
        full.append(p)
    del sep
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return full

def find(files,kw):
    for f in files:
        if kw in f.name.lower(): return f
def copy_to(src,dst):
    if src and Path(src).exists(): shutil.copy(src, OUT/dst)

def detect_bpm_key(song_path):
    try:
        import librosa
        y, sr = librosa.load(str(song_path), sr=22050, mono=True, duration=120)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(np.atleast_1d(tempo)[0])
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        profile = chroma.mean(axis=1)
        notes = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]
        # Krumhansl major/minor profiles
        major = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
        minor = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])
        best, key = -1, "?"
        for i in range(12):
            for prof, mode in [(major,"Major"),(minor,"Minor")]:
                score = np.corrcoef(np.roll(prof,i), profile)[0,1]
                if score > best: best, key = score, f"{notes[i]} {mode}"
        return f"BPM: {bpm:.1f}  |  Key: {key}  |  Camelot-friendly for DJ mixing"
    except Exception as e:
        return f"BPM/Key detection failed: {e}"

def separate_song(song_path, progress=gr.Progress()):
    if not song_path: raise gr.Error("Upload a song first")
    song=Path(song_path)
    progress(0.02, desc="Detecting BPM + Key")
    bpm_key = detect_bpm_key(song)
    for f in OUT.glob("*.wav"): f.unlink()
    if TMP.exists(): shutil.rmtree(TMP)
    TMP.mkdir()
    progress(0.05, desc="[1/4] Vocals / Instrumental")
    f1=run_separator(song,"model_bs_roformer_ep_317_sdr_12.9755.ckpt",TMP/"s1")
    vocals,instrumental=find(f1,"(vocals)"),find(f1,"(instrumental)")
    copy_to(vocals,STEMS[0])
    progress(0.45, desc="[2/4] Backing Vocals")
    try:
        f2=run_separator(vocals,"UVR_MDXNET_KARA_2.onnx",TMP/"s2")
        copy_to(find(f2,"(vocals)"),STEMS[0]); copy_to(find(f2,"(instrumental)"),STEMS[1])
    except: copy_to(vocals,STEMS[1])
    progress(0.60, desc="[3/4] Drums/Bass/Guitar/Piano/Other")
    f3=run_separator(instrumental,"htdemucs_6s.yaml",TMP/"s3")
    drums=find(f3,"(drums)")
    copy_to(find(f3,"(bass)"),STEMS[8]); copy_to(find(f3,"(guitar)"),STEMS[9])
    copy_to(find(f3,"(piano)"),STEMS[10]); copy_to(find(f3,"(other)"),STEMS[11])
    progress(0.80, desc="[4/4] Drum kit split")
    f4=run_separator(drums,"MDX23C-DrumSep-aufr33-jarredou.ckpt",TMP/"s4")
    for kw,idx in [("(kick)",2),("(snare)",3),("(toms)",4),("(hh)",5),("(ride)",6),("(crash)",7)]:
        copy_to(find(f4,kw),STEMS[idx])
    return [str(OUT/s) if (OUT/s).exists() else None for s in STEMS]+["Done. 12 stems ready.", bpm_key]

def load_existing(song_path):
    bpm_key = detect_bpm_key(song_path) if song_path else "Upload song to detect BPM/Key, or separate a new song"
    return [str(OUT/s) if (OUT/s).exists() else None for s in STEMS]+["Loaded existing stems from stems_12", bpm_key]

def export_remix(*args):
    vols,mutes,solos=args[:12],args[12:24],args[24:36]
    any_solo=any(solos); mix=None; sr_out=44100
    for i,name in enumerate(STEMS):
        path=OUT/name
        if not path.exists() or mutes[i] or vols[i]==0: continue
        if any_solo and not solos[i]: continue
        audio,sr=sf.read(str(path),always_2d=True); sr_out=sr
        audio=audio.astype(np.float32)*(vols[i]/100.0)
        if mix is None: mix=audio
        else:
            if len(audio)>len(mix): mix=np.pad(mix,((0,len(audio)-len(mix)),(0,0)))
            elif len(mix)>len(audio): audio=np.pad(audio,((0,len(mix)-len(audio)),(0,0)))
            mix=mix+audio
    if mix is None: raise gr.Error("All stems muted / volume 0")
    peak=np.max(np.abs(mix))
    if peak>0.99: mix=mix/peak*0.99
    out=OUT/"remix.wav"; sf.write(str(out),mix,sr_out,subtype="PCM_16")
    return str(out), f"Exported remix.wav | peak before normalize: {peak:.2f}"

def make_zip():
    import zipfile
    files = [OUT/s for s in STEMS if (OUT/s).exists()]
    if not files: raise gr.Error("No stems yet - separate or load existing first")
    zip_path = OUT / "stems_12_all.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, arcname=f.name)
    return str(zip_path), f"ZIP ready: {zip_path.name} ({zip_path.stat().st_size/1024/1024:.1f} MB)"

# Presets return: 12 vols + 12 mutes + 12 solos
def preset(name):
    vols=[100]*12; mutes=[False]*12; solos=[False]*12
    if name=="karaoke": mutes[0]=True  # mute lead, keep backing+music
    elif name=="instrumental": mutes[0]=mutes[1]=True
    elif name=="acapella": solos[0]=solos[1]=True
    elif name=="drums_bass":
        for i in [2,3,4,5,6,7,8]: solos[i]=True
    elif name=="no_drums":
        for i in [2,3,4,5,6,7]: mutes[i]=True
    elif name=="reset": pass
    return vols+mutes+solos+[f"Preset applied: {name} - now click Export Remix"]

with gr.Blocks(title="Separate12") as demo:
    gr.Markdown("# Separate12\nSong -> 12 instrument stems -> remix")
    with gr.Row():
        song_in=gr.Audio(label="Upload song (mp3/wav/flac)",type="filepath")
        with gr.Column():
            separate_btn=gr.Button("Separate into 12 Stems",variant="primary",size="lg")
            load_btn=gr.Button("Load Existing stems_12 (no re-separate)")
            bpm_box=gr.Textbox(label="BPM + Key",interactive=False)
            status=gr.Textbox(label="Status",interactive=False)
    gr.Markdown("### Presets (one click, then Export)")
    with gr.Row():
        preset_btns=[gr.Button(t) for t in ["Karaoke","Instrumental","Acapella","Drums + Bass Only","No Drums","Reset Mixer"]]
    preset_names=["karaoke","instrumental","acapella","drums_bass","no_drums","reset"]

    players,vol_sliders,mute_boxes,solo_boxes=[],[],[],[]
    for i in range(0,12,3):
        with gr.Row():
            for j in range(i,i+3):
                with gr.Column():
                    players.append(gr.Audio(label=f"{j+1}. {LABELS[j]}",type="filepath",interactive=False))
                    vol_sliders.append(gr.Slider(0,150,value=100,step=1,label="Volume %"))
                    with gr.Row():
                        mute_boxes.append(gr.Checkbox(label="Mute"))
                        solo_boxes.append(gr.Checkbox(label="Solo"))
    with gr.Row():
        export_btn=gr.Button("Export Remix.wav",variant="primary",size="lg")
        zip_btn=gr.Button("Download All 12 Stems as ZIP",size="lg")
    remix_out=gr.Audio(label="Your Remix",type="filepath",interactive=False)
    zip_out=gr.File(label="Stems ZIP")

    separate_btn.click(separate_song,inputs=song_in,outputs=players+[status,bpm_box])
    load_btn.click(load_existing,inputs=song_in,outputs=players+[status,bpm_box])
    export_btn.click(export_remix,inputs=vol_sliders+mute_boxes+solo_boxes,outputs=[remix_out,status])
    zip_btn.click(make_zip,outputs=[zip_out,status])
    for btn,name in zip(preset_btns,preset_names):
        btn.click(lambda n=name: preset(n),outputs=vol_sliders+mute_boxes+solo_boxes+[status])

if __name__=="__main__":
    for port in [7860, 7861, 7862, 7863, 7864]:
        try:
            print(f">>> OPEN THIS IN CHROME: http://127.0.0.1:{port} <<<")
            demo.launch(server_name="127.0.0.1", server_port=port, inbrowser=True)
            break
        except OSError:
            print(f"Port {port} busy, trying next...")
            continue