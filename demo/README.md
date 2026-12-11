# WeSpeaker Studio — Local Interactive Demo

A standalone local acoustic studio powered directly by the refactored
`wespeaker` package, showcasing:

1. **1:1 Speaker Verification** — Live waveform + Silero VAD active speech
   overlay, 80-bin Kaldi Log-Mel Fbank spectrogram, animated cosine similarity
   gauge, live decision threshold slider, and element-wise voiceprint alignment
   strip (`e_A ⊙ e_B`).
2. **1:N Identification & 2D Embedding Space** — Multi-speaker voiceprint
   gallery (upload, live browser microphone recording, or 4-speaker demo),
   ranked open-set identification, interactive 2D PCA speaker cluster plot, and
   pairwise cosine similarity matrix heatmap.
3. **Speaker Diarization Timeline** — Click-to-play multi-track speaker
   swimlanes ("Who Spoke When"), talk-time distribution, and downloadable RTTM.

## Quick Start

```bash
pip install flask scikit-learn soundfile silero-vad
python demo/app.py --port 8501
# Open http://127.0.0.1:8501
```
