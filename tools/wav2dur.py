#!/usr/bin/env python3
# encoding: utf-8

import sys


def get_audio_duration(fname: str) -> float:
    """Return audio duration in seconds without decoding the full waveform."""
    try:
        import soundfile as sf
        info = sf.info(fname)
        return float(info.frames) / float(info.samplerate)
    except Exception:
        import torchaudio
        try:
            info = torchaudio.info(fname)
            return float(info.num_frames) / float(info.sample_rate)
        except Exception:
            waveform, rate = torchaudio.load(fname)
            return float(waveform.shape[-1]) / float(rate)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("Usage: wav2dur.py <wav.scp> <utt2dur>", file=sys.stderr)
        sys.exit(2)

    scp, dur_scp = argv[0], argv[1]
    with open(scp, 'r', encoding='utf-8') as f, open(
        dur_scp, 'w', encoding='utf-8'
    ) as fout:
        cnt = 0
        total_duration = 0.0
        for line in f:
            line = line.strip()
            if not line:
                continue
            wav_id, fname = line.split(maxsplit=1)
            cnt += 1
            duration = get_audio_duration(fname)
            total_duration += duration
            fout.write('{} {}\n'.format(wav_id, duration))
        print('process {} utts'.format(cnt))
        print('total {} s'.format(total_duration))


if __name__ == '__main__':
    main()
