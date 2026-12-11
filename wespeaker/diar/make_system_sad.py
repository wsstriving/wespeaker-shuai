# Copyright (c) 2022-2024 Xu Xiang
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import concurrent.futures
import functools

from wespeaker.diar.utils import set_single_thread_env
from wespeaker.utils.file_utils import read_scp

_WORKER_VAD_MODEL = None


def _get_vad_model():
    global _WORKER_VAD_MODEL
    if _WORKER_VAD_MODEL is None:
        import silero_vad
        _WORKER_VAD_MODEL = silero_vad.load_silero_vad()
    return _WORKER_VAD_MODEL


def get_args():
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--scp', required=True, help='wav scp')
    parser.add_argument('--min-duration',
                        required=True,
                        type=float,
                        help='min duration')
    args = parser.parse_args()

    return args


def vad(utt_wav_pair,
        min_duration,
        sampling_rate=16000,
        threshold=0.18):
    import silero_vad

    model = _get_vad_model()

    utt, wav = utt_wav_pair

    wav = silero_vad.read_audio(wav, sampling_rate=sampling_rate)
    speech_timestamps = silero_vad.get_speech_timestamps(
        wav, model, sampling_rate=sampling_rate, threshold=threshold)

    vad_result = ""
    for item in speech_timestamps:
        begin = item['start'] / sampling_rate
        end = item['end'] / sampling_rate
        if end - begin >= min_duration:
            vad_result += "{}-{:08d}-{:08d} {} {:.3f} {:.3f}\n".format(
                utt, int(begin * 1000), int(end * 1000), utt, begin, end)

    return vad_result


def main():
    set_single_thread_env()
    import torch
    torch.set_num_threads(1)

    args = get_args()

    run_vad = functools.partial(vad, min_duration=args.min_duration)
    utt_wav_pair_list = read_scp(args.scp)

    with concurrent.futures.ProcessPoolExecutor() as executor:
        print(''.join(executor.map(run_vad, utt_wav_pair_list)), end='')


if __name__ == '__main__':
    main()
