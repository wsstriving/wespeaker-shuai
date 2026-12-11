# Copyright (c) 2021 Mobvoi Inc. (authors: Binbin Zhang)
#               2023 Shanghai Jiaotong University (authors: Zhengyang Chen)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import io
import logging
import multiprocessing
import os
import random
import subprocess
import tarfile
import time

import numpy as np
from scipy.io import wavfile

AUDIO_FORMAT_SETS = {'flac', 'mp3', 'm4a', 'ogg', 'opus', 'wav', 'wma'}


def write_wav_to_bytesio(audio_data, sample_rate):
    """Serialize 16-bit PCM audio array to WAV bytes efficiently."""
    audio_data = np.asarray(audio_data, dtype=np.int16)
    wav_stream = io.BytesIO()
    wavfile.write(wav_stream, int(sample_rate), audio_data)
    return wav_stream.getvalue()


def apply_vad(wav_data, vad):
    sr, audio = wavfile.read(io.BytesIO(wav_data))

    voice_part_list = []
    for start, end in vad:
        start, end = float(start), float(end)
        start_idx, end_idx = int(start * sr), int(end * sr)
        if end_idx > start_idx:
            voice_part_list.append(audio[start_idx:end_idx])
    if not voice_part_list:
        return wav_data
    voiced_audio = np.concatenate(voice_part_list, axis=0)
    return write_wav_to_bytesio(voiced_audio, sr)


def write_tar_file(data_list, tar_file, index=0, total=1):
    logging.info('Processing {} {}/{}'.format(tar_file, index, total))
    read_time = 0.0
    write_time = 0.0
    with tarfile.open(tar_file, "w") as tar:
        for item in data_list:
            if len(item) == 3:
                key, spk, wav = item
                vad = None
            else:
                key, spk, wav, vad = item

            if wav.endswith('|'):
                suffix = 'wav'
            else:
                suffix = wav.rsplit('.', 1)[-1].lower()
            if suffix not in AUDIO_FORMAT_SETS:
                raise ValueError(
                    f"Unsupported audio suffix '{suffix}' for '{wav}'."
                )

            ts = time.time()
            if wav.endswith('|'):
                with subprocess.Popen(
                    wav[:-1], shell=True, stdout=subprocess.PIPE
                ) as p:
                    data, _ = p.communicate()
                    if p.returncode != 0:
                        raise RuntimeError(
                            f"Audio pipe command failed ({p.returncode}): {wav}"
                        )
            else:
                with open(wav, 'rb') as fin:
                    data = fin.read()

            if vad is not None:
                data = apply_vad(data, vad)
                suffix = 'wav'
            read_time += (time.time() - ts)
            if not isinstance(spk, str):
                raise TypeError(f"Expected string speaker id, got {type(spk)}")
            ts = time.time()
            spk_file = key + '.spk'
            spk_bytes = spk.encode('utf8')
            spk_data = io.BytesIO(spk_bytes)
            spk_info = tarfile.TarInfo(spk_file)
            spk_info.size = len(spk_bytes)
            tar.addfile(spk_info, spk_data)

            wav_file = key + '.' + suffix
            wav_data = io.BytesIO(data)
            wav_info = tarfile.TarInfo(wav_file)
            wav_info.size = len(data)
            tar.addfile(wav_info, wav_data)
            write_time += (time.time() - ts)
        logging.info('read {} write {}'.format(read_time, write_time))


def get_args(argv=None):
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--num_utts_per_shard',
                        type=int,
                        default=1000,
                        help='num utts per shard')
    parser.add_argument('--num_threads',
                        type=int,
                        default=1,
                        help='num worker processes for making shards')
    parser.add_argument('--prefix',
                        default='shards',
                        help='prefix of shards tar file')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--shuffle',
                        action='store_true',
                        help='whether to shuffle data')
    parser.add_argument('--vad_file',
                        type=str,
                        help='vad file',
                        default='non_exist')
    parser.add_argument('wav_file', help='wav file')
    parser.add_argument('utt2spk_file', help='utt2spk file')
    parser.add_argument('shards_dir', help='output shards dir')
    parser.add_argument('shards_list', help='output shards list file')
    return parser.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    random.seed(args.seed)
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')

    wav_table = {}
    with open(args.wav_file, 'r', encoding='utf8') as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            arr = line.split(maxsplit=1)
            wav_table[arr[0]] = arr[1]

    if args.vad_file != 'non_exist':
        if not os.path.exists(args.vad_file):
            raise FileNotFoundError(
                f"Specified --vad_file does not exist: '{args.vad_file}'"
            )
        vad_dict = {}
        with open(args.vad_file, 'r', encoding='utf8') as fin:
            for line in fin:
                arr = line.strip().split()
                if not arr:
                    continue
                utt, start, end = arr[-3], arr[-2], arr[-1]
                vad_dict.setdefault(utt, []).append((start, end))
    else:
        vad_dict = None

    data = []
    with open(args.utt2spk_file, 'r', encoding='utf8') as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            key, spk = line.split(maxsplit=1)
            if key not in wav_table:
                raise KeyError(f"Utterance '{key}' missing from wav_file.")
            wav = wav_table[key]
            if vad_dict is None or key not in vad_dict:
                data.append((key, spk, wav))
            else:
                data.append((key, spk, wav, vad_dict[key]))

    if args.shuffle:
        random.shuffle(data)

    num = args.num_utts_per_shard
    chunks = [data[i:i + num] for i in range(0, len(data), num)]
    os.makedirs(args.shards_dir, exist_ok=True)

    shards_list = []
    tasks_list = []
    num_chunks = len(chunks)
    with multiprocessing.Pool(processes=args.num_threads) as pool:
        for i, chunk in enumerate(chunks):
            tar_file = os.path.join(args.shards_dir,
                                    '{}_{:09d}.tar'.format(args.prefix, i))
            shards_list.append(tar_file)
            tasks_list.append(
                pool.apply_async(write_tar_file,
                                 (chunk, tar_file, i, num_chunks))
            )
        # Re-raise any worker exception instead of silently writing corrupt list
        for task in tasks_list:
            task.get()

    with open(args.shards_list, 'w', encoding='utf8') as fout:
        for name in shards_list:
            fout.write(name + '\n')


if __name__ == '__main__':
    main()
