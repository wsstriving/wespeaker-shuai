# Copyright (c) 2022 Binbin Zhang (binbzha@qq.com)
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
import math
import pickle

import lmdb
from tqdm import tqdm


def get_args(argv=None):
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('in_scp_file', help='input scp file')
    parser.add_argument('out_lmdb', help='output lmdb')
    return parser.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    db = lmdb.open(args.out_lmdb, map_size=int(math.pow(1024, 4)))  # 1TB
    txn = db.begin(write=True)
    keys = []
    try:
        with open(args.in_scp_file, 'r', encoding='utf8') as scp_fin:
            for i, line in enumerate(tqdm(scp_fin)):
                line = line.strip()
                if not line:
                    continue
                key, wav = line.split(maxsplit=1)
                keys.append(key)
                with open(wav, 'rb') as wav_fin:
                    data = wav_fin.read()
                txn.put(key.encode(), data)
                if (i + 1) % 100 == 0:
                    txn.commit()
                    txn = db.begin(write=True)
        txn.commit()
        with db.begin(write=True) as meta_txn:
            meta_txn.put(b'__keys__', pickle.dumps(keys))
        db.sync()
    finally:
        db.close()


if __name__ == '__main__':
    main()
