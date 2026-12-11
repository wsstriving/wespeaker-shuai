# Copyright (c) 2024 Johan Rohdin (rohdin@fit.vutbr.cz)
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

import kaldiio
import numpy as np

from wespeaker.utils.embedding_processing import EmbeddingProcessingChain


def _parse_output_spec(output_file: str) -> str:
    """Build a kaldiio write specifier from a ``.ark,scp`` / ``.ark`` path."""
    for suffix in ('ark,scp', 'scp,ark'):
        if output_file.endswith(suffix):
            prefix = output_file[:-len(suffix)]
            return f'ark,scp:{prefix}ark,{prefix}scp'
    if output_file.endswith('ark'):
        return f'ark:{output_file}'
    raise ValueError(
        "Invalid file extension of output file {}".format(output_file)
    )


def main(argv=None):
    """Apply a saved embedding processing chain to Kaldi scp embeddings."""
    parser = argparse.ArgumentParser(
        description='Apply an embedding processing chain to embeddings.'
    )
    parser.add_argument('--path',
                        type=str,
                        default='',
                        help='Path to processing chain.')
    parser.add_argument('--input',
                        type=str,
                        default='',
                        help='Input scp file.')
    parser.add_argument('--output',
                        type=str,
                        default='',
                        help='Output scp/ark file.')
    args = parser.parse_args(argv)

    processing_chain = EmbeddingProcessingChain()
    processing_chain.load(args.path)

    embd = []
    utt = []
    for k, v in kaldiio.load_scp_sequential(args.input):
        utt.append(k)
        embd.append(v)
    embd = np.array(embd)
    utt = np.array(utt)

    print("Read {} embeddings of dimension {}.".format(embd.shape[0],
                                                       embd.shape[1]))

    embd = processing_chain(embd)

    write_spec = _parse_output_spec(args.output)
    with kaldiio.WriteHelper(write_spec) as writer:
        for i, u in enumerate(utt):
            writer(u, embd[i])

    print("Wrote {} embeddings of dimension {}.".format(
        embd.shape[0], embd.shape[1]))


if __name__ == '__main__':
    main()
