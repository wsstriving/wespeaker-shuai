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

from wespeaker.utils.embedding_processing import EmbeddingProcessingChain


def main(argv=None):
    """Create and serialize an embedding processing chain."""
    parser = argparse.ArgumentParser(
        description='Prepare and save an embedding processing chain.'
    )
    parser.add_argument('--chain',
                        type=str,
                        default='whitening | length-norm ',
                        help='Pipeline string specifying processing links.')
    parser.add_argument('--path',
                        type=str,
                        help='Output path to save the serialized chain.')
    args = parser.parse_args(argv)

    processing_chain = EmbeddingProcessingChain(chain=args.chain)
    processing_chain.save(args.path)


if __name__ == '__main__':
    main()
