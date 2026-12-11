# Copyright (c) 2022 Hongji Wang (jijijiang77@gmail.com)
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
"""File I/O helpers for Kaldi-style ``.scp``, list, and table files."""

from typing import List, Tuple


def read_scp(scp_file: str) -> List[Tuple[str, str]]:
    """Read a Kaldi-style ``.scp`` file (including piped commands).

    Args:
        scp_file: Path to the ``.scp`` file where each non-empty line has
            format ``<key> <value...>``.

    Returns:
        List of ``(key, value)`` string pairs.
    """
    key_value_list: List[Tuple[str, str]] = []
    with open(scp_file, "r", encoding='utf8') as fin:
        for line in fin:
            tokens = line.strip().split()
            if not tokens:
                continue
            key = tokens[0]
            value = " ".join(tokens[1:])
            key_value_list.append((key, value))
    return key_value_list


def read_lists(list_file: str) -> List[str]:
    """Read a single-column list file (e.g. ``shard.list`` or ``raw.list``).

    Args:
        list_file: Path to the text file with one entry per line.

    Returns:
        List of stripped non-empty line strings.
    """
    lists: List[str] = []
    with open(list_file, 'r', encoding='utf8') as fin:
        for line in fin:
            stripped = line.strip()
            if stripped:
                lists.append(stripped)
    return lists


def read_table(table_file: str) -> List[List[str]]:
    """Read a whitespace-delimited multi-column table file.

    Args:
        table_file: Path to a table file (e.g. ``utt2spk`` or trial score file).

    Returns:
        List of token lists, one per non-empty line.
    """
    table_list: List[List[str]] = []
    with open(table_file, 'r', encoding='utf8') as fin:
        for line in fin:
            tokens = line.strip().split()
            if tokens:
                table_list.append(tokens)
    return table_list
