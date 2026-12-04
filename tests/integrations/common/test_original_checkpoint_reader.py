# SPDX-License-Identifier: Apache-2.0
"""OriginalCheckpoint reads one file, a one-file directory, or indexed shards (CPU only)."""

import json

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.integrations.common.original_checkpoint import OriginalCheckpoint


def test_file_directory_and_indexed_shards_give_the_same_bytes(tmp_path):
    a = torch.arange(8, dtype=torch.uint8).view(2, 4)
    b = torch.ones(4, 2, dtype=torch.bfloat16)
    one = tmp_path / "one"
    one.mkdir()
    save_file({"x": a, "y": b}, str(one / "model.safetensors"))
    shards = tmp_path / "shards"
    shards.mkdir()
    save_file({"x": a}, str(shards / "s1.safetensors"))
    save_file({"y": b}, str(shards / "s2.safetensors"))
    (shards / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "s1.safetensors", "y": "s2.safetensors"}})
    )
    for checkpoint in (one / "model.safetensors", one, shards):
        with OriginalCheckpoint(checkpoint) as source:
            assert torch.equal(source.get_tensor("x"), a) and torch.equal(source.get_tensor("y"), b)
            assert torch.equal(source.get_slice("x")[1:2], a[1:2])


def test_directory_with_several_unindexed_files_is_rejected(tmp_path):
    for n in ("a", "b"):
        save_file({n: torch.zeros(1)}, str(tmp_path / f"{n}.safetensors"))
    with pytest.raises(ValueError, match="index"):
        OriginalCheckpoint(tmp_path)
