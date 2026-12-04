# SPDX-License-Identifier: Apache-2.0
"""Original checkpoint opened as one file or as HF-indexed shards (CPU only)."""

import json

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.integrations.engines.train.megatron.checkpoint import open_original_checkpoint


def _tensors():
    return {
        "embed.weight": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3),
        "layers.0.ffn.gate.weight": torch.ones(2, 2, dtype=torch.float32),
        "layers.0.ffn.experts.0.w1.weight": torch.arange(4, dtype=torch.uint8).view(2, 2),
    }


def test_single_file_is_read_unchanged(tmp_path):
    t = _tensors()
    save_file(t, str(tmp_path / "model.safetensors"))
    source = open_original_checkpoint(tmp_path)
    assert set(source.keys()) == set(t)
    for k, v in t.items():
        assert torch.equal(source.get_tensor(k), v)


def test_index_keys_and_bytes_come_from_the_named_shard(tmp_path):
    t = _tensors()
    names = list(t)
    save_file({names[0]: t[names[0]]}, str(tmp_path / "a.safetensors"))
    save_file({k: t[k] for k in names[1:]}, str(tmp_path / "b.safetensors"))
    # A tensor present in a shard but absent from the index (e.g. dropped MTP) stays invisible.
    save_file({"mtp.0.weight": torch.zeros(1)}, str(tmp_path / "c.safetensors"))
    weight_map = {names[0]: "a.safetensors", names[1]: "b.safetensors", names[2]: "b.safetensors"}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    source = open_original_checkpoint(tmp_path)
    assert set(source.keys()) == set(names)
    for k, v in t.items():
        assert torch.equal(source.get_tensor(k), v)


def test_index_naming_a_missing_shard_and_unindexed_shards_are_rejected(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"embed.weight": "gone.safetensors"}})
    )
    with pytest.raises(ValueError, match="missing shards"):
        open_original_checkpoint(tmp_path)
    other = tmp_path / "noindex"
    other.mkdir()
    for n in ("a", "b"):
        save_file({"x": torch.zeros(1)}, str(other / f"{n}.safetensors"))
    with pytest.raises(ValueError, match="one safetensors file"):
        open_original_checkpoint(other)
