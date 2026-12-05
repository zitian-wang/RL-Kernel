# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for leaving frozen original buffers out of a phase checkpoint."""

import hashlib
import json
import struct

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.integrations.engines.train.megatron.checkpoint import (
    NativePackedExperts,
    original_tensor_sha256,
)
from rl_engine.integrations.engines.train.megatron.checkpoint_state import (
    frozen_original_state_names,
)


class _Frozen(torch.nn.Module):
    frozen_original_buffers = ("codes", "scales")

    def __init__(self):
        super().__init__()
        self.register_buffer("codes", torch.arange(8, dtype=torch.uint8))
        self.register_buffer("scales", torch.ones(2, dtype=torch.uint8))
        self.register_buffer("other", torch.zeros(1))


def model():
    root = torch.nn.Module()
    root.norm = torch.nn.Linear(2, 2)
    root.layers = torch.nn.ModuleList([_Frozen(), torch.nn.Linear(2, 2), _Frozen()])
    return root


def test_names_are_exactly_the_declared_persistent_buffers():
    root = model()
    names = frozen_original_state_names(root)
    assert names == ["layers.0.codes", "layers.0.scales", "layers.2.codes", "layers.2.scales"]
    assert set(names) < set(root.state_dict())
    assert "layers.0.other" not in names


def test_real_quantized_modules_declare_their_registered_buffers():
    from rl_engine.backends.rocm.gemm.checkpoint_fp8 import CheckpointFP8Linear
    from rl_engine.integrations.engines.train.megatron.native_w4a16 import _Projection

    projection = _Projection(
        torch.zeros(2, 4, dtype=torch.uint8), torch.zeros(2, 1, dtype=torch.uint8)
    )
    assert set(projection.frozen_original_buffers) == set(projection._buffers)
    assert frozen_original_state_names(projection) == ["codes", "scales"]
    assert CheckpointFP8Linear.frozen_original_buffers == ("codes", "scales")
    assert NativePackedExperts.frozen_original_buffers == (
        "w1_codes",
        "w1_scales",
        "w2_codes",
        "w2_scales",
    )


@pytest.mark.parametrize("trainable", ["parameter", "requires_grad"])
def test_trainable_declared_buffer_is_rejected(trainable):
    root = model()
    if trainable == "parameter":
        del root.layers[0]._buffers["codes"]
        root.layers[0].codes = torch.nn.Parameter(torch.zeros(8))
    else:
        root.layers[0].codes = torch.zeros(8, requires_grad=True)
    with pytest.raises(ValueError):
        frozen_original_state_names(root)


def test_non_persistent_declared_buffer_is_rejected():
    root = model()
    root.layers[0]._non_persistent_buffers_set.add("codes")
    with pytest.raises(ValueError, match="persistent"):
        frozen_original_state_names(root)


def _span_sha256(path):
    """Per-tensor sha256 the way recipes lock_checkpoint.py hashes a safetensors data span."""
    raw = path.read_bytes()
    (length,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + length])
    header.pop("__metadata__", None)
    start = 8 + length
    spans = {name: e["data_offsets"] for name, e in header.items()}
    return {
        name: hashlib.sha256(raw[start + a : start + b]).hexdigest()
        for name, (a, b) in spans.items()
    }


def test_tensor_sha256_equals_the_lock_file_span_sha256(tmp_path):
    from safetensors import safe_open

    torch.manual_seed(0)
    tensors = {
        "w.weight": torch.randn(4, 8).to(torch.float8_e4m3fn),
        "w.scale": torch.ones(1, 1).to(torch.float8_e8m0fnu),
        "norm.weight": torch.randn(8, dtype=torch.bfloat16),
        "gate.tid2eid": torch.arange(6, dtype=torch.int64).reshape(3, 2),
        "attn_sink": torch.randn(4, dtype=torch.float32),
        "scalar": torch.tensor(1.5),
    }
    path = tmp_path / "model.safetensors"
    save_file(tensors, str(path))
    expected = _span_sha256(path)
    with safe_open(str(path), framework="pt") as source:
        observed = {key: original_tensor_sha256(source.get_tensor(key)) for key in source.keys()}
    assert observed == expected
