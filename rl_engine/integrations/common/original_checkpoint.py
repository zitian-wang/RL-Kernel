# SPDX-License-Identifier: Apache-2.0
"""Read tensors of the original DSV4 checkpoint wherever they are stored.

The checkpoint is one safetensors file, a directory holding one, or a directory of
HF-indexed shards (``model.safetensors.index.json``), as the full release ships.
Each tensor is read from the shard the index names; shards open lazily, once.
"""

import json
from pathlib import Path


class OriginalCheckpoint:
    def __init__(self, checkpoint):
        path = Path(checkpoint)
        self._root, self._weight_map, self._single = path, None, None
        if path.is_file():
            self._single = path
        elif (path / "model.safetensors.index.json").exists():
            self._weight_map = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        else:
            files = list(path.glob("*.safetensors"))
            if len(files) != 1:
                raise ValueError(
                    f"{path}: original checkpoint needs one safetensors file or model.safetensors.index.json"
                )
            self._single = files[0]
        self._open = {}

    def _handle(self, key):
        from safetensors import safe_open

        path = self._single if self._weight_map is None else self._root / self._weight_map[key]
        if path not in self._open:
            self._open[path] = safe_open(str(path), framework="pt", device="cpu")
        return self._open[path]

    def get_tensor(self, key):
        return self._handle(key).get_tensor(key)

    def get_slice(self, key):
        return self._handle(key).get_slice(key)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._open.clear()
        return False
