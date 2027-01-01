from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from lwsp.store import codecs
from lwsp.store.apply import native_group, real_weights, touched_names, validate_entries
from lwsp.store.base_model import BaseModelIndex
from lwsp.store.format import DeltaEntry


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("kind", ["dense", "low_rank", "row_sparse", "raw"])
def test_native_codec_contract(tmp_path: Path, dtype, kind):
    base = torch.ones((4, 4), dtype=dtype)
    save_file({"w": base}, str(tmp_path / "model.safetensors"))
    index = BaseModelIndex(tmp_path)
    delta = torch.zeros((4, 4))
    delta[1] = 0.25
    entry = {
        "dense": DeltaEntry(kind="dense", tensor=delta),
        "low_rank": DeltaEntry(kind="low_rank", U=delta[:, :1], V=torch.ones(4, 1)),
        "row_sparse": DeltaEntry(kind="row_sparse", rows=torch.tensor([1]), row_delta=delta[1:2]),
        "raw": DeltaEntry(kind="raw", tensor=1 + delta),
    }[kind]
    entries = {"w": entry}
    validate_entries(index, entries)
    result = real_weights(index, entries, "w")
    assert result.dtype == dtype
    assert torch.equal(result, (1 + delta).to(dtype))
    assert torch.equal(index.get_tensor("w"), base)


def test_arbitrary_component_names(tmp_path: Path, monkeypatch):
    class OffsetCodec(codecs.FloatCodec):
        def materialize(self, entries, *, index, name):
            assert name == "matrix"
            group = super().materialize(entries, index=index, name=name)
            group["offset"] = index.get_tensor("offset")
            return group

        def decode(self, spec, tensors):
            return tensors["matrix"] + tensors["offset"]

    spec = codecs.ParameterSpec(
        "matrix",
        (2, 2),
        codecs.Encoding("offset", "offset", "float32"),
        (
            codecs.TensorSpec("matrix", (2, 2), torch.float32, "weight"),
            codecs.TensorSpec("offset", (2,), torch.float32, "offset"),
        ),
    )
    monkeypatch.setitem(codecs.CODECS, "offset", OffsetCodec)
    monkeypatch.setattr(codecs, "DISCOVERERS", (lambda index, name: spec,))
    save_file(
        {"matrix": torch.zeros(2, 2), "offset": torch.ones(2)}, str(tmp_path / "model.safetensors")
    )
    index = BaseModelIndex(tmp_path)
    entries = {"matrix": DeltaEntry(kind="dense", tensor=torch.ones(2, 2))}
    validate_entries(index, entries)
    assert index.parameters["offset"] is index.parameters["matrix"]
    assert index.parameters.logical_names() == {"matrix"}
    assert touched_names(index, entries) == ["matrix", "offset"]
    assert set(native_group(index, entries, "offset")) == set(spec.names)
    assert torch.equal(real_weights(index, entries, "matrix"), torch.full((2, 2), 2.0))
