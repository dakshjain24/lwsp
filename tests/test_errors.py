"""Typed errors and the rounding-loss limit, through the real client and server."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import torch
from fastapi.testclient import TestClient

import lwsp
from lwsp.inference import MockEngine
from lwsp.server.app import create_app
from lwsp.server.state import ControlPlaneState
from lwsp.settings import resolve
from lwsp.store.store import DeltaStore
from tests.helpers import sdk_edit
from tests.test_fp8 import B, W, _model

TINY = torch.full((10, 14), 1e-7)
BIG = torch.full((10, 14), 50.0)


@pytest.fixture
def live(tmp_path: Path):
    store = DeltaStore(_model(tmp_path / "m"), tmp_path / "ckpts")
    state = ControlPlaneState(store=store, engine=MockEngine(str(tmp_path / "m")), work_dir=tmp_path / "work")
    state.engine.start()
    with TestClient(create_app(state), raise_server_exceptions=False) as http:
        yield state, lwsp.Client(http_client=http, api_key="")


@pytest.mark.parametrize("upload", [False, True])
def test_lost_edit_is_refused_and_changes_nothing(live, upload) -> None:
    state, client = live
    client._force_upload = upload
    sdk_edit(client, {B: BIG})
    files = sorted(state.store.ckpts_dir.iterdir())
    # One lost tensor refuses the whole edit
    with pytest.raises(lwsp.EditLostError, match="Nothing was saved.*pass max_loss=1 to save") as caught:
        sdk_edit(client, {B: TINY, W: BIG})
    assert set(caught.value.survival) == {B}
    assert caught.value.survival[B].lost == 1
    assert "bf16" not in str(caught.value)
    assert state.store.active_id == 1 and sorted(state.store.ckpts_dir.iterdir()) == files
    assert sdk_edit(client, {B: BIG * 0}).survival == {}  # a zero edit asks for nothing, so loses nothing


def test_tiny_steps_add_up_when_any_loss_is_accepted(live, capsys) -> None:
    state, client = live
    base = state.store.base_index.get_tensor(B).float()
    step = base * 0.001  # too small for bf16 alone, but eight of them are not
    for _ in range(8):
        sdk_edit(client, {B: step}, max_loss=1)
        if state.store.active_id == 1:
            assert torch.equal(state.engine.weights[B].float(), base)
            assert "none of your edit" in capsys.readouterr().err
    landed = (state.engine.weights[B].float() - base).norm() / base.norm()
    assert landed == pytest.approx(0.008, rel=0.15)


def test_limit_comes_from_the_call_then_the_server(live, capsys) -> None:
    state, client = live
    lost = {alpha: _loss(state, W, alpha) for alpha in (0.02, 0.03, 0.05, 0.08, 0.1, 0.2, 0.3)}
    alpha, loss = next((a, x) for a, x in lost.items() if 0.12 < x < 0.95)
    edit = {W: _spread() * alpha}

    sdk_edit(client, edit, from_ref="base", max_loss=1.0)
    assert "Warning" in (err := capsys.readouterr().err) and f"lost {loss:.0%}" in err and "noise" in err
    state.max_loss = loss - 0.02
    assert client.status().max_loss == state.max_loss
    with pytest.raises(lwsp.EditLostError, match="pass max_loss=") as caught:
        sdk_edit(client, edit, from_ref="base")
    assert "bf16" in str(caught.value)
    suggested = float(str(caught.value).split("max_loss=")[1].split()[0])
    sdk_edit(client, edit, from_ref="base", max_loss=suggested)  # the advice in the message works


def _spread() -> torch.Tensor:
    return torch.randn(10, 14, generator=torch.Generator().manual_seed(1))


def _loss(state, name, alpha) -> float:
    from lwsp.store.format import encode_patch_to_file

    path = encode_patch_to_file({name: _spread() * alpha}, state.work_dir / "probe.safetensors")
    rec = state.store.prepare_edit(patch_path=path, from_ref="base")
    (state.store.ckpts_dir / rec.file).unlink()
    return rec.survival[name].lost


def test_each_failure_has_its_own_error(live, monkeypatch) -> None:
    state, client = live
    for bad in ({"nope": BIG}, {B: BIG[:3]}, {B: BIG * float("nan")}):
        with pytest.raises(lwsp.InvalidEditError) as caught:
            sdk_edit(client, bad)
        assert isinstance(caught.value, ValueError) and isinstance(caught.value, lwsp.LWSPError)
    for call in (lambda: sdk_edit(client, {B: BIG}, from_ref="#9"), lambda: sdk_edit(client, {B: BIG}, max_loss=2)):
        with pytest.raises(lwsp.InvalidEditError):
            call()
    with pytest.raises(lwsp.LWSPError, match="Unknown checkpoint") as caught:
        client.serve("#9")
    assert type(caught.value) is lwsp.LWSPError and caught.value.status_code == 404

    state.set_frozen(True)
    with pytest.raises(lwsp.ModelFrozenError):
        client.serve("base", wait_if_frozen=False)
    assert client.edit({B: BIG}).id == 1  # saving doesn't touch the live model, so it doesn't wait
    state.set_frozen(False)

    push = state.engine.push_weights

    def fail_once(updates):
        monkeypatch.setattr(state.engine, "push_weights", push)
        raise RuntimeError("out of memory")

    monkeypatch.setattr(state.engine, "push_weights", fail_once)
    with pytest.raises(lwsp.EngineError, match="served before was restored: out of memory"):
        sdk_edit(client, {B: BIG})
    assert client.status().active_ckpt_id == 0

    def broken(*_args):
        raise RuntimeError("cannot trace")

    monkeypatch.setattr(state.engine, "companions", broken)
    with pytest.raises(lwsp.EngineError, match="cannot trace"):
        sdk_edit(client, {B: BIG})


def test_unreachable_server_is_an_engine_error(tmp_path: Path) -> None:
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    http = httpx.Client(transport=httpx.MockTransport(refuse), base_url="http://127.0.0.1:8000")
    client = lwsp.Client(http_client=http, api_key="")
    with pytest.raises(lwsp.EngineError, match="No answer"):
        client.status()
    with pytest.raises(lwsp.EngineError, match="No answer"):
        client.download_delta(tmp_path / "d.safetensors")


def test_module_level_edit_forwards_max_loss(live, monkeypatch) -> None:
    _, client = live
    monkeypatch.setattr("lwsp.client.Client", lambda: client)
    monkeypatch.setattr(client, "close", lambda: None)
    with pytest.raises(lwsp.EditLostError):
        lwsp.edit({B: TINY})
    rec = lwsp.edit({B: TINY}, max_loss=1.0)
    assert rec.id == 1


def test_limit_is_configurable_in_toml(tmp_path: Path) -> None:
    path = tmp_path / "lwsp.toml"
    path.write_text('[defaults]\nmodel = "m"\n[defaults.inference]\nmax_loss = 0.8\n')
    assert resolve(path, None, {}).inference.max_loss == 0.8
    assert resolve(path, None, {"max_loss": 0.2}).inference.max_loss == 0.2
    path.write_text('[defaults]\nmodel = "m"\n[defaults.inference]\nmax_loss = 1.5\n')
    with pytest.raises(ValueError, match="max_loss"):
        resolve(path, None, {})
