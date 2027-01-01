from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import torch

import lwsp
from lwsp.errors import EngineError
from lwsp.inference.base import WeightsNotSentError
from lwsp.inference.mock import MockEngine
from lwsp.inference.transaction import DeploymentJournal, DeploymentPhase
from lwsp.server.state import ControlPlaneState, WeightSyncError
from lwsp.store.format import encode_patch_to_file
from lwsp.store.store import DeltaStore
from tests.helpers import make_model


def _edited(tmp_path: Path) -> tuple[DeltaStore, Path]:
    model = tmp_path / "m"
    make_model(model)
    store = DeltaStore(model, tmp_path / "work" / ".lwsp" / "ckpts")
    store.edit(
        patch_path=encode_patch_to_file(
            {"lm_head.weight": lwsp.rows([2], torch.ones(1, 16) * 0.5)}, tmp_path / "p.safetensors"
        )
    )
    return store, model


def test_journal_persists_phases_until_resolved(tmp_path: Path) -> None:
    journal = DeploymentJournal(tmp_path / "deployment.json")
    assert not journal.unresolved() and journal.read() is None
    tx = journal.begin("#0", "#1")
    assert journal.read() == tx and tx.phase is DeploymentPhase.PREPARED
    journal.mark(tx, DeploymentPhase.APPLYING)
    assert journal.read().phase is DeploymentPhase.APPLYING
    journal.resolve(tx, DeploymentPhase.COMMITTED)
    assert not journal.unresolved()


def test_stale_journal_blocks_until_active_weights_are_replayed(tmp_path: Path) -> None:
    store, model = _edited(tmp_path)
    work = tmp_path / "work"
    state = ControlPlaneState(store=store, engine=MockEngine(str(model)), work_dir=work)
    tx = state.deployment_journal.begin("#0", "#1")
    state.deployment_journal.mark(tx, DeploymentPhase.APPLYING)

    restarted = ControlPlaneState(store=store, engine=MockEngine(str(model)), work_dir=work)
    assert restarted._sync_failed is True
    assert restarted.reconcile_deployment() is True
    assert restarted._sync_failed is False
    assert not restarted.deployment_journal.unresolved()


def test_successful_serve_resolves_the_journal(tmp_path: Path) -> None:
    store, model = _edited(tmp_path)
    state = ControlPlaneState(store=store, engine=MockEngine(str(model)), work_dir=tmp_path / "work")
    asyncio.run(state.serve(live="#1"))
    assert state.store.active_id == 1
    assert not state.deployment_journal.unresolved()
    assert not state._sync_failed


class _RejectPush(MockEngine):
    def push_weights(self, named_cpu_tensors, *, chunk_size: int = 4):
        raise WeightsNotSentError("staging failed")


def test_unsent_push_clears_journal_without_dirty_state(tmp_path: Path) -> None:
    store, model = _edited(tmp_path)
    state = ControlPlaneState(store=store, engine=_RejectPush(str(model)), work_dir=tmp_path / "work")
    with pytest.raises(EngineError, match="unchanged"):
        asyncio.run(state.serve(live="#1"))
    assert state.store.active_id == 0
    assert not state._sync_failed
    assert not state.deployment_journal.unresolved()


class _BrokenRollback(MockEngine):
    def __init__(self, model_path: str, **kwargs):
        super().__init__(model_path, **kwargs)
        self.calls = 0

    def push_weights(self, named_cpu_tensors, *, chunk_size: int = 4):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("update failed")
        raise RuntimeError("rollback failed")


def test_failed_recovery_leaves_a_failed_journal_for_restart(tmp_path: Path) -> None:
    store, model = _edited(tmp_path)
    work = tmp_path / "work"
    state = ControlPlaneState(store=store, engine=_BrokenRollback(str(model)), work_dir=work)
    with pytest.raises(WeightSyncError, match="Restart"):
        asyncio.run(state.serve(live="#1"))
    assert state._sync_failed
    assert state.store.active_id == 0
    assert state.deployment_journal.read().phase is DeploymentPhase.FAILED
    restarted = ControlPlaneState(store=store, engine=MockEngine(str(model)), work_dir=work)
    assert restarted._sync_failed
