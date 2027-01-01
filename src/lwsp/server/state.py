"""What the control plane is doing right now: what it serves, who may change it, and whether the engine is awake."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from lwsp.errors import EditLostError, EngineError, InvalidEditError, ModelFrozenError
from lwsp.inference.base import InferenceEngine, WeightsNotSentError
from lwsp.inference.deployment import Deployment
from lwsp.inference.transaction import DeploymentJournal, DeploymentPhase
from lwsp.server.events import EventLog, tail
from lwsp.server.gpu_guard import GPUGuard
from lwsp.store.lora import lora_between, write_adapter
from lwsp.store.store import DeltaStore
from lwsp.types import DEFAULT_MAX_LOSS, CheckpointRecord, ServerStatus, Serving


class WeightSyncError(EngineError):
    """Raised when a weight push or recovery failed and the engine requires restart."""


class ControlPlaneState:
    def __init__(
        self,
        *,
        store: DeltaStore,
        engine: InferenceEngine,
        work_dir: str | Path = "/work",
        public_base_url: str = "http://127.0.0.1:8000",
        gpu_guard: GPUGuard | None = None,
        max_loss: float = DEFAULT_MAX_LOSS,
    ):
        self.max_loss = max_loss
        self.store = store
        self.engine = engine
        self.deployment = Deployment(store, engine)
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.human_probes_path = self.work_dir / "human_probes.jsonl"
        self.public_base_url = public_base_url.rstrip("/")
        self.gpu_guard = gpu_guard or GPUGuard()
        self.deployment_journal = DeploymentJournal(self.work_dir / ".lwsp" / "deployment.json")

        self._updating = False
        self._sync_failed = self.deployment_journal.unresolved()
        self._op_lock = asyncio.Lock()
        self._save_lock = asyncio.Lock()  # one save at a time; taken after _op_lock when both are needed
        self.loras: dict[int, str] = {}  # checkpoint ID -> name the engine knows it by
        self._readers = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._unfrozen = asyncio.Event()
        self._unfrozen.set()
        self._freeze_lock = asyncio.Lock()
        self._frozen_event = asyncio.Event()
        self.frozen: bool = False
        self.freeze_reason: str = ""
        self.awake_vram_mb: float = 0.0
        self.asleep_vram_mb: float = 0.0
        self.awake_vram_by_gpu: dict[int, float] = {}
        self.asleep_vram_by_gpu: dict[int, float] = {}
        self.sleep_count: int = 0
        self.wake_count: int = 0
        self.total_sleep_s: float = 0.0
        self.total_wake_s: float = 0.0

        self.events = EventLog()
        self.emit = self.events.emit

    def record_awake_vram(self) -> None:
        g = self.gpu_guard.snapshot()
        if g.available and g.used_mb > 0:
            self.awake_vram_mb = g.used_mb
            if g.devices:
                self.awake_vram_by_gpu = {d.index: d.used_mb for d in g.devices if d.used_mb > 0}

    async def wait_if_frozen(self, *, caller: str, is_human: bool = False, wait: bool = True) -> None:
        if is_human or not self._frozen_event.is_set():
            return
        if not wait:
            raise ModelFrozenError(f"Model is frozen ({self.freeze_reason}); '{caller}' rejected.")
        self.emit(
            "freeze_wait",
            f"Agent call '{caller}' paused while model is FROZEN ({self.freeze_reason})",
            {"caller": caller},
        )
        await self._unfrozen.wait()
        self.emit("freeze_resume", f"Agent call '{caller}' resumed after Unfreeze", {"caller": caller})

    @asynccontextmanager
    async def inference_snapshot(self) -> AsyncIterator[int]:
        """Admit concurrent readers while excluding mutations through response completion."""
        async with self._op_lock:
            await self.ensure_awake()
            self._readers += 1
            self._idle.clear()
        try:
            yield self.store.active_id
        finally:
            # Writers may hold _op_lock waiting for us. Release synchronously.
            self._readers -= 1
            if not self._readers:
                self._idle.set()

    async def _wait_idle_or_frozen(self, *, is_human: bool) -> None:
        if is_human:
            await self._idle.wait()
            return
        while not self._idle.is_set() and not self._frozen_event.is_set():
            t_idle = asyncio.create_task(self._idle.wait())
            t_frozen = asyncio.create_task(self._frozen_event.wait())
            try:
                _, pending = await asyncio.wait(
                    {t_idle, t_frozen},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
            except BaseException:
                t_idle.cancel()
                t_frozen.cancel()
                await asyncio.gather(t_idle, t_frozen, return_exceptions=True)
                raise

    @asynccontextmanager
    async def _mutation(self, caller: str, is_human: bool, wait: bool) -> AsyncIterator[None]:
        while True:
            await self.wait_if_frozen(caller=caller, is_human=is_human, wait=wait)
            async with self._op_lock:
                if not self._frozen_event.is_set() or is_human:
                    await self._wait_idle_or_frozen(is_human=is_human)
                # Freeze may have arrived while we were queued or waiting for
                # readers to drain. Always drop _op_lock before waiting for unfreeze.
                if self._frozen_event.is_set() and not is_human:
                    continue
                if not self._idle.is_set():
                    continue
                yield
                return

    async def request_freeze(self, frozen: bool, reason: str) -> None:
        async with self._freeze_lock:
            if not frozen or self.frozen:
                self.set_frozen(frozen, reason)
                return
            # Stop new agent writers and wake any writer waiting for readers.
            # Publish the freeze only after an admitted update has committed.
            self.freeze_reason = reason
            self._unfrozen.clear()
            self._frozen_event.set()
            try:
                async with self._op_lock:
                    if self._sync_failed:
                        raise WeightSyncError("Weight recovery failed. Restart before freezing.")
                    self.set_frozen(True, reason)
            finally:
                if not self.frozen:
                    self.freeze_reason = ""
                    self._frozen_event.clear()
                    self._unfrozen.set()

    def set_frozen(self, frozen: bool, reason: str = "human testing") -> None:
        if frozen == self.frozen:
            return
        self.frozen = frozen
        if frozen:
            self.freeze_reason = reason
            self._unfrozen.clear()
            self._frozen_event.set()
            self.emit("freeze", f"Model FROZEN at #{self.store.active_id} ({reason})", {"frozen": True, "ckpt": self.store.active_id})
        else:
            self.freeze_reason = ""
            self._frozen_event.clear()
            self._unfrozen.set()
            self.emit("unfreeze", f"Model UNFROZEN at #{self.store.active_id} — LWSP resumed", {"frozen": False, "ckpt": self.store.active_id})

    @property
    def total_sleep_wake_s(self) -> float:
        return round(self.total_sleep_s + self.total_wake_s, 3)

    def _sleep_wake_telemetry(self, *, transitioned: bool) -> dict[str, Any]:
        return {
            "transitioned": transitioned,
            "sleep_count": self.sleep_count,
            "wake_count": self.wake_count,
            "total_sleep_s": round(self.total_sleep_s, 3),
            "total_wake_s": round(self.total_wake_s, 3),
            "total_sleep_wake_s": self.total_sleep_wake_s,
        }

    def _allowed_vram_pids(self) -> set[int]:
        roots = {os.getpid()}
        if self.engine.pid is not None:
            roots.add(self.engine.pid)
        pids = set(roots)
        try:
            import psutil

            for root_pid in roots:
                try:
                    for child in psutil.Process(root_pid).children(recursive=True):
                        pids.add(child.pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except Exception:
            pass
        return pids

    async def _ensure_awake_detail(self, *, force: bool = False) -> tuple[float, bool]:
        """Auto-wake the inference engine if asleep, returning `(wake_s, transitioned)`."""
        if self._sync_failed:
            raise WeightSyncError("Weight recovery failed. Restart the server before serving inference.")
        if not self.engine.is_asleep:
            return 0.0, False
        if not force and self.awake_vram_mb > 0:
            # Estimate VRAM the engine needs to reclaim upon waking (awake footprint minus sleeping floor)
            req_mb = max(0.0, (self.awake_vram_mb - self.asleep_vram_mb) * 0.85)
            req_by_gpu = (
                {
                    idx: max(0.0, (used - self.asleep_vram_by_gpu.get(idx, 0.0)) * 0.85)
                    for idx, used in self.awake_vram_by_gpu.items()
                }
                if self.awake_vram_by_gpu
                else None
            )
            self.gpu_guard.check_clear_for_wake(
                required_free_mb=req_mb,
                allowed_pids=self._allowed_vram_pids(),
                required_free_by_gpu=req_by_gpu,
            )
        dt = await asyncio.to_thread(self._wake_engine)
        self.wake_count += 1
        self.total_wake_s += dt
        self.record_awake_vram()
        self.emit(
            "wake",
            f"Inference engine woke in {dt:.2f}s (wake #{self.wake_count}, total sleep/wake {self.total_sleep_wake_s:.1f}s)",
            {
                "wake_s": dt,
                "wake_count": self.wake_count,
                "total_wake_s": round(self.total_wake_s, 3),
                "total_sleep_wake_s": self.total_sleep_wake_s,
            },
        )
        return dt, True

    async def ensure_awake(self, *, force: bool = False) -> float:
        """Auto-wake the inference engine if asleep, guarded by NVML pre-flight check."""
        dt, _ = await self._ensure_awake_detail(force=force)
        return dt

    @property
    def serving(self) -> Serving:
        return Serving(live=f"#{self.store.active_id}", loras=[f"#{cid}" for cid in self.loras])

    async def _save(self, prepare: Callable[[], CheckpointRecord], *, tag: str | None) -> CheckpointRecord:
        """Add a checkpoint to the history. The engine isn't touched, so running requests don't matter."""
        async with self._save_lock:
            preparation = asyncio.create_task(asyncio.to_thread(prepare))
            # A thread cannot be cancelled. Keep the lock and input file alive
            # until preparation finishes, even on repeated cancellation.
            try:
                rec = await asyncio.shield(preparation)
            except asyncio.CancelledError:
                while not preparation.done():
                    try:
                        await asyncio.shield(preparation)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                if not preparation.cancelled() and preparation.exception() is None:
                    self.store.discard(preparation.result())
                raise
            except EditLostError as exc:
                self.emit("warning", f"Refused an edit: {exc}", {"tensors": sorted(exc.survival)})
                raise
            try:
                self.store.commit(rec, tag=tag)
            finally:
                self.store.discard(rec)
        self.emit(
            "checkpoint",
            f"Saved {rec.ref}" + (f" [tag={tag}]" if tag else "") + (f": {rec.note}" if rec.note else ""),
            {"ckpt_id": rec.id, "parent": rec.parent, "tag": tag, "note": rec.note},
        )
        for msg in rec.warnings:
            self.emit("warning", f"#{rec.id}: {msg}", {"ckpt_id": rec.id})
        if rec.rounding_warning:
            self.emit(
                "warning",
                f"#{rec.id}: {rec.rounding_warning}",
                {"ckpt_id": rec.id, "tensors": {name: x.model_dump() for name, x in rec.mostly_lost.items()}},
            )
        return rec

    async def edit(self, *, max_loss: float | None = None, tag: str | None = None, **kwargs: Any) -> CheckpointRecord:
        """Save an edit. `serve` is what puts it in front of requests."""
        limit = self.max_loss if max_loss is None else max_loss
        return await self._save(lambda: self.store.prepare_edit(tag=tag, max_loss=limit, **kwargs), tag=tag)

    async def import_checkpoint(self, *, source: str, tag: str | None = "trained", **kwargs: Any) -> CheckpointRecord:
        return await self._save(lambda: self.store.prepare_import(source, tag=tag, **kwargs), tag=tag)

    async def serve(
        self,
        *,
        live: str,
        loras: Sequence[str] = (),
        is_human: bool = False,
        wait_if_frozen: bool = True,
    ) -> tuple[Serving, dict[str, Any]]:
        """Serve exactly this: one version in the live weights, and others as LoRAs next to it."""
        async with self._mutation("serve", is_human, wait_if_frozen), self._save_lock:
            await self.ensure_awake()
            rec, updates, wanted = await asyncio.to_thread(self._prepare_serve, live, list(loras))
            push_info = await self._switch(rec, updates, wanted)
            now = self.serving
            beside = f" with {', '.join(now.loras)} as LoRA" if now.loras else ""
            self.emit(
                "serve",
                f"{'Human' if is_human else 'Agent'} is serving {now.live}{beside} "
                f"({len(updates)} tensor(s) pushed in {push_info.get('total_s', 0):.3f}s)",
                {**now.model_dump(), "ckpt_id": rec.id, "push_s": push_info.get("total_s")},
            )
            return now, push_info

    def _lora_dir(self, name: str) -> Path:
        return self.work_dir / ".lwsp" / "loras" / name

    def _check_ram_for_sleep(self) -> None:
        """Refuse to sleep if the model won't fit in RAM. The system would kill the engine halfway through."""
        try:
            import psutil
        except ImportError:
            return
        in_use = int(self.awake_vram_mb * 1024**2)
        weights = self.store.base_index.served_bytes()
        need = min(weights, in_use) if in_use else weights
        if psutil.virtual_memory().available < max(need, in_use) * 1.5:
            self.store.base_index.clear_cache()
        free = psutil.virtual_memory().available
        if free < need + 512 * 1024**2:
            raise EngineError(
                f"Not enough memory to sleep, so the model is still running. Sleeping moves the weights "
                f"({need / 1e9:.1f} GB) from the GPU to RAM, and only {free / 1e9:.1f} GB of RAM is free. "
                "Free some RAM, or use a machine with more."
            )

    def _sleep_engine(self) -> float:
        """Sleep the engine. LoRAs are unloaded first, because an engine may not keep them while it sleeps."""
        try:
            for name in self.loras.values():
                self.engine.unload_lora(name)
            return self.engine.sleep()
        except Exception as exc:
            if not self.loras:
                raise
            self._sync_failed = True  # some may be gone, so don't answer for them
            raise EngineError(f"The engine could not go to sleep: {exc}") from exc

    def _wake_engine(self) -> float:
        dt = self.engine.wake()
        try:
            for name in self.loras.values():
                self.engine.load_lora(name, self._lora_dir(name))
        except Exception as exc:
            self._sync_failed = True
            raise WeightSyncError(f"The LoRAs could not be loaded after waking. Restart the server. {exc}") from exc
        return dt

    def _prepare_serve(self, live: str, loras: list[str]) -> tuple[CheckpointRecord, list, dict[int, str]]:
        """Everything that can fail because of the request, done before the engine is touched."""
        rec, updates = self.store.prepare_live(live)
        slots, rank = self.engine.lora_slots, self.engine.lora_rank
        if loras and not slots:
            raise InvalidEditError("This session can't serve LoRAs. Launch it with --lora-slots 1 or more")
        if len(loras) > slots:
            raise InvalidEditError(f"{len(loras)} LoRAs were asked for, and this session has {slots} slot(s). Launch with more --lora-slots")
        wanted: dict[int, str] = {}
        base_entries = self.store.load_entries(rec.id) if loras else {}
        for ref in loras:
            cid = self.store.resolve_ref(ref)
            if cid == rec.id or cid in wanted:
                raise InvalidEditError(f"{ref} (#{cid}) is listed twice. Each version can be served once")
            # Engines cache prompts by LoRA name, so a name always means the same weights.
            name = wanted[cid] = f"lwsp-{cid}-on-{rec.id}"
            if self.loras.get(cid) == name:
                continue
            try:
                factors = lora_between(self.store.base_index, base_entries, self.store.load_entries(cid), max_rank=rank)
            except InvalidEditError as exc:
                raise InvalidEditError(f"{ref} can't be served as a LoRA on {live}: {exc}. What is being served didn't change.") from exc
            if not factors:
                raise InvalidEditError(f"{ref} has the same weights as {live}, so there is nothing to serve next to it")
            write_adapter(factors, self.store.base_index, self._lora_dir(name))
        return rec, updates, wanted

    async def _switch(self, rec: CheckpointRecord, updates: list, wanted: dict[int, str]) -> dict[str, Any]:
        """Move the engine from what it serves now to `rec` plus the `wanted` LoRAs, or back if that fails."""
        previous, before = self.store.checkpoints[self.store.active_id], dict(self.loras)
        attached = set(before.values())
        pushed = False
        tx = None
        self._updating = True
        try:
            # Before anything is sent, so an error here leaves the live model as it was
            original = [k for k, _ in updates]
            extra = await asyncio.to_thread(self.engine.companions, original, self.store.base_index)
            if extra:
                updates = updates + await asyncio.to_thread(self.store.weights_at, rec, extra)
            plan = await asyncio.to_thread(
                self.deployment.plan_updates, rec.touched_tensors, original, extra
            )
            plan.require_live_swap()
            runtime = await asyncio.to_thread(self.deployment.runtime_weights, updates)
            tx = self.deployment_journal.begin(previous.ref, rec.ref)
            self.deployment_journal.mark(tx, DeploymentPhase.APPLYING)

            async def attach(names: set[str]) -> None:
                """Leave exactly these LoRAs loaded."""
                for name in sorted(attached - names):
                    await asyncio.to_thread(self.engine.unload_lora, name)
                    attached.discard(name)
                for name in sorted(names - attached):
                    await asyncio.to_thread(self.engine.load_lora, name, self._lora_dir(name))
                    attached.add(name)

            try:
                # LoRAs that stay were built for these live weights; the rest go before the weights change.
                await attach(attached & set(wanted.values()))
                pushed = bool(updates)
                info = await asyncio.to_thread(self.engine.push_weights, runtime)
                await attach(set(wanted.values()))
                self.store.commit_live(rec)
                self.loras = wanted
                try:
                    self.deployment_journal.resolve(tx, DeploymentPhase.COMMITTED)
                except OSError:
                    pass
            except Exception as exc:
                unsent = isinstance(exc, WeightsNotSentError)
                try:
                    await attach(attached & set(before.values()))
                    if pushed and not unsent:
                        old = await asyncio.to_thread(self.store.weights_at, previous, [k for k, _ in updates])
                        restored = await asyncio.to_thread(self.deployment.runtime_weights, old)
                        await asyncio.to_thread(self.engine.push_weights, restored)
                    await attach(set(before.values()))
                except Exception as recovery_error:
                    self._sync_failed = True
                    if tx is not None:
                        try:
                            self.deployment_journal.mark(tx, DeploymentPhase.FAILED)
                        except OSError:
                            pass
                    raise WeightSyncError(
                        "Weight recovery failed. Restart the server before serving inference. "
                        f"Update error: {exc}. Recovery error: {recovery_error}"
                    ) from recovery_error
                if tx is not None:
                    try:
                        self.deployment_journal.resolve(tx, DeploymentPhase.ROLLED_BACK)
                    except OSError:
                        pass
                if unsent:
                    raise EngineError(f"The live model is unchanged: {exc}") from exc
                raise EngineError(
                    f"The engine could not make this change, so what it served before was restored: {exc}"
                ) from exc
            for old_dir in self._lora_dir("x").parent.glob("lwsp-*"):
                if old_dir.name not in wanted.values():
                    shutil.rmtree(old_dir, ignore_errors=True)
            return info
        except asyncio.CancelledError:
            # The worker thread may still be writing GPU memory.
            self._sync_failed = True
            if tx is not None:
                try:
                    self.deployment_journal.mark(tx, DeploymentPhase.FAILED)
                except OSError:
                    pass
            raise
        finally:
            self._updating = False

    def reconcile_deployment(self) -> bool:
        """Clear a stale journal after the caller restored the active weights into a fresh engine."""
        if not self.deployment_journal.unresolved():
            return False
        stale = None
        try:
            stale = self.deployment_journal.read()
        except (OSError, ValueError):
            pass
        self.deployment_journal.clear()
        self._sync_failed = False
        detail = {
            "transaction": stale.id if stale else None,
            "target": stale.target if stale else None,
            "phase": stale.phase.value if stale else "corrupt",
        }
        self.emit(
            "deployment_recovered",
            f"Recovered stale deployment transaction ({detail['phase']}) by replaying #{self.store.active_id}",
            detail,
        )
        return True

    async def sleep_engine_with_telemetry(
        self, *, is_human: bool = False, wait_if_frozen: bool = True
    ) -> tuple[float, dict[str, Any]]:
        async with self._mutation("sleep", is_human, wait_if_frozen):
            if self._sync_failed:
                raise WeightSyncError("Weight recovery failed. Restart the server before sleeping.")
            if self.engine.is_asleep:
                return 0.0, self._sleep_wake_telemetry(transitioned=False)
            self.record_awake_vram()
            self._check_ram_for_sleep()
            dt = await asyncio.to_thread(self._sleep_engine)
            self.sleep_count += 1
            self.total_sleep_s += dt
            g_sl = self.gpu_guard.snapshot()
            if g_sl.available:
                self.asleep_vram_mb = g_sl.used_mb
                if g_sl.devices:
                    self.asleep_vram_by_gpu = {d.index: d.used_mb for d in g_sl.devices}
            self.emit(
                "sleep",
                f"Inference engine slept in {dt:.2f}s (sleep #{self.sleep_count}, total sleep/wake {self.total_sleep_wake_s:.1f}s; GPU yielded for PyTorch)",
                {
                    "sleep_s": dt,
                    "sleep_count": self.sleep_count,
                    "total_sleep_s": round(self.total_sleep_s, 3),
                    "total_sleep_wake_s": self.total_sleep_wake_s,
                },
            )
            return dt, self._sleep_wake_telemetry(transitioned=True)

    async def sleep_engine(self, *, is_human: bool = False, wait_if_frozen: bool = True) -> float:
        dt, _ = await self.sleep_engine_with_telemetry(is_human=is_human, wait_if_frozen=wait_if_frozen)
        return dt

    async def wake_engine_with_telemetry(self, *, force: bool = False) -> tuple[float, dict[str, Any]]:
        async with self._op_lock:
            dt, transitioned = await self._ensure_awake_detail(force=force)
            return dt, self._sleep_wake_telemetry(transitioned=transitioned)

    async def wake_engine(self, *, force: bool = False) -> float:
        dt, _ = await self.wake_engine_with_telemetry(force=force)
        return dt

    def tag(self, name: str, ref: str = "current") -> CheckpointRecord:
        rec = self.store.tag(name, ref)
        self.emit("tag", f"Tagged #{rec.id} as '{name}'", {"tag": name, "ckpt_id": rec.id})
        return rec

    async def prune_checkpoints(
        self,
        *,
        keep_refs: list[str] | None = None,
        is_human: bool = False,
        wait_if_frozen: bool = True,
    ) -> list[int]:
        async with self._mutation("prune", is_human, wait_if_frozen), self._save_lock:
            keep = [*(keep_refs or ()), *self.serving.loras]
            pruned = await asyncio.to_thread(self.store.prune, keep_refs=keep)
            if pruned:
                self.emit(
                    "prune",
                    f"Pruned {len(pruned)} untagged checkpoint(s): {', '.join(f'#{i}' for i in pruned)}",
                    {"pruned_ids": pruned},
                )
            return pruned

    def tail_logs(self, *, source: str = "all", lines: int = 100) -> dict[str, Any]:
        """Return recent Control Plane logs, engine logs, and/or structured SSE events."""
        n = max(1, min(int(lines), 5000))
        sources: dict[str, Any] = {}
        if source in ("all", "control"):
            ctrl_candidates = (self.work_dir / "control_plane.log", Path("/tmp/lwsp_control_plane.log"))
            ctrl_path = next((p for p in ctrl_candidates if p.is_file()), None)
            sources["control"] = tail(ctrl_path, n)
        if source in ("all", "engine"):
            eng_raw = getattr(self.engine, "log_path", None)
            eng_path = Path(eng_raw) if eng_raw else None
            sources["engine"] = tail(eng_path, n)
        if source in ("all", "events"):
            sources["events"] = self.events.recent(n)
        return {"engine": self.engine.name, "sources": sources}

    def log_human_probe(self, cid: int, *, messages: list[dict[str, Any]], reply: str) -> None:
        entry = {
            "ts": round(time.time(), 3),
            "ckpt_id": cid,
            "ref": f"#{cid}",
            "tags": self.store.checkpoints[cid].tags,
            "model": self.store.model_id,
            "messages": messages,
            "reply": reply,
        }
        with open(self.human_probes_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        preview = (messages[-1].get("content", "") if messages else "")[:80]
        self.emit(
            "human_probe",
            f"Human probed #{cid}: {preview!r}",
            {"ckpt_id": cid, "probes_file": str(self.human_probes_path)},
        )

    def status(self, base_url_override: str | None = None) -> ServerStatus:
        base = (base_url_override or self.public_base_url).rstrip("/")
        active = self.store.checkpoints[self.store.active_id]
        if self._sync_failed:
            engine_state: Any = "error"
        elif self._updating:
            engine_state = "updating"
        elif self.engine.is_asleep:
            engine_state = "asleep"
        elif self.engine.health():
            engine_state = "awake"
        else:
            engine_state = "error"
        return ServerStatus(
            model_id=self.store.model_id,
            model_path=str(self.store.base_index.model_dir),
            engine=self.engine.name,
            engine_state=engine_state,
            frozen=self.frozen,
            freeze_reason=self.freeze_reason,
            active_ckpt_id=self.store.active_id,
            active_ref=active.ref,
            serving=self.serving,
            lora_slots=self.engine.lora_slots,
            lora_rank=self.engine.lora_rank if self.engine.lora_slots else 0,
            tags=dict(self.store.tags),
            total_checkpoints=len(self.store.checkpoints),
            openai_base_url=f"{base}/v1",
            control_url=f"{base}/control",
            chat_url=f"{base}/chat",
            gpu=self.gpu_guard.snapshot(),
            touched_tensors=dict(active.touched_tensors),
            sleep_count=self.sleep_count,
            wake_count=self.wake_count,
            total_sleep_s=round(self.total_sleep_s, 3),
            total_wake_s=round(self.total_wake_s, 3),
            total_sleep_wake_s=self.total_sleep_wake_s,
            max_loss=self.max_loss,
            context_length=self.engine.context_limit,
        )
