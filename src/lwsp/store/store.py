"""The history of a model's versions: saving edits, choosing the live one, tags and cleanup."""

from __future__ import annotations

import json
import math
import os
import time
import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch

from lwsp.errors import EditLostError, InvalidEditError
from lwsp.store.apply import (
    merge_entries,
    native_group,
    real_weights,
    same_entry,
    to_dense,
    touched_names,
    validate_entries,
)
from lwsp.store.base_model import BaseModelIndex, verify_base_model
from lwsp.store.codecs import codec_for
from lwsp.store.export import export_to_dir, stream_model_tar, stream_tar
from lwsp.store.format import DeltaEntry, decode_patch_file, write_entries
from lwsp.store.imports import read_checkpoint
from lwsp.store.manifest import RELOCATE, resolve_ref, validate_tag_name
from lwsp.store.measure import edit_survival, tensor_stats
from lwsp.store.replay import apply_to_hf_model
from lwsp.types import DELTA_FORMAT_VERSION, CheckpointRecord, EditSurvival, TensorDiffStats


def _base_record() -> CheckpointRecord:
    return CheckpointRecord(id=0, ref="#0", timestamp=time.time(), note="base model", tags=["base"])


class DeltaStore:
    """Manages immutable `ckpts/000N.safetensors` delta checkpoints and tags."""

    def __init__(
        self,
        model_dir: str | Path,
        ckpts_dir: str | Path,
        model_id: str = "",
        *,
        cache_max_bytes: int | None = None,
    ):
        self.base_index = BaseModelIndex(model_dir, cache_max_bytes=cache_max_bytes)
        self._explicit_model_id = bool(model_id)
        self.model_id = model_id or str(self.base_index.model_dir.name)
        self.ckpts_dir = Path(ckpts_dir).resolve()
        self.ckpts_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.ckpts_dir / "index.json"

        self.checkpoints: dict[int, CheckpointRecord] = {}
        self.tags: dict[str, int] = {"base": 0}
        self.active_id: int = 0
        self._next_id: int = 1
        self._load_or_init_manifest()

    def _load_or_init_manifest(self) -> None:
        if self.manifest_path.exists():
            raw = json.loads(self.manifest_path.read_text())
            relocating = raw.get("model_dir") == RELOCATE
            manifest_model_id = raw.get("model_id")
            if not relocating:
                if raw.get("model_dir") != str(self.base_index.model_dir):
                    raise ValueError("Checkpoint manifest belongs to a different base model or snapshot directory")
                if self._explicit_model_id and manifest_model_id != self.model_id:
                    raise ValueError("Checkpoint manifest belongs to a different base model or snapshot directory")
            if not self._explicit_model_id and manifest_model_id:
                self.model_id = str(manifest_model_id)
            self.checkpoints = {
                int(k): CheckpointRecord.model_validate(v)
                for k, v in raw.get("checkpoints", {}).items()
            }
            self.tags = {k: int(v) for k, v in raw.get("tags", {"base": 0}).items()}
            self.active_id = int(raw.get("active_id", 0))
            if 0 not in self.checkpoints:
                self.checkpoints[0] = _base_record()
            self._next_id = max(int(raw.get("next_id", 0)), max(self.checkpoints.keys()) + 1)
            if relocating:
                # Verify every checkpoint's touched tensors match the new host's base model before binding model_dir.
                # When every non-base checkpoint carries verified base_sha256 fingerprints, allow relocating across
                # HF ID <-> local path for identical weights; otherwise fall back to strict model_id equality.
                n_file_ckpts = 0
                n_verified_ckpts = 0
                for rec in self.checkpoints.values():
                    for pname, stats in rec.touched_tensors.items():
                        if not self.base_index.has_param(pname) or self.base_index.shapes[pname] != stats.shape:
                            raise ValueError(
                                f"Resumed checkpoint {rec.ref} tensor {pname!r} (shape {stats.shape}) "
                                "is incompatible with the base model"
                            )
                    if rec.file:
                        n_file_ckpts += 1
                        if verify_base_model(self.base_index, self.ckpts_dir / rec.file, warn_if_unknown=True):
                            n_verified_ckpts += 1
                all_verified = n_file_ckpts > 0 and n_verified_ckpts == n_file_ckpts
                if self._explicit_model_id and manifest_model_id != self.model_id and not all_verified:
                    raise ValueError("Checkpoint manifest belongs to a different base model or snapshot directory")
                self._save_manifest()
        else:
            self.checkpoints[0] = _base_record()
            self._save_manifest()

    def _save_manifest(self) -> None:
        # Sync tag lists onto CheckpointRecord objects
        tag_lists: dict[int, list[str]] = {cid: [] for cid in self.checkpoints}
        for tname, cid in sorted(self.tags.items()):
            if cid in tag_lists:
                tag_lists[cid].append(tname)
        for cid, rec in self.checkpoints.items():
            rec.tags = tag_lists.get(cid, [])

        payload = {
            "format": DELTA_FORMAT_VERSION,
            "model_id": self.model_id,
            "model_dir": str(self.base_index.model_dir),
            "active_id": self.active_id,
            "next_id": self._next_id,
            "tags": self.tags,
            "checkpoints": {str(k): v.model_dump() for k, v in sorted(self.checkpoints.items())},
        }
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        os.replace(tmp, self.manifest_path)

    def resolve_ref(self, ref: str) -> int:
        return resolve_ref(ref, active_id=self.active_id, tags=self.tags, ids=self.checkpoints)

    def load_entries(self, ref: str | int) -> dict[str, DeltaEntry]:
        cid = ref if isinstance(ref, int) else self.resolve_ref(ref)
        if cid == 0:
            return {}
        return self.entries_for_record(self.checkpoints[cid])

    def entries_for_record(self, rec: CheckpointRecord) -> dict[str, DeltaEntry]:
        if not rec.file:
            return {}
        path = self.ckpts_dir / rec.file
        verify_base_model(self.base_index, path)
        return decode_patch_file(path)

    def edit(self, *, tag: str | None = None, **kwargs: Any) -> CheckpointRecord:
        """Save an edit as a new checkpoint. What is being served doesn't change."""
        rec = self.prepare_edit(tag=tag, **kwargs)
        self.commit(rec, tag=tag)
        return rec

    def import_checkpoint(
        self, source: str | Path, *, tag: str | None = "trained", **kwargs: Any
    ) -> CheckpointRecord:
        """Save a trained checkpoint as a new version. What is being served doesn't change."""
        rec = self.prepare_import(source, tag=tag, **kwargs)
        self.commit(rec, tag=tag)
        return rec

    def _step_survival(
        self,
        name: str,
        inc_entry: DeltaEntry,
        *,
        replaced: bool,
        parent_entries: dict[str, DeltaEntry],
        new_real: torch.Tensor,
    ) -> EditSurvival | None:
        if inc_entry.kind == "raw":
            return None
        parent_entry = parent_entries.get(name)
        if not replaced or parent_entry is None:
            return edit_survival(inc_entry, new_real, real_weights(self.base_index, parent_entries, name))
        if parent_entry.kind == "raw":
            return edit_survival(inc_entry, new_real, real_weights(self.base_index, {}, name))
        parent_real = real_weights(self.base_index, parent_entries, name)
        if inc_entry.kind == "low_rank" and parent_entry.kind == "low_rank":
            assert inc_entry.U is not None and inc_entry.V is not None
            assert parent_entry.U is not None and parent_entry.V is not None
            step_entry = DeltaEntry(
                kind="low_rank",
                U=torch.cat([inc_entry.U, -parent_entry.U], dim=1),
                V=torch.cat([inc_entry.V, parent_entry.V], dim=1),
            )
            return edit_survival(step_entry, new_real, parent_real)
        shape = self.base_index.parameters.edit_shape(name, inc_entry)
        step = to_dense(inc_entry, shape) - to_dense(parent_entry, shape)
        return edit_survival(DeltaEntry(kind="dense", tensor=step), new_real, parent_real)

    def _prepare_entries(
        self,
        *,
        incoming: dict[str, DeltaEntry],
        replace_set: set[str],
        reset_set: set[str],
        from_ref: str,
        tag: str | None,
        note: str,
        max_loss: float | None,
        survival_overrides: dict[str, EditSurvival] | None = None,
        extra_warnings: list[str] | None = None,
    ) -> CheckpointRecord:
        if tag is not None:
            validate_tag_name(tag)
        if not incoming and not reset_set:
            raise ValueError("Edit must specify at least one of add, replace, or reset")
        if unknown_replace := replace_set - set(incoming.keys()):
            raise ValueError(f"replace_keys missing from patch: {sorted(unknown_replace)}")
        if overlap := set(incoming.keys()) & reset_set:
            raise ValueError(f"Cannot both edit and reset the same tensor(s): {sorted(overlap)}")
        for name in reset_set:
            if not self.base_index.has_param(name):
                raise KeyError(f"Unknown parameter {name!r} in base model")

        parent_id = self.resolve_ref(from_ref)
        parent_entries = self.load_entries(parent_id)

        if incoming:
            validate_entries(self.base_index, incoming, parent_entries)

        new_entries: dict[str, DeltaEntry] = dict(parent_entries)
        for name in reset_set:
            new_entries.pop(name, None)
        for name, inc_entry in incoming.items():
            shape = self.base_index.parameters.edit_shape(name, inc_entry)
            if name in replace_set:
                if inc_entry.kind == "row_sparse" and inc_entry.rows is not None and inc_entry.rows.numel() == 0:
                    new_entries.pop(name, None)
                else:
                    new_entries[name] = inc_entry
            else:
                merged = merge_entries(new_entries.get(name), inc_entry, shape)
                if merged.kind == "row_sparse" and merged.rows is not None and merged.rows.numel() == 0:
                    new_entries.pop(name, None)
                else:
                    new_entries[name] = merged

        validate_entries(self.base_index, new_entries)
        new_id = max(self._next_id, max(self.checkpoints.keys()) + 1)
        fname = f".pending-{uuid.uuid4().hex}.safetensors" if new_entries else None
        touched_stats, survival = self._measure(
            new_entries, parent_entries, incoming, replace_set, self.checkpoints[parent_id].touched_tensors
        )
        survival |= survival_overrides or {}
        if max_loss is not None:
            self._require_survival(survival, max_loss, truncated=bool(survival_overrides))

        rec = CheckpointRecord(
            id=new_id,
            ref=f"#{new_id}",
            parent=f"#{parent_id}",
            timestamp=time.time(),
            note=note,
            file=fname,
            touched_tensors=touched_stats,
            survival=survival,
            warnings=list(extra_warnings or ()),
        )
        if fname is not None:
            write_entries(
                new_entries,
                self.ckpts_dir / fname,
                metadata={
                    "format": DELTA_FORMAT_VERSION,
                    "base_model": self.model_id,
                    "base_revision": self.base_index.revision,
                    "base_sha256": json.dumps(
                        {name: self.base_index.tensor_sha256(name) for name in touched_names(self.base_index, new_entries)}
                    ),
                    "ckpt_id": str(new_id),
                    "parent": f"#{parent_id}",
                },
            )

        return rec

    def _measure(
        self,
        entries: dict[str, DeltaEntry],
        parent_entries: dict[str, DeltaEntry],
        incoming: dict[str, DeltaEntry],
        replaced: set[str],
        parent_stats: dict[str, TensorDiffStats],
    ) -> tuple[dict[str, TensorDiffStats], dict[str, EditSurvival]]:
        """How each tensor differs from the base model, and how much of this edit is left after rounding."""
        index = self.base_index
        stats: dict[str, TensorDiffStats] = {}
        survival: dict[str, EditSurvival] = {}
        for name, entry in entries.items():
            members = index.parameters[name].names
            if name in parent_stats and all(
                member not in incoming and (member in entries) == (member in parent_entries)
                for member in members
            ):
                stats[name] = parent_stats[name]
                continue
            base = index.get_tensor(name)
            caps = codec_for(index, name).capabilities
            if entry.kind == "raw" and not caps.decodable:
                stats[name] = tensor_stats(name, "raw", base, entry.tensor.to(base.dtype), base)  # type: ignore[union-attr]
                continue
            new, old = real_weights(index, entries, name), real_weights(index, {}, name)
            stats[name] = tensor_stats(
                name,
                entry.kind,
                base,
                new,
                old,
                old_norm=index.tensor_norm(name, old),
                only_rows=entry.rows if caps.row_local else None,
            )
            if name in incoming:
                kept = self._step_survival(
                    name, incoming[name], replaced=name in replaced, parent_entries=parent_entries, new_real=new
                )
                if kept is not None:
                    survival[name] = kept
        return stats, survival

    def prepare_edit(
        self,
        *,
        patch_path: str | Path | None = None,
        replace_keys: Iterable[str] = (),
        reset: Iterable[str] = (),
        from_ref: str = "current",
        tag: str | None = None,
        note: str = "",
        max_loss: float | None = None,
    ) -> CheckpointRecord:
        """Compose add/replace/reset updates onto `from_ref` and stage immutable `#N`, without serving it."""
        incoming: dict[str, DeltaEntry] = {}
        if patch_path is not None:
            verify_base_model(self.base_index, patch_path, warn_if_unknown=True)
            incoming = decode_patch_file(patch_path)
        return self._prepare_entries(
            incoming=incoming,
            replace_set=set(replace_keys),
            reset_set=set(reset),
            from_ref=from_ref,
            tag=tag,
            note=note,
            max_loss=max_loss,
        )

    def prepare_import(
        self,
        source: str | Path,
        *,
        tag: str | None = "trained",
        scale: float = 1.0,
        rank: int | None = None,
        atol: float = 0.0,
        max_loss: float = 1.0,
        note: str = "",
    ) -> CheckpointRecord:
        """Import a PEFT LoRA, full HF checkpoint, or standalone delta file as a checkpoint on `#0` (`base`)."""
        if not 0 <= max_loss <= 1:
            raise InvalidEditError(f"max_loss must be between 0 and 1, got {max_loss!r}")
        found = read_checkpoint(self.base_index, source, model_id=self.model_id, scale=scale, rank=rank, atol=atol)
        return self._prepare_entries(
            incoming=found.entries,
            replace_set=set(),
            reset_set=set(),
            from_ref="base",
            tag=tag,
            note=note or found.note,
            max_loss=max_loss,
            survival_overrides=found.survival,
            extra_warnings=found.warnings,
        )

    def _require_survival(
        self, survival: dict[str, EditSurvival], max_loss: float, *, truncated: bool = False
    ) -> None:
        lost = {name: s for name, s in survival.items() if s.lost > max_loss}
        if not lost:
            return
        worst = sorted(lost, key=lambda name: lost[name].kept)
        detail = "; ".join(
            f"{name} lost {lost[name].lost:.0%} (noise {lost[name].rounding_error:.0%} of the edit)" for name in worst[:5]
        )
        if len(worst) > 5:
            detail += f"; and {len(worst) - 5} more"
        fixes = ["raise or drop rank" if truncated else "make the edit larger or more focused"]
        cause = "Rank truncation and rounding" if truncated else "Rounding"
        if any(not codec_for(self.base_index, name).capabilities.row_local for name in lost):
            fixes.append("use a bf16 model")
        accept = math.ceil(lost[worst[0]].lost * 100) / 100
        fixes.append(f"pass max_loss={accept:g} to save it anyway, for example to serve it as a LoRA, which isn't rounded like this")
        raise EditLostError(
            f"{cause} to the model's format would remove too much of this edit (limit {max_loss:.0%}): {detail}. "
            f"Nothing was saved. You can {', or '.join(fixes)}.",
            lost,
            max_loss,
        )

    def set_live(self, ref: str | int) -> tuple[CheckpointRecord, list[tuple[str, torch.Tensor]]]:
        """Make `ref` the live version, and return the tensors that change in the engine."""
        rec, updates = self.prepare_live(ref)
        self.commit_live(rec)
        return rec, updates

    def prepare_live(self, ref: str | int) -> tuple[CheckpointRecord, list[tuple[str, torch.Tensor]]]:
        target_id = ref if isinstance(ref, int) else self.resolve_ref(ref)
        target_entries = self.load_entries(target_id)
        push_list = self._compute_transition_tensors(self.load_entries(self.active_id), target_entries)
        return self.checkpoints[target_id], push_list

    def commit_live(self, rec: CheckpointRecord) -> None:
        previous, self.active_id = self.active_id, rec.id
        try:
            self._save_manifest()
        except Exception:
            self.active_id = previous
            raise

    def commit(self, rec: CheckpointRecord, *, tag: str | None = None) -> None:
        """Add a prepared checkpoint to the history."""
        if tag is not None:
            tag = validate_tag_name(tag)
        if rec.id in self.checkpoints:
            raise ValueError(f"Checkpoint #{rec.id} already exists")
        prev_tags, prev_next_id = dict(self.tags), self._next_id
        final_name: str | None = None
        if rec.file is not None:
            final_name = f"{rec.id:04d}.safetensors"
            os.replace(self.ckpts_dir / rec.file, self.ckpts_dir / final_name)
            rec.file = final_name
        self.checkpoints[rec.id] = rec
        if tag is not None:
            self.tags[tag] = rec.id
        self._next_id = max(self._next_id, rec.id + 1)
        try:
            self._save_manifest()
        except Exception:
            self.tags, self._next_id = prev_tags, prev_next_id
            self.checkpoints.pop(rec.id, None)
            if final_name is not None:
                (self.ckpts_dir / final_name).unlink(missing_ok=True)
            raise

    def discard(self, rec: CheckpointRecord) -> None:
        """Delete the file of a prepared checkpoint that was never committed."""
        if rec.id not in self.checkpoints and rec.file:
            (self.ckpts_dir / rec.file).unlink(missing_ok=True)

    def active_weights(self, names: list[str] | None = None) -> list[tuple[str, torch.Tensor]]:
        """Restore every attempted tensor, including ones absent from the old delta."""
        return self.weights_at(self.checkpoints[self.active_id], names)

    def weights_at(self, rec: CheckpointRecord, names: list[str] | None = None) -> list[tuple[str, torch.Tensor]]:
        """Native tensors of `rec`, which may be a prepared checkpoint that is not committed yet."""
        entries = self.entries_for_record(rec)
        wanted = touched_names(self.base_index, entries) if names is None else names
        weights: dict[str, torch.Tensor] = {}
        for name in wanted:
            if name not in weights:
                weights.update(native_group(self.base_index, entries, name))
        return [(name, weights[name]) for name in wanted]

    def _compute_transition_tensors(
        self,
        old_entries: dict[str, DeltaEntry],
        new_entries: dict[str, DeltaEntry],
    ) -> list[tuple[str, torch.Tensor]]:
        """Compute minimal `(name, native_tensor)` updates to move GPU from old -> new."""
        all_names = sorted(set(old_entries.keys()) | set(new_entries.keys()))
        pairs: dict[str, torch.Tensor] = {}
        push: dict[str, torch.Tensor] = {}
        for name in all_names:
            old_e = old_entries.get(name)
            new_e = new_entries.get(name)
            if old_e is not None and new_e is not None and same_entry(old_e, new_e):
                continue
            if name in pairs or name in push:
                continue
            group = native_group(self.base_index, new_entries, name)
            (pairs if len(group) > 1 else push).update(group)
        return list(pairs.items()) + list(push.items())

    def prune(self, *, keep_refs: list[str] | None = None) -> list[int]:
        """Delete untagged checkpoints that are not live, to reclaim disk space.

        Always preserves `#0` (`base`), the live version, all tagged checkpoints,
        and any refs listed in `keep_refs`. Returns the sorted list of pruned IDs.
        """
        keep_ids: set[int] = {0, self.active_id, *self.tags.values()}
        for ref in keep_refs or []:
            keep_ids.add(self.resolve_ref(ref))

        pruned_ids = sorted(cid for cid in self.checkpoints if cid not in keep_ids)
        if not pruned_ids:
            return []

        removed_records = {cid: self.checkpoints.pop(cid) for cid in pruned_ids}
        try:
            self._save_manifest()
        except Exception:
            self.checkpoints.update(removed_records)
            raise

        for rec in removed_records.values():
            if rec.file:
                (self.ckpts_dir / rec.file).unlink(missing_ok=True)
        return pruned_ids

    def tag(self, name: str, ref: str = "current") -> CheckpointRecord:
        name = validate_tag_name(name)
        cid = self.resolve_ref(ref)
        self.tags[name] = cid
        self._save_manifest()
        return self.checkpoints[cid]

    def diff(self, a: str = "current", b: str = "base") -> dict[str, TensorDiffStats]:
        """Return per-tensor diff statistics between checkpoint `a` and checkpoint `b`."""
        aid = self.resolve_ref(a)
        bid = self.resolve_ref(b)
        if bid == 0:
            return dict(self.checkpoints[aid].touched_tensors)
        entries_a = self.load_entries(aid)
        entries_b = self.load_entries(bid)
        out: dict[str, TensorDiffStats] = {}
        for name in sorted(entries_a.keys() | entries_b.keys()):
            stats = tensor_stats(
                name,
                entries_a[name].kind if name in entries_a else "dense",
                self.base_index.get_tensor(name),
                real_weights(self.base_index, entries_a, name),
                real_weights(self.base_index, entries_b, name),
            )
            if stats.n_changed_params:
                out[name] = stats
        return out

    def export_checkpoint(self, out_dir: str | Path, *, ref: str = "current", standalone: bool = False) -> Path:
        """Write a version as a normal Hugging Face model. Unedited shards are links unless `standalone`."""
        cid = self.resolve_ref(ref)
        entries = self.load_entries(cid)
        return export_to_dir(
            self.base_index, entries, out_dir, label=f"#{cid}", standalone=standalone, protected=self.ckpts_dir
        )

    def iter_export_tar_chunks(self, *, ref: str = "current", chunk_bytes: int = 1 << 20) -> Iterator[bytes]:
        """Stream a version as a `.tar` of a standalone Hugging Face model."""
        cid = self.resolve_ref(ref)
        return stream_model_tar(self.base_index, self.load_entries(cid), label=f"#{cid}", chunk_bytes=chunk_bytes)

    def iter_repo_tar_gz_chunks(self, *, extra_files: dict[str, Path] | None = None) -> Iterator[bytes]:
        """Stream every saved version, plus `extra_files` by their name in the archive, as a `.tar.gz`."""
        # Read the list first, so versions saved while this streams don't leave it half-updated.
        files: list[tuple[str, Path | bytes]] = [("ckpts/index.json", self.manifest_path.read_bytes())]
        files += [(f"ckpts/{rec.file}", self.ckpts_dir / rec.file) for rec in self.checkpoints.values() if rec.file]
        files += sorted((extra_files or {}).items())
        present = ((name, c) for name, c in files if isinstance(c, bytes) or c.is_file())
        return stream_tar(present, mode="w|gz", chunk_bytes=1 << 18)

    def apply_to_hf_model(self, model: torch.nn.Module, ref: str | int = "current") -> list[str]:
        """Apply a version to a model that is already loaded in PyTorch."""
        return apply_to_hf_model(model, self.base_index, self.load_entries(ref))
