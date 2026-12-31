# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Refresh derived tensors while preserving storage referenced by device graphs.

Callers must quiesce inference before invoking this helper. On failure they must
keep inference stopped because refresh may already have changed live weights.
"""

import torch


def _parameter_storage(module):
    return {
        name: (id(p), p.data_ptr(), p.shape, p.stride(), p.dtype, p.device)
        for name, p in module.named_parameters()
    }


class StreamingWeightUpdate:
    """Consume one bucket at a time while inference is externally paused.

    Unlike a staged transaction, any interrupted update poisons the live model.
    The caller must serialize all inference and updates, synchronize the device,
    and invalidate scheduler/cache metadata before committing. No rollback or
    distributed consensus is provided here. Loaders must return the *source*
    names they verified as loaded, after checking any fused/sharded mappings.
    """

    def __init__(
        self,
        module,
        revision,
        *,
        shapes,
        dtype,
        device,
        canonicalize,
        load_bucket,
        refresh,
        synchronize,
        invalidate_cache,
    ):
        if getattr(module, "_mla_update_active", False):
            raise RuntimeError("An MLA weight update is already active")
        if not getattr(module, "_mla_weights_valid", True):
            raise RuntimeError("MLA weights are invalid; reload the worker")
        current = getattr(module, "_mla_weight_revision", 0)
        if type(revision) is not int or revision <= current:
            raise ValueError("The new weight revision must increase monotonically")
        if not shapes or any(not isinstance(name, str) for name in shapes):
            raise ValueError("A complete nonempty source weight contract is required")
        for callback in (
            canonicalize,
            load_bucket,
            refresh,
            synchronize,
            invalidate_cache,
        ):
            if not callable(callback):
                raise ValueError("MLA streaming updates require callable callbacks")
        self.module, self.revision = module, revision
        self.shapes = {name: tuple(shape) for name, shape in shapes.items()}
        self.dtype, self.device = dtype, torch.device(device)
        self.canonicalize, self.load_bucket = canonicalize, load_bucket
        self.refresh, self.synchronize = refresh, synchronize
        self.invalidate_cache = invalidate_cache
        self.loaded = set()
        self.closed = False
        self.prepared = False
        self.weights_prepared = False
        self.storage = _parameter_storage(module)
        module._mla_weights_valid = False
        module._mla_update_active = True
        try:
            synchronize()
        except BaseException:
            self.abort()
            raise

    def _check_open(self):
        if self.closed:
            raise RuntimeError("Weight update is closed")

    @torch.no_grad()
    def add_bucket(self, weights):
        self._check_open()
        try:
            if self.weights_prepared:
                raise RuntimeError("Cannot load weights after prepare")
            # Retain only this bucket, never a full model or transfer tensors
            # across callbacks. Synchronization precedes transport buffer reuse.
            bucket = list(self.canonicalize(weights))
            names = set()
            for name, tensor in bucket:
                if name in names or name in self.loaded:
                    raise ValueError(f"Duplicate weight {name}")
                if name not in self.shapes:
                    raise ValueError(f"Unknown weight {name}")
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tuple(tensor.shape) != self.shapes[name]
                    or tensor.dtype != self.dtype
                    or tensor.device != self.device
                ):
                    raise ValueError(
                        f"Weight shape, dtype or device mismatch for {name}"
                    )
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"Nonfinite weight {name}")
                names.add(name)
            if not names:
                return
            try:
                loaded = self.load_bucket(iter(bucket))
            finally:
                # A loader can enqueue copies before failing or reporting a
                # partial load. Drain those copies before the bucket escapes.
                self.synchronize()
            if loaded is None or isinstance(loaded, (str, bytes)):
                raise RuntimeError("Loader must confirm loaded source weight names")
            if not names.issubset(set(loaded)):
                raise RuntimeError("Loader did not apply the complete bucket")
            self.loaded.update(names)
        except BaseException:
            self.abort()
            raise

    @torch.no_grad()
    def prepare_weights(self):
        self._check_open()
        if self.weights_prepared:
            return
        try:
            missing = self.shapes.keys() - self.loaded
            if missing:
                raise ValueError(f"Incomplete MLA update, missing {sorted(missing)}")
            if _parameter_storage(self.module) != self.storage:
                raise RuntimeError("MLA loader replaced captured Parameter storage")
            self.refresh()
            if _parameter_storage(self.module) != self.storage:
                raise RuntimeError("MLA refresh replaced captured Parameter storage")
            # Finish weight/derived writes before invalidating old generations.
            self.synchronize()
            self.weights_prepared = True
        except BaseException:
            self.abort()
            raise

    def prepare(self):
        self._check_open()
        if self.prepared:
            return
        try:
            self.prepare_weights()
            self.invalidate_cache()
            self.synchronize()
            self.prepared = True
        except BaseException:
            self.abort()
            raise

    def commit(self):
        self._check_open()
        try:
            self.prepare()
            self.module._mla_weight_revision = self.revision
            self.module._mla_weights_valid = True
            self.closed = True
            self.module._mla_update_active = False
            return self.revision
        except BaseException:
            self.abort()
            raise

    def abort(self):
        if self.closed:
            return
        self.closed = True
        self.module._mla_update_active = False
        self.module._mla_weights_valid = False


@torch.no_grad()
def refresh_with_stable_storage(module, refresh):
    snapshots = []
    for owner in module.modules():
        names = set(vars(owner)) | set(owner._parameters) | set(owner._buffers)
        for name in names:
            value = getattr(owner, name, None)
            if isinstance(value, torch.Tensor):
                snapshots.append((owner, name, value, value.detach()))
    refresh()
    prepared = []
    for owner, name, original, storage in snapshots:
        value = getattr(owner, name, None)
        if not isinstance(value, torch.Tensor):
            raise RuntimeError(f"Weight refresh removed tensor {name}")
        if (
            value.shape != storage.shape
            or value.dtype != storage.dtype
            or value.device != storage.device
        ):
            raise RuntimeError(f"Weight refresh changed tensor contract for {name}")
        if isinstance(original, torch.nn.Parameter) != isinstance(
            value, torch.nn.Parameter
        ):
            raise RuntimeError(
                f"Weight refresh changed parameter registration for {name}"
            )
        source = value.detach()
        if (
            source.untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()
            and (
                source.stride() != storage.stride()
                or source.storage_offset() != storage.storage_offset()
            )
        ):
            # A refresh may transpose/rebind a view of the same allocation.
            # Preserve its values before copying into overlapping old storage.
            source = source.clone()
        prepared.append((owner, name, original, storage, source))
    for owner, name, original, storage, value in prepared:
        if value.data_ptr() != storage.data_ptr():
            storage.copy_(value)
        # Restore both the Python object and its original allocation. This also
        # handles a refresh which rebound .data on an existing Parameter.
        if (
            original.data_ptr() != storage.data_ptr()
            or original.stride() != storage.stride()
            or original.storage_offset() != storage.storage_offset()
        ):
            original.data = storage
        if getattr(owner, name) is not original:
            setattr(owner, name, original)
