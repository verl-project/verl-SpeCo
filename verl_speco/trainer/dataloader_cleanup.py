# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import logging

logger = logging.getLogger(__name__)


def shutdown_dataloaders(trainer):
    """Release live StatefulDataLoader iterators before Ray tears down workers."""
    holders = [(trainer, "train_dataloader_it")]
    for loader_name in ("train_dataloader", "val_dataloader"):
        loader = getattr(trainer, loader_name, None)
        if loader is not None:
            holders.append((loader, "_iterator"))

    shutdown_count = 0
    seen: set[int] = set()
    for owner, attribute in holders:
        iterator = getattr(owner, attribute, None)
        if iterator is None or id(iterator) in seen:
            continue
        seen.add(id(iterator))
        shutdown_workers = getattr(iterator, "_shutdown_workers", None)
        if callable(shutdown_workers):
            shutdown_workers()
            shutdown_count += 1

    # Drop all references after shutdown so a later destructor cannot race
    # Ray teardown or attempt to close the same multiprocessing iterator.
    for owner, attribute in holders:
        if hasattr(owner, attribute):
            setattr(owner, attribute, None)

    if shutdown_count:
        logger.info(
            "SPECO shut down %s DataLoader iterator(s) before Ray teardown",
            shutdown_count,
        )
    return shutdown_count
