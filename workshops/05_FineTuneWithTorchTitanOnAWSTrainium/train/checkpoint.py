# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpointing on AWS Trainium: route DCP's object collectives through gloo.

DCP coordinates its save/load plans with object-based collectives (gather_object /
scatter_object_list) that pickle to a byte tensor and run on the checkpoint process
group's device. On Trainium those byte tensors hit a size the SDMA engine rejects
outright ("invalid input block size 514 for data type 8" -> "NRT EXECUTION FAILED"
during allgather), and whether they do depends on the world size -- a config that
loads fine at 2 or 16 ranks fails at 4. Giving DCP an explicit **gloo** (CPU) group
keeps that coordination off the accelerator. Bulk tensor data does not travel through
this group -- the storage reader/writer moves it -- so it costs nothing.

Stock torchtitan 0.3.0 already creates such a group, but only for the async save
modes, and does not pass it to the synchronous ``dcp.save`` or to ``dcp.load`` at all.
This subclass (a) always creates the gloo group when distributed, and (b) passes it to
every DCP call. Selected via ``checkpoint=NeuronCheckpointManager.Config(...)`` in a
config_registry; nothing in torchtitan is modified.

The two methods mirror ``torchtitan.components.checkpointer.dcp.CheckpointManager``;
the only change is ``process_group=self.pg`` on the sync ``dcp.save`` and both
``dcp.load`` calls. Re-sync if the upstream methods change.
"""

from __future__ import annotations

import os
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import HuggingFaceStorageWriter
from torch.distributed.checkpoint._consolidate_hf_safetensors import (
    consolidate_safetensors_files_on_every_rank,
)
from torch.distributed.checkpoint.state_dict_saver import (
    AsyncCheckpointerType,
    AsyncSaveResponse,
)

from torchtitan.components.checkpointer import AsyncMode, CheckpointManager
from torchtitan.components.checkpointer.base import MODEL
from torchtitan.tools.utils import GarbageCollection


class NeuronCheckpointManager(CheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        pass

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Ensure a gloo coordination group exists even for synchronous checkpointing
        # (stock only makes one for async modes). Reuse the async one if present.
        if (
            getattr(self, "enable", False)
            and dist.is_initialized()
            and getattr(self, "pg", None) is None
        ):
            self.pg = dist.new_group(backend="gloo")

    def dcp_save(
        self,
        state_dict: dict[str, Any],
        checkpoint_id: str,
        async_mode: AsyncMode,
        enable_garbage_collection: bool = False,
        to_hf: bool = False,
    ) -> Future | AsyncSaveResponse | None:
        """Mirror of upstream dcp_save; adds process_group=self.pg to the sync save."""
        ret: Future | AsyncSaveResponse | None = None

        storage_writer: HuggingFaceStorageWriter | None = None
        fqn_to_index_mapping: dict[Any, int] | None = None

        if to_hf:
            assert self.sd_adapter is not None, "sd_adapter is required for to_hf=True"
            state_dict = self.sd_adapter.to_hf(state_dict)
            fqn_to_index_mapping = self.sd_adapter.fqn_to_index_mapping

            save_path = (
                os.path.join(checkpoint_id, "sharded")
                if fqn_to_index_mapping
                else checkpoint_id
            )
            storage_writer = HuggingFaceStorageWriter(
                path=save_path,
                save_distributed=True,
                fqn_to_index_mapping=fqn_to_index_mapping,
                enable_consolidation=not fqn_to_index_mapping,
            )

        checkpoint_save_id = None if to_hf else checkpoint_id

        if async_mode == AsyncMode.ASYNC:
            ret = dcp.async_save(
                state_dict,
                storage_writer=storage_writer,
                checkpoint_id=checkpoint_save_id,
                process_group=self.pg,
            )
        elif async_mode == AsyncMode.ASYNC_WITH_PINNED_MEM:
            ret = dcp.async_save(
                state_dict,
                storage_writer=storage_writer,
                checkpoint_id=checkpoint_save_id,
                process_group=self.pg,
                async_checkpointer_type=AsyncCheckpointerType.PROCESS,
                async_stager=self.stager,
            )
        else:
            ret = dcp.save(
                state_dict,
                storage_writer=storage_writer,
                checkpoint_id=checkpoint_save_id,
                process_group=self.pg,  # <-- added for Neuron
            )

        if to_hf and fqn_to_index_mapping:
            consolidate_safetensors_files_on_every_rank(
                input_dir=os.path.join(checkpoint_id, "sharded"),
                output_dir=checkpoint_id,
                fqn_to_index_mapping=fqn_to_index_mapping,
                num_threads=5,
            )

        if enable_garbage_collection:
            GarbageCollection.collect("GC collection invoked by checkpointer.")

        return ret

    def dcp_load(
        self,
        state_dict: dict[str, Any],
        checkpoint_id: str,
        from_hf: bool,
        from_quantized: bool,
    ) -> None:
        """Mirror of upstream dcp_load; adds process_group=self.pg to both loads."""
        if from_hf:
            assert self.sd_adapter is not None, (
                "trying to load checkpoint in HF safetensors format, "
                "but sd_adapter is not provided."
            )

            hf_state_dict = self.sd_adapter.to_hf(state_dict)
            hf_storage_reader = self.sd_adapter.get_hf_storage_reader(
                checkpoint_id, from_quantized
            )

            dcp.load(
                hf_state_dict,
                storage_reader=hf_storage_reader,
                process_group=self.pg,  # <-- added for Neuron
            )

            state_dict = self.sd_adapter.from_hf(hf_state_dict)
            self.states[MODEL].load_state_dict(state_dict)
        else:
            dcp.load(
                state_dict,
                checkpoint_id=checkpoint_id,
                process_group=self.pg,  # <-- added for Neuron
            )

            if MODEL in self.states:
                self.states[MODEL].load_state_dict(state_dict)
