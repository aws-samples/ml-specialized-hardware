# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Offline Trackio metrics logging, out-of-tree.

Public torchtitan 0.3.0 ships only TensorBoard and WandB loggers. This adds a
``TrackioLogger`` and a ``NeuronMetricsProcessor`` that enables it behind a
``--metrics.enable-trackio`` flag, without editing torchtitan.

Trackio writes to a local SQLite database (``TRACKIO_DIR``, default
``~/.cache/huggingface/trackio``); with no ``TRACKIO_SPACE_ID`` / ``TRACKIO_SERVER_URL``
set, logging is purely local -- no upload, no Hugging Face credentials. View runs with
``trackio show --project <TRACKIO_PROJECT>``. Only the metrics rank logs (same rank the
stock loggers use).
"""

import os
from dataclasses import dataclass
from typing import Any

import torch

from torchtitan.components.metrics import (
    BaseLogger,
    LoggerContainer,
    MetricsProcessor,
    _get_metrics_rank,
)
from torchtitan.distributed import ParallelDims
from torchtitan.tools.logging import logger


class TrackioLogger(BaseLogger):
    """Logger implementation for Trackio (local/offline).

    Storage location is chosen at import time from ``TRACKIO_DIR`` (default
    ``~/.cache/huggingface/trackio``), deliberately not derived from ``dump_folder``:
    keeping every run in one SQLite database is what lets ``trackio show`` plot them
    against each other.
    """

    def __init__(
        self,
        config_dict: dict[str, Any] | None = None,
        tag: str | None = None,
    ) -> None:
        # Import here to avoid a heavy import at startup / on non-logging ranks.
        import trackio

        self.trackio = trackio
        self.tag = tag
        self._finished = False

        self.run = self.trackio.init(
            project=os.getenv("TRACKIO_PROJECT", "torchtitan"),
            name=os.getenv("TRACKIO_RUN_NAME", None),
            group=os.getenv("TRACKIO_RUN_GROUP", None),
            resume=os.getenv("TRACKIO_RESUME", "never"),
            config=config_dict,
        )
        logger.info("Trackio logging enabled")

    def log(self, metrics: dict[str, Any], step: int) -> None:
        trackio_metrics = {
            (k if self.tag is None else f"{self.tag}/{k}"): v
            for k, v in metrics.items()
        }
        self.trackio.log(trackio_metrics, step=step)

    def close(self) -> None:
        if not self._finished:
            self._finished = True
            self.run.finish()


class NeuronMetricsProcessor(MetricsProcessor):
    @dataclass(kw_only=True, slots=True)
    class Config(MetricsProcessor.Config):
        enable_trackio: bool = False
        """Log metrics to a local Trackio SQLite database (offline). See TrackioLogger."""

    def _build_metric_logger(
        self,
        *,
        config: "NeuronMetricsProcessor.Config",
        parallel_dims: ParallelDims,
        dump_folder: str,
        pp_schedule: str,
        ft_enable: bool = False,
        ft_replica_id: int = 0,
        config_dict: dict[str, Any] | None = None,
        tag: str | None = None,
    ) -> BaseLogger:
        # Let the stock method build TensorBoard/WandB (and apply its rank gate). It
        # returns a LoggerContainer when tb/wandb are on, or a bare BaseLogger when
        # neither is -- so it cannot be relied on to be a container.
        base = super()._build_metric_logger(
            config=config,
            parallel_dims=parallel_dims,
            dump_folder=dump_folder,
            pp_schedule=pp_schedule,
            ft_enable=ft_enable,
            ft_replica_id=ft_replica_id,
            config_dict=config_dict,
            tag=tag,
        )

        if not config.enable_trackio:
            return base

        # Apply the same metrics-rank gate the base uses for tb/wandb, so Trackio only
        # logs from the one rank (unless save_for_all_ranks).
        should_log = True
        if not config.save_for_all_ranks and torch.distributed.is_initialized():
            metrics_rank = _get_metrics_rank(
                parallel_dims=parallel_dims, pp_schedule=pp_schedule
            )
            should_log = torch.distributed.get_rank() == metrics_rank
        if not should_log:
            return base

        container = base if isinstance(base, LoggerContainer) else LoggerContainer()
        container.add_logger(TrackioLogger(config_dict=config_dict, tag=tag))
        return container
