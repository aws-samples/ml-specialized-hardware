# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""On-device NRT profiling for AWS Trainium, kept out of core torchtitan.

``torchtitan.tools.profiler.Profiler`` is upstream/pristine. This subclass adds the
Neuron-only device-profile capability: extra ``Config`` fields plus a ``NeuronConfig``
wired into ``torch.profiler.profile`` via its ``experimental_config``. Select it from a
config_registry with ``profiler=NeuronProfiler.Config(...)``; the CLI flags
``--profiler.enable-neuron-device-profile`` etc. then exist.

The device profile writes NTFF artifacts under
``<dump_folder>/<neuron_profile_output_dir>/`` (per-op hardware_flops, DMA bytes, engine
busy time), viewed with ``neuron-explorer view -d <dir> ...``. The profiled iteration
runs ~300x slower than normal, so host-side timings inside the window are meaningless --
read the device ``total_time``.

``build_torch_profiler`` MIRRORS ``Profiler.build_torch_profiler`` (torchtitan 0.3.0):
``torch.profiler.profile`` takes ``experimental_config`` only at construction and the base
method exposes no hook, so the body is duplicated. Re-sync if the upstream method changes.
"""

import os
import time
from dataclasses import dataclass

import torch

from torchtitan.tools.logging import logger
from torchtitan.tools.profiler import PROFILE_FILE, PROFILE_ITER_DIR, Profiler


class NeuronProfiler(Profiler):
    @dataclass(kw_only=True, slots=True)
    class Config(Profiler.Config):
        enable_neuron_device_profile: bool = False
        """Capture an on-device NRT profile alongside the Kineto trace (Neuron only).

        Adds ``ProfilerActivity.NEURON`` + a ``NeuronConfig`` so the active iteration is
        traced on-device. Only meaningful together with ``enable_profiling``.
        """

        neuron_profile_output_dir: str = "profiling/neuron"
        """Where the NRT writes NTFF files, relative to the dump folder."""

        neuron_capture_cores: str | None = "0"
        """Comma-separated NeuronCore indices/ranges to capture, e.g. "0,1,2-5".

        One core keeps the NTFF small and readable and avoids the HBM OOM that
        capturing every core triggers. ``None`` captures all.
        """

        neuron_capture_rank: int | None = 0
        """Which global rank captures the device profile. ``None`` = every rank.

        ``neuron_capture_cores`` is per-process, so without this gate every rank would
        capture its own core and each pays ~2 GB of HBM for notification buffers. Under
        FSDP the ranks run the same graphs, so one rank is enough.
        """

    def build_neuron_config(self, *, base_folder: str):
        """Build the ``NeuronConfig`` for an on-device NRT profile.

        Imported lazily: ``torch_neuronx`` is not a dependency on other backends and this
        module is imported at startup.
        """
        from torch_neuronx.profiling import NeuronConfig, ProfileMode

        cfg = self._config
        out_dir = os.path.join(base_folder, cfg.neuron_profile_output_dir)
        os.makedirs(out_dir, exist_ok=True)

        # neff_cache_dir is not optional in practice: the runtime copies the NEFFs into
        # <out_dir>/neffs/ when the profile stops, and without them neuron-explorer fails
        # with "unable to get NEFFs by UID".
        neff_cache_dir = os.environ.get("TORCH_NEURONX_NEFF_CACHE_DIR") or "/tmp/neff_cache"
        os.makedirs(neff_cache_dir, exist_ok=True)

        logger.info(
            f"Neuron device profile active. NTFF -> {out_dir}, NEFFs <- {neff_cache_dir}. "
            f"View with: neuron-explorer view -d {out_dir} "
            f"--output-format summary-text --disable-ui"
        )

        return NeuronConfig(
            # RUNTIME is on by default and doubles artifact size; DEVICE carries
            # hardware_flops and engine busy time.
            modes=[ProfileMode.DEVICE],
            profile_output_dir=out_dir,
            capture_enabled_for_nc=cfg.neuron_capture_cores,
            neff_cache_dir=neff_cache_dir,
            # Collect per-NEFF metadata during the wait iterations so the profiled step
            # pays less of the collection cost.
            precache_node_info=True,
        )

    def build_torch_profiler(
        self,
        *,
        global_step: int,
        base_folder: str,
        leaf_folder: str,
    ):
        """Create, start, and return the torch profiler, or ``None`` if disabled.

        MIRRORS ``torchtitan.tools.profiler.Profiler.build_torch_profiler`` and adds the
        Neuron device-profile block. ``torch.profiler.profile`` takes
        ``experimental_config`` only at construction and the base method exposes no hook,
        so the body is duplicated. Re-sync if the upstream method changes.
        """
        cfg = self._config
        if not cfg.enable_profiling:
            return None

        trace_dir = os.path.join(base_folder, cfg.save_traces_folder)
        profile_freq, warmup, active = (
            cfg.profile_freq,
            cfg.profiler_warmup,
            cfg.profiler_active,
        )

        rank = torch.distributed.get_rank()
        post_processor = (
            cfg.trace_post_processor.build() if cfg.trace_post_processor else None
        )

        def trace_handler(prof):
            curr_trace_dir_name = PROFILE_ITER_DIR.format(step=prof.step_num)
            curr_trace_dir = os.path.join(trace_dir, curr_trace_dir_name, leaf_folder)
            if not os.path.exists(curr_trace_dir):
                os.makedirs(curr_trace_dir, exist_ok=True)

            logger.info(f"Dumping profiler traces at step {prof.step_num}")
            begin = time.monotonic()

            output_file = os.path.join(curr_trace_dir, PROFILE_FILE.format(rank=rank))
            prof.export_chrome_trace(output_file)

            if post_processor is not None:
                post_processor(output_file)

            logger.info(
                f"Finished dumping profiler traces in {time.monotonic() - begin:.2f} seconds"
            )

        logger.info(f"Profiling active. Traces will be saved at {trace_dir}")

        if not os.path.exists(trace_dir):
            os.makedirs(trace_dir, exist_ok=True)

        additional_params = {
            key: val
            for key, val in [
                ("repeat", cfg.profiler_repeat),
                ("skip_first", cfg.profiler_skip_first),
                ("skip_first_wait", cfg.profiler_skip_first_wait),
            ]
            if val is not None
        }

        wait = profile_freq - (active + warmup)
        assert (
            wait >= 0
        ), "profile_freq must be greater than or equal to warmup + active"
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        elif torch.xpu.is_available():
            activities.append(torch.profiler.ProfilerActivity.XPU)

        # --- Neuron device profile (the only change from the base method) ---
        experimental_config = None
        if cfg.enable_neuron_device_profile and cfg.neuron_capture_rank in (None, rank):
            activities.append(torch.profiler.ProfilerActivity.NEURON)
            experimental_config = self.build_neuron_config(base_folder=base_folder)
        elif cfg.enable_neuron_device_profile:
            logger.info(
                f"Neuron device profile skipped on rank {rank} "
                f"(profiler.neuron_capture_rank={cfg.neuron_capture_rank})."
            )

        torch_profiler = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                wait=wait, warmup=warmup, active=active, **additional_params
            ),
            on_trace_ready=trace_handler,
            record_shapes=True,
            experimental_config=experimental_config,
        )
        torch_profiler.__enter__()
        torch_profiler.step_num = global_step
        return torch_profiler
