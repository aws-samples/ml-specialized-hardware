# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

# Point every Neuron compilation cache at the warm copies that ship with the container
# image one level above the code root, in <workshop>/ (/opt/workshop). Sourced (not run)
# by train/run_neuron.sh, 02_test_model.sh and train/scripts/build_neuron_cache.sh, so
# training, serving and the cache build all agree on the same paths.
#
# Each variable keeps a value that is already set, so the cache builder can stage the
# relocatable caches elsewhere. The caches the image ships (built and packaged by
# train/scripts/build_neuron_cache.sh):
#   neff-cache         compiled NEFF binaries (neuronx-cc output)
#   hlo-cache          lowered StableHLO, for eager ops and torch.compile graphs
#   nki-trace-cache    NKI kernel trace results (skips re-tracing/lowering kernels)
#   nki-compile-cache  NKI kernel BIR files, named by content hash
# Without the HLO and NKI caches a warm start still has to re-lower every graph and
# re-trace every NKI kernel just to compute the NEFF keys: ~125 s instead of ~50 s.

_NEURON_CACHE_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)"

export TORCH_NEURONX_NEFF_CACHE_DIR="${TORCH_NEURONX_NEFF_CACHE_DIR:-${_NEURON_CACHE_ROOT}/neff-cache}"
export TORCH_NEURONX_HLO_CACHE_DIR="${TORCH_NEURONX_HLO_CACHE_DIR:-${_NEURON_CACHE_ROOT}/hlo-cache}"
# The eager-op HLO cache is on by default; the torch.compile-graph one is opt-in.
export TORCH_NEURONX_HLO_COMPILE_CACHE="${TORCH_NEURONX_HLO_COMPILE_CACHE:-1}"
export NKI_TRACE_CACHE_URL="${NKI_TRACE_CACHE_URL:-${_NEURON_CACHE_ROOT}/nki-trace-cache}"
# Unlike the others, this path must be identical at build time and at run time: the
# absolute path of each BIR file is written into the HLO of every graph that calls an
# NKI kernel, and the NEFF cache key is a hash of that HLO. A different path means a
# NEFF cache miss (and a recompile) for those graphs.
export NKI_COMPILE_CACHE_URL="${NKI_COMPILE_CACHE_URL:-${_NEURON_CACHE_ROOT}/nki-compile-cache}"

unset _NEURON_CACHE_ROOT
