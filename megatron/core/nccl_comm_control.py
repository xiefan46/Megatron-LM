# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""NCCL communicator pause/resume control for colocated training/inference.

Exposes :func:`suspend_all_comms` / :func:`resume_all_comms` which release the
GPU memory held by all model-parallel NCCL communicators created by
:mod:`megatron.core.parallel_state`. Designed to be called by RL frameworks
(e.g. verl, slime) at the boundary between rollout and training phases in
colocated setups, where idle communicators would otherwise occupy several
hundred MB to several GB of GPU memory per rank.

Implementation uses the native ``ncclCommSuspend`` / ``ncclCommResume`` APIs
introduced in NCCL 2.29.7 (March 2026). Older NCCL versions are detected at
runtime and the public API gracefully no-ops with a warning.

Scope (v1):
    * Covers all named groups created via ``parallel_state.initialize_model_parallel``
      (TP, PP, DP, CP, EP, embedding, dist-optimizer, hybrid combinations, etc.).
    * Does NOT cover ``torch.distributed`` hidden P2P communicators created
      lazily for unbatched ``send``/``recv`` (e.g. PP activation transfer).
      Tracking those requires hooking into PyTorch's ``ProcessGroupNCCL``
      internals and is out of scope for v1.
    * Does NOT cover NVSHMEM / DeepEP communication buffers — those are not
      NCCL-managed and need a separate release mechanism.

Synchronization requirements:
    * All ranks of every participating communicator must call
      :func:`suspend_all_comms` / :func:`resume_all_comms` in lockstep.
      ``ncclCommSuspend`` performs a bootstrap barrier internally with no
      timeout — a single straggler will hang every other rank indefinitely.
    * No NCCL collective may be issued on a suspended communicator. Doing so
      will segfault. The caller is responsible for sequencing.

Typical usage from an RL framework:

.. code-block:: python

    from megatron.core import nccl_comm_control as ncc

    # Before rollout (training comms idle):
    ncc.suspend_all_comms()
    # ...rollout runs...
    # Before training resumes:
    ncc.resume_all_comms()
"""

import ctypes
import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "CommStat",
    "SuspendResult",
    "ResumeResult",
    "is_native_suspend_supported",
    "suspend_all_comms",
    "resume_all_comms",
]

# ---------------------------------------------------------------------------
# NCCL constants and ctypes signatures
# ---------------------------------------------------------------------------

# Flag to ncclCommSuspend that selects "release dynamic GPU memory" semantics.
# Other flags may be added by NCCL in future versions; we always pass this one.
_NCCL_SUSPEND_MEM = 0x01
_NCCL_SUCCESS = 0

# Lazily-loaded handle to libnccl.so.2; None means we tried and failed.
_nccl_lib: Optional[ctypes.CDLL] = None
# Tri-state: None = not yet probed, True/False = probe outcome cached.
_native_supported: Optional[bool] = None


def _load_nccl_lib() -> Optional[ctypes.CDLL]:
    """Load libnccl.so.2 and bind suspend/resume signatures, or return None.

    Caches the result so repeated calls are cheap. A False cache value is
    returned as None to keep callers branchless.
    """
    global _nccl_lib, _native_supported

    if _native_supported is False:
        return None
    if _nccl_lib is not None:
        return _nccl_lib

    try:
        lib = ctypes.CDLL("libnccl.so.2")
    except OSError as exc:
        logger.warning("Failed to load libnccl.so.2: %s. Suspend/resume disabled.", exc)
        _native_supported = False
        return None

    # NCCL 2.29.7+ exposes both symbols. Older NCCL has neither.
    if not (hasattr(lib, "ncclCommSuspend") and hasattr(lib, "ncclCommResume")):
        logger.warning(
            "ncclCommSuspend/ncclCommResume not found in libnccl.so.2. "
            "Native NCCL pause/resume requires NCCL >= 2.29.7."
        )
        _native_supported = False
        return None

    # ncclResult_t ncclCommSuspend(ncclComm_t comm, uint32_t flags);
    lib.ncclCommSuspend.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.ncclCommSuspend.restype = ctypes.c_int

    # ncclResult_t ncclCommResume(ncclComm_t comm);
    lib.ncclCommResume.argtypes = [ctypes.c_void_p]
    lib.ncclCommResume.restype = ctypes.c_int

    _nccl_lib = lib
    _native_supported = True
    return lib


def is_native_suspend_supported() -> bool:
    """Return True iff the loaded NCCL library exposes ncclCommSuspend/Resume.

    Runtime check, safe to call before any communicator is created. Cached on
    first call.
    """
    return _load_nccl_lib() is not None


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass
class CommStat:
    """Per-communicator outcome of a single suspend or resume call."""

    name: str
    handle: int
    success: bool
    latency_ms: float
    delta_mb: float


@dataclass
class SuspendResult:
    """Aggregate outcome of :func:`suspend_all_comms`.

    Attributes:
        success: True iff at least one communicator was successfully suspended.
        total_freed_mb: Net GPU memory delta (driver-level) across all suspends.
        total_latency_ms: Wall-clock time spent inside this call.
        comms: Per-communicator stats, in suspend order.
        skipped_reason: Populated when ``success`` is False and the call was a
            no-op (e.g. unsupported NCCL, no warm comms, already suspended).
    """

    success: bool
    total_freed_mb: float
    total_latency_ms: float
    comms: List[CommStat] = field(default_factory=list)
    skipped_reason: Optional[str] = None


@dataclass
class ResumeResult:
    """Aggregate outcome of :func:`resume_all_comms`. Mirrors :class:`SuspendResult`."""

    success: bool
    total_reclaimed_mb: float
    total_latency_ms: float
    comms: List[CommStat] = field(default_factory=list)
    skipped_reason: Optional[str] = None


# ---------------------------------------------------------------------------
# Module state
# ---------------------------------------------------------------------------

# Handles captured at suspend time, replayed by resume. ncclCommResume must
# be called on the same comm pointer that was suspended, so we record what we
# actually managed to suspend rather than re-scanning at resume time.
_suspended_handles: List[Tuple[str, int]] = []


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _gpu_used_mb() -> float:
    """Driver-level used GPU memory (MB).

    Uses ``cudaMemGetInfo`` which reports allocator-independent driver memory,
    so it captures NCCL's ``cudaMalloc`` / ``cuMemCreate`` allocations even
    though they sit outside PyTorch's caching allocator.
    """
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return (total - free) / (1024 ** 2)


def _is_process_group(obj) -> bool:
    """True if ``obj`` looks like a torch.distributed.ProcessGroup."""
    if obj is None:
        return False
    # Cheap structural check; avoids importing ProcessGroup since the import
    # surface has shifted across PyTorch versions.
    return hasattr(obj, "_get_backend") or hasattr(obj, "rank") and hasattr(obj, "size")


def _extract_nccl_handle(pg) -> Optional[int]:
    """Return the underlying ``ncclComm_t`` handle (as int) for ``pg``, or None.

    Returns None when:
      * ``pg`` is not a CUDA-backed ProcessGroup (e.g. Gloo).
      * The backend doesn't expose ``_comm_ptr`` (older PyTorch).
      * NCCL hasn't been lazily initialized for this group yet (handle == 0).
    """
    try:
        backend = pg._get_backend(torch.device("cuda"))
    except Exception:
        return None
    if not hasattr(backend, "_comm_ptr"):
        return None
    try:
        ptr = backend._comm_ptr()
    except Exception:
        return None
    if ptr == 0:
        return None
    return int(ptr)


def _collect_named_comms() -> List[Tuple[str, int]]:
    """Walk parallel_state's named globals and collect all warm NCCL comms.

    We treat every module-level attribute matching ``_*_GROUP[S]`` as a
    candidate, accommodating singletons (most groups), lists
    (``_HIERARCHICAL_CONTEXT_PARALLEL_GROUPS``), and dicts
    (``_HYBRID_DP_CP_GROUPS``). Gloo groups are excluded by name. PyTorch
    deduplicates ProcessGroups that share the same rank set under the hood, so
    we additionally dedupe by ``ncclComm_t`` handle to avoid issuing
    ``ncclCommSuspend`` twice on the same pointer (which would error).

    Returns a list of ``(display_name, handle)`` pairs in iteration order.
    """
    from megatron.core import parallel_state as ps

    if not ps.model_parallel_is_initialized():
        return []

    handles: List[Tuple[str, int]] = []
    seen_ptrs: set = set()

    for attr_name in sorted(dir(ps)):
        if not attr_name.startswith("_"):
            continue
        if "GROUP" not in attr_name:
            continue
        if "GLOO" in attr_name:
            # CPU-backed groups never hold NCCL comms.
            continue

        attr = getattr(ps, attr_name, None)
        if attr is None:
            continue

        # Normalize singleton / list / dict containers to a flat (label, pg) list.
        if isinstance(attr, dict):
            items = [(f"{attr_name.lstrip('_')}[{k}]", v) for k, v in attr.items()]
        elif isinstance(attr, (list, tuple)):
            items = [(f"{attr_name.lstrip('_')}[{i}]", v) for i, v in enumerate(attr)]
        else:
            items = [(attr_name.lstrip("_"), attr)]

        for label, pg in items:
            if not _is_process_group(pg):
                continue
            ptr = _extract_nccl_handle(pg)
            if ptr is None or ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            handles.append((label, ptr))

    return handles


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def suspend_all_comms() -> SuspendResult:
    """Suspend every warm NCCL communicator owned by parallel_state on this rank.

    Releases the GPU channel buffers (~480 MB per comm on H100 NVLink) without
    destroying the communicators. The communicator state survives, allowing
    :func:`resume_all_comms` to restore it in place without a full
    re-bootstrap.

    Idempotent: a second call without an intervening resume returns
    ``success=False, skipped_reason="already_suspended"``.

    Collective: every rank of every named group must call this in lockstep.
    Failure to do so will hang the participating ranks.
    """
    global _suspended_handles

    lib = _load_nccl_lib()
    if lib is None:
        return SuspendResult(
            success=False,
            total_freed_mb=0.0,
            total_latency_ms=0.0,
            skipped_reason="native_suspend_unsupported",
        )

    if _suspended_handles:
        return SuspendResult(
            success=False,
            total_freed_mb=0.0,
            total_latency_ms=0.0,
            skipped_reason="already_suspended",
        )

    handles = _collect_named_comms()
    if not handles:
        return SuspendResult(
            success=False,
            total_freed_mb=0.0,
            total_latency_ms=0.0,
            skipped_reason="no_warm_comms",
        )

    mem_before_total = _gpu_used_mb()
    t_start = time.perf_counter()
    stats: List[CommStat] = []
    successful: List[Tuple[str, int]] = []

    for name, ptr in handles:
        mem_before = _gpu_used_mb()
        t0 = time.perf_counter()
        rc = lib.ncclCommSuspend(ctypes.c_void_p(ptr), _NCCL_SUSPEND_MEM)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        # Force the allocator to release freed memory back to the driver so
        # per-comm delta isolates this comm's buffer rather than getting
        # absorbed into the caching allocator.
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        mem_after = _gpu_used_mb()
        delta_mb = mem_before - mem_after
        ok = rc == _NCCL_SUCCESS

        stats.append(CommStat(name=name, handle=ptr, success=ok, latency_ms=latency_ms, delta_mb=delta_mb))

        if ok:
            successful.append((name, ptr))
            logger.info(
                "Suspended NCCL comm '%s' (0x%x) in %.0f ms, freed %.0f MB",
                name, ptr, latency_ms, delta_mb,
            )
        else:
            logger.warning(
                "ncclCommSuspend failed for '%s' (0x%x), rc=%d", name, ptr, rc
            )

    total_latency_ms = (time.perf_counter() - t_start) * 1000.0
    total_freed_mb = mem_before_total - _gpu_used_mb()

    if successful:
        _suspended_handles = successful

    return SuspendResult(
        success=bool(successful),
        total_freed_mb=total_freed_mb,
        total_latency_ms=total_latency_ms,
        comms=stats,
    )


def resume_all_comms() -> ResumeResult:
    """Resume the communicators that were suspended by the most recent
    :func:`suspend_all_comms` call.

    Returns immediately with ``skipped_reason="not_suspended"`` if no suspend
    is in flight on this rank. After a successful resume, a subsequent
    :func:`suspend_all_comms` re-scans ``parallel_state`` from scratch — newly
    warmed communicators will be picked up.

    Collective: like ``suspend_all_comms``, every rank must call in lockstep.
    """
    global _suspended_handles

    lib = _load_nccl_lib()
    if lib is None:
        return ResumeResult(
            success=False,
            total_reclaimed_mb=0.0,
            total_latency_ms=0.0,
            skipped_reason="native_suspend_unsupported",
        )

    if not _suspended_handles:
        return ResumeResult(
            success=False,
            total_reclaimed_mb=0.0,
            total_latency_ms=0.0,
            skipped_reason="not_suspended",
        )

    handles = _suspended_handles
    mem_before_total = _gpu_used_mb()
    t_start = time.perf_counter()
    stats: List[CommStat] = []
    any_ok = False

    for name, ptr in handles:
        mem_before = _gpu_used_mb()
        t0 = time.perf_counter()
        rc = lib.ncclCommResume(ctypes.c_void_p(ptr))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        torch.cuda.synchronize()
        mem_after = _gpu_used_mb()
        delta_mb = mem_after - mem_before
        ok = rc == _NCCL_SUCCESS
        any_ok = any_ok or ok

        stats.append(CommStat(name=name, handle=ptr, success=ok, latency_ms=latency_ms, delta_mb=delta_mb))

        if ok:
            logger.info(
                "Resumed NCCL comm '%s' (0x%x) in %.0f ms, reclaimed %.0f MB",
                name, ptr, latency_ms, delta_mb,
            )
        else:
            logger.warning(
                "ncclCommResume failed for '%s' (0x%x), rc=%d", name, ptr, rc
            )

    total_latency_ms = (time.perf_counter() - t_start) * 1000.0
    total_reclaimed_mb = _gpu_used_mb() - mem_before_total

    if any_ok:
        _suspended_handles = []

    return ResumeResult(
        success=any_ok,
        total_reclaimed_mb=total_reclaimed_mb,
        total_latency_ms=total_latency_ms,
        comms=stats,
    )
