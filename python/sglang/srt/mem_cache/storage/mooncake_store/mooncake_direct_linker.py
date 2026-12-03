from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from contextlib import nullcontext
from copy import deepcopy
from queue import Empty, Queue

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    DevicePoolGroup,
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    DFS_BATCH_GET_TIMEOUT,
)
from sglang.srt.mem_cache.storage.mooncake_store.session_prefetch import (
    SessionPrefetch,
    session_refresh_age_from_env,
)
from sglang.srt.mem_cache.unified_cache.linker_mla_dedup import (
    LinkerMLADedupBroadcaster,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    UnifiedCacheLinker,
)
from sglang.srt.runtime_context import (
    get_model,
    get_parallel,
)
from sglang.srt.utils import freeze_gc, get_device_module

logger = logging.getLogger(__name__)
device_module = get_device_module()


def _storage_suffix(
    *, rank_replicated: bool, tp_rank: int, attn_cp_rank: int, pp_rank: int
) -> str:
    parts = []
    if not rank_replicated:
        parts.append(f"tp{tp_rank}")
    parts.extend((f"cp{attn_cp_rank}", f"pp{pp_rank}"))
    return "_".join(parts)


def _shared_pool_suffix(
    *,
    tp_shared: bool,
    tp_rank: int,
    attn_cp_rank: int,
    pp_rank: int,
    dcp_sharded: bool,
    dcp_size: int,
    dcp_rank: int,
) -> str:
    """Key suffix for a pool whose pages are byte-identical across attention TP.
    The versioned shared term keeps it from aliasing an older per-rank object."""
    parts = ["tpshared_v1" if tp_shared else f"tp{tp_rank}"]
    if dcp_sharded:
        parts.append(f"dcp{dcp_size}r{dcp_rank}")
    parts.extend((f"cp{attn_cp_rank}", f"pp{pp_rank}"))
    return "_".join(parts)


def _storage_sharing(
    pools,
    *,
    rank_replicated: bool,
    tp_rank: int,
    tp_size: int,
    attn_cp_rank: int,
    pp_rank: int,
    offload_owner: bool,
    dcp_size: int,
    dcp_rank: int,
):
    """Per-pool key suffixes and the pools this rank offloads. A pool replicated
    across attention TP is written by TP rank 0 (or the first DCP block) only."""
    dcp_sharded = {name for name, pool in pools.items() if pool.dcp_sharded}
    tp_shared = {
        name
        for name, pool in pools.items()
        if not rank_replicated and tp_size > 1 and pool.tp_replicated
    }
    suffixes = {
        name: _shared_pool_suffix(
            tp_shared=name in tp_shared,
            tp_rank=tp_rank,
            attn_cp_rank=attn_cp_rank,
            pp_rank=pp_rank,
            dcp_sharded=name in dcp_sharded,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
        )
        for name in tp_shared | dcp_sharded
    }
    offload_pools = {
        name
        for name in pools
        if offload_owner
        and (
            name not in tp_shared or tp_rank < (dcp_size if name in dcp_sharded else 1)
        )
    }
    return suffixes, offload_pools, tp_shared


class MooncakeDirectLinker(UnifiedCacheLinker):
    def __init__(
        self,
        server_args,
        params: CacheInitParams,
        *,
        components,
        extra_config=None,
        storage=None,
        forward_stream=None,
    ):
        self.forward_stream = forward_stream
        self.page_size = params.page_size
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        self.pool_group = resolve_hybrid_device_pool_group(
            kvcache=kvcache,
            page_size=self.page_size,
            params=params,
            components=components,
        )
        self.pools = self.pool_group.entry_map
        self.num_layers = self.pool_group.num_layers
        if (extra_config or {}).get("dfs_replica_num", 0) > 0:
            write_chunk = int(
                os.environ.get("MC_STORE_DFS_WRITE_CHUNK_SIZE_BYTES", 1 << 30)
            )
            if write_chunk <= 0:
                write_chunk = 1 << 30
            largest_object = max(
                (sum if pool.packed else max)(
                    size for component in pool.buffer_meta for _, _, size in component
                )
                for pool in self.pools.values()
            )
            if largest_object > write_chunk:
                raise ValueError(
                    f"Mooncake DFS page/state object requires {largest_object} bytes; "
                    f"MC_STORE_DFS_WRITE_CHUNK_SIZE_BYTES={write_chunk} is too small."
                )
        self.page_wise_load = getattr(
            server_args, "mooncake_enable_page_wise_load", False
        )
        self.prefetch_enabled = getattr(
            server_args, "mooncake_enable_waiting_queue_dfs_prefetch", False
        )
        self.read_plan_enabled = os.environ.get("SGLANG_MOONCAKE_READ_PLAN", "0") == "1"
        self.trace_enabled = os.environ.get("MC_STORE_DFS_READ_TRACE", "0").lower() in (
            "1",
            "true",
            "on",
        )

        parallel = get_parallel()
        tp_rank = 0
        tp_size = parallel.tp_size
        tp_group = params.attn_tp_cache_group or params.tp_cache_group
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            tp_rank = torch.distributed.get_rank(group=tp_group)
            tp_size = torch.distributed.get_world_size(group=tp_group)
        rank_replicated = self.pool_group.rank_replicated
        self.offload_owner = not rank_replicated or tp_rank == 0
        extra_config = deepcopy(extra_config or {})
        from sglang.srt.mem_cache.storage.mooncake_store.dfs_health import (
            resolve_dfs_health_config,
        )

        extra_config["_mooncake_dfs_health_config"] = resolve_dfs_health_config(
            extra_config.get("_mooncake_dfs_health_config"), server_args=server_args
        )
        # TODO: unlike `HiCacheController._generate_storage_config`, this sets no
        # `dp_rank`. Aligning the storage-config producers changes persisted
        # storage keys, so it waits for a storage-key format change.
        storage_config = HiCacheStorageConfig(
            tp_rank=tp_rank,
            tp_size=tp_size,
            pp_rank=params.pp_rank,
            pp_size=params.pp_size,
            attn_cp_rank=params.attn_cp_rank,
            attn_cp_size=params.attn_cp_size,
            is_mla_model=rank_replicated,
            enable_storage_metrics=False,
            is_page_first_layout=False,
            model_name=get_model().model_path,
            extra_config=extra_config,
        )
        if storage is None:
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeStore,
            )

            self.storage = MooncakeStore(storage_config, mem_pool=None)
        else:
            self.storage = storage
        self.storage.mem_pool_host = self.pool_group
        self.storage.registered_pools = self.pools
        if self.read_plan_enabled and not callable(
            getattr(self.storage.store, "create_read_plan", None)
        ):
            raise ValueError(
                "SGLANG_MOONCAKE_READ_PLAN requires native create_read_plan support."
            )
        self.sessions = None
        if self.prefetch_enabled:
            if not callable(
                getattr(self.storage.store, "batch_get_session_prefetch", None)
            ):
                raise ValueError(
                    "Mooncake waiting-queue prefetch requires native session prefetch support."
                )
            reporter = getattr(self.storage, "_client_metrics_reporter", None)
            self.sessions = SessionPrefetch(
                self.storage.store,
                enable_batching=envs.SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING.get(),
                report_operation_timeout=getattr(
                    self.storage, "_report_dfs_operation_timeout", None
                ),
                enable_metrics=reporter is not None,
                refresh_age_s=session_refresh_age_from_env(
                    group_semantics=getattr(
                        self.storage, "_can_use_group_semantics", lambda: False
                    )()
                ),
                workers=getattr(
                    server_args, "mooncake_waiting_queue_dfs_prefetch_workers", 1
                ),
                max_requests=getattr(
                    server_args, "mooncake_waiting_queue_dfs_prefetch_max_requests", 12
                ),
            )
            if reporter is not None:
                reporter.set_extra_metrics(self.sessions.metrics)
        storage_suffix = _storage_suffix(
            rank_replicated=rank_replicated,
            tp_rank=tp_rank,
            attn_cp_rank=params.attn_cp_rank,
            pp_rank=params.pp_rank,
        )
        self.storage.mla_suffix = storage_suffix
        self.storage.mha_suffix = storage_suffix
        pool_suffixes, self.offload_pools, tp_shared = _storage_sharing(
            self.pools,
            rank_replicated=rank_replicated,
            tp_rank=tp_rank,
            tp_size=tp_size,
            attn_cp_rank=params.attn_cp_rank,
            pp_rank=params.pp_rank,
            offload_owner=self.offload_owner,
            dcp_size=parallel.attn_dcp_size,
            dcp_rank=parallel.attn_dcp_rank,
        )
        self.storage.direct_pool_suffixes = pool_suffixes
        logger.info(
            "Mooncake direct linker storage topology: "
            "rank_replicated=%s, tp_rank=%d/%d, offload_owner=%s, suffix=%s, "
            "tp_shared=%s, offload_pools=%s",
            rank_replicated,
            tp_rank,
            tp_size,
            self.offload_owner,
            storage_suffix,
            sorted(tp_shared),
            sorted(self.offload_pools),
        )

        self.register_buffers()
        self.mla_broadcaster = None
        self.hybrid_mla_broadcast = False
        self.tp_group = tp_group
        self.broadcast_loads = {}
        if (
            server_args.enable_linker_mla_dedup
            and parallel.attn_dcp_size == 1
            and (rank_replicated or PoolName.KV in tp_shared)
            and tp_size > 1
        ):
            broadcast_pools = self.pool_group
            self.hybrid_mla_broadcast = not rank_replicated
            if self.hybrid_mla_broadcast:
                # Only FULL MLA is replicated; every rank restores its own side states.
                broadcast_pools = DevicePoolGroup(
                    [self.pools[PoolName.KV]],
                    self.num_layers,
                    self.page_size,
                    rank_replicated=True,
                )
            self.mla_broadcaster = LinkerMLADedupBroadcaster.build(
                broadcast_pools, params.tp_cache_group, params.attn_tp_cache_group
            )
            logger.info(
                "MLA linker rank-0 loading enabled: tp_rank=%d/%d", tp_rank, tp_size
            )
        self.layer_done_counter = LayerWiseLoadCounter(
            self.num_layers,
            self._broadcast_loaded_layers if self.mla_broadcaster else None,
        )
        if PoolName.MAMBA in self.pools:
            params.req_to_token_pool.register_layer_transfer_counter(
                self.layer_done_counter
            )
        self.pending_loads: dict[str, list[PoolTransfer]] = {}
        self.gc_frozen = False
        self.load_queue: Queue[
            tuple[int, dict[str, list[PoolTransfer]], object] | None
        ] = Queue()
        self.offload_queue: Queue[
            tuple[list[PoolTransfer], int, list[object], str | None] | None
        ] = Queue()
        self.offload_results: Queue[bool] = Queue()
        self.stats = {"lookup": 0, "load": 0, "offload": 0}
        self.load_thread = threading.Thread(
            target=self.load_thread_func,
            daemon=True,
            name=f"mooncake-load-tp{tp_rank}",
        )
        self.load_thread.start()
        self.offload_thread = threading.Thread(
            target=self.offload_thread_func,
            daemon=True,
            name=f"mooncake-offload-tp{tp_rank}",
        )
        self.offload_thread.start()

    def register_buffers(self) -> None:
        seen = set()
        for pool in self.pools.values():
            for buffer in pool.get_hybrid_pool_buffer():
                storage = buffer.untyped_storage()
                allocation = (int(storage.data_ptr()), int(storage.nbytes()))
                if allocation in seen:
                    continue
                seen.add(allocation)
                result = self.storage.store.register_buffer(*allocation)
                if result not in (0, None):
                    raise RuntimeError(
                        "Failed to register GPU KV buffer with Mooncake, "
                        f"error code: {result}."
                    )

    def lookup(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        trace_start = time.perf_counter() if self.trace_enabled else None
        expanded = self.pool_group.resolve_transfers(transfers)
        if not expanded:
            return []
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        page_keys = list(kv.keys)
        if not page_keys:
            return []
        result = self.storage.batch_exists_v2(page_keys, expanded)
        restorable = result.restorable_prefix_pages or []
        if trace_start is not None:
            logger.info(
                "Mooncake linker trace: stage=lookup rid=%s pages=%d hit_pages=%d ms=%.3f",
                rid,
                len(page_keys),
                restorable[-1] if restorable else 0,
                (time.perf_counter() - trace_start) * 1000,
            )
        self.stats["lookup"] += 1
        if restorable:
            logger.info(
                "Mooncake direct linker lookup hit: rid=%s pages=%d candidates=%d",
                rid,
                restorable[-1],
                len(restorable),
            )
        return restorable

    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        # Query establishes a boundary at which every component is restorable;
        # insert then removes pages already resident in L1. Loading is therefore
        # intentionally partial and may contain only a side pool such as SWA.
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not expanded:
            return False
        if rid in self.pending_loads:
            raise RuntimeError(f"Mooncake load for rid={rid} is already queued.")
        self.pending_loads[rid] = expanded
        return True

    def prefetch(self, rid: str, transfers: list[PoolTransfer]) -> None:
        if self.sessions is None:
            return
        if (
            self.mla_broadcaster is not None
            and not self.mla_broadcaster.is_src
            and not self.hybrid_mla_broadcast
        ):
            return
        prefetch_keys = []
        for transfer in self.pool_group.resolve_transfers(transfers):
            if (
                self.hybrid_mla_broadcast
                and not self.mla_broadcaster.is_src
                and transfer.name == PoolName.KV
            ):
                continue
            keys, _ = self.storage._get_hybrid_page_component_keys(
                list(transfer.keys), transfer
            )
            prefetch_keys.extend(self.storage._tag_keys(keys))
        self.sessions.submit(rid, prefetch_keys)

    def cancel_prefetch(self, rid: str) -> None:
        if self.sessions is not None:
            self.sessions.release(rid)

    def cancel_queued_load(self, rid: str) -> bool:
        self.cancel_prefetch(rid)
        return self.pending_loads.pop(rid, None) is not None

    def finish_layer_wise_loading(self, counter_index: int) -> bool:
        # Hybrid peers also wait for their native side-state reads before broadcasting KV.
        return self.layer_done_counter.finish(counter_index)

    def freeze_gc_once(self) -> None:
        if self.gc_frozen:
            return
        # Transfer metadata creates many short-lived lists. Keep the mature
        # model graph out of cyclic GC scans before load or offload traffic.
        freeze_gc("Mooncake direct linker")
        self.gc_frozen = True

    def start_layer_wise_loading(self) -> int:
        broadcaster = self.mla_broadcaster
        if broadcaster is not None:
            # Compare the logical load order (not local slots), including empty
            # batches, before deciding collectively whether this batch can
            # broadcast.
            plan = [
                (rid, [(t.name, list(t.keys)) for t in transfers])
                for rid, transfers in self.pending_loads.items()
            ]
            digest = hashlib.sha256(repr(plan).encode()).digest()
            digests = [None] * torch.distributed.get_world_size(self.tp_group)
            torch.distributed.all_gather_object(digests, digest, group=self.tp_group)
            if any(other != digest for other in digests):
                logger.warning("MLA linker load plans differ; using all-rank reads.")
                broadcaster = None
        if not self.pending_loads:
            return -1
        self.freeze_gc_once()
        pending = self.pending_loads
        self.pending_loads = {}

        counter_index = self.layer_done_counter.update_producer()
        if broadcaster is not None:
            indices = {}
            for transfers in pending.values():
                for transfer in transfers:
                    if transfer.name not in broadcaster.pools:
                        continue
                    indices.setdefault(transfer.name, []).append(transfer.host_indices)
            prepared = broadcaster.prepare_broadcast(
                {name: torch.cat(parts) for name, parts in indices.items()},
                device_module.current_stream(),
            )
            if not broadcaster.is_src and not self.hybrid_mla_broadcast:
                for layer in range(self.num_layers):
                    self.layer_done_counter.complete(counter_index, layer)
        ready_event = device_module.Event()
        ready_event.record()
        if broadcaster is not None:
            self.broadcast_loads[counter_index] = (0, prepared, ready_event)
        if (
            broadcaster is not None
            and self.hybrid_mla_broadcast
            and not broadcaster.is_src
        ):
            pending = {
                rid: [
                    transfer for transfer in transfers if transfer.name != PoolName.KV
                ]
                for rid, transfers in pending.items()
            }
        if broadcaster is None or broadcaster.is_src or self.hybrid_mla_broadcast:
            self.load_queue.put((counter_index, pending, ready_event))
        self.stats["load"] += len(pending)
        return counter_index

    def _broadcast_loaded_layers(self, index: int, threshold: int) -> None:
        batch = self.broadcast_loads.get(index)
        if batch is None:
            return
        first, prepared, ready_event = batch
        if first == 0:
            device_module.current_stream().wait_event(ready_event)
        # KV access may wait several times per layer, or skip sparse layers.
        # Launch each broadcast exactly once, in order, on the forward stream.
        for layer in range(first, threshold + 1):
            self.mla_broadcaster.broadcast_loaded_layer(layer, prepared)
        if threshold == self.num_layers - 1:
            del self.broadcast_loads[index]
        else:
            self.broadcast_loads[index] = (
                max(first, threshold + 1),
                prepared,
                ready_event,
            )

    def load_thread_func(self) -> None:
        while True:
            task = self.load_queue.get()
            try:
                if task is None:
                    return
                counter_index, pending, ready_event = task
                try:
                    ready_event.synchronize()
                    if self.sessions is not None:
                        for rid in pending:
                            self.sessions.claim(rid)
                    self.load_layer_wise(counter_index, list(pending.values()))
                except BaseException as error:
                    self.layer_done_counter.fail(counter_index, error)
                    logger.exception("Mooncake layer-wise load batch failed")
                finally:
                    for rid in pending:
                        self.cancel_prefetch(rid)
            finally:
                self.load_queue.task_done()

    def load_layer_wise(
        self, counter_index: int, request_transfers: list[list[PoolTransfer]]
    ) -> None:
        trace_start = time.perf_counter() if self.trace_enabled else None
        started = []
        try:
            batches: dict[PoolName, tuple[list[str], list[int]]] = {}
            for transfers in request_transfers:
                for transfer in transfers:
                    keys, locations = batches.setdefault(transfer.name, ([], []))
                    component_keys, _ = self.storage._get_hybrid_page_component_keys(
                        list(transfer.keys), transfer
                    )
                    keys.extend(self.storage._tag_keys(component_keys))
                    locations.extend(
                        self.pools[transfer.name].prepare_locations(
                            transfer.host_indices
                        )
                    )
            sessions = getattr(self, "sessions", None)
            keys = [key for batch_keys, _ in batches.values() for key in batch_keys]
            if trace_start is not None:
                logger.info(
                    "Mooncake linker trace: stage=load_metadata batch=%d requests=%d keys=%d ms=%.3f",
                    counter_index,
                    len(request_transfers),
                    len(keys),
                    (time.perf_counter() - trace_start) * 1000,
                )
            with sessions.acquire(keys) if sessions is not None else nullcontext():
                self._read_batches(counter_index, batches, started, sessions is None)
        except BaseException as error:
            self.layer_done_counter.fail(counter_index, error)
            logger.exception("Mooncake layer-wise load batch failed")
        finally:
            for keys in started:
                try:
                    self.storage.store.batch_get_session_end(keys)
                except BaseException as error:
                    self.layer_done_counter.fail(counter_index, error)
                    logger.exception("Mooncake layer-wise load session cleanup failed")
            if trace_start is not None:
                logger.info(
                    "Mooncake linker trace: stage=load_total batch=%d requests=%d ms=%.3f",
                    counter_index,
                    len(request_transfers),
                    (time.perf_counter() - trace_start) * 1000,
                )

    def _read_batches(self, counter_index, batches, started, start_sessions):
        if getattr(self, "read_plan_enabled", False):
            trace_start = time.perf_counter() if self.trace_enabled else None
            layouts = []
            for name, (keys, locations) in batches.items():
                pool = self.pools[name]
                layers = []
                for layer in range(self.num_layers):
                    mapped = pool.layer_mapping.get(layer)
                    indices = (
                        ()
                        if mapped is None
                        else (mapped,)
                        if isinstance(mapped, int)
                        else tuple(mapped)
                    )
                    layers.append(
                        [
                            (*component[index], offsets[index])
                            for component, offsets in zip(
                                pool.buffer_meta, pool._component_offsets
                            )
                            for index in indices
                        ]
                    )
                layouts.append((keys, locations, pool.packed, layers))
            plan = self.storage.store.create_read_plan(
                layouts,
                self.num_layers,
                page_wise=self.page_wise_load,
                borrowed_sessions=not start_sessions,
                buffer_owners=self.pools,
            )
            self.layer_done_counter.bind(counter_index, plan)
            if trace_start is not None:
                logger.info(
                    "Mooncake linker trace: stage=plan_build batch=%d page_wise=%s ms=%.3f",
                    counter_index,
                    self.page_wise_load,
                    (time.perf_counter() - trace_start) * 1000,
                )
                trace_start = time.perf_counter()
            try:
                plan.run()
            except RuntimeError as error:
                result = re.search(r"\brc=(-?\d+)\b", str(error))
                if result and int(result[1]) == DFS_BATCH_GET_TIMEOUT:
                    self.storage._report_dfs_operation_timeout(
                        "read", DFS_BATCH_GET_TIMEOUT
                    )
                raise
            if trace_start is not None:
                logger.info(
                    "Mooncake linker trace: stage=plan_run batch=%d ms=%.3f",
                    counter_index,
                    (time.perf_counter() - trace_start) * 1000,
                )
            return
        if start_sessions:
            for keys, _ in batches.values():
                result = self.storage.store.batch_get_session_start(keys)
                # A partial start still owns successful native sessions.
                started.append(keys)
                if list(result) != [0] * len(keys):
                    raise RuntimeError(
                        f"Mooncake get session start failed: keys={len(keys)}, "
                        f"results={result}"
                    )
        if getattr(self, "page_wise_load", False):
            for name, (keys, locations) in batches.items():
                self._read_ranges(
                    name, keys, self.pools[name].get_prepared_page_range_meta(locations)
                )
            for layer in range(self.num_layers):
                self.layer_done_counter.complete(counter_index, layer)
        else:
            for layer in range(self.num_layers):
                for name, (keys, locations) in batches.items():
                    meta = self.pools[name].get_prepared_layer_range_meta(
                        locations, layer
                    )
                    if meta is None:
                        continue
                    self._read_ranges(name, keys, meta)
                self.layer_done_counter.complete(counter_index, layer)

    def _read_ranges(self, name, keys, meta):
        ptrs, sizes, offsets = meta
        result = self.storage.store.batch_get_into_multi_buffer_ranges(
            keys, ptrs, sizes, offsets
        )
        expected = [sum(parts) for parts in sizes]
        if result is None or isinstance(result, int) or list(result) != expected:
            if isinstance(result, (list, tuple)) and DFS_BATCH_GET_TIMEOUT in result:
                self.storage._report_dfs_operation_timeout(
                    "read", DFS_BATCH_GET_TIMEOUT
                )
            raise RuntimeError(
                f"Mooncake range get failed for pool={name}: transferred={result}, expected={expected}"
            )

    def offload(
        self, transfers: list[PoolTransfer], session_id: str | None = None
    ) -> bool:
        expanded = self.pool_group.resolve_transfers(transfers, allow_partial=True)
        if not expanded:
            return False
        self.freeze_gc_once()
        if not self.offload_owner:
            self.offload_results.put(True)
            return True
        expanded = [t for t in expanded if t.name in self.offload_pools]
        # Even a filtered-out write queues behind earlier writes so its
        # acknowledgement cannot release the wrong node's GPU slots.
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        tokens = len(kv.keys) * self.page_size
        ready_events = self.record_offload_ready()
        self.offload_queue.put((expanded, tokens, ready_events, session_id))
        return True

    def offload_thread_func(self) -> None:
        while True:
            task = self.offload_queue.get()
            try:
                if task is None:
                    return
                expanded, tokens, ready_events, session_id = task
                for event in ready_events:
                    event.synchronize()
                extra_info = (
                    HiCacheStorageExtraInfo(extra_info={"session_id": session_id})
                    if session_id
                    else None
                )
                results = self.storage.batch_set_v2(expanded, extra_info)
                success = all(all(pool_results) for pool_results in results.values())
                if success:
                    self.stats["offload"] += 1
                    if self.stats["offload"] == 1:
                        logger.info("Mooncake direct linker offload: tokens=%d", tokens)
                self.offload_results.put(success)
            except BaseException:
                logger.exception("Mooncake offload failed")
                self.offload_results.put(False)
            finally:
                self.offload_queue.task_done()

    def num_completed_offloads(self) -> int:
        return self.offload_results.qsize()

    def pop_completed_offload(self) -> bool:
        return self.offload_results.get_nowait()

    def get_local_dfs_health_policy(self) -> tuple[bool, bool] | None:
        return self.storage.get_local_dfs_health_policy()

    def apply_dfs_health_policy(self, allow_read: bool, allow_write: bool) -> None:
        self.storage.apply_dfs_health_policy(allow_read, allow_write)

    def reset(self) -> None:
        self.pending_loads.clear()
        self.load_queue.join()
        self.offload_queue.join()
        if getattr(self, "sessions", None) is not None:
            self.sessions.reset()
        self.broadcast_loads.clear()
        while True:
            try:
                self.offload_results.get_nowait()
            except Empty:
                break
        self.layer_done_counter.reset()

    def close(self) -> None:
        self.reset()
        self.load_queue.put(None)
        self.offload_queue.put(None)
        self.load_thread.join()
        self.offload_thread.join()
        if getattr(self, "sessions", None) is not None:
            self.sessions.close()
        logger.info("Mooncake direct linker stats: %s", self.stats)
        self.storage.close()
        if self.mla_broadcaster is not None:
            self.mla_broadcaster.destroy()
