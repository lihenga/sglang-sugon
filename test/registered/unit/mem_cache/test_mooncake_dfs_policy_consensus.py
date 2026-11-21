"""DFS policy integration across decode offload and unified-cache rank groups."""

import sys
import unittest
from datetime import timedelta
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp

from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
    DecodeKVCacheOffloadManager,
)
from sglang.srt.mem_cache.storage.mooncake_store.dfs_policy import DfsHealthPolicySync
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


class TestMooncakeDfsPolicyConsensus(CustomTestCase):
    def test_missing_api_still_participates_in_capability_agreement(self):
        def reduce(values):
            self.assertEqual(values.tolist(), [0, 0])
            values[1] = -1

        sync = DfsHealthPolicySync(reduce)
        with self.assertRaisesRegex(ValueError, "differs across ranks"):
            sync.poll(object())

    def test_replacement_owner_checks_capability_again(self):
        reductions = []
        sync = DfsHealthPolicySync(lambda values: reductions.append(values.tolist()))
        unsupported = object()
        sync.poll(unsupported)
        sync.poll(unsupported)
        self.assertEqual(reductions, [[0, 0]])
        owner, applied = self._owner()
        sync.poll(owner)
        self.assertEqual(reductions, [[0, 0], [1, -1], [1, 1]])
        self.assertEqual(applied, [(True, True)])

    def test_control_counts_share_policy_reduction_and_recover(self):
        owner, applied = self._owner()
        reductions = []
        unhealthy = True

        def reduce(values):
            reductions.append(values.tolist())
            if values.numel() == 3:
                values[0] = min(int(values[0]), 1)
                if unhealthy:
                    values[-1] = 0

        sync = DfsHealthPolicySync(reduce)
        self.assertEqual(sync.poll(owner, torch.tensor([3])).tolist(), [1])
        self.assertEqual(reductions, [[1, -1], [3, 1, 1]])
        self.assertEqual(applied[-1], (False, False))
        reductions.clear()
        unhealthy = False
        self.assertEqual(sync.poll(owner, torch.tensor([2])).tolist(), [1])
        self.assertEqual(reductions, [[2, 1, 1]])
        self.assertEqual(applied[-1], (True, True))

    def test_unsupported_backend_still_reduces_control_counts(self):
        reductions = []

        def reduce(values):
            reductions.append(values.tolist())
            if values.numel() == 1:
                values[0] = 1

        sync = DfsHealthPolicySync(reduce)
        owner = object()
        self.assertEqual(sync.poll(owner, torch.tensor([3])).tolist(), [1])
        self.assertEqual(sync.poll(owner, torch.tensor([2])).tolist(), [1])
        self.assertEqual(reductions, [[0, 0], [3], [2]])

    def test_linker_pp1_fuses_health_before_committing_common_count(self):
        owner, applied = self._owner()
        taken, committed, reductions = [], [], []
        owner.num_completed_offloads = lambda: 3
        owner.take_completed_offloads = lambda count: taken.append(count) or []
        owner.commit_completed_offloads = committed.append
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.linker = owner
        cache.pp_size = 1

        def reduce(values, op):
            reductions.append(values.tolist())
            if values.numel() == 3:
                values[:] = torch.tensor([1, 1, 0])

        cache._all_reduce_attn_groups = reduce
        cache.check_hicache_events()
        cache.check_hicache_events()
        self.assertEqual(reductions, [[1, -1], [3, 1, 1], [3, 1, 1]])
        self.assertEqual(taken, [1, 1])
        self.assertEqual(applied, [(False, False), (False, False)])
        self.assertEqual(committed, [])

    def test_linker_pp_counts_do_not_reduce_across_stages(self):
        owner, applied = self._owner()
        taken = []
        owner.num_completed_offloads = lambda: 4
        owner.take_completed_offloads = lambda count: taken.append(count) or []
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.linker = owner
        cache.pp_size, cache.pp_group = 2, "pp"

        def attention_reduce(values, op):
            if values.numel() == 1:
                values[0] = 2

        def pp_reduce(values, *, op, group):
            self.assertEqual(group, "pp")
            self.assertEqual(values.numel(), 2)
            if values.tolist() == [1, 1]:
                values[:] = 0

        cache._all_reduce_attn_groups = attention_reduce
        with patch.object(torch.distributed, "all_reduce", side_effect=pp_reduce):
            cache.check_hicache_events()
        self.assertEqual(taken, [2])
        self.assertEqual(applied[-1], (False, False))

    def _owner(self):
        applied = []
        owner = SimpleNamespace(
            get_local_dfs_health_policy=lambda: (True, True),
            apply_dfs_health_policy=lambda read, write: applied.append((read, write)),
        )
        return owner, applied

    def _decode_manager(self, owner):
        manager = DecodeKVCacheOffloadManager.__new__(DecodeKVCacheOffloadManager)
        manager.cache_controller = SimpleNamespace(
            storage_backend=owner, ack_write_queue=[], ack_backup_queue=Queue()
        )
        manager.tp_group = "tp"
        manager.attn_cp_group = "cp"
        manager.pp_group = "pp"
        manager.tp_world_size = 2
        return manager

    def test_decode_offload_observes_every_group_and_recovers(self):
        """One unhealthy TP/CP/PP peer must disable DFS on an otherwise healthy rank."""
        for failed_group in ("tp", "cp", "pp"):
            with self.subTest(failed_group=failed_group):
                owner, applied = self._owner()
                manager = self._decode_manager(owner)
                unhealthy = True

                def reduce(values, *, op, group):
                    self.assertEqual(op, torch.distributed.ReduceOp.MIN)
                    if (
                        unhealthy
                        and group == failed_group
                        and values.tolist() == [1, 1]
                    ):
                        values[1] = 0

                with (
                    patch.object(torch.distributed, "get_world_size", return_value=2),
                    patch.object(torch.distributed, "all_reduce", side_effect=reduce),
                ):
                    manager.check_offload_progress()
                    self.assertEqual(applied[-1], (False, False))
                    unhealthy = False
                    manager.check_offload_progress()
                    self.assertEqual(applied[-1], (True, True))

    def test_decode_startup_rejects_inconsistent_dfs_capability(self):
        """Mismatched health configuration must fail before ranks choose different collectives."""
        owner, applied = self._owner()
        manager = self._decode_manager(owner)

        def reduce(values, *, op, group):
            if group == "pp" and values.tolist() == [1, -1]:
                values[0] = 0

        with (
            patch.object(torch.distributed, "get_world_size", return_value=2),
            patch.object(torch.distributed, "all_reduce", side_effect=reduce),
            self.assertRaisesRegex(ValueError, "differs across ranks"),
        ):
            manager.check_offload_progress()
        self.assertEqual(applied, [])

    def test_unified_cache_pp_policy_and_capability_are_collective(self):
        """Attention-local health must not re-enable DFS over a failed PP peer."""
        for mismatch in (False, True):
            with self.subTest(mismatch=mismatch):
                owner, applied = self._owner()
                cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
                cache.linker = None
                cache.cache_controller = SimpleNamespace(storage_backend=owner)
                cache.attn_tp_group = "tp"
                cache.attn_cp_group = "cp"
                cache.pp_group = "pp"
                cache.pp_size = 2

                def reduce(values, *, op, group):
                    if group == "pp":
                        if mismatch and values.tolist() == [1, -1]:
                            values[0] = 0
                        elif values.tolist() == [1, 1]:
                            values[:] = 0

                with (
                    patch.object(torch.distributed, "get_world_size", return_value=2),
                    patch.object(torch.distributed, "all_reduce", side_effect=reduce),
                ):
                    if mismatch:
                        with self.assertRaisesRegex(ValueError, "differs across ranks"):
                            cache._sync_dfs_health_policy()
                        self.assertEqual(applied, [])
                    else:
                        cache._sync_dfs_health_policy()
                        self.assertEqual(applied[-1], (False, False))


def _fused_policy_rank(rank, rendezvous):
    dist = torch.distributed
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        reductions = []

        def reduce(values):
            reductions.append(values.numel())
            dist.all_reduce(values, op=dist.ReduceOp.MIN)

        policy = [True, rank == 0]
        applied = []
        owner = SimpleNamespace(
            get_local_dfs_health_policy=lambda: tuple(policy),
            apply_dfs_health_policy=lambda *value: applied.append(value),
        )
        sync = DfsHealthPolicySync(reduce)
        for step in range(3):
            if step == 2:
                policy[:] = [True, True]
            count = sync.poll(owner, torch.tensor([step + rank + 1]))
            assert count.tolist() == [step + 1]
            assert applied[-1] == ((True, True) if step == 2 else (False, False))
        assert reductions == [2, 3, 3, 3]
        mismatch = owner if rank == 0 else object()
        sync = DfsHealthPolicySync(reduce)
        with pytest.raises(ValueError, match="differs across ranks"):
            sync.poll(mismatch, torch.tensor([1]))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform == "win32", reason="Validated on Linux CPU Gloo")
def test_fused_policy_gloo_failure_recovery_and_capability_mismatch(tmp_path):
    mp.start_processes(
        _fused_policy_rank,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=2,
        join=True,
        start_method="spawn",
    )


if __name__ == "__main__":
    unittest.main()
