# B300 direct-cache integration

This branch targets the single-host NVIDIA B300 environment and adds direct-cache
behaviors to SGLang v0.5.23 while preserving the upstream hybrid-pool interface.
It keeps the page restore, ReadPlan, session prefetch and client metrics changes.
The DCU-only Quark optional-import patch has been removed; quantization imports
match the upstream baseline.

## 2026-12-03 coordinated Mooncake integration

Integrated against Mooncake `v0.3.14_dev_l4_b300`, rebased onto the
`v0.3.14_dev_l4_1209` source at `5fc03f9b`:

| Order | Feature | Source |
| --- | --- | --- |
| 1 | Existence queries capped at 4096 keys, response-count validation, and large ALL_PAGES prefix early exit; small cross-pool and TRAILING_PAGES queries preserved | Spark `1821a4e6ab`, query routing from `0a9eeb661f` |
| 2 | DFS read/write probing, startup/recovery policy and TP/CP/PP coordination | B300 PR #1: `6f563e1e80`, `54775f41c5`, `a29ae9bcd9` |
| 3 | Waiting-queue lifecycle, readiness/claim metrics and process-local histogram snapshots | B300 PR #2: `c93ce1de3b`, `43bf637ba8` |
| 4 | Optional queued cross-request batch prefetch adapted to SessionPrefetch, retaining configured workers, shared sessions and cancellation/in-flight boundaries | Spark `78dbee1963`, `5497d7c8e9`, `a155cacc30` |
| 5 | Forward-time intake, dedicated collective groups, DSPARK overlap and complete OFF-switch migration rollback | B300 PR #3: `e6488c0fae`, `ed4ff1dae1`, `69fae02c93` |

Integration review also fixed retired prefetch sessions (`-70705`): reopen only
the retired keys before demand loading, and fail the load if reopening fails.
Both speculative prefetch paths report `-1607` read timeouts to DFS health;
`-1608` remains admission backpressure. Existing native ReadPlan, CUDA H2D and
Kimi/DCP pool layouts are retained; Spark's grouped objects and filesystem-specific
mount checker are not part of this integration.

Follow-up review compared Spark `f69976d584`'s complete forward ingress path,
including its separate background-prefetch condition. Spark and the original
B300 PR both slept for 10 ms on empty receive. Forward completion and grammar
callbacks now wake the B300 scheduler through its callback queue; completed ranks
still join the same receive collectives without entering a timed idle wait.
For PP1 direct linking, DFS health flags share the existing offload-count MIN
reduction. Policy still converges every step. PP>1 and the ordinary HiCache path
retain separate policy synchronization so PP-local completion counts cannot be
reduced across stages.

## Direct Mooncake options

```bash
--enable-unified-cache-external-linker \
--mooncake-enable-page-wise-load \
--mooncake-enable-waiting-queue-dfs-prefetch \
--mooncake-waiting-queue-dfs-prefetch-workers 1 \
--mooncake-waiting-queue-dfs-prefetch-max-requests 12
```

Page-wise loading and waiting-queue prefetch are opt-in. Page-wise loading restores every physical buffer
of each page before publishing readiness. The normal layer-wise path remains
available. Waiting-queue prefetch starts only after the existing cross-rank
restorable-prefix intersection; admission failures use the normal load path.

`SGLANG_MOONCAKE_READ_PLAN=1` uses the native `create_read_plan` interface.
The layer counter delegates readiness to the native plan, retaining its device
buffer owners until completion. A missing requested native capability fails at
startup instead of silently ignoring the option. Session refresh on admission
uses the native API when available and preserves its read-view checks.

The prefetch manager retains a shared key session until its waiting and loading
users release it. Cancellation cannot end an in-flight prefetch. The whole
submitted batch remains owned until its final key is released. SGLang limits
workers and waiting requests; Mooncake's native arena controls prefetch capacity
through `MC_STORE_DFS_PREFETCH_ARENA_SIZE_BYTES`. Native prefetch failures retain
normal read fallback; no Python byte budget is applied.

`SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING=1` enables queue batching when the native
API is available; default is off, and an older wheel keeps the original workers.
Forward ingress defaults on when waiting-queue prefetch and its supported runtime
conditions are enabled. Set `SGLANG_MOONCAKE_FORWARD_INGRESS=0` on every rank to
retain the original scheduler intake path while keeping ordinary queue prefetch.
DFS health policy is enabled for the distributed backend when the wheel declares
or provides the complete health API. See the Mooncake storage README for defaults,
fallbacks and the distinction between API/claim metrics and actual H2D consumption.

## Store configuration

`SGLANG_MOONCAKE_LOCAL_BUFFER_SIZE` sets the local fallback buffer for each new
embedded client. The default remains 16MiB. Negative or malformed values fail.
Account for every rank's local buffer, unified DFS buffer, model pools and other
allocations when sizing a machine.

For an explicitly DFS-only test namespace:

```bash
--unified-cache-external-linker-config \
'{"memory_replica_num":0,"dfs_replica_num":1,"extra_backend_tag":"isolated-model-revision-layout"}'
```

Without explicit replica counts, the existing native defaults are preserved.
Warmup uses the same requested replica policy and waits for asynchronous DFS
publication. The storage master/client DFS configuration must still match.
Use a different backend tag for incompatible model revisions, tokenizers, KV
dtypes, page layouts or parallel topologies. This patch does not automatically
make persisted KV portable across those configurations.

## Models and supported boundaries

Plain unscaled MHA/MLA device pools now support direct linking. This path rejects
CP/DCP, scaled KV and packed draft pools; existing hybrid strategies retain their
own checks. The FULL+MAMBA strategy supports plain MLA or DSA with DCP-aware page
mapping; packed draft KV remains excluded. Ordinary Kimi K3 combines MLA with
KDA/Mamba state: it does not meet a FULL-only dense-prefix reduction condition
and does not execute the DSA chunk-logits path. Those Spark optimizations are
not enabled by this integration. Unified virtual memory remains excluded upstream.

The current B300 container uses the Kimi-K3 MXFP4 checkpoint at
`/jsyw/models/Kimi-K3`, CUDA 13 and ordinary mlx5 RDMA devices. Build Mooncake
with CUDA, not HIP/HYGON or the SHCA ABI. The image
`lmsysorg/sglang:v0.5.22` initially contains
`mooncake-transfer-engine-cuda13==0.3.13.post1`, which lacks the native ReadPlan
and DFS session-prefetch APIs required by the corresponding options. Use a
matching build of `mooncake-das/v0.3.14_dev_l4_b300`; an older package importing
successfully does not make these capabilities available.

## Hybrid MLA replication and DFS sizing

The direct linker automatically shares replicated FULL MLA KV, DSA index-K
and MLA draft objects across attention TP. KDA/Mamba state and MHA draft KV
keep per-rank keys. DCP-sharded pools use one writer per DCP shard, while pools
replicated across DCP use one writer per attention TP group. The
`SGLANG_MOONCAKE_SHARE_HYBRID_MLA_KV` environment variable can be removed from
launch scripts. The shared object keys use the new `tpshared_v1` format.

At DCP size 1, `--enable-linker-mla-dedup` optionally loads the shared FULL KV
on rank zero and broadcasts each ready layer over NCCL. At DCP size greater
than 1, each rank restores the keys for its own KV shard and the flag can be
omitted. Mooncake's batched writes still combine transfers for the pools owned
by each writer.

An explicit positive `dfs_replica_num` now checks that
`MC_STORE_DFS_WRITE_CHUNK_SIZE_BYTES` can hold the largest physical page/state
object. A K3 Mamba object in the tested TP8 layout is about 54 MiB, so a 16 MiB
write chunk cannot publish it. Use a matching larger native chunk; successful
asynchronous submission alone does not establish that an object became readable.

The single-host POSIX experiment used 64 MiB write chunks, 256 MiB read chunks,
8 GiB unified DFS buffers per rank, and a 0.75 prefetch capacity ratio. These
are measured candidates for that host, not universal defaults. Buffered reads
can reuse the host page cache. Record OS-cache state when comparing them with
direct reads or recomputation. Full logs, per-request results, failed candidates
and private-file cold-read checks are under
`/jsyw/zhy_spcae/kimi-k3-v0522-mooncake-20261116/optimization-20261117/`.

## Building the serving wheel

Run `bash scripts/build_wheel.sh` from any directory. The script resolves the
source tree from its own location and writes to the repository `dist/` by
default. Use `--python`, `--output-dir`, or `--version` to override the active
interpreter, destination, or source version. Exported sources without Git
metadata require an explicit version. Existing pip, setuptools, wheel and
setuptools-scm are used without network downloads or runtime dependency upgrades.
Rust extensions default to disabled for this HTTP serving path; enabling them
requires their corresponding Rust and PyTorch build dependencies.

## Metrics

With `--enable-metrics`, embedded client snapshots are forwarded to the existing
HTTP/HTTP-sidecar metrics endpoint. The receiver uses existing API-key and TLS
settings; reports include host, process, rank and client identity. A reporter
waits for receiver readiness before posting. Successful internal reports do not
produce access-log spam; errors remain visible.

The snapshot includes native Mooncake counters and:

- `mooncake_direct_prefetch_waiting_requests`: requests retaining sessions;
- `mooncake_direct_prefetch_events_total`: admission and API outcomes.

These API outcomes do not represent successful consumption bytes. Use native
DFS/prefetch/H2D counters and request evidence to identify the actual source.

## B300 validation

Validation files belong under
`/jsyw/zhy_spcae/mooncake-b300-audit-20261116` on `GPU-10-130-10-8`.
The isolated container mounts this directory at `/audit`; temporary files,
compiler outputs and caches use that directory. Validation does not replace
packages in the user's `sglang-b300` container.

After removing the Quark patch, the three focused suites for page restore,
shared session prefetch and client metrics pass in the CUDA image:
38 tests and 22 subtests. These exercise Python behavior with synthetic pools
and test doubles; they do not establish native DFS, RDMA or model performance.

The matching Mooncake branch's accelerator sources were separately compiled
against the container's CUDA SDK. CUDA batch-copy correctness passed on all
eight B300 GPUs. The native Store/TE extensions and Master also compile and
link in the isolated environment. Real POSIX DFS tests using those extensions
and this SGLang source pass on CPU and all eight B300 GPUs, covering six restore
combinations per device: layer/page reads, prefetch and native ReadPlan, plus
missing-key rejection. The payloads are synthetic KV/state pools and transport
is TCP. A separate Mooncake RDMA-protocol check with an independent memory
provider restored data into CPU and all eight CUDA destinations on this host.
Neither result establishes Kimi inference, inter-node bandwidth or target
storage-side RoCE performance.

The running Kimi configuration uses TP8+DCP8 with HiCache disabled. Do not add
the direct-linker options above to it unchanged: the direct-linker pool layouts
still reject DCP/packed draft KV, independently of ordinary HiCache support.
Keep this limitation explicit when preparing a separate L4 experiment.
