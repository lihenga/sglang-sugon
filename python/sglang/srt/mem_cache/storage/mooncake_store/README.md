# Mooncake as L3 KV Cache

This document describes how to use Mooncake as the L3 KV cache for SGLang.

### Queued DFS prefetch batching on B300

With waiting-queue DFS prefetch enabled, set
`SGLANG_MOONCAKE_ENABLE_PREFETCH_BATCHING=1` to combine queued requests using
Mooncake's `batch_get_session_prefetch_batch` API. The default is off; an older
wheel without this API keeps the original worker path. The configured prefetch
worker count still bounds concurrent preparation and I/O. Each worker consumes
a bounded queue snapshot without waiting for additional requests.

Session ownership remains shared across waiting and loading users. Requests
cancelled during a later request's preparation are checked again before native
dispatch. An in-flight batch retains its sessions until native I/O completes;
per-request admission failures and malformed/failed speculative reads leave the
normal load path available. If native prefetch retires an expired session,
SGLang reopens only that session before allowing demand loads to use it; live
sessions and prefetched buffers remain intact. A failed reopen fails the load.
Prefetch I/O timeouts (`-1607`) also feed DFS health; admission backpressure
(`-1608`) does not. Long preparation can still waste speculative I/O opportunities,
so session TTL and queue latency need deployment validation. This option does
not enable forward ingress.

Related documentation:
* [Quick Start: SGLang HiCache with Mooncake Backend](https://kvcache-ai.github.io/Mooncake/getting_started/examples/sglang-integration/hicache-quick-start.html)
* [Complete Guide: SGLang HiCache with Mooncake Backend](https://kvcache-ai.github.io/Mooncake/getting_started/examples/sglang-integration/hicache-integration-v1.html)
* [Mooncake x SGLang HiCache System Design](https://kvcache-ai.github.io/Mooncake/design/hicache-design.html)
* [HiCache System Design and Optimization](https://docs.sglang.io/advanced_features/hicache_design.html)
* [SGLang HiCache with Mooncake Backend Benchmark](https://kvcache-ai.github.io/Mooncake/performance/sglang-hicache-benchmark-results-v1.html)

## About Mooncake

Mooncake aims to enhance the inference efficiency of large language models (LLMs), especially in slow object storage environments, by constructing a multi-level caching pool on high-speed interconnected DRAM/SSD resources. Compared to traditional caching systems, Mooncake utilizes (GPUDirect) RDMA technology to transfer data directly in a zero-copy manner, while maximizing the use of multi-NIC resources on a single machine.

For more details about Mooncake, please refer to [Mooncake project](https://github.com/kvcache-ai/Mooncake) and [Mooncake documents](https://kvcache-ai.github.io/Mooncake/).

### Mooncake & SGLang HiCache

Mooncake serves as a high-performance L3 storage backend for SGLang HiCache, enabling distributed KV cache storage across multiple servers with RDMA-accelerated data transfer. This integration addresses the capacity limitations of traditional GPU-only or GPU+CPU caching by providing virtually unlimited cache storage through a distributed memory pool.

When a cache miss occurs in L1 and L2, HiCache automatically fetches the required KV cache from Mooncake's distributed memory pool. The system uses intelligent prefetching strategies to minimize latency, and utilize RDMA technology and zero-copy technique to ensure high-bandwidth, low-latency data transfer between SGLang instances and Mooncake storage nodes.

**Key Advantages:**

- **Scalable Capacity**: Aggregate memory across entire clusters into large distributed pools.
- **Cache Sharing**: KV caches can be shared by all SGLang instances in the cluster.
- **RDMA Acceleration**: Direct memory access eliminates CPU overhead and reduces latency.
- **Zero Copy**: Direct data transfer between L2 and Mooncake without intermediate copying, maximizing throughput.
- **Fault Tolerance**: Distributed architecture provides resilience against individual node failures.

This integration is particularly valuable for production deployments involving long-context models, multi-turn conversations, and high-throughput serving scenarios where traditional caching approaches become capacity-constrained.

### Decode context parallelism (DCP)

Mooncake L3 supports DCP for one materialized MLA KV pool and optional KDA
state, using `layer_first`, `page_first`, or `page_first_direct`. GQA/MHA, other
host pools, split KV buffers, and separate KV scale buffers are not supported
with DCP.

DCP keys separate TP/DCP/PP/CP sizes and logical page sizes. With TP=4/DCP=2,
ranks 0 and 1 write two shards per page; ranks 2 and 3 read those same objects.
Use matching model settings. KV format and host layout are not yet in the keys;
use different `extra_backend_tag` values when these differ.

### Request ingress during forward (direct linker)

With `SGLANG_MOONCAKE_FORWARD_INGRESS=1` and
`--mooncake-enable-waiting-queue-dfs-prefetch`, ordinary generation requests
entering the waiting queue (or PD prefill bootstrap queue) probe the prefix and
submit native session prefetch when a hit and available prefetch quota permit.
This early lookup requires PP=1, normal serving or PD prefill, and agreement
across all ranks. Session and pre-aborted requests skip the early lookup. For supported
configurations, the scheduler also receives ordinary text generation
requests while the current model forward runs on a dedicated thread. Device KV
allocation and request admission still happen at the normal scheduling boundary.

`SGLANG_MOONCAKE_FORWARD_INGRESS` defaults to `1`. Set it before server startup
to A/B the entire scheduler migration:

```bash
export SGLANG_MOONCAKE_FORWARD_INGRESS=0  # 1 to enable
```

`0` disables both the new queue-entry prefix lookup/prefetch and forward-time
reception. Generation uses the original model-worker call on the scheduler
thread, with no ingress executor, extra process groups, polling, or stream
fences. Existing lookup-triggered session prefetch at normal scheduling remains
controlled by its original CLI option. The only added synchronization in this
mode is one startup agreement across ranks, so mismatched switches cannot
deadlock group creation. Metrics added separately are independent of this switch.

Forward-time reception supports both overlap and non-overlap scheduling, including
DSPARK with overlap enabled (for example TP8/DCP8 Kimi-K3). It requires the
Mooncake direct linker, native session prefetch, FCFS, PP=1, and normal serving
or PD prefill on CUDA or CPU. It is disabled with speculative algorithms other
than DSPARK, PD multiplexing, KV
canary, encoder receivers, colocated input blocking, or scripted runtime hooks.
All ranks agree on the switch at startup; an ineligible rank disables it for
the whole instance. Control, multimodal, session, LoRA, beam, embedding-override,
and constrained-generation requests replay in order after forward completes.
DSPARK publication stays on the model thread; its grammar barrier runs on the
scheduler thread. Overlap retains its existing result queue, sampling, and WAR
barrier without adding a whole-forward GPU wait to the scheduler stream.

## Install Mooncake

**Method 1: with pip**

```bash
pip install mooncake-transfer-engine
```

**Method 2: from source**

Clone Mooncake project:

```bash
git clone https://github.com/kvcache-ai/Mooncake --recursive
```

Install dependencies:

```bash
cd Mooncake
bash dependencies.sh
```

Build the project:

```bash
mkdir build
cd build
cmake ..
make -j
```

Install Mooncake:

```bash
sudo make install
```

For more details, please refer to [Mooncake official installation guide](https://kvcache-ai.github.io/Mooncake/getting_started/build.html).

## Deployment

**Mooncake** is a distributed system that efficiently aggregates memory resources across multiple servers. It can also be deployed on a single server for simpler setups.

When integrated with **SGLang**, the system conceptually consists of four key components: `the master service`, `metadata service` (Optional), `store service`  (Optional), and the `SGLang server`. Among them, the `master service` and `metadata service` are responsible for object and metadata maintenance. The `store service` manages a contiguous memory segment that contributes to the distributed KV cache, making its memory accessible to both local and remote `SGLang servers`. Data transfer occurs directly between the `store service` and `SGLang servers`, bypassing the `master service`.

### Single Server Deployment

**Launch Mooncake `metadata service` (Optional):**

```bash
python -m mooncake.http_metadata_server
```

This service is responsible for centralized metadata management including internal connection status and related metadata.

Deployment of the `metadata service` can be skipped in the following cases:
* Mooncake supports non-centralized metadata management via a P2P handshake mechanism to exchange metadata. When using this mode, deployment of the `metadata service` can be skipped.
* Mooncake also supports embedding `mededata service` into `master service`. In this case, only the `master service` needs to be started.

**Launch Mooncake `master service`:**

The `master service` orchestrates the logical storage space pool across the entire cluster, managing KV cache space allocation and eviction.

To start `mooncake_master`:

```bash
mooncake_master --eviction_high_watermark_ratio=0.95
```

To start `mooncake_master` with embedded `metadata service` (so that a separate `metadata service` deployment can be skipped):

```bash
mooncake_master --enable_http_metadata_server=true --http_metadata_server_port=8080 --eviction_high_watermark_ratio=0.95
```

**Understanding `eviction_high_watermark_ratio`:**

When a `PutStart` request fails due to insufficient memory, or when the eviction thread detects that space usage has reached the configured high watermark ratio, an eviction task is triggered to free up space by evicting a portion of objects.

Due to memory fragmentation, allocation failures may occur even when memory usage has not yet reached 100%. The actual threshold depends on the workload. This [benchmark document](https://kvcache-ai.github.io/Mooncake/performance/allocator-benchmark-result.html) provides memory allocation efficiency results under different scenarios. if excessive allocation failures are observed, consider lowering this parameter accordingly.

**Launch Mooncake `store service` (Optional):**

First, create and save a configuration file in JSON format. For example:

```json
{
    "local_hostname": "localhost",
    "metadata_server": "http://127.0.0.1:8080/metadata",
    "master_server_address": "127.0.0.1:50051",
    "protocol": "rdma",
    "device_name": "",
    "global_segment_size": "4gb",
    "local_buffer_size": 0
}
```

Note: If the `metadata service` is not deployed, set this field to:

```json
    "metadata_server": "P2PHANDSHAKE",
```

Then start the `store service`:

```bash
python -m mooncake.mooncake_store_service --config=[config_path] --port=8081
```

Mooncake `store service` configuration can also be provided via environment variables:

```bash
MOONCAKE_LOCAL_HOSTNAME="localhost" \
MOONCAKE_TE_META_DATA_SERVER="http://127.0.0.1:8080/metadata" \
MOONCAKE_MASTER="127.0.0.1:50051" \
MOONCAKE_PROTOCOL="rdma" \
MOONCAKE_DEVICE="" \
MOONCAKE_GLOBAL_SEGMENT_SIZE="4gb" \
MOONCAKE_LOCAL_BUFFER_SIZE=0 \
python -m mooncake.mooncake_store_service --port=8081
```

**Parameter Explanation:**

* `local_hostname`, `MOONCAKE_LOCAL_HOSTNAME`: The hostname of the `store service`.
* `metadata_server`, `MOONCAKE_TE_META_DATA_SERVER` : The network address of the `metadata service`. The default port is 8080. If the `metadata service` is not deployed, set this field to: `"metadata_server": "P2PHANDSHAKE"`.
* `master_server_address`, `MOONCAKE_MASTER`: The network address of the `master service`. The default port is 50051.
* `protocol`, `MOONCAKE_PROTOCOL`: The protocol used by Mooncake. Supported values are `"rdma"` or `"tcp"`. For optimal performance, `"rdma"` is recommended.
* `device_name`, `MOONCAKE_DEVICE`: The RDMA devices used by Mooncake. This field can usually be left empty, as Mooncake automatically discovers available NICs by default. This parameter is required only when the protocol is set to `"rdma"` **and** a specific set of NICs needs to be used. Example: `"device_name": "mlx5_0,mlx5_1"`. To list available devices, run `ibv_devices`. **Note:** If the environment variable `MC_MS_AUTO_DISC` is set to `1`, any `device_name` or `MOONCAKE_DEVICE` configuration will be overridden, and Mooncake will switch to auto-discovery mode.
  - For tensor parallel deployments where different ranks should use different devices, you can specify device configurations using JSON format:
    ```json
    {
    "device_name": "{0: \"ib0,ib1\", 1: \"ib2,ib3\", 2: \"ib4,ib5\"}"
    }
    ```
  - Or in environment variables:
    ```bash
    MOONCAKE_DEVICE="{\"0\": \"ib0,ib1\", \"1\": \"ib2,ib3\", \"2\": \"ib4,ib5\"}"
    ```
* `global_segment_size`, `MOONCAKE_GLOBAL_SEGMENT_SIZE`: The amount of memory contributed to the global memory pool. Accepts either bytes (integer) or a string with the `gb` suffix, e.g., `"4294967296"` or `"4gb"`. A larger value allows Mooncake to cache more KV tensors.
* `local_buffer_size`, `MOONCAKE_LOCAL_BUFFER_SIZE`: Local buffer is used to do request operations such as `Get` or `Put`. In this case, it is set to 0 because the instance functions solely as a storage server, contributing memory to the global pool without issuing any request operations.

**Important: Understanding Global Segment Size**

`global_segment_size` and `MOONCAKE_GLOBAL_SEGMENT_SIZE`: This parameter specifies the amount of memory each instance contributes to the distributed memory pool. The total memory available for KV cache storage across the cluster is the sum of the memory contributed by all instances.

Adjust this value according to system’s available memory and expected cache requirements.

Note: If `MOONCAKE_GLOBAL_SEGMENT_SIZE` is set to a non-zero value when starting the `SGLang server`, launching the `store service` can be skipped. In this case, the `SGLang server` also takes on the role of the `store service`, which simplifies deployment but couples the two components together. Users can choose the deployment approach that best fits their needs.

**Start the `SGLang server` with Mooncake enabled:**

There are three ways to configure Mooncake:

1. Via extra configuration passed through sglang parameters
2. Using JSON configuration files
3. Using environment variables

Mooncake loads configuration in the following priority order:

1. If Mooncake-specific options are provided in `--hicache-storage-backend-extra-config`, they are used first.
2. If not, Mooncake checks whether the environment variable `DEFAULT_MOONCAKE_CONFIG_PATH_ENV` is set, and loads the JSON config file from that path.
3. If neither of the above is provided, Mooncake falls back to environment variables.

For multi-node deployments that attach Mooncake at runtime via `PUT /hicache/storage-backend`, omit `local_hostname` from the attach payload and set `MOONCAKE_LOCAL_HOSTNAME` (or `LOCAL_HOSTNAME`) per node before launching SGLang. Each rank resolves `local_hostname` from its own process environment instead of a shared default.

When loading from a JSON config file, `local_hostname` follows the same per-process precedence: `MOONCAKE_LOCAL_HOSTNAME`, then `LOCAL_HOSTNAME`, then the value in the JSON file, then `"localhost"`.

**Using extra-config of sglang arguments to configure Mooncake**

```bash
python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --model-path [model_path] \
    --hicache-storage-backend-extra-config '{"master_server_address": "127.0.0.1:50051", "local_hostname": "localhost", "metadata_server": "http://127.0.0.1:8080/metadata", "global_segment_size": "4gb", "protocol": "rdma", "device_name": "", "tenant_id": "tenant-a"}'
```

**Using JSON file to configure Mooncake**

SGLang server can load Mooncake config from `SGLANG_HICACHE_MOONCAKE_CONFIG_PATH`.

```bash
export SGLANG_HICACHE_MOONCAKE_CONFIG_PATH=/sgl-workspace/sglang/benchmark/hicache/mooncake_config.json

echo '{
    "local_hostname": "localhost",
    "metadata_server": "http://127.0.0.1:8080/metadata",
    "master_server_address": "127.0.0.1:50051",
    "protocol": "rdma",
    "device_name": "",
    "global_segment_size": "4gb",
    "tenant_id": "tenant-a"
}' > ${SGLANG_HICACHE_MOONCAKE_CONFIG_PATH}

python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --model-path [model_path]
```

**Using env variables to configure Mooncake**

```bash
MOONCAKE_TE_META_DATA_SERVER="http://127.0.0.1:8080/metadata" \
MOONCAKE_MASTER="127.0.0.1:50051" \
MOONCAKE_PROTOCOL="rdma" \
MOONCAKE_DEVICE="" \
MOONCAKE_GLOBAL_SEGMENT_SIZE="4gb" \
MOONCAKE_TENANT_ID="tenant-a" \
python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake\
    --model-path [model_path]
```

**Parameter Explanation:**

The Mooncake parameters used here are essentially the same as those configured for the `store service`.

In particular, for the `global segment size`, if at least one `store service` instance is running, this value can be set to `0`. In this case, the SGLang server will not contribute any memory to the system. Note that KV tensors stored in this contributed memory will be lost when the process exits; however, this will **not** cause any system errors.

**Important:** when `tp > 1`, each Tensor Parallel (TP) rank launches its own Mooncake backend instance and contributes `1/global_segment_size` memory. Therefore, the total memory consumption equals `global segment size`.

**Tenant Isolation (`tenant_id`):**

When `tenant_id` is set, SGLang forwards it to `MooncakeDistributedStore.setup(..., tenant_id=...)`. Producers and consumers that should share HiCache data must use the same `tenant_id`.

You can configure it through `tenant_id` in `--hicache-storage-backend-extra-config`, `tenant_id` in the JSON config file, or `MOONCAKE_TENANT_ID`.

> **Note:** strict isolation between tenants requires a Mooncake master started with `--enable_multi_tenants=true` and a tenant quota policy that explicitly registers each tenant. When strict multi-tenant mode is disabled, Mooncake ignores request tenant IDs for object placement and all objects use the `default` namespace. Non-default `tenant_id` also requires a Mooncake version that supports the `tenant_id` parameter in `MooncakeDistributedStore.setup()`. In `standalone_storage` mode, start the external `mooncake_client` with the matching `--tenant_id` because that process owns the real Mooncake client.

**SSD Offload (`enable_ssd_offload`):**

When `enable_ssd_offload` is set to `true`, SGLang will request that Mooncake enable SSD offloading for the KV cache. This allows Mooncake to spill overflow data from DRAM to local SSDs, effectively expanding the available L3 cache capacity.

If you need to explicitly control the SSD spill directory, set `ssd_offload_path` or the `MOONCAKE_OFFLOAD_FILE_STORAGE_PATH` environment variable. SGLang forwards this value to `MooncakeDistributedStore.setup(..., ssd_offload_path=...)`, while other SSD offload tuning parameters continue to be read directly by the Mooncake C++ library.

You can enable it in any of the three supported configuration methods:

- **Via `--hicache-storage-backend-extra-config`:**
  ```bash
  python -m sglang.launch_server \
      --enable-hierarchical-cache \
      --hicache-storage-backend mooncake \
      --model-path [model_path] \
      --hicache-storage-backend-extra-config '{"master_server_address": "127.0.0.1:50051", "enable_ssd_offload": true, "ssd_offload_path": "/mnt/mooncake-ssd"}'
  ```

- **Via JSON config file (`SGLANG_HICACHE_MOONCAKE_CONFIG_PATH`):**
  ```json
  {
      "master_server_address": "127.0.0.1:50051",
      "enable_ssd_offload": true,
      "ssd_offload_path": "/mnt/mooncake-ssd"
  }
  ```

- **Via environment variable:**
  ```bash
  MOONCAKE_MASTER="127.0.0.1:50051" \
  MOONCAKE_ENABLE_SSD_OFFLOAD=1 \
    MOONCAKE_OFFLOAD_FILE_STORAGE_PATH="/mnt/mooncake-ssd" \
  python -m sglang.launch_server \
      --enable-hierarchical-cache \
      --hicache-storage-backend mooncake \
      --model-path [model_path]
  ```

> **Note:** `enable_ssd_offload` requires a Mooncake version that supports the `enable_ssd_offload` parameter in `MooncakeDistributedStore.setup()`. If the installed version does not support it, SGLang will automatically fall back to the old behavior and print a warning.

**Mooncake Group Semantics (`enable_group_semantics`):**

When `enable_group_semantics` is set to `true`, SGLang passes Mooncake `group_ids` for physical objects derived from the same logical HiCache page. This allows Mooncake to apply group-aware metadata routing, lease refresh, and eviction behavior to related KV objects such as MHA K/V pairs, split-head shards, MLA objects, and supported sidecar objects.

This option is disabled by default. It requires a Mooncake version that exposes `ReplicateConfig.group_ids`. If the installed Mooncake package does not support it, SGLang automatically falls back to the existing write path and prints a warning.

Example:

```bash
python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --model-path [model_path] \
    --hicache-storage-backend-extra-config '{"master_server_address": "127.0.0.1:50051", "enable_group_semantics": true}'
```

**HiCache Related Parameters for SGLang Server**

For a comprehensive overview of HiCache-related parameters, please refer to [this document](https://docs.sglang.io/advanced_features/hicache_design.html#related-parameters).


Note that, for `--hicache-mem-layout {layer_first,page_first,page_first_direct}`,
the regular Mooncake backend path still uses `page_first` or `page_first_direct`.
When HiSparse provides an MLA host KV pool or DeepSeek V4 C4 side pool with
layer-first page metadata, Mooncake Store uses Mooncake's multi-buffer zero-copy
APIs (`batch_put_from_multi_buffers` / `batch_get_into_multi_buffers`) to store
each logical page across its per-layer buffers.

### Distributed Deployment

Distributed deployment of Mooncake is straightforward. Similar to the single-node setup, start one `metadata service` and one `master service` for this cluster. Then start a `store service` on each server.

Mooncake also supports high availability mode. This mode enhances fault tolerance by running the `master service` as a cluster of multiple master nodes coordinated through an `etcd` cluster. The master nodes use `etcd` to elect a leader, which is responsible for handling client requests. For more details about how to deploy in this mode, please refer to our [documents](https://kvcache-ai.github.io/Mooncake/).

### Deployment with Dummy Client (Experimental)

In addition to the standard deployment where SGLang acts as a full Mooncake node, you can use the **Dummy Client** mode. In this mode, SGLang connects to a local **Mooncake Store Service** (Real Client) via RPC/IPC. This decouples the SGLang process from the heavy RDMA and memory management, potentially improving stability and allowing the cache to persist even if the SGLang process restarts.

**Architecture:**
* **Mooncake Master**: Manages the cluster topology (same as standard).
* **Mooncake Store Service (Real Client)**: Manages the actual memory pool and RDMA connections. Must be running locally.
* **SGLang Server (Dummy Client)**: Connects to the local Store Service to access the cache.

#### 1. Launch Services (Master & Store)

First, start the `master service` and the `store service`. The `store service` acts as the Real Client.

**Start Master:**
```bash
mooncake_master --eviction_high_watermark_ratio=0.95
```

**Start Store Service (Real Client):** Crucially, the default port (50052) is used for internal RPC, which the Dummy Client will connect to.
```bash
mooncake_client --global_segment_size=4GB
```

**Parameter Explanation:**

- **`host`**: (string, default: "0.0.0.0"): The hostname of the client.

- **`port`**: (int, default: 50052): The port number the client service listens on.

- **`global_segment_size`**: (string, default: "4GB"): The size of the global segment to be allocated by the client.

- **`master_server_address`**: (string, default: "localhost:50051"): The address of the Master Service.

- **`metadata_server`**: (string, default: "http://localhost:8080/metadata"): The address of the metadata service.

- **`protocol`**: (string, default: "tcp"): The protocol used by the Transfer Engine.

- **`device_name`**: (string, default: ""): The device name used by the Transfer Engine.

- **`threads`**: (int, default: 1): The number of threads used by the client.

#### 2. Launch SGLang (Dummy Client)
Configure SGLang to connect to the Real Client using the client_server_address parameter.

**Using extra-config of sglang arguments to configure Mooncake**

```bash
python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --model-path [model_path] \
    --hicache-storage-backend-extra-config '{"standalone_storage": true, "client_server_address": "127.0.0.1:50052"}'
```

**Using JSON file to configure Mooncake**

SGLang server can load Mooncake config from `SGLANG_HICACHE_MOONCAKE_CONFIG_PATH`.

```bash
export SGLANG_HICACHE_MOONCAKE_CONFIG_PATH=/sgl-workspace/sglang/benchmark/hicache/mooncake_config.json

echo '{
    "standalone_storage": true,
    "client_server_address": "127.0.0.1:50052"
}' > ${SGLANG_HICACHE_MOONCAKE_CONFIG_PATH}

python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --model-path [model_path]
```

**Using env variables to configure Mooncake**

```bash
MOONCAKE_STANDALONE_STORAGE=1
MOONCAKE_CLIENT="127.0.0.1:50052"
python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --model-path [model_path]
```

### Prefill/Decode Disaggregation

In **PD disaggregation**, the configurations for the `metadata service`, `mooncake master`, and the optional `store service` remain the same as described above. The difference is that SGLang introduces three distinct roles: `prefill worker`, `decode worker`, and `router`.

Among these, the `prefill worker` supports enabling **HiCache**. To run with PD disaggregation, start from the [PD configuration](https://kvcache-ai.github.io/Mooncake/getting_started/examples/sglang-integration-v1.html), and add the HiCache-related parameters (as previously described for the `SGLang server`) to the `prefill worker`.

In the example below, one `prefill worker`, one `decode worker`, and one `router` are launched. HiCache is enabled on the `prefill worker` to optimize prefill performance.

**Prefill worker**:

```bash
MOONCAKE_TE_META_DATA_SERVER="http://127.0.0.1:8080/metadata" \
MOONCAKE_MASTER=127.0.0.1:50051 \
MOONCAKE_PROTOCOL="rdma" \
MOONCAKE_DEVICE="mlx5_1" \
MOONCAKE_GLOBAL_SEGMENT_SIZE=4294967296 \
python -m sglang.launch_server \
    --model-path [model_path] \
    --page-size 64 \
    --enable-hierarchical-cache \
    --hicache-storage-prefetch-policy timeout \
    --hicache-storage-backend mooncake \
    --disaggregation-mode prefill \
    --disaggregation-ib-device "mlx5_1" \
    --base-gpu-id 0 \
    --port 30000
```

**Decode worker**:

```bash
python -m sglang.launch_server \
    --model-path [model_path] \
    --page-size 64 \
    --disaggregation-mode decode \
    --disaggregation-ib-device "mlx5_1" \
    --base-gpu-id 1 \
    --port 30001
```

**Router**:

```bash
python -m sglang_router.launch_router \
    --pd-disaggregation \
    --prefill "http://127.0.0.1:30000" \
    --decode "http://127.0.0.1:30001" \
    --host 0.0.0.0 \
    --port 8000
```

## Direct-linker waiting-queue prefetch metrics

Enable `--enable-metrics` and `--mooncake-enable-waiting-queue-dfs-prefetch`
with a Mooncake package that supports `get_client_metrics()`. The embedded
client reporter forwards these metrics to the existing SGLang `/metrics`
endpoint every approximately five seconds. No extra scrape port is required.
Snapshots carry `mooncake_client`, `mooncake_host`, `mooncake_pid`, and
`mooncake_rank`; use `sglang:mooncake_client_up` to check snapshot freshness.
These metrics use the `mooncake_` namespace because that is the reporter's
accepted namespace; they are not exported through Master service aggregation.

| Metric | Meaning |
| --- | --- |
| `mooncake_direct_prefetch_waiting_requests` | Admitted requests retaining sessions, including requests already claimed by the load worker. |
| `mooncake_direct_prefetch_ready_requests` | Unclaimed requests whose native prefetch completed successfully. |
| `mooncake_direct_prefetch_events_total{event}` | Admission, reuse, first load-worker claim, release, and native API/key counters. Select explicit events; do not sum every event as a request total. |
| `mooncake_direct_prefetch_duration_seconds{result}` | Per admitted request: admission to preparation completion, or to cancellation before preparation completes. Includes executor queueing, session startup, and speculative native prefetch. |
| `mooncake_direct_prefetch_ready_lead_seconds` | Preparation completion to first load-worker claim, only for requests already prefetched when claimed. |

Request lifecycle events are `submitted`, `claimed`, `discarded_ready`, and
`claimed_without_ready_prefetch`. Repeated lookup of the same request and key
set increments `reused_requests`, not `submitted`. Admission rejection increments
`not_admitted` and one of `rejected_limit`, `rejected_empty`, or `rejected_closed`;
it is distinct from native arena/read failures (`prefetch_failed_keys` or
`prefetch_errors`). `discarded_ready` counts an unclaimed, successfully prepared
request released by cancellation, replacement, or reset. A shared batch is
still retained until its final owner releases it.

Duration results are:

- `prefetched`: all sessions and requested native prefetch calls succeeded.
  Older native APIs may report an unknown source, so this is not proof of
  physical DFS bytes or later successful GPU consumption.
- `no_prefetch_needed`: all sessions succeeded and their reported sources did
  not need a DFS prefetch call (for example, memory-only hits).
- `session_only`: at least one batch was originally opened by a demand load,
  without a speculative prefetch call; it is not counted as prefetched.
- `failed`: session startup, native prefetch, or any key result failed. A
  speculative read failure still permits the existing normal-read fallback.
- `cancelled`: the request released its speculative ownership before preparation
  completed. Native work may continue; its eventual completion is not counted
  as a second request outcome. A cancellation after preparation retains the
  recorded result and may increment `discarded_ready` instead.

Claim is recorded when the load worker starts processing the request after its
device-ready event, before session acquisition and device copies. It does not
mean that GPU restore succeeded. Claims without a completed successful prefetch
increment `claimed_without_ready_prefetch` and do not add a zero lead sample.
Evaluate this count alongside the lead histogram to avoid observing only the
ready subset. A shared batch completed before a new request was admitted is
treated as immediately ready for that request, with zero preparation duration.

All request counts are **per reporting client/rank**, not deduplicated model
requests: TP/CP/PP workers may report the same logical request, and MLA broadcast
peers may not run a native prefetch. Do not describe their sum as a DP replica
count or end-to-end cache hit rate. Request IDs are never metric labels. The
session-based implementation has no legacy forward-ingress background queue,
so it does not emit `sglang:waiting_queue_prefetch_scheduler_events_total`.
Use explicit admission/reuse/rejection events for its queue diagnostics.
Histograms use process-local buckets and a private collector registry only when
the embedded reporter is enabled. They never write Prometheus multiprocess mmap
files, so the HTTP multiprocess collector cannot export a second unlabeled copy;
metrics do not change native session ownership, admission, or read fallback.

## Troubleshooting

**RDMA Registration Failure:**

* In some environments, RDMA registration may require root privileges. In this case, try running the program as root.
* In certain environments (e.g., eRDMA), there is an upper limit on the total amount of RDMA memory that can be registered. Once this limit is exceeded, registration will fail. To resolve this, you can lower the value of `MOONCAKE_GLOBAL_SEGMENT_SIZE`, or reduce the host memory allocated to HiCache in the `SGLang server` (since this memory is fully registered with RDMA to enable zero-copy).

**HiCache CPU Memory Usage:**

When using HiCache, the default L2 host DRAM (CPU memory) size for KV cache is **2 times** the size of the L1 device memory (GPU memory) for KV cache.

If the model is small but the GPU memory is large — especially in multi-TP (tensor parallel) setups — this may cause the L1 KV cache to become very large, which in turn can consume excessive CPU DRAM.

In such cases, you should manually configure an appropriate L2 cache size based on your hardware. This can be done by setting `--hicache-ratio` or `--hicache-size`.

**More Information:**

Additional troubleshooting information can be found [here](https://kvcache-ai.github.io/Mooncake/troubleshooting/troubleshooting.html).

## DFS health probing

With `MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR=distributed_storage_backend`,
SGLang probes DFS reads and writes independently when the Mooncake package exposes
`probe_dfs_read()`, `probe_dfs_write()` and `set_dfs_access_policy()`.
An explicit `get_capabilities().features.dfs_health=false` disables this feature;
older packages without the complete API retain their existing behavior with a
warning. The B300 L4 package already provides the required native APIs.

DFS access starts disabled before storage warmup, so native memory-only fallback
remains available while DFS health is unknown. Consecutive successes restore each
capability; consecutive failures disable it. Attention CP/TP and PP ranks apply the MIN
of their local policies during cache event polling. Timed-out probe results are
discarded, even if they later succeed. Storage shutdown stops the probe loop.

| CLI option | Environment fallback | Default |
| --- | --- | --- |
| `--mooncake-dfs-health-probe-interval-s` | `SGLANG_MOONCAKE_DFS_HEALTH_PROBE_INTERVAL_S` | 5 seconds |
| `--mooncake-dfs-health-failure-threshold` | `SGLANG_MOONCAKE_DFS_HEALTH_FAILURE_THRESHOLD` | 2 |
| `--mooncake-dfs-health-success-threshold` | `SGLANG_MOONCAKE_DFS_HEALTH_SUCCESS_THRESHOLD` | 2 |
| `--mooncake-dfs-health-probe-timeout-s` | `SGLANG_MOONCAKE_DFS_HEALTH_PROBE_TIMEOUT_S` | 25 seconds |

Values must be positive integers. Explicit health config takes precedence over
CLI values, then environment variables, then defaults. DirectLinker, startup and
runtime HiCache attachment, and decode offload use the same resolver. Read and
write probes have independent states, but effective DFS reads require both to be
available. A write failure disables both access modes; a read failure leaves
writes available.

Real data-I/O timeouts (`-1606` for writes, `-1607` for reads) immediately mark the
corresponding local capability unavailable. BatchGet admission backpressure
(`-1608`) does not disable DFS. Recovery requires fresh successful probes; results
from probes started before a data timeout cannot reopen access. Decode offload
joins the same TP/CP/PP policy consensus. Capability mismatches are rejected
collectively before ranks choose different policy-polling paths.

In coordinated mode, one worker applies the latest native policy and retries
failed updates at the probe interval. Scheduler polling never executes that
native call. A pending update is not confirmation that native access stopped;
the worker must receive a successful reply. Embedded B300 Client updates use
local atomic stores. Standalone RPC builds must also release the GIL in the
native policy binding to avoid blocking Python threads; API availability alone
does not establish this property.

The timeout bounds Python's wait, not the underlying native I/O. Each capability
keeps at most one native probe in flight; if it remains stuck, that capability
stays disabled until the call returns and fresh probes succeed. Shutdown stops
new submissions and refuses detach/reattach while native work remains active.
Retry close after operations drain, or restart the process if they remain stuck.
This port does not cancel/replace native probes or add native `timeout_ms` support.
For explicit DFS-only writes (`memory_replica_num=0, dfs_replica_num>0`), startup
skips the storage data warmup because the initial policy leaves no writable
replica. Probes validate DFS before the effective policy opens it. Requests may
compute without external cache while DFS is disabled; a DFS-only configuration
does not provide MEMORY storage fallback. Configurations with MEMORY replicas
keep the normal data warmup.

## Test Mooncake Store

This test is intended for developers to quickly verify that the MooncakeStore class interfaces are functioning correctly.

First, start the `metadata service` and `master service`. Then run the `test_mooncake_store.py`. 16MB global segments size is enough to run this test.

```bash
MOONCAKE_TE_META_DATA_SERVER="http://127.0.0.1:8080/metadata" \
MOONCAKE_MASTER=127.0.0.1:50051 \
MOONCAKE_PROTOCOL="rdma" \
MOONCAKE_GLOBAL_SEGMENT_SIZE=16777216 \
python3 [path of test_mooncake_store.py]
```

If all tests pass, the message "✅ All tests passed" will be printed at the end.
