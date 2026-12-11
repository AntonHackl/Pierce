# Persistent selectivity-estimated overlap runtime

The persistent worker uses the same grid-based estimator as the
`pierce_overlap` CLI. Each query sizes a hash table from the estimate and
traces edges in both directions, inserting unique object pairs during tracing.
The worker grows the table and repeats the hash query if an insertion fails.
A query may pass `expectedPairCount` to size the table for that many pairs
instead; the estimator still runs and reports its value, and the result pairs
are the same either way.
The two-pass implementation remains available through `pierce_overlap_two_pass`.

## Ownership and API

`pierce::QueryRuntime` owns one OptiX context and overlap pipeline, plus a registry
of independently owned `ResidentPair` objects. `loadPair(key, pathA, pathB)` returns
a stable pair reference and an opaque handle. The pair is registered only after
both datasets load, upload, and build successfully. Loading the same key/paths is
idempotent; changing paths under a resident key is rejected. Query and unload use
`queryPair(handle)` and `unloadPair(handle)`. Stale/unknown handles are rejected.

Each pair retains its load measurement, completed-query count, last successful
query metrics, and explicitly owned resident bytes. `RuntimeResult` returns the
full unique object-pair vector plus timings and estimate, raw-hit count, and temporary buffer sizes.
Worker responses transmit only metrics. Every query constructs fresh parameters
and temporary buffers; the resident meshes, edges, BVHs, and pipeline are reused.
Failed query budgeting leaves previous successful metrics intact.

Calls must be serialized on one owning thread. Pairs remain at stable addresses
and are destroyed before their pipeline/context. No implicit warmup or eviction
occurs. Pipeline initialization happens on the worker's first Load.

## Worker protocol, version 3

Run `pierce_worker [--ptx path/to/mesh_overlap_edges.ptx]`. Send one UTF-8 JSON
object per line on stdin; read one response per request from stdout. Existing
native diagnostics are redirected to stderr, which clients must continuously drain.

Requests contain `version: 3`, a nonempty string `id`, and `command`:

| Command | Additional request fields | Behavior |
| --- | --- | --- |
| `load` | `key`, `mesh1`, `mesh2` | Atomically register a pair, or reuse the same key/paths |
| `query` | `pairHandle`, optional `expectedPairCount`, `collectAllHits`, `includePairs`, `directions` | Query that pair's A/B collections |
| `unload` | `pairHandle` | Remove only that pair |
| `status` | none | Observe registry, counters, memory, and allocation checkpoints |
| `shutdown` | none | Release all resources and exit after replying |

`directions` is `both` (the default, the overlap predicate), `aToB` or `bToA`. A single direction traces only
that side's edge rays against the other side's surfaces and skips the other launch; its pairs are those
that direction finds, a subset of the overlap result. Together the two single-direction results attribute
every overlap pair to the side(s) whose edges found it. A request without `directions` runs both launches,
exactly as before the field existed.

Success replies contain `{ "version": 3, "id": "...", "ok": true, "data": ... }`.
Every success includes a complete status snapshot: `pairs`, lifetime lifecycle
counters, `runtimeInitializationUs`, explicitly owned dataset/runtime bytes,
`memory`, and `checkpoints`. Before initialization `memory` is null. After shutdown
pairs are empty and memory is null. Each pair has `key`, `pairHandle`,
`datasetLoadUs`, `datasetGpuBytes`, `completedQueries`, and nullable `lastResult`.
The latter contains `resultCount`, `queryExecutionUs`, `benchmarkPhaseSumUs`,
`estimatedPairCount`, `sizedPairCount` (the count the table was sized for), `rawHitCount`, `hashTableBytes`, `resultBufferBytes`,
and `phaseTimingsUs`. The phase timings report `estimation`, `trace`
(including hash insertion and any retried launches), `compaction`, and
`download` (including host result preparation and aggregation of hit counters).
`benchmarkPhaseSumUs` adds these four timings.

Recoverable errors have `ok: false`, `code`, an `error` message, and the surviving
status in `data`. Memory errors use `code: "memory_budget_exceeded"` with `details`
containing `stage`, `requiredBytes`, `availableBytes` (after reserve), and
`reservedBytes`. Other request/load errors use `native_error`. Unparseable requests
may have an empty ID. Fatal CUDA/OptiX failures terminate the process; clients must
invalidate every handle. EOF also releases resources and exits.

## Memory checks

`MemoryBudget` reserves `max(512 MiB, 10% of total CUDA memory)` and supports an
injected `MemoryProvider` for deterministic rejection tests. Upload guards cover
mesh/edge allocations; BVH guards use OptiX's exact reported output and temporary
build sizes. Queries check the estimator buffers, hash table and counters, and
compacted output buffer before allocation. Byte additions/multiplications are checked for overflow.

Allocation checkpoints record stage, requested bytes, and observed device memory.
Status reports device name, total/free/reserved bytes. Explicit accounting excludes
driver/context and internal OptiX allocations; temporary query buffers are zero
between commands. Checkpoints and snapshots are observations, not exact peak GPU
usage. External allocations can race a successful preflight check; unexpected
CUDA allocation errors retain the existing fatal-process behavior.

## Verification

`pierce_runtime_verify a.pre b.pre baseline.csv zero.pre` checks the fixed small
cube workload, 100 full-pair comparisons, single-direction runs whose union equals the full result, reloads, failure paths, underestimated queries that require hash growth, and zero results.

`pierce_multi_verify small-a small-b large-a large-b small.csv large.csv` checks
100 alternating full-pair comparisons, independent pair lifetimes, exactly four
initial reads/uploads/builds, injected load and query memory-budget
rejections, cleanup/recovery, stale handles, checked arithmetic, and reload cycles.
Global CUDA free-memory checks allow 16 MiB of variation; explicitly owned bytes
must return exactly to prior values. Run the verifiers on an otherwise idle GPU.
Explorer's `python -m backend.verify_gpu` captures CLI baselines and also runs 100
alternating real API/worker queries, recording results and memory observations.
