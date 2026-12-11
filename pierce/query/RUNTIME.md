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
Worker responses transmit the metrics, and the pairs only on request (`includePairs`). Every query constructs
fresh parameters and temporary buffers; the resident meshes, edges, BVHs, and pipeline are reused.
Failed query budgeting leaves previous successful metrics intact.

Calls must be serialized on one owning thread. Pairs remain at stable addresses
and are destroyed before their pipeline/context. No implicit warmup or eviction
occurs. Pipeline initialization happens on the worker's first Load.

## Worker protocol, versions 3 and 4

Run `pierce_worker [--ptx path/to/mesh_overlap_edges.ptx]`. Send one UTF-8 JSON
object per line on stdin; read one response per request from stdout. Existing
native diagnostics are redirected to stderr, which clients must continuously drain.

The worker accepts version 3 and version 4 on the same process, request by request, and replies in the
version of the request. A version-3 request runs and answers exactly as before version 4 existed. Version 4
adds query options (below); a request without them runs the same native code path as a version-3 query.

Requests contain `version: 3`, a nonempty string `id`, and `command`:

| Command | Additional request fields | Behavior |
| --- | --- | --- |
| `load` | `key`, `mesh1`, `mesh2` | Atomically register a pair, or reuse the same key/paths |
| `query` | `pairHandle`, optional `expectedPairCount`, `collectAllHits`, `includePairs`, `directions` | Query that pair's A/B collections |
| `sweep` | version 4 only: `pairHandle`, `offsets`, optional query fields (see Sweep) | Count one pair's results for many offsets |
| `unload` | `pairHandle` | Remove only that pair |
| `status` | none | Observe registry, counters, memory, and allocation checkpoints |
| `shutdown` | none | Release all resources and exit after replying |

`directions` is `both` (the default, the overlap predicate), `aToB` or `bToA`. A single direction traces only
that side's edge rays against the other side's surfaces and skips the other launch; its pairs are those
that direction finds, a subset of the overlap result. Together the two single-direction results attribute
every overlap pair to the side(s) whose edges found it. A request without `directions` runs both launches,
exactly as before the field existed.

Success replies contain `{ "version": 3, "id": "...", "ok": true, "data": ... }` (with the request's version).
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

With `includePairs`, `data.resultPairs` lists the unique pairs as `[idA, idB]`, A from `mesh1` and B from
`mesh2`, in no particular order.

Recoverable errors have `ok: false`, `code`, an `error` message, and the surviving
status in `data`. Memory errors use `code: "memory_budget_exceeded"` with `details`
containing `stage`, `requiredBytes`, `availableBytes` (after reserve), and
`reservedBytes`. Other request/load errors use `native_error`. Unparseable requests
may have an empty ID. Fatal CUDA/OptiX failures terminate the process; clients must
invalidate every handle. EOF also releases resources and exits.

## Protocol version 4

Requests carry `version: 4`. The commands are those of version 3. Every field of a version-4 request must be
one the command accepts; an unknown field is rejected (`native_error`) instead of being ignored, so a
misspelt option cannot silently run the unrestricted query. A version-3 request that carries a
version-4-only field (`predicate`, `containment`, `offset`, `maskA`, `maskB`, `includeFlags`,
`collectPairHits`, `offsets`) is rejected the same way.

`query` accepts, in addition to the version-3 fields:

| Field | Values | Meaning |
| --- | --- | --- |
| `predicate` | `overlap` (default), `containment`, `intersection` | The join predicate |
| `containment` | `bInA`, `aInB` | Which side must lie inside the other (containment only) |
| `offset` | `[dx, dy, dz]` | Moves A by this vector relative to B before the join, without rebuilding anything |
| `maskA`, `maskB` | base64 bitset | Restricts the join to the selected objects of A or B |
| `includeFlags` | boolean | With `includePairs`, adds `resultFlags` |
| `collectPairHits` | `{objectA, objectB, limit}` | Returns the edge rays and hits between two objects (see Pair hits) |

A field the protocol names but this build cannot run fails with `code: "not_available"` (the request is
validated first). `status.capabilities` lists what this build runs:
`{"predicates": ["overlap", "containment", "intersection"], "containment": true, "directions": true,
"masks": true, "offset": true, "sweep": true, "pairHits": true, "flags": true}`. `containment` (and the two
predicates) need `runtime_containment.ptx` next to `mesh_overlap_edges.ptx`; a build without it reports
`"predicates": ["overlap"], "containment": false` and answers those predicates with `not_available`.
`status.protocolVersions` is `[3, 4]`. Both appear in version-4 replies only.

`resultFlags` holds one integer per pair, in `resultPairs` order: bit 1 = found from A's edges, 2 = from B's
edges, 4 = A inside B, 8 = B inside A. A query never sets bits 1 and 2: they come from the two
single-direction queries (`directions`), which the client runs separately so the overlap query keeps its
code path. Bits 4 and 8 are set on the inside pairs of the containment and intersection predicates (see
Containment and intersection); overlap sets no bits.

In version-4 replies, a pair's non-null `lastResult` also has:

| Field | Meaning |
| --- | --- |
| `predicate` | The predicate the query ran |
| `containment` | Containment and intersection only: the test's counts and times (see Containment and intersection) |
| `containmentAmbiguous`, `containmentOverflow` | Containment and intersection only: ambiguous pairs and overflowed containees, summed over the tested directions |
| `directions` | `both`, `aToB` or `bToA` |
| `program` | `plain` (the unrestricted program) or `extended` (a restricted query, see Masks) |
| `selectedObjects` | `[a, b]`: objects selected on each side (the dataset's object count without a mask) |
| `sourceSelection` | `[aToB, bToA]`: `all`, `list` or `mask`, how each direction picked its source edges (see Masks) |
| `offset` | `[dx, dy, dz]`: the move the query applied, as float32 values written to read back exactly, `[0, 0, 0]` without one |
| `activeEdges` | `[a, b]`: edges that traced a ray from A (against B) and from B (against A); 0 for a direction not traced |
| `rawHitsByDirection` | `[a, b]` raw hits per direction, when a single direction was traced; `null` for `both` |

`phaseTimingsUs` gains `masks` (0 without masks) and `containment` (0 for an overlap query). Each dataset in
`datasets` gains `objectCount` and `containment` (null until a containment or intersection query has used the
dataset), and `status` gains `containmentGpuBytes`.

Both directions share one set of raw-hit counters, so a `both` query reports only their sum (`rawHitCount`);
splitting them would add work to the plain query. The per-direction counts come from the single-direction
queries.

### Offset

`offset: [dx, dy, dz]` answers the join as if A were translated by that vector (B stays). Nothing is rebuilt
or uploaded: A's edge rays start at their stored endpoints plus the offset and are traced against B's BVH, and
B's edge rays start at their endpoints minus the offset against A's BVH. The addition is float32, on the
device. To move B by v instead, send `-v`. The grid estimate (`estimatedPairCount`) ignores the move; for a
moved query, size the table yourself (`expectedPairCount`) or accept regrows (`hashAttempts`). In the extended
program an attempt that overflows the table stops inserting, so a regrow costs about one more trace; the plain
program keeps probing until its launch ends.

A query with a nonzero offset runs the extended program (see Masks) in both directions; `[0, 0, 0]` is no move
and runs the plain program. Offsets combine with masks and `directions`.

The result equals the plain query on a copy of A translated by the offset, except for pairs whose surfaces lie
within float32 rounding of contact: the moved rays and a translated copy round differently (A's edges match a
translated copy bit for bit, B's edges against unmoved A do not). `pierce_runtime_verify` checks this equality
away from contact.

### Sweep

`sweep` (version 4 only) answers one pair for many offsets in one request and returns a pair count per offset,
not the pairs. It takes `pairHandle` and `offsets`, 1 to 1024 entries of `[dx, dy, dz]` (each read like a
query's `offset`), plus the query fields `expectedPairCount`, `collectAllHits`, `directions`, `predicate`
(`overlap` only: containment and intersection fail with `not_available`), `maskA` and `maskB`. Each count
equals the `resultCount` of a query with that offset and the same fields.

A sweep saves the work that does not change between offsets. The masks are uploaded and the source edges
selected once. One hash table, with its counters and output buffer, serves every offset and is cleared
between them. The grid estimate is computed by the pair's first sweep and reused by its later ones (a query
still computes its own every time). The table is sized for `expectedPairCount`, or else the estimate, which
ignores masks and moves. An offset that overflows the table regrows it, and the larger table is kept for the
offsets after it.

The reply's `data` is the status snapshot with an added `sweep`:

| Field | Meaning |
| --- | --- |
| `sweepUs` | The whole command, from its start to the last count: estimate, masks, allocation and every offset |
| `estimationUs`, `estimateCached` | The grid estimate's time, or 0 and `true` when an earlier sweep of the pair computed it |
| `masksUs` | Uploading the masks and selecting the source edges, once (0 without masks) |
| `estimatedPairCount`, `sizedPairCount` | The grid estimate, and the pair count the table was first sized for |
| `predicate`, `directions`, `selectedObjects`, `activeEdges`, `sourceSelection` | As in `lastResult` |
| `points` | One entry per offset, in request order (below) |

| Point field | Meaning |
| --- | --- |
| `offset` | The offset, as float32 values written to read back exactly |
| `resultCount` | Unique pairs found with A moved by the offset |
| `queryUs` | From the offset's start to its count on the host: clearing the table, the traces, any regrow, counting |
| `traceUs` | The traces within `queryUs` |
| `hashAttempts` | 1, or more when this offset regrew the table |
| `sizedPairCount` | The pair count the table was sized for when this offset started: the sweep's sizing, or, after a regrow at an earlier offset, half the grown table's slots |
| `hashTableBytes` | The table's size after this offset |
| `program` | `plain` for a zero offset without masks, otherwise `extended` |

A point's `queryUs` is not a query's `queryExecutionUs`: a query also estimates, allocates its table and
downloads its pairs. A sweep changes no pair's `lastResult` or `completedQueries`.

### Pair hits

`collectPairHits: {objectA, objectB, limit}` shows how the join finds one pair: it runs the query restricted
to object `objectA` of A and `objectB` of B (do not send masks with it) and records every hit between them.
`limit` (default 10000, at most 1000000) caps the hits kept; all hits are counted. It always collects all hits
(the any-hit path, as `collectAllHits`), runs the extended program, and combines with `offset` and
`directions`. Its time is that of a restricted query plus writing the hits; it is a diagnostic, not a timed
join. The reply's `data` gains `pairHits`:

| Field | Meaning |
| --- | --- |
| `objectA`, `objectB`, `limit` | As requested |
| `hitCount`, `truncated` | Every hit counted; `truncated` when more than `limit` hits were found |
| `raysA`, `raysB` | Each traced edge of the object as `[edge, x0, y0, z0, x1, y1, z1]` (dataset edge index, then its endpoints), in ascending edge order; empty for a direction not traced |
| `hits` | Each hit as `[direction, edge, triangle, t, ax, ay, az, bx, by, bz, cx, cy, cz]`, in no particular order |

Coordinates are in the frame where A is moved by the offset and B stays: A's rays and the triangles of A that
B's edges hit are moved, B's are not. In a hit, `direction` is 0 for an edge of A crossing a triangle of B and
1 for an edge of B crossing a triangle of A; `edge` indexes the source side's edges (as in its rays), `triangle`
the target dataset's triangles, and `a`, `b`, `c` are that triangle's vertices. `t` is the distance from the
edge's start to the crossing, so the crossing is `start + t * (end - start) / |end - start|`. `hitCount`
equals the query's `rawHitCount`. The pair itself is in `resultPairs` (with `includePairs`): `[objectA,
objectB]` when the join finds it, nothing otherwise, and then there are no hits.

### Containment and intersection

`predicate: "containment"` returns the pairs in which one object lies inside the other without their surfaces
crossing: with `containment: "bInA"` (the default) an object of B inside one of A, with `"aInB"` an object of A
inside one of B. Pairs are `[a, b]` either way. `predicate: "intersection"` returns the overlap pairs and the
inside pairs of both directions, the pairs whose solids share a point. Both trace the two overlap directions
(send no `directions`), combine with `maskA`, `maskB`, `offset`, `expectedPairCount` and `collectAllHits`, and
do not combine with `collectPairHits`.

The worker's test is its own, in `runtime_containment.cu`. The `pierce_containment` CLI keeps its test (one +Z
parity ray from the first vertex of each B object) unchanged, because the paper's benchmarks run it.

- **Overlap first.** The query runs the overlap join exactly as an overlap query with the same fields. In the
  attempt whose hash table did not overflow (after any regrow), and before that table is freed, it tests
  containment and looks every candidate pair up in that table: a pair whose surfaces cross is an overlap pair,
  never a containment pair. The lookup probes as far as an insert can (5000 slots), so it is exact.
- **Containers must be closed and consistently wound.** Every edge of the object's triangles must be used as
  often in one direction as in the other, after welding vertices at equal positions. Only then is the winding
  number of a point well defined. Other objects (an open wall surface, a skin side) cannot contain anything: they
  are skipped and counted (`containersSkipped`). In the demo bundle (741732c2, checked with numpy on the
  `.pre` files), 1,360 of 1,362 structure objects and 13,988 of 15,053 architecture objects qualify, and so do
  all 1,284 openings; no skin object does.
- **Three sample points per containee.** These are the centroids of three of the object's larger triangles,
  chosen far apart, each moved into the object by about 1e-4 of its box diagonal (against the outward normal
  of a closed object, towards its box centre otherwise; at most a quarter of its thinnest box extent). Moving
  in keeps a point off a surface that the containee shares with a container: a box flush on a wall is tested
  from just inside the box, and that point is outside the wall.
- **Signed crossings along one skewed direction.** From each point one ray goes along a fixed direction,
  (0.4163, 0.5419, 0.7302) normalised, which no axis-aligned face or edge is parallel to. Each crossed triangle
  adds +1 or -1 (front or back face) to the crossed container's count for that point, which gives the point's
  winding number. A point is inside a container when the number is nonzero. That holds in either winding
  orientation, and also where overlapping shells of one object are counted twice. Only containers whose box
  strictly contains the point are counted.
- **Inside or ambiguous.** A pair is inside when all three points are inside and ambiguous when some are and
  some are not. Ambiguous pairs are not in the result; they are counted (`ambiguous`) and listed in
  `ambiguousPairs`. An offset moves the points (B's by -offset against A, A's by +offset against B). Masks
  select the containees on one side and the containers on the other.
- **Slots.** One thread per containee holds up to 64 candidate containers. Containees with more are rerun with
  512 (`reruns`). Those with even more are counted (`overflow`) and their pairs are missing.

The reply:

| Field | Meaning |
| --- | --- |
| `resultPairs` | Containment: the inside pairs, ascending. Intersection: the overlap pairs (in the order an overlap query returns them), then the inside pairs, ascending |
| `resultFlags` | With `includeFlags`: 0 for an overlap pair, 8 for B inside A, 4 for A inside B (12 for both: coincident objects) |
| `ambiguousPairs` | With `includePairs`: `[a, b, flag]` per ambiguous pair, `flag` the direction tested (4 or 8) |
| `lastResult.containment.direction` | `bInA` or `aInB` (containment), `both` (intersection) |
| `lastResult.containment.overlapPairCount` | The overlap pairs the query found (in the result only for intersection) |
| `lastResult.containment.setupUs` | Building the containment pipeline and the datasets' containment data before the timer started; 0 once both exist |
| `lastResult.containment.bInA`, `.aInB` | Per tested direction (null otherwise): `containees` (selected, with triangles), `containers` (selected and closed), `containersSkipped` (selected, with triangles, not closed), `inside`, `ambiguous`, `reruns`, `overflow`, `us` |

`resultCount` counts the result pairs. `phaseTimingsUs.containment` (all tested directions) lies inside
`queryExecutionUs` and `benchmarkPhaseSumUs`; `setupUs` does not.

The containment data of a dataset (per object: a closed flag, a box and three sample points, 61 bytes) is built
on the host from the uploaded mesh the first time a containment or intersection query uses the dataset. It is
budget-checked as stage `containment_data`, reported in `datasets[].containment` (`gpuBytes`, `buildUs`,
`objectsWithTriangles`, `closedObjects`) and in `containmentGpuBytes`, and is not part of `allocatedBytes` or
`datasetGpuBytes`. Launches cover at most 16,384 containees (2,048 in the rerun); their slots, output and
counters are budget-checked as stage `query_containment` and freed after the query.

Cost, measured on the demo bundle at `c1d3c26` (RTX 5070 Laptop, 2026-12-11, median of 5 runs per cell):

- **Per query.** The containment test adds 1.0–5.6 ms to a query (`phaseTimingsUs.containment` of an
  intersection query, both directions). An intersection query takes 4.3–13.0 ms where the overlap query takes
  2.6–8.7 ms. A plain overlap query is unaffected: the A8 gate passed on all 15 cells.
- **Once per dataset.** Building a dataset's containment data took 2.1 ms (openings) to 2.9 s (ventilation,
  11,406 objects), on the host. The seven datasets hold 4.3 MB of it, next to 3.97 GB of dataset buffers.
- **Warm-up.** The first containment or intersection query on a dataset pays this as `setupUs`, outside its
  timer. Warm up with one intersection query per pair before timing.

On the 15 cells, every inside pair agreed with an independent check: numpy winding numbers of the containee's
vertices against the container, on every pair whose boxes nest. No pair was ambiguous and no containee was
rerun.

### Masks

`maskA` and `maskB` restrict a query to selected objects of A and B. A mask is the base64 encoding of a byte
string in which object `o` is bit `o % 8` of byte `o // 8` (numpy: `packbits(selected, bitorder="little")`).
It must have at least `ceil(objectCount / 8)` bytes for its dataset (`datasets[].objectCount` in status);
bits at or past `objectCount` are ignored. Objects are the dataset's object ids `0 .. objectCount - 1`; an id
with no triangles (an empty skin side, say) can be selected and simply finds nothing. Masks are uploaded with
every query (a few KB); nothing is cached between queries.

The result of a masked query equals the unmasked result filtered to pairs whose A object is selected in
`maskA` and whose B object is selected in `maskB`, exactly: both directions apply both masks.

- **Source masks skip rays.** A's edges trace only from selected A objects, B's only from selected B objects.
  At load the worker counts each object's edges (the object -> edges index, kept on the host, not GPU memory);
  `activeEdges` sums those counts over the selection. A selection with fewer than half of its side's edges is
  compacted on the device into a list of edge indices in their stored, spatial order, and the launch covers
  only those (`sourceSelection: "list"`); this costs one pass over that side's edges (about 1–2.5 ms on the
  10–23 million edges of a services discipline, RTX 5070 Laptop) plus a temporary list. A denser selection
  launches every edge and returns before tracing on unselected ones (`"mask"`), which costs no list.
- **Target masks only filter hits.** A hit on an unselected target object is ignored without being inserted
  or counted in `rawHitCount`, but traversal has already visited those triangles: a target mask does not prune
  the BVH, and a query restricted on its target side is not proportionally faster.
- A mask that selects every object of its side counts as no mask. With no restricting mask (and no offset), the
  query runs the plain program, exactly as an unmasked query. With one, both directions run the extended
  program, a second OptiX pipeline built from the same module whose raygen reads the edge list or source mask
  and applies the offset, and whose any-hit checks the target mask; the plain program's code is unchanged. The
  masks phase (`phaseTimingsUs.masks`, inside `queryExecutionUs` and `benchmarkPhaseSumUs`) covers counting the
  selection, uploading the masks and compacting edge lists.
- The first restricted query of a worker process pays one-time start-up costs: about 0.2 s for the first run of
  the extended program and 0.29 s for the first compacted edge list (`sourceSelection` `list`), measured by the
  explorer's backend at `54a2339` on skins (slabs rated 120 min or more) x ventilation, whose next run took 6 ms.
  Before timing restricted queries, run one with each source selection (`list` and `mask`) untimed.
- A direction with no selected source edge, or no selected target object, cannot find a pair and is not traced
  (its `activeEdges` is 0). `directions` combines with masks.
- Sizing is unchanged: for an unshifted query, the unmasked result's count is an exact upper bound on a masked
  result, so `expectedPairCount` set to it never regrows the table.
- A mask of the wrong length, or text that is not base64, is rejected (`native_error`). The masks, edge
  lists and selection scratch are budget-checked as stage `query_masks` and freed after the query.

## Memory checks

`MemoryBudget` reserves `max(512 MiB, 10% of total CUDA memory)` and supports an
injected `MemoryProvider` for deterministic rejection tests. Upload guards cover
mesh/edge allocations; BVH guards use OptiX's exact reported output and temporary
build sizes. Queries check the estimator buffers, hash table and counters, and
compacted output buffer before allocation (`query_masks`, `query_pair_hits` and `query_containment` for restricted,
pair-hits and containment queries; `containment_data` for a dataset's containment data). Byte
additions/multiplications are checked for overflow.

Allocation checkpoints record stage, requested bytes, and observed device memory.
Status reports device name, total/free/reserved bytes. Explicit accounting excludes
driver/context and internal OptiX allocations; temporary query buffers are zero
between commands. Checkpoints and snapshots are observations, not exact peak GPU
usage. External allocations can race a successful preflight check; unexpected
CUDA allocation errors retain the existing fatal-process behavior.

## Verification

`pierce_runtime_verify a.pre b.pre baseline.csv zero.pre` checks the fixed small
cube workload, 100 full-pair comparisons, single-direction runs whose union equals the full result, masked
queries equal to the filtered full result (source and target masks alone and together, single directions,
a forced regrow, list and bitmask source selection, a full mask running the plain program, an empty mask, a
wrong-sized mask), offsets equal to translated copies away from contact (the cube workload moved back from a
10 km shift; two boxes moved into overlap, short of it and past it, both directions together and apart),
sweeps whose counts equal the single queries (with a regrow at one offset kept for the next, masks, and the
cached estimate), pair hits checked against the files (rays = the objects' edges, each hit's triangle and
vertices, the crossing on its edge and its triangle's plane, hit count = raw hits, a limit, a pair not found,
and B's edges crossing A's moved face), a needle through a slab found from the needle's edges only,
containment and intersection (a box inside a closed box found in both orientations, intersection = overlap and
containment with the flags, an open box skipped and counted, a flush box never inside, masked containees and
containers, offsets equal to translated copies, an inward-wound container, and a forced regrow for every
predicate on the cube workload), reloads, failure paths, underestimated queries that require hash growth, and
zero results.

`pierce_multi_verify small-a small-b large-a large-b small.csv large.csv` checks
100 alternating full-pair comparisons, independent pair lifetimes, exactly four
initial reads/uploads/builds, injected load and query memory-budget
rejections, cleanup/recovery, stale handles, checked arithmetic, and reload cycles.
Global CUDA free-memory checks allow 16 MiB of variation; explicitly owned bytes
must return exactly to prior values. Run the verifiers on an otherwise idle GPU.
Explorer's `python -m backend.verify_gpu` captures CLI baselines and also runs 100
alternating real API/worker queries, recording results and memory observations.
