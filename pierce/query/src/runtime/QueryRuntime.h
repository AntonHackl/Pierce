#pragma once
#include "../optix/OptixContext.h"
#include "../optix/OptixAccelerationStructure.h"
#include "../geometry/PrecomputedEdgeData.h"
#include "../raytracing/MeshOverlapEdgesLauncher.h"
#include "../raytracing/RuntimeContainmentLauncher.h"
#include "ContainmentData.h"
#include "MemoryBudget.h"
#include <filesystem>
#include <memory>
#include <chrono>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace pierce {
struct DatasetVersion {
    std::filesystem::path path;
    std::filesystem::file_time_type modified;
    std::uintmax_t size;
    bool operator==(const DatasetVersion& other) const {
        return path == other.path && modified == other.modified && size == other.size;
    }
};
struct ResidentDataset {
    const DatasetVersion version;
    GeometryData geometry;
    GeometryUploader uploader;
    OptixAccelerationStructure index;
    EdgeMeshData edges;
    Bytes serial = 0;
    long long loadUs = 0;
    // The object -> edges index, kept on the host: objects are 0..objectCount-1, and objectEdgeCounts[o] is the
    // number of edges whose source is object o. The edges themselves stay in their spatial order on the device;
    // a restricted query selects them there. Not GPU memory, so not part of allocatedBytes().
    int objectCount = 0;
    std::vector<int> objectEdgeCounts;
    // Built by the first containment or intersection query that uses the dataset; not part of allocatedBytes().
    std::unique_ptr<ContainmentData> containment;
    ResidentDataset(OptixContext& context, DatasetVersion version, MemoryBudget& budget, bool retainHostGeometry);
    ~ResidentDataset();
    // Exact byte sizes passed to cudaMalloc for each resident buffer.
    Bytes vertexBytes() const;
    Bytes indexBytes() const;
    Bytes triangleObjectBytes() const;
    Bytes edgeEndpointBytes() const;
    Bytes edgeObjectBytes() const;
    Bytes bvhBytes() const { return index.allocatedBytes(); }
    Bytes bvhBuildScratchBytes() const { return index.buildScratchBytes(); }
    size_t allocatedBytes() const;
};
// Which edge rays a query traces: both directions (the overlap predicate), or only A's edges against B's
// surfaces or only B's against A's. The single-direction queries exist to attribute pairs to the side whose
// edges found them; their results are not the overlap predicate on their own.
enum class TraceDirections { Both, AToB, BToA };
// How a restricted direction picks its source edges. A sparse selection (under half of the side's edges) is
// compacted into a list of edge indices, so the launch covers only those edges; a dense one launches every
// edge and returns early on unselected ones, which saves allocating and writing a list of nearly all edges.
enum class SourceSelection { All, List, Mask };
// Selects objects of one dataset: bit o of word o/32 selects object o. It has (objectCount + 31) / 32 words.
using ObjectMask = std::vector<std::uint32_t>;
// What a query returns. Overlap: pairs whose surfaces cross (the join). Containment: pairs where one object lies
// inside the other without crossing it (in one direction). Intersection: both, in both directions.
enum class Predicate { Overlap, Containment, Intersection };
// Which side contains: B's objects inside A's (A are the containers) or A's inside B's.
enum class ContainmentDirection { BInA, AInB };
// Flag bits of a containment or intersection result's pairs (resultFlags).
constexpr unsigned char flagAInsideB = 4, flagBInsideA = 8;
// One tested containment direction of a query.
struct ContainmentStats {
    bool tested = false;
    // Selected containees with triangles (three rays each), selected containers that are closed and consistently
    // wound, and selected objects with triangles that are not (they never contain and are skipped).
    Bytes containees = 0, containers = 0, containersSkipped = 0;
    // Pairs that are not overlap pairs: inside (all three sample points inside), and ambiguous (the points
    // disagree; not in the result). Containees rerun with 512 slots, and those that overflowed even then (their
    // pairs are missing).
    Bytes inside = 0, ambiguous = 0, reruns = 0, overflowed = 0;
    long long us = 0;
};
// A pair-hits query: the join restricted to one object of A and one of B, recording every hit between them.
struct PairHitsRequest {
    int objectA = 0, objectB = 0;
    unsigned int limit = 10000;  // Hits kept; every hit is counted
};
struct PairHitsResult {
    int objectA = 0, objectB = 0;
    unsigned int limit = 0;
    Bytes hitCount = 0;            // Every accepted hit; hits holds the first min(hitCount, limit), in no order
    std::vector<PairHit> hits;     // Triangle vertices in the frame where A is moved by the offset
    // The traced edges of each object (dataset edge indices, ascending) and their endpoints, A's moved by the
    // offset; empty for a direction not traced.
    std::vector<int> edgesA, edgesB;
    std::vector<float3> startsA, endsA, startsB, endsB;
};
struct QueryOptions {
    bool collectAllHits = false;
    // > 0 sizes the hash table for that many pairs instead of the estimate (see queryPair).
    long long expectedPairs = 0;
    TraceDirections directions = TraceDirections::Both;
    // Restrict the join to the selected objects of A or B; null selects every object. A's edges trace only
    // from selected A objects, and hits count only on selected B objects (and the same for B's edges).
    const ObjectMask* maskA = nullptr;
    const ObjectMask* maskB = nullptr;
    // Translates A by this vector relative to B before the join (float32, applied to the edge rays: A's edges
    // move by +offset against B's BVH, B's by -offset against A's). Nothing is rebuilt; the grid estimate
    // ignores the move. A zero offset is no move.
    float3 offset = make_float3(0.0f, 0.0f, 0.0f);
    // Record the hits between two objects. Selects just those objects (do not pass masks with it), runs the
    // extended program with collectAllHits, and returns the hits and both objects' edges in the result.
    const PairHitsRequest* pairHits = nullptr;
    // Containment and intersection trace both overlap directions (directions must be Both) and then test
    // containment in the successful attempt, against that attempt's overlap table. The masks select containers
    // and containees; the offset moves A's sample points by +offset (B's by -offset). No pair hits.
    Predicate predicate = Predicate::Overlap;
    ContainmentDirection containment = ContainmentDirection::BInA;
};

struct QueryPhaseTimings {
    long long estimationUs = 0, traceUs = 0, compactionUs = 0, downloadUs = 0;
    // Restricted queries only: uploading the masks and selecting the source edges (0 otherwise).
    long long masksUs = 0;
    // Containment and intersection only: the containment launches, in the successful attempt (0 otherwise).
    long long containmentUs = 0;
    // The two launches within traceUs: edges of A against B's triangles, then edges of B against A's.
    long long traceAToBUs = 0, traceBToAUs = 0;
};
struct RuntimeResult {
    std::vector<MeshQueryResult> pairs;
    long long queryExecutionUs = 0, benchmarkPhaseSumUs = 0;
    QueryPhaseTimings phaseTimings;
    Bytes rawHitCount = 0, resultBufferBytes = 0;
    Bytes estimatedPairCount = 0, hashTableBytes = 0;
    Bytes estimationScratchBytes = 0, statsBytes = 0, hashAttempts = 0;
    // Pair count the hash table was sized for: a caller-supplied expectation, or else the estimate.
    Bytes sizedPairCount = 0;
    // What was traced: the directions, and how many edge rays each direction launched (0 when not traced).
    TraceDirections directions = TraceDirections::Both;
    Bytes activeEdgesAToB = 0, activeEdgesBToA = 0;
    // Objects selected on each side, and whether the extended (restricted) program ran. A mask that selects
    // every object of its side counts as no mask.
    Bytes selectedObjectsA = 0, selectedObjectsB = 0;
    bool extendedProgram = false;
    // How each direction selected its source edges: all of them, a compacted list, or a bitmask check.
    SourceSelection sourceSelectionAToB = SourceSelection::All, sourceSelectionBToA = SourceSelection::All;
    float3 offset = make_float3(0.0f, 0.0f, 0.0f);
    // Pair-hits queries only; gathered after queryExecutionUs stopped.
    std::optional<PairHitsResult> pairHits;
    Predicate predicate = Predicate::Overlap;
    ContainmentDirection containment = ContainmentDirection::BInA;  // Containment queries only
    // Containment and intersection only: the overlap pairs the query found (in the result for intersection, not
    // for containment), each direction's test, and per result pair its flags (0 for an overlap pair, else
    // flagAInsideB and/or flagBInsideA). Empty flags for an overlap query: every pair is 0.
    Bytes overlapPairCount = 0;
    ContainmentStats bInA, aInB;
    std::vector<unsigned char> flags;
    // The ambiguous pairs and the direction each was tested in (flagAInsideB or flagBInsideA).
    std::vector<MeshQueryResult> ambiguousPairs;
    std::vector<unsigned char> ambiguousFlags;
    // Building the containment module and the datasets' containment data before the query's timer started
    // (0 when both were ready).
    long long containmentSetupUs = 0;
};
// One offset of a sweep: the pair count the join finds with A moved by `offset`, and what it cost.
struct SweepPoint {
    float3 offset = make_float3(0.0f, 0.0f, 0.0f);
    Bytes resultCount = 0, hashAttempts = 0, hashTableBytes = 0;
    // Pair count the table was sized for when this offset started: the sweep's sizing, or, after a regrow at an
    // earlier offset, the grown table's room (half its slots). hashAttempts > 1 means this offset regrew it.
    Bytes sizedPairCount = 0;
    // From the offset's start to its count on the host (clearing the table, tracing, any regrow, counting),
    // and the traces within it.
    long long queryUs = 0, traceUs = 0;
    bool extendedProgram = false;
};
struct SweepResult {
    std::vector<SweepPoint> points;
    // The whole sweep, from the request's start to the last count, including the estimate and the masks.
    long long sweepUs = 0, estimationUs = 0, masksUs = 0;
    // The grid estimate is computed by a pair's first sweep and reused by later ones (estimationUs 0).
    bool estimateCached = false;
    Bytes estimatedPairCount = 0, sizedPairCount = 0;
    TraceDirections directions = TraceDirections::Both;
    Bytes activeEdgesAToB = 0, activeEdgesBToA = 0, selectedObjectsA = 0, selectedObjectsB = 0;
    SourceSelection sourceSelectionAToB = SourceSelection::All, sourceSelectionBToA = SourceSelection::All;
};
struct ResidentPair {
    std::string key, handle, pathA, pathB;
    std::shared_ptr<ResidentDataset> a, b;
    long long loadUs = 0;
    Bytes completedQueries = 0, resultCount = 0, rawHitCount = 0, resultBufferBytes = 0;
    Bytes estimatedPairCount = 0, hashTableBytes = 0;
    Bytes estimationScratchBytes = 0, statsBytes = 0, hashAttempts = 0, sizedPairCount = 0;
    long long queryExecutionUs = 0, benchmarkPhaseSumUs = 0;
    QueryPhaseTimings phaseTimings;
    TraceDirections directions = TraceDirections::Both;
    Bytes activeEdgesAToB = 0, activeEdgesBToA = 0;
    Bytes selectedObjectsA = 0, selectedObjectsB = 0;
    bool extendedProgram = false;
    SourceSelection sourceSelectionAToB = SourceSelection::All, sourceSelectionBToA = SourceSelection::All;
    float3 offset = make_float3(0.0f, 0.0f, 0.0f);
    Predicate predicate = Predicate::Overlap;
    ContainmentDirection containment = ContainmentDirection::BInA;
    Bytes overlapPairCount = 0;
    ContainmentStats bInA, aInB;
    long long containmentSetupUs = 0;
    // The grid estimate for sweeps, from the pair's first sweep. Plain queries compute their own every time.
    std::optional<long long> sweepEstimate;
    size_t allocatedBytes() const { return a == b ? a->allocatedBytes() : checkedAdd(a->allocatedBytes(), b->allocatedBytes()); }
};
struct Restriction;  // A query's masks and edge selection on the device (QueryRuntime.cpp)
// All operations run on one owning thread. Declaration order destroys resident
// pairs before the shared pipeline/context. Pair objects stay at stable addresses.
class QueryRuntime {
    OptixContext context_;
    MeshOverlapEdgesLauncher launcher_;
    // The containment pipeline, built by the first containment or intersection query.
    const std::string containmentPtx_;
    std::unique_ptr<RuntimeContainmentLauncher> containmentLauncher_;
    MemoryBudget budget_;
    std::map<std::string, std::unique_ptr<ResidentPair>> pairs_;
    const bool retainHostGeometry_;
    const bool shareDatasets_;
    std::shared_ptr<ResidentDataset> loadDataset(DatasetVersion version);
    // Builds what a containment query needs that is missing (the pipeline, both datasets' containment data);
    // returns the microseconds it took.
    long long prepareContainment(ResidentPair& resident);
    // Tests one direction against the successful attempt's overlap table; appends to the result.
    void testContainment(ResidentPair& resident, ContainmentDirection direction, const Restriction& restriction,
                         const float3& offset, const unsigned long long* overlapTable, Bytes overlapSlots,
                         RuntimeResult& result, std::vector<MeshQueryResult>& inside, std::vector<unsigned char>& insideFlags);
    const std::string identity_ = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    Bytes generation_ = 0, reads_ = 0, uploads_ = 0, builds_ = 0, queries_ = 0;
public:
    // With shareDatasets off, every pair loads its own copy of each file (memory profiling only).
    explicit QueryRuntime(const std::string& ptx, MemoryProvider provider = {}, bool retainHostGeometry = false,
                          bool shareDatasets = true)
        : launcher_(context_, ptx, true), containmentPtx_(containmentModulePath(ptx)), budget_(std::move(provider)),
          retainHostGeometry_(retainHostGeometry), shareDatasets_(shareDatasets) {}
    // runtime_containment.ptx next to the overlap module.
    static std::string containmentModulePath(const std::string& overlapPtx);
    // Whether this build has the containment module (checked on disk; the pipeline is built on first use).
    bool containmentAvailable() const;
    void setObservingMemory(bool observing) { budget_.setObserving(observing); }
    const ResidentPair& loadPair(const std::string& key, const std::string& a, const std::string& b);
    void unloadPair(const std::string& handle);
    // expectedPairs > 0 sizes the hash table for that many pairs instead of the estimate; the estimator still
    // runs and reports its value. Results are identical either way; only the table size and retries change.
    RuntimeResult queryPair(const std::string& handle, bool collectAllHits = false, long long expectedPairs = 0,
                            TraceDirections directions = TraceDirections::Both);
    // A query without masks or a move runs the plain program, exactly as the overload above. With a mask that
    // leaves out an object, or a nonzero offset, both directions run the extended program; selecting the source
    // edges is timed as masksUs.
    RuntimeResult queryPair(const std::string& handle, const QueryOptions& options);
    // The pair count for each offset (options.offset is ignored), as queryPair would find it with that offset
    // and the same options, without downloading pairs. The masks are set up once, one table serves every offset
    // (cleared in between; a regrow keeps the larger table for the offsets after it), and the grid estimate is
    // cached on the pair. Does not change the pair's lastResult or the completed query count.
    SweepResult sweepPair(const std::string& handle, const QueryOptions& options, const std::vector<float3>& offsets);
    const ResidentPair& pair(const std::string& handle) const;
    const auto& pairs() const { return pairs_; }
    size_t datasetBytes() const;
    size_t runtimeBytes() const {
        return launcher_.allocatedBytes() + (containmentLauncher_ ? containmentLauncher_->allocatedBytes() : 0);
    }
    // The resident datasets' containment data (not part of datasetBytes()).
    size_t containmentBytes() const;
    MemorySnapshot memory() const { return budget_.snapshot(); }
    const auto& checkpoints() const { return budget_.checkpoints(); }
    Bytes reads() const { return reads_; }
    Bytes uploads() const { return uploads_; }
    Bytes builds() const { return builds_; }
    Bytes queries() const { return queries_; }

};
}
