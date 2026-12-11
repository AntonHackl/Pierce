#pragma once
#include "../optix/OptixContext.h"
#include "../optix/OptixAccelerationStructure.h"
#include "../geometry/PrecomputedEdgeData.h"
#include "../raytracing/MeshOverlapEdgesLauncher.h"
#include "MemoryBudget.h"
#include <filesystem>
#include <memory>
#include <chrono>
#include <map>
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

struct QueryPhaseTimings {
    long long estimationUs = 0, traceUs = 0, compactionUs = 0, downloadUs = 0;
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
    size_t allocatedBytes() const { return a == b ? a->allocatedBytes() : checkedAdd(a->allocatedBytes(), b->allocatedBytes()); }
};
// All operations run on one owning thread. Declaration order destroys resident
// pairs before the shared pipeline/context. Pair objects stay at stable addresses.
class QueryRuntime {
    OptixContext context_;
    MeshOverlapEdgesLauncher launcher_;
    MemoryBudget budget_;
    std::map<std::string, std::unique_ptr<ResidentPair>> pairs_;
    const bool retainHostGeometry_;
    const bool shareDatasets_;
    std::shared_ptr<ResidentDataset> loadDataset(DatasetVersion version);
    const std::string identity_ = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    Bytes generation_ = 0, reads_ = 0, uploads_ = 0, builds_ = 0, queries_ = 0;
public:
    // With shareDatasets off, every pair loads its own copy of each file (memory profiling only).
    explicit QueryRuntime(const std::string& ptx, MemoryProvider provider = {}, bool retainHostGeometry = false,
                          bool shareDatasets = true)
        : launcher_(context_, ptx), budget_(std::move(provider)), retainHostGeometry_(retainHostGeometry),
          shareDatasets_(shareDatasets) {}
    void setObservingMemory(bool observing) { budget_.setObserving(observing); }
    const ResidentPair& loadPair(const std::string& key, const std::string& a, const std::string& b);
    void unloadPair(const std::string& handle);
    // expectedPairs > 0 sizes the hash table for that many pairs instead of the estimate; the estimator still
    // runs and reports its value. Results are identical either way; only the table size and retries change.
    RuntimeResult queryPair(const std::string& handle, bool collectAllHits = false, long long expectedPairs = 0,
                            TraceDirections directions = TraceDirections::Both);
    const ResidentPair& pair(const std::string& handle) const;
    const auto& pairs() const { return pairs_; }
    size_t datasetBytes() const;
    size_t runtimeBytes() const { return launcher_.allocatedBytes(); }
    MemorySnapshot memory() const { return budget_.snapshot(); }
    const auto& checkpoints() const { return budget_.checkpoints(); }
    Bytes reads() const { return reads_; }
    Bytes uploads() const { return uploads_; }
    Bytes builds() const { return builds_; }
    Bytes queries() const { return queries_; }

};
}
