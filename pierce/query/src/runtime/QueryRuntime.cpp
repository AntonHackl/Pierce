#include "QueryRuntime.h"
#include "GeometryIO.h"
#include "OverlapEstimation.h"
#include "../cuda/mesh_query_deduplication.h"
#include "../cuda/mesh_overlap_masks.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

namespace {
using Clock = std::chrono::steady_clock;
long long elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
}
struct DeviceRelease {
    template<class T> void operator()(T* pointer) const { if (pointer) CUDA_CHECK(cudaFree(pointer)); }
};
MeshOverlapEdgesLaunchParams parameters(pierce::ResidentDataset& source,
                                       pierce::ResidentDataset& target, int swap) {
    MeshOverlapEdgesLaunchParams p{};
    p.edge_starts = source.edges.d_edge_starts;
    p.edge_ends = source.edges.d_edge_ends;
    p.edge_source_object_ids = source.edges.d_source_object_ids;
    p.num_edges = source.edges.num_edges;
    p.mesh2_handle = target.index.getHandle();
    p.mesh2_vertices = target.uploader.getVertices();
    p.mesh2_indices = target.uploader.getIndices();
    p.mesh2_triangle_to_object = target.uploader.getTriangleToObject();
    p.swap_pair_order = swap;
    return p;
}
}

namespace pierce {
static DatasetVersion datasetVersion(const std::string& input) {
    auto path = std::filesystem::canonical(input);
    return {path, std::filesystem::last_write_time(path), std::filesystem::file_size(path)};
}

ResidentDataset::ResidentDataset(OptixContext& context, DatasetVersion dataset, MemoryBudget& budget, bool retainHostGeometry)
    : version(std::move(dataset)), index(context, uploader) {
    const auto path = version.path.string();
    auto loaded = loadGeometryFromFile(path);
    if (loaded.vertices.empty() || loaded.indices.empty() ||
        loaded.triangleToObject.size() != loaded.indices.size() ||
        !requirePrecomputedEdges(loaded, path, "Dataset"))
        throw std::runtime_error("Invalid prepared dataset: " + path);
    const auto meshBytes = checkedAdd(checkedMultiply(loaded.vertices.size(), sizeof(float3)),
        checkedAdd(checkedMultiply(loaded.indices.size(), sizeof(uint3)),
                   checkedMultiply(loaded.triangleToObject.size(), sizeof(int))));
    // Objects are numbered 0..objectCount-1; an object may have no triangles or edges (an empty skin side).
    int maxObject = -1;
    for (const int object : loaded.triangleToObject) maxObject = std::max(maxObject, object);
    for (const int object : loaded.edges.sourceObjectIds) maxObject = std::max(maxObject, object);
    if (std::any_of(loaded.triangleToObject.begin(), loaded.triangleToObject.end(), [](int o) { return o < 0; }) ||
        std::any_of(loaded.edges.sourceObjectIds.begin(), loaded.edges.sourceObjectIds.end(), [](int o) { return o < 0; }))
        throw std::runtime_error("Negative object id in prepared dataset: " + path);
    objectCount = maxObject + 1;
    objectEdgeCounts.assign(objectCount, 0);
    for (const int object : loaded.edges.sourceObjectIds) ++objectEdgeCounts[object];
    const auto edgeBytes = checkedMultiply(loaded.edges.edgeStarts.size(), 2 * sizeof(float3) + sizeof(int));
    budget.check(checkedAdd(meshBytes, edgeBytes), "dataset_upload");
    uploader.upload(loaded);
    budget.observe("mesh_uploaded");
    index.build(&budget);
    budget.observe("bvh_built");
    budget.check(edgeBytes, "edge_upload");
    edges = PrecomputedEdgeData::uploadFromGeometry(loaded);
    budget.observe("edges_uploaded");
    if (retainHostGeometry) geometry = std::move(loaded);
    else geometry.grid = std::move(loaded.grid);
}
ResidentDataset::~ResidentDataset() { PrecomputedEdgeData::freeEdgeData(edges); }
Bytes ResidentDataset::vertexBytes() const { return checkedMultiply(uploader.getNumVertices(), sizeof(float3)); }
Bytes ResidentDataset::indexBytes() const { return checkedMultiply(uploader.getNumIndices(), sizeof(uint3)); }
Bytes ResidentDataset::triangleObjectBytes() const { return checkedMultiply(uploader.getNumTrianglesToObject(), sizeof(int)); }
Bytes ResidentDataset::edgeEndpointBytes() const { return checkedMultiply(edges.num_edges, 2 * sizeof(float3)); }
Bytes ResidentDataset::edgeObjectBytes() const {
    return edges.d_source_object_ids ? checkedMultiply(edges.num_edges, sizeof(int)) : 0;
}
size_t ResidentDataset::allocatedBytes() const {
    const auto mesh = checkedAdd(vertexBytes(), checkedAdd(indexBytes(), triangleObjectBytes()));
    return checkedAdd(mesh, checkedAdd(bvhBytes(), checkedAdd(edgeEndpointBytes(), edgeObjectBytes())));
}

std::shared_ptr<ResidentDataset> QueryRuntime::loadDataset(DatasetVersion version) {
    if (shareDatasets_) for (const auto& entry : pairs_) {
        const auto& pair = *entry.second;
        if (pair.a->version == version) return pair.a;
        if (pair.b->version == version) return pair.b;
    }
    ++reads_;
    const auto start = Clock::now();
    auto dataset = std::make_shared<ResidentDataset>(context_, std::move(version), budget_, retainHostGeometry_);
    CUDA_CHECK(cudaDeviceSynchronize());
    dataset->loadUs = elapsed(start);
    dataset->serial = reads_;
    ++uploads_;
    ++builds_;
    return dataset;
}

const ResidentPair& QueryRuntime::loadPair(const std::string& key, const std::string& a, const std::string& b) {
    if (key.empty()) throw std::runtime_error("A nonempty pair key is required");
    for (const auto& entry : pairs_) {
        const auto& existing = *entry.second;
        if (existing.key == key) {
            if (existing.pathA != a || existing.pathB != b) throw std::runtime_error("Unload key before changing its paths");
            return existing;
        }
    }
    budget_.begin();
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto start = Clock::now();
    auto pending = std::make_unique<ResidentPair>();
    pending->key = key; pending->pathA = a; pending->pathB = b;
    pending->handle = identity_ + "-" + std::to_string(++generation_);
    auto versionA = datasetVersion(a);
    auto versionB = datasetVersion(b);
    const bool sameDataset = versionA == versionB;
    pending->a = loadDataset(std::move(versionA));
    pending->b = sameDataset ? pending->a : loadDataset(std::move(versionB));
    CUDA_CHECK(cudaDeviceSynchronize());
    pending->loadUs = elapsed(start);
    const auto handle = pending->handle;
    pairs_.emplace(handle, std::move(pending));
    return *pairs_.at(handle);
}
const ResidentPair& QueryRuntime::pair(const std::string& handle) const {
    auto found = pairs_.find(handle);
    if (found == pairs_.end()) throw std::runtime_error("Pair is unloaded or handle is invalid");
    return *found->second;
}
void QueryRuntime::unloadPair(const std::string& handle) {
    pair(handle); // Explicitly reject stale handles.
    budget_.begin();
    CUDA_CHECK(cudaDeviceSynchronize());
    pairs_.erase(handle);
}
size_t QueryRuntime::datasetBytes() const {
    size_t bytes = 0;
    std::set<const ResidentDataset*> counted;
    for (const auto& entry : pairs_) {
        for (const auto* dataset : {entry.second->a.get(), entry.second->b.get()}) {
            if (counted.insert(dataset).second) bytes = checkedAdd(bytes, dataset->allocatedBytes());
        }
    }
    return bytes;
}
std::string QueryRuntime::containmentModulePath(const std::string& overlapPtx) {
    if (overlapPtx.empty()) return "runtime_containment.ptx";
    return (std::filesystem::path(overlapPtx).parent_path() / "runtime_containment.ptx").string();
}
bool QueryRuntime::containmentAvailable() const {
    std::error_code error;
    return std::filesystem::is_regular_file(containmentPtx_, error);
}
size_t QueryRuntime::containmentBytes() const {
    size_t bytes = 0;
    std::set<const ResidentDataset*> counted;
    for (const auto& entry : pairs_)
        for (const auto* dataset : {entry.second->a.get(), entry.second->b.get()})
            if (dataset->containment && counted.insert(dataset).second)
                bytes = checkedAdd(bytes, dataset->containment->deviceBytes());
    return bytes;
}
// Which objects of one side a query selects. A mask that selects every object is the same as no mask.
struct Selection {
    const ObjectMask* mask = nullptr;  // null: every object
    Bytes objects = 0, edges = 0;
};
static Selection selection(const ResidentDataset& dataset, const ObjectMask* mask, const char* side) {
    Selection s;
    if (!mask) {
        s.objects = dataset.objectCount;
        s.edges = dataset.edges.num_edges;
        return s;
    }
    if (mask->size() != (static_cast<size_t>(dataset.objectCount) + 31) / 32)
        throw std::runtime_error(std::string("Mask ") + side + " has " + std::to_string(mask->size()) +
                                 " words; the dataset has " + std::to_string(dataset.objectCount) + " objects");
    for (int object = 0; object < dataset.objectCount; ++object) {
        if (((*mask)[object >> 5] >> (object & 31)) & 1u) {
            ++s.objects;
            s.edges += dataset.objectEdgeCounts[object];
        }
    }
    if (dataset.objectCount % 32 && ((*mask).back() >> (dataset.objectCount % 32)))
        throw std::runtime_error(std::string("Mask ") + side + " selects objects beyond the dataset's object count");
    if (s.objects != static_cast<Bytes>(dataset.objectCount)) s.mask = mask;
    return s;
}

// The restriction of a query or sweep: what each side selects, which directions trace, how each direction picks
// its source edges, and, with a restricting mask, the masks and edge lists on the device (owned here, set into
// p1 and p2). Without masks nothing is uploaded and p1, p2 stay as they are.
struct Restriction {
    Selection a, b;
    bool traceAToB = false, traceBToA = false;
    SourceSelection aToB = SourceSelection::All, bToA = SourceSelection::All;
    std::unique_ptr<unsigned int, DeviceRelease> maskA, maskB;
    std::unique_ptr<int, DeviceRelease> listA, listB;
    bool masked() const { return a.mask || b.mask; }
};
// forceLists compacts every restricted, traced side into a list (pair hits return the listed edges).
static Restriction restrictLaunch(const ResidentPair& resident, const QueryOptions& options, MemoryBudget& budget,
                                  MeshOverlapEdgesLaunchParams& p1, MeshOverlapEdgesLaunchParams& p2,
                                  bool forceLists = false) {
    Restriction r;
    r.a = selection(*resident.a, options.maskA, "A");
    r.b = selection(*resident.b, options.maskB, "B");
    // A direction with no source edge or no selectable target cannot find a pair, and is not traced.
    r.traceAToB = options.directions != TraceDirections::BToA && r.a.edges && r.b.objects;
    r.traceBToA = options.directions != TraceDirections::AToB && r.b.edges && r.a.objects;
    // Sparse source selections are compacted into lists; dense ones are checked by bitmask in the raygen.
    auto sourceSelection = [forceLists](const Selection& s, const ResidentDataset& d, bool traced) {
        if (!s.mask || !traced) return SourceSelection::All;
        return forceLists || 2 * s.edges < static_cast<Bytes>(d.edges.num_edges) ? SourceSelection::List
                                                                                 : SourceSelection::Mask;
    };
    r.aToB = sourceSelection(r.a, *resident.a, r.traceAToB);
    r.bToA = sourceSelection(r.b, *resident.b, r.traceBToA);
    if (!r.masked()) return r;
    const bool listA = r.aToB == SourceSelection::List, listB = r.bToA == SourceSelection::List;
    const auto maskBytes = [](const Selection& s) { return s.mask ? checkedMultiply(s.mask->size(), sizeof(unsigned int)) : 0; };
    Bytes scratch = 0;
    if (listA) scratch = std::max<Bytes>(scratch, select_masked_edges_scratch_bytes(resident.a->edges.num_edges));
    if (listB) scratch = std::max<Bytes>(scratch, select_masked_edges_scratch_bytes(resident.b->edges.num_edges));
    const Bytes listBytes = checkedMultiply(checkedAdd(listA ? r.a.edges : 0, listB ? r.b.edges : 0), sizeof(int));
    budget.check(checkedAdd(checkedAdd(maskBytes(r.a), maskBytes(r.b)), checkedAdd(listBytes, scratch)), "query_masks");
    auto upload = [](const Selection& s, std::unique_ptr<unsigned int, DeviceRelease>& own) {
        if (!s.mask) return;
        unsigned int* device = nullptr;
        CUDA_CHECK(cudaMalloc(&device, s.mask->size() * sizeof(unsigned int)));
        own.reset(device);
        CUDA_CHECK(cudaMemcpy(device, s.mask->data(), s.mask->size() * sizeof(unsigned int), cudaMemcpyHostToDevice));
    };
    upload(r.a, r.maskA);
    upload(r.b, r.maskB);
    p1.target_mask = r.maskB.get();
    p2.target_mask = r.maskA.get();
    if (r.aToB == SourceSelection::Mask) p1.source_mask = r.maskA.get();
    if (r.bToA == SourceSelection::Mask) p2.source_mask = r.maskB.get();
    if (listA || listB) {
        void* scratchBuffer = nullptr;
        CUDA_CHECK(cudaMalloc(&scratchBuffer, scratch));
        std::unique_ptr<void, DeviceRelease> ownScratch(scratchBuffer);
        auto select = [&](const ResidentDataset& d, const Selection& s, std::unique_ptr<int, DeviceRelease>& own,
                          MeshOverlapEdgesLaunchParams& p, unsigned int* mask) {
            int* list = nullptr;
            CUDA_CHECK(cudaMalloc(&list, s.edges * sizeof(int)));
            own.reset(list);
            const int count = select_masked_edges(d.edges.d_source_object_ids, d.edges.num_edges, mask, list,
                                                  scratchBuffer, scratch);
            if (static_cast<Bytes>(count) != s.edges) throw std::runtime_error("Selected edge count differs from the index");
            p.edge_list = list;
            p.num_edges = count;
        };
        if (listA) select(*resident.a, r.a, r.listA, p1, r.maskA.get());
        if (listB) select(*resident.b, r.b, r.listB, p2, r.maskB.get());
    }
    budget.observe("query_masks_allocated");
    return r;
}

long long QueryRuntime::prepareContainment(ResidentPair& resident) {
    const auto start = Clock::now();
    if (!containmentLauncher_) {
        if (!containmentAvailable()) throw std::runtime_error("This build has no containment module: " + containmentPtx_);
        containmentLauncher_ = std::make_unique<RuntimeContainmentLauncher>(context_, containmentPtx_);
    }
    // Both datasets: either side can contain (intersection tests both directions), and one build serves both roles.
    for (auto* dataset : {resident.a.get(), resident.b.get()}) {
        if (dataset->containment) continue;
        if (dataset->uploader.getNumIndices() != dataset->uploader.getNumTrianglesToObject())
            throw std::runtime_error("Containment data: triangle and object counts differ");
        dataset->containment = buildContainmentData(dataset->uploader.getVertices(), dataset->uploader.getNumVertices(),
                                                    dataset->uploader.getIndices(),
                                                    dataset->uploader.getTriangleToObject(),
                                                    dataset->uploader.getNumIndices(), dataset->objectCount, budget_);
    }
    return elapsed(start);
}

// One skewed direction for every containment ray: not parallel to the axis-aligned faces and edges of BIM models.
static float3 containmentDirection() {
    const double x = 0.4163, y = 0.5419, z = 0.7302, length = std::sqrt(x * x + y * y + z * z);
    return make_float3(static_cast<float>(x / length), static_cast<float>(y / length), static_cast<float>(z / length));
}

void QueryRuntime::testContainment(ResidentPair& resident, ContainmentDirection direction,
                                   const Restriction& restriction, const float3& offset,
                                   const unsigned long long* overlapTable, Bytes overlapSlots, RuntimeResult& result,
                                   std::vector<MeshQueryResult>& inside, std::vector<unsigned char>& insideFlags) {
    const auto start = Clock::now();
    const bool bInA = direction == ContainmentDirection::BInA;
    const ResidentDataset& containers = bInA ? *resident.a : *resident.b;
    const ResidentDataset& containees = bInA ? *resident.b : *resident.a;
    const Selection& containerSide = bInA ? restriction.a : restriction.b;
    const Selection& containeeSide = bInA ? restriction.b : restriction.a;
    auto& stats = bInA ? result.bInA : result.aInB;
    stats.tested = true;
    const unsigned char flag = bInA ? flagBInsideA : flagAInsideB;
    const ContainmentData& containerData = *containers.containment;
    const ContainmentData& containeeData = *containees.containment;
    auto selected = [](const Selection& s, int o) { return !s.mask || (((*s.mask)[o >> 5] >> (o & 31)) & 1u); };
    for (int o = 0; o < containers.objectCount; ++o) {
        if (!selected(containerSide, o) || !containerData.hasTriangles[o]) continue;
        if (containerData.closed[o]) ++stats.containers;
        else ++stats.containersSkipped;
    }
    std::vector<int> list;
    for (int o = 0; o < containees.objectCount; ++o)
        if (selected(containeeSide, o) && containeeData.hasTriangles[o]) list.push_back(o);
    stats.containees = list.size();
    if (list.empty() || !stats.containers) {
        stats.us = elapsed(start);
        return;
    }

    RuntimeContainmentLaunchParams p{};
    p.containers = containers.index.getHandle();
    p.triangle_to_object = containers.uploader.getTriangleToObject();
    p.closed = containerData.d_closed;
    p.boxes = containerData.d_boxes;
    p.container_mask = bInA ? restriction.maskA.get() : restriction.maskB.get();
    p.samples = containeeData.d_samples;
    // A moves by +offset relative to B: in A's frame B's points move by -offset, in B's frame A's by +offset.
    p.sample_offset = bInA ? make_float3(-offset.x, -offset.y, -offset.z) : offset;
    p.direction = containmentDirection();
    p.same_dataset = resident.a == resident.b;
    p.overlap_table = overlapTable;
    p.overlap_table_size = overlapSlots;
    p.containee_is_a = bInA ? 0 : 1;

    // Launches over batches of containees. Every slot has room in the output, so nothing written is lost.
    auto run = [&](const std::vector<int>& containeeList, unsigned int capacity, std::vector<int>* reruns) {
        const size_t batch = std::min<size_t>(capacity == containmentSlots ? 16384 : 2048, containeeList.size());
        const Bytes slotCount = checkedMultiply(batch, capacity);
        const Bytes bytes = checkedAdd(checkedAdd(checkedMultiply(slotCount, sizeof(ContainmentSlot)),
                                                  checkedMultiply(slotCount, sizeof(MeshQueryResult) + 1)),
                                       checkedAdd(checkedMultiply(batch, 3 * sizeof(unsigned int)),
                                                  containmentCounters * sizeof(unsigned int)));
        budget_.check(bytes, "query_containment");
        auto allocate = [](Bytes size, auto& own) {
            using T = typename std::remove_reference_t<decltype(own)>::element_type;
            T* device = nullptr;
            CUDA_CHECK(cudaMalloc(&device, std::max<Bytes>(size, 1)));
            own.reset(device);
            return device;
        };
        std::unique_ptr<ContainmentSlot, DeviceRelease> slots;
        std::unique_ptr<unsigned int, DeviceRelease> counts, counters;
        std::unique_ptr<MeshQueryResult, DeviceRelease> pairs;
        std::unique_ptr<unsigned char, DeviceRelease> kinds;
        std::unique_ptr<int, DeviceRelease> containeeIds, rerunIds;
        p.slots = allocate(slotCount * sizeof(ContainmentSlot), slots);
        p.slot_counts = allocate(batch * sizeof(unsigned int), counts);
        p.pairs = allocate(slotCount * sizeof(MeshQueryResult), pairs);
        p.kinds = allocate(slotCount, kinds);
        p.counters = allocate(containmentCounters * sizeof(unsigned int), counters);
        int* ids = allocate(batch * sizeof(int), containeeIds);
        int* rerunList = allocate(batch * sizeof(int), rerunIds);
        budget_.observe("query_containment_allocated");
        p.containees = ids;
        p.slot_capacity = capacity;
        p.reruns = reruns ? rerunList : nullptr;
        std::vector<MeshQueryResult> written;
        std::vector<unsigned char> writtenKinds;
        for (size_t first = 0; first < containeeList.size(); first += batch) {
            const size_t count = std::min(batch, containeeList.size() - first);
            CUDA_CHECK(cudaMemcpy(ids, containeeList.data() + first, count * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(p.counters, 0, containmentCounters * sizeof(unsigned int)));
            p.containee_count = static_cast<unsigned int>(count);
            containmentLauncher_->launch(p);
            unsigned int counter[containmentCounters] = {};
            CUDA_CHECK(cudaMemcpy(counter, p.counters, sizeof(counter), cudaMemcpyDeviceToHost));
            const unsigned int n = counter[containmentWritten];
            written.resize(n);
            writtenKinds.resize(n);
            if (n) {
                CUDA_CHECK(cudaMemcpy(written.data(), p.pairs, n * sizeof(MeshQueryResult), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(writtenKinds.data(), p.kinds, n, cudaMemcpyDeviceToHost));
            }
            for (unsigned int i = 0; i < n; ++i) {
                if (writtenKinds[i] == containmentInside) {
                    inside.push_back(written[i]);
                    insideFlags.push_back(flag);
                    ++stats.inside;
                } else {
                    result.ambiguousPairs.push_back(written[i]);
                    result.ambiguousFlags.push_back(flag);
                    ++stats.ambiguous;
                }
            }
            if (reruns && counter[containmentReruns]) {
                const size_t before = reruns->size();
                reruns->resize(before + counter[containmentReruns]);
                CUDA_CHECK(cudaMemcpy(reruns->data() + before, rerunList, counter[containmentReruns] * sizeof(int),
                                      cudaMemcpyDeviceToHost));
            }
            stats.overflowed += counter[containmentOverflowed];
        }
    };
    std::vector<int> reruns;
    run(list, containmentSlots, &reruns);
    stats.reruns = reruns.size();
    if (!reruns.empty()) {
        std::sort(reruns.begin(), reruns.end());
        run(reruns, containmentRerunSlots, nullptr);
    }
    stats.us = elapsed(start);
}

RuntimeResult QueryRuntime::queryPair(const std::string& handle, bool collectAllHits, long long expectedPairs,
                                      TraceDirections directions) {
    QueryOptions options;
    options.collectAllHits = collectAllHits;
    options.expectedPairs = expectedPairs;
    options.directions = directions;
    return queryPair(handle, options);
}

RuntimeResult QueryRuntime::queryPair(const std::string& handle, const QueryOptions& options) {
    const bool collectAllHits = options.collectAllHits;
    const long long expectedPairs = options.expectedPairs;
    const TraceDirections directions = options.directions;
    pair(handle);
    auto& resident = *pairs_.at(handle);
    budget_.begin();
    // Containment and intersection: build what is missing before the timer starts (reported apart).
    const bool containmentQuery = options.predicate != Predicate::Overlap;
    long long containmentSetupUs = 0;
    if (containmentQuery) {
        if (options.pairHits) throw std::runtime_error("Pair hits run the overlap predicate only");
        if (directions != TraceDirections::Both)
            throw std::runtime_error("Containment and intersection trace both directions; send no directions");
        containmentSetupUs = prepareContainment(resident);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto start = Clock::now();
    auto p1 = parameters(*resident.a, *resident.b, 0), p2 = parameters(*resident.b, *resident.a, 1);
    p1.collect_all_hits = p2.collect_all_hits = collectAllHits;
    RuntimeResult result;
    constexpr Bytes maxSlots = std::numeric_limits<int>::max();
    constexpr Bytes statsBytes = (overlapRawHitShards + 1) * sizeof(unsigned int);
    const auto estimateStart = Clock::now();
    EstimationMemory estimation;
    const auto estimated = estimateOverlapPairs(resident.a->geometry.grid, resident.b->geometry.grid,
                                               0.001f, 0.8f, true, &budget_, &estimation);
    result.estimationScratchBytes = estimation.gpuScratchBytes;
    result.statsBytes = statsBytes;
    result.estimatedPairCount = estimated;
    result.phaseTimings.estimationUs = elapsed(estimateStart);

    // Restriction (masks). A side whose mask leaves out an object traces only its selected objects' edges, from
    // a list selected on the device in their stored order, and the other side's edges ignore hits on its
    // unselected objects. Traversal still visits those triangles: a target mask filters hits, it does not prune
    // the BVH. Without masks nothing here runs and both directions launch the plain program.
    const auto* pairHits = options.pairHits;
    const bool maskGiven = options.maskA || options.maskB || pairHits != nullptr;
    const auto masksStart = maskGiven ? Clock::now() : Clock::time_point{};
    // Pair hits select one object per side, list both sides' edges, and collect every hit (the any-hit path).
    ObjectMask hitMaskA, hitMaskB;
    QueryOptions hitOptions;
    if (pairHits) {
        if (options.maskA || options.maskB) throw std::runtime_error("Pair hits select their own objects; pass no masks");
        auto single = [](const ResidentDataset& d, int object, const char* side) {
            if (object < 0 || object >= d.objectCount)
                throw std::runtime_error(std::string("Pair-hits object ") + side + " " + std::to_string(object) +
                                         " is not in 0.." + std::to_string(d.objectCount - 1));
            ObjectMask m((static_cast<size_t>(d.objectCount) + 31) / 32, 0);
            m[object >> 5] |= 1u << (object & 31);
            return m;
        };
        if (pairHits->limit == 0) throw std::runtime_error("Pair hits need a limit of at least 1");
        hitMaskA = single(*resident.a, pairHits->objectA, "A");
        hitMaskB = single(*resident.b, pairHits->objectB, "B");
        hitOptions = options;
        hitOptions.maskA = &hitMaskA;
        hitOptions.maskB = &hitMaskB;
        p1.collect_all_hits = p2.collect_all_hits = 1;
    }
    const auto restriction = restrictLaunch(resident, pairHits ? hitOptions : options, budget_, p1, p2, pairHits != nullptr);
    const bool moved = options.offset.x != 0.0f || options.offset.y != 0.0f || options.offset.z != 0.0f;
    // Either side restricted, a move, or pair hits: both directions run the extended program.
    const bool extended = restriction.masked() || moved || pairHits != nullptr;
    if (moved) {
        p1.origin_offset = options.offset;
        p2.origin_offset = make_float3(-options.offset.x, -options.offset.y, -options.offset.z);
    }
    const bool traceAToB = restriction.traceAToB, traceBToA = restriction.traceBToA;
    if (maskGiven) result.phaseTimings.masksUs = elapsed(masksStart);

    std::unique_ptr<PairHit, DeviceRelease> ownHits;
    std::unique_ptr<unsigned int, DeviceRelease> ownHitCount;
    if (pairHits) {
        budget_.check(checkedAdd(checkedMultiply(pairHits->limit, sizeof(PairHit)), sizeof(unsigned int)),
                      "query_pair_hits");
        PairHit* hits = nullptr;
        CUDA_CHECK(cudaMalloc(&hits, checkedMultiply(pairHits->limit, sizeof(PairHit))));
        ownHits.reset(hits);
        unsigned int* count = nullptr;
        CUDA_CHECK(cudaMalloc(&count, sizeof(unsigned int)));
        ownHitCount.reset(count);
        p1.pair_hits = p2.pair_hits = hits;
        p1.pair_hit_count = p2.pair_hit_count = count;
        p1.pair_hit_capacity = p2.pair_hit_capacity = pairHits->limit;
    }

    const long long sizedFor = expectedPairs > 0 ? expectedPairs : estimated;
    result.sizedPairCount = sizedFor > 0 ? static_cast<Bytes>(sizedFor) : 0;
    auto slots = sizedFor > 0 ? std::min<Bytes>(estimatedOverlapHashSlots(sizedFor), maxSlots) : 1025;
    p1.use_hash_table = p2.use_hash_table = 1;
    for (;;) {
        ++result.hashAttempts;
        if (pairHits) CUDA_CHECK(cudaMemset(ownHitCount.get(), 0, sizeof(unsigned int)));
        result.hashTableBytes = checkedMultiply(slots, sizeof(unsigned long long));
        budget_.check(checkedAdd(result.hashTableBytes, statsBytes), "query_hash_table");
        unsigned long long* table = nullptr;
        CUDA_CHECK(cudaMalloc(&table, result.hashTableBytes));
        std::unique_ptr<unsigned long long, DeviceRelease> ownTable(table);
        CUDA_CHECK(cudaMemset(table, 0xff, result.hashTableBytes));
        unsigned int* stats = nullptr;
        CUDA_CHECK(cudaMalloc(&stats, statsBytes));
        std::unique_ptr<unsigned int, DeviceRelease> ownStats(stats);
        CUDA_CHECK(cudaMemset(stats, 0, statsBytes));
        p1.hash_table = p2.hash_table = table;
        p1.hash_table_size = p2.hash_table_size = slots;
        p1.hash_insert_failed = p2.hash_insert_failed = stats;
        p1.raw_hit_counters = p2.raw_hit_counters = stats + 1;
        budget_.observe("query_hash_table_allocated");

        // Each launch synchronizes before it returns, so the two directions are timed one after the other.
        const auto traceStart = Clock::now();
        if (traceAToB) {
            if (extended) launcher_.launchExtended(p1, p1.num_edges);
            else launcher_.launchMesh1ToMesh2(p1, p1.num_edges);
        }
        result.phaseTimings.traceAToBUs += elapsed(traceStart);
        const auto traceBToAStart = Clock::now();
        if (traceBToA) {
            if (extended) launcher_.launchExtended(p2, p2.num_edges);
            else launcher_.launchMesh2ToMesh1(p2, p2.num_edges);
        }
        result.phaseTimings.traceBToAUs += elapsed(traceBToAStart);
        unsigned int failed = 0;
        CUDA_CHECK(cudaMemcpy(&failed, stats, sizeof(failed), cudaMemcpyDeviceToHost));
        result.phaseTimings.traceUs += elapsed(traceStart);
        if (failed) {
            if (slots == maxSlots) throw std::runtime_error("Overlap hash table exhausted its supported capacity");
            slots = std::min(maxSlots, 2 * slots + 1);
            continue;
        }

        // Containment runs in the successful attempt, while its overlap table (freed per attempt) still exists.
        std::vector<MeshQueryResult> inside;
        std::vector<unsigned char> insideFlags;
        if (containmentQuery) {
            const auto containmentStart = Clock::now();
            const bool both = options.predicate == Predicate::Intersection;
            const float3 offset = moved ? options.offset : make_float3(0.0f, 0.0f, 0.0f);
            if (both || options.containment == ContainmentDirection::BInA)
                testContainment(resident, ContainmentDirection::BInA, restriction, offset, table, slots, result, inside,
                                insideFlags);
            if (both || options.containment == ContainmentDirection::AInB)
                testContainment(resident, ContainmentDirection::AInB, restriction, offset, table, slots, result, inside,
                                insideFlags);
            result.phaseTimings.containmentUs = elapsed(containmentStart);
        }

        // One output slot per hash slot guarantees space for every inserted pair.
        result.resultBufferBytes = checkedMultiply(slots, sizeof(MeshQueryResult));
        budget_.check(checkedAdd(result.resultBufferBytes, sizeof(int)), "query_compaction");
        MeshQueryResult* output = nullptr;
        CUDA_CHECK(cudaMalloc(&output, result.resultBufferBytes));
        std::unique_ptr<MeshQueryResult, DeviceRelease> ownOutput(output);
        budget_.observe("query_output_allocated");
        const auto compactStart = Clock::now();
        const int count = compact_hash_table_pairs(table, slots, output, static_cast<int>(slots));
        result.phaseTimings.compactionUs = elapsed(compactStart);

        const auto downloadStart = Clock::now();
        // A containment query returns only its inside pairs: the overlap pairs are counted, not downloaded.
        const bool overlapPairs = options.predicate != Predicate::Containment;
        result.pairs.resize(overlapPairs ? count : 0);
        if (count && overlapPairs) CUDA_CHECK(cudaMemcpy(result.pairs.data(), output,
            result.pairs.size() * sizeof(MeshQueryResult), cudaMemcpyDeviceToHost));
        std::vector<unsigned int> rawHits(overlapRawHitShards);
        CUDA_CHECK(cudaMemcpy(rawHits.data(), stats + 1, statsBytes - sizeof(unsigned int), cudaMemcpyDeviceToHost));
        result.rawHitCount = std::accumulate(rawHits.begin(), rawHits.end(), Bytes{0});
        result.phaseTimings.downloadUs = elapsed(downloadStart);
        if (containmentQuery) {
            // Overlap pairs (flag 0) first, then the inside pairs in (A, B) order; a pair inside in both directions
            // (coincident objects) appears once with both flags.
            result.overlapPairCount = static_cast<Bytes>(count);
            result.flags.assign(result.pairs.size(), 0);
            std::vector<size_t> order(inside.size());
            std::iota(order.begin(), order.end(), size_t{0});
            auto key = [&](size_t i) { return std::make_pair(inside[i].object_id_mesh1, inside[i].object_id_mesh2); };
            std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return key(x) < key(y); });
            const size_t overlapCount = result.pairs.size();
            for (const size_t i : order) {
                if (result.pairs.size() > overlapCount && key(i) == std::make_pair(result.pairs.back().object_id_mesh1,
                                                                                    result.pairs.back().object_id_mesh2)) {
                    result.flags.back() |= insideFlags[i];
                    continue;
                }
                result.pairs.push_back(inside[i]);
                result.flags.push_back(insideFlags[i]);
            }
            std::vector<size_t> ambiguous(result.ambiguousPairs.size());
            std::iota(ambiguous.begin(), ambiguous.end(), size_t{0});
            auto ambiguousKey = [&](size_t i) {
                const auto& pair = result.ambiguousPairs[i];
                return std::make_tuple(pair.object_id_mesh1, pair.object_id_mesh2, result.ambiguousFlags[i]);
            };
            std::sort(ambiguous.begin(), ambiguous.end(), [&](size_t x, size_t y) { return ambiguousKey(x) < ambiguousKey(y); });
            std::vector<MeshQueryResult> sortedPairs;
            std::vector<unsigned char> sortedFlags;
            for (const size_t i : ambiguous) {
                sortedPairs.push_back(result.ambiguousPairs[i]);
                sortedFlags.push_back(result.ambiguousFlags[i]);
            }
            result.ambiguousPairs = std::move(sortedPairs);
            result.ambiguousFlags = std::move(sortedFlags);
        }
        break;
    }

    result.benchmarkPhaseSumUs = result.phaseTimings.estimationUs + result.phaseTimings.traceUs
                               + result.phaseTimings.compactionUs + result.phaseTimings.downloadUs
                               + result.phaseTimings.masksUs + result.phaseTimings.containmentUs;
    CUDA_CHECK(cudaDeviceSynchronize());
    result.queryExecutionUs = elapsed(start);
    ++queries_; ++resident.completedQueries;
    resident.resultCount = result.pairs.size();
    resident.queryExecutionUs = result.queryExecutionUs;
    resident.benchmarkPhaseSumUs = result.benchmarkPhaseSumUs;
    resident.phaseTimings = result.phaseTimings;
    resident.rawHitCount = result.rawHitCount;
    resident.resultBufferBytes = result.resultBufferBytes;
    resident.estimatedPairCount = result.estimatedPairCount;
    resident.hashTableBytes = result.hashTableBytes;
    resident.estimationScratchBytes = result.estimationScratchBytes;
    resident.statsBytes = result.statsBytes;
    resident.hashAttempts = result.hashAttempts;
    resident.sizedPairCount = result.sizedPairCount;
    result.predicate = resident.predicate = options.predicate;
    result.containment = resident.containment = options.containment;
    resident.overlapPairCount = result.overlapPairCount;
    resident.bInA = result.bInA;
    resident.aInB = result.aInB;
    result.containmentSetupUs = resident.containmentSetupUs = containmentSetupUs;
    // Recorded after the timer stopped: descriptive only.
    result.directions = resident.directions = directions;
    // Edges that trace a ray: with a bitmask the launch covers every edge, but only the selected ones trace.
    result.activeEdgesAToB = resident.activeEdgesAToB = traceAToB ? restriction.a.edges : 0;
    result.activeEdgesBToA = resident.activeEdgesBToA = traceBToA ? restriction.b.edges : 0;
    result.sourceSelectionAToB = resident.sourceSelectionAToB = restriction.aToB;
    result.sourceSelectionBToA = resident.sourceSelectionBToA = restriction.bToA;
    result.offset = resident.offset = moved ? options.offset : make_float3(0.0f, 0.0f, 0.0f);
    result.selectedObjectsA = resident.selectedObjectsA = restriction.a.objects;
    result.selectedObjectsB = resident.selectedObjectsB = restriction.b.objects;
    result.extendedProgram = resident.extendedProgram = extended;
    if (pairHits) {
        // After the timer: download the hits and gather each traced object's edges.
        PairHitsResult out;
        out.objectA = pairHits->objectA;
        out.objectB = pairHits->objectB;
        out.limit = pairHits->limit;
        unsigned int count = 0;
        CUDA_CHECK(cudaMemcpy(&count, ownHitCount.get(), sizeof(count), cudaMemcpyDeviceToHost));
        out.hitCount = count;
        out.hits.resize(std::min(count, pairHits->limit));
        if (!out.hits.empty())
            CUDA_CHECK(cudaMemcpy(out.hits.data(), ownHits.get(), out.hits.size() * sizeof(PairHit), cudaMemcpyDeviceToHost));
        const float3 move = moved ? options.offset : make_float3(0.0f, 0.0f, 0.0f);
        auto shift = [](float3& v, const float3& by) { v = make_float3(v.x + by.x, v.y + by.y, v.z + by.z); };
        // Hits of B's edges lie on A's triangles, which the reported frame moves with A.
        for (auto& hit : out.hits) if (hit.direction == 1) for (auto& v : hit.vertices) shift(v, move);
        auto rays = [&](const MeshOverlapEdgesLaunchParams& p, const ResidentDataset& d, bool traced, const float3& by,
                        std::vector<int>& edges, std::vector<float3>& starts, std::vector<float3>& ends) {
            if (!traced) return;
            const size_t n = static_cast<size_t>(p.num_edges);
            edges.resize(n);
            starts.resize(n);
            ends.resize(n);
            if (!n) return;
            if (p.edge_list) {
                const Bytes bytes = checkedMultiply(n, sizeof(float3));
                budget_.check(checkedMultiply(bytes, 2), "query_pair_hit_rays");
                float3* gathered = nullptr;
                CUDA_CHECK(cudaMalloc(&gathered, 2 * bytes));
                std::unique_ptr<float3, DeviceRelease> own(gathered);
                gather_edges(p.edge_list, p.num_edges, d.edges.d_edge_starts, d.edges.d_edge_ends, gathered, gathered + n);
                CUDA_CHECK(cudaMemcpy(edges.data(), p.edge_list, n * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(starts.data(), gathered, bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ends.data(), gathered + n, bytes, cudaMemcpyDeviceToHost));
            } else {
                // The object is its dataset's only one (a full selection): every edge is its edge.
                std::iota(edges.begin(), edges.end(), 0);
                CUDA_CHECK(cudaMemcpy(starts.data(), d.edges.d_edge_starts, n * sizeof(float3), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ends.data(), d.edges.d_edge_ends, n * sizeof(float3), cudaMemcpyDeviceToHost));
            }
            for (auto& v : starts) shift(v, by);
            for (auto& v : ends) shift(v, by);
        };
        rays(p1, *resident.a, traceAToB, move, out.edgesA, out.startsA, out.endsA);
        rays(p2, *resident.b, traceBToA, make_float3(0.0f, 0.0f, 0.0f), out.edgesB, out.startsB, out.endsB);
        result.pairHits = std::move(out);
    }
    return result;
}

SweepResult QueryRuntime::sweepPair(const std::string& handle, const QueryOptions& options,
                                    const std::vector<float3>& offsets) {
    if (offsets.empty()) throw std::runtime_error("A sweep needs at least one offset");
    pair(handle);
    auto& resident = *pairs_.at(handle);
    budget_.begin();
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto start = Clock::now();
    auto p1 = parameters(*resident.a, *resident.b, 0), p2 = parameters(*resident.b, *resident.a, 1);
    p1.collect_all_hits = p2.collect_all_hits = options.collectAllHits;
    SweepResult result;
    result.directions = options.directions;
    constexpr Bytes maxSlots = std::numeric_limits<int>::max();
    constexpr Bytes statsBytes = (overlapRawHitShards + 1) * sizeof(unsigned int);
    // The grid estimate ignores masks and moves, so one per pair serves all its sweeps.
    if (!resident.sweepEstimate) {
        const auto estimateStart = Clock::now();
        EstimationMemory estimation;
        resident.sweepEstimate = estimateOverlapPairs(resident.a->geometry.grid, resident.b->geometry.grid,
                                                      0.001f, 0.8f, true, &budget_, &estimation);
        result.estimationUs = elapsed(estimateStart);
    } else {
        result.estimateCached = true;
    }
    result.estimatedPairCount = *resident.sweepEstimate;
    const auto masksStart = Clock::now();
    const auto restriction = restrictLaunch(resident, options, budget_, p1, p2);
    if (options.maskA || options.maskB) result.masksUs = elapsed(masksStart);

    const long long sizedFor = options.expectedPairs > 0 ? options.expectedPairs : *resident.sweepEstimate;
    result.sizedPairCount = sizedFor > 0 ? static_cast<Bytes>(sizedFor) : 0;
    Bytes slots = sizedFor > 0 ? std::min<Bytes>(estimatedOverlapHashSlots(sizedFor), maxSlots) : 1025;
    Bytes roomFor = result.sizedPairCount;
    // One table, its counters and one output buffer serve every offset; a regrow replaces all three.
    std::unique_ptr<unsigned long long, DeviceRelease> table;
    std::unique_ptr<unsigned int, DeviceRelease> stats;
    std::unique_ptr<MeshQueryResult, DeviceRelease> output;
    auto allocate = [&] {
        output.reset(); stats.reset(); table.reset();
        const Bytes tableBytes = checkedMultiply(slots, sizeof(unsigned long long));
        const Bytes outputBytes = checkedMultiply(slots, sizeof(MeshQueryResult));
        budget_.check(checkedAdd(checkedAdd(tableBytes, statsBytes), checkedAdd(outputBytes, sizeof(int))),
                      "sweep_buffers");
        unsigned long long* t = nullptr;
        CUDA_CHECK(cudaMalloc(&t, tableBytes));
        table.reset(t);
        unsigned int* counters = nullptr;
        CUDA_CHECK(cudaMalloc(&counters, statsBytes));
        stats.reset(counters);
        MeshQueryResult* o = nullptr;
        CUDA_CHECK(cudaMalloc(&o, outputBytes));
        output.reset(o);
        p1.hash_table = p2.hash_table = t;
        p1.hash_table_size = p2.hash_table_size = slots;
        p1.hash_insert_failed = p2.hash_insert_failed = counters;
        p1.raw_hit_counters = p2.raw_hit_counters = counters + 1;
        budget_.observe("sweep_buffers_allocated");
    };
    p1.use_hash_table = p2.use_hash_table = 1;
    allocate();
    result.points.reserve(offsets.size());
    for (const auto& offset : offsets) {
        SweepPoint point;
        const auto pointStart = Clock::now();
        point.offset = offset;
        point.sizedPairCount = roomFor;
        const bool moved = offset.x != 0.0f || offset.y != 0.0f || offset.z != 0.0f;
        point.extendedProgram = restriction.masked() || moved;
        p1.origin_offset = moved ? offset : make_float3(0.0f, 0.0f, 0.0f);
        p2.origin_offset = moved ? make_float3(-offset.x, -offset.y, -offset.z) : make_float3(0.0f, 0.0f, 0.0f);
        for (;;) {
            ++point.hashAttempts;
            CUDA_CHECK(cudaMemset(table.get(), 0xff, checkedMultiply(slots, sizeof(unsigned long long))));
            CUDA_CHECK(cudaMemset(stats.get(), 0, statsBytes));
            const auto traceStart = Clock::now();
            if (restriction.traceAToB) {
                if (point.extendedProgram) launcher_.launchExtended(p1, p1.num_edges);
                else launcher_.launchMesh1ToMesh2(p1, p1.num_edges);
            }
            if (restriction.traceBToA) {
                if (point.extendedProgram) launcher_.launchExtended(p2, p2.num_edges);
                else launcher_.launchMesh2ToMesh1(p2, p2.num_edges);
            }
            unsigned int failed = 0;
            CUDA_CHECK(cudaMemcpy(&failed, stats.get(), sizeof(failed), cudaMemcpyDeviceToHost));
            point.traceUs += elapsed(traceStart);
            if (failed) {
                if (slots == maxSlots) throw std::runtime_error("Overlap hash table exhausted its supported capacity");
                slots = std::min(maxSlots, 2 * slots + 1);
                roomFor = (slots - 1) / 2;
                allocate();
                continue;
            }
            point.resultCount = compact_hash_table_pairs(table.get(), slots, output.get(), static_cast<int>(slots));
            break;
        }
        point.hashTableBytes = checkedMultiply(slots, sizeof(unsigned long long));
        point.queryUs = elapsed(pointStart);
        result.points.push_back(point);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    result.sweepUs = elapsed(start);
    result.activeEdgesAToB = restriction.traceAToB ? restriction.a.edges : 0;
    result.activeEdgesBToA = restriction.traceBToA ? restriction.b.edges : 0;
    result.selectedObjectsA = restriction.a.objects;
    result.selectedObjectsB = restriction.b.objects;
    result.sourceSelectionAToB = restriction.aToB;
    result.sourceSelectionBToA = restriction.bToA;
    return result;
}
}
