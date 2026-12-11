#include "../runtime/QueryRuntime.h"
#include "BinaryIO.h"
#include "../ptx_utils.h"
#include <cmath>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

using Pairs = std::set<std::pair<int, int>>;
static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
static Pairs pairs(const pierce::RuntimeResult& result) {
    Pairs out;
    for (const auto& pair : result.pairs) out.emplace(pair.object_id_mesh1, pair.object_id_mesh2);
    require(out.size() == result.pairs.size(), "Duplicate results");
    return out;
}
// Axis-aligned boxes as a prepared dataset: 12 triangles and the 18 unique edges of each box, no grid.
struct Box { int object; float3 low, high; };
static GeometryData boxes(const std::vector<Box>& list) {
    static const int faces[12][3] = {{0, 2, 1}, {1, 2, 3}, {4, 5, 6}, {5, 7, 6}, {0, 1, 4}, {1, 5, 4},
                                     {2, 6, 3}, {3, 6, 7}, {0, 4, 2}, {2, 4, 6}, {1, 3, 5}, {3, 7, 5}};
    GeometryData g;
    for (const auto& box : list) {
        const auto base = static_cast<unsigned int>(g.vertices.size());
        for (int i = 0; i < 8; ++i)
            g.vertices.push_back(make_float3(i & 1 ? box.high.x : box.low.x, i & 2 ? box.high.y : box.low.y,
                                             i & 4 ? box.high.z : box.low.z));
        std::set<std::pair<unsigned int, unsigned int>> edges;
        for (const auto& face : faces) {
            g.indices.push_back(make_uint3(base + face[0], base + face[1], base + face[2]));
            g.triangleToObject.push_back(box.object);
            for (int k = 0; k < 3; ++k) {
                const unsigned int u = base + face[k], v = base + face[(k + 1) % 3];
                edges.insert({std::min(u, v), std::max(u, v)});
            }
        }
        for (const auto& [u, v] : edges) {
            g.edges.edgeStarts.push_back(g.vertices[u]);
            g.edges.edgeEnds.push_back(g.vertices[v]);
            g.edges.sourceObjectIds.push_back(box.object);
        }
    }
    g.totalTriangles = g.indices.size();
    return g;
}
// A copy of a dataset moved by dx along x, in float32 like the worker's offset.
static GeometryData translated(GeometryData g, float dx) {
    for (auto& vertex : g.vertices) vertex.x += dx;
    for (auto& edge : g.edges.edgeStarts) edge.x += dx;
    for (auto& edge : g.edges.edgeEnds) edge.x += dx;
    g.grid.hasGrid = false;
    return g;
}
// Checks a pair-hits result against the datasets on file: the rays are exactly the objects' edges (A's moved by
// moveA), and every hit's edge is one of those rays, its triangle belongs to the target object with the vertices on
// file (A's moved), and its crossing lies on the edge and on the triangle.
static void checkPairHits(const pierce::PairHitsResult& r, const GeometryData& a, const GeometryData& b, float moveA) {
    auto shifted = [](float3 v, float dx) { return make_float3(v.x + dx, v.y, v.z); };
    auto same = [](float3 u, float3 v) { return u.x == v.x && u.y == v.y && u.z == v.z; };
    auto checkRays = [&](const GeometryData& g, int object, float dx, const std::vector<int>& edges,
                         const std::vector<float3>& starts, const std::vector<float3>& ends) {
        size_t owned = 0;
        for (const int source : g.edges.sourceObjectIds) owned += source == object;
        require(edges.size() == owned && std::is_sorted(edges.begin(), edges.end()), "Pair hits: not the object's edges");
        for (size_t i = 0; i < edges.size(); ++i)
            require(g.edges.sourceObjectIds[edges[i]] == object && same(starts[i], shifted(g.edges.edgeStarts[edges[i]], dx)) &&
                    same(ends[i], shifted(g.edges.edgeEnds[edges[i]], dx)), "Pair hits: a ray differs from its edge");
    };
    checkRays(a, r.objectA, moveA, r.edgesA, r.startsA, r.endsA);
    checkRays(b, r.objectB, 0.0f, r.edgesB, r.startsB, r.endsB);
    for (const auto& hit : r.hits) {
        const bool fromA = hit.direction == 0;
        const auto& source = fromA ? a : b;
        const auto& target = fromA ? b : a;
        const auto& edges = fromA ? r.edgesA : r.edgesB;
        const auto found = std::lower_bound(edges.begin(), edges.end(), hit.edge);
        require(found != edges.end() && *found == hit.edge, "Pair hits: a hit's edge is not a ray");
        require(target.triangleToObject[hit.triangle] == (fromA ? r.objectB : r.objectA), "Pair hits: a triangle of another object");
        const uint3 corners = target.indices[hit.triangle];
        const float dx = fromA ? 0.0f : moveA;
        require(same(hit.vertices[0], shifted(target.vertices[corners.x], dx)) &&
                same(hit.vertices[1], shifted(target.vertices[corners.y], dx)) &&
                same(hit.vertices[2], shifted(target.vertices[corners.z], dx)), "Pair hits: triangle vertices differ");
        const float3 start = shifted(source.edges.edgeStarts[hit.edge], fromA ? moveA : 0.0f);
        const float3 end = shifted(source.edges.edgeEnds[hit.edge], fromA ? moveA : 0.0f);
        const double ex = end.x - start.x, ey = end.y - start.y, ez = end.z - start.z;
        const double length = std::sqrt(ex * ex + ey * ey + ez * ez);
        require(hit.t > 0 && hit.t <= length * (1 + 1e-6), "Pair hits: t is off the edge");
        const double px = start.x + ex / length * hit.t, py = start.y + ey / length * hit.t, pz = start.z + ez / length * hit.t;
        const auto& v0 = hit.vertices[0], & v1 = hit.vertices[1], & v2 = hit.vertices[2];
        const double ux = v1.x - v0.x, uy = v1.y - v0.y, uz = v1.z - v0.z, wx = v2.x - v0.x, wy = v2.y - v0.y, wz = v2.z - v0.z;
        const double nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
        const double norm = std::sqrt(nx * nx + ny * ny + nz * nz);
        const double scale = 1 + std::abs(px) + std::abs(py) + std::abs(pz);
        require(norm > 0 && std::abs((px - v0.x) * nx + (py - v0.y) * ny + (pz - v0.z) * nz) / norm <= 1e-5 * scale,
                "Pair hits: the crossing is off its triangle's plane");
    }
}
static size_t freeBytes() {
    CUDA_CHECK(cudaDeviceSynchronize());
    size_t free = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    return free;
}
int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: pierce_runtime_verify a.pre b.pre baseline.csv zero.pre\n";
        return 1;
    }
    try {
        Pairs expected, baseline;
        for (int group = 0; group < 200; ++group)
            for (int a = 0; a < 5; ++a) for (int b = 0; b < 5; ++b)
                expected.emplace(group * 5 + a, group * 5 + b);
        std::ifstream csv(argv[3]);
        require(bool(csv), "Baseline CSV missing");
        std::string line;
        std::getline(csv, line);
        while (std::getline(csv, line)) {
            std::istringstream row(line);
            int a, b; char comma;
            require(bool(row >> a >> comma >> b) && comma == ',', "Invalid baseline CSV");
            require(baseline.emplace(a, b).second, "Duplicate baseline pair");
        }
        require(baseline == expected, "Baseline differs from analytical cube result");
        pierce::QueryRuntime runtime(detectPTXPath("mesh_overlap_edges.ptx"));
        bool rejected = false;
        try { runtime.queryPair("bad"); } catch (const std::exception&) { rejected = true; }
        require(rejected, "Query before load accepted");
        runtime.loadPair("small", argv[1], argv[2]);
        const auto a = runtime.pairs().begin()->second->handle, b = runtime.pairs().begin()->second->handle;
        const auto residentBytes = runtime.datasetBytes();
        require(residentBytes > 0, "Missing resident allocations");
        size_t afterSecond = 0;
        for (int i = 0; i < 100; ++i) {
            require(pairs(runtime.queryPair(a)) == baseline, "Resident results differ from baseline");
            require(runtime.pairs().begin()->second->handle == a && runtime.pairs().begin()->second->handle == b, "Handles changed");
            require(runtime.datasetBytes() == residentBytes, "Resident allocations grew");
            if (i == 1) afterSecond = freeBytes();
        }
        require(runtime.reads() == 2 && runtime.uploads() == 2 && runtime.builds() == 2,
                "Repeated queries rebuilt datasets");
        {
            // Single-direction runs: each finds a subset, together exactly the full result.
            const auto aToB = pairs(runtime.queryPair(a, false, expected.size(), pierce::TraceDirections::AToB));
            const auto bToA = pairs(runtime.queryPair(a, false, expected.size(), pierce::TraceDirections::BToA));
            Pairs both = aToB;
            both.insert(bToA.begin(), bToA.end());
            require(!aToB.empty() && !bToA.empty() && both == baseline, "Single-direction results differ from the full result");
            require(pairs(runtime.queryPair(a)) == baseline, "Full query changed after single-direction runs");
        }
        {
            // Pair hits record the crossings between one object of A and one of B. Their count is the pair's raw
            // hits; a pair the join does not find has none.
            const auto geometryA = RaySpace::IO::readBinaryFile(argv[1]);
            const auto geometryB = RaySpace::IO::readBinaryFile(argv[2]);
            const auto [objectA, objectB] = *expected.begin();
            pierce::PairHitsRequest request{objectA, objectB, 10000};
            pierce::QueryOptions options;
            options.pairHits = &request;
            options.expectedPairs = 1;
            const auto found = runtime.queryPair(a, options);
            require(pairs(found) == Pairs{{objectA, objectB}} && found.pairHits && found.extendedProgram &&
                    found.selectedObjectsA == 1 && found.selectedObjectsB == 1, "Pair hits: the pair");
            const auto& hits = *found.pairHits;
            require(hits.hitCount > 0 && hits.hitCount == found.rawHitCount && hits.hits.size() == hits.hitCount,
                    "Pair hits: the hit count differs from the raw hits");
            checkPairHits(hits, geometryA, geometryB, 0.0f);
            request.limit = 1;
            const auto limited = runtime.queryPair(a, options);
            require(limited.pairHits->hitCount == hits.hitCount && limited.pairHits->hits.size() == 1, "Pair hits: the limit");
            int other = 0;
            while (expected.count({objectA, other})) ++other;
            request = {objectA, other, 10000};
            const auto none = runtime.queryPair(a, options);
            require(pairs(none).empty() && none.pairHits->hitCount == 0 && none.pairHits->hits.empty(),
                    "Pair hits for a pair the join does not find");
            require(pairs(runtime.queryPair(a)) == baseline, "Full query changed after pair hits");
        }
        {
            // Masks: a restricted query equals the full result filtered to the selected objects, for source
            // and target restrictions alone and together, single directions, and a table forced to regrow.
            const auto& resident = runtime.pair(a);
            auto mask = [](const pierce::ResidentDataset& d, auto keep) {
                pierce::ObjectMask m((d.objectCount + 31) / 32, 0);
                for (int o = 0; o < d.objectCount; ++o) if (keep(o)) m[o >> 5] |= 1u << (o & 31);
                return m;
            };
            const auto maskA = mask(*resident.a, [](int o) { return o % 3 == 0; });
            const auto maskB = mask(*resident.b, [](int o) { return o % 2 == 0 || o % 7 == 1; });
            const auto everyA = mask(*resident.a, [](int) { return true; });
            const auto noneB = mask(*resident.b, [](int) { return false; });
            auto bit = [](const pierce::ObjectMask& m, int o) { return (m[o >> 5] >> (o & 31)) & 1u; };
            auto filtered = [&](const pierce::ObjectMask* ma, const pierce::ObjectMask* mb) {
                Pairs out;
                for (const auto& pr : baseline)
                    if ((!ma || bit(*ma, pr.first)) && (!mb || bit(*mb, pr.second))) out.insert(pr);
                return out;
            };
            auto edgesOf = [](const pierce::ResidentDataset& d, const pierce::ObjectMask& m) {
                pierce::Bytes edges = 0;
                for (int o = 0; o < d.objectCount; ++o) if ((m[o >> 5] >> (o & 31)) & 1u) edges += d.objectEdgeCounts[o];
                return edges;
            };
            for (const auto& [ma, mb] : std::vector<std::pair<const pierce::ObjectMask*, const pierce::ObjectMask*>>{
                     {&maskA, nullptr}, {nullptr, &maskB}, {&maskA, &maskB}}) {
                pierce::QueryOptions options;
                options.maskA = ma;
                options.maskB = mb;
                const auto expectedPairs = filtered(ma, mb);
                require(!expectedPairs.empty() && expectedPairs.size() < baseline.size(), "Mask fixture selects nothing or everything");
                const auto both = runtime.queryPair(a, options);
                require(pairs(both) == expectedPairs && both.extendedProgram, "Masked query differs from the filtered result");
                require(both.activeEdgesAToB == (ma ? edgesOf(*resident.a, *ma) : resident.a->edges.num_edges) &&
                        both.activeEdgesBToA == (mb ? edgesOf(*resident.b, *mb) : resident.b->edges.num_edges),
                        "Masked query traced unselected source edges");
                // A's selection (a third of its edges) is compacted into a list, B's (over half) checked by bitmask.
                require((!ma || both.sourceSelectionAToB == pierce::SourceSelection::List) &&
                        (!mb || both.sourceSelectionBToA == pierce::SourceSelection::Mask),
                        "Masked query did not use both source-selection paths");
                options.directions = pierce::TraceDirections::AToB;
                auto aToB = pairs(runtime.queryPair(a, options));
                options.directions = pierce::TraceDirections::BToA;
                const auto bToA = pairs(runtime.queryPair(a, options));
                aToB.insert(bToA.begin(), bToA.end());
                require(aToB == expectedPairs, "Masked single-direction union differs from the filtered result");
                options.directions = pierce::TraceDirections::Both;
                options.expectedPairs = 1;
                // A table sized for one pair still has 1025 slots, so only larger results must regrow.
                const auto regrown = runtime.queryPair(a, options);
                require((regrown.hashAttempts > 1 || expectedPairs.size() <= 1024) && pairs(regrown) == expectedPairs,
                        "Masked query did not regrow exactly");
            }
            pierce::QueryOptions every;
            every.maskA = &everyA;
            const auto all = runtime.queryPair(a, every);
            require(pairs(all) == baseline && !all.extendedProgram && all.selectedObjectsA == static_cast<pierce::Bytes>(resident.a->objectCount),
                    "A mask selecting every object did not run the plain query");
            pierce::QueryOptions none;
            none.maskB = &noneB;
            const auto empty = runtime.queryPair(a, none);
            require(empty.pairs.empty() && empty.activeEdgesAToB == 0 && empty.activeEdgesBToA == 0,
                    "An empty mask traced edges or returned pairs");
            pierce::ObjectMask wrongSize(maskA.size() + 1, 0);
            pierce::QueryOptions wrong;
            wrong.maskA = &wrongSize;
            rejected = false;
            try { runtime.queryPair(a, wrong); } catch (const std::exception&) { rejected = true; }
            require(rejected, "A mask of the wrong size was accepted");
            require(pairs(runtime.queryPair(a)) == baseline, "Full query changed after masked runs");
        }
        const auto afterHundred = freeBytes();
        // Driver caches and other desktop GPU clients may move global free memory.
        require(afterHundred + (16ULL << 20) >= afterSecond, "GPU free memory declined by over 16 MiB");
        runtime.unloadPair(runtime.pairs().begin()->first);
        require(runtime.datasetBytes() == 0 && runtime.pairs().empty(), "Unload retained dataset allocations");
        const auto unloadedBaseline = freeBytes();
        for (int cycle = 0; cycle < 5; ++cycle) {
            runtime.loadPair("small", argv[1], argv[2]);
            rejected = false;
            try { runtime.queryPair(a); } catch (const std::exception&) { rejected = true; }
            require(rejected, "Stale handles accepted");
            require(pairs(runtime.queryPair(runtime.pairs().begin()->second->handle)) == expected, "Reload differs");
            runtime.unloadPair(runtime.pairs().begin()->first);
            require(runtime.datasetBytes() == 0, "Unload did not release tracked allocations");
        }
        require(freeBytes() + (16ULL << 20) >= unloadedBaseline, "Reload cycles leaked GPU memory");
        rejected = false;
        try { runtime.loadPair("small", argv[1], std::string(argv[2]) + ".missing"); }
        catch (const std::exception&) { rejected = true; }
        require(rejected && runtime.pairs().empty() && runtime.datasetBytes() == 0, "Pair load was not atomic");
        auto zero = RaySpace::IO::readBinaryFile(argv[2]);
        zero.grid.hasGrid = false;
        require(RaySpace::IO::writeBinaryFile(argv[4], zero), "Could not write underestimation fixture");
        const auto ab = runtime.loadPair("AB", argv[1], argv[2]).handle;
        const auto buildsBeforeAC = runtime.builds();
        require(runtime.pair(ab).a->geometry.vertices.empty() &&
                runtime.pair(ab).a->geometry.edges.edgeStarts.empty(), "Host staging arrays retained");
        const auto underestimated = runtime.loadPair("underestimate", argv[1], argv[4]).handle;
        require(runtime.builds() == buildsBeforeAC + 1 &&
                runtime.pair(ab).a == runtime.pair(underestimated).a, "A was not reused");
        require(pairs(runtime.queryPair(ab)) == expected, "A-B changed after loading A-C");
        runtime.unloadPair(ab);
        auto recovered = runtime.queryPair(underestimated);
        require(recovered.estimatedPairCount == 0 && recovered.hashTableBytes > 1025 * sizeof(unsigned long long)
                && recovered.rawHitCount == 70000 && pairs(recovered) == expected,
                "Underestimated query did not grow the hash table and recover the full result");
        runtime.unloadPair(underestimated);
        for (auto& vertex : zero.vertices) vertex.x += 10000;
        for (auto& edge : zero.edges.edgeStarts) edge.x += 10000;
        for (auto& edge : zero.edges.edgeEnds) edge.x += 10000;
        require(RaySpace::IO::writeBinaryFile(argv[4], zero), "Could not write zero fixture");
        runtime.loadPair("small", argv[1], argv[4]);
        require(runtime.queryPair(runtime.pairs().begin()->second->handle).pairs.empty(), "Zero fixture returned pairs");
        runtime.unloadPair(runtime.pairs().begin()->first);
        const std::string fixtures = argv[4];
        auto write = [&](const std::string& suffix, const GeometryData& g) {
            require(RaySpace::IO::writeBinaryFile(fixtures + suffix, g), "Could not write a fixture");
            return fixtures + suffix;
        };
        auto handleOf = [&](const std::string& key) {
            for (const auto& entry : runtime.pairs()) if (entry.second->key == key) return entry.second->handle;
            throw std::runtime_error("Missing pair " + key);
        };
        {
            // Offsets equal a translated copy, away from contact. The cube workload with B shifted by +10000 in x
            // (the zero fixture): moving A by the same offset restores every pair, as does a translated copy of A.
            runtime.loadPair("shifted", argv[1], argv[4]);
            pierce::QueryOptions move;
            move.offset = make_float3(10000.0f, 0.0f, 0.0f);
            move.expectedPairs = expected.size();
            const auto moved = runtime.queryPair(handleOf("shifted"), move);
            require(pairs(moved) == expected && moved.extendedProgram && moved.offset.x == 10000.0f,
                    "Moving A by the shift did not restore the cube pairs");
            const auto movedA = write(".moved-a.pre", translated(RaySpace::IO::readBinaryFile(argv[1]), 10000.0f));
            runtime.loadPair("translated", movedA, argv[4]);
            require(pairs(runtime.queryPair(handleOf("translated"), false, expected.size())) == expected,
                    "The translated copy of A differs from the cube pairs");
            {
                // A sweep counts what the single queries find at each offset. One table serves all offsets: sized
                // for 1 pair, it regrows at the first offset that overflows it and is kept for the offsets after.
                const std::vector<float3> offsets{make_float3(0, 0, 0), make_float3(10000.0f, 0, 0),
                                                  make_float3(5000.0f, 0, 0), make_float3(10000.0f, 0, 0)};
                pierce::QueryOptions options;
                options.expectedPairs = 1;
                const auto sweep = runtime.sweepPair(handleOf("shifted"), options, offsets);
                require(sweep.points.size() == offsets.size() && !sweep.estimateCached, "Sweep shape");
                for (size_t i = 0; i < offsets.size(); ++i) {
                    auto single = options;
                    single.offset = offsets[i];
                    const auto one = runtime.queryPair(handleOf("shifted"), single);
                    require(sweep.points[i].resultCount == one.pairs.size() &&
                            sweep.points[i].extendedProgram == one.extendedProgram, "A sweep point differs from its query");
                }
                require(sweep.points[0].resultCount == 0 && !sweep.points[0].extendedProgram &&
                        sweep.points[1].resultCount == expected.size() && sweep.points[3].resultCount == expected.size(),
                        "Sweep counts differ from the cube pairs");
                // A 1-pair table has 1025 slots, so only a larger result regrows it. The offsets after the regrow
                // keep the grown table, sized (by the 2n + 1 convention) for half its slots.
                const auto grownSlots = sweep.points[1].hashTableBytes / sizeof(unsigned long long);
                if (expected.size() > 1024)
                    require(sweep.points[1].hashAttempts > 1 && sweep.points[2].hashAttempts == 1 &&
                            sweep.points[3].hashAttempts == 1 && sweep.points[3].hashTableBytes == sweep.points[1].hashTableBytes &&
                            sweep.points[2].sizedPairCount == (grownSlots - 1) / 2 && sweep.points[1].sizedPairCount == 1,
                            "The sweep did not keep its regrown table");
                // Masks: the sweep counts the moved pairs of the selected objects; the estimate is now cached.
                const auto& resident = runtime.pair(handleOf("shifted"));
                auto mask = [](const pierce::ResidentDataset& d, auto keep) {
                    pierce::ObjectMask m((d.objectCount + 31) / 32, 0);
                    for (int o = 0; o < d.objectCount; ++o) if (keep(o)) m[o >> 5] |= 1u << (o & 31);
                    return m;
                };
                const auto maskA = mask(*resident.a, [](int o) { return o % 3 == 0; });
                const auto maskB = mask(*resident.b, [](int o) { return o % 2 == 0; });
                size_t selected = 0;
                for (const auto& pr : expected) selected += pr.first % 3 == 0 && pr.second % 2 == 0;
                options.maskA = &maskA;
                options.maskB = &maskB;
                const auto masked = runtime.sweepPair(handleOf("shifted"), options, offsets);
                require(masked.estimateCached && masked.estimationUs == 0 && masked.points[1].resultCount == selected &&
                        masked.points[2].resultCount == 0 && masked.points[0].extendedProgram, "Masked sweep");
                options.offset = offsets[1];
                require(runtime.queryPair(handleOf("shifted"), options).pairs.size() == selected, "Masked moved query");
            }
            runtime.unloadPair(handleOf("shifted"));
            runtime.unloadPair(handleOf("translated"));

            // Two boxes 0.5 apart along x: A = [0,1]^3, B = [1.5,2.5] x [0.25,0.75]^2. Moving A by d + s/2 = 1
            // overlaps half of B; by d - eps = 0.49 (or past B, 2.6, or away, -1) finds nothing. Each offset query
            // equals the plain query on A translated by the same amount, in both directions together and apart.
            const GeometryData boxA = boxes({{0, make_float3(0, 0, 0), make_float3(1, 1, 1)}});
            const auto pathA = write(".box-a.pre", boxA);
            const auto pathB = write(".box-b.pre", boxes({{0, make_float3(1.5f, 0.25f, 0.25f), make_float3(2.5f, 0.75f, 0.75f)}}));
            runtime.loadPair("boxes", pathA, pathB);
            for (const float dx : {1.0f, 0.49f, 2.6f, -1.0f, 0.75f, 2.25f}) {
                pierce::QueryOptions options;
                options.offset = make_float3(dx, 0.0f, 0.0f);
                options.expectedPairs = 1;
                const auto movedPairs = pairs(runtime.queryPair(handleOf("boxes"), options));
                options.directions = pierce::TraceDirections::AToB;
                auto union_ = pairs(runtime.queryPair(handleOf("boxes"), options));
                options.directions = pierce::TraceDirections::BToA;
                const auto bToA = pairs(runtime.queryPair(handleOf("boxes"), options));
                union_.insert(bToA.begin(), bToA.end());
                const auto copy = write(".box-a-moved.pre", translated(boxA, dx));
                runtime.loadPair("boxes-translated", copy, pathB);
                const auto translatedPairs = pairs(runtime.queryPair(handleOf("boxes-translated"), false, 1));
                runtime.unloadPair(handleOf("boxes-translated"));
                const bool overlaps = dx > 0.5f && dx < 2.5f;
                require(movedPairs == translatedPairs && union_ == movedPairs &&
                        movedPairs.size() == (overlaps ? 1u : 0u), "A box offset differs from its translated copy");
            }
            {
                std::vector<float3> offsets;
                for (const float dx : {1.0f, 0.49f, 2.6f, -1.0f, 0.75f, 2.25f, 0.0f}) offsets.push_back(make_float3(dx, 0, 0));
                pierce::QueryOptions options;
                options.expectedPairs = 1;
                const auto sweep = runtime.sweepPair(handleOf("boxes"), options, offsets);
                for (size_t i = 0; i < offsets.size(); ++i)
                    require(sweep.points[i].resultCount == (offsets[i].x > 0.5f && offsets[i].x < 2.5f ? 1u : 0u),
                            "A box sweep point differs from its translated copy");
            }
            {
                // Pair hits with A moved by 1 along x: B's edges along x cross A's moved face x = 2 half-way.
                pierce::PairHitsRequest request{0, 0, 10000};
                pierce::QueryOptions options;
                options.pairHits = &request;
                options.offset = make_float3(1.0f, 0.0f, 0.0f);
                const auto moved = runtime.queryPair(handleOf("boxes"), options);
                const auto& hits = *moved.pairHits;
                checkPairHits(hits, RaySpace::IO::readBinaryFile(pathA), RaySpace::IO::readBinaryFile(pathB), 1.0f);
                size_t throughFace = 0;
                for (const auto& hit : hits.hits)
                    throughFace += hit.direction == 1 && std::abs(hit.t - 0.5f) < 1e-5f && hit.vertices[0].x == 2.0f &&
                                   hit.vertices[1].x == 2.0f && hit.vertices[2].x == 2.0f;
                require(pairs(moved) == Pairs{{0, 0}} && throughFace >= 4, "Pair hits on the moved boxes");
            }
            runtime.unloadPair(handleOf("boxes"));
        }
        {
            // A needle through a slab is found from the needle's edges only: the slab's edges (its rim and face
            // diagonals) never reach the needle, which stands off both diagonals.
            const auto slab = write(".slab.pre", boxes({{0, make_float3(0, 0, 0), make_float3(10, 10, 0.2f)}}));
            const auto needle = write(".needle.pre", boxes({{0, make_float3(2.95f, 4.95f, -1), make_float3(3.05f, 5.05f, 1)}}));
            runtime.loadPair("needle", slab, needle);
            const auto h = handleOf("needle");
            const auto fromSlab = pairs(runtime.queryPair(h, false, 1, pierce::TraceDirections::AToB));
            const auto fromNeedle = pairs(runtime.queryPair(h, false, 1, pierce::TraceDirections::BToA));
            const auto both = pairs(runtime.queryPair(h, false, 1));
            require(fromSlab.empty() && fromNeedle == Pairs{{0, 0}} && both == fromNeedle,
                    "The needle through the slab was not found from the needle's side only");
            runtime.unloadPair(h);
        }
        std::cout << "PASS: 100 resident queries, full baseline/analytical pair equality, single-direction union, masked = filtered, "
                     "offsets = translated copies, sweeps = single queries, pair hits on file, needle through slab, stable handles and indexes, "
                     "5 reload cycles, stale handles, atomic failure, underestimated and zero results.\n"
                  << "Resident dataset GPU bytes: " << residentBytes << "; free bytes after queries 2/100: "
                  << afterSecond << "/" << afterHundred << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
