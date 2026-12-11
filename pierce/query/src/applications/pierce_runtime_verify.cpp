#include "../runtime/QueryRuntime.h"
#include "BinaryIO.h"
#include "../ptx_utils.h"
#include <fstream>
#include <iostream>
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
        std::cout << "PASS: 100 resident queries, full baseline/analytical pair equality, single-direction union, masked = filtered, "
                     "stable handles and indexes, "
                     "5 reload cycles, stale handles, atomic failure, underestimated and zero results.\n"
                  << "Resident dataset GPU bytes: " << residentBytes << "; free bytes after queries 2/100: "
                  << afterSecond << "/" << afterHundred << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
