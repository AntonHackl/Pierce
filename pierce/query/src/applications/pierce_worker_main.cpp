#include "../runtime/QueryRuntime.h"
#include "../ptx_utils.h"
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/json_parser.hpp>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

// PropertyTree is already supplied by Pierce's Boost dependency. Only request
// parsing uses it; responses explicitly encode numeric and boolean JSON types.
static std::string quote(const std::string& text) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else out << c;
    }
    out << '"';
    return out.str();
}

static std::string memoryJson(const pierce::MemorySnapshot& m) {
    std::ostringstream out;
    out << "{\"device\":" << quote(m.device) << ",\"totalBytes\":" << m.total
        << ",\"freeBytes\":" << m.free << ",\"reservedBytes\":" << m.reserve() << "}";
    return out.str();
}
// Process memory as the operating system reports it: peak and current resident bytes.
static std::string hostMemoryJson() {
    unsigned long long peak = 0, current = 0;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    counters.cb = sizeof(counters);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) {
        peak = counters.PeakWorkingSetSize;
        current = counters.WorkingSetSize;
    }
#else
    rusage usage{};
    if (!getrusage(RUSAGE_SELF, &usage)) peak = static_cast<unsigned long long>(usage.ru_maxrss) * 1024;
#endif
    std::ostringstream out;
    out << "{\"peakBytes\":" << peak << ",\"currentBytes\":" << current << "}";
    return out.str();
}
static std::string datasetJson(const pierce::ResidentDataset& d) {
    std::ostringstream out;
    out << "{\"serial\":" << d.serial << ",\"path\":" << quote(d.version.path.string())
        << ",\"loadUs\":" << d.loadUs
        << ",\"vertexBytes\":" << d.vertexBytes() << ",\"indexBytes\":" << d.indexBytes()
        << ",\"triangleObjectBytes\":" << d.triangleObjectBytes()
        << ",\"edgeEndpointBytes\":" << d.edgeEndpointBytes() << ",\"edgeObjectBytes\":" << d.edgeObjectBytes()
        << ",\"bvhBytes\":" << d.bvhBytes() << ",\"bvhBuildScratchBytes\":" << d.bvhBuildScratchBytes()
        << ",\"allocatedBytes\":" << d.allocatedBytes() << "}";
    return out.str();
}
static std::string pairJson(const pierce::ResidentPair& p) {
    std::ostringstream out;
    out << "{\"key\":" << quote(p.key) << ",\"pairHandle\":" << quote(p.handle)
        << ",\"datasetLoadUs\":" << p.loadUs << ",\"datasetGpuBytes\":" << p.allocatedBytes()
        << ",\"completedQueries\":" << p.completedQueries
        << ",\"datasetSerials\":[" << p.a->serial << ',' << p.b->serial << "],\"lastResult\":";
    if (!p.completedQueries) out << "null";
    else out << "{\"resultCount\":" << p.resultCount << ",\"queryExecutionUs\":" << p.queryExecutionUs
             << ",\"benchmarkPhaseSumUs\":" << p.benchmarkPhaseSumUs << ",\"rawHitCount\":" << p.rawHitCount
             << ",\"resultBufferBytes\":" << p.resultBufferBytes
             << ",\"estimatedPairCount\":" << p.estimatedPairCount
             << ",\"hashTableBytes\":" << p.hashTableBytes
             << ",\"estimationScratchBytes\":" << p.estimationScratchBytes
             << ",\"statsBytes\":" << p.statsBytes << ",\"hashAttempts\":" << p.hashAttempts
             << ",\"sizedPairCount\":" << p.sizedPairCount
             << ",\"phaseTimingsUs\":{\"estimation\":" << p.phaseTimings.estimationUs
             << ",\"trace\":" << p.phaseTimings.traceUs
             << ",\"traceAToB\":" << p.phaseTimings.traceAToBUs
             << ",\"traceBToA\":" << p.phaseTimings.traceBToAUs
             << ",\"compaction\":" << p.phaseTimings.compactionUs
             << ",\"download\":" << p.phaseTimings.downloadUs << "}}";
    out << "}";
    return out.str();
}
static std::string statusJson(pierce::QueryRuntime* runtime, long long initializationUs,
                              const pierce::RuntimeResult* query = nullptr) {
    std::ostringstream out;
    out << "{\"runtimeInitializationUs\":" << initializationUs << ",\"pairs\":[";
    bool first = true;
    if (runtime) for (const auto& entry : runtime->pairs()) {
        if (!first) out << ',';
        first = false;
        out << pairJson(*entry.second);
    }
    out << "],\"datasetReads\":" << (runtime ? runtime->reads() : 0)
        << ",\"datasetUploads\":" << (runtime ? runtime->uploads() : 0)
        << ",\"indexBuilds\":" << (runtime ? runtime->builds() : 0)
        << ",\"pipelineCreations\":" << (runtime ? 1 : 0)
        << ",\"completedQueries\":" << (runtime ? runtime->queries() : 0)
        << ",\"datasetGpuBytes\":" << (runtime ? runtime->datasetBytes() : 0)
        << ",\"runtimeGpuBytes\":" << (runtime ? runtime->runtimeBytes() : 0)
        << ",\"temporaryQueryGpuBytes\":0,\"memory\":" << (runtime ? memoryJson(runtime->memory()) : "null")
        << ",\"hostMemory\":" << hostMemoryJson() << ",\"datasets\":[";
    first = true;
    std::set<const pierce::ResidentDataset*> listed;
    if (runtime) for (const auto& entry : runtime->pairs()) {
        for (const auto* dataset : {entry.second->a.get(), entry.second->b.get()}) {
            if (!listed.insert(dataset).second) continue;
            if (!first) out << ',';
            first = false;
            out << datasetJson(*dataset);
        }
    }
    out << "],\"checkpoints\":[";
    first = true;
    if (runtime) for (const auto& point : runtime->checkpoints()) {
        if (!first) out << ',';
        first = false;
        out << "{\"stage\":" << quote(point.stage) << ",\"requiredBytes\":" << point.required
            << ",\"observed\":" << (point.observed ? "true" : "false")
            << ",\"memory\":" << memoryJson(point.memory) << "}";
    }
    out << ']';
    if (query) {
        out << ",\"resultPairs\":[";
        bool firstPair = true;
        for (const auto& pair : query->pairs) {
            if (!firstPair) out << ',';
            firstPair = false;
            out << '[' << pair.object_id_mesh1 << ',' << pair.object_id_mesh2 << ']';
        }
        out << ']';
    }
    out << '}';
    return out.str();
}
int main(int argc, char** argv) {
    std::string ptx = detectPTXPath("mesh_overlap_edges.ptx");
    // --profile-memory records device snapshots after allocations; --no-share gives every pair its own
    // copy of each dataset. Both exist for memory measurements; the demo runs without them.
    bool profileMemory = false, shareDatasets = true;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--ptx" && i + 1 < argc) ptx = argv[++i];
        else if (arg == "--profile-memory") profileMemory = true;
        else if (arg == "--no-share") shareDatasets = false;
        else { std::cerr << "Usage: pierce_worker [--ptx file] [--profile-memory] [--no-share]\n"; return 1; }
    }
    std::ostream protocol(std::cout.rdbuf());
    std::cout.rdbuf(std::cerr.rdbuf());
    std::unique_ptr<pierce::QueryRuntime> runtime;
    long long initializationUs = 0;
    auto initialize = [&] {
        if (runtime) return;
        const auto start = std::chrono::steady_clock::now();
        runtime = std::make_unique<pierce::QueryRuntime>(ptx, pierce::MemoryProvider{}, false, shareDatasets);
        runtime->setObservingMemory(profileMemory);
        CUDA_CHECK(cudaDeviceSynchronize());
        initializationUs = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count();
    };
    std::string line;
    while (std::getline(std::cin, line)) {
        std::string id;
        bool shutdown = false;
        try {
            boost::property_tree::ptree request;
            std::istringstream input(line);
            boost::property_tree::read_json(input, request);
            id = request.get<std::string>("id");
            if (id.empty() || request.get<int>("version") != 3)
                throw std::runtime_error("Expected nonempty id and protocol version 3");
            const auto command = request.get<std::string>("command");
            std::optional<pierce::RuntimeResult> query;
            if (command == "load") {
                auto key = request.get<std::string>("key");
                auto a = request.get<std::string>("mesh1"), b = request.get<std::string>("mesh2");
                if (key.empty() || a.empty() || b.empty()) throw std::runtime_error("Key and both paths are required");
                initialize();
                runtime->loadPair(key, a, b);
            } else if (command == "init") {
                initialize();
            } else if (command == "query") {
                if (!runtime) throw std::runtime_error("Load a pair before querying");
                const auto directions = request.get<std::string>("directions", "both");
                if (directions != "both" && directions != "aToB" && directions != "bToA")
                    throw std::runtime_error("directions must be both, aToB or bToA");
                auto result = runtime->queryPair(request.get<std::string>("pairHandle"),
                                                 request.get<bool>("collectAllHits", false),
                                                 request.get<long long>("expectedPairCount", 0),
                                                 directions == "aToB" ? pierce::TraceDirections::AToB :
                                                 directions == "bToA" ? pierce::TraceDirections::BToA :
                                                                        pierce::TraceDirections::Both);
                if (request.get<bool>("includePairs", false)) query = std::move(result);
            } else if (command == "unload") {
                if (!runtime) throw std::runtime_error("Pair is unloaded");
                runtime->unloadPair(request.get<std::string>("pairHandle"));
            } else if (command == "shutdown") {
                runtime.reset();
                shutdown = true;
            } else if (command != "status") throw std::runtime_error("Unknown command");
            protocol << "{\"version\":3,\"id\":" << quote(id) << ",\"ok\":true,\"data\":"
                     << statusJson(runtime.get(), initializationUs, query ? &*query : nullptr) << "}\n" << std::flush;
        } catch (const pierce::MemoryBudgetExceeded& error) {
            const auto& point = error.checkpoint;
            protocol << "{\"version\":3,\"id\":" << quote(id)
                << ",\"ok\":false,\"error\":" << quote(error.what())
                << ",\"code\":\"memory_budget_exceeded\",\"details\":{\"stage\":" << quote(point.stage)
                << ",\"requiredBytes\":" << point.required << ",\"availableBytes\":" << point.memory.available()
                << ",\"reservedBytes\":" << point.memory.reserve() << "},\"data\":"
                << statusJson(runtime.get(), initializationUs) << "}\n" << std::flush;
        } catch (const std::exception& error) {
            protocol << "{\"version\":3,\"id\":" << quote(id) << ",\"ok\":false,\"code\":\"native_error\",\"error\":"
                     << quote(error.what()) << ",\"data\":" << statusJson(runtime.get(), initializationUs) << "}\n" << std::flush;
        }
        if (shutdown) break;
    }
    runtime.reset();
    return 0;
}
