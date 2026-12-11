#include "../runtime/QueryRuntime.h"
#include "../ptx_utils.h"
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/json_parser.hpp>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <vector>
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
static std::string datasetJson(const pierce::ResidentDataset& d, int version) {
    std::ostringstream out;
    out << "{\"serial\":" << d.serial;
    if (version >= 4) out << ",\"objectCount\":" << d.objectCount;
    out << ",\"path\":" << quote(d.version.path.string())
        << ",\"loadUs\":" << d.loadUs
        << ",\"vertexBytes\":" << d.vertexBytes() << ",\"indexBytes\":" << d.indexBytes()
        << ",\"triangleObjectBytes\":" << d.triangleObjectBytes()
        << ",\"edgeEndpointBytes\":" << d.edgeEndpointBytes() << ",\"edgeObjectBytes\":" << d.edgeObjectBytes()
        << ",\"bvhBytes\":" << d.bvhBytes() << ",\"bvhBuildScratchBytes\":" << d.bvhBuildScratchBytes()
        << ",\"allocatedBytes\":" << d.allocatedBytes();
    // Built by the first containment or intersection query on the dataset; not part of allocatedBytes.
    if (version >= 4) {
        out << ",\"containment\":";
        if (!d.containment) out << "null";
        else out << "{\"gpuBytes\":" << d.containment->deviceBytes() << ",\"buildUs\":" << d.containment->buildUs
                 << ",\"objectsWithTriangles\":" << d.containment->objectsWithTriangles
                 << ",\"closedObjects\":" << d.containment->closedObjects << '}';
    }
    out << '}';
    return out.str();
}
static const char* directionName(pierce::TraceDirections d) {
    return d == pierce::TraceDirections::AToB ? "aToB" : d == pierce::TraceDirections::BToA ? "bToA" : "both";
}
static const char* predicateName(pierce::Predicate p) {
    return p == pierce::Predicate::Containment ? "containment" : p == pierce::Predicate::Intersection ? "intersection"
                                                                                                    : "overlap";
}
static std::string containmentStatsJson(const pierce::ContainmentStats& s) {
    if (!s.tested) return "null";
    std::ostringstream out;
    out << "{\"containees\":" << s.containees << ",\"containers\":" << s.containers
        << ",\"containersSkipped\":" << s.containersSkipped << ",\"inside\":" << s.inside
        << ",\"ambiguous\":" << s.ambiguous << ",\"reruns\":" << s.reruns << ",\"overflow\":" << s.overflowed
        << ",\"us\":" << s.us << '}';
    return out.str();
}
static const char* selectionName(pierce::SourceSelection s) {
    return s == pierce::SourceSelection::List ? "list" : s == pierce::SourceSelection::Mask ? "mask" : "all";
}
// Shortest text that reads back as exactly this float (the value the query used).
static std::string floatJson(float value) {
    char text[32];
    return std::string(text, std::to_chars(text, text + sizeof text, value).ptr);
}

static std::string pairJson(const pierce::ResidentPair& p, int version) {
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
             << ",\"download\":" << p.phaseTimings.downloadUs;
    if (p.completedQueries && version >= 4)
        out << ",\"masks\":" << p.phaseTimings.masksUs << ",\"containment\":" << p.phaseTimings.containmentUs;
    if (p.completedQueries) out << '}';
    if (p.completedQueries && version >= 4) {
        // Per-direction raw hits are only known when one direction was traced: both directions share
        // one set of counters, and splitting them would add work to the plain query.
        out << ",\"predicate\":\"" << predicateName(p.predicate) << "\",\"directions\":\"" << directionName(p.directions)
            << "\",\"program\":\"" << (p.extendedProgram ? "extended" : "plain")
            << "\",\"selectedObjects\":[" << p.selectedObjectsA << ',' << p.selectedObjectsB
            << "],\"sourceSelection\":[\"" << selectionName(p.sourceSelectionAToB) << "\",\""
            << selectionName(p.sourceSelectionBToA)
            << "\"],\"offset\":[" << floatJson(p.offset.x) << ',' << floatJson(p.offset.y) << ','
            << floatJson(p.offset.z)
            << "],\"activeEdges\":[" << p.activeEdgesAToB << ',' << p.activeEdgesBToA << "],\"rawHitsByDirection\":";
        if (p.directions == pierce::TraceDirections::AToB) out << '[' << p.rawHitCount << ",0]";
        else if (p.directions == pierce::TraceDirections::BToA) out << "[0," << p.rawHitCount << ']';
        else out << "null";
        // Containment and intersection: each tested direction, and the totals the plan names.
        if (p.predicate != pierce::Predicate::Overlap) {
            const char* direction = p.predicate == pierce::Predicate::Intersection ? "both"
                                  : p.containment == pierce::ContainmentDirection::AInB ? "aInB" : "bInA";
            out << ",\"containment\":{\"direction\":\"" << direction << "\",\"overlapPairCount\":" << p.overlapPairCount
                << ",\"setupUs\":" << p.containmentSetupUs << ",\"bInA\":" << containmentStatsJson(p.bInA)
                << ",\"aInB\":" << containmentStatsJson(p.aInB) << '}'
                << ",\"containmentAmbiguous\":" << p.bInA.ambiguous + p.aInB.ambiguous
                << ",\"containmentOverflow\":" << p.bInA.overflowed + p.aInB.overflowed;
        }
    }
    if (p.completedQueries) out << '}';
    out << "}";
    return out.str();
}
// What this build runs under protocol 4. A request for anything else fails with code not_available.
static std::string sweepJson(const pierce::SweepResult& sweep) {
    std::ostringstream out;
    out << "{\"sweepUs\":" << sweep.sweepUs << ",\"estimationUs\":" << sweep.estimationUs
        << ",\"estimateCached\":" << (sweep.estimateCached ? "true" : "false")
        << ",\"masksUs\":" << sweep.masksUs << ",\"estimatedPairCount\":" << sweep.estimatedPairCount
        << ",\"sizedPairCount\":" << sweep.sizedPairCount << ",\"predicate\":\"overlap\",\"directions\":\""
        << directionName(sweep.directions) << "\",\"selectedObjects\":[" << sweep.selectedObjectsA << ','
        << sweep.selectedObjectsB << "],\"activeEdges\":[" << sweep.activeEdgesAToB << ',' << sweep.activeEdgesBToA
        << "],\"sourceSelection\":[\"" << selectionName(sweep.sourceSelectionAToB) << "\",\""
        << selectionName(sweep.sourceSelectionBToA) << "\"],\"points\":[";
    for (size_t i = 0; i < sweep.points.size(); ++i) {
        const auto& point = sweep.points[i];
        out << (i ? "," : "") << "{\"offset\":[" << floatJson(point.offset.x) << ',' << floatJson(point.offset.y)
            << ',' << floatJson(point.offset.z) << "],\"resultCount\":" << point.resultCount
            << ",\"queryUs\":" << point.queryUs << ",\"traceUs\":" << point.traceUs
            << ",\"hashAttempts\":" << point.hashAttempts << ",\"sizedPairCount\":" << point.sizedPairCount
            << ",\"hashTableBytes\":" << point.hashTableBytes
            << ",\"program\":\"" << (point.extendedProgram ? "extended" : "plain") << "\"}";
    }
    out << "]}";
    return out.str();
}
// Rays: [edge, x0, y0, z0, x1, y1, z1]. Hits: [direction, edge, triangle, t, then the triangle's 9 coordinates].
static std::string pairHitsJson(const pierce::PairHitsResult& r) {
    std::ostringstream out;
    auto point = [&](const float3& v) { out << floatJson(v.x) << ',' << floatJson(v.y) << ',' << floatJson(v.z); };
    auto rays = [&](const std::vector<int>& edges, const std::vector<float3>& starts, const std::vector<float3>& ends) {
        out << '[';
        for (size_t i = 0; i < edges.size(); ++i) {
            out << (i ? ",[" : "[") << edges[i] << ',';
            point(starts[i]);
            out << ',';
            point(ends[i]);
            out << ']';
        }
        out << ']';
    };
    out << "{\"objectA\":" << r.objectA << ",\"objectB\":" << r.objectB << ",\"limit\":" << r.limit
        << ",\"hitCount\":" << r.hitCount << ",\"truncated\":" << (r.hitCount > r.hits.size() ? "true" : "false")
        << ",\"raysA\":";
    rays(r.edgesA, r.startsA, r.endsA);
    out << ",\"raysB\":";
    rays(r.edgesB, r.startsB, r.endsB);
    out << ",\"hits\":[";
    for (size_t i = 0; i < r.hits.size(); ++i) {
        const auto& hit = r.hits[i];
        out << (i ? ",[" : "[") << hit.direction << ',' << hit.edge << ',' << hit.triangle << ',' << floatJson(hit.t);
        for (const auto& v : hit.vertices) { out << ','; point(v); }
        out << ']';
    }
    out << "]}";
    return out.str();
}
// Containment and intersection need runtime_containment.ptx next to the overlap module.
static std::string capabilitiesJson(bool containment) {
    return std::string("{\"predicates\":") +
           (containment ? "[\"overlap\",\"containment\",\"intersection\"]" : "[\"overlap\"]") +
           ",\"containment\":" + (containment ? "true" : "false") +
           ",\"directions\":true,\"masks\":true,\"offset\":true,\"sweep\":true,\"pairHits\":true,\"flags\":true}";
}
static bool containmentModule = false;  // Set in main: whether runtime_containment.ptx exists
static std::string statusJson(pierce::QueryRuntime* runtime, long long initializationUs, int version,
                              const pierce::RuntimeResult* query = nullptr, bool includeFlags = false,
                              const pierce::SweepResult* sweep = nullptr,
                              const pierce::PairHitsResult* pairHits = nullptr) {
    std::ostringstream out;
    out << "{\"runtimeInitializationUs\":" << initializationUs;
    if (version >= 4) out << ",\"protocolVersions\":[3,4],\"capabilities\":" << capabilitiesJson(containmentModule);
    out << ",\"pairs\":[";
    bool first = true;
    if (runtime) for (const auto& entry : runtime->pairs()) {
        if (!first) out << ',';
        first = false;
        out << pairJson(*entry.second, version);
    }
    out << "],\"datasetReads\":" << (runtime ? runtime->reads() : 0)
        << ",\"datasetUploads\":" << (runtime ? runtime->uploads() : 0)
        << ",\"indexBuilds\":" << (runtime ? runtime->builds() : 0)
        << ",\"pipelineCreations\":" << (runtime ? 1 : 0)
        << ",\"completedQueries\":" << (runtime ? runtime->queries() : 0)
        << ",\"datasetGpuBytes\":" << (runtime ? runtime->datasetBytes() : 0)
        << ",\"runtimeGpuBytes\":" << (runtime ? runtime->runtimeBytes() : 0)
        << ",\"temporaryQueryGpuBytes\":0";
    if (version >= 4) out << ",\"containmentGpuBytes\":" << (runtime ? runtime->containmentBytes() : 0);
    out << ",\"memory\":" << (runtime ? memoryJson(runtime->memory()) : "null")
        << ",\"hostMemory\":" << hostMemoryJson() << ",\"datasets\":[";
    first = true;
    std::set<const pierce::ResidentDataset*> listed;
    if (runtime) for (const auto& entry : runtime->pairs()) {
        for (const auto* dataset : {entry.second->a.get(), entry.second->b.get()}) {
            if (!listed.insert(dataset).second) continue;
            if (!first) out << ',';
            first = false;
            out << datasetJson(*dataset, version);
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
        // One flag byte per pair, in resultPairs order. Overlap sets no bits: which side's edges found a
        // pair comes from single-direction queries. Containment and intersection set 4 (A inside B) and
        // 8 (B inside A) on their inside pairs.
        if (includeFlags) {
            out << ",\"resultFlags\":[";
            for (size_t i = 0; i < query->pairs.size(); ++i)
                out << (i ? "," : "") << (query->flags.empty() ? 0 : static_cast<int>(query->flags[i]));
            out << ']';
        }
        // Pairs whose sample points disagree, with the direction tested (4 or 8); not in resultPairs.
        if (query->predicate != pierce::Predicate::Overlap) {
            out << ",\"ambiguousPairs\":[";
            for (size_t i = 0; i < query->ambiguousPairs.size(); ++i)
                out << (i ? ",[" : "[") << query->ambiguousPairs[i].object_id_mesh1 << ','
                    << query->ambiguousPairs[i].object_id_mesh2 << ',' << static_cast<int>(query->ambiguousFlags[i]) << ']';
            out << ']';
        }
    }
    if (sweep) out << ",\"sweep\":" << sweepJson(*sweep);
    if (pairHits) out << ",\"pairHits\":" << pairHitsJson(*pairHits);
    out << '}';
    return out.str();
}
// A request for something the protocol names but this build does not run (code not_available).
struct NotAvailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// Fields each command accepts under protocol 4; anything else is rejected rather than ignored, so a misspelt
// option (a mask, say) cannot silently run the unrestricted query.
static const std::set<std::string>& allowedFields(const std::string& command) {
    static const std::set<std::string> base{"version", "id", "command"};
    static const std::map<std::string, std::set<std::string>> fields{
        {"load", {"key", "mesh1", "mesh2"}},
        {"init", {}}, {"status", {}}, {"shutdown", {}},
        {"unload", {"pairHandle"}},
        {"query", {"pairHandle", "expectedPairCount", "collectAllHits", "includePairs", "directions", "predicate",
                   "containment", "offset", "maskA", "maskB", "includeFlags", "collectPairHits"}},
        {"sweep", {"pairHandle", "expectedPairCount", "collectAllHits", "directions", "predicate", "containment",
                   "maskA", "maskB", "offsets"}}};
    static std::map<std::string, std::set<std::string>> merged;
    auto found = fields.find(command);
    if (found == fields.end()) throw std::runtime_error("Unknown command");
    auto& out = merged[command];
    if (out.empty()) { out = base; out.insert(found->second.begin(), found->second.end()); }
    return out;
}
// Options that exist only in protocol 4. A version-3 request carrying one is rejected instead of being run
// without it.
static const std::set<std::string> version4Only{"predicate", "containment", "offset", "maskA", "maskB",
                                                "includeFlags", "collectPairHits", "offsets"};
static void checkFields(const boost::property_tree::ptree& request, int version, const std::string& command) {
    for (const auto& field : request) {
        if (version == 3 && version4Only.count(field.first))
            throw std::runtime_error("Field " + field.first + " requires protocol version 4");
        if (version >= 4 && !allowedFields(command).count(field.first))
            throw std::runtime_error("Unknown field " + field.first + " for command " + command);
    }
}
static pierce::TraceDirections parseDirections(const boost::property_tree::ptree& request) {
    const auto directions = request.get<std::string>("directions", "both");
    if (directions != "both" && directions != "aToB" && directions != "bToA")
        throw std::runtime_error("directions must be both, aToB or bToA");
    return directions == "aToB" ? pierce::TraceDirections::AToB :
           directions == "bToA" ? pierce::TraceDirections::BToA : pierce::TraceDirections::Both;
}
static std::vector<unsigned char> decodeBase64(const std::string& text, const std::string& name) {
    static const std::string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (text.size() % 4) throw std::runtime_error(name + " is not base64 (length is not a multiple of 4)");
    std::vector<unsigned char> out;
    out.reserve(text.size() / 4 * 3);
    for (size_t i = 0; i < text.size(); i += 4) {
        unsigned int value = 0;
        int padding = 0;
        for (size_t j = 0; j < 4; ++j) {
            const char c = text[i + j];
            unsigned int digit = 0;
            if (c == '=' && i + 4 == text.size() && j >= 2) ++padding;
            else if (padding) throw std::runtime_error(name + " is not base64 (misplaced padding)");
            else {
                const auto found = alphabet.find(c);
                if (found == std::string::npos) throw std::runtime_error(name + " is not base64");
                digit = static_cast<unsigned int>(found);
            }
            value = value << 6 | digit;
        }
        out.push_back(static_cast<unsigned char>(value >> 16));
        if (padding < 2) out.push_back(static_cast<unsigned char>(value >> 8 & 0xff));
        if (padding < 1) out.push_back(static_cast<unsigned char>(value & 0xff));
    }
    return out;
}
// A mask is base64 of a byte string in which object o is bit (o % 8) of byte o / 8 (numpy:
// packbits(selected, bitorder="little")). It must cover every object of its dataset; bits past the dataset's
// object count are ignored.
static std::optional<pierce::ObjectMask> parseMask(const boost::property_tree::ptree& request, const char* field,
                                                   const pierce::ResidentDataset& dataset) {
    const auto text = request.get_optional<std::string>(field);
    if (!text) return std::nullopt;
    const auto bytes = decodeBase64(*text, field);
    const size_t objects = static_cast<size_t>(dataset.objectCount);
    if (bytes.size() < (objects + 7) / 8)
        throw std::runtime_error(std::string(field) + " has " + std::to_string(bytes.size()) + " bytes; the dataset has " +
                                 std::to_string(objects) + " objects and needs " + std::to_string((objects + 7) / 8));
    pierce::ObjectMask mask((objects + 31) / 32, 0);
    for (size_t object = 0; object < objects; ++object)
        if (bytes[object >> 3] >> (object & 7) & 1) mask[object >> 5] |= 1u << (object & 31);
    return mask;
}
// An offset is [dx, dy, dz], three finite numbers, applied in float32.
static float3 offsetValue(const boost::property_tree::ptree& node, const std::string& name) {
    std::vector<float> values;
    for (const auto& item : node) {
        if (!item.first.empty() || !item.second.empty()) throw std::runtime_error(name + " must be [dx, dy, dz]");
        const auto number = item.second.get_value_optional<double>();
        if (!number) throw std::runtime_error(name + " must be [dx, dy, dz] numbers");
        const double value = *number;
        if (!std::isfinite(value) || std::abs(value) > 1e30) throw std::runtime_error(name + " must be finite");
        values.push_back(static_cast<float>(value));
    }
    if (values.size() != 3) throw std::runtime_error(name + " must be [dx, dy, dz]");
    return make_float3(values[0], values[1], values[2]);
}
static float3 parseOffset(const boost::property_tree::ptree& request) {
    const auto node = request.get_child_optional("offset");
    return node ? offsetValue(*node, "offset") : make_float3(0.0f, 0.0f, 0.0f);
}
// A sweep's offsets: 1 to maxSweepOffsets of them, each [dx, dy, dz].
constexpr size_t maxSweepOffsets = 1024;
static std::vector<float3> parseOffsets(const boost::property_tree::ptree& request) {
    const auto node = request.get_child_optional("offsets");
    if (!node) throw std::runtime_error("A sweep needs offsets: [[dx, dy, dz], ...]");
    std::vector<float3> offsets;
    for (const auto& item : *node) {
        if (!item.first.empty()) throw std::runtime_error("offsets must be a list of [dx, dy, dz]");
        offsets.push_back(offsetValue(item.second, "offsets[" + std::to_string(offsets.size()) + "]"));
    }
    if (offsets.empty() || offsets.size() > maxSweepOffsets)
        throw std::runtime_error("A sweep takes 1 to " + std::to_string(maxSweepOffsets) + " offsets");
    return offsets;
}
// The predicate and containment direction of a protocol-4 request. Containment and intersection need the
// containment module (not_available without it) and run in queries only, not in sweeps.
static void parsePredicate(const boost::property_tree::ptree& request, pierce::QueryOptions& options, bool sweep) {
    const auto predicate = request.get<std::string>("predicate", "overlap");
    if (predicate != "overlap" && predicate != "containment" && predicate != "intersection")
        throw std::runtime_error("predicate must be overlap, containment or intersection");
    const auto containment = request.get<std::string>("containment", "bInA");
    if (request.count("containment")) {
        if (containment != "bInA" && containment != "aInB")
            throw std::runtime_error("containment must be bInA or aInB");
        if (predicate != "containment") throw std::runtime_error("containment applies to the containment predicate");
    }
    if (predicate == "overlap") return;
    if (!containmentModule) throw NotAvailable("The " + predicate + " predicate needs runtime_containment.ptx, which this build lacks");
    if (sweep) throw NotAvailable("A sweep runs the overlap predicate only");
    options.predicate = predicate == "containment" ? pierce::Predicate::Containment : pierce::Predicate::Intersection;
    options.containment = containment == "aInB" ? pierce::ContainmentDirection::AInB : pierce::ContainmentDirection::BInA;
}
// collectPairHits: {objectA, objectB, limit}; limit defaults to 10000 and is at most maxPairHits.
constexpr unsigned int maxPairHits = 1000000;
static pierce::PairHitsRequest parsePairHits(const boost::property_tree::ptree& request) {
    const auto& node = request.get_child("collectPairHits");
    for (const auto& field : node)
        if (field.first != "objectA" && field.first != "objectB" && field.first != "limit")
            throw std::runtime_error("Unknown field " + field.first + " in collectPairHits");
    const auto a = node.get_optional<long long>("objectA"), b = node.get_optional<long long>("objectB");
    if (!a || !b) throw std::runtime_error("collectPairHits needs objectA and objectB");
    const long long limit = node.get<long long>("limit", 10000);
    if (limit < 1 || limit > maxPairHits)
        throw std::runtime_error("collectPairHits limit must be 1 to " + std::to_string(maxPairHits));
    if (*a < 0 || *b < 0 || *a > std::numeric_limits<int>::max() || *b > std::numeric_limits<int>::max())
        throw std::runtime_error("collectPairHits objects must be object ids");
    pierce::PairHitsRequest r;
    r.objectA = static_cast<int>(*a);
    r.objectB = static_cast<int>(*b);
    r.limit = static_cast<unsigned int>(limit);
    return r;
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
    containmentModule = pathExists(pierce::QueryRuntime::containmentModulePath(ptx));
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
        // Replies carry the request's protocol version; requests that cannot be read are answered as version 3.
        int version = 3;
        try {
            boost::property_tree::ptree request;
            std::istringstream input(line);
            boost::property_tree::read_json(input, request);
            id = request.get<std::string>("id");
            const int requested = request.get<int>("version");
            if (id.empty() || (requested != 3 && requested != 4))
                throw std::runtime_error("Expected nonempty id and protocol version 3 or 4");
            version = requested;
            const auto command = request.get<std::string>("command");
            checkFields(request, version, command);
            std::optional<pierce::RuntimeResult> query;
            std::optional<pierce::SweepResult> sweep;
            std::optional<pierce::PairHitsResult> pairHits;
            bool includeFlags = false;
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
                pierce::QueryOptions options;
                options.directions = parseDirections(request);
                options.collectAllHits = request.get<bool>("collectAllHits", false);
                options.expectedPairs = request.get<long long>("expectedPairCount", 0);
                const auto handle = request.get<std::string>("pairHandle");
                std::optional<pierce::ObjectMask> maskA, maskB;
                if (version >= 4) {
                    parsePredicate(request, options, false);
                    includeFlags = request.get<bool>("includeFlags", false);
                    const auto& resident = runtime->pair(handle);
                    maskA = parseMask(request, "maskA", *resident.a);
                    maskB = parseMask(request, "maskB", *resident.b);
                    if (maskA) options.maskA = &*maskA;
                    if (maskB) options.maskB = &*maskB;
                    options.offset = parseOffset(request);
                }
                std::optional<pierce::PairHitsRequest> hitsRequest;
                if (version >= 4 && request.count("collectPairHits")) {
                    if (maskA || maskB) throw std::runtime_error("collectPairHits selects its own objects; send no masks");
                    if (options.predicate != pierce::Predicate::Overlap)
                        throw std::runtime_error("collectPairHits runs the overlap predicate only");
                    hitsRequest = parsePairHits(request);
                    options.pairHits = &*hitsRequest;
                }
                auto result = runtime->queryPair(handle, options);
                if (result.pairHits) pairHits = std::move(result.pairHits);
                if (request.get<bool>("includePairs", false)) query = std::move(result);
            } else if (command == "sweep") {
                if (version < 4) throw std::runtime_error("Unknown command");
                if (!runtime) throw std::runtime_error("Load a pair before sweeping");
                pierce::QueryOptions options;
                parsePredicate(request, options, true);
                options.directions = parseDirections(request);
                options.collectAllHits = request.get<bool>("collectAllHits", false);
                options.expectedPairs = request.get<long long>("expectedPairCount", 0);
                const auto handle = request.get<std::string>("pairHandle");
                const auto& resident = runtime->pair(handle);
                const auto maskA = parseMask(request, "maskA", *resident.a);
                const auto maskB = parseMask(request, "maskB", *resident.b);
                if (maskA) options.maskA = &*maskA;
                if (maskB) options.maskB = &*maskB;
                sweep = runtime->sweepPair(handle, options, parseOffsets(request));
            } else if (command == "unload") {
                if (!runtime) throw std::runtime_error("Pair is unloaded");
                runtime->unloadPair(request.get<std::string>("pairHandle"));
            } else if (command == "shutdown") {
                runtime.reset();
                shutdown = true;
            } else if (command != "status") throw std::runtime_error("Unknown command");
            protocol << "{\"version\":" << version << ",\"id\":" << quote(id) << ",\"ok\":true,\"data\":"
                     << statusJson(runtime.get(), initializationUs, version, query ? &*query : nullptr, includeFlags,
                                   sweep ? &*sweep : nullptr, pairHits ? &*pairHits : nullptr)
                     << "}\n" << std::flush;
        } catch (const pierce::MemoryBudgetExceeded& error) {
            const auto& point = error.checkpoint;
            protocol << "{\"version\":" << version << ",\"id\":" << quote(id)
                << ",\"ok\":false,\"error\":" << quote(error.what())
                << ",\"code\":\"memory_budget_exceeded\",\"details\":{\"stage\":" << quote(point.stage)
                << ",\"requiredBytes\":" << point.required << ",\"availableBytes\":" << point.memory.available()
                << ",\"reservedBytes\":" << point.memory.reserve() << "},\"data\":"
                << statusJson(runtime.get(), initializationUs, version) << "}\n" << std::flush;
        } catch (const NotAvailable& error) {
            protocol << "{\"version\":" << version << ",\"id\":" << quote(id)
                     << ",\"ok\":false,\"code\":\"not_available\",\"error\":" << quote(error.what())
                     << ",\"data\":" << statusJson(runtime.get(), initializationUs, version) << "}\n" << std::flush;
        } catch (const std::exception& error) {
            protocol << "{\"version\":" << version << ",\"id\":" << quote(id)
                     << ",\"ok\":false,\"code\":\"native_error\",\"error\":"
                     << quote(error.what()) << ",\"data\":" << statusJson(runtime.get(), initializationUs, version)
                     << "}\n" << std::flush;
        }
        if (shutdown) break;
    }
    runtime.reset();
    return 0;
}
