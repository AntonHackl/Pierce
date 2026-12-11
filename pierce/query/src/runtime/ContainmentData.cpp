#include "ContainmentData.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace pierce {
namespace {
void check(cudaError_t result, const char* what) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("Containment data: ") + what + " failed (" + cudaGetErrorString(result) + ")");
}
struct Vec { double x, y, z; };
Vec vec(const float3& v) { return {v.x, v.y, v.z}; }
Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec operator*(double s, Vec a) { return {s * a.x, s * a.y, s * a.z}; }
Vec cross(Vec a, Vec b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double norm(Vec a) { return std::sqrt(dot(a, a)); }

using PositionKey = std::array<std::uint32_t, 3>;
// Welding key: the coordinates' bit patterns, with -0 read as +0.
PositionKey positionKey(const float3& v) {
    auto bits = [](float f) {
        if (f == 0.0f) f = 0.0f;
        std::uint32_t b;
        std::memcpy(&b, &f, sizeof b);
        return b;
    };
    return {bits(v.x), bits(v.y), bits(v.z)};
}

struct Scratch {
    std::vector<std::uint64_t> forward, backward;
    std::vector<std::pair<PositionKey, std::uint32_t>> positions;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> welded;  // (vertex, welded vertex), sorted by vertex
    std::vector<std::pair<double, std::uint32_t>> areas;            // (area, triangle)
};

// Whether every edge of the object's non-degenerate triangles is used as often in one direction as in the other:
// the surface has no boundary and a consistent winding, so the winding number of a point off it is well defined.
template<class Id>
bool balanced(const uint3* triangles, const std::uint32_t* list, size_t n, Id id, Scratch& s) {
    s.forward.clear();
    s.backward.clear();
    for (size_t i = 0; i < n; ++i) {
        const uint3& t = triangles[list[i]];
        const std::uint32_t v[3] = {id(t.x), id(t.y), id(t.z)};
        if (v[0] == v[1] || v[1] == v[2] || v[0] == v[2]) continue;
        for (int e = 0; e < 3; ++e) {
            const std::uint64_t from = v[e], to = v[(e + 1) % 3];
            s.forward.push_back(from << 32 | to);
            s.backward.push_back(to << 32 | from);
        }
    }
    if (s.forward.empty()) return false;
    std::sort(s.forward.begin(), s.forward.end());
    std::sort(s.backward.begin(), s.backward.end());
    return s.forward == s.backward;
}

struct Mesh {
    std::vector<float3> vertices;
    std::vector<uint3> triangles;
    std::vector<std::uint32_t> start, order;  // The triangles of object o: order[start[o] .. start[o + 1])
};

void processObject(int object, const Mesh& mesh, ContainmentData& out, std::vector<float3>& boxes,
                   std::vector<float3>& samples, Scratch& s) {
    const std::uint32_t* list = mesh.order.data() + mesh.start[object];
    const size_t n = mesh.start[object + 1] - mesh.start[object];
    float3* box = boxes.data() + 2 * static_cast<size_t>(object);
    float3* sample = samples.data() + 3 * static_cast<size_t>(object);
    if (!n) {
        box[0] = make_float3(FLT_MAX, FLT_MAX, FLT_MAX);
        box[1] = make_float3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
        for (int i = 0; i < 3; ++i) sample[i] = make_float3(0.0f, 0.0f, 0.0f);
        return;
    }
    out.hasTriangles[object] = 1;
    float3 lo = make_float3(FLT_MAX, FLT_MAX, FLT_MAX), hi = make_float3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
    for (size_t i = 0; i < n; ++i) {
        const uint3& t = mesh.triangles[list[i]];
        for (const unsigned int index : {t.x, t.y, t.z}) {
            const float3& v = mesh.vertices[index];
            lo = make_float3(std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z));
            hi = make_float3(std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z));
        }
    }
    box[0] = lo;
    box[1] = hi;

    bool closed = balanced(mesh.triangles.data(), list, n, [](std::uint32_t v) { return v; }, s);
    if (!closed) {
        // Weld the object's vertices at equal positions and test again.
        s.positions.clear();
        for (size_t i = 0; i < n; ++i) {
            const uint3& t = mesh.triangles[list[i]];
            for (const unsigned int index : {t.x, t.y, t.z}) s.positions.push_back({positionKey(mesh.vertices[index]), index});
        }
        std::sort(s.positions.begin(), s.positions.end());
        s.welded.clear();
        for (size_t i = 0; i < s.positions.size();) {
            size_t j = i;
            while (j < s.positions.size() && s.positions[j].first == s.positions[i].first) {
                s.welded.push_back({s.positions[j].second, s.positions[i].second});
                ++j;
            }
            i = j;
        }
        std::sort(s.welded.begin(), s.welded.end());
        s.welded.erase(std::unique(s.welded.begin(), s.welded.end()), s.welded.end());
        auto weld = [&s](std::uint32_t v) {
            return std::lower_bound(s.welded.begin(), s.welded.end(), std::make_pair(v, std::uint32_t{0}))->second;
        };
        closed = balanced(mesh.triangles.data(), list, n, weld, s);
    }
    out.closed[object] = closed ? 1 : 0;

    const Vec boxLo = vec(lo), boxHi = vec(hi), centre = 0.5 * (boxLo + boxHi);
    double volume = 0.0;
    s.areas.clear();
    for (size_t i = 0; i < n; ++i) {
        const uint3& t = mesh.triangles[list[i]];
        const Vec p0 = vec(mesh.vertices[t.x]), p1 = vec(mesh.vertices[t.y]), p2 = vec(mesh.vertices[t.z]);
        const Vec c = cross(p1 - p0, p2 - p0);
        volume += dot(p0 - centre, c);
        s.areas.push_back({0.5 * norm(c), list[i]});
    }
    // Candidates: up to 32 largest triangles (ties by index). Take the largest, then twice the candidate farthest
    // from those taken, so the three points lie on different parts of the object.
    const size_t k = std::min<size_t>(32, n);
    std::partial_sort(s.areas.begin(), s.areas.begin() + k, s.areas.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    auto corners = [&](std::uint32_t triangle, Vec (&p)[3]) {
        const uint3& t = mesh.triangles[triangle];
        p[0] = vec(mesh.vertices[t.x]);
        p[1] = vec(mesh.vertices[t.y]);
        p[2] = vec(mesh.vertices[t.z]);
    };
    auto centroid = [&](std::uint32_t triangle) {
        Vec p[3];
        corners(triangle, p);
        return (1.0 / 3.0) * (p[0] + p[1] + p[2]);
    };
    size_t chosen[3] = {0, 0, 0};
    int taken = 1;
    while (taken < 3) {
        double best = 0.0;
        size_t bestIndex = 0;
        for (size_t j = 0; j < k; ++j) {
            double nearest = DBL_MAX;
            for (int c = 0; c < taken; ++c) nearest = std::min(nearest, norm(centroid(s.areas[j].second) - centroid(s.areas[chosen[c]].second)));
            if (nearest > best) { best = nearest; bestIndex = j; }
        }
        if (best <= 0.0) break;
        chosen[taken++] = bestIndex;
    }
    const Vec extent = boxHi - boxLo;
    double step = 1e-4 * norm(extent);
    const double largest = std::max({std::abs(boxLo.x), std::abs(boxLo.y), std::abs(boxLo.z),
                                     std::abs(boxHi.x), std::abs(boxHi.y), std::abs(boxHi.z)});
    step = std::max(step, 16.0 * FLT_EPSILON * largest);
    const double thinnest = std::min({extent.x, extent.y, extent.z});
    if (thinnest > 0.0) step = std::min(step, 0.25 * thinnest);
    // Fewer than three distinct centroids: the missing points lie inside the largest triangle instead.
    static const double weights[3][3] = {{0.6, 0.2, 0.2}, {0.2, 0.6, 0.2}, {0.2, 0.2, 0.6}};
    for (int i = 0; i < 3; ++i) {
        const std::uint32_t triangle = s.areas[i < taken ? chosen[i] : 0].second;
        Vec p[3];
        corners(triangle, p);
        const Vec point = i < taken ? (1.0 / 3.0) * (p[0] + p[1] + p[2])
                                    : weights[i][0] * p[0] + weights[i][1] * p[1] + weights[i][2] * p[2];
        const Vec c = cross(p[1] - p[0], p[2] - p[0]);
        const double length = norm(c);
        Vec moved = point;
        if (length > 0.0) {
            const Vec normal = (1.0 / length) * c;
            Vec inward;
            if (closed) inward = volume > 0.0 ? -1.0 * normal : normal;
            else inward = dot(normal, centre - point) >= 0.0 ? normal : -1.0 * normal;
            moved = point + step * inward;
        }
        sample[i] = make_float3(static_cast<float>(moved.x), static_cast<float>(moved.y), static_cast<float>(moved.z));
    }
}
}

Bytes ContainmentData::deviceBytes() const {
    const Bytes objects = static_cast<Bytes>(objectCount);
    return checkedAdd(objects, checkedMultiply(objects, 5 * sizeof(float3)));
}
ContainmentData::~ContainmentData() {
    if (d_samples) cudaFree(d_samples);
    if (d_boxes) cudaFree(d_boxes);
    if (d_closed) cudaFree(d_closed);
}

std::unique_ptr<ContainmentData> buildContainmentData(const float3* vertices, size_t vertexCount,
                                                      const uint3* triangles, const int* triangleToObject,
                                                      size_t triangleCount, int objectCount, MemoryBudget& budget) {
    const auto started = std::chrono::steady_clock::now();
    auto data = std::make_unique<ContainmentData>();
    data->objectCount = objectCount;
    const size_t objects = static_cast<size_t>(objectCount);
    data->closed.assign(objects, 0);
    data->hasTriangles.assign(objects, 0);
    budget.check(data->deviceBytes(), "containment_data");

    Mesh mesh;
    mesh.vertices.resize(vertexCount);
    mesh.triangles.resize(triangleCount);
    std::vector<int> owner(triangleCount);
    check(cudaMemcpy(mesh.vertices.data(), vertices, vertexCount * sizeof(float3), cudaMemcpyDeviceToHost), "vertex download");
    check(cudaMemcpy(mesh.triangles.data(), triangles, triangleCount * sizeof(uint3), cudaMemcpyDeviceToHost), "triangle download");
    check(cudaMemcpy(owner.data(), triangleToObject, triangleCount * sizeof(int), cudaMemcpyDeviceToHost), "object download");
    mesh.start.assign(objects + 1, 0);
    for (const int o : owner) {
        if (o < 0 || static_cast<size_t>(o) >= objects) throw std::runtime_error("Containment data: triangle object out of range");
        ++mesh.start[o + 1];
    }
    for (size_t o = 0; o < objects; ++o) mesh.start[o + 1] += mesh.start[o];
    mesh.order.resize(triangleCount);
    {
        std::vector<std::uint32_t> cursor(mesh.start.begin(), mesh.start.end() - 1);
        for (size_t t = 0; t < triangleCount; ++t) mesh.order[cursor[owner[t]]++] = static_cast<std::uint32_t>(t);
    }
    for (const auto& t : mesh.triangles)
        if (t.x >= vertexCount || t.y >= vertexCount || t.z >= vertexCount)
            throw std::runtime_error("Containment data: triangle vertex out of range");

    std::vector<float3> boxes(2 * objects), samples(3 * objects);
    std::atomic<size_t> next{0};
    constexpr size_t chunk = 64;
    auto work = [&] {
        Scratch scratch;
        for (size_t first; (first = next.fetch_add(chunk)) < objects;)
            for (size_t o = first; o < std::min(objects, first + chunk); ++o)
                processObject(static_cast<int>(o), mesh, *data, boxes, samples, scratch);
    };
    const unsigned int threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned int i = 1; i < threads; ++i) pool.emplace_back(work);
    work();
    for (auto& thread : pool) thread.join();
    for (size_t o = 0; o < objects; ++o) {
        data->closedObjects += data->closed[o];
        data->objectsWithTriangles += data->hasTriangles[o];
    }

    check(cudaMalloc(&data->d_closed, std::max<size_t>(objects, 1)), "allocation");
    check(cudaMalloc(&data->d_boxes, std::max<size_t>(boxes.size(), 1) * sizeof(float3)), "allocation");
    check(cudaMalloc(&data->d_samples, std::max<size_t>(samples.size(), 1) * sizeof(float3)), "allocation");
    if (objects) {
        check(cudaMemcpy(data->d_closed, data->closed.data(), objects, cudaMemcpyHostToDevice), "upload");
        check(cudaMemcpy(data->d_boxes, boxes.data(), boxes.size() * sizeof(float3), cudaMemcpyHostToDevice), "upload");
        check(cudaMemcpy(data->d_samples, samples.data(), samples.size() * sizeof(float3), cudaMemcpyHostToDevice), "upload");
    }
    budget.observe("containment_data_uploaded");
    data->buildUs = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started).count();
    return data;
}
}
