#pragma once
#include "MemoryBudget.h"
#include <cuda_runtime.h>
#include <memory>
#include <vector>

namespace pierce {
// Per-object data of one resident dataset that the containment test needs, built from the uploaded mesh the
// first time a containment or intersection query uses the dataset. Kept apart from the dataset's own buffers:
// datasetGpuBytes does not count it.
struct ContainmentData {
    int objectCount = 0;
    // Host copies. closed[o]: object o has triangles and is closed and consistently wound (every edge is used as
    // often in one direction as in the other, after welding vertices at equal positions), so it can contain.
    std::vector<unsigned char> closed, hasTriangles;
    Bytes closedObjects = 0, objectsWithTriangles = 0;
    // Device: closed flags, boxes (min at 2*o, max at 2*o+1; inverted for an object without triangles) and three
    // sample points per object (at 3*o + s): centroids of three of its larger triangles, spread apart, each moved a
    // small step into the object (against the outward normal of a closed object, towards its box centre otherwise).
    unsigned char* d_closed = nullptr;
    float3* d_boxes = nullptr;
    float3* d_samples = nullptr;
    long long buildUs = 0;
    Bytes deviceBytes() const;
    ContainmentData() = default;
    ContainmentData(const ContainmentData&) = delete;
    ContainmentData& operator=(const ContainmentData&) = delete;
    ~ContainmentData();
};
// Downloads the mesh (vertices, triangles, triangle -> object), computes the data on the host and uploads it,
// after a budget check (stage containment_data).
std::unique_ptr<ContainmentData> buildContainmentData(const float3* vertices, size_t vertexCount,
                                                      const uint3* triangles, const int* triangleToObject,
                                                      size_t triangleCount, int objectCount, MemoryBudget& budget);
}
