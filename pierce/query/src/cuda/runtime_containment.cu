// The worker's containment test (see RuntimeContainmentLaunchParams.h). One thread per containee traces one ray
// from each of its three sample points along params.direction through the containers' BVH. The any-hit program
// adds +1 or -1 per crossed triangle to the crossed container's slot, so each slot ends with three winding
// numbers: nonzero means the point is inside a closed, consistently wound container (either orientation). The
// raygen then classifies each slot and writes the pairs that are not overlap pairs.
#include <optix_device.h>
#include <cuda_runtime.h>
#include "../raytracing/RuntimeContainmentLaunchParams.h"

extern "C" __constant__ RuntimeContainmentLaunchParams containment_params;

extern "C" __global__ void __miss__containment() {
}

static __forceinline__ __device__ bool containerSelected(const unsigned int* mask, int object) {
    return !mask || (mask[object >> 5] >> (object & 31) & 1u);
}

extern "C" __global__ void __anyhit__containment() {
    const auto& p = containment_params;
    const unsigned int thread = optixGetPayload_0();
    const unsigned int sample = optixGetPayload_1();
    const int containee = static_cast<int>(optixGetPayload_2());
    const int container = p.triangle_to_object[optixGetPrimitiveIndex()];
    if (!containerSelected(p.container_mask, container) || !p.closed[container] ||
        (p.same_dataset && container == containee)) {
        optixIgnoreIntersection();
        return;
    }
    // A point outside a container's box cannot be inside it; such containers never take a slot.
    const float3 origin = optixGetWorldRayOrigin();
    const float3 lo = p.boxes[2 * container], hi = p.boxes[2 * container + 1];
    if (!(origin.x > lo.x && origin.x < hi.x && origin.y > lo.y && origin.y < hi.y &&
          origin.z > lo.z && origin.z < hi.z)) {
        optixIgnoreIntersection();
        return;
    }
    const int sign = optixIsTriangleFrontFaceHit() ? 1 : -1;
    ContainmentSlot* slots = p.slots + static_cast<size_t>(thread) * p.slot_capacity;
    unsigned int& count = p.slot_counts[thread];
    const unsigned int held = count < p.slot_capacity ? count : p.slot_capacity;
    for (unsigned int i = 0; i < held; ++i) {
        if (slots[i].container == container) {
            slots[i].crossings[sample] += sign;
            optixIgnoreIntersection();
            return;
        }
    }
    if (count < p.slot_capacity) {
        ContainmentSlot& slot = slots[count];
        slot.container = container;
        for (int s = 0; s < containmentSamples; ++s) slot.crossings[s] = 0;
        slot.crossings[sample] = sign;
    }
    // Past the capacity the count keeps rising: the containee is rerun with more slots.
    ++count;
    optixIgnoreIntersection();
}

// The overlap table's hash (mesh_overlap_edges.cu, insert_hash_table_edges). An insert probes at most 5000 slots
// before the query regrows the table, so in the final table every key lies within 5000 slots of its hash.
static __forceinline__ __device__ bool overlapPair(int a, int b) {
    const auto& p = containment_params;
    const unsigned long long size = p.overlap_table_size;
    if (!p.overlap_table || size == 0) return false;
    const unsigned long long key = (static_cast<unsigned long long>(a) << 32) | static_cast<unsigned long long>(b);
    unsigned long long k = key;
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    unsigned int h = static_cast<unsigned int>(k % size);
    for (int i = 0; i < 5000; ++i) {
        const unsigned long long value = p.overlap_table[h];
        if (value == key) return true;
        if (value == 0xFFFFFFFFFFFFFFFFULL) return false;
        h = (h + 1) % static_cast<unsigned int>(size);
    }
    return false;
}

extern "C" __global__ void __raygen__containment() {
    const auto& p = containment_params;
    const unsigned int thread = optixGetLaunchIndex().x;
    if (thread >= p.containee_count) return;
    const int containee = p.containees[thread];
    p.slot_counts[thread] = 0;
    for (int s = 0; s < containmentSamples; ++s) {
        const float3 point = p.samples[3 * static_cast<size_t>(containee) + s];
        const float3 origin = make_float3(point.x + p.sample_offset.x, point.y + p.sample_offset.y,
                                          point.z + p.sample_offset.z);
        unsigned int slotBase = thread, sample = static_cast<unsigned int>(s),
                     object = static_cast<unsigned int>(containee);
        optixTrace(p.containers, origin, p.direction, 0.0f, 1e16f, 0.0f, OptixVisibilityMask(255),
                   OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 0, slotBase, sample, object);
    }
    const unsigned int count = p.slot_counts[thread];
    if (count > p.slot_capacity) {
        if (p.reruns) p.reruns[atomicAdd(&p.counters[containmentReruns], 1u)] = containee;
        else atomicAdd(&p.counters[containmentOverflowed], 1u);
        return;
    }
    const ContainmentSlot* slots = p.slots + static_cast<size_t>(thread) * p.slot_capacity;
    for (unsigned int i = 0; i < count; ++i) {
        int inside = 0;
        for (int s = 0; s < containmentSamples; ++s) inside += slots[i].crossings[s] != 0;
        if (!inside) continue;
        const int a = p.containee_is_a ? containee : slots[i].container;
        const int b = p.containee_is_a ? slots[i].container : containee;
        if (overlapPair(a, b)) continue;
        const unsigned int at = atomicAdd(&p.counters[containmentWritten], 1u);
        p.pairs[at] = {a, b};
        p.kinds[at] = inside == containmentSamples ? containmentInside : containmentAmbiguous;
    }
}
