#include <optix_device.h>
#include <cuda_runtime.h>
#include <math.h>
#define PIERCE_CUSTOM_ANYHIT
#include "optix_common_shaders.cuh"

#include "../raytracing/MeshOverlapEdgesLaunchParams.h"

extern "C" __constant__ MeshOverlapEdgesLaunchParams mesh_overlap_edges_params;

__device__ float distance3f(const float3& a, const float3& b) {
    float dx = b.x - a.x;
    float dy = b.y - a.y;
    float dz = b.z - a.z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

__device__ float3 normalize3f(const float3& v) {
    float len = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    if (len < 1e-8f) {
        return make_float3(0.0f, 0.0f, 0.0f);
    }
    return make_float3(v.x / len, v.y / len, v.z / len);
}

__device__ void insert_hash_table_edges(int id1, int id2) {
    unsigned long long key = (static_cast<unsigned long long>(id1) << 32) | static_cast<unsigned long long>(id2);

    unsigned long long k = key;
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;

    unsigned long long size = mesh_overlap_edges_params.hash_table_size;
    if (size <= 0) return;

    unsigned int h;
    if (mesh_overlap_edges_params.use_bitwise_hash) {
        h = (unsigned int)(k & (size - 1));
    } else {
        h = (unsigned int)(k % size);
    }

    for (int i = 0; i < 5000; ++i) {
        if (mesh_overlap_edges_params.track_hash_contention &&
            mesh_overlap_edges_params.hash_access_counter != nullptr) {
            atomicAdd(mesh_overlap_edges_params.hash_access_counter, 1ULL);
        }

        unsigned long long old = atomicCAS(&mesh_overlap_edges_params.hash_table[h], 0xFFFFFFFFFFFFFFFFULL, key);
        if (old == 0xFFFFFFFFFFFFFFFFULL || old == key) {
            return;
        }

        if (mesh_overlap_edges_params.track_hash_contention &&
            mesh_overlap_edges_params.hash_contention_counter != nullptr) {
            atomicAdd(mesh_overlap_edges_params.hash_contention_counter, 1ULL);
        }

        if (mesh_overlap_edges_params.use_bitwise_hash) {
            h = (h + 1) & (unsigned int)(size - 1);
        } else {
            h = (h + 1) % (unsigned int)size;
        }
    }
    if (mesh_overlap_edges_params.hash_insert_failed) {
        atomicExch(mesh_overlap_edges_params.hash_insert_failed, 1U);
    }
}

extern "C" __global__ void __anyhit__ah() {
    const auto& params = mesh_overlap_edges_params;
    int source = static_cast<int>(optixGetPayload_0());
    int target = params.mesh2_triangle_to_object[optixGetPrimitiveIndex()];
    if (params.swap_pair_order) insert_hash_table_edges(target, source);
    else insert_hash_table_edges(source, target);
    optixSetPayload_1(optixGetPayload_1() + 1);
    optixIgnoreIntersection();
}

static __forceinline__ __device__ int trace_edge_multi_hits_edges(
    const float3& edgeStart,
    const float3& edgeEnd,
    int sourceObjectId,
    long long& writeCursor
) {
    int kMaxIterations = mesh_overlap_edges_params.overlap_max_iterations;
    if (kMaxIterations <= 0) kMaxIterations = 100;
    
    float3 edgeDir = make_float3(edgeEnd.x - edgeStart.x,
                                 edgeEnd.y - edgeStart.y,
                                 edgeEnd.z - edgeStart.z);
    float edgeLength = distance3f(edgeStart, edgeEnd);
    
    if (edgeLength <= 0.0f) return 0;
    
    float3 dirNormalized = normalize3f(edgeDir);
    
    const float ray_tmax = nextafterf(edgeLength, INFINITY);
    float current_t_min = nextafterf(0.0f, ray_tmax);
    int hitsFound = 0;
    if (mesh_overlap_edges_params.collect_all_hits) {
        unsigned int source = static_cast<unsigned int>(sourceObjectId);
        unsigned int hits = 0;
        unsigned int unused = 0;
        optixTrace(mesh_overlap_edges_params.mesh2_handle, edgeStart, dirNormalized,
                   current_t_min, ray_tmax, 0.0f, OptixVisibilityMask(255),
                   OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 0, source, hits, unused);
        return hits;
    }
    
    for (int iter = 0; iter < kMaxIterations; ++iter) {
        if (current_t_min > ray_tmax) break;
        
        unsigned int hitFlag = 0;
        unsigned int distance = 0;
        unsigned int primitiveIndex = 0;

        optixTrace(
            mesh_overlap_edges_params.mesh2_handle,
            edgeStart,
            dirNormalized,
            current_t_min,
            ray_tmax,
            0.0f,
            OptixVisibilityMask(255),
            OPTIX_RAY_FLAG_DISABLE_ANYHIT,
            0, 1, 0,
            hitFlag, distance, primitiveIndex);

        if (!hitFlag) break;
        
        const float t = __uint_as_float(distance);
        if (t > ray_tmax) break;

        const int objectIdTarget = mesh_overlap_edges_params.mesh2_triangle_to_object[primitiveIndex];
        hitsFound++;
        
        int outMesh1 = sourceObjectId;
        int outMesh2 = objectIdTarget;
        if (mesh_overlap_edges_params.swap_pair_order) {
            outMesh1 = objectIdTarget;
            outMesh2 = sourceObjectId;
        }

        if (mesh_overlap_edges_params.use_hash_table) {
            insert_hash_table_edges(outMesh1, outMesh2);
        } else if (mesh_overlap_edges_params.pass == 2) {
            const long long outIdx = writeCursor++;
            mesh_overlap_edges_params.results[outIdx] = {outMesh1, outMesh2};
        }
        
        float next_t_min = nextafterf(t, ray_tmax);
        if (next_t_min <= current_t_min) {
            next_t_min = nextafterf(current_t_min, ray_tmax);
        }
        if (next_t_min <= current_t_min) {
            break;
        }
        current_t_min = next_t_min;
    }

    return hitsFound;
}

extern "C" __global__ void __raygen__mesh_overlap_edges() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    const int edgeIdx = idx.x + idx.y * dim.x + idx.z * dim.x * dim.y;
    
    if (edgeIdx >= mesh_overlap_edges_params.num_edges) {
        return;
    }
    
    float3 edgeStart = mesh_overlap_edges_params.edge_starts[edgeIdx];
    float3 edgeEnd = mesh_overlap_edges_params.edge_ends[edgeIdx];
    int sourceObjectId = mesh_overlap_edges_params.edge_source_object_ids[edgeIdx];
    
    long long writeCursor = 0;
    if (mesh_overlap_edges_params.pass == 2) {
        writeCursor = mesh_overlap_edges_params.collision_offsets[edgeIdx];
    }
    
    int totalHits = trace_edge_multi_hits_edges(
        edgeStart,
        edgeEnd,
        sourceObjectId,
        writeCursor);
    
    if (totalHits && mesh_overlap_edges_params.raw_hit_counters) {
        atomicAdd(&mesh_overlap_edges_params.raw_hit_counters[edgeIdx & (overlapRawHitShards - 1)], totalHits);
    }
    if (!mesh_overlap_edges_params.use_hash_table && mesh_overlap_edges_params.pass == 1) {
        mesh_overlap_edges_params.collision_counts[edgeIdx] = totalHits;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Extended program: the plain program's edge test, restricted to a list of source edges and to selected target
// objects. A restricted query launches it in its own pipeline, so the plain query above keeps its exact code.
// Only the hash-table path exists here: the persistent runtime is its only caller.

static __forceinline__ __device__ bool selected_target(int object) {
    const unsigned int* mask = mesh_overlap_edges_params.target_mask;
    return !mask || ((mask[object >> 5] >> (object & 31)) & 1u);
}

// Inserts a pair unless this attempt has already overflowed the table. The runtime discards an overflowed attempt
// and retries it with a larger table, so the remaining hits would only probe a full table (up to 5000 slots each).
static __forceinline__ __device__ void insert_pair_ext(int a, int b) {
    const unsigned int* failed = mesh_overlap_edges_params.hash_insert_failed;
    if (failed && *static_cast<const volatile unsigned int*>(failed)) return;
    insert_hash_table_edges(a, b);
}

extern "C" __global__ void __anyhit__ah_ext() {
    const auto& params = mesh_overlap_edges_params;
    const int target = params.mesh2_triangle_to_object[optixGetPrimitiveIndex()];
    // A hit on an unselected target is ignored without being inserted or counted; traversal still visited it.
    if (selected_target(target)) {
        const int source = static_cast<int>(optixGetPayload_0());
        if (params.swap_pair_order) insert_pair_ext(target, source);
        else insert_pair_ext(source, target);
        optixSetPayload_1(optixGetPayload_1() + 1);
        if (params.pair_hits) {
            // A pair-hits query records the crossing: payload 2 carries the edge, the ray's tmax is the hit's t.
            const unsigned int slot = atomicAdd(params.pair_hit_count, 1u);
            if (slot < params.pair_hit_capacity) {
                PairHit& hit = params.pair_hits[slot];
                const int triangle = static_cast<int>(optixGetPrimitiveIndex());
                const uint3 corners = params.mesh2_indices[triangle];
                hit.edge = static_cast<int>(optixGetPayload_2());
                hit.triangle = triangle;
                hit.t = optixGetRayTmax();
                hit.direction = params.swap_pair_order;
                hit.vertices[0] = params.mesh2_vertices[corners.x];
                hit.vertices[1] = params.mesh2_vertices[corners.y];
                hit.vertices[2] = params.mesh2_vertices[corners.z];
            }
        }
    }
    optixIgnoreIntersection();
}

static __forceinline__ __device__ int trace_edge_ext(const float3& edgeStart, const float3& edgeEnd,
                                                     int sourceObjectId, int edgeIdx) {
    const auto& params = mesh_overlap_edges_params;
    const float3 edgeDir = make_float3(edgeEnd.x - edgeStart.x, edgeEnd.y - edgeStart.y, edgeEnd.z - edgeStart.z);
    const float edgeLength = distance3f(edgeStart, edgeEnd);
    if (edgeLength <= 0.0f) return 0;
    const float3 dirNormalized = normalize3f(edgeDir);
    const float ray_tmax = nextafterf(edgeLength, INFINITY);
    float current_t_min = nextafterf(0.0f, ray_tmax);
    if (params.collect_all_hits) {
        unsigned int source = static_cast<unsigned int>(sourceObjectId);
        unsigned int hits = 0;
        unsigned int edge = static_cast<unsigned int>(edgeIdx);
        optixTrace(params.mesh2_handle, edgeStart, dirNormalized,
                   current_t_min, ray_tmax, 0.0f, OptixVisibilityMask(255),
                   OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 0, source, hits, edge);
        return hits;
    }
    int kMaxIterations = params.overlap_max_iterations;
    if (kMaxIterations <= 0) kMaxIterations = 100;
    int hitsFound = 0;
    for (int iter = 0; iter < kMaxIterations; ++iter) {
        if (current_t_min > ray_tmax) break;
        unsigned int hitFlag = 0;
        unsigned int distance = 0;
        unsigned int primitiveIndex = 0;
        optixTrace(params.mesh2_handle, edgeStart, dirNormalized, current_t_min, ray_tmax, 0.0f,
                   OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0,
                   hitFlag, distance, primitiveIndex);
        if (!hitFlag) break;
        const float t = __uint_as_float(distance);
        if (t > ray_tmax) break;
        const int objectIdTarget = params.mesh2_triangle_to_object[primitiveIndex];
        if (selected_target(objectIdTarget)) {
            hitsFound++;
            if (params.swap_pair_order) insert_pair_ext(objectIdTarget, sourceObjectId);
            else insert_pair_ext(sourceObjectId, objectIdTarget);
        }
        float next_t_min = nextafterf(t, ray_tmax);
        if (next_t_min <= current_t_min) next_t_min = nextafterf(current_t_min, ray_tmax);
        if (next_t_min <= current_t_min) break;
        current_t_min = next_t_min;
    }
    return hitsFound;
}

extern "C" __global__ void __raygen__mesh_overlap_edges_ext() {
    const auto& params = mesh_overlap_edges_params;
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    const int lane = idx.x + idx.y * dim.x + idx.z * dim.x * dim.y;
    if (lane >= params.num_edges) return;
    // A sparse source selection comes as a list of its edges; a dense one as a bitmask, checked here before
    // the ray. Either way an unselected source edge traces no ray.
    const int edgeIdx = params.edge_list ? params.edge_list[lane] : lane;
    const int source = params.edge_source_object_ids[edgeIdx];
    if (params.source_mask && !((params.source_mask[source >> 5] >> (source & 31)) & 1u)) return;
    // A move translates the source edges; the target's BVH stays where it was built.
    const float3 start = params.edge_starts[edgeIdx], end = params.edge_ends[edgeIdx], move = params.origin_offset;
    const int totalHits = trace_edge_ext(make_float3(start.x + move.x, start.y + move.y, start.z + move.z),
                                         make_float3(end.x + move.x, end.y + move.y, end.z + move.z), source,
                                         edgeIdx);
    if (totalHits && params.raw_hit_counters) {
        atomicAdd(&params.raw_hit_counters[lane & (overlapRawHitShards - 1)], totalHits);
    }
}
