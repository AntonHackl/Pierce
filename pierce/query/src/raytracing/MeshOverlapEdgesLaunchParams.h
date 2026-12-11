#pragma once

#include "common.h"

constexpr unsigned int overlapRawHitShards = 16384;

// One hit recorded by a pair-hits query (extended program): a source edge crossing a target triangle.
struct PairHit {
    int edge;            // The source edge's index in its dataset
    int triangle;        // The target triangle's index in its dataset
    float t;             // Distance along the edge from its (moved) start to the crossing
    int direction;       // 0: an edge of A against a triangle of B, 1: an edge of B against a triangle of A
    float3 vertices[3];  // The triangle's vertices, in the target dataset's own frame
};

// Extended launch parameters for edge-based processing
struct MeshOverlapEdgesLaunchParams {
    // Mesh1 edge data
    float3* edge_starts;
    float3* edge_ends;
    int* edge_source_object_ids;
    int num_edges;
    
    // Mesh2 acceleration structure
    OptixTraversableHandle mesh2_handle;
    float3* mesh2_vertices;
    uint3* mesh2_indices;
    int* mesh2_triangle_to_object;
    
    // Hash Table for on-the-fly deduplication
    unsigned long long* hash_table;
    unsigned long long hash_table_size;
    int use_hash_table;
    int use_bitwise_hash;
    unsigned long long* hash_access_counter;
    unsigned long long* hash_contention_counter;
    int track_hash_contention;
    
    // Two-pass results
    int* collision_counts;            // Per-edge collision counts
    long long* collision_offsets;     // Exclusive scan of counts
    MeshQueryResult* results;         // Actual collision pairs
    int pass;                         // 1 = count only, 2 = write results
    int swap_pair_order;              // 0: (source,target), 1: (target,source) -> canonical (mesh1,mesh2)
    int overlap_max_iterations;
    unsigned int* raw_hit_counters;
    unsigned int* hash_insert_failed;
    int collect_all_hits;

    // Read only by the extended program (__raygen__mesh_overlap_edges_ext, __anyhit__ah_ext), which the runtime
    // launches for restricted queries. The plain program never reads these fields.
    const int* edge_list;             // Source edges to trace, ascending; null traces all num_edges edges
    const unsigned int* target_mask;  // One bit per target object (bit i of word i/32); null accepts all targets
    const unsigned int* source_mask;  // One bit per source object; an unselected edge returns before tracing
    float3 origin_offset;             // Added to both endpoints of every source edge (a move, without rebuilding)
    PairHit* pair_hits;               // Pair-hits queries: accepted hits, up to pair_hit_capacity; null otherwise
    unsigned int* pair_hit_count;     // Counts every accepted hit, also those past the capacity
    unsigned int pair_hit_capacity;
};
