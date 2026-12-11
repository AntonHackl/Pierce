#pragma once

#include "common.h"
#include <optix.h>

// The worker's containment test (runtime_containment.cu). Unlike the pierce_containment CLI (one +Z parity ray
// from each object's first vertex), it counts signed crossings along one skewed direction from three sample
// points per containee, against containers that are closed and consistently wound, and calls a pair inside only
// when all three points are inside. Points that disagree make the pair ambiguous.

constexpr int containmentSamples = 3;
// Candidate containers held per containee in the first launch; containees with more are rerun with
// containmentRerunSlots, and those with more than that are counted as overflowed (not tested).
constexpr unsigned int containmentSlots = 64;
constexpr unsigned int containmentRerunSlots = 512;
// What the raygen writes for a pair that is not an overlap pair.
constexpr unsigned char containmentInside = 1;
constexpr unsigned char containmentAmbiguous = 2;
// counters[] of a launch.
constexpr int containmentWritten = 0, containmentReruns = 1, containmentOverflowed = 2, containmentCounters = 3;

// One container a containee's rays crossed: its object id and the signed crossing count of each sample ray
// (+1 for a front-face hit, -1 for a back-face hit).
struct ContainmentSlot {
    int container;
    int crossings[containmentSamples];
};

struct RuntimeContainmentLaunchParams {
    // Containers: one dataset's BVH and, per object, whether it is closed and consistently wound and its box
    // (min at 2*o, max at 2*o+1).
    OptixTraversableHandle containers;
    const int* triangle_to_object;
    const unsigned char* closed;
    const float3* boxes;
    const unsigned int* container_mask;   // Selected containers, one bit per object; null selects all

    // Containees: the objects tested in this launch and their sample points (3 per object, at 3*o + s), moved by
    // sample_offset into the containers' frame.
    const int* containees;
    unsigned int containee_count;
    const float3* samples;
    float3 sample_offset;
    float3 direction;                     // One skewed direction for every ray
    int same_dataset;                     // Containers and containees are one dataset: skip an object itself

    // Per containee in this launch: slot_capacity slots, and the number of distinct containers its rays crossed
    // (above slot_capacity when they did not fit).
    ContainmentSlot* slots;
    unsigned int* slot_counts;
    unsigned int slot_capacity;

    // The overlap pairs of the same query, keyed (A, B), as mesh_overlap_edges.cu inserted them. A pair whose
    // surfaces cross is an overlap pair, never a containment pair.
    const unsigned long long* overlap_table;
    unsigned long long overlap_table_size;
    int containee_is_a;                   // 1: containees are A's objects (A inside B); pairs are (A, B) either way

    // Output: pairs (A, B) and what each is (containmentInside or containmentAmbiguous); room for every slot.
    MeshQueryResult* pairs;
    unsigned char* kinds;
    unsigned int* counters;               // containmentWritten, containmentReruns, containmentOverflowed
    int* reruns;                          // Containees that overflowed slot_capacity; null in the last pass
};
