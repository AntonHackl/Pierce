#pragma once
#include <cstddef>
#include <vector_types.h>

// Source-edge selection for restricted overlap queries. A mask holds one bit per object: bit o of word o/32.

// Device scratch bytes select_masked_edges needs for numEdges edges.
size_t select_masked_edges_scratch_bytes(int numEdges);

// Writes to d_out, in ascending order, the indices of the edges whose source object is selected, and returns
// how many it wrote. Ascending order keeps the edges' spatial order, so the rays stay coherent.
int select_masked_edges(const int* d_objectIds, int numEdges, const unsigned int* d_mask, int* d_out,
                        void* d_scratch, size_t scratchBytes);

// Copies the endpoints of the listed edges (count of them) to d_starts / d_ends, in list order.
void gather_edges(const int* d_list, int count, const float3* d_edgeStarts, const float3* d_edgeEnds,
                  float3* d_starts, float3* d_ends);
