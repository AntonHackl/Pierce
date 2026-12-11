#include "mesh_overlap_masks.h"
#include "../optix/OptixHelpers.h"
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

namespace {
struct SelectedSource {
    const int* objectIds;
    const unsigned int* mask;
    __device__ bool operator()(int edge) const {
        const int object = objectIds[edge];
        return (mask[object >> 5] >> (object & 31)) & 1u;
    }
};
// The selected count goes to the start of the scratch buffer, cub's temporary storage after it.
constexpr size_t countBytes = 256;
}

size_t select_masked_edges_scratch_bytes(int numEdges) {
    size_t bytes = 0;
    CUDA_CHECK(cub::DeviceSelect::If(nullptr, bytes, thrust::counting_iterator<int>(0), static_cast<int*>(nullptr),
                                     static_cast<int*>(nullptr), numEdges, SelectedSource{nullptr, nullptr}));
    return countBytes + bytes;
}

int select_masked_edges(const int* d_objectIds, int numEdges, const unsigned int* d_mask, int* d_out,
                        void* d_scratch, size_t scratchBytes) {
    int* d_count = static_cast<int*>(d_scratch);
    size_t tempBytes = scratchBytes - countBytes;
    CUDA_CHECK(cub::DeviceSelect::If(static_cast<char*>(d_scratch) + countBytes, tempBytes,
                                     thrust::counting_iterator<int>(0), d_out, d_count, numEdges,
                                     SelectedSource{d_objectIds, d_mask}));
    int count = 0;
    CUDA_CHECK(cudaMemcpy(&count, d_count, sizeof(int), cudaMemcpyDeviceToHost));
    return count;
}
