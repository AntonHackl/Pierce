#pragma once

#include "../optix/OptixContext.h"
#include "RuntimeContainmentLaunchParams.h"
#include <optix.h>
#include <string>

// The worker's containment pipeline (runtime_containment.ptx): one raygen, one miss and an any-hit-only hit group.
// Every failure throws std::runtime_error; nothing here ends the process, so a missing or broken module leaves
// the worker and its resident data serving overlap queries.
class RuntimeContainmentLauncher {
public:
    RuntimeContainmentLauncher(OptixContext& context, const std::string& ptxPath);
    ~RuntimeContainmentLauncher();
    RuntimeContainmentLauncher(const RuntimeContainmentLauncher&) = delete;
    RuntimeContainmentLauncher& operator=(const RuntimeContainmentLauncher&) = delete;

    // One thread per containee (params.containee_count); synchronizes before returning.
    void launch(const RuntimeContainmentLaunchParams& params);
    size_t allocatedBytes() const { return allocatedBytes_; }

private:
    OptixContext& context_;
    OptixModule module_ = nullptr;
    OptixProgramGroup raygen_ = nullptr, miss_ = nullptr, hit_ = nullptr;
    OptixPipeline pipeline_ = nullptr;
    OptixShaderBindingTable sbt_ = {};
    CUdeviceptr records_ = 0, params_ = 0;
    size_t allocatedBytes_ = 0;
    void release();
};
