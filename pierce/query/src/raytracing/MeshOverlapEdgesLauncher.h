#pragma once

#include "../optix/OptixContext.h"
#include "../optix/OptixHelpers.h"
#include "MeshOverlapEdgesLaunchParams.h"
#include <optix.h>
#include <string>

class MeshOverlapEdgesLauncher {
public:
    // extendedProgram also builds the restricted-query pipeline (masks); the module must then contain
    // __raygen__mesh_overlap_edges_ext and __anyhit__ah_ext. The plain pipeline is the same either way.
    MeshOverlapEdgesLauncher(OptixContext& context, const std::string& ptxPathHint = "", bool extendedProgram = false);
    ~MeshOverlapEdgesLauncher();
    
    MeshOverlapEdgesLauncher(const MeshOverlapEdgesLauncher&) = delete;
    MeshOverlapEdgesLauncher& operator=(const MeshOverlapEdgesLauncher&) = delete;
    
    void launchMesh1ToMesh2(const MeshOverlapEdgesLaunchParams& params, int numEdges);
    
    void launchMesh2ToMesh1(const MeshOverlapEdgesLaunchParams& params, int numEdges);

    // Launches the extended program over numRays rays (the edge list's length, or all edges).
    void launchExtended(const MeshOverlapEdgesLaunchParams& params, int numRays);
    bool hasExtendedProgram() const { return extendedPipeline_ != nullptr; }
    
    size_t allocatedBytes() const { return allocatedBytes_; }
    bool isValid() const { return pipeline_ != nullptr; }
    
private:
    OptixContext& context_;
    std::string ptxPathHint_;
    OptixModule module_;
    OptixPipeline pipeline_;
    OptixProgramGroup raygenPG_;
    OptixProgramGroup missPG_;
    OptixProgramGroup hitPG_;
    OptixShaderBindingTable sbt_;
    CUdeviceptr d_rg_;
    CUdeviceptr d_ms_;
    CUdeviceptr d_hg_;
    CUdeviceptr d_lp_;
    // The extended program shares the module, the miss record and the launch-parameter buffer.
    OptixPipeline extendedPipeline_ = nullptr;
    OptixProgramGroup extendedRaygenPG_ = nullptr;
    OptixProgramGroup extendedHitPG_ = nullptr;
    OptixShaderBindingTable extendedSbt_ = {};
    CUdeviceptr d_extended_rg_ = 0;
    CUdeviceptr d_extended_hg_ = 0;
    size_t allocatedBytes_ = 0;

    void launchInternal(const MeshOverlapEdgesLaunchParams& params, int numEdges);
    
    void createModule();
    void createProgramGroups();
    void createPipelines();
    void createSBT();
    void createExtendedProgram();
    void freeInternal();
};
