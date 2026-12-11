#include "MeshOverlapEdgesLauncher.h"
#include "../ptx_utils.h"
#include <iostream>
#include <stdexcept>
#include <vector>

MeshOverlapEdgesLauncher::MeshOverlapEdgesLauncher(OptixContext& context, const std::string& ptxPathHint,
                                                   bool extendedProgram)
    : context_(context), ptxPathHint_(ptxPathHint),
    module_(nullptr), pipeline_(nullptr),
    raygenPG_(nullptr), missPG_(nullptr), hitPG_(nullptr),
    d_rg_(0), d_ms_(0), d_hg_(0), d_lp_(0) {
    
    createModule();
    createProgramGroups();
    createPipelines();
    createSBT();
    if (extendedProgram) createExtendedProgram();
}

void MeshOverlapEdgesLauncher::createExtendedProgram() {
    OptixProgramGroupOptions pgOptions = {};
    OptixProgramGroupDesc raygenDesc = {};
    raygenDesc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    raygenDesc.raygen.module = module_;
    raygenDesc.raygen.entryFunctionName = "__raygen__mesh_overlap_edges_ext";
    OPTIX_CHECK(optixProgramGroupCreate(context_.getContext(), &raygenDesc, 1, &pgOptions, nullptr, nullptr,
                                        &extendedRaygenPG_));
    OptixProgramGroupDesc hitDesc = {};
    hitDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hitDesc.hitgroup.moduleCH = module_;
    hitDesc.hitgroup.entryFunctionNameCH = "__closesthit__ch";
    hitDesc.hitgroup.moduleAH = module_;
    hitDesc.hitgroup.entryFunctionNameAH = "__anyhit__ah_ext";
    OPTIX_CHECK(optixProgramGroupCreate(context_.getContext(), &hitDesc, 1, &pgOptions, nullptr, nullptr,
                                        &extendedHitPG_));

    OptixPipelineCompileOptions pipelineCompileOptions = {};
    pipelineCompileOptions.usesMotionBlur = false;
    pipelineCompileOptions.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pipelineCompileOptions.numPayloadValues = 3;
    pipelineCompileOptions.numAttributeValues = 2;
    pipelineCompileOptions.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pipelineCompileOptions.pipelineLaunchParamsVariableName = "mesh_overlap_edges_params";
    OptixPipelineLinkOptions linkOptions = {};
    linkOptions.maxTraceDepth = 1;
    std::vector<OptixProgramGroup> pgs = { extendedRaygenPG_, missPG_, extendedHitPG_ };
    OPTIX_CHECK(optixPipelineCreate(context_.getContext(), &pipelineCompileOptions, &linkOptions,
                                    pgs.data(), pgs.size(), nullptr, nullptr, &extendedPipeline_));

    struct __align__(OPTIX_SBT_RECORD_ALIGNMENT) Record { char header[OPTIX_SBT_RECORD_HEADER_SIZE]; };
    Record rgRecord = {}, hgRecord = {};
    OPTIX_CHECK(optixSbtRecordPackHeader(extendedRaygenPG_, &rgRecord));
    OPTIX_CHECK(optixSbtRecordPackHeader(extendedHitPG_, &hgRecord));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_extended_rg_), sizeof(Record)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_extended_hg_), sizeof(Record)));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_extended_rg_), &rgRecord, sizeof(Record), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_extended_hg_), &hgRecord, sizeof(Record), cudaMemcpyHostToDevice));
    allocatedBytes_ += 2 * sizeof(Record);
    extendedSbt_ = sbt_;
    extendedSbt_.raygenRecord = d_extended_rg_;
    extendedSbt_.hitgroupRecordBase = d_extended_hg_;
    extendedSbt_.hitgroupRecordStrideInBytes = sizeof(Record);
}

void MeshOverlapEdgesLauncher::launchExtended(const MeshOverlapEdgesLaunchParams& params, int numRays) {
    if (!extendedPipeline_) throw std::runtime_error("The overlap launcher was built without the extended program");
    CUDA_CHECK(cudaMemcpy((void*)d_lp_, &params, sizeof(MeshOverlapEdgesLaunchParams), cudaMemcpyHostToDevice));
    OPTIX_CHECK(optixLaunch(extendedPipeline_, 0, d_lp_,
                            sizeof(MeshOverlapEdgesLaunchParams), &extendedSbt_, numRays, 1, 1));
    CUDA_CHECK(cudaDeviceSynchronize());
}

MeshOverlapEdgesLauncher::~MeshOverlapEdgesLauncher() {
    freeInternal();
}

void MeshOverlapEdgesLauncher::createModule() {
    std::string ptxPath = detectPTXPath("mesh_overlap_edges.ptx", ptxPathHint_);
    std::vector<char> ptxData = readPTX(ptxPath.c_str());
    
    OptixModuleCompileOptions moduleCompileOptions = {};
    moduleCompileOptions.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    moduleCompileOptions.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    moduleCompileOptions.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MODERATE;
    
    OptixPipelineCompileOptions pipelineCompileOptions = {};
    pipelineCompileOptions.usesMotionBlur = false;
    pipelineCompileOptions.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pipelineCompileOptions.numPayloadValues = 3;
    pipelineCompileOptions.numAttributeValues = 2;
    pipelineCompileOptions.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pipelineCompileOptions.pipelineLaunchParamsVariableName = "mesh_overlap_edges_params";
    
    char log[8192];
    size_t sizeof_log = sizeof(log);
    
    OptixResult result = optixModuleCreate(context_.getContext(),
                                          &moduleCompileOptions,
                                          &pipelineCompileOptions,
                                          ptxData.data(),
                                          ptxData.size(),
                                          log,
                                          &sizeof_log,
                                          &module_);
    
    if (result != OPTIX_SUCCESS) {
        std::cerr << "OptiX module creation failed for mesh overlap edges: " << result << std::endl;
        if (sizeof_log > 1) {
            std::cerr << "OptiX module log:\n" << log << std::endl;
        }
        std::exit(EXIT_FAILURE);
    }
}

void MeshOverlapEdgesLauncher::createProgramGroups() {
    OptixProgramGroupOptions pgOptions = {};
    
    OptixProgramGroupDesc raygenDesc = {};
    raygenDesc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    raygenDesc.raygen.module = module_;
    raygenDesc.raygen.entryFunctionName = "__raygen__mesh_overlap_edges";
    OPTIX_CHECK(optixProgramGroupCreate(context_.getContext(), &raygenDesc, 1, &pgOptions, nullptr, nullptr, &raygenPG_));
    
    OptixProgramGroupDesc missDesc = {};
    missDesc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    missDesc.miss.module = module_;
    missDesc.miss.entryFunctionName = "__miss__ms";
    OPTIX_CHECK(optixProgramGroupCreate(context_.getContext(), &missDesc, 1, &pgOptions, nullptr, nullptr, &missPG_));
    
    OptixProgramGroupDesc hitDesc = {};
    hitDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hitDesc.hitgroup.moduleCH = module_;
    hitDesc.hitgroup.entryFunctionNameCH = "__closesthit__ch";
    hitDesc.hitgroup.moduleAH = module_;
    hitDesc.hitgroup.entryFunctionNameAH = "__anyhit__ah";
    OPTIX_CHECK(optixProgramGroupCreate(context_.getContext(), &hitDesc, 1, &pgOptions, nullptr, nullptr, &hitPG_));
}

void MeshOverlapEdgesLauncher::createPipelines() {
    OptixPipelineCompileOptions pipelineCompileOptions = {};
    pipelineCompileOptions.usesMotionBlur = false;
    pipelineCompileOptions.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pipelineCompileOptions.numPayloadValues = 3;
    pipelineCompileOptions.numAttributeValues = 2;
    pipelineCompileOptions.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pipelineCompileOptions.pipelineLaunchParamsVariableName = "mesh_overlap_edges_params";
    
    OptixPipelineLinkOptions linkOptions = {};
    linkOptions.maxTraceDepth = 1;
    
    std::vector<OptixProgramGroup> pgs = { raygenPG_, missPG_, hitPG_ };
    OPTIX_CHECK(optixPipelineCreate(context_.getContext(), &pipelineCompileOptions, &linkOptions,
                                    pgs.data(), pgs.size(), nullptr, nullptr, &pipeline_));
}

void MeshOverlapEdgesLauncher::createSBT() {
    struct __align__(OPTIX_SBT_RECORD_ALIGNMENT) RaygenRecord { 
        char header[OPTIX_SBT_RECORD_HEADER_SIZE]; 
    };
    struct __align__(OPTIX_SBT_RECORD_ALIGNMENT) MissRecord { 
        char header[OPTIX_SBT_RECORD_HEADER_SIZE]; 
    };
    struct __align__(OPTIX_SBT_RECORD_ALIGNMENT) HitRecord { 
        char header[OPTIX_SBT_RECORD_HEADER_SIZE]; 
    };
    
    RaygenRecord rgRecord = {};
    OPTIX_CHECK(optixSbtRecordPackHeader(raygenPG_, &rgRecord));
    
    MissRecord msRecord = {};
    OPTIX_CHECK(optixSbtRecordPackHeader(missPG_, &msRecord));
    
    HitRecord hgRecord = {};
    OPTIX_CHECK(optixSbtRecordPackHeader(hitPG_, &hgRecord));
    
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_rg_), sizeof(RaygenRecord)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ms_), sizeof(MissRecord)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_hg_), sizeof(HitRecord)));
    
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_rg_), &rgRecord, sizeof(RaygenRecord), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_ms_), &msRecord, sizeof(MissRecord), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_hg_), &hgRecord, sizeof(HitRecord), cudaMemcpyHostToDevice));
    
    allocatedBytes_ = sizeof(rgRecord) + sizeof(msRecord) + sizeof(hgRecord) + sizeof(MeshOverlapEdgesLaunchParams);
    sbt_ = {};
    sbt_.raygenRecord = d_rg_;
    sbt_.missRecordBase = d_ms_;
    sbt_.missRecordStrideInBytes = sizeof(MissRecord);
    sbt_.missRecordCount = 1;
    sbt_.hitgroupRecordBase = d_hg_;
    sbt_.hitgroupRecordStrideInBytes = sizeof(HitRecord);
    sbt_.hitgroupRecordCount = 1;
    
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_lp_), sizeof(MeshOverlapEdgesLaunchParams)));
}

void MeshOverlapEdgesLauncher::launchMesh1ToMesh2(const MeshOverlapEdgesLaunchParams& params, int numEdges) {
    launchInternal(params, numEdges);
}

void MeshOverlapEdgesLauncher::launchMesh2ToMesh1(const MeshOverlapEdgesLaunchParams& params, int numEdges) {
    launchInternal(params, numEdges);
}

void MeshOverlapEdgesLauncher::launchInternal(const MeshOverlapEdgesLaunchParams& params, int numEdges) {
    CUDA_CHECK(cudaMemcpy((void*)d_lp_, &params, sizeof(MeshOverlapEdgesLaunchParams), cudaMemcpyHostToDevice));

    OPTIX_CHECK(optixLaunch(pipeline_, 0, d_lp_,
                            sizeof(MeshOverlapEdgesLaunchParams), &sbt_, numEdges, 1, 1));
    CUDA_CHECK(cudaDeviceSynchronize());
}

void MeshOverlapEdgesLauncher::freeInternal() {
    allocatedBytes_ = 0;
    if (d_extended_hg_) CUDA_CHECK(cudaFree(reinterpret_cast<void*>(d_extended_hg_)));
    if (d_extended_rg_) CUDA_CHECK(cudaFree(reinterpret_cast<void*>(d_extended_rg_)));
    if (extendedPipeline_) optixPipelineDestroy(extendedPipeline_);
    if (extendedHitPG_) optixProgramGroupDestroy(extendedHitPG_);
    if (extendedRaygenPG_) optixProgramGroupDestroy(extendedRaygenPG_);
    if (d_lp_) CUDA_CHECK(cudaFree(reinterpret_cast<void*>(d_lp_)));
    if (d_hg_) CUDA_CHECK(cudaFree(reinterpret_cast<void*>(d_hg_)));
    if (d_ms_) CUDA_CHECK(cudaFree(reinterpret_cast<void*>(d_ms_)));
    if (d_rg_) CUDA_CHECK(cudaFree(reinterpret_cast<void*>(d_rg_)));
    if (pipeline_) optixPipelineDestroy(pipeline_);
    if (hitPG_) optixProgramGroupDestroy(hitPG_);
    if (missPG_) optixProgramGroupDestroy(missPG_);
    if (raygenPG_) optixProgramGroupDestroy(raygenPG_);
    if (module_) optixModuleDestroy(module_);
}
