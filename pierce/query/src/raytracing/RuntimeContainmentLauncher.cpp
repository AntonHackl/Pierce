#include "RuntimeContainmentLauncher.h"
#include "../optix/OptixHelpers.h"
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace {
void check(OptixResult result, const char* what) {
    if (result != OPTIX_SUCCESS)
        throw std::runtime_error(std::string("Containment pipeline: ") + what + " failed (OptiX error " +
                                 std::to_string(static_cast<int>(result)) + ")");
}
void check(cudaError_t result, const char* what) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("Containment pipeline: ") + what + " failed (" +
                                 cudaGetErrorString(result) + ")");
}
struct __align__(OPTIX_SBT_RECORD_ALIGNMENT) Record { char header[OPTIX_SBT_RECORD_HEADER_SIZE]; };
}

RuntimeContainmentLauncher::RuntimeContainmentLauncher(OptixContext& context, const std::string& ptxPath)
    : context_(context) {
    try {
        std::ifstream file(ptxPath, std::ios::binary);
        if (!file) throw std::runtime_error("Containment module not found: " + ptxPath);
        const std::vector<char> ptx((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

        OptixModuleCompileOptions moduleOptions = {};
        moduleOptions.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
        moduleOptions.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
        moduleOptions.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MODERATE;
        OptixPipelineCompileOptions pipelineOptions = {};
        pipelineOptions.usesMotionBlur = false;
        pipelineOptions.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipelineOptions.numPayloadValues = 3;
        pipelineOptions.numAttributeValues = 2;
        pipelineOptions.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
        pipelineOptions.pipelineLaunchParamsVariableName = "containment_params";
        char log[4096];
        size_t logSize = sizeof(log);
        const OptixResult created = optixModuleCreate(context_.getContext(), &moduleOptions, &pipelineOptions,
                                                      ptx.data(), ptx.size(), log, &logSize, &module_);
        if (created != OPTIX_SUCCESS)
            throw std::runtime_error("Containment module " + ptxPath + " did not compile (OptiX error " +
                                     std::to_string(static_cast<int>(created)) + "): " +
                                     std::string(log, logSize > 1 ? logSize - 1 : 0));

        OptixProgramGroupOptions groupOptions = {};
        OptixProgramGroupDesc raygen = {};
        raygen.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        raygen.raygen.module = module_;
        raygen.raygen.entryFunctionName = "__raygen__containment";
        check(optixProgramGroupCreate(context_.getContext(), &raygen, 1, &groupOptions, nullptr, nullptr, &raygen_),
              "raygen program");
        OptixProgramGroupDesc miss = {};
        miss.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        miss.miss.module = module_;
        miss.miss.entryFunctionName = "__miss__containment";
        check(optixProgramGroupCreate(context_.getContext(), &miss, 1, &groupOptions, nullptr, nullptr, &miss_),
              "miss program");
        OptixProgramGroupDesc hit = {};
        hit.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        hit.hitgroup.moduleAH = module_;
        hit.hitgroup.entryFunctionNameAH = "__anyhit__containment";
        check(optixProgramGroupCreate(context_.getContext(), &hit, 1, &groupOptions, nullptr, nullptr, &hit_),
              "hit program");
        OptixPipelineLinkOptions linkOptions = {};
        linkOptions.maxTraceDepth = 1;
        OptixProgramGroup groups[] = {raygen_, miss_, hit_};
        check(optixPipelineCreate(context_.getContext(), &pipelineOptions, &linkOptions, groups, 3, nullptr, nullptr,
                                  &pipeline_), "pipeline");

        Record records[3] = {};
        check(optixSbtRecordPackHeader(raygen_, &records[0]), "raygen record");
        check(optixSbtRecordPackHeader(miss_, &records[1]), "miss record");
        check(optixSbtRecordPackHeader(hit_, &records[2]), "hit record");
        check(cudaMalloc(reinterpret_cast<void**>(&records_), sizeof(records)), "record allocation");
        check(cudaMemcpy(reinterpret_cast<void*>(records_), records, sizeof(records), cudaMemcpyHostToDevice),
              "record upload");
        check(cudaMalloc(reinterpret_cast<void**>(&params_), sizeof(RuntimeContainmentLaunchParams)),
              "parameter allocation");
        allocatedBytes_ = sizeof(records) + sizeof(RuntimeContainmentLaunchParams);
        sbt_.raygenRecord = records_;
        sbt_.missRecordBase = records_ + sizeof(Record);
        sbt_.missRecordStrideInBytes = sizeof(Record);
        sbt_.missRecordCount = 1;
        sbt_.hitgroupRecordBase = records_ + 2 * sizeof(Record);
        sbt_.hitgroupRecordStrideInBytes = sizeof(Record);
        sbt_.hitgroupRecordCount = 1;
    } catch (...) {
        release();
        throw;
    }
}

RuntimeContainmentLauncher::~RuntimeContainmentLauncher() { release(); }

void RuntimeContainmentLauncher::launch(const RuntimeContainmentLaunchParams& params) {
    if (!params.containee_count) return;
    check(cudaMemcpy(reinterpret_cast<void*>(params_), &params, sizeof(params), cudaMemcpyHostToDevice),
          "parameter upload");
    check(optixLaunch(pipeline_, 0, params_, sizeof(params), &sbt_, params.containee_count, 1, 1), "launch");
    check(cudaDeviceSynchronize(), "launch");
}

void RuntimeContainmentLauncher::release() {
    if (params_) cudaFree(reinterpret_cast<void*>(params_));
    if (records_) cudaFree(reinterpret_cast<void*>(records_));
    if (pipeline_) optixPipelineDestroy(pipeline_);
    if (hit_) optixProgramGroupDestroy(hit_);
    if (miss_) optixProgramGroupDestroy(miss_);
    if (raygen_) optixProgramGroupDestroy(raygen_);
    if (module_) optixModuleDestroy(module_);
    params_ = records_ = 0;
    pipeline_ = nullptr;
    hit_ = miss_ = raygen_ = nullptr;
    module_ = nullptr;
    allocatedBytes_ = 0;
}
