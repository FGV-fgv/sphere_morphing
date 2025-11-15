#ifndef   LIGHTGLUE_GPU_HPP
#define   LIGHTGLUE_GPU_HPP

#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudawarping.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <numeric>
#include <chrono>
#include <fstream>
#include <omp.h>
#include <map>
#include <onnxruntime_cxx_api.h>
#include <onnxruntime_c_api.h>
#include <cuda_runtime_api.h>
#include "lightglue_onnx/lightglue_kernel_module.cuh"

class LightGlueGPUTool
{
  public:
    LightGlueGPUTool(const std::string modelPath_, const cv::Size imgSize_);
    LightGlueGPUTool(const std::string modelPath_, const cv::Size imgSize_, const int resizeRatio_);
    ~LightGlueGPUTool();
  
    void SingleRun(const std::array<cv::cuda::GpuMat, 2> &in_, const double ratio_, std::array<cv::cuda::GpuMat, 3> &outKey_);
    void StereoRun(const std::array<cv::cuda::GpuMat, 2> &in_, const std::array<double, 2> &ratio_, std::array<cv::cuda::GpuMat, 4> &outKey_);

  private:
    void Initilaze(const std::string modelPath_, const cv::Size imgSize_);
    void OutKeyInitilaze(std::array<cv::cuda::GpuMat, 3> &outKey_);
    void OutKeyInitilaze(std::array<cv::cuda::GpuMat, 4> &outKey_);
    void SingleRunBase(const std::array<cv::cuda::GpuMat, 2> &in_, const double ratio_, std::array<cv::cuda::GpuMat, 3> &outKey_);
    void StereoRunBase(const std::array<cv::cuda::GpuMat, 2> &in_, const std::array<double, 2> &ratio_, std::array<cv::cuda::GpuMat, 4> &outKey_);

    cv::Size m_imgSize, m_originalSize;
    std::unique_ptr<Ort::Session> m_session;
    std::unique_ptr<Ort::IoBinding> m_binding;
    std::unique_ptr<Ort::Env> m_env;
    Ort::Value m_inTensor, m_outKeyTensor;
    cv::cuda::GpuMat m_inBuffer;
    int m_featureNum;
    void* m_keyPtr = nullptr;
    std::array<cudaStream_t, 2> m_stream;
    bool m_resizeFlag = false;
};

#endif // LIGHTGLUE_GPU_HPP