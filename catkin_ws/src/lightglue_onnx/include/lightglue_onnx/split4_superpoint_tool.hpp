#ifndef   SPLIT4_SUPERPOINT_TOOL_HPP
#define   SPLIT4_SUPERPOINT_TOOL_HPP

#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/cudafeatures2d.hpp>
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
#include "lightglue_onnx/split4_superpoint_kernel_module.cuh"

class Split4SuperPointTool
{
  public:
    Split4SuperPointTool(const std::string modelPath_, const cv::Size modelSize_, const int resizeRatio_ = 1, const int batchSize_ = 4);
    ~Split4SuperPointTool();
  
    void SingleRun(const std::array<cv::cuda::GpuMat, 2> &in_, const double ratio_, std::array<cv::cuda::GpuMat, 3> &outKey_);
    // void StereoRun(const std::array<cv::cuda::GpuMat, 2> &in_, const std::array<double, 2> &ratio_, std::array<cv::cuda::GpuMat, 4> &outKey_);
    // void TripleRun(const std::array<cv::cuda::GpuMat, 3> &in_, const std::array<double, 2> &ratio_, std::array<std::array<cv::cuda::GpuMat, 3>, 2> &outKey_);

  private:
    void Initilaze(const std::string modelPath_, const cv::Size imgSize_, const int batchSize_ = 4);
    void OutKeyInitilaze(std::array<cv::cuda::GpuMat, 3> &outKey_);
    void OutKeyInitilaze(std::array<cv::cuda::GpuMat, 4> &outKey_);
    void OutKeyInitilaze(std::array<std::array<cv::cuda::GpuMat, 3>, 2> &outKey_);
    void SingleRunBase(const std::array<cv::cuda::GpuMat, 2> &in_, const double ratio_, std::array<cv::cuda::GpuMat, 3> &outKey_);
    // void StereoRunBase(const std::array<cv::cuda::GpuMat, 2> &in_, const std::array<double, 2> &ratio_, std::array<cv::cuda::GpuMat, 4> &outKey_);
    // void TripleRunBase(const std::array<cv::cuda::GpuMat, 3> &in_, const std::array<double, 2> &ratio_, std::array<std::array<cv::cuda::GpuMat, 3>, 2> &outKey_);

    cv::Size m_modelSize, m_originalSize, m_wholeSize;
    std::unique_ptr<Ort::Session> m_session;
    std::unique_ptr<Ort::IoBinding> m_binding;
    std::unique_ptr<Ort::Env> m_env;
    Ort::Value m_inTensor, m_keyTensor, m_scoreTensor, m_desTensor;
    cv::cuda::GpuMat m_inBuffer;
    int m_featureNum, m_resizeRatio;
    void* m_keyPtr = nullptr;
    void* m_scorePtr = nullptr;
    void* m_desPtr = nullptr;
    std::array<cudaStream_t, 3> m_stream;
    std::array<cv::cuda::Stream, 3> m_cvStream;
    bool m_resizeFlag = false;
};

#endif // SPLIT4_SUPERPOINT_TOOL_HPP