#pragma once
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <opencv2/opencv.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaarithm.hpp>

namespace LightGlue
{
  void setParams(const int* params_);
  void LaunchPreSuperPoint(const cv::cuda::GpuMat &src_, const int order_, cv::cuda::GpuMat &out_);
  void LaunchPreSuperPoint(const cv::cuda::GpuMat &src_, const int order_, cv::cuda::GpuMat &out_, cudaStream_t &stream_);
  void LaunchOutKeyReinitilaze(cv::cuda::GpuMat &in_);
  void LaunchExtractFromTensor(const int64_t* key_, const int64_t* match_, const int matchNum_, cv::cuda::GpuMat &outKey1_, cv::cuda::GpuMat &outKey2_);
  void LaunchExtractGoodFromTensor(const int64_t* key_, const int64_t* match_, const float* score_, const int matchNum_, cv::cuda::GpuMat &outKey1_, cv::cuda::GpuMat &outKey2_);
  void LaunchCalcurateTargetPoint(const cv::cuda::GpuMat &inKey1_, const cv::cuda::GpuMat &inKey2_, const double ratio_, cv::cuda::GpuMat &out_);
  void LaunchCalcurateTargetPoint(const cv::cuda::GpuMat &inKey1_, const cv::cuda::GpuMat &inKey2_, const double ratio_, cv::cuda::GpuMat &out_, cudaStream_t &stream_);
  void LaunchExtractKeyFromTensor(const int64_t* keyTensor_, cv::cuda::GpuMat &outKey1_, cv::cuda::GpuMat &outKey2_);
  void LaunchCalcurateMatchDistanceFromTensor(const float* desTensor_, const int keyNum_, const bool firstFlag_, cv::cuda::GpuMat &match_, cv::cuda::GpuMat &distance_);
  void LaunchExtractDescriptorsFromTensor(const float* desTensor_, const int order_, cv::cuda::GpuMat &desMat_);
  void LaunchExtractDescriptorsFromTensor(const float* desTensor_, const int order_, cv::cuda::GpuMat &out_, cudaStream_t &stream_);
  void LaunchExtractGoodKeyFromTensor(const int64_t* key_, const cv::cuda::GpuMat &match_, cv::cuda::GpuMat &outKey1_, cv::cuda::GpuMat &outKey2_);
  void LaunchExtractGoodKeyFromTensor(const int64_t* key_, const cv::cuda::GpuMat &match_, const int order_, cv::cuda::GpuMat &outKey1_, cv::cuda::GpuMat &outKey2_);
}