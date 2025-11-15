#pragma once
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <opencv2/opencv.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaarithm.hpp>

namespace Split4SuperPoint
{
  void setParams(const int* params_);
  void LaunchPreSplit4SuperPoint(const cv::cuda::GpuMat &in_, cv::cuda::GpuMat &out_);
  void LaunchExtractDescriptorsFromSplitTensor(const float* desTensor_, cv::cuda::GpuMat &out_);
  void LaunchExtractKeyPtsFromSplit4Tensor(const int64_t* keyTensor_, cv::cuda::GpuMat &out_);
  void LaunchExtractGoodKey(const cv::cuda::GpuMat &inkey1_, const cv::cuda::GpuMat &inkey2_, const cv::cuda::GpuMat &match_, cv::cuda::GpuMat &outKey1_, cv::cuda::GpuMat &outKey2_);
}