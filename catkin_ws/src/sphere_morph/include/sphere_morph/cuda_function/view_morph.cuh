#pragma once

#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <cuda_runtime.h>

namespace ViewMorph
{
  void SetImgSize(const int &instanceId_, const cv::Size &imgSize_);
  void SetGridSize(const int &instanceId_, const int &gridSize_);
  void SetKeyNum(const int &instanceId_, const int &keyNum_);
  void SetValidRange(const int &instanceId_, const cv::Point &topLeft_, const cv::Point &bottomRight_);
  int GetInstanceID();
  void LaunchConvertTriList(const int &instanceID_, const cv::cuda::GpuMat &triList_, const short triNum_, const short keyNum_, const cv::cuda::GpuMat &keys, cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchCopytoCUDATriList(const cv::Vec6f &triPts_, const int count_, cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchTriangleInfo(const int &instanceID_, const cv::cuda::GpuMat &triList_, const cv::cuda::GpuMat &keyPts_,  cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchComputeDoubleAffine(const int &instanceID_, const cv::cuda::GpuMat &triList_, const std::array<cv::cuda::GpuMat, 2> &keyPts_, const cv::cuda::GpuMat &midPts_, std::array<cv::cuda::GpuMat, 2> &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchComputeSimpleAffine(const int &instanceID_, const cv::cuda::GpuMat &triList_, const cv::cuda::GpuMat &srcPts_, const cv::cuda::GpuMat &dstPts_, cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchComputeTransMatXY(const int &instanceID_, const cv::cuda::GpuMat &triInfo_, const std::array<cv::cuda::GpuMat, 2> &affine_, std::array<std::array<cv::cuda::GpuMat, 2>, 2> &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchDensityFilterKeyPts(const int &instanceID_, const cv::cuda::GpuMat &inKey_, cv::cuda::GpuMat &validMap_, cv::cuda::GpuMat &outKey_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchRangeFilterKeyPts(const int &instanceID_, cv::cuda::GpuMat &keyPts1_, cv::cuda::GpuMat &keyPts2_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
}