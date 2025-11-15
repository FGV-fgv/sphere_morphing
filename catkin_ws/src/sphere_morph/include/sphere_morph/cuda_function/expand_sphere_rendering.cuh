#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <cuda_runtime.h>

namespace ExpandSphereRendering
{
  int GetInstanceID();
  void SetParams(const int &instanceId_, const cv::Size inSize_, const cv::Size outSize_);
  void SetFinalImgSize(const int &instanceId_, const cv::Size finalSize_);
  void LaunchCalurateFinalizeMap(const int &instanceID_, const std::array<cv::cuda::GpuMat, 2> &sphereMat_, const std::array<cv::cuda::GpuMat, 2> &morphMat_, const std::array<cv::cuda::GpuMat, 2> &n2wMat_, std::array<cv::cuda::GpuMat, 2> &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchCalurateSphereTransMap(const int &instanceID_, const std::array<cv::cuda::GpuMat, 2> &sphereMat_, const std::array<cv::cuda::GpuMat, 2> &n2wMat_, std::array<cv::cuda::GpuMat, 2> &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
}
