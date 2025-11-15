#pragma once
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <opencv2/opencv.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaarithm.hpp>

namespace Split2SuperPoint
{
  int GetInstanceID();
  void SetParams(const int &instanceID_, const cv::Size &modelSize_, const int batchNum_, const int &wholeFeatureNum_);
  void LaunchExtractKeyPtsFromSplit2Tensor(const int &instanceID_, const int64_t* keyTensor_, const int orderFlag_, cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
}