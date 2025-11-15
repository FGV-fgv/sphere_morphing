#pragma once
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <opencv2/opencv.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaarithm.hpp>

namespace SimpleSuperPoint
{
  int GetInstanceID();
  void SetParams(const int &instanceID_, const cv::Size &modelSize_, const int &batchNum_, const float &resizeRatio_, const int &featureNum_, const float &score_);
  void LaunchPreSuperPoint(const int &instanceID_, const cv::cuda::GpuMat &in_, const int &orderFlag_, cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchExtractDescriptorsFromTensor(const int &instanceID_, const float* desTensor_, const int &orderFlag_, cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchExtractKeyPtsFromTensor(const int &instanceID_, const int64_t* keyTensor_, const int &orderFlag_, cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchExtractGoodKeysPairs(const int &instanceID_, const cv::cuda::GpuMat &inkey1_, const cv::cuda::GpuMat &inkey2_, const cv::cuda::GpuMat &match_, cv::cuda::GpuMat &outKey1_, cv::cuda::GpuMat &outKey2_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchExtractScoreFromTensor(const int &instanceID_, const float* scoreTensor_, const int &orderFlag_, cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchFeaturePtsConverter(const int &instanceID_, const cv::cuda::GpuMat &transMat_, cv::cuda::GpuMat &keyPts_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchFeaturePtsConverter(const int &instanceID_, const cv::cuda::GpuMat &transMatX_, const cv::cuda::GpuMat &transMatY_, cv::cuda::GpuMat &keyPts_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchFeatureInvalid(const int &instanceID_, const cv::cuda::GpuMat &validMap_, const bool &reverseFlag_, cv::cuda::GpuMat &keyPts_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  int LaunchFeatureCoordinator(const int &instanceID_, cv::cuda::GpuMat &keyPts1_, cv::cuda::GpuMat &keyPts2_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchChangeValidMap(const int &instanceID_, const cv::cuda::GpuMat &inKey_, const int &radius_, cv::cuda::GpuMat &validMap_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchFeatureFilter(const int &instanceID_, const cv::cuda::GpuMat &validMap_, cv::cuda::GpuMat &outKey_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchFeatureRangeFilter(const int &instanceID_, const cv::Rect &validRect_, const bool &isValid_, cv::cuda::GpuMat &outKey_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchMakeMatchMask(const int &instanceID_, const cv::cuda::GpuMat &score1_, const cv::cuda::GpuMat &score2_, cv::cuda::GpuMat &outMask_, cv::cuda::Stream &stream_);
}