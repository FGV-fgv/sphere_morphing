#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <cuda_runtime.h>

namespace DepthEstimation
{
  int GetInstanceID();
  void SetParams(const int &instanceId_, const cv::Size &imgSize_, const float &camBaseLength_, const int &featureNum_, const double &validFOV_, const int &depthNum_, const double &depthMAX_);
  void LaunchEstimateDepth(const int &instanceID_, const std::array<cv::cuda::GpuMat, 2> &keyPts_, const std::array<cv::cuda::GpuMat, 2> &phiThetaMat1_, const std::array<cv::cuda::GpuMat, 2> &phiThetaMat2_, const double &ratio_, cv::cuda::GpuMat &out1_, cv::cuda::GpuMat &out2_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchEstimateDepth(const int &instanceID_, const cv::cuda::GpuMat &keyPts1_, const cv::cuda::GpuMat &keyPts2_, const std::array<cv::cuda::GpuMat, 2> &phiThetaMat1_, const std::array<cv::cuda::GpuMat, 2> &phiThetaMat2_, const double &ratio_, cv::cuda::GpuMat &out1_, cv::cuda::GpuMat &out2_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchKeyDepthThreshold(const int &instanceID_, const cv::cuda::GpuMat &keyPts1_, const cv::cuda::GpuMat &keyPts2_, const cv::cuda::GpuMat &depth_, const double &minDepth_, const double &maxDepth_, std::array<cv::cuda::GpuMat, 2> &outKey_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchEstimatePose(const int &instanceID_, const cv::cuda::GpuMat &keyPts1_, const cv::cuda::GpuMat &keyPts2_, const std::array<cv::cuda::GpuMat, 2> &phiThetaMat1_, const std::array<cv::cuda::GpuMat, 2> &phiThetaMat2_, const double &ratio_, cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchEstimateDepthPhiTheta(const int &instanceID_, const cv::cuda::GpuMat &keyPts1_, const cv::cuda::GpuMat &keyPts2_, const std::array<cv::cuda::GpuMat, 2> &phiThetaMat1_, const std::array<cv::cuda::GpuMat, 2> &phiThetaMat2_, const double &ratio_, cv::cuda::GpuMat &out1_, cv::cuda::GpuMat &out2_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchCalculateTransDegree(const int &instanceID_, const std::array<cv::cuda::GpuMat, 2> &depthPhiTheta_, const double &ratio_, std::array<cv::cuda::GpuMat, 2> &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchCalculateDegreeDifference(const int &instanceID_, const std::array<cv::cuda::GpuMat, 2> &depthPhiThetaMat_, const std::array<cv::cuda::GpuMat, 2> &refMat_, const cv::cuda::GpuMat &depthMat_, const double &ratio_, std::array<cv::cuda::GpuMat, 2> &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchCalculatorAdaptiveDepth(const int &instanceID_, const cv::cuda::GpuMat &depthPhiThetaMat_, const cv::cuda::GpuMat &differenceMat_, const cv::cuda::GpuMat &depthMat_, cv::cuda::GpuMat &sumMat_, double &out_);
}
