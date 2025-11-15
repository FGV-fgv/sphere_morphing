#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <cuda_runtime.h>

namespace SimpleSphereRendering
{
  int GetInstanceID();
  void SetParams(const int &instanceId_, const cv::Size inSize_, const cv::Size outSize_, const int radius_, const float sf_);
  void SetFeatureNum(const int &instanceId_, const short featureNum_);
  void LaunchTransPointCalculator(const int &instanceId_, const cv::Vec3f &trans_, const cv::cuda::GpuMat &rotMat_, const cv::Point2f &inCenter_, const cv::cuda::GpuMat &preMat_, std::array<cv::cuda::GpuMat, 2> &out_, cv::cuda::GpuMat &in2out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchTransPointCalculator(const int &instanceId_, const cv::Vec3f &trans_, const cv::cuda::GpuMat &rotMat_, const cv::cuda::GpuMat &preMat_, std::array<cv::cuda::GpuMat, 2> &out_, std::array<cv::cuda::GpuMat, 2> &in2out_, std::array<cv::cuda::GpuMat, 2> &phiThetaMat_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchQuat2RotMat(const cv::Vec4f &quat_, cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchEuler2RotMat(const cv::Vec3f &euler_, cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchFillGapsMap(const int &instanceId_, const cv::Point2f &inCenter_, cv::cuda::GpuMat &in2out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  // void LaunchFillGapsMap(const int &instanceId_, const cv::Point2f &inCenter_, std::array<cv::cuda::GpuMat, 2> &in2out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchFillGapsMap(const int &instanceId_, const cv::cuda::GpuMat &mask_, std::array<cv::cuda::GpuMat, 2> &in2out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
  void LaunchAddFloat2TransMat(const int &instanceId_, const std::array<cv::cuda::GpuMat, 2> &in_, const cv::Point2f &add_, std::array<cv::cuda::GpuMat, 2> &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
}
