#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include "sphere_morph/cuda_function/depth_estimation.cuh"

class DepthEstimationTool
{
  public:
    DepthEstimationTool(const cv::Size imgSize_, const int featureNum_, const double camBase_, const double validFOV_ = 180.0);

    void StereoEstimation(const cv::cuda::GpuMat &keyPts1_, const cv::cuda::GpuMat &keyPts2_, const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, const double &ratio_, cv::cuda::GpuMat &outDepth1_, cv::cuda::GpuMat &outDepth2_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    
    void StereoEstimationMin(const cv::cuda::GpuMat &keyPts1_, const cv::cuda::GpuMat &keyPts2_, const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, std::vector<double> &out_, const double &max_ = DBL_MAX, const double &min_ = 0, const double &ratio_ = -1.0, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void StereoEstimationQ1(const cv::cuda::GpuMat &keyPts1_, const cv::cuda::GpuMat &keyPts2_, const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, std::vector<double> &out_, const double &max_ = DBL_MAX, const double &min_ = 0, const double &ratio_ = -1.0, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void StereoEstimationQ2(const cv::cuda::GpuMat &keyPts1_, const cv::cuda::GpuMat &keyPts2_, const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, std::vector<double> &out_, const double &max_ = DBL_MAX, const double &min_ = 0, const double &ratio_ = -1.0, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void StereoEstimationQ3(const cv::cuda::GpuMat &keyPts1_, const cv::cuda::GpuMat &keyPts2_, const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, std::vector<double> &out_, const double &max_ = DBL_MAX, const double &min_ = 0, const double &ratio_ = -1.0, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void StereoEstimationMax(const cv::cuda::GpuMat &keyPts1_, const cv::cuda::GpuMat &keyPts2_, const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, std::vector<double> &out_, const double &max_ = DBL_MAX, const double &min_ = 0, const double &ratio_ = -1.0, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void MinimizeDistortion(const cv::cuda::GpuMat &keyPts1_, const cv::cuda::GpuMat &keyPts2_, const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, const double &ratio_, std::vector<double> &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
      void MinimizeDistortion(const cv::cuda::GpuMat &keyPts1_, const cv::cuda::GpuMat &keyPts2_, const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, const double &ratio_, std::vector<double> &out_, cv::Mat &outSum_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void StereoEstimationPose(const cv::cuda::GpuMat &keyPts1_, const cv::cuda::GpuMat &keyPts2_, const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, const double &ratio_, std::vector<cv::Point3f> &out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());

  private:
    int m_featureNum, m_instanceID;
    const int m_depthNum = 1024;
    const double m_depthMAX = 2.0;
    std::array<cv::cuda::GpuMat,2> m_depthResult, m_depthPhiTheta, m_transRef, m_diffMat, m_sumMat;
    std::array<cv::Mat, 2> m_depthResultCPU;
    std::vector<float> m_depthVec;
    cv::cuda::GpuMat m_poseMat, m_depthMat;
};