#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/cudaarithm.hpp>
#include <iostream>
#include "sphere_morph/cuda_function/simple_sphere_rendering.cuh"

class VirtualSphereRenderingTool
{
  public:
    VirtualSphereRenderingTool(const double fisheyeFOV_, const cv::Size inSize_, const double outFOV_, const double radius_ = -1, const bool isIn2out_ = true);
    ~VirtualSphereRenderingTool();

    void SingleRendering(const cv::Vec3f &trans_, const cv::Vec4f &quat_, const cv::Point2f &inCenter_, std::array<cv::cuda::GpuMat, 2> &out2in_, cv::cuda::GpuMat &in2out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void SingleRendering(const cv::Vec3f &trans_, const cv::Vec3f &euler_, const cv::Point2f &inCenter_, std::array<cv::cuda::GpuMat, 2> &out2in_, cv::cuda::GpuMat &in2out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void SingleRendering(const cv::Vec3f &trans_, const cv::cuda::GpuMat &rotMat_, const cv::Point2f &inCenter_, std::array<cv::cuda::GpuMat, 2> &out2in_, cv::cuda::GpuMat &in2out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());

    void SingleRendering(const cv::Vec3f &trans_, const cv::Vec4f &quat_, const cv::Point2f &inCenter_, std::array<cv::cuda::GpuMat, 2> &out2in_, std::array<cv::cuda::GpuMat, 2> &in2out_, std::array<cv::cuda::GpuMat, 2> &phiThetaMat_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void SingleRendering(const cv::Vec3f &trans_, const cv::Vec3f &euler_, const cv::Point2f &inCenter_, std::array<cv::cuda::GpuMat, 2> &out2in_, std::array<cv::cuda::GpuMat, 2> &in2out_, std::array<cv::cuda::GpuMat, 2> &phiThetaMat_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void SingleRendering(const cv::Vec3f &trans_, const cv::cuda::GpuMat &rotMat_, const cv::Point2f &inCenter_, std::array<cv::cuda::GpuMat, 2> &out2in_, std::array<cv::cuda::GpuMat, 2> &in2out_, std::array<cv::cuda::GpuMat, 2> &phiThetaMat_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());

    void DoubleRendering(const cv::Vec3f &trans_, const cv::Vec4f &quat_, const cv::Point2f &inCenter1_, const cv::Point2f &inCenter2_, std::array<std::array<cv::cuda::GpuMat, 2>, 2> &out_, std::array<std::array<cv::cuda::GpuMat, 2>, 2> &in2out_, std::array<cv::cuda::GpuMat, 2> &phiThetaMat_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void DoubleRendering(const cv::Vec3f &trans_, const cv::Vec3f &euler_, const cv::Point2f &inCenter1_, const cv::Point2f &inCenter2_, std::array<std::array<cv::cuda::GpuMat, 2>, 2> &out_, std::array<std::array<cv::cuda::GpuMat, 2>, 2> &in2out_, std::array<cv::cuda::GpuMat, 2> &phiThetaMat_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void DoubleRendering(const cv::Vec3f &trans_, const cv::cuda::GpuMat &rotMat_, const cv::Point2f &inCenter1_, const cv::Point2f &inCenter2_, std::array<std::array<cv::cuda::GpuMat, 2>, 2> &out_, std::array<std::array<cv::cuda::GpuMat, 2>, 2> &in2out_, std::array<cv::cuda::GpuMat, 2> &phiThetaMat_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());

    void TripleRendering(const cv::Vec3f &trans_, const cv::Vec4f &quat_, const cv::Point2f &inCenter1_, const cv::Point2f &inCenter2_, const cv::Point2f &inCenter3_, std::array<std::array<cv::cuda::GpuMat, 2>, 3> &out_, std::array<std::array<cv::cuda::GpuMat, 2>, 3> &in2out_, std::array<cv::cuda::GpuMat, 2> &phiThetaMat_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void TripleRendering(const cv::Vec3f &trans_, const cv::Vec3f &euler_, const cv::Point2f &inCenter1_, const cv::Point2f &inCenter2_, const cv::Point2f &inCenter3_, std::array<std::array<cv::cuda::GpuMat, 2>, 3> &out_, std::array<std::array<cv::cuda::GpuMat, 2>, 3> &in2out_, std::array<cv::cuda::GpuMat, 2> &phiThetaMat_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void TripleRendering(const cv::Vec3f &trans_, const cv::cuda::GpuMat &rotMat_, const cv::Point2f &inCenter1_, const cv::Point2f &inCenter2_, const cv::Point2f &inCenter3_, std::array<std::array<cv::cuda::GpuMat, 2>, 3> &out_, std::array<std::array<cv::cuda::GpuMat, 2>, 3> &in2out_, std::array<cv::cuda::GpuMat, 2> &phiThetaMat_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    
    cv::Size GetOutSize()
    {
      return m_outSize;
    }

    cv::Size GetMidSize()
    {
      return m_midSize;
    }

    cv::Rect GetOutROI()
    {
      return m_outROI;
    }

    cv::Rect GetOutROI(const double &fovDeg_)
    {
      double fovRad_ = fovDeg_ * M_PI / 180.0;
      double tanHalfFOV_ = tan(m_outFOV*0.5);
      cv::Size outSizeTmp_ = cv::Size(m_outSize.width*tan(fovRad_*0.5)/tanHalfFOV_, m_outSize.height*tan(fovRad_*0.5)/tanHalfFOV_);

      return cv::Rect((m_midSize.width-outSizeTmp_.width)/2, (m_midSize.height-outSizeTmp_.height)/2, outSizeTmp_.width, outSizeTmp_.height);
    }

    void GetRotMat(const cv::Vec3f &euler_, cv::cuda::GpuMat &rotMat_)
    {
      if(rotMat_.size() != cv::Size(3, 3))
      {
        rotMat_.create(3, 3, CV_32F);
      }

      SimpleSphereRendering::LaunchEuler2RotMat(euler_, rotMat_);
    }

    void GetRotMat(const cv::Vec4f &quat_, cv::cuda::GpuMat &rotMat_)
    {
      if(rotMat_.size() != cv::Size(3, 3))
      {
        rotMat_.create(3, 3, CV_32F);
      }
      
      SimpleSphereRendering::LaunchQuat2RotMat(quat_, rotMat_);
    }

  private:
    void Initialize();
    void InitializeForSecond();
    void RenderingBase(const cv::Vec3f &trans_, const cv::cuda::GpuMat &rotMat_, const cv::Point2f &inCenter_, std::array<cv::cuda::GpuMat, 2> &out_, cv::cuda::GpuMat &in2out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void RenderingBase(const cv::Vec3f &trans_, const cv::cuda::GpuMat &rotMat_, std::array<cv::cuda::GpuMat, 2> &phiThetaMat_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void CenterAdjust(const cv::Point2f &inCenter_, std::array<cv::cuda::GpuMat, 2> &out_, std::array<cv::cuda::GpuMat, 2> &in2out_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());

    float m_sf;
    int m_radius, m_instanceID;
    cv::Rect m_outROI;
    cv::Size m_outSize, m_inSize, m_midSize;
    double m_fisheyeFOV, m_outFOV;
    cv::cuda::GpuMat m_preRayGPU, m_rotMat, m_in2outMask;
    std::array<cv::cuda::GpuMat, 2> m_in2outTmp, m_outTmp;
    cv::Mat m_in2outAffineMat = (cv::Mat_<float>(2, 3) << 1.0f, 0.0f, 0.0f,    // x方向の平行移動
                                                          0.0f, 1.0f, 0.0f     // y方向の平行移動
    );
    cv::Point2f m_centerDiff = cv::Point2f(0.0f, 0.0f); // 入力画像の中心と出力画像の中心の差分
    cv::Point2f m_originCenter = cv::Point2f(0.0f, 0.0f); // 入力画像の中心
    bool m_isIn2outFlag; // 入力画像から出力画像への変換を行うかどうか
};