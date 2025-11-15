#pragma once

#include <iomanip>
#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include "sphere_morph/fisheye_movement/virtual_sphere_rendering_tool.hpp"
#include "sphere_morph/fisheye_movement/view_morph_tool.hpp"
#include "lightglue_onnx/simple_superpoint_tool.hpp"

class NormalMonoMorphTool
{
  public:
    NormalMonoMorphTool(const double camFOV_, const double outFOV_, const double radius_, const double thresholdDistance_, const double camBase_ = 0.06, const cv::Size &inSize_ = cv::Size(640, 480), const bool enableProfiling_ = false);
    ~NormalMonoMorphTool();
    
    cv::Size GetOutSize()
    {
      return m_vsrt->GetOutSize();
    }

    void Run(const cv::cuda::GpuMat &inImg1_, const cv::cuda::GpuMat &inImg2_, const cv::Point2f &center1_, const cv::Point2f &center2_, const double &ratio_, const cv::Vec4f &quat_, cv::cuda::GpuMat &outImg_);
    void Run(const cv::Mat &inImg1_, const cv::Mat &inImg2_, const cv::Point2f &center1_, const cv::Point2f &center2_, const double &ratio_, const cv::Vec4f &quat_, cv::cuda::GpuMat &outImg_);
    void Run(const cv::Mat &inImg1_, const cv::Mat &inImg2_, const cv::Point2f &center1_, const cv::Point2f &center2_, const double &ratio_, const cv::Vec4f &quat_, cv::Mat &outImg_);

  private:
    void RunBase(const cv::cuda::GpuMat &inImg1_, const cv::cuda::GpuMat &inImg2_, const cv::Point2f &center1_, const cv::Point2f &center2_, const double &ratio_, const cv::Vec4f &quat_, cv::cuda::GpuMat &outImg_);
    
    std::unique_ptr<ThreadPoolTool> m_tpt;
    std::unique_ptr<VirtualSphereRenderingTool> m_vsrt;
    std::unique_ptr<SimpleSuperPointTool> m_sspt;
    std::unique_ptr<ViewMorphTool> m_vmt;
    std::array<cv::cuda::GpuMat, 2> m_widePhiTheta, m_sphereImg, m_keyTmp, m_keyPts, m_morphImg, m_resizeImg;
    std::array<std::array<cv::cuda::GpuMat, 2>, 2> m_morphTrans, m_sphereTrans, m_sphereIn2Out;
    double m_outFOV, m_camFOV, m_radius, m_thresDis, m_camBase, m_resizeRatio;
    bool m_enableProfiling = false;
    bool m_initFlag = true;
    cv::Size m_inSize;
    std::array<cv::cuda::Stream, 3> m_cudaStream;
    cv::cuda::GpuMat m_inImg1GPU, m_inImg2GPU, m_outImgGPU;

    // プロファイリング用の変数
    std::vector<cv::cuda::Event> m_events;
    std::vector<std::string> m_eventNames;
    int m_frameCount;
};