#pragma once

#include <iomanip>
#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include "sphere_morph/fisheye_movement/virtual_sphere_rendering_tool.hpp"
#include "sphere_morph/fisheye_movement/view_morph_tool.hpp"
#include "sphere_morph/fisheye_movement/depth_estimation_tool.hpp"
#include "nir_shared_lib/tool/thread_pool_tool.hpp"
#include "lightglue_onnx/simple_superpoint_tool.hpp"
#include "lightglue_onnx/split2_superpoint_tool.hpp"

class ExpandMonoMorphTool
{
  public:
    ExpandMonoMorphTool(const double camFOV_, const double outFOV_, const double radius_, const double thresholdDistance_, const double camBase_ = 0.06, const cv::Size &inSize_ = cv::Size(640, 480), const bool enableProfiling_ = false);
    ~ExpandMonoMorphTool();
    
    cv::Size GetOutSize()
    {
      return m_vsrt1->GetOutSize();
    }

    void Run(const cv::cuda::GpuMat &inImg1_, const cv::cuda::GpuMat &inImg2_, const cv::Point2f &center1_, const cv::Point2f &center2_, const double &ratio_, const cv::Vec4f &quat_, cv::cuda::GpuMat &outImg_);
    void Run(const cv::Mat &inImg1_, const cv::Mat &inImg2_, const cv::Point2f &center1_, const cv::Point2f &center2_, const double &ratio_, const cv::Vec4f &quat_, cv::cuda::GpuMat &outImg_);
    void Run(const cv::Mat &inImg1_, const cv::Mat &inImg2_, const cv::Point2f &center1_, const cv::Point2f &center2_, const double &ratio_, const cv::Vec4f &quat_, cv::Mat &outImg_);

  private:
    void RunBase(const cv::cuda::GpuMat &inImg1_, const cv::cuda::GpuMat &inImg2_, const cv::Point2f &center1_, const cv::Point2f &center2_, const double &ratio_, const cv::Vec4f &quat_, cv::cuda::GpuMat &outImg_);
    
    std::unique_ptr<ThreadPoolTool> m_tpt;
    std::unique_ptr<VirtualSphereRenderingTool> m_vsrt1, m_vsrt2;
    std::unique_ptr<Split2SuperPointTool> m_s2spt;
    std::unique_ptr<SimpleSuperPointTool> m_sspt;
    std::unique_ptr<ViewMorphTool> m_vmt;
    std::unique_ptr<DepthEstimationTool> m_det;
    std::array<cv::Vec3f, 2> m_trans;
    std::array<cv::cuda::GpuMat, 2> m_widePhiTheta, m_transPhiTheta, m_wideImg, m_resizeImg, m_sumKey, m_aroundKey, m_transImg, m_keyTmp, m_trimKey, m_morphImg;
    std::array<std::array<cv::cuda::GpuMat, 2>, 2> m_transTrans, m_transIn2Out, m_morphTrans, m_wideTrans, m_wideIn2Out;
    std::vector<double> m_depthVec;
    double m_outFOV, m_camFOV, m_radius, m_thresDis, m_camBase;
    bool m_enableProfiling = false;
    bool m_initFlag = true;
    std::array<std::future<void>, 1> m_threads;
    cv::Size m_inSize;
    std::array<cv::cuda::Stream, 3> m_cudaStream;
    cv::cuda::GpuMat m_inImg1GPU, m_inImg2GPU, m_outImgGPU;

    // プロファイリング用の変数
    std::vector<cv::cuda::Event> m_events;
    std::vector<std::string> m_eventNames;
    int m_frameCount;
};