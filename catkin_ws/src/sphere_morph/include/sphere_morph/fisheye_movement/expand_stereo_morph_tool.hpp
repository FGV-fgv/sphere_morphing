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

class ExpandStereoMorphTool
{
  public:
    ExpandStereoMorphTool(const double camFOV_, const double outFOV_, const double radius_, const double thresholdDistance_, const double camBase_ = 0.06, const cv::Size &inSize_ = cv::Size(640, 480), const bool enableProfiling_ = false);
    ~ExpandStereoMorphTool();

    void Run(const cv::cuda::GpuMat &inImg1_, const cv::cuda::GpuMat &inImg2_, const cv::cuda::GpuMat &inImg3_, const cv::Point2f &center1_, const cv::Point2f &center2_, const cv::Point2f &center3_, const double &ratio1_, const double &ratio2_, const cv::Vec4f &quat_, cv::cuda::GpuMat &outImg1_, cv::cuda::GpuMat &outImg2_);
    void Run(const cv::Mat &inImg1_, const cv::Mat &inImg2_, const cv::Mat &inImg3_, const cv::Point2f &center1_, const cv::Point2f &center2_, const cv::Point2f &center3_, const double &ratio1_, const double &ratio2_, const cv::Vec4f &quat_, cv::cuda::GpuMat &outImg1_, cv::cuda::GpuMat &outImg2_);
    void Run(const cv::Mat &inImg1_, const cv::Mat &inImg2_, const cv::Mat &inImg3_, const cv::Point2f &center1_, const cv::Point2f &center2_, const cv::Point2f &center3_, const double &ratio1_, const double &ratio2_, const cv::Vec4f &quat_, cv::Mat &outImg1_, cv::Mat &outImg2_);
    
    cv::Size GetOutSize()
    {
      return m_vsrt1->GetOutSize();
    }

  private:
    void RunBase(const cv::cuda::GpuMat &inImg1_, const cv::cuda::GpuMat &inImg2_, const cv::cuda::GpuMat &inImg3_, const cv::Point2f &center1_, const cv::Point2f &center2_, const cv::Point2f &center3_, const double &ratio1_, const double &ratio2_, const cv::Vec4f &quat_, cv::cuda::GpuMat &outImg1_, cv::cuda::GpuMat &outImg2_);

    std::unique_ptr<ThreadPoolTool> m_tpt;
    std::unique_ptr<VirtualSphereRenderingTool> m_vsrt1, m_vsrt2;
    std::unique_ptr<Split2SuperPointTool> m_s2spt;
    std::unique_ptr<SimpleSuperPointTool> m_sspt;
    std::unique_ptr<ViewMorphTool> m_vmt1, m_vmt2;
    std::unique_ptr<DepthEstimationTool> m_det1, m_det2;
    std::array<cv::Vec3f, 2> m_trans1, m_trans2;
    std::array<std::array<cv::cuda::GpuMat, 2>, 3> m_wideTrans, m_wideIn2Out;
    std::array<cv::cuda::GpuMat, 2> m_widePhiTheta, m_transPhiTheta;
    std::array<cv::cuda::GpuMat, 3> m_wideImg, m_resizeImg;
    std::array<std::array<cv::cuda::GpuMat, 2>, 2> m_sumKey, m_aroundKey, m_transImg, m_keyTmp, m_trimKey, m_morphImg;
    std::array<std::array<std::array<cv::cuda::GpuMat, 2>, 2>, 2> m_transTrans, m_transIn2Out, m_morphTrans;
    std::vector<double> m_depthVec1, m_depthVec2;
    double m_outFOV, m_camFOV, m_radius, m_thresDis, m_camBase;
    bool m_enableProfiling = false;
    bool m_initFlag = true;
    std::array<std::future<void>, 2> m_threads;
    cv::Size m_inSize;
    std::array<cv::cuda::Stream, 5> m_cudaStream;
    cv::cuda::GpuMat m_inImg1GPU, m_inImg2GPU, m_inImg3GPU, m_outImg1GPU, m_outImg2GPU;

    // プロファイリング用の変数
    std::vector<cv::cuda::Event> m_events;
    std::vector<std::string> m_eventNames;
    int m_frameCount;
};