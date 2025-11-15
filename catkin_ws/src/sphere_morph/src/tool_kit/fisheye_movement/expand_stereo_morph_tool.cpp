#include "sphere_morph/fisheye_movement/expand_stereo_morph_tool.hpp"

ExpandStereoMorphTool::ExpandStereoMorphTool(const double camFOV_, 
                                                 const double outFOV_, 
                                                 const double radius_, 
                                                 const double thresholdDistance_, 
                                                 const double camBase_, 
                                                 const cv::Size &inSize_, 
                                                 const bool enableProfiling_)
{
  m_camFOV = camFOV_;
  m_outFOV = outFOV_;
  m_radius = radius_;
  m_thresDis = thresholdDistance_;
  m_camBase = camBase_;
  m_inSize = inSize_;
  m_enableProfiling = enableProfiling_;

  m_tpt = std::make_unique<ThreadPoolTool>(m_threads.size());

  m_vsrt1 = std::make_unique<VirtualSphereRenderingTool>(m_camFOV, m_inSize, m_outFOV, m_radius, false);
  m_vsrt2 = std::make_unique<VirtualSphereRenderingTool>(m_camFOV, m_inSize, m_outFOV, m_radius);
  m_sspt = std::make_unique<SimpleSuperPointTool>("/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/superpoint_240_n256_b3.onnx", cv::Size(240, 240), thresholdDistance_, 0.0001);
  m_s2spt = std::make_unique<Split2SuperPointTool>("/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/superpoint_368_184_n512_b6.onnx", m_vsrt1->GetMidSize(), thresholdDistance_, 0.00001);
  m_vmt1 = std::make_unique<ViewMorphTool>(m_vsrt2->GetMidSize(), m_s2spt->GetFeatureNum()+m_sspt->GetFeatureNum(), m_vsrt2->GetOutROI());
  m_vmt2 = std::make_unique<ViewMorphTool>(m_vsrt2->GetMidSize(), m_s2spt->GetFeatureNum()+m_sspt->GetFeatureNum(), m_vsrt2->GetOutROI());
  m_det1 = std::make_unique<DepthEstimationTool>(m_vsrt1->GetMidSize(), m_s2spt->GetFeatureNum(), m_camBase, m_outFOV);
  m_det2 = std::make_unique<DepthEstimationTool>(m_vsrt1->GetMidSize(), m_s2spt->GetFeatureNum(), m_camBase, m_outFOV);
  m_depthVec1.resize(2);
  m_depthVec2.resize(2);
}

ExpandStereoMorphTool::~ExpandStereoMorphTool()
{
  // Destructor
}

void ExpandStereoMorphTool::Run(const cv::cuda::GpuMat &inImg1_, 
                                const cv::cuda::GpuMat &inImg2_, 
                                const cv::cuda::GpuMat &inImg3_, 
                                const cv::Point2f &center1_, 
                                const cv::Point2f &center2_, 
                                const cv::Point2f &center3_, 
                                const double &ratio1_, 
                                const double &ratio2_, 
                                const cv::Vec4f &quat_, 
                                cv::cuda::GpuMat &outImg1_, 
                                cv::cuda::GpuMat &outImg2_)
{
  RunBase(inImg1_, inImg2_, inImg3_, center1_, center2_, center3_, ratio1_, ratio2_, quat_, outImg1_, outImg2_);
}

void ExpandStereoMorphTool::Run(const cv::Mat &inImg1_, 
                                const cv::Mat &inImg2_, 
                                const cv::Mat &inImg3_, 
                                const cv::Point2f &center1_, 
                                const cv::Point2f &center2_, 
                                const cv::Point2f &center3_, 
                                const double &ratio1_, 
                                const double &ratio2_, 
                                const cv::Vec4f &quat_, 
                                cv::cuda::GpuMat &outImg1_, 
                                cv::cuda::GpuMat &outImg2_)
{
  m_inImg1GPU.upload(inImg1_, m_cudaStream[0]);
  m_inImg2GPU.upload(inImg2_, m_cudaStream[1]);
  m_inImg3GPU.upload(inImg3_, m_cudaStream[2]);
  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_cudaStream[2].waitForCompletion();

  RunBase(m_inImg1GPU, m_inImg2GPU, m_inImg3GPU, center1_, center2_, center3_, ratio1_, ratio2_, quat_, outImg1_, outImg2_);
}

void ExpandStereoMorphTool::Run(const cv::Mat &inImg1_, 
                                const cv::Mat &inImg2_, 
                                const cv::Mat &inImg3_, 
                                const cv::Point2f &center1_, 
                                const cv::Point2f &center2_, 
                                const cv::Point2f &center3_, 
                                const double &ratio1_, 
                                const double &ratio2_, 
                                const cv::Vec4f &quat_, 
                                cv::Mat &outImg1_, 
                                cv::Mat &outImg2_)
{
  m_inImg1GPU.upload(inImg1_, m_cudaStream[0]);
  m_inImg2GPU.upload(inImg2_, m_cudaStream[1]);
  m_inImg3GPU.upload(inImg3_, m_cudaStream[2]);
  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_cudaStream[2].waitForCompletion();

  RunBase(m_inImg1GPU, m_inImg2GPU, m_inImg3GPU, center1_, center2_, center3_, ratio1_, ratio2_, quat_, m_outImg1GPU, m_outImg2GPU);

  m_outImg1GPU.download(outImg1_, m_cudaStream[0]);
  m_outImg2GPU.download(outImg2_, m_cudaStream[1]);
  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
}

void ExpandStereoMorphTool::RunBase(const cv::cuda::GpuMat &inImg1_,
                                    const cv::cuda::GpuMat &inImg2_,
                                    const cv::cuda::GpuMat &inImg3_,
                                    const cv::Point2f &center1_,
                                    const cv::Point2f &center2_,
                                    const cv::Point2f &center3_,
                                    const double &ratio1_,
                                    const double &ratio2_,
                                    const cv::Vec4f &quat_,
                                    cv::cuda::GpuMat &outImg1_, 
                                    cv::cuda::GpuMat &outImg2_)
{
  double fovDeg_ = 80.0;
  cv::Rect trimROI_;

  if(m_initFlag)
  {
    m_sumKey[0][0].create(m_s2spt->GetFeatureNum()+m_sspt->GetFeatureNum(), 1, CV_16SC2);
    m_sumKey[0][1].create(m_s2spt->GetFeatureNum()+m_sspt->GetFeatureNum(), 1, CV_16SC2);
    m_sumKey[1][0].create(m_s2spt->GetFeatureNum()+m_sspt->GetFeatureNum(), 1, CV_16SC2);
    m_sumKey[1][1].create(m_s2spt->GetFeatureNum()+m_sspt->GetFeatureNum(), 1, CV_16SC2);

    m_trans1[0] = cv::Vec3f(0.0f, 0.0f, 0.0f);
    m_trans1[1] = cv::Vec3f(0.0f, 0.0f, 0.0f);
    m_trans2[0] = cv::Vec3f(0.0f, 0.0f, 0.0f);
    m_trans2[1] = cv::Vec3f(0.0f, 0.0f, 0.0f);

    if(m_enableProfiling)
    {
      m_events.resize(30);
      m_eventNames = {
        "Start",
        "Initial_Sphere_Rendering",
        "Initial_Sphere_Remapping",
        "Split2SuperPointTool_wide",
        "DepthEstimation",
        "TransCalculation",
        "Triming_Resize",
        "SimpleSuperPointTool_Narrow",
        "ConvertScale",
        "Convert_keyPts",
        "FeatureRangeFilter",
        "CombineKeys",
        "StereoCoordinator",
        "GetTransMat",
        "FinalRemap",
        "AddWeighted",
        "End"
      };
      std::cout << "Profiling enabled for ExpandMorphDoubleRun" << std::endl;
    }

    m_initFlag = false;

    return;
  }

  int eventIdx_ = 0;
  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_vsrt1->TripleRendering(cv::Vec3f(0.0f, 0.0f, 0.0f), quat_, center1_, center2_, center3_, m_wideTrans, m_wideIn2Out, m_widePhiTheta);
  if(m_enableProfiling) m_events[eventIdx_++].record();

  cv::cuda::remap(inImg1_, m_wideImg[0], m_wideTrans[0][0], m_wideTrans[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[0]);
  cv::cuda::remap(inImg2_, m_wideImg[1], m_wideTrans[1][0], m_wideTrans[1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[1]);
  cv::cuda::remap(inImg3_, m_wideImg[2], m_wideTrans[2][0], m_wideTrans[2][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[2]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_cudaStream[2].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_s2spt->DoubleRun(m_wideImg, m_aroundKey, m_cudaStream[0], m_cudaStream[1], m_cudaStream[2], m_cudaStream[3]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_cudaStream[2].waitForCompletion();
  m_cudaStream[3].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_det1->MinimizeDistortion(m_aroundKey[0][0], m_aroundKey[0][1], m_widePhiTheta, m_widePhiTheta, ratio1_, m_depthVec1, m_cudaStream[0]);
  m_det2->MinimizeDistortion(m_aroundKey[1][0], m_aroundKey[1][1], m_widePhiTheta, m_widePhiTheta, ratio2_, m_depthVec2, m_cudaStream[1]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_trans1[0][0] = ratio1_*m_camBase/m_depthVec1[0];
  m_trans1[1][0] = -(1-ratio1_)*m_camBase/m_depthVec1[1];

  m_trans2[0][0] = ratio2_*m_camBase/m_depthVec2[0];
  m_trans2[1][0] = -(1-ratio2_)*m_camBase/m_depthVec2[1];

  if(m_trans1[0][0] <= 0)
  {
    m_trans1[0][0] = 0;
  }
  else if(1 <= m_trans1[0][0])
  {
    m_trans1[0][0] = 1;
  }

  if(m_trans1[1][0] <= -1)
  {
    m_trans1[1][0] = -1;
  }
  else if(0 <= m_trans1[1][0])
  {
    m_trans1[1][0] = 0;
  }

  if(m_trans2[0][0] <= 0)
  {
    m_trans2[0][0] = 0;
  }
  else if(1 <= m_trans2[0][0])
  {
    m_trans2[0][0] = 1;
  }

  if(m_trans2[1][0] <= -1)
  {
    m_trans2[1][0] = -1;
  }
  else if(0 <= m_trans2[1][0])
  {
    m_trans2[1][0] = 0;
  }

  m_threads[0] = m_tpt->enqueue([&]()
  {
    m_vsrt2->SingleRendering(m_trans1[0], quat_, center1_, m_transTrans[0][0], m_transIn2Out[0][0], m_transPhiTheta, m_cudaStream[4]);
    m_cudaStream[4].waitForCompletion();
    m_vsrt2->SingleRendering(m_trans1[1], quat_, center2_, m_transTrans[0][1], m_transIn2Out[0][1], m_transPhiTheta, m_cudaStream[4]);
    m_cudaStream[4].waitForCompletion();
    m_vsrt2->SingleRendering(m_trans2[0], quat_, center1_, m_transTrans[1][0], m_transIn2Out[1][0], m_transPhiTheta, m_cudaStream[4]);
    m_cudaStream[4].waitForCompletion();
    m_vsrt2->SingleRendering(m_trans2[1], quat_, center2_, m_transTrans[1][1], m_transIn2Out[1][1], m_transPhiTheta, m_cudaStream[4]);
    m_cudaStream[4].waitForCompletion();

    cv::cuda::remap(inImg1_, m_transImg[0][0], m_transTrans[0][0][0], m_transTrans[0][0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[4]);
    cv::cuda::remap(inImg2_, m_transImg[0][1], m_transTrans[0][1][0], m_transTrans[0][1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[4]);
    cv::cuda::remap(inImg2_, m_transImg[1][0], m_transTrans[1][0][0], m_transTrans[1][0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[4]);
    cv::cuda::remap(inImg3_, m_transImg[1][1], m_transTrans[1][1][0], m_transTrans[1][1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[4]);
    m_cudaStream[4].waitForCompletion();
  });
  
  double aveTmp_ = (m_camBase/m_depthVec1[0]+m_camBase/m_depthVec1[1]+m_camBase/m_depthVec2[0]+m_camBase/m_depthVec2[1])/4.0;
  if(aveTmp_ >= 1)
  {
    aveTmp_ = 1.0;
  }
  else if(aveTmp_ <= 0)
  {
    aveTmp_ = 0.0;
  }
  double betaTmp_ = 80.0*0.5*M_PI/180.0;
  double fovRadTmp_ = (betaTmp_+asin(aveTmp_*cos(betaTmp_)))*2.0;
  fovDeg_ = fovRadTmp_*180.0/M_PI;
  if(fovDeg_ > 180.0*0.8)
  {
    fovDeg_ = 180.0*0.8;
  }
  if(m_enableProfiling) m_events[eventIdx_++].record();
  
  trimROI_ = m_vsrt1->GetOutROI(fovDeg_);
  cv::cuda::resize(m_wideImg[0](trimROI_), m_resizeImg[0], m_sspt->GetInSize(), 0, 0, 1, m_cudaStream[0]);
  cv::cuda::resize(m_wideImg[1](trimROI_), m_resizeImg[1], m_sspt->GetInSize(), 0, 0, 1, m_cudaStream[1]);
  cv::cuda::resize(m_wideImg[2](trimROI_), m_resizeImg[2], m_sspt->GetInSize(), 0, 0, 1, m_cudaStream[2]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_cudaStream[2].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_sspt->DoubleRun(m_resizeImg, m_keyTmp, m_cudaStream[0], m_cudaStream[1], m_cudaStream[2], m_cudaStream[3]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_cudaStream[2].waitForCompletion();
  m_cudaStream[3].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  double resizeRatioTmp_ = trimROI_.size().width/(double)m_resizeImg[0].size().width;

  m_keyTmp[0][0].convertTo(m_trimKey[0][0], CV_16SC2, resizeRatioTmp_, m_cudaStream[0]);
  m_keyTmp[0][1].convertTo(m_trimKey[0][1], CV_16SC2, resizeRatioTmp_, m_cudaStream[1]);
  m_keyTmp[1][0].convertTo(m_trimKey[1][0], CV_16SC2, resizeRatioTmp_, m_cudaStream[2]);
  m_keyTmp[1][1].convertTo(m_trimKey[1][1], CV_16SC2, resizeRatioTmp_, m_cudaStream[3]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_cudaStream[2].waitForCompletion();
  m_cudaStream[3].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_s2spt->ConvertFeaturePts(m_wideTrans[0], m_aroundKey[0][0], m_cudaStream[0]);
  m_s2spt->ConvertFeaturePts(m_wideTrans[1], m_aroundKey[0][1], m_cudaStream[1]);
  m_s2spt->ConvertFeaturePts(m_wideTrans[1], m_aroundKey[1][0], m_cudaStream[2]);
  m_s2spt->ConvertFeaturePts(m_wideTrans[2], m_aroundKey[1][1], m_cudaStream[3]);

  m_sspt->ConvertFeaturePts(m_wideTrans[0][0](trimROI_), m_wideTrans[0][1](trimROI_), m_trimKey[0][0], m_cudaStream[0]);
  m_sspt->ConvertFeaturePts(m_wideTrans[1][0](trimROI_), m_wideTrans[1][1](trimROI_), m_trimKey[0][1], m_cudaStream[1]);
  m_sspt->ConvertFeaturePts(m_wideTrans[1][0](trimROI_), m_wideTrans[1][1](trimROI_), m_trimKey[1][0], m_cudaStream[2]);
  m_sspt->ConvertFeaturePts(m_wideTrans[2][0](trimROI_), m_wideTrans[2][1](trimROI_), m_trimKey[1][1], m_cudaStream[3]);

  m_threads[0].wait();

  m_s2spt->ConvertFeaturePts(m_transIn2Out[0][0], m_aroundKey[0][0], m_cudaStream[0]);
  m_s2spt->ConvertFeaturePts(m_transIn2Out[0][1], m_aroundKey[0][1], m_cudaStream[1]);
  m_s2spt->ConvertFeaturePts(m_transIn2Out[1][0], m_aroundKey[1][0], m_cudaStream[2]);
  m_s2spt->ConvertFeaturePts(m_transIn2Out[1][1], m_aroundKey[1][1], m_cudaStream[3]);

  m_sspt->ConvertFeaturePts(m_transIn2Out[0][0], m_trimKey[0][0], m_cudaStream[0]);
  m_sspt->ConvertFeaturePts(m_transIn2Out[0][1], m_trimKey[0][1], m_cudaStream[1]);
  m_sspt->ConvertFeaturePts(m_transIn2Out[1][0], m_trimKey[1][0], m_cudaStream[2]);
  m_sspt->ConvertFeaturePts(m_transIn2Out[1][1], m_trimKey[1][1], m_cudaStream[3]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_cudaStream[2].waitForCompletion();
  m_cudaStream[3].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_s2spt->FeatureRangeFilter(m_vsrt2->GetOutROI(), false, m_aroundKey[0][0], m_cudaStream[0]);
  m_s2spt->FeatureRangeFilter(m_vsrt2->GetOutROI(), false, m_aroundKey[0][1], m_cudaStream[1]);
  m_s2spt->FeatureRangeFilter(m_vsrt2->GetOutROI(), false, m_aroundKey[1][0], m_cudaStream[2]);
  m_s2spt->FeatureRangeFilter(m_vsrt2->GetOutROI(), false, m_aroundKey[1][1], m_cudaStream[3]);
  m_s2spt->FeatureRangeFilter(m_vsrt2->GetOutROI(), true, m_trimKey[0][0], m_cudaStream[0]);
  m_s2spt->FeatureRangeFilter(m_vsrt2->GetOutROI(), true, m_trimKey[0][1], m_cudaStream[1]);
  m_s2spt->FeatureRangeFilter(m_vsrt2->GetOutROI(), true, m_trimKey[1][0], m_cudaStream[2]);
  m_s2spt->FeatureRangeFilter(m_vsrt2->GetOutROI(), true, m_trimKey[1][1], m_cudaStream[3]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_cudaStream[2].waitForCompletion();
  m_cudaStream[3].waitForCompletion();
  
  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_sumKey[0][0].setTo(-1, m_cudaStream[0]);
  m_sumKey[0][1].setTo(-1, m_cudaStream[1]);
  m_sumKey[1][0].setTo(-1, m_cudaStream[2]);
  m_sumKey[1][1].setTo(-1, m_cudaStream[3]);
  m_aroundKey[0][0].copyTo(m_sumKey[0][0].rowRange(0, m_aroundKey[0][0].rows), m_cudaStream[0]);
  m_aroundKey[0][1].copyTo(m_sumKey[0][1].rowRange(0, m_aroundKey[0][1].rows), m_cudaStream[1]);
  m_aroundKey[1][0].copyTo(m_sumKey[1][0].rowRange(0, m_aroundKey[1][0].rows), m_cudaStream[2]);
  m_aroundKey[1][1].copyTo(m_sumKey[1][1].rowRange(0, m_aroundKey[1][1].rows), m_cudaStream[3]);
  m_trimKey[0][0].copyTo(m_sumKey[0][0].rowRange(m_aroundKey[0][0].rows, m_sumKey[0][0].rows), m_cudaStream[0]);
  m_trimKey[0][1].copyTo(m_sumKey[0][1].rowRange(m_aroundKey[0][1].rows, m_sumKey[0][1].rows), m_cudaStream[1]);
  m_trimKey[1][0].copyTo(m_sumKey[1][0].rowRange(m_aroundKey[1][0].rows, m_sumKey[1][0].rows), m_cudaStream[2]);
  m_trimKey[1][1].copyTo(m_sumKey[1][1].rowRange(m_aroundKey[1][1].rows, m_sumKey[1][1].rows), m_cudaStream[3]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_cudaStream[2].waitForCompletion();
  m_cudaStream[3].waitForCompletion();
  
  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_s2spt->StereoFeatureCoordinator(m_sumKey[0][0], m_sumKey[0][1], m_cudaStream[0]);
  m_s2spt->StereoFeatureCoordinator(m_sumKey[1][0], m_sumKey[1][1], m_cudaStream[1]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_threads[0] = m_tpt->enqueue([&]()
  {
    m_vmt1->GetTransMatSingle(m_sumKey[0], ratio1_, m_morphTrans[0], m_cudaStream[0]);
    m_cudaStream[0].waitForCompletion();
  });
  m_threads[1] = m_tpt->enqueue([&]()
  {
    m_vmt2->GetTransMatSingle(m_sumKey[1], ratio2_, m_morphTrans[1], m_cudaStream[1]);
    m_cudaStream[1].waitForCompletion();
  });
  m_threads[0].wait();
  m_threads[1].wait();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  cv::cuda::remap(m_transImg[0][0], m_morphImg[0][0], m_morphTrans[0][0][0](m_vsrt2->GetOutROI()), m_morphTrans[0][0][1](m_vsrt2->GetOutROI()), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[0]);
  cv::cuda::remap(m_transImg[0][1], m_morphImg[0][1], m_morphTrans[0][1][0](m_vsrt2->GetOutROI()), m_morphTrans[0][1][1](m_vsrt2->GetOutROI()), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[1]);
  cv::cuda::remap(m_transImg[1][0], m_morphImg[1][0], m_morphTrans[1][0][0](m_vsrt2->GetOutROI()), m_morphTrans[1][0][1](m_vsrt2->GetOutROI()), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[2]);
  cv::cuda::remap(m_transImg[1][1], m_morphImg[1][1], m_morphTrans[1][1][0](m_vsrt2->GetOutROI()), m_morphTrans[1][1][1](m_vsrt2->GetOutROI()), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[3]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_cudaStream[2].waitForCompletion();
  m_cudaStream[3].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  cv::cuda::addWeighted(m_morphImg[0][0], 1.0-ratio1_, m_morphImg[0][1], ratio1_, 0, outImg1_, -1, m_cudaStream[0]);
  cv::cuda::addWeighted(m_morphImg[1][0], 1.0-ratio2_, m_morphImg[1][1], ratio2_, 0, outImg2_, -1, m_cudaStream[1]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  if(m_enableProfiling)
  {
    if(++m_frameCount % 100 == 0)
    {
      std::cout << "\n=== ExpandMorphDoubleRun Performance Profile (Frame " << m_frameCount << ") ===" << std::endl;
      std::cout << "\n=== eventIdx_ =  " << eventIdx_ << " ===" << std::endl;
      for(size_t i = 0; i < eventIdx_ - 1; i++)
      {
        float ms = cv::cuda::Event::elapsedTime(m_events[i], m_events[i+1]);
        std::cout << std::setw(25) << std::left << m_eventNames[i+1] << ": " 
                  << std::fixed << std::setprecision(3) << std::setw(8) << std::right << ms << " ms" << std::endl;
      }
      float total = cv::cuda::Event::elapsedTime(m_events[0], m_events[eventIdx_ - 1]);
      std::cout << std::string(40, '-') << std::endl;
      std::cout << std::setw(25) << std::left << "Total" << ": " 
                << std::fixed << std::setprecision(3) << std::setw(8) << std::right << total << " ms (" 
                << std::setprecision(1) << 1000.0f/total << " FPS)" << std::endl;
      std::cout << std::string(40, '=') << std::endl;
    }
  }
}