#include "sphere_morph/fisheye_movement/expand_mono_morph_tool.hpp"

ExpandMonoMorphTool::ExpandMonoMorphTool(const double camFOV_, 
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
  m_sspt = std::make_unique<SimpleSuperPointTool>("/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/superpoint_240_n256.onnx", cv::Size(240, 240), thresholdDistance_, 0.0001);
  m_s2spt = std::make_unique<Split2SuperPointTool>("/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/superpoint_368_184_n512_b4.onnx", m_vsrt1->GetMidSize(), thresholdDistance_, 0.00001);
  m_vmt = std::make_unique<ViewMorphTool>(m_vsrt2->GetMidSize(), m_s2spt->GetFeatureNum()+m_sspt->GetFeatureNum(), m_vsrt2->GetOutROI());
  m_det = std::make_unique<DepthEstimationTool>(m_vsrt1->GetMidSize(), m_s2spt->GetFeatureNum(), m_camBase, m_outFOV);
  m_depthVec.resize(2);
}

ExpandMonoMorphTool::~ExpandMonoMorphTool()
{
  // Destructor
}

void ExpandMonoMorphTool::Run(const cv::cuda::GpuMat &inImg1_, 
                              const cv::cuda::GpuMat &inImg2_, 
                              const cv::Point2f &center1_, 
                              const cv::Point2f &center2_, 
                              const double &ratio_, 
                              const cv::Vec4f &quat_, 
                              cv::cuda::GpuMat &outImg_)
{
  RunBase(inImg1_, inImg2_, center1_, center2_, ratio_, quat_, outImg_);
}

void ExpandMonoMorphTool::Run(const cv::Mat &inImg1_, 
                              const cv::Mat &inImg2_, 
                              const cv::Point2f &center1_, 
                              const cv::Point2f &center2_, 
                              const double &ratio_, 
                              const cv::Vec4f &quat_, 
                              cv::cuda::GpuMat &outImg_)
{
  m_inImg1GPU.upload(inImg1_, m_cudaStream[0]);
  m_inImg2GPU.upload(inImg2_, m_cudaStream[1]);
  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  RunBase(m_inImg1GPU, m_inImg2GPU, center1_, center2_, ratio_, quat_, outImg_);
}

void ExpandMonoMorphTool::Run(const cv::Mat &inImg1_, 
                              const cv::Mat &inImg2_, 
                              const cv::Point2f &center1_, 
                              const cv::Point2f &center2_, 
                              const double &ratio_, 
                              const cv::Vec4f &quat_, 
                              cv::Mat &outImg_)
{
  m_inImg1GPU.upload(inImg1_, m_cudaStream[0]);
  m_inImg2GPU.upload(inImg2_, m_cudaStream[1]);
  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  RunBase(m_inImg1GPU, m_inImg2GPU, center1_, center2_, ratio_, quat_, m_outImgGPU);
  m_outImgGPU.download(outImg_, m_cudaStream[0]);
  m_cudaStream[0].waitForCompletion();
}

void ExpandMonoMorphTool::RunBase(const cv::cuda::GpuMat &inImg1_,
                                  const cv::cuda::GpuMat &inImg2_,
                                  const cv::Point2f &center1_,
                                  const cv::Point2f &center2_,
                                  const double &ratio_,
                                  const cv::Vec4f &quat_,
                                  cv::cuda::GpuMat &outImg_)
{
  double fovDeg_ = 80.0;
  cv::Rect trimROI_;

  if(m_initFlag)
  {
    m_sumKey[0].create(m_s2spt->GetFeatureNum()+m_sspt->GetFeatureNum(), 1, CV_16SC2);
    m_sumKey[1].create(m_s2spt->GetFeatureNum()+m_sspt->GetFeatureNum(), 1, CV_16SC2);

    m_trans[0] = cv::Vec3f(0.0f, 0.0f, 0.0f);
    m_trans[1] = cv::Vec3f(0.0f, 0.0f, 0.0f);

    if(m_enableProfiling)
    {
      m_events.resize(30);
      m_eventNames = {
        "Start",
        "Initial_Sphere_Rendering",
        "Initial_Sphere_Remapping",
        "Split2SuperPointTool_wide",
        "Copy_AroundKeys",
        "DepthEstimation",
        "TransCalculation",
        "Triming_Resize",
        "SimpleSuperPointTool_Narrow",
        "ConvertScale_CopyTrimKeys",
        "Convert_keyPts",
        "FeatureRangeFilter",
        "CombineKeys",
        "StereoCoordinator",
        "GetTransMat",
        "FinalRemap",
        "AddWeighted",
        "End"
      };
      std::cout << "Profiling enabled for ExpandMorphSingleRun" << std::endl;
    }

    m_initFlag = false;

    return;
  }

  int eventIdx_ = 0;
  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_vsrt1->DoubleRendering(cv::Vec3f(0.0f, 0.0f, 0.0f), quat_, center1_, center2_, m_wideTrans, m_wideIn2Out, m_widePhiTheta);
  if(m_enableProfiling) m_events[eventIdx_++].record();

  cv::cuda::remap(inImg1_, m_wideImg[0], m_wideTrans[0][0], m_wideTrans[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[0]);
  cv::cuda::remap(inImg2_, m_wideImg[1], m_wideTrans[1][0], m_wideTrans[1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[1]);
  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_s2spt->SingleRun(m_wideImg, m_aroundKey, m_cudaStream[0], m_cudaStream[1]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_det->MinimizeDistortion(m_aroundKey[0], m_aroundKey[1], m_widePhiTheta, m_widePhiTheta, ratio_, m_depthVec, m_cudaStream[0]);

  m_cudaStream[0].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_trans[0][0] = ratio_*m_camBase/m_depthVec[0];
  m_trans[1][0] = -(1-ratio_)*m_camBase/m_depthVec[1];

  if(m_trans[0][0] <= 0)
  {
    m_trans[0][0] = 0;
  }
  else if(1 <= m_trans[0][0])
  {
    m_trans[0][0] = 1;
  }

  if(m_trans[1][0] <= -1)
  {
    m_trans[1][0] = -1;
  }
  else if(0 <= m_trans[1][0])
  {
    m_trans[1][0] = 0;
  }

  m_threads[0] = m_tpt->enqueue([&]()
  {
    m_vsrt2->SingleRendering(m_trans[0], quat_, center1_, m_transTrans[0], m_transIn2Out[0], m_transPhiTheta, m_cudaStream[2]);
    m_cudaStream[2].waitForCompletion();
    m_vsrt2->SingleRendering(m_trans[1], quat_, center2_, m_transTrans[1], m_transIn2Out[1], m_transPhiTheta, m_cudaStream[2]);
    m_cudaStream[2].waitForCompletion();

    cv::cuda::remap(inImg1_, m_transImg[0], m_transTrans[0][0], m_transTrans[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[2]);
    cv::cuda::remap(inImg2_, m_transImg[1], m_transTrans[1][0], m_transTrans[1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[2]);
    m_cudaStream[2].waitForCompletion();
  });

  double aveTmp_ = (m_camBase/m_depthVec[0]+m_camBase/m_depthVec[1])/2.0;
  if(aveTmp_ >= 1)
  {
    aveTmp_ = 1.0;
  }
  else if(aveTmp_ <= 0)
  {
    aveTmp_ = 0.0;
  }
  double betaTmp_ = m_outFOV*0.5*M_PI/180.0;
  double fovRadTmp_ = (betaTmp_+asin(aveTmp_*cos(betaTmp_)))*2.0;
  fovDeg_ = fovRadTmp_*180.0/M_PI;
  if(fovDeg_ > 180.0*0.8)
  {
    fovDeg_ = 180.0*0.8;
  }
  trimROI_ = m_vsrt1->GetOutROI(fovDeg_);
  if(m_enableProfiling) m_events[eventIdx_++].record();

  cv::cuda::resize(m_wideImg[0](trimROI_), m_resizeImg[0], m_sspt->GetInSize(), 0, 0, 1, m_cudaStream[0]);
  cv::cuda::resize(m_wideImg[1](trimROI_), m_resizeImg[1], m_sspt->GetInSize(), 0, 0, 1, m_cudaStream[1]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_sspt->SingleRun(m_resizeImg, m_keyTmp, m_cudaStream[0], m_cudaStream[1]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  double resizeRatioTmp_ = trimROI_.size().width/(double)m_resizeImg[0].size().width;

  m_keyTmp[0].convertTo(m_trimKey[0], CV_16SC2, resizeRatioTmp_, m_cudaStream[0]);
  m_keyTmp[1].convertTo(m_trimKey[1], CV_16SC2, resizeRatioTmp_, m_cudaStream[1]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();


  m_s2spt->ConvertFeaturePts(m_wideTrans[0], m_aroundKey[0], m_cudaStream[0]);
  m_s2spt->ConvertFeaturePts(m_wideTrans[1], m_aroundKey[1], m_cudaStream[1]);

  m_sspt->ConvertFeaturePts(m_wideTrans[0][0](trimROI_), m_wideTrans[0][1](trimROI_), m_trimKey[0], m_cudaStream[0]);
  m_sspt->ConvertFeaturePts(m_wideTrans[1][0](trimROI_), m_wideTrans[1][1](trimROI_), m_trimKey[1], m_cudaStream[1]);
  m_threads[0].wait();

  m_s2spt->ConvertFeaturePts(m_transIn2Out[0], m_aroundKey[0], m_cudaStream[0]);
  m_s2spt->ConvertFeaturePts(m_transIn2Out[1], m_aroundKey[1], m_cudaStream[1]);

  m_sspt->ConvertFeaturePts(m_transIn2Out[0], m_trimKey[0], m_cudaStream[0]);
  m_sspt->ConvertFeaturePts(m_transIn2Out[1], m_trimKey[1], m_cudaStream[1]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_s2spt->FeatureRangeFilter(m_vsrt2->GetOutROI(), false, m_aroundKey[0], m_cudaStream[0]);
  m_s2spt->FeatureRangeFilter(m_vsrt2->GetOutROI(), false, m_aroundKey[1], m_cudaStream[1]);
  m_s2spt->FeatureRangeFilter(m_vsrt2->GetOutROI(), true, m_trimKey[0], m_cudaStream[0]);
  m_s2spt->FeatureRangeFilter(m_vsrt2->GetOutROI(), true, m_trimKey[1], m_cudaStream[1]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_sumKey[0].setTo(-1, m_cudaStream[0]);
  m_sumKey[1].setTo(-1, m_cudaStream[1]);
  m_aroundKey[0].copyTo(m_sumKey[0].rowRange(0, m_aroundKey[0].rows), m_cudaStream[0]);
  m_aroundKey[1].copyTo(m_sumKey[1].rowRange(0, m_aroundKey[1].rows), m_cudaStream[1]);
  m_trimKey[0].copyTo(m_sumKey[0].rowRange(m_aroundKey[0].rows, m_sumKey[0].rows), m_cudaStream[0]);
  m_trimKey[1].copyTo(m_sumKey[1].rowRange(m_aroundKey[1].rows, m_sumKey[1].rows), m_cudaStream[1]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_s2spt->StereoFeatureCoordinator(m_sumKey[0], m_sumKey[1], m_cudaStream[0]);

  m_cudaStream[0].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_vmt->GetTransMatSingle(m_sumKey, ratio_, m_morphTrans, m_cudaStream[0]);
  m_cudaStream[0].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  cv::cuda::remap(m_transImg[0], m_morphImg[0], m_morphTrans[0][0](m_vsrt2->GetOutROI()), m_morphTrans[0][1](m_vsrt2->GetOutROI()), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[0]);
  cv::cuda::remap(m_transImg[1], m_morphImg[1], m_morphTrans[1][0](m_vsrt2->GetOutROI()), m_morphTrans[1][1](m_vsrt2->GetOutROI()), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[1]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  cv::cuda::addWeighted(m_morphImg[0], 1.0-ratio_, m_morphImg[1], ratio_, 0, outImg_, -1, m_cudaStream[0]);

  m_cudaStream[0].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  if(m_enableProfiling)
  {
    if(++m_frameCount % 100 == 0)
    {
      std::cout << "\n=== ExpandMorphSingleRun Performance Profile (Frame " << m_frameCount << ") ===" << std::endl;
      std::cout << "\n=== eventIdx_ =  " << eventIdx_ << " ===" << std::endl;
      for(size_t i = 0; i < (size_t)(eventIdx_ - 1); i++)
      {
        float ms = cv::cuda::Event::elapsedTime(m_events[i], m_events[i+1]);
        std::cout << std::setw(25) << std::left << m_eventNames[i+1] << ": " 
                  << std::fixed << std::setprecision(3) << std::setw(8) << std::right << ms << " ms" << std::endl;
      }
      float total = cv::cuda::Event::elapsedTime(m_events[0], m_events[eventIdx_-1]);
      std::cout << std::string(40, '-') << std::endl;
      std::cout << std::setw(25) << std::left << "Total" << ": " 
                << std::fixed << std::setprecision(3) << std::setw(8) << std::right << total << " ms (" 
                << std::setprecision(1) << 1000.0f/total << " FPS)" << std::endl;
      std::cout << std::string(40, '=') << std::endl;
    }
  }
}