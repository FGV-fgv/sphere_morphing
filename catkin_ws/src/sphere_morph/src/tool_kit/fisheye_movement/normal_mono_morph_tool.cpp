#include "sphere_morph/fisheye_movement/normal_mono_morph_tool.hpp"

NormalMonoMorphTool::NormalMonoMorphTool(const double camFOV_, 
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

  m_vsrt = std::make_unique<VirtualSphereRenderingTool>(m_camFOV, m_inSize, m_outFOV, m_radius);
  m_sspt = std::make_unique<SimpleSuperPointTool>("/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/superpoint_240_n256.onnx", cv::Size(240, 240), thresholdDistance_, 0.00001);
  m_vmt = std::make_unique<ViewMorphTool>(m_vsrt->GetOutSize(), m_sspt->GetFeatureNum());

  m_resizeRatio = m_vsrt->GetOutSize().width/(double)m_sspt->GetModelSize().width;
}

NormalMonoMorphTool::~NormalMonoMorphTool()
{
  // Destructor
}

void NormalMonoMorphTool::Run(const cv::cuda::GpuMat &inImg1_, 
                              const cv::cuda::GpuMat &inImg2_, 
                              const cv::Point2f &center1_, 
                              const cv::Point2f &center2_, 
                              const double &ratio_, 
                              const cv::Vec4f &quat_, 
                              cv::cuda::GpuMat &outImg_)
{
  RunBase(inImg1_, inImg2_, center1_, center2_, ratio_, quat_, outImg_);
}

void NormalMonoMorphTool::Run(const cv::Mat &inImg1_, 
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

void NormalMonoMorphTool::Run(const cv::Mat &inImg1_, 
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

void NormalMonoMorphTool::RunBase(const cv::cuda::GpuMat &inImg1_,
                                  const cv::cuda::GpuMat &inImg2_,
                                  const cv::Point2f &center1_,
                                  const cv::Point2f &center2_,
                                  const double &ratio_,
                                  const cv::Vec4f &quat_,
                                  cv::cuda::GpuMat &outImg_)
{
  if(m_initFlag)
  {
    if(m_enableProfiling)
    {
      m_events.resize(30);
      m_eventNames = {
        "Start",
        "Sphere_Rendering",
        "Sphere_Remapping",
        "SimpleSuperPointTool",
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

  m_vsrt->DoubleRendering(cv::Vec3f(0.0f, 0.0f, 0.0f), quat_, center1_, center2_, m_sphereTrans, m_sphereIn2Out, m_widePhiTheta);
  if(m_enableProfiling) m_events[eventIdx_++].record();

  cv::cuda::remap(inImg1_, m_sphereImg[0], m_sphereTrans[0][0](m_vsrt->GetOutROI()), m_sphereTrans[0][1](m_vsrt->GetOutROI()), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[0]);
  cv::cuda::remap(inImg2_, m_sphereImg[1], m_sphereTrans[1][0](m_vsrt->GetOutROI()), m_sphereTrans[1][1](m_vsrt->GetOutROI()), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[1]);
  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  cv::cuda::resize(m_sphereImg[0], m_resizeImg[0], cv::Size(240, 240), 0, 0, cv::INTER_LINEAR, m_cudaStream[0]);
  cv::cuda::resize(m_sphereImg[1], m_resizeImg[1], cv::Size(240, 240), 0, 0, cv::INTER_LINEAR, m_cudaStream[1]);
  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_sspt->SingleRun(m_resizeImg, m_keyTmp, m_cudaStream[0], m_cudaStream[1]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  m_keyTmp[0].convertTo(m_keyPts[0], CV_16SC2, m_resizeRatio);
  m_keyTmp[1].convertTo(m_keyPts[1], CV_16SC2, m_resizeRatio);

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_vmt->GetTransMatSingle(m_keyPts, ratio_, m_morphTrans, m_cudaStream[0]);
  m_cudaStream[0].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  cv::cuda::remap(m_sphereImg[0], m_morphImg[0], m_morphTrans[0][0], m_morphTrans[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[0]);
  cv::cuda::remap(m_sphereImg[1], m_morphImg[1], m_morphTrans[1][0], m_morphTrans[1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[1]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  cv::cuda::addWeighted(m_morphImg[0], 1-ratio_, m_morphImg[1], ratio_, 0, outImg_, -1, m_cudaStream[0]);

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
