#include "sphere_morph/fisheye_movement/normal_stereo_morph_tool.hpp"

NormalStereoMorphTool::NormalStereoMorphTool(const double camFOV_, 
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

  m_vsrt = std::make_unique<VirtualSphereRenderingTool>(m_camFOV, m_inSize, m_outFOV, m_radius);
  m_sspt = std::make_unique<SimpleSuperPointTool>("/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/superpoint_240_n256_b3.onnx", cv::Size(240, 240), thresholdDistance_, 0.0001);
  m_vmt1 = std::make_unique<ViewMorphTool>(m_vsrt->GetOutSize(), m_sspt->GetFeatureNum());
  m_vmt2 = std::make_unique<ViewMorphTool>(m_vsrt->GetOutSize(), m_sspt->GetFeatureNum());

  m_resizeRatio = m_vsrt->GetOutSize().width/(double)m_sspt->GetModelSize().width;
}

NormalStereoMorphTool::~NormalStereoMorphTool()
{
  // Destructor
}

void NormalStereoMorphTool::Run(const cv::cuda::GpuMat &inImg1_, 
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

void NormalStereoMorphTool::Run(const cv::Mat &inImg1_, 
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

void NormalStereoMorphTool::Run(const cv::Mat &inImg1_, 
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

void NormalStereoMorphTool::RunBase(const cv::cuda::GpuMat &inImg1_,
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

  int eventIdx_ = 0;
  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_vsrt->TripleRendering(cv::Vec3f(0.0f, 0.0f, 0.0f), quat_, center1_, center2_, center3_, m_sphereTrans, m_sphereIn2Out, m_spherePhiTheta);
  if(m_enableProfiling) m_events[eventIdx_++].record();

  cv::cuda::remap(inImg1_, m_sphereImg[0], m_sphereTrans[0][0], m_sphereTrans[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[0]);
  cv::cuda::remap(inImg2_, m_sphereImg[1], m_sphereTrans[1][0], m_sphereTrans[1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[1]);
  cv::cuda::remap(inImg3_, m_sphereImg[2], m_sphereTrans[2][0], m_sphereTrans[2][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[2]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_cudaStream[2].waitForCompletion();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  cv::cuda::resize(m_sphereImg[0], m_resizeImg[0], cv::Size(240, 240), 0, 0, cv::INTER_LINEAR, m_cudaStream[0]);
  cv::cuda::resize(m_sphereImg[1], m_resizeImg[1], cv::Size(240, 240), 0, 0, cv::INTER_LINEAR, m_cudaStream[1]);
  cv::cuda::resize(m_sphereImg[2], m_resizeImg[2], cv::Size(240, 240), 0, 0, cv::INTER_LINEAR, m_cudaStream[2]);
  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_cudaStream[2].waitForCompletion();

  m_sspt->DoubleRun(m_resizeImg, m_keyTmp, m_cudaStream[0], m_cudaStream[1], m_cudaStream[2], m_cudaStream[3]);

  m_cudaStream[0].waitForCompletion();
  m_cudaStream[1].waitForCompletion();
  m_cudaStream[2].waitForCompletion();
  m_cudaStream[3].waitForCompletion();

  m_keyTmp[0][0].convertTo(m_keyPts[0][0], CV_16SC2, m_resizeRatio);
  m_keyTmp[0][1].convertTo(m_keyPts[0][1], CV_16SC2, m_resizeRatio);
  m_keyTmp[1][0].convertTo(m_keyPts[1][0], CV_16SC2, m_resizeRatio);
  m_keyTmp[1][1].convertTo(m_keyPts[1][1], CV_16SC2, m_resizeRatio);

  if(m_enableProfiling) m_events[eventIdx_++].record();

  m_threads[0] = m_tpt->enqueue([&]()
  {
    m_vmt1->GetTransMatSingle(m_keyPts[0], ratio1_, m_morphTrans[0], m_cudaStream[0]);
    m_cudaStream[0].waitForCompletion();
  });
  m_threads[1] = m_tpt->enqueue([&]()
  {
    m_vmt2->GetTransMatSingle(m_keyPts[1], ratio2_, m_morphTrans[1], m_cudaStream[1]);
    m_cudaStream[1].waitForCompletion();
  });
  m_threads[0].wait();
  m_threads[1].wait();

  if(m_enableProfiling) m_events[eventIdx_++].record();

  cv::cuda::remap(m_sphereImg[0], m_morphImg[0][0], m_morphTrans[0][0][0], m_morphTrans[0][0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[0]);
  cv::cuda::remap(m_sphereImg[1], m_morphImg[0][1], m_morphTrans[0][1][0], m_morphTrans[0][1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[1]);
  cv::cuda::remap(m_sphereImg[1], m_morphImg[1][0], m_morphTrans[1][0][0], m_morphTrans[1][0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[2]);
  cv::cuda::remap(m_sphereImg[2], m_morphImg[1][1], m_morphTrans[1][1][0], m_morphTrans[1][1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0), m_cudaStream[3]);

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