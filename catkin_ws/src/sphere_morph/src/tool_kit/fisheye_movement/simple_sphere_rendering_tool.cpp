#include "sphere_morph/fisheye_movement/simple_sphere_rendering_tool.hpp"

SimpleSphereRenderingTool::SimpleSphereRenderingTool(const double fisheyeFOV_, const cv::Size inSize_, const double outFOV_, const double radius_, const bool isIn2out_)
{
  m_instanceID = SimpleSphereRendering::GetInstanceID();
  m_isIn2outFlag = isIn2out_;

  m_radius = radius_;
  if(radius_ < 0)
  {
    m_outSize = cv::Size(inSize_.width*(double)outFOV_/(double)fisheyeFOV_, inSize_.width*(double)outFOV_/((double)fisheyeFOV_));
  }
  else
  {
    m_outSize = cv::Size(2*radius_*(double)outFOV_/(double)fisheyeFOV_, 2*radius_*(double)outFOV_/((double)fisheyeFOV_));
  }
  
  m_inSize = inSize_;
  m_fisheyeFOV = M_PI*fisheyeFOV_/180.0;
  m_outFOV = M_PI*outFOV_/180.0;

  Initialize();
}

SimpleSphereRenderingTool::SimpleSphereRenderingTool(const double fisheyeFOV_, const cv::Size inSize_, const cv::Size outSize_, const double radius_, const bool isIn2out_)
{
  m_instanceID = SimpleSphereRendering::GetInstanceID();
  m_isIn2outFlag = isIn2out_;

  m_radius = radius_;
  m_outSize = outSize_;
  m_inSize = inSize_;
  m_fisheyeFOV = M_PI*fisheyeFOV_/180.0;

  if(radius_ < 0)
  {
    m_outFOV = m_fisheyeFOV*outSize_.width/inSize_.width;
  }
  else
  {
    m_outFOV = m_fisheyeFOV*outSize_.width/radius_;
  }

  Initialize();
}

SimpleSphereRenderingTool::SimpleSphereRenderingTool(const double fisheyeFOV_, const cv::Size inSize_, const double outFOV_, const cv::Size outSize_, const double radius_, const bool isIn2out_)
{
  m_instanceID = SimpleSphereRendering::GetInstanceID();
  m_isIn2outFlag = isIn2out_;

  m_radius = radius_;
  m_outSize = outSize_;
  m_inSize = inSize_;
  m_fisheyeFOV = M_PI*fisheyeFOV_/180.0;
  m_outFOV = M_PI*outFOV_/180.0;

  Initialize();
}

SimpleSphereRenderingTool::~SimpleSphereRenderingTool()
{
  m_preRayGPU.release();
}

void SimpleSphereRenderingTool::Initialize()
{
  if(m_radius < 0)
  {
    m_sf = (float)(M_PI/m_fisheyeFOV);
    m_radius = -1;  // 半径が指定されていない場合は-1を設定
  }
  else
  {
    m_sf = (float)(((m_radius/(m_inSize.width/2.0))*M_PI)/m_fisheyeFOV);
  }

  m_rotMat.create(3, 3, CV_32FC1);

  SimpleSphereRendering::SetParams(m_instanceID, m_inSize, m_outSize, m_radius, m_sf);

  cv::Mat rayMat_(m_outSize, CV_32FC3);
  
  // 出力画像の中心
  cv::Point2d outCenter_;
  outCenter_.x = m_outSize.width/2.0;
  outCenter_.y = m_outSize.height/2.0;

  // 出力画像のアスペクト比
  double outAspect_ = (double)m_outSize.width/(double)m_outSize.height;
  
  double tanHalfFOV_ = tan(m_outFOV*0.5);
  
  for(int h = 0; h < m_outSize.height; h++)
  {
    cv::Vec3f *rayPtr_ = rayMat_.ptr<cv::Vec3f>(h);
    
    for(int w = 0; w < m_outSize.width; w++)
    {
      // 正規化された画像座標 [-1, 1]
      cv::Point3d rayTmp_;
      rayTmp_.x = (2.0*w/(double)m_outSize.width - 1.0)*outAspect_*tanHalfFOV_;
      rayTmp_.y = (2.0*h/(double)m_outSize.height - 1.0)*tanHalfFOV_;
      rayTmp_.z = 1.0;
      
      // 正規化
      double norm_ = sqrt(rayTmp_.x * rayTmp_.x + rayTmp_.y * rayTmp_.y + rayTmp_.z * rayTmp_.z);
      rayTmp_.x /= norm_;
      rayTmp_.y /= norm_;
      rayTmp_.z /= norm_;

      rayPtr_[w][0] = (float)rayTmp_.x;
      rayPtr_[w][1] = (float)rayTmp_.y;
      rayPtr_[w][2] = (float)rayTmp_.z;
    }
  }

  // GPUにアップロード
  m_preRayGPU.upload(rayMat_);
  rayMat_.release();
  m_originCenter = cv::Point2f(m_inSize.width/2.0, m_inSize.height/2.0);

  cv::Mat in2outMaskTmp_(m_inSize, CV_8UC1);
  in2outMaskTmp_.setTo(cv::Scalar(0));
  for(int h = 0; h < m_inSize.height; h++)
  {
    uchar *maskPtr_ = in2outMaskTmp_.ptr<uchar>(h);
    for(int w = 0; w < m_inSize.width; w++)
    {
      if(pow((w - m_originCenter.x), 2) + pow((h - m_originCenter.y), 2) <= pow(m_radius, 2))
      {
        maskPtr_[w] = 1; // 半径内のピクセルを1に設定
      }
      else
      {
        maskPtr_[w] = 0;  // 半径外のピクセルを0に設定
      }
    }
  }
  // GPUにアップロード
  m_in2outMask.upload(in2outMaskTmp_);
  in2outMaskTmp_.release();

  std::cout << "SimpleSphereRenderingTool initialized with parameters:" << std::endl;
  std::cout << "  Instance ID: " << m_instanceID << std::endl;
  std::cout << "  Input Size: " << m_inSize << std::endl;
  std::cout << "  Output Size: " << m_outSize << std::endl;
  std::cout << "  Fisheye FOV: " << m_fisheyeFOV * 180.0 / M_PI << " degrees" << std::endl;
  std::cout << "  Output FOV: " << m_outFOV * 180.0 / M_PI << " degrees" << std::endl;
}

void SimpleSphereRenderingTool::SingleRendering(const cv::Vec3f &trans_, 
                                                const cv::Vec4f &quat_, 
                                                const cv::Point2f &inCenter_, 
                                                std::array<cv::cuda::GpuMat, 2> &out_, 
                                                cv::cuda::GpuMat &in2out_, 
                                                cv::cuda::Stream &stream_)
{
  SimpleSphereRendering::LaunchQuat2RotMat(quat_, m_rotMat, stream_);
  RenderingBase(trans_, m_rotMat, inCenter_, out_, in2out_, stream_);
}

void SimpleSphereRenderingTool::SingleRendering(const cv::Vec3f &trans_, 
                                                const cv::Vec3f &euler_, 
                                                const cv::Point2f &inCenter_, 
                                                std::array<cv::cuda::GpuMat, 2> &out_, 
                                                cv::cuda::GpuMat &in2out_, 
                                                cv::cuda::Stream &stream_)
{
  SimpleSphereRendering::LaunchEuler2RotMat(euler_, m_rotMat, stream_);
  RenderingBase(trans_, m_rotMat, inCenter_, out_, in2out_, stream_);
}

void SimpleSphereRenderingTool::SingleRendering(const cv::Vec3f &trans_, 
                                                const cv::cuda::GpuMat &rotMat_, 
                                                const cv::Point2f &inCenter_, 
                                                std::array<cv::cuda::GpuMat, 2> &out_, 
                                                cv::cuda::GpuMat &in2out_, 
                                                cv::cuda::Stream &stream_)
{
  RenderingBase(trans_, rotMat_, inCenter_, out_, in2out_, stream_);
}

void SimpleSphereRenderingTool::SingleRendering(const cv::Vec3f &trans_, 
                                                const cv::Vec4f &quat_, 
                                                const cv::Point2f &inCenter_, 
                                                std::array<cv::cuda::GpuMat, 2> &out_, 
                                                std::array<cv::cuda::GpuMat, 2> &in2out_, 
                                                std::array<cv::cuda::GpuMat, 2> &phiThetaMat_,
                                                cv::cuda::Stream &stream_)
{
  SimpleSphereRendering::LaunchQuat2RotMat(quat_, m_rotMat, stream_);
  SingleRendering(trans_, m_rotMat, inCenter_, out_, in2out_, phiThetaMat_, stream_);
}

void SimpleSphereRenderingTool::SingleRendering(const cv::Vec3f &trans_, 
                                                const cv::Vec3f &euler_, 
                                                const cv::Point2f &inCenter_, 
                                                std::array<cv::cuda::GpuMat, 2> &out_, 
                                                std::array<cv::cuda::GpuMat, 2> &in2out_, 
                                                std::array<cv::cuda::GpuMat, 2> &phiThetaMat_,
                                                cv::cuda::Stream &stream_)
{
  SimpleSphereRendering::LaunchEuler2RotMat(euler_, m_rotMat, stream_);
  SingleRendering(trans_, m_rotMat, inCenter_, out_, in2out_, phiThetaMat_, stream_);
}

void SimpleSphereRenderingTool::SingleRendering(const cv::Vec3f &trans_, 
                                                const cv::cuda::GpuMat &rotMat_, 
                                                const cv::Point2f &inCenter_, 
                                                std::array<cv::cuda::GpuMat, 2> &out_, 
                                                std::array<cv::cuda::GpuMat, 2> &in2out_, 
                                                std::array<cv::cuda::GpuMat, 2> &phiThetaMat_,
                                                cv::cuda::Stream &stream_)
{
  RenderingBase(trans_, rotMat_, phiThetaMat_, stream_);
  CenterAdjust(inCenter_, out_, in2out_, stream_);
}

void SimpleSphereRenderingTool::DoubleRendering(const cv::Vec3f &trans_, 
                                                const cv::Vec4f &quat_, 
                                                const cv::Point2f &inCenter1_, 
                                                const cv::Point2f &inCenter2_, 
                                                std::array<std::array<cv::cuda::GpuMat, 2>, 2> &out_, 
                                                std::array<std::array<cv::cuda::GpuMat, 2>, 2> &in2out_, 
                                                std::array<cv::cuda::GpuMat, 2> &phiThetaMat_,
                                                cv::cuda::Stream &stream_)
{
  SimpleSphereRendering::LaunchQuat2RotMat(quat_, m_rotMat, stream_);
  DoubleRendering(trans_, m_rotMat, inCenter1_, inCenter2_, out_, in2out_, phiThetaMat_, stream_);
}

void SimpleSphereRenderingTool::DoubleRendering(const cv::Vec3f &trans_, 
                                                const cv::Vec3f &euler_, 
                                                const cv::Point2f &inCenter1_, 
                                                const cv::Point2f &inCenter2_, 
                                                std::array<std::array<cv::cuda::GpuMat, 2>, 2> &out_, 
                                                std::array<std::array<cv::cuda::GpuMat, 2>, 2> &in2out_, 
                                                std::array<cv::cuda::GpuMat, 2> &phiThetaMat_,
                                                cv::cuda::Stream &stream_)
{
  SimpleSphereRendering::LaunchEuler2RotMat(euler_, m_rotMat, stream_);
  DoubleRendering(trans_, m_rotMat, inCenter1_, inCenter2_, out_, in2out_, phiThetaMat_, stream_);
}

void SimpleSphereRenderingTool::DoubleRendering(const cv::Vec3f &trans_, 
                                                const cv::cuda::GpuMat &rotMat_, 
                                                const cv::Point2f &inCenter1_, 
                                                const cv::Point2f &inCenter2_, 
                                                std::array<std::array<cv::cuda::GpuMat, 2>, 2> &out_, 
                                                std::array<std::array<cv::cuda::GpuMat, 2>, 2> &in2out_, 
                                                std::array<cv::cuda::GpuMat, 2> &phiThetaMat_,
                                                cv::cuda::Stream &stream_)
{
  RenderingBase(trans_, rotMat_, phiThetaMat_, stream_);
  CenterAdjust(inCenter1_, out_[0], in2out_[0], stream_);
  CenterAdjust(inCenter2_, out_[1], in2out_[1], stream_);
}

void SimpleSphereRenderingTool::TripleRendering(const cv::Vec3f &trans_, 
                                                const cv::Vec4f &quat_, 
                                                const cv::Point2f &inCenter1_, 
                                                const cv::Point2f &inCenter2_, 
                                                const cv::Point2f &inCenter3_, 
                                                std::array<std::array<cv::cuda::GpuMat, 2>, 3> &out_, 
                                                std::array<std::array<cv::cuda::GpuMat, 2>, 3> &in2out_, 
                                                std::array<cv::cuda::GpuMat, 2> &phiThetaMat_,
                                                cv::cuda::Stream &stream_)
{
  SimpleSphereRendering::LaunchQuat2RotMat(quat_, m_rotMat, stream_);
  TripleRendering(trans_, m_rotMat, inCenter1_, inCenter2_, inCenter3_, out_, in2out_, phiThetaMat_, stream_);
}

void SimpleSphereRenderingTool::TripleRendering(const cv::Vec3f &trans_, 
                                                const cv::Vec3f &euler_, 
                                                const cv::Point2f &inCenter1_, 
                                                const cv::Point2f &inCenter2_, 
                                                const cv::Point2f &inCenter3_, 
                                                std::array<std::array<cv::cuda::GpuMat, 2>, 3> &out_, 
                                                std::array<std::array<cv::cuda::GpuMat, 2>, 3> &in2out_, 
                                                std::array<cv::cuda::GpuMat, 2> &phiThetaMat_,
                                                cv::cuda::Stream &stream_)
{
  SimpleSphereRendering::LaunchEuler2RotMat(euler_, m_rotMat, stream_);
  TripleRendering(trans_, m_rotMat, inCenter1_, inCenter2_, inCenter3_, out_, in2out_, phiThetaMat_, stream_);
}

void SimpleSphereRenderingTool::TripleRendering(const cv::Vec3f &trans_, 
                                                const cv::cuda::GpuMat &rotMat_, 
                                                const cv::Point2f &inCenter1_, 
                                                const cv::Point2f &inCenter2_, 
                                                const cv::Point2f &inCenter3_, 
                                                std::array<std::array<cv::cuda::GpuMat, 2>, 3> &out_, 
                                                std::array<std::array<cv::cuda::GpuMat, 2>, 3> &in2out_, 
                                                std::array<cv::cuda::GpuMat, 2> &phiThetaMat_,
                                                cv::cuda::Stream &stream_)
{
  RenderingBase(trans_, rotMat_, phiThetaMat_, stream_);
  CenterAdjust(inCenter1_, out_[0], in2out_[0], stream_);
  CenterAdjust(inCenter2_, out_[1], in2out_[1], stream_);
  CenterAdjust(inCenter3_, out_[2], in2out_[2], stream_);
}

void SimpleSphereRenderingTool::RenderingBase(const cv::Vec3f &trans_, 
                                              const cv::cuda::GpuMat &rotMat_, 
                                              const cv::Point2f &inCenter_, 
                                              std::array<cv::cuda::GpuMat, 2> &out_, 
                                              cv::cuda::GpuMat &in2out_, 
                                              cv::cuda::Stream &stream_)
{
  if(out_[0].size() != m_outSize || out_[0].type() != CV_32F)
  {
    out_[0].create(m_outSize, CV_32F);
  }
  if(out_[1].size() != m_outSize || out_[1].type() != CV_32F)
  {
    out_[1].create(m_outSize, CV_32F);
  }
  if(in2out_.size() != m_inSize || in2out_.type() != CV_16SC2)
  {
    in2out_.create(m_inSize, CV_16SC2);
  }

  in2out_.setTo(cv::Scalar(-1, -1), stream_);
  // out_[0].setTo(cv::Scalar(-1.0f), stream_);
  // out_[1].setTo(cv::Scalar(-1.0f), stream_);
  SimpleSphereRendering::LaunchTransPointCalculator(m_instanceID, trans_, rotMat_, inCenter_, m_preRayGPU, out_, in2out_, stream_);
  stream_.waitForCompletion();

  if(m_isIn2outFlag)
  {
    SimpleSphereRendering::LaunchFillGapsMap(m_instanceID, inCenter_, in2out_, stream_);
    stream_.waitForCompletion();
  }
}

void SimpleSphereRenderingTool::RenderingBase(const cv::Vec3f &trans_, 
                                              const cv::cuda::GpuMat &rotMat_, 
                                              std::array<cv::cuda::GpuMat, 2> &phiThetaMat_, 
                                              cv::cuda::Stream &stream_)
{
  if(m_outTmp[0].size() != m_outSize || m_outTmp[0].type() != CV_32F)
  {
    m_outTmp[0].create(m_outSize, CV_32F);
  }
  if(m_outTmp[1].size() != m_outSize || m_outTmp[1].type() != CV_32F)
  {
    m_outTmp[1].create(m_outSize, CV_32F);
  }
  if(m_in2outTmp[0].size() != m_inSize || m_in2outTmp[0].type() != CV_32F)
  {
    m_in2outTmp[0].create(m_inSize, CV_32F);
  }
  if(m_in2outTmp[1].size() != m_inSize || m_in2outTmp[1].type() != CV_32F)
  {
    m_in2outTmp[1].create(m_inSize, CV_32F);
  }
  if(phiThetaMat_[0].size() != m_outSize || phiThetaMat_[0].type() != CV_32F)
  {
    phiThetaMat_[0].create(m_outSize, CV_32F);
  }
  if(phiThetaMat_[1].size() != m_outSize || phiThetaMat_[1].type() != CV_32F)
  {
    phiThetaMat_[1].create(m_outSize, CV_32F);
  }

  SimpleSphereRendering::LaunchTransPointCalculator(m_instanceID, trans_, rotMat_, m_preRayGPU, m_outTmp, m_in2outTmp, phiThetaMat_, stream_);
  stream_.waitForCompletion();

  if(m_isIn2outFlag)
  {
    SimpleSphereRendering::LaunchFillGapsMap(m_instanceID, m_in2outMask, m_in2outTmp, stream_);
    stream_.waitForCompletion();
  }
}

void SimpleSphereRenderingTool::CenterAdjust(const cv::Point2f &inCenter_, 
                                             std::array<cv::cuda::GpuMat, 2> &out_, 
                                             std::array<cv::cuda::GpuMat, 2> &in2out_, 
                                             cv::cuda::Stream &stream_)
{
  if(out_[0].cols != m_outSize.width || out_[0].rows != m_outSize.height || out_[0].type() != CV_32F)
  {
    out_[0].create(m_outSize, CV_32F);
  }
  if(out_[1].cols != m_outSize.width || out_[1].rows != m_outSize.height || out_[1].type() != CV_32F)
  {
    out_[1].create(m_outSize, CV_32F);
  }
  if(in2out_[0].cols != m_inSize.width || in2out_[0].rows != m_inSize.height || in2out_[0].type() != CV_32F)
  {
    in2out_[0].create(m_inSize, CV_32F);
  }
  if(in2out_[1].cols != m_inSize.width || in2out_[1].rows != m_inSize.height || in2out_[1].type() != CV_32F)
  {
    in2out_[1].create(m_inSize, CV_32F);
  }

  m_centerDiff = inCenter_ - m_originCenter;

  SimpleSphereRendering::LaunchAddFloat2TransMat(m_instanceID, m_outTmp, m_centerDiff, out_, stream_);

  m_in2outAffineMat.at<float>(0, 2) = m_centerDiff.x; // x方向の平行移動
  m_in2outAffineMat.at<float>(1, 2) = m_centerDiff.y; // y方向の平行移動
  cv::cuda::warpAffine(m_in2outTmp[0], in2out_[0], m_in2outAffineMat, m_inSize, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0), stream_);
  cv::cuda::warpAffine(m_in2outTmp[1], in2out_[1], m_in2outAffineMat, m_inSize, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0), stream_);
} 