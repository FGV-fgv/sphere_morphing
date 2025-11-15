#include "sphere_morph/fisheye_movement/depth_estimation_tool.hpp"

DepthEstimationTool::DepthEstimationTool(const cv::Size imgSize_, const int featureNum_, const double camBase_, const double validFOV_)
{
  m_instanceID = DepthEstimation::GetInstanceID();
  m_featureNum = featureNum_;
  DepthEstimation::SetParams(m_instanceID, imgSize_, camBase_, m_featureNum, validFOV_, m_depthNum, m_depthMAX);
  m_depthVec.reserve(m_featureNum);
}

void DepthEstimationTool::StereoEstimation(const cv::cuda::GpuMat &keyPts1_, 
                                           const cv::cuda::GpuMat &keyPts2_, 
                                           const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, 
                                           const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, 
                                           const double &ratio_,
                                           cv::cuda::GpuMat &outDepth1_, 
                                           cv::cuda::GpuMat &outDepth2_, 
                                           cv::cuda::Stream &stream_)
{
  if(keyPts1_.rows != keyPts2_.rows || phiTheta1_[0].rows != phiTheta2_[0].rows || phiTheta1_[1].rows != phiTheta2_[1].rows)
  {
    throw std::runtime_error("Key points and phi-theta matrices must have matching row counts.");

    return;
  }

  if(keyPts1_.rows != m_featureNum || keyPts2_.rows != m_featureNum)
  {
    throw std::runtime_error("Key points and phi-theta matrices must have matching feature numbers.");

    return;
  }

  if(outDepth1_.cols != 1 || outDepth1_.rows != m_featureNum || outDepth1_.type() != CV_32F)
  {
    outDepth1_.create(m_featureNum, 1, CV_32F);
  }

  if(outDepth2_.cols != 1 || outDepth2_.rows != m_featureNum || outDepth2_.type() != CV_32F)
  {
    outDepth2_.create(m_featureNum, 1, CV_32F);
  }

  DepthEstimation::LaunchEstimateDepth(m_instanceID, keyPts1_, keyPts2_, phiTheta1_, phiTheta2_, ratio_, outDepth1_, outDepth2_, stream_);
}

void DepthEstimationTool::StereoEstimationMin(const cv::cuda::GpuMat &keyPts1_, 
                                              const cv::cuda::GpuMat &keyPts2_, 
                                              const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, 
                                              const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, 
                                              std::vector<double> &out_, 
                                              const double &max_,
                                              const double &min_,
                                              const double &ratio_,
                                              cv::cuda::Stream &stream_)
{
  StereoEstimation(keyPts1_, keyPts2_, phiTheta1_, phiTheta2_, ratio_, m_depthResult[0], m_depthResult[1], stream_);

  stream_.waitForCompletion();

  m_depthResult[0].download(m_depthResultCPU[0], stream_);
  m_depthResult[1].download(m_depthResultCPU[1], stream_);

  stream_.waitForCompletion();

  out_.resize(2);

  for(int i = 0; i < 2; i++)
  {
    m_depthVec.clear();
    int validNum_ = 0;

    for(int a = 0; a < m_depthResultCPU[i].size().height; a++)
    {
      double depthValue_ = m_depthResultCPU[i].at<float>(a, 0);
      if(min_ <= depthValue_ && depthValue_ <= max_)
      {
        m_depthVec.push_back(depthValue_);
        validNum_++;
      }
    }
    
    if(validNum_ == 0)
    {
      out_[i] = max_; // デフォルト値
    }

    std::sort(m_depthVec.begin(), m_depthVec.end());

    if (min_ < m_depthVec[0])
    {
      out_[i] = m_depthVec[0]; // 最小値がmin_より大きい場合は最小値を返す
    }
    else if (max_ < m_depthVec[0])
    {
      out_[i] = max_; // 最小値がmin_より大きい場合は最小値を返す
    }
    else
    {
      out_[i] =  min_;
    }
  }
}

void DepthEstimationTool::StereoEstimationQ1(const cv::cuda::GpuMat &keyPts1_, 
                                             const cv::cuda::GpuMat &keyPts2_, 
                                             const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, 
                                             const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, 
                                             std::vector<double> &out_, 
                                             const double &max_,
                                             const double &min_,
                                             const double &ratio_,
                                             cv::cuda::Stream &stream_)
{
  StereoEstimation(keyPts1_, keyPts2_, phiTheta1_, phiTheta2_, ratio_, m_depthResult[0], m_depthResult[1], stream_);

  stream_.waitForCompletion();

  m_depthResult[0].download(m_depthResultCPU[0], stream_);
  m_depthResult[1].download(m_depthResultCPU[1], stream_);

  stream_.waitForCompletion();

  out_.resize(2);

  for(int i = 0; i < 2; i++)
  {
    m_depthVec.clear();
    int validNum_ = 0;

    for(int a = 0; a < m_depthResultCPU[i].size().height; a++)
    {
      double depthValue_ = m_depthResultCPU[i].at<float>(a, 0);
      if(min_ <= depthValue_ && depthValue_ <= max_)
      {
        m_depthVec.push_back(depthValue_);
        validNum_++;
      }
    }
    
    if(validNum_ == 0)
    {
      out_[i] = max_; // デフォルト値
    }

    std::sort(m_depthVec.begin(), m_depthVec.end());
    // Q1の正確な計算（線形補間使用）
    double pos_ = 0.25*(validNum_-1);
    int lower_ = (int)std::floor(pos_);
    int upper_ = (int)std::ceil(pos_);

    if (lower_ == upper_)
    {
      out_[i] = m_depthVec[lower_];
    }
    else
    {
      double weight_ = pos_ - lower_;

      out_[i] = m_depthVec[lower_] * (1.0 - weight_) + m_depthVec[upper_] * weight_;
    }
  }
}

void DepthEstimationTool::StereoEstimationQ2(const cv::cuda::GpuMat &keyPts1_, 
                                             const cv::cuda::GpuMat &keyPts2_, 
                                             const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, 
                                             const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, 
                                             std::vector<double> &out_,
                                             const double &max_,
                                             const double &min_,
                                             const double &ratio_,
                                             cv::cuda::Stream &stream_)
{
  StereoEstimation(keyPts1_, keyPts2_, phiTheta1_, phiTheta2_, ratio_, m_depthResult[0], m_depthResult[1], stream_);

  stream_.waitForCompletion();

  m_depthResult[0].download(m_depthResultCPU[0], stream_);
  m_depthResult[1].download(m_depthResultCPU[1], stream_);

  stream_.waitForCompletion();

  out_.resize(2);

  for(int i = 0; i < 2; i++)
  {
    m_depthVec.clear();
    int validNum_ = 0;

    for(int a = 0; a < m_depthResultCPU[i].size().height; a++)
    {
      double depthValue_ = m_depthResultCPU[i].at<float>(a, 0);
      if(min_ <= depthValue_ && depthValue_ <= max_)
      {
        m_depthVec.push_back(depthValue_);
        validNum_++;
      }
    }

    if(validNum_ == 0)
    {
      out_[i] = max_; // デフォルト値
    }
    
    std::sort(m_depthVec.begin(), m_depthVec.end());
    // Q1の正確な計算（線形補間使用）
    double pos_ = 0.5*(validNum_-1);
    int lower_ = (int)std::floor(pos_);
    int upper_ = (int)std::ceil(pos_);

    if (lower_ == upper_)
    {
      out_[i] = m_depthVec[lower_];
    }
    else
    {
      double weight_ = pos_ - lower_;
      
      out_[i] = m_depthVec[lower_] * (1.0 - weight_) + m_depthVec[upper_] * weight_;
    }
  }
}

void DepthEstimationTool::StereoEstimationQ3(const cv::cuda::GpuMat &keyPts1_, 
                                               const cv::cuda::GpuMat &keyPts2_, 
                                               const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, 
                                               const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, 
                                               std::vector<double> &out_, 
                                               const double &max_,
                                               const double &min_,
                                               const double &ratio_,
                                               cv::cuda::Stream &stream_)
{
  StereoEstimation(keyPts1_, keyPts2_, phiTheta1_, phiTheta2_, ratio_, m_depthResult[0], m_depthResult[1], stream_);

  stream_.waitForCompletion();

  m_depthResult[0].download(m_depthResultCPU[0], stream_);
  m_depthResult[1].download(m_depthResultCPU[1], stream_);

  stream_.waitForCompletion();

  out_.resize(2);

  for(int i = 0; i < 2; i++)
  {
    m_depthVec.clear();
    int validNum_ = 0;

    for(int a = 0; a < m_depthResultCPU[i].size().height; a++)
    {
      double depthValue_ = m_depthResultCPU[i].at<float>(a, 0);
      if(min_ <= depthValue_ && depthValue_ <= max_)
      {
        m_depthVec.push_back(depthValue_);
        validNum_++;
      }
    }

    if(validNum_ == 0)
    {
      out_[i] = max_; // デフォルト値
    }
    
    std::sort(m_depthVec.begin(), m_depthVec.end());
    // Q1の正確な計算（線形補間使用）
    double pos_ = 0.75*(validNum_-1);
    int lower_ = (int)std::floor(pos_);
    int upper_ = (int)std::ceil(pos_);

    if (lower_ == upper_)
    {
      out_[i] = m_depthVec[lower_];
    }
    else
    {
      double weight_ = pos_ - lower_;
      
      out_[i] = m_depthVec[lower_] * (1.0 - weight_) + m_depthVec[upper_] * weight_;
    }
  }
}

void DepthEstimationTool::StereoEstimationMax(const cv::cuda::GpuMat &keyPts1_, 
                                               const cv::cuda::GpuMat &keyPts2_, 
                                               const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, 
                                               const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, 
                                               std::vector<double> &out_, 
                                               const double &max_,
                                               const double &min_,
                                               const double &ratio_,
                                               cv::cuda::Stream &stream_)
{
  StereoEstimation(keyPts1_, keyPts2_, phiTheta1_, phiTheta2_, ratio_, m_depthResult[0], m_depthResult[1], stream_);

  stream_.waitForCompletion();

  m_depthResult[0].download(m_depthResultCPU[0], stream_);
  m_depthResult[1].download(m_depthResultCPU[1], stream_);

  stream_.waitForCompletion();

  out_.resize(2);

  for(int i = 0; i < 2; i++)
  {
    m_depthVec.clear();
    int validNum_ = 0;

    for(int a = 0; a < m_depthResultCPU[i].size().height; a++)
    {
      double depthValue_ = m_depthResultCPU[i].at<float>(a, 0);
      if(min_ <= depthValue_ && depthValue_ <= max_)
      {
        m_depthVec.push_back(depthValue_);
        validNum_++;
      }
    }
    
    if(validNum_ == 0)
    {
      out_[i] = max_; // デフォルト値
    }

    std::sort(m_depthVec.begin(), m_depthVec.end(), std::greater<double>());

    if (max_ < m_depthVec[0])
    {
      out_[i] = max_; // 最小値がmin_より大きい場合は最小値を返す
    }
    else if (m_depthVec[0] < min_)
    {
      out_[i] = min_; // 最小値がmin_より大きい場合は最小値を返す
    }
    else
    {
      out_[i] = m_depthVec[0];
    }
  }
}

void DepthEstimationTool::MinimizeDistortion(const cv::cuda::GpuMat &keyPts1_, 
                                             const cv::cuda::GpuMat &keyPts2_, 
                                             const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, 
                                             const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, 
                                             const double &ratio_,
                                             std::vector<double> &out_,
                                             cv::cuda::Stream &stream_)
{
  if(keyPts1_.rows != keyPts2_.rows || phiTheta1_[0].rows != phiTheta2_[0].rows || phiTheta1_[1].rows != phiTheta2_[1].rows)
  {
    throw std::runtime_error("Key points and phi-theta matrices must have matching row counts.");

    return;
  }

  if(keyPts1_.rows != m_featureNum || keyPts2_.rows != m_featureNum)
  {
    throw std::runtime_error("Key points and phi-theta matrices must have matching feature numbers.");

    return;
  }

  if(m_depthPhiTheta[0].cols != 1 || m_depthPhiTheta[0].rows != m_featureNum || m_depthPhiTheta[0].type() != CV_32FC3)
  {
    m_depthPhiTheta[0].create(m_featureNum, 1, CV_32FC3);
  }

  if(m_depthPhiTheta[1].cols != 1 || m_depthPhiTheta[1].rows != m_featureNum || m_depthPhiTheta[1].type() != CV_32FC3)
  {
    m_depthPhiTheta[1].create(m_featureNum, 1, CV_32FC3);
  }

  if(m_transRef[0].cols != 1 || m_transRef[0].rows != m_featureNum || m_transRef[0].type() != CV_32F)
  {
    m_transRef[0].create(m_featureNum, 1, CV_32F);
  }

  if(m_transRef[1].cols != 1 || m_transRef[1].rows != m_featureNum || m_transRef[1].type() != CV_32F)
  {
    m_transRef[1].create(m_featureNum, 1, CV_32F);
  }

  if(m_depthMat.cols != 1 || m_depthMat.rows != m_depthNum || m_depthMat.type() != CV_32F)
  {
    cv::Mat depthMatTmp_;
    depthMatTmp_.create(m_depthNum, 1, CV_32F);
    for(int i = 0; i < m_depthNum; i++)
    {
      depthMatTmp_.at<float>(i, 0) = (m_depthMAX/(float)(m_depthNum-1))*i;
    }
    m_depthMat.upload(depthMatTmp_);
  }

  if(m_diffMat[0].cols != m_featureNum || m_diffMat[0].rows != m_depthNum || m_diffMat[0].type() != CV_32F)
  {
    m_diffMat[0].create(m_depthNum, m_featureNum, CV_32F);
  }

  if(m_diffMat[1].cols != m_featureNum || m_diffMat[1].rows != m_depthNum || m_diffMat[1].type() != CV_32F)
  {
    m_diffMat[1].create(m_depthNum, m_featureNum, CV_32F);
  }

  if(m_sumMat[0].cols != 1 || m_sumMat[0].rows != m_depthNum || m_sumMat[0].type() != CV_32F)
  {
    m_sumMat[0].create(m_depthNum, 1, CV_32F);
  }

  if(m_sumMat[1].cols != 1 || m_sumMat[1].rows != m_depthNum || m_sumMat[1].type() != CV_32F)
  {
    m_sumMat[1].create(m_depthNum, 1, CV_32F);
  }

  DepthEstimation::LaunchEstimateDepthPhiTheta(m_instanceID, keyPts1_, keyPts2_, phiTheta1_, phiTheta2_, ratio_, m_depthPhiTheta[0], m_depthPhiTheta[1], stream_);

  stream_.waitForCompletion();

  DepthEstimation::LaunchCalculateTransDegree(m_instanceID, m_depthPhiTheta, ratio_, m_transRef, stream_);

  stream_.waitForCompletion();

  DepthEstimation::LaunchCalculateDegreeDifference(m_instanceID, m_depthPhiTheta, m_transRef, m_depthMat, ratio_, m_diffMat, stream_);

  stream_.waitForCompletion();

  DepthEstimation::LaunchCalculatorAdaptiveDepth(m_instanceID, m_depthPhiTheta[0], m_diffMat[0], m_depthMat, m_sumMat[0], out_[0]);

  DepthEstimation::LaunchCalculatorAdaptiveDepth(m_instanceID, m_depthPhiTheta[1], m_diffMat[1], m_depthMat, m_sumMat[1], out_[1]);
}

void DepthEstimationTool::MinimizeDistortion(const cv::cuda::GpuMat &keyPts1_, 
                                             const cv::cuda::GpuMat &keyPts2_, 
                                             const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, 
                                             const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, 
                                             const double &ratio_,
                                             std::vector<double> &out_,
                                             cv::Mat &outSum_,
                                             cv::cuda::Stream &stream_)
{
  if(keyPts1_.rows != keyPts2_.rows || phiTheta1_[0].rows != phiTheta2_[0].rows || phiTheta1_[1].rows != phiTheta2_[1].rows)
  {
    throw std::runtime_error("Key points and phi-theta matrices must have matching row counts.");

    return;
  }

  if(keyPts1_.rows != m_featureNum || keyPts2_.rows != m_featureNum)
  {
    throw std::runtime_error("Key points and phi-theta matrices must have matching feature numbers.");

    return;
  }

  if(m_depthPhiTheta[0].cols != 1 || m_depthPhiTheta[0].rows != m_featureNum || m_depthPhiTheta[0].type() != CV_32FC3)
  {
    m_depthPhiTheta[0].create(m_featureNum, 1, CV_32FC3);
  }

  if(m_depthPhiTheta[1].cols != 1 || m_depthPhiTheta[1].rows != m_featureNum || m_depthPhiTheta[1].type() != CV_32FC3)
  {
    m_depthPhiTheta[1].create(m_featureNum, 1, CV_32FC3);
  }

  if(m_transRef[0].cols != 1 || m_transRef[0].rows != m_featureNum || m_transRef[0].type() != CV_32F)
  {
    m_transRef[0].create(m_featureNum, 1, CV_32F);
  }

  if(m_transRef[1].cols != 1 || m_transRef[1].rows != m_featureNum || m_transRef[1].type() != CV_32F)
  {
    m_transRef[1].create(m_featureNum, 1, CV_32F);
  }

  if(m_depthMat.cols != 1 || m_depthMat.rows != m_depthNum || m_depthMat.type() != CV_32F)
  {
    cv::Mat depthMatTmp_;
    depthMatTmp_.create(m_depthNum, 1, CV_32F);
    for(int i = 0; i < m_depthNum; i++)
    {
      depthMatTmp_.at<float>(i, 0) = (m_depthMAX/(float)(m_depthNum-1))*i;
    }
    m_depthMat.upload(depthMatTmp_);
  }

  if(m_diffMat[0].cols != m_featureNum || m_diffMat[0].rows != m_depthNum || m_diffMat[0].type() != CV_32F)
  {
    m_diffMat[0].create(m_depthNum, m_featureNum, CV_32F);
  }

  if(m_diffMat[1].cols != m_featureNum || m_diffMat[1].rows != m_depthNum || m_diffMat[1].type() != CV_32F)
  {
    m_diffMat[1].create(m_depthNum, m_featureNum, CV_32F);
  }

  if(m_sumMat[0].cols != 1 || m_sumMat[0].rows != m_depthNum || m_sumMat[0].type() != CV_32F)
  {
    m_sumMat[0].create(m_depthNum, 1, CV_32F);
  }

  if(m_sumMat[1].cols != 1 || m_sumMat[1].rows != m_depthNum || m_sumMat[1].type() != CV_32F)
  {
    m_sumMat[1].create(m_depthNum, 1, CV_32F);
  }

  DepthEstimation::LaunchEstimateDepthPhiTheta(m_instanceID, keyPts1_, keyPts2_, phiTheta1_, phiTheta2_, ratio_, m_depthPhiTheta[0], m_depthPhiTheta[1], stream_);

  stream_.waitForCompletion();

  DepthEstimation::LaunchCalculateTransDegree(m_instanceID, m_depthPhiTheta, ratio_, m_transRef, stream_);

  stream_.waitForCompletion();

  DepthEstimation::LaunchCalculateDegreeDifference(m_instanceID, m_depthPhiTheta, m_transRef, m_depthMat, ratio_, m_diffMat, stream_);

  stream_.waitForCompletion();

  DepthEstimation::LaunchCalculatorAdaptiveDepth(m_instanceID, m_depthPhiTheta[0], m_diffMat[0], m_depthMat, m_sumMat[0], out_[0]);

  DepthEstimation::LaunchCalculatorAdaptiveDepth(m_instanceID, m_depthPhiTheta[1], m_diffMat[1], m_depthMat, m_sumMat[1], out_[1]);

  m_sumMat[0].download(outSum_, stream_);
}

void DepthEstimationTool::StereoEstimationPose(const cv::cuda::GpuMat &keyPts1_, 
                                               const cv::cuda::GpuMat &keyPts2_, 
                                               const std::array<cv::cuda::GpuMat, 2> &phiTheta1_, 
                                               const std::array<cv::cuda::GpuMat, 2> &phiTheta2_, 
                                               const double &ratio_,
                                               std::vector<cv::Point3f> &out_,
                                               cv::cuda::Stream &stream_)
{
  if(keyPts1_.rows != keyPts2_.rows || phiTheta1_[0].rows != phiTheta2_[0].rows || phiTheta1_[1].rows != phiTheta2_[1].rows)
  {
    throw std::runtime_error("Key points and phi-theta matrices must have matching row counts.");

    return;
  }

  if(keyPts1_.rows != m_featureNum || keyPts2_.rows != m_featureNum)
  {
    throw std::runtime_error("Key points must have matching feature numbers.");

    return;
  }

  if(m_poseMat.cols != 1 || m_poseMat.rows != m_featureNum || m_poseMat.type() != CV_32FC3)
  {
    m_poseMat.create(m_featureNum, 1, CV_32FC3);
  }

  DepthEstimation::LaunchEstimatePose(m_instanceID, keyPts1_, keyPts2_, phiTheta1_, phiTheta2_, ratio_, m_poseMat, stream_);

  stream_.waitForCompletion();

  cv::Mat poseMatTmp_;
  m_poseMat.download(poseMatTmp_, stream_);

  stream_.waitForCompletion();
  out_.clear();

  for(int h = 0; h < m_featureNum; h++)
  {
    cv::Point3f pointTmp_;
    pointTmp_.x = poseMatTmp_.at<cv::Vec3f>(h, 0)[0];
    pointTmp_.y = poseMatTmp_.at<cv::Vec3f>(h, 0)[1];
    pointTmp_.z = poseMatTmp_.at<cv::Vec3f>(h, 0)[2];

    if(pointTmp_.z >= 0)
    {
      out_.push_back(pointTmp_);
    }
  }
}