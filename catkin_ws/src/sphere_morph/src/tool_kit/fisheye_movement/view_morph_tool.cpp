#include "sphere_morph/fisheye_movement/view_morph_tool.hpp"

ViewMorphTool::ViewMorphTool(const cv::Size imgSize_, const int featureNum_, const cv::Rect &validRect_, const int &gridSize_)
{
  m_rect = cv::Rect(0, 0, imgSize_.width, imgSize_.height);
  m_subdiv = cv::Subdiv2D(m_rect);
  m_imgSize = imgSize_;
  m_featureNum = featureNum_;
  m_instanceID = ViewMorph::GetInstanceID();

  std::cout << "ViewMorphTool initialized with parameters:" << std::endl;
  std::cout << "  Instance ID: " << m_instanceID << std::endl;
  std::cout << "  Image Size: " << m_imgSize << std::endl;
  std::cout << "  Feature Num: " << m_featureNum << std::endl;

  ViewMorph::SetImgSize(m_instanceID, m_imgSize);
  ViewMorph::SetGridSize(m_instanceID, gridSize_);
  ViewMorph::SetKeyNum(m_instanceID, m_featureNum);

  if(gridSize_ > 0)
  {
    m_validMat.create(m_imgSize, CV_8U);
    m_filterFlag = true;
  }
  else
  {
    m_filterFlag = false;
  }

  if(validRect_ == cv::Rect())
  {
    m_validRectFlag = false;
    ViewMorph::SetValidRange(m_instanceID, m_rect.tl(), m_rect.br());
  }
  else
  {
    m_validRectFlag = true;
    m_validRect = validRect_;
    ViewMorph::SetValidRange(m_instanceID, m_validRect.tl(), m_validRect.br());
  }

  KeyPointsInitialize(m_keyPoints[0]);
  KeyPointsInitialize(m_keyPoints[1]);
}

ViewMorphTool::~ViewMorphTool()
{

}

void ViewMorphTool::KeyPointsInitialize(cv::cuda::GpuMat &outKey_)
{
  cv::Mat initkey_;

  initkey_ = cv::Mat(m_featureNum+8, 1, CV_16SC2, cv::Scalar(-1, -1));
  initkey_.at<cv::Vec2s>(m_featureNum,0)[0] = 0;
  initkey_.at<cv::Vec2s>(m_featureNum,0)[1] = 0;

  initkey_.at<cv::Vec2s>(m_featureNum+1,0)[0] = m_imgSize.width/2;
  initkey_.at<cv::Vec2s>(m_featureNum+1,0)[1] = 0;

  initkey_.at<cv::Vec2s>(m_featureNum+2,0)[0] = m_imgSize.width-1;
  initkey_.at<cv::Vec2s>(m_featureNum+2,0)[1] = 0;

  initkey_.at<cv::Vec2s>(m_featureNum+3,0)[0] = 0;
  initkey_.at<cv::Vec2s>(m_featureNum+3,0)[1] = m_imgSize.height/2;

  initkey_.at<cv::Vec2s>(m_featureNum+4,0)[0] = m_imgSize.width-1;
  initkey_.at<cv::Vec2s>(m_featureNum+4,0)[1] = m_imgSize.height/2;

  initkey_.at<cv::Vec2s>(m_featureNum+5,0)[0] = 0;
  initkey_.at<cv::Vec2s>(m_featureNum+5,0)[1] = m_imgSize.height-1;

  initkey_.at<cv::Vec2s>(m_featureNum+6,0)[0] = m_imgSize.width/2;
  initkey_.at<cv::Vec2s>(m_featureNum+6,0)[1] = m_imgSize.height-1;

  initkey_.at<cv::Vec2s>(m_featureNum+7,0)[0] = m_imgSize.width-1;
  initkey_.at<cv::Vec2s>(m_featureNum+7,0)[1] = m_imgSize.height-1;

  outKey_.upload(initkey_.clone());
}

bool ViewMorphTool::GetTransMatSingle(const std::array<cv::cuda::GpuMat, 2> &keyPoints_, const float &ratio_, std::array<std::array<cv::cuda::GpuMat, 2>, 2> &transMat_, cv::cuda::Stream &stream_)
{
  if(transMat_[0][0].cols != m_imgSize.width || transMat_[0][0].rows != m_imgSize.height)
  {
    transMat_[0][0].create(m_imgSize, CV_32F);
  }
  if(transMat_[0][1].cols != m_imgSize.width || transMat_[0][1].rows != m_imgSize.height)
  {
    transMat_[0][1].create(m_imgSize, CV_32F);
  }
  if(transMat_[1][0].cols != m_imgSize.width || transMat_[1][0].rows != m_imgSize.height)
  {
    transMat_[1][0].create(m_imgSize, CV_32F);
  }
  if(transMat_[1][1].cols != m_imgSize.width || transMat_[1][1].rows != m_imgSize.height)
  {
    transMat_[1][1].create(m_imgSize, CV_32F);
  }
  if(m_midPts.cols != m_keyPoints[0].cols || m_midPts.rows != m_keyPoints[0].rows)
  {
    m_midPts.create(m_keyPoints[0].size(), CV_32FC2);
  }

  keyPoints_[0].copyTo(m_keyPoints[0](cv::Rect(0, 0, 1, m_featureNum)), stream_);
  keyPoints_[1].copyTo(m_keyPoints[1](cv::Rect(0, 0, 1, m_featureNum)), stream_);

  stream_.waitForCompletion();

  ViewMorph::LaunchRangeFilterKeyPts(m_instanceID, m_keyPoints[0], m_keyPoints[1], stream_);

  stream_.waitForCompletion();

  KeyPointADDtoSubdiv(m_keyPoints[0], stream_);

  stream_.waitForCompletion();

  GetTriangleList(m_keyPoints[0], m_triListGPU, stream_);

  stream_.waitForCompletion();

  if(m_triListSize <= 0)
  {
    std::cerr << "No triangles found in the key points!" << std::endl;
    
    return false;
  }
  cv::cuda::addWeighted(m_keyPoints[0], 1.0-ratio_, m_keyPoints[1], ratio_, 0, m_midPts, CV_32FC2, stream_);

  stream_.waitForCompletion();

  GetTriangleInfo(m_midPts, m_triListGPU, m_triInfo, stream_);

  stream_.waitForCompletion();

  GetAffineMat(m_keyPoints, m_midPts, m_triListGPU, m_affineMat, stream_);

  ViewMorph::LaunchComputeTransMatXY(m_instanceID, m_triInfo, m_affineMat, transMat_, stream_);

  return true;
}

void ViewMorphTool::GetTriangleList(const cv::cuda::GpuMat &keyPoints_, 
                                          cv::cuda::GpuMat &outList_, 
                                          cv::cuda::Stream &stream_)
{
  // 三角形リストを取得
  m_subdiv.getTriangleList(m_triListCPU);
  m_triListSize = m_triListCPU.size();

  // 1. ピンメモリの確保（直接CV_16SC2型で確保）
  if(m_pinnedTriangleBuffer.rows != m_triListSize || m_pinnedTriangleBuffer.cols != 3 || m_pinnedTriangleBuffer.type() != CV_16SC2)
  {
    m_pinnedTriangleBuffer = cv::cuda::HostMem(m_triListSize, 3, CV_16SC2, cv::cuda::HostMem::PAGE_LOCKED);
  }
  
  // 2. ピンメモリ上のMatヘッダを取得
  cv::Mat pinnedMat = m_pinnedTriangleBuffer.createMatHeader();
  
  // 3. データを直接short型として整形
  #pragma omp parallel for
  for (int i = 0; i < m_triListSize; i++)
  {
    const cv::Vec6f& tri = m_triListCPU[i];
    cv::Vec2s* row = pinnedMat.ptr<cv::Vec2s>(i);
    
    // float から short への変換を含む
    row[0] = cv::Vec2s(static_cast<short>(tri[0]), static_cast<short>(tri[1]));
    row[1] = cv::Vec2s(static_cast<short>(tri[2]), static_cast<short>(tri[3]));
    row[2] = cv::Vec2s(static_cast<short>(tri[4]), static_cast<short>(tri[5]));
  }
  
  // 4. GPUバッファの確保
  if (m_triangleListGpu.rows != m_triListSize || m_triangleListGpu.cols != 3 ||m_triangleListGpu.type() != CV_16SC2) 
  {
    m_triangleListGpu.create(m_triListSize, 3, CV_16SC2);
  }
  
  // 5. 一度にGPUへ転送（型変換不要）
  m_triangleListGpu.upload(pinnedMat, stream_);
  
  // 6. 後続の処理
  outList_.create(m_triListSize, 3, CV_16S);

  stream_.waitForCompletion();
  
  ViewMorph::LaunchConvertTriList(m_instanceID, m_triangleListGpu, m_triListSize, keyPoints_.size().height, keyPoints_, outList_, stream_);
}

void ViewMorphTool::KeyPointADDtoSubdiv(const cv::cuda::GpuMat &keyPoints_, cv::cuda::Stream &stream_)
{
  cv::Point2f pointPix_;
  
  if(m_filterFlag)
  {
    if(m_filteredKeyPts.cols != keyPoints_.cols || m_filteredKeyPts.rows != keyPoints_.rows)
    {
      m_filteredKeyPts.create(keyPoints_.size(), CV_16SC2);
    }
    ViewMorph::LaunchDensityFilterKeyPts(m_instanceID, keyPoints_, m_validMat, m_filteredKeyPts, stream_);
    m_filteredKeyPts.download(m_ketPysCPU, stream_);
  }
  else
  {
    keyPoints_.download(m_ketPysCPU, stream_);
  }

  stream_.waitForCompletion();

  m_subdiv.initDelaunay(m_rect);

  for(int a = 0; a < m_ketPysCPU.size().height; a++)
  {
    cv::Vec2s *keyPtr_ = m_ketPysCPU.ptr<cv::Vec2s>(a);
    
    pointPix_.x = keyPtr_[0][0];
    pointPix_.y = keyPtr_[0][1];

    if(pointPix_.x != -1 && pointPix_.y != -1 && pointPix_.x >= 0 && pointPix_.x < m_rect.width && pointPix_.y >= 0 && pointPix_.y < m_rect.height)
    {
      m_subdiv.insert(pointPix_);
    }
  }
}

void ViewMorphTool::GetTriangleInfo(const cv::cuda::GpuMat &keyPoints_, 
  const cv::cuda::GpuMat &triList_, cv::cuda::GpuMat &outInfo_, cv::cuda::Stream &stream_)
{
  outInfo_.create(m_triListSize, 12, CV_32F);
  // outInfo_[0] 最小x座標
  // outInfo_[1] 最小y座標
  // outInfo_[2] 最大x座標
  // outInfo_[3] 最大y座標
  // outInfo_[4] 係数sign
  // outInfo_[5] 係数area*sign*2
  // outInfo_[6] 係数s1
  // outInfo_[7] 係数s2
  // outInfo_[8] 係数s3
  // outInfo_[9] 係数t1
  // outInfo_[10] 係数t2
  // outInfo_[11] 係数t3

  ViewMorph::LaunchTriangleInfo(m_instanceID, triList_, keyPoints_, outInfo_, stream_);
}

void ViewMorphTool::GetAffineMat(const std::array<cv::cuda::GpuMat, 2> &keyPoints_, const cv::cuda::GpuMat &midPts_,
  const cv::cuda::GpuMat &triList_, std::array<cv::cuda::GpuMat, 2> &outAffineMat_, cv::cuda::Stream &stream_)
{
  outAffineMat_[0].create(m_triListSize, 6, CV_32F);
  outAffineMat_[1].create(m_triListSize, 6, CV_32F);

  ViewMorph::LaunchComputeDoubleAffine(m_instanceID, triList_, keyPoints_, midPts_, outAffineMat_, stream_);
}