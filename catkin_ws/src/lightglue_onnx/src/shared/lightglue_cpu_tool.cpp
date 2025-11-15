#include "lightglue_onnx/lightglue_cpu_tool.hpp"


LightGlueCPUTool::LightGlueCPUTool(const std::string modelPath_, const cv::Size imgSize_)
{
  m_imgSize = imgSize_;
  
  // --- ONNX Runtime Setup ---
  m_env =  std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "LightGlueInference");
  Ort::SessionOptions sessionOptions_;
  sessionOptions_.SetIntraOpNumThreads(1);

  OrtTensorRTProviderOptions trtOptions_{};
  trtOptions_.trt_fp16_enable = 1; // Enable FP16
  trtOptions_.trt_engine_cache_enable = 1;
  trtOptions_.trt_engine_cache_path = "/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/.trtcache_engines_cpp";

  try
  {
    sessionOptions_.AppendExecutionProvider_TensorRT(trtOptions_);
    OrtCUDAProviderOptions cudaOptions_{};
    // Configure CUDA options if necessary (e.g., device_id)
    // cuda_options.device_id = 0; // Ensure consistency if setting device_id in both
    sessionOptions_.AppendExecutionProvider_CUDA(cudaOptions_);
    std::cout << "Using TensorRT (V1 options, FP16) and CUDA execution providers." << std::endl;
  }
  catch (const Ort::Exception& e)
  {
    std::cerr << "Error setting up TensorRT/CUDA providers: " << e.what() << std::endl;
    std::cerr << "Falling back to CPU provider." << std::endl;
    return;
  }

  m_session = std::make_unique<Ort::Session>(*m_env, modelPath_.c_str(), sessionOptions_);
  Ort::AllocatorWithDefaultOptions allocator_;

  m_featureNum = m_session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape()[1];
  
  // --- Prepare Input Tensor ---
  std::vector<int64_t> inputDims_ = {2, 1, static_cast<int64_t>(m_imgSize.height), static_cast<int64_t>(m_imgSize.width)}; // Batch=2, Channel=1, H, W
  size_t inTensorSize_ = m_imgSize.height*m_imgSize.width*2;

  m_inputBuffer.resize(inTensorSize_);

  Ort::MemoryInfo memoryInfo_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  m_inTensor = Ort::Value::CreateTensor<float>(memoryInfo_, m_inputBuffer.data(), inTensorSize_, inputDims_.data(), inputDims_.size());

  m_bufferSize = m_imgSize.height*m_imgSize.width;
}

LightGlueCPUTool::~LightGlueCPUTool()
{
  m_session.release();
  m_inTensor.release();
}

void LightGlueCPUTool::PreprocessSuperPoint(const cv::Mat &in_, std::vector<float> &out_)
{
  if(out_.size() != m_bufferSize)
  {
    std::cerr << "Output buffer size mismatch!" << std::endl;
    return;
  }
  
  // OpenMPで並列処理
  #pragma omp parallel for
  for (int r = 0; r < m_imgSize.height; ++r)
  {
    const uchar* inRow_ = in_.ptr<uchar>(r);
    for (int c = 0; c < m_imgSize.width; ++c)
    {
      const uchar blue = inRow_[3*c];
      const uchar green = inRow_[3*c+1];
      const uchar red = inRow_[3*c+2];
      
      // 直接出力バッファに書き込む
      out_[r * m_imgSize.width + c] = (0.299f * red + 0.587f * green + 0.114f * blue) / 255.0f;
    }
  }
}

void LightGlueCPUTool::OutKeyInitilaze(std::array<cv::Mat, 3> &outKey_)
{
  cv::Mat initkey1_, initKey2_;
  initkey1_ = cv::Mat(m_featureNum+8, 1, CV_16SC2, cv::Scalar(-1, -1));
  initkey1_.at<cv::Vec2s>(m_featureNum,0)[0] = 0;
  initkey1_.at<cv::Vec2s>(m_featureNum,0)[1] = 0;

  initkey1_.at<cv::Vec2s>(m_featureNum+1,0)[0] = m_imgSize.width/2;
  initkey1_.at<cv::Vec2s>(m_featureNum+1,0)[1] = 0;

  initkey1_.at<cv::Vec2s>(m_featureNum+2,0)[0] = m_imgSize.width-1;
  initkey1_.at<cv::Vec2s>(m_featureNum+2,0)[1] = 0;

  initkey1_.at<cv::Vec2s>(m_featureNum+3,0)[0] = 0;
  initkey1_.at<cv::Vec2s>(m_featureNum+3,0)[1] = m_imgSize.height/2;

  initkey1_.at<cv::Vec2s>(m_featureNum+4,0)[0] = m_imgSize.width-1;
  initkey1_.at<cv::Vec2s>(m_featureNum+4,0)[1] = m_imgSize.height/2;

  initkey1_.at<cv::Vec2s>(m_featureNum+5,0)[0] = 0;
  initkey1_.at<cv::Vec2s>(m_featureNum+5,0)[1] = m_imgSize.height-1;

  initkey1_.at<cv::Vec2s>(m_featureNum+6,0)[0] = m_imgSize.width/2;
  initkey1_.at<cv::Vec2s>(m_featureNum+6,0)[1] = m_imgSize.height-1;

  initkey1_.at<cv::Vec2s>(m_featureNum+7,0)[0] = m_imgSize.width-1;
  initkey1_.at<cv::Vec2s>(m_featureNum+7,0)[1] = m_imgSize.height-1;

  outKey_[0] = initkey1_.clone();
  outKey_[1] = initkey1_.clone();

  initKey2_ = cv::Mat(m_featureNum+8, 1, CV_32FC2, cv::Scalar(-1.0f, -1.0f));

  initKey2_.at<cv::Vec2f>(m_featureNum ,0)[0] = 0.0f;
  initKey2_.at<cv::Vec2f>(m_featureNum ,0)[1] = 0.0f;

  initKey2_.at<cv::Vec2f>(m_featureNum+1,0)[0] = (float)(m_imgSize.width/2.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+1,0)[1] = 0.0f;

  initKey2_.at<cv::Vec2f>(m_featureNum+2,0)[0] = (float)(m_imgSize.width-1.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+2,0)[1] = 0.0f;

  initKey2_.at<cv::Vec2f>(m_featureNum+3,0)[0] = 0.0f;
  initKey2_.at<cv::Vec2f>(m_featureNum+3,0)[1] = (float)(m_imgSize.height/2.0);

  initKey2_.at<cv::Vec2f>(m_featureNum+4,0)[0] = (float)(m_imgSize.width-1.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+4,0)[1] = (float)(m_imgSize.height/2.0);

  initKey2_.at<cv::Vec2f>(m_featureNum+5,0)[0] = 0.0f;
  initKey2_.at<cv::Vec2f>(m_featureNum+5,0)[1] = (float)(m_imgSize.height-1.0);

  initKey2_.at<cv::Vec2f>(m_featureNum+6,0)[0] = (float)(m_imgSize.width/2.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+6,0)[1] = (float)(m_imgSize.height-1.0);

  initKey2_.at<cv::Vec2f>(m_featureNum+7,0)[0] = (float)(m_imgSize.width-1.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+7,0)[1] = (float)(m_imgSize.height-1.0);

  outKey_[2] = initKey2_.clone();
}

void LightGlueCPUTool::OutKeyReinitilaze(std::array<cv::Mat, 3> &outKey_)
{
  // OpenMPで並列処理
  #pragma omp parallel for
  for (int a = 0; a < m_featureNum; ++a)
  {
    cv::Vec2s* outKeyTmp1_ = outKey_[0].ptr<cv::Vec2s>(a);
    cv::Vec2s* outKeyTmp2_ = outKey_[1].ptr<cv::Vec2s>(a);
    cv::Vec2f* outKeyTmp3_ = outKey_[2].ptr<cv::Vec2f>(a);

    outKeyTmp1_[0] = 0;
    outKeyTmp1_[1] = 0;

    outKeyTmp2_[0] = 0;
    outKeyTmp2_[1] = 0;

    outKeyTmp3_[0] = 0.0f;
    outKeyTmp3_[1] = 0.0f;
  }
}

void LightGlueCPUTool::ExtractFromTensors(const std::vector<Ort::Value> &in_, std::array<std::vector<cv::KeyPoint>, 2> &key_, std::vector<cv::DMatch> &matches_)
{
  static cv::Point2f keyTmp1_, keyTmp2_;
  static int64_t idxTmp1_, idxTmp2_;
  // テンソルを取得
  const Ort::Value& keyTensor_ = in_[0];
  const Ort::Value& matchTensor_ = in_[1];
  const int64_t* keyData_ = keyTensor_.GetTensorData<int64_t>();
  const int64_t* matchData_ = matchTensor_.GetTensorData<int64_t>();

  // キーポイント数とマッチング数を取得
  size_t keyNum_ = static_cast<size_t>(keyTensor_.GetTensorTypeAndShapeInfo().GetShape()[1]);
  size_t matchNum_ = static_cast<size_t>(matchTensor_.GetTensorTypeAndShapeInfo().GetShape()[0]);

  key_[0].resize(keyNum_);
  key_[1].resize(keyNum_);

  for (size_t i = 0; i < keyNum_; ++i)
  {
    // 画像0のキーポイント
    keyTmp1_.x = static_cast<float>(keyData_[i * 2]);
    keyTmp1_.y = static_cast<float>(keyData_[i * 2 + 1]);
    key_[0][i] = cv::KeyPoint(keyTmp1_, 1.0f);
    
    // 画像1のキーポイント
    keyTmp2_.x = static_cast<float>(keyData_[(keyNum_ + i) * 2]);
    keyTmp2_.y = static_cast<float>(keyData_[(keyNum_ + i) * 2 + 1]);
    key_[1][i] = cv::KeyPoint(keyTmp2_, 1.0f);
  }

  matches_.resize(matchNum_);

  for (size_t i = 0; i < matchNum_; ++i)
  {
    idxTmp1_ = matchData_[i * 3 + 1]; // keypoints[0]用のインデックス
    idxTmp2_ = matchData_[i * 3 + 2]; // keypoints[1]用のインデックス
    
    // インデックスの有効性チェック
    if(idxTmp1_ >= 0 && idxTmp2_ >= 0 && idxTmp1_ < keyNum_ && idxTmp2_ < keyNum_)
    {
      // OpenCVのDMatchはqueryIdx, trainIdx, distanceの順
      matches_[i] = cv::DMatch(static_cast<int>(idxTmp1_), static_cast<int>(idxTmp2_), 0.0f);
    }
    else
    {
      matches_[i] = cv::DMatch(0, 0, -1.0f);
    }
  }
}

void LightGlueCPUTool::Run(const std::array<cv::Mat, 2> &in_, const double ratio_, std::array<cv::Mat, 3> &outKey_)
{
  static const char* inNodeNames_[] = {"images"};
  static const char* outNodeNames_[] = {"keypoints", "matches", "mscores"};
  static std::vector<float> inBuffer1_(m_bufferSize), inBuffer2_(m_bufferSize);
  static std::array<std::vector<cv::KeyPoint>, 2> keyPoints_;
  static std::vector<cv::DMatch> matches_;
  static bool initializedFlag_ = false;

  if(in_[0].size() != m_imgSize || in_[1].size() != m_imgSize)
  {
    std::cerr << "Input image size mismatch!" << std::endl;
    return;
  }

  if(!initializedFlag_)
  {
    // 初期化
    OutKeyInitilaze(outKey_);
    initializedFlag_ = true;
  }
  else
  {
    // 再初期化
    OutKeyReinitilaze(outKey_);
  }

  // Preprocess images
  PreprocessSuperPoint(in_[0], inBuffer1_);
  PreprocessSuperPoint(in_[1], inBuffer2_);

  // バッファにデータをコピー
  std::copy(inBuffer1_.begin(), inBuffer1_.end(), m_inputBuffer.begin());
  std::copy(inBuffer2_.begin(), inBuffer2_.end(), m_inputBuffer.begin() + m_bufferSize);

  try
  {
    // 特徴点検出・マッチング実行
    std::vector<Ort::Value> outTensors_ = m_session->Run(Ort::RunOptions{nullptr}, inNodeNames_, &m_inTensor, 1, outNodeNames_, 3);

    // キーポイントとマッチングを抽出
    ExtractFromTensors(outTensors_, keyPoints_, matches_);
  }
  catch(const Ort::Exception& e)
  {
    return;
  }

  // 抽出結果を整形
  #pragma omp parallel for
  for(int a = 0; a < matches_.size(); a++)
  {
    cv::Vec2s* keyTmp1_ = outKey_[0].ptr<cv::Vec2s>(a);
    cv::Vec2s* keyTmp2_ = outKey_[1].ptr<cv::Vec2s>(a);

    (*keyTmp1_)[0] = static_cast<short>(keyPoints_[0][matches_[a].queryIdx].pt.x);
    (*keyTmp1_)[1] = static_cast<short>(keyPoints_[0][matches_[a].queryIdx].pt.y);
    (*keyTmp2_)[0] = static_cast<short>(keyPoints_[1][matches_[a].trainIdx].pt.x);
    (*keyTmp2_)[1] = static_cast<short>(keyPoints_[1][matches_[a].trainIdx].pt.y);
  }

  // 中間座標を算出
  #pragma omp parallel for
  for(int a = 0; a < matches_.size(); a++)
  {
    cv::Vec2s* keyTmp1_ = outKey_[0].ptr<cv::Vec2s>(a);
    cv::Vec2s* keyTmp2_ = outKey_[1].ptr<cv::Vec2s>(a);
    cv::Vec2f* keyTmp3_ = outKey_[2].ptr<cv::Vec2f>(a);

    keyTmp3_[0] = keyTmp1_[0]*ratio_+keyTmp2_[0]*(1.0-ratio_);
    keyTmp3_[1] = keyTmp1_[1]*ratio_+keyTmp2_[1]*(1.0-ratio_);
  }
}

void LightGlueCPUTool::Run(const std::array<cv::cuda::GpuMat, 2> &in_, const double ratio_, std::array<cv::cuda::GpuMat, 3> &outKey_)
{
  static std::array<cv::Mat, 2> inMatCPU_;
  static std::array<cv::Mat, 3> outMatCPU_;

  in_[0].download(inMatCPU_[0]);
  in_[1].download(inMatCPU_[1]);

  Run(inMatCPU_, ratio_, outMatCPU_);

  outKey_[0].upload(outMatCPU_[0]);
  outKey_[1].upload(outMatCPU_[1]);
  outKey_[2].upload(outMatCPU_[2]);
}