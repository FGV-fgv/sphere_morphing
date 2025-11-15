#include "lightglue_onnx/split4_superpoint_tool.hpp"

Split4SuperPointTool::Split4SuperPointTool(const std::string modelPath_, const cv::Size modelSize_, const int resizeRatio_, const int batchSize_)
{
  if(batchSize_ == 4)
  {
    m_originalSize.width = modelSize_.width*2*resizeRatio_;
    m_originalSize.height = modelSize_.height*2*resizeRatio_;
    m_wholeSize.width = modelSize_.width*2;
    m_wholeSize.height = modelSize_.height*2;
  }
  else
  {
    std::cout << "Batch size must be 4 for Split4SuperPointTool!" << std::endl;
    return;
  }

  Initilaze(modelPath_, modelSize_);

  {
    int paramTmp_[5];
    paramTmp_[0] = m_wholeSize.width;
    paramTmp_[1] = m_wholeSize.height;
    paramTmp_[2] = modelSize_.width*modelSize_.height;
    paramTmp_[3] = m_featureNum;
    paramTmp_[4] = resizeRatio_;

    LightGlue::setParams(paramTmp_);
    Split4SuperPoint::setParams(paramTmp_);
  }

  if(resizeRatio_ == 1)
  {
    m_resizeFlag = false;
    m_resizeRatio = 1;
  }
  else
  {
    m_resizeFlag = true;
    m_resizeRatio = resizeRatio_;
  }
}

Split4SuperPointTool::~Split4SuperPointTool()
{
  m_session.release();
  m_inTensor.release();
  m_inBuffer.release();
  cudaFree(m_keyPtr);
  cudaFree(m_scorePtr);
  cudaFree(m_desPtr);
  m_keyTensor.release();
  m_scoreTensor.release();
  m_desTensor.release();
  m_binding.release();
  cudaStreamDestroy(m_stream[0]);
  cudaStreamDestroy(m_stream[1]);
  cudaStreamDestroy(m_stream[2]);
}

void Split4SuperPointTool::Initilaze(const std::string modelPath_, const cv::Size modelSize_, const int batchSize_)
{
  std::cout << "Split4SuperPointTool Initialize" << std::endl;
  m_modelSize = modelSize_;
  // --- ONNX Runtime Setup ---
  m_env =  std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "SuperPointInference");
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

  Ort::TypeInfo type_info = m_session->GetInputTypeInfo(0);
  auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
  std::vector<int64_t> input_node_dims = tensor_info.GetShape();

  if(m_modelSize.width != input_node_dims[3] || m_modelSize.height != input_node_dims[2])
  {
    std::cerr << "Input image size mismatch!" << std::endl;
    m_session.release();
    return;
  }
  
  // GetModelParams();

  // --- Prepare Input Tensor ---
  std::vector<int64_t> inputDims_ = {batchSize_, 1, static_cast<int64_t>(m_modelSize.height), static_cast<int64_t>(m_modelSize.width)}; // Batch=2, Channel=1, H, W
  size_t inTensorSize_ = m_modelSize.height*m_modelSize.width*batchSize_;

  m_inBuffer.create(inTensorSize_, 1, CV_32FC1);

  float* gpuPtr_ = m_inBuffer.ptr<float>();

  Ort::MemoryInfo memoryInfo_("Cuda", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemType::OrtMemTypeDefault);
  m_inTensor = Ort::Value::CreateTensor<float>(memoryInfo_, gpuPtr_, inTensorSize_, inputDims_.data(), inputDims_.size());

  // === I/O Binding の準備 ===

  // キーポイント出力用
  {
    auto shape_ = m_session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    // std::cout << "Keypoints Shape = " << shape_[0] << ", " << shape_[1] << ", " << shape_[2] << std::endl;

    ONNXTensorElementDataType type_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    size_t bytes_ = shape_[0]*shape_[1]*shape_[2]*sizeof(int64_t);

    cudaMalloc(&m_keyPtr, bytes_);
    m_keyTensor = Ort::Value::CreateTensor(memoryInfo_, m_keyPtr, bytes_, shape_.data(), shape_.size(), type_);

    m_featureNum = shape_[1]*batchSize_;
  }

  // スコア出力用
  {
    auto shape_ = m_session->GetOutputTypeInfo(1).GetTensorTypeAndShapeInfo().GetShape();
    // std::cout << "Scores Shape = " << shape_[0] << ", " << shape_[1] << std::endl;

    ONNXTensorElementDataType type_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    size_t bytes_ = shape_[0]*shape_[1]*sizeof(float);

    cudaMalloc(&m_scorePtr, bytes_);
    m_scoreTensor = Ort::Value::CreateTensor(memoryInfo_, m_scorePtr, bytes_, shape_.data(), shape_.size(), type_);
  }

  // 特徴量出力用
  {
    auto shape_ = m_session->GetOutputTypeInfo(2).GetTensorTypeAndShapeInfo().GetShape();
    // std::cout << "Descriptors Shape = " << shape_[0] << ", " << shape_[1] << ", " << shape_[2] << std::endl;

    ONNXTensorElementDataType type_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    size_t bytes_ = shape_[0]*shape_[1]*shape_[2]*sizeof(float);

    cudaMalloc(&m_desPtr, bytes_);
    m_desTensor = Ort::Value::CreateTensor(memoryInfo_, m_desPtr, bytes_, shape_.data(), shape_.size(), type_);
  }

  // IoBindingオブジェクトを作成
  m_binding = std::make_unique<Ort::IoBinding>(*m_session);

  // 入力をバインド
  m_binding->BindInput("image", m_inTensor);
  m_binding->BindOutput("keypoints", m_keyTensor);
  m_binding->BindOutput("scores", m_scoreTensor);
  m_binding->BindOutput("descriptors", m_desTensor);

  cudaStreamCreate(&m_stream[0]);
  cudaStreamCreate(&m_stream[1]);
  cudaStreamCreate(&m_stream[2]);

  std::cout << "Split4SuperPointTool Initialize Done" << std::endl;
}

void Split4SuperPointTool::OutKeyInitilaze(std::array<cv::cuda::GpuMat, 3> &outKey_)
{
  cv::Mat initkey1_, initKey2_;
  initkey1_ = cv::Mat(m_featureNum+8, 1, CV_16SC2, cv::Scalar(-1, -1));
  initkey1_.at<cv::Vec2s>(m_featureNum,0)[0] = 0;
  initkey1_.at<cv::Vec2s>(m_featureNum,0)[1] = 0;

  initkey1_.at<cv::Vec2s>(m_featureNum+1,0)[0] = m_originalSize.width/2;
  initkey1_.at<cv::Vec2s>(m_featureNum+1,0)[1] = 0;

  initkey1_.at<cv::Vec2s>(m_featureNum+2,0)[0] = m_originalSize.width-1;
  initkey1_.at<cv::Vec2s>(m_featureNum+2,0)[1] = 0;

  initkey1_.at<cv::Vec2s>(m_featureNum+3,0)[0] = 0;
  initkey1_.at<cv::Vec2s>(m_featureNum+3,0)[1] = m_originalSize.height/2;

  initkey1_.at<cv::Vec2s>(m_featureNum+4,0)[0] = m_originalSize.width-1;
  initkey1_.at<cv::Vec2s>(m_featureNum+4,0)[1] = m_originalSize.height/2;

  initkey1_.at<cv::Vec2s>(m_featureNum+5,0)[0] = 0;
  initkey1_.at<cv::Vec2s>(m_featureNum+5,0)[1] = m_originalSize.height-1;

  initkey1_.at<cv::Vec2s>(m_featureNum+6,0)[0] = m_originalSize.width/2;
  initkey1_.at<cv::Vec2s>(m_featureNum+6,0)[1] = m_originalSize.height-1;

  initkey1_.at<cv::Vec2s>(m_featureNum+7,0)[0] = m_originalSize.width-1;
  initkey1_.at<cv::Vec2s>(m_featureNum+7,0)[1] = m_originalSize.height-1;

  outKey_[0].upload(initkey1_.clone());
  outKey_[1].upload(initkey1_.clone());

  initKey2_ = cv::Mat(m_featureNum+8, 1, CV_32FC2, cv::Scalar(-1.0f, -1.0f));

  initKey2_.at<cv::Vec2f>(m_featureNum ,0)[0] = 0.0f;
  initKey2_.at<cv::Vec2f>(m_featureNum ,0)[1] = 0.0f;

  initKey2_.at<cv::Vec2f>(m_featureNum+1,0)[0] = (float)(m_originalSize.width/2.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+1,0)[1] = 0.0f;

  initKey2_.at<cv::Vec2f>(m_featureNum+2,0)[0] = (float)(m_originalSize.width-1.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+2,0)[1] = 0.0f;

  initKey2_.at<cv::Vec2f>(m_featureNum+3,0)[0] = 0.0f;
  initKey2_.at<cv::Vec2f>(m_featureNum+3,0)[1] = (float)(m_originalSize.height/2.0);

  initKey2_.at<cv::Vec2f>(m_featureNum+4,0)[0] = (float)(m_originalSize.width-1.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+4,0)[1] = (float)(m_originalSize.height/2.0);

  initKey2_.at<cv::Vec2f>(m_featureNum+5,0)[0] = 0.0f;
  initKey2_.at<cv::Vec2f>(m_featureNum+5,0)[1] = (float)(m_originalSize.height-1.0);

  initKey2_.at<cv::Vec2f>(m_featureNum+6,0)[0] = (float)(m_originalSize.width/2.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+6,0)[1] = (float)(m_originalSize.height-1.0);

  initKey2_.at<cv::Vec2f>(m_featureNum+7,0)[0] = (float)(m_originalSize.width-1.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+7,0)[1] = (float)(m_originalSize.height-1.0);

  outKey_[2].upload(initKey2_.clone());

  initkey1_.release();
  initKey2_.release();
}

void Split4SuperPointTool::OutKeyInitilaze(std::array<cv::cuda::GpuMat, 4> &outKey_)
{
  cv::Mat initkey1_, initKey2_;
  initkey1_ = cv::Mat(m_featureNum+8, 1, CV_16SC2, cv::Scalar(-1, -1));
  initkey1_.at<cv::Vec2s>(m_featureNum,0)[0] = 0;
  initkey1_.at<cv::Vec2s>(m_featureNum,0)[1] = 0;

  initkey1_.at<cv::Vec2s>(m_featureNum+1,0)[0] = m_originalSize.width/2;
  initkey1_.at<cv::Vec2s>(m_featureNum+1,0)[1] = 0;

  initkey1_.at<cv::Vec2s>(m_featureNum+2,0)[0] = m_originalSize.width-1;
  initkey1_.at<cv::Vec2s>(m_featureNum+2,0)[1] = 0;

  initkey1_.at<cv::Vec2s>(m_featureNum+3,0)[0] = 0;
  initkey1_.at<cv::Vec2s>(m_featureNum+3,0)[1] = m_originalSize.height/2;

  initkey1_.at<cv::Vec2s>(m_featureNum+4,0)[0] = m_originalSize.width-1;
  initkey1_.at<cv::Vec2s>(m_featureNum+4,0)[1] = m_originalSize.height/2;

  initkey1_.at<cv::Vec2s>(m_featureNum+5,0)[0] = 0;
  initkey1_.at<cv::Vec2s>(m_featureNum+5,0)[1] = m_originalSize.height-1;

  initkey1_.at<cv::Vec2s>(m_featureNum+6,0)[0] = m_originalSize.width/2;
  initkey1_.at<cv::Vec2s>(m_featureNum+6,0)[1] = m_originalSize.height-1;

  initkey1_.at<cv::Vec2s>(m_featureNum+7,0)[0] = m_originalSize.width-1;
  initkey1_.at<cv::Vec2s>(m_featureNum+7,0)[1] = m_originalSize.height-1;

  outKey_[0].upload(initkey1_.clone());
  outKey_[1].upload(initkey1_.clone());

  initKey2_ = cv::Mat(m_featureNum+8, 1, CV_32FC2, cv::Scalar(-1.0f, -1.0f));

  initKey2_.at<cv::Vec2f>(m_featureNum ,0)[0] = 0.0f;
  initKey2_.at<cv::Vec2f>(m_featureNum ,0)[1] = 0.0f;

  initKey2_.at<cv::Vec2f>(m_featureNum+1,0)[0] = (float)(m_originalSize.width/2.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+1,0)[1] = 0.0f;

  initKey2_.at<cv::Vec2f>(m_featureNum+2,0)[0] = (float)(m_originalSize.width-1.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+2,0)[1] = 0.0f;

  initKey2_.at<cv::Vec2f>(m_featureNum+3,0)[0] = 0.0f;
  initKey2_.at<cv::Vec2f>(m_featureNum+3,0)[1] = (float)(m_originalSize.height/2.0);

  initKey2_.at<cv::Vec2f>(m_featureNum+4,0)[0] = (float)(m_originalSize.width-1.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+4,0)[1] = (float)(m_originalSize.height/2.0);

  initKey2_.at<cv::Vec2f>(m_featureNum+5,0)[0] = 0.0f;
  initKey2_.at<cv::Vec2f>(m_featureNum+5,0)[1] = (float)(m_originalSize.height-1.0);

  initKey2_.at<cv::Vec2f>(m_featureNum+6,0)[0] = (float)(m_originalSize.width/2.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+6,0)[1] = (float)(m_originalSize.height-1.0);

  initKey2_.at<cv::Vec2f>(m_featureNum+7,0)[0] = (float)(m_originalSize.width-1.0);
  initKey2_.at<cv::Vec2f>(m_featureNum+7,0)[1] = (float)(m_originalSize.height-1.0);

  outKey_[2].upload(initKey2_.clone());
  outKey_[3].upload(initKey2_.clone());

  initkey1_.release();
  initKey2_.release();
}

void Split4SuperPointTool::OutKeyInitilaze(std::array<std::array<cv::cuda::GpuMat, 3>, 2> &outKey_)
{
  OutKeyInitilaze(outKey_[0]);
  OutKeyInitilaze(outKey_[1]);
}

void Split4SuperPointTool::SingleRun(const std::array<cv::cuda::GpuMat, 2> &in_, const double ratio_, std::array<cv::cuda::GpuMat, 3> &outKey_)
{
  if(!m_resizeFlag)
  {
    SingleRunBase(in_, ratio_, outKey_);
  }
  else
  {
    static std::array<cv::cuda::GpuMat, 2> inTmp_;
    cv::cuda::resize(in_[0], inTmp_[0], m_wholeSize, 0, 0, 1, m_cvStream[0]);
    cv::cuda::resize(in_[1], inTmp_[1], m_wholeSize, 0, 0, 1, m_cvStream[1]);

    m_cvStream[0].waitForCompletion();
    m_cvStream[1].waitForCompletion();

    SingleRunBase(inTmp_, ratio_, outKey_);
  }
}

void Split4SuperPointTool::SingleRunBase(const std::array<cv::cuda::GpuMat, 2> &in_, const double ratio_, std::array<cv::cuda::GpuMat, 3> &outKey_)
{
  static bool initializedFlag_ = false;
  static std::array<cv::cuda::GpuMat, 2> descriptors_, matches_, keyPts_;
  static cv::Ptr<cv::cuda::DescriptorMatcher> cvMatcher_ = cv::cuda::DescriptorMatcher::createBFMatcher(cv::NORM_L2);
  static std::array<std::vector<cv::DMatch>, 2> matchesCPU_;
  static cv::cuda::GpuMat goodMatchesMat_;
  static std::array<short, 2> matchTmp_;

  if(in_[0].size() != m_wholeSize || in_[1].size() != m_wholeSize)
  {
    std::cerr << "Input image size mismatch!" << std::endl;
    std::cout << "Input size: " << in_[0].size() << ", " << in_[1].size() << std::endl;
    std::cout << "Expected size: " << m_wholeSize << std::endl;
    return;
  }

  if(!initializedFlag_)
  {
    // 初期化
    OutKeyInitilaze(outKey_);
    descriptors_[0].create(cv::Size(256, m_featureNum), CV_32F);
    descriptors_[1].create(cv::Size(256, m_featureNum), CV_32F);
    keyPts_[0].create(cv::Size(1, m_featureNum), CV_16SC2);
    keyPts_[1].create(cv::Size(1, m_featureNum), CV_16SC2);
    initializedFlag_ = true;
  }
  else
  {
    // 再初期化
    LightGlue::LaunchOutKeyReinitilaze(outKey_[0]);
    LightGlue::LaunchOutKeyReinitilaze(outKey_[1]);
    LightGlue::LaunchOutKeyReinitilaze(outKey_[2]);
  }

  try
  {
    {
      // Preprocess images
      Split4SuperPoint::LaunchPreSplit4SuperPoint(in_[0], m_inBuffer);
      // 特徴点検出
      m_session->Run(Ort::RunOptions{nullptr}, *m_binding);
      std::vector<Ort::Value> outputs_ = m_binding->GetOutputValues();

      // GPU上のメモリポインタを直接取得
      const int64_t* keyPtr_ = outputs_[0].GetTensorMutableData<int64_t>();
      const float* desPtr_ = outputs_[2].GetTensorMutableData<float>();

      // 特徴量とキーポイントの抽出
      Split4SuperPoint::LaunchExtractDescriptorsFromSplitTensor(desPtr_, descriptors_[0]);
      Split4SuperPoint::LaunchExtractKeyPtsFromSplit4Tensor(keyPtr_, keyPts_[0]);
    }

    {
      // Preprocess images
      Split4SuperPoint::LaunchPreSplit4SuperPoint(in_[1], m_inBuffer);
      // 特徴点検出
      m_session->Run(Ort::RunOptions{nullptr}, *m_binding);
      std::vector<Ort::Value> outputs_ = m_binding->GetOutputValues();

      // GPU上のメモリポインタを直接取得
      const int64_t* keyPtr_ = outputs_[0].GetTensorMutableData<int64_t>();
      const float* desPtr_ = outputs_[2].GetTensorMutableData<float>();

      // 特徴量とキーポイントの抽出
      Split4SuperPoint::LaunchExtractDescriptorsFromSplitTensor(desPtr_, descriptors_[1]);
      Split4SuperPoint::LaunchExtractKeyPtsFromSplit4Tensor(keyPtr_, keyPts_[1]);
    }

    cvMatcher_->matchAsync(descriptors_[0], descriptors_[1], matches_[0], cv::cuda::GpuMat(), m_cvStream[0]);
    cvMatcher_->matchAsync(descriptors_[1], descriptors_[0], matches_[1], cv::cuda::GpuMat(), m_cvStream[1]);
    m_cvStream[0].waitForCompletion();
    m_cvStream[1].waitForCompletion();
    cvMatcher_->matchConvert(matches_[0], matchesCPU_[0]);
    cvMatcher_->matchConvert(matches_[1], matchesCPU_[1]);

    {
      std::vector<std::array<short, 2>> goodMatches_;
      for (size_t i = 0; i < matchesCPU_[0].size(); i++)
      {
        int queryIdx_ = matchesCPU_[0][i].queryIdx;
        int trainIdx_ = matchesCPU_[0][i].trainIdx;
        
        if (matchesCPU_[1][trainIdx_].trainIdx == queryIdx_ && matchesCPU_[1][trainIdx_].distance < 0.8 && matchesCPU_[0][i].distance < 0.8)
        {
          matchTmp_[0] = queryIdx_;
          matchTmp_[1] = trainIdx_;
          goodMatches_.push_back(matchTmp_);
        }
      }
      cv::Mat cpuMatTmp_(static_cast<int>(goodMatches_.size()), 1, CV_16SC2, const_cast<void*>(reinterpret_cast<const void*>(goodMatches_.data())));
      goodMatchesMat_.upload(cpuMatTmp_);
    }

    // キーポイントとマッチングを抽出
    Split4SuperPoint::LaunchExtractGoodKey(keyPts_[0], keyPts_[1], goodMatchesMat_, outKey_[0], outKey_[1]);
  }
  catch(const Ort::Exception& e)
  {
    return;
  }

  // 中間座標算出
  LightGlue::LaunchCalcurateTargetPoint(outKey_[0], outKey_[1], ratio_, outKey_[2]);
}