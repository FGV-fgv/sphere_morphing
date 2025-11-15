#include "lightglue_onnx/simple_superpoint_tool.hpp"

SimpleSuperPointTool::SimpleSuperPointTool(const std::string modelPath_, const cv::Size inSize_, double distance_, const double score_)
{
  float resizeRatio_;
  m_instanceID = SimpleSuperPoint::GetInstanceID();
  m_distance = distance_;

  // CUDA Streamを作成
  cudaStreamCreate(&m_cudaStream);
  m_runOptions.AddConfigEntry("gpu_external_stream", std::to_string(reinterpret_cast<uintptr_t>(m_cudaStream)).c_str());

  Initialize(modelPath_);

  if(inSize_.width == m_modelSize.width && inSize_.height == m_modelSize.height)
  {
    resizeRatio_ = 1;
    m_resizeFlag = false;
  }
  else if(inSize_.width/m_modelSize.width == inSize_.height/m_modelSize.height)
  {
    m_resizeFlag = true;
    resizeRatio_ = inSize_.width/(double)m_modelSize.width;
  }
  else
  {
    std::cout << "Not Match Aspect Ratio" << std::endl;
    return;
  }

  m_validMap.create(inSize_, CV_8UC1);
  m_inSize = inSize_;

  m_cvMatcher[0][0] = cv::cuda::DescriptorMatcher::createBFMatcher(cv::NORM_L2);
  m_cvMatcher[0][1] = cv::cuda::DescriptorMatcher::createBFMatcher(cv::NORM_L2);
  m_cvMatcher[1][0] = cv::cuda::DescriptorMatcher::createBFMatcher(cv::NORM_L2);
  m_cvMatcher[1][1] = cv::cuda::DescriptorMatcher::createBFMatcher(cv::NORM_L2);

  SimpleSuperPoint::SetParams(m_instanceID, m_modelSize, m_batchSize, resizeRatio_, m_featureNum, score_);

  std::cout << "SimpleSuperPointTool initialized with parameters:" << std::endl;
  std::cout << "Input Size: " << m_inSize << std::endl;
  std::cout << "Model Size: " << m_modelSize << std::endl;
  std::cout << "Resize Ratio: " << resizeRatio_ << std::endl;
  std::cout << "Feature Num: " << m_featureNum << std::endl;
  std::cout << "Instance ID: " << m_instanceID << std::endl;
}

SimpleSuperPointTool::~SimpleSuperPointTool()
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
}

void SimpleSuperPointTool::Initialize(const std::string modelPath_)
{
  // --- ONNX Runtime Setup ---
  m_env =  std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "SuperPointInference");
  Ort::SessionOptions sessionOptions_;
  sessionOptions_.SetIntraOpNumThreads(1);

  OrtTensorRTProviderOptions trtOptions_{};
  trtOptions_.trt_fp16_enable = 1; // Enable FP16
  // trtOptions_.trt_engine_cache_enable = 0;
  trtOptions_.trt_engine_cache_enable = 1;
  trtOptions_.trt_engine_cache_path = "/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/.trtcache_engines_cpp";

  try
  {
    sessionOptions_.AppendExecutionProvider_TensorRT(trtOptions_);
    OrtCUDAProviderOptions cudaOptions_{};
    cudaOptions_.has_user_compute_stream = 1;
    cudaOptions_.user_compute_stream = m_cudaStream;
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

  m_modelSize.width = input_node_dims[3];
  m_modelSize.height = input_node_dims[2];

  m_batchSize = input_node_dims[0];

  // --- Prepare Input Tensor ---
  std::vector<int64_t> inputDims_ = {m_batchSize, 1, static_cast<int64_t>(m_modelSize.height), static_cast<int64_t>(m_modelSize.width)};
  size_t inTensorSize_ = m_modelSize.height*m_modelSize.width*m_batchSize;

  m_inBuffer.create(inTensorSize_, 1, CV_32FC1);

  float* gpuPtr_ = m_inBuffer.ptr<float>();

  Ort::MemoryInfo memoryInfo_("Cuda", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemType::OrtMemTypeDefault);
  m_inTensor = Ort::Value::CreateTensor<float>(memoryInfo_, gpuPtr_, inTensorSize_, inputDims_.data(), inputDims_.size());

  // === I/O Binding の準備 ===

  // キーポイント出力用
  {
    auto shape_ = m_session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();

    ONNXTensorElementDataType type_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    size_t bytes_ = shape_[0]*shape_[1]*shape_[2]*sizeof(int64_t);

    cudaMalloc(&m_keyPtr, bytes_);
    m_keyTensor = Ort::Value::CreateTensor(memoryInfo_, m_keyPtr, bytes_, shape_.data(), shape_.size(), type_);

    // 画像一枚当たりの特徴点数
    m_featureNum = shape_[1];
  }

  // スコア出力用
  {
    auto shape_ = m_session->GetOutputTypeInfo(1).GetTensorTypeAndShapeInfo().GetShape();

    ONNXTensorElementDataType type_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    size_t bytes_ = shape_[0]*shape_[1]*sizeof(float);

    cudaMalloc(&m_scorePtr, bytes_);
    m_scoreTensor = Ort::Value::CreateTensor(memoryInfo_, m_scorePtr, bytes_, shape_.data(), shape_.size(), type_);
  }

  // 特徴量出力用
  {
    auto shape_ = m_session->GetOutputTypeInfo(2).GetTensorTypeAndShapeInfo().GetShape();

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
}

bool SimpleSuperPointTool::SingleRun(const std::array<cv::cuda::GpuMat, 2> &in_, 
                                     std::array<cv::cuda::GpuMat, 2> &outKey_, 
                                     cv::cuda::Stream &stream1_, cv::cuda::Stream &stream2_)
{
  if(!m_resizeFlag)
  {
    return SingleRunBase(in_, outKey_, stream1_, stream2_);
  }
  else
  {
    cv::cuda::resize(in_[0], m_resizeImg2[0], m_modelSize, 0, 0, 1, stream1_);
    cv::cuda::resize(in_[1], m_resizeImg2[1], m_modelSize, 0, 0, 1, stream2_);

    stream1_.waitForCompletion();
    stream2_.waitForCompletion();

    return SingleRunBase(m_resizeImg2, outKey_, stream1_, stream2_);
  }
}

bool SimpleSuperPointTool::DoubleRun(const std::array<cv::cuda::GpuMat, 3> &in_, 
                                     std::array<std::array<cv::cuda::GpuMat, 2>, 2> &outKey_, 
                                     cv::cuda::Stream &stream1_, cv::cuda::Stream &stream2_, cv::cuda::Stream &stream3_, cv::cuda::Stream &stream4_)
{
  if(!m_resizeFlag)
  {
    return DoubleRunBase(in_, outKey_, stream1_, stream2_, stream3_, stream4_);
  }
  else
  {
    cv::cuda::resize(in_[0], m_resizeImg3[0], m_modelSize, 0, 0, 1, stream1_);
    cv::cuda::resize(in_[1], m_resizeImg3[1], m_modelSize, 0, 0, 1, stream2_);
    cv::cuda::resize(in_[2], m_resizeImg3[2], m_modelSize, 0, 0, 1, stream3_);

    stream1_.waitForCompletion();
    stream2_.waitForCompletion();
    stream3_.waitForCompletion();

    return DoubleRunBase(m_resizeImg3, outKey_, stream1_, stream2_, stream3_, stream4_);
  }
}

bool SimpleSuperPointTool::SingleRunBase(const std::array<cv::cuda::GpuMat, 2> &in_, 
                                         std::array<cv::cuda::GpuMat, 2> &outKey_, 
                                         cv::cuda::Stream &stream1_, cv::cuda::Stream &stream2_)
{
  if(in_[0].size() != m_modelSize || in_[1].size() != m_modelSize)
  {
    std::cerr << "Input image size mismatch!" << std::endl;
    std::cout << "Instance ID: " << m_instanceID << std::endl;
    std::cout << "Input size: " << in_[0].size() << ", " << in_[1].size() << std::endl;
    std::cout << "Expected size: " << m_modelSize << std::endl;

    return false;
  }

  if(m_batchSize != 2)
  {
    std::cerr << "Batch size must be 2 for SimpleSuperPointTool::SingleRun" << std::endl;
    std::cout << "Instance ID: " << m_instanceID << std::endl;

    return false;
  }

  if(m_initFlag)
  {
    // 初期化
    outKey_[0].create(cv::Size(1, m_featureNum), CV_16SC2);
    outKey_[1].create(cv::Size(1, m_featureNum), CV_16SC2);
    m_descriptors[0].create(cv::Size(256, m_featureNum), CV_32F);
    m_descriptors[1].create(cv::Size(256, m_featureNum), CV_32F);
    m_scores[0].create(cv::Size(1, m_featureNum), CV_32F);
    m_scores[1].create(cv::Size(1, m_featureNum), CV_32F);
    m_keyPts[0].create(cv::Size(1, m_featureNum), CV_16SC2);
    m_keyPts[1].create(cv::Size(1, m_featureNum), CV_16SC2);
    m_keyMasks[0].create(cv::Size(m_featureNum, m_featureNum), CV_8UC1);
    m_keyMasks[1].create(cv::Size(m_featureNum, m_featureNum), CV_8UC1);

    m_initFlag = false;
  }

  if(outKey_[0].cols != 1 || outKey_[0].rows != m_featureNum)
  {
    outKey_[0].create(cv::Size(1, m_featureNum), CV_16SC2);
  }

  if(outKey_[1].cols != 1 || outKey_[1].rows != m_featureNum)
  {
    outKey_[1].create(cv::Size(1, m_featureNum), CV_16SC2);
  }

  // Preprocess images
  SimpleSuperPoint::LaunchPreSuperPoint(m_instanceID, in_[0], 0, m_inBuffer, stream1_);
  SimpleSuperPoint::LaunchPreSuperPoint(m_instanceID, in_[1], 1, m_inBuffer, stream2_);

  stream1_.waitForCompletion();
  stream2_.waitForCompletion();

  try
  {
    // 特徴点検出
    m_session->Run(m_runOptions, *m_binding);
    std::vector<Ort::Value> outputs_ = m_binding->GetOutputValues();
    cudaStreamSynchronize(m_cudaStream);

    // GPU上のメモリポインタを直接取得
    const int64_t* keyPtr_ = outputs_[0].GetTensorMutableData<int64_t>();
    const float* scorePtr_ = outputs_[1].GetTensorMutableData<float>();
    const float* desPtr_ = outputs_[2].GetTensorMutableData<float>();

    // 特徴量とキーポイントの抽出
    SimpleSuperPoint::LaunchExtractDescriptorsFromTensor(m_instanceID, desPtr_, 0, m_descriptors[0], stream1_);
    SimpleSuperPoint::LaunchExtractDescriptorsFromTensor(m_instanceID, desPtr_, 1, m_descriptors[1], stream2_);
    SimpleSuperPoint::LaunchExtractKeyPtsFromTensor(m_instanceID, keyPtr_, 0, m_keyPts[0], stream1_);
    SimpleSuperPoint::LaunchExtractKeyPtsFromTensor(m_instanceID, keyPtr_, 1, m_keyPts[1], stream2_);
    SimpleSuperPoint::LaunchExtractScoreFromTensor(m_instanceID, scorePtr_, 0, m_scores[0], stream1_);
    SimpleSuperPoint::LaunchExtractScoreFromTensor(m_instanceID, scorePtr_, 1, m_scores[1], stream2_);

    stream1_.waitForCompletion();
    stream2_.waitForCompletion();
  }
  catch(const Ort::Exception& e)
  {
    std::cerr << "Error during inference: " << e.what() << std::endl;
    return false;
  }

  SimpleSuperPoint::LaunchMakeMatchMask(m_instanceID, m_scores[0], m_scores[1], m_keyMasks[0], stream1_);
  SimpleSuperPoint::LaunchMakeMatchMask(m_instanceID, m_scores[1], m_scores[0], m_keyMasks[1], stream2_);

  stream1_.waitForCompletion();
  stream2_.waitForCompletion();

  m_cvMatcher[0][0]->matchAsync(m_descriptors[0], m_descriptors[1], m_matches[0][0], m_keyMasks[0], stream1_);
  m_cvMatcher[0][1]->matchAsync(m_descriptors[1], m_descriptors[0], m_matches[0][1], m_keyMasks[1], stream2_);
  stream1_.waitForCompletion();
  stream2_.waitForCompletion();
  m_cvMatcher[0][0]->matchConvert(m_matches[0][0], m_matchesCPU[0]);
  m_cvMatcher[0][1]->matchConvert(m_matches[0][1], m_matchesCPU[1]);

  m_goodMatchesCPU.clear();
  for (size_t i = 0; i < m_matchesCPU[0].size(); i++)
  {
    int queryIdx_ = m_matchesCPU[0][i].queryIdx;
    int trainIdx_ = m_matchesCPU[0][i].trainIdx;
    
    if (m_matchesCPU[1][trainIdx_].trainIdx == queryIdx_ && m_matchesCPU[1][trainIdx_].distance < m_distance && m_matchesCPU[0][i].distance < m_distance)
    {
      m_matchPix[0] = queryIdx_;
      m_matchPix[1] = trainIdx_;
      m_goodMatchesCPU.push_back(m_matchPix);
    }
  }
  cv::Mat cpuMatTmp_(static_cast<int>(m_goodMatchesCPU.size()), 1, CV_16SC2, const_cast<void*>(reinterpret_cast<const void*>(m_goodMatchesCPU.data())));
  m_goodMatches.upload(cpuMatTmp_, stream1_);

  stream1_.waitForCompletion();

  // キーポイントとマッチングを抽出
  SimpleSuperPoint::LaunchExtractGoodKeysPairs(m_instanceID, m_keyPts[0], m_keyPts[1], m_goodMatches, outKey_[0], outKey_[1], stream1_);

  stream1_.waitForCompletion();

  return true;
}

bool SimpleSuperPointTool::DoubleRunBase(const std::array<cv::cuda::GpuMat, 3> &in_, 
                                         std::array<std::array<cv::cuda::GpuMat, 2>, 2> &outKey_, 
                                         cv::cuda::Stream &stream1_, cv::cuda::Stream &stream2_, cv::cuda::Stream &stream3_, cv::cuda::Stream &stream4_)
{
  std::array<std::array<std::vector<cv::DMatch>, 2>, 2> matchesCPU_;
  std::array<cv::cuda::GpuMat, 2> goodMatchesMat_;
  std::array<std::array<short, 2> ,2> matchTmp_;

  if(in_[0].size() != m_modelSize || in_[1].size() != m_modelSize || in_[2].size() != m_modelSize)
  {
    std::cerr << "Input image size mismatch!" << std::endl;
    std::cout << "Instance ID: " << m_instanceID << std::endl;
    std::cout << "Input size: " << in_[0].size() << ", " << in_[1].size() << ", " << in_[2].size() << std::endl;
    std::cout << "Expected size: " << m_modelSize << std::endl;

    return false;
  }

  if(m_batchSize != 3)
  {
    std::cerr << "Batch size must be 3 for SimpleSuperPointTool::DoubleRun" << std::endl;
    std::cout << "Instance ID: " << m_instanceID << std::endl;

    return false;
  }

  if(m_initFlag)
  {
    // 初期化
    m_tpt = std::make_unique<ThreadPoolTool>(2);
    outKey_[0][0].create(cv::Size(1, m_featureNum), CV_16SC2);
    outKey_[0][1].create(cv::Size(1, m_featureNum), CV_16SC2);
    outKey_[1][0].create(cv::Size(1, m_featureNum), CV_16SC2);
    outKey_[1][1].create(cv::Size(1, m_featureNum), CV_16SC2);
    m_descriptors[0].create(cv::Size(256, m_featureNum), CV_32F);
    m_descriptors[1].create(cv::Size(256, m_featureNum), CV_32F);
    m_descriptors[2].create(cv::Size(256, m_featureNum), CV_32F);
    m_keyPts[0].create(cv::Size(1, m_featureNum), CV_16SC2);
    m_keyPts[1].create(cv::Size(1, m_featureNum), CV_16SC2);
    m_keyPts[2].create(cv::Size(1, m_featureNum), CV_16SC2);

    m_initFlag = false;
  }

  if(outKey_[0][0].cols != 1 || outKey_[0][0].rows != m_featureNum)
  {
    outKey_[0][0].create(cv::Size(1, m_featureNum), CV_16SC2);
  }

  if(outKey_[0][1].cols != 1 || outKey_[0][1].rows != m_featureNum)
  {
    outKey_[0][1].create(cv::Size(1, m_featureNum), CV_16SC2);
  }

  if(outKey_[1][0].cols != 1 || outKey_[1][0].rows != m_featureNum)
  {
    outKey_[1][0].create(cv::Size(1, m_featureNum), CV_16SC2);
  }

  if(outKey_[1][1].cols != 1 || outKey_[1][1].rows != m_featureNum)
  {
    outKey_[1][1].create(cv::Size(1, m_featureNum), CV_16SC2);
  }

  // Preprocess images
  SimpleSuperPoint::LaunchPreSuperPoint(m_instanceID, in_[0], 0, m_inBuffer, stream1_);
  SimpleSuperPoint::LaunchPreSuperPoint(m_instanceID, in_[1], 1, m_inBuffer, stream2_);
  SimpleSuperPoint::LaunchPreSuperPoint(m_instanceID, in_[2], 2, m_inBuffer, stream3_);

  stream1_.waitForCompletion();
  stream2_.waitForCompletion();
  stream3_.waitForCompletion();

  try
  {
    // 特徴点検出
    m_session->Run(m_runOptions, *m_binding);
    std::vector<Ort::Value> outputs_ = m_binding->GetOutputValues();
    cudaStreamSynchronize(m_cudaStream);

    // GPU上のメモリポインタを直接取得
    const int64_t* keyPtr_ = outputs_[0].GetTensorMutableData<int64_t>();
    const float* desPtr_ = outputs_[2].GetTensorMutableData<float>();

    // 特徴量とキーポイントの抽出
    SimpleSuperPoint::LaunchExtractDescriptorsFromTensor(m_instanceID, desPtr_, 0, m_descriptors[0], stream1_);
    SimpleSuperPoint::LaunchExtractDescriptorsFromTensor(m_instanceID, desPtr_, 1, m_descriptors[1], stream2_);
    SimpleSuperPoint::LaunchExtractDescriptorsFromTensor(m_instanceID, desPtr_, 2, m_descriptors[2], stream3_);
    SimpleSuperPoint::LaunchExtractKeyPtsFromTensor(m_instanceID, keyPtr_, 0, m_keyPts[0], stream1_);
    SimpleSuperPoint::LaunchExtractKeyPtsFromTensor(m_instanceID, keyPtr_, 1, m_keyPts[1], stream2_);
    SimpleSuperPoint::LaunchExtractKeyPtsFromTensor(m_instanceID, keyPtr_, 2, m_keyPts[2], stream3_);

    stream1_.waitForCompletion();
    stream2_.waitForCompletion();
    stream3_.waitForCompletion();
  }
  catch(const Ort::Exception& e)
  {
    return false;
  }

  m_cvMatcher[0][0]->matchAsync(m_descriptors[0], m_descriptors[1], m_matches[0][0], cv::cuda::GpuMat(), stream1_);
  m_cvMatcher[0][1]->matchAsync(m_descriptors[1], m_descriptors[0], m_matches[0][1], cv::cuda::GpuMat(), stream2_);
  m_cvMatcher[1][0]->matchAsync(m_descriptors[1], m_descriptors[2], m_matches[1][0], cv::cuda::GpuMat(), stream3_);
  m_cvMatcher[1][1]->matchAsync(m_descriptors[2], m_descriptors[1], m_matches[1][1], cv::cuda::GpuMat(), stream4_);
  stream1_.waitForCompletion();
  stream2_.waitForCompletion();
  stream3_.waitForCompletion();
  stream4_.waitForCompletion();

  // ペア1の処理 (画像0-1)
  m_cvMatcher[0][0]->matchConvert(m_matches[0][0], m_matchesCPU[0]);
  m_cvMatcher[0][1]->matchConvert(m_matches[0][1], m_matchesCPU[1]);

  m_goodMatchesCPU.clear();
  for (size_t i = 0; i < m_matchesCPU[0].size(); i++)
  {
    int queryIdx_ = m_matchesCPU[0][i].queryIdx;
    int trainIdx_ = m_matchesCPU[0][i].trainIdx;

    // 境界チェックを追加
    if (trainIdx_ >= 0 && trainIdx_ < m_matchesCPU[1].size() && 
        m_matchesCPU[1][trainIdx_].trainIdx == queryIdx_ && 
        m_matchesCPU[1][trainIdx_].distance < m_distance && 
        m_matchesCPU[0][i].distance < m_distance)
    {
      m_matchPix[0] = (short)queryIdx_;
      m_matchPix[1] = (short)trainIdx_;
      m_goodMatchesCPU.push_back(m_matchPix);
    }
  }
  
  if (!m_goodMatchesCPU.empty())
  {
    cv::Mat cpuMatTmp_(static_cast<int>(m_goodMatchesCPU.size()), 1, CV_16SC2, const_cast<void*>(reinterpret_cast<const void*>(m_goodMatchesCPU.data())));
    m_goodMatches.upload(cpuMatTmp_, stream1_);
    stream1_.waitForCompletion();

    // キーポイントとマッチングを抽出
    SimpleSuperPoint::LaunchExtractGoodKeysPairs(m_instanceID, m_keyPts[0], m_keyPts[1], m_goodMatches, outKey_[0][0], outKey_[0][1], stream1_);
    stream1_.waitForCompletion();
  }

  // ペア2の処理 (画像1-2)
  m_cvMatcher[1][0]->matchConvert(m_matches[1][0], m_matchesCPU[0]);
  m_cvMatcher[1][1]->matchConvert(m_matches[1][1], m_matchesCPU[1]);

  m_goodMatchesCPU.clear();
  for (size_t i = 0; i < m_matchesCPU[0].size(); i++)
  {
    int queryIdx_ = m_matchesCPU[0][i].queryIdx;
    int trainIdx_ = m_matchesCPU[0][i].trainIdx;

    // 境界チェックを追加
    if (trainIdx_ >= 0 && trainIdx_ < static_cast<int>(m_matchesCPU[1].size()) && 
        m_matchesCPU[1][trainIdx_].trainIdx == queryIdx_ && 
        m_matchesCPU[1][trainIdx_].distance < m_distance && 
        m_matchesCPU[0][i].distance < m_distance)
    {
      m_matchPix[0] = (short)queryIdx_;
      m_matchPix[1] = (short)trainIdx_;
      m_goodMatchesCPU.push_back(m_matchPix);
    }
  }
  
  if (!m_goodMatchesCPU.empty())
  {
    cv::Mat cpuMatTmp_(static_cast<int>(m_goodMatchesCPU.size()), 1, CV_16SC2, const_cast<void*>(reinterpret_cast<const void*>(m_goodMatchesCPU.data())));
    m_goodMatches.upload(cpuMatTmp_, stream1_);
    stream1_.waitForCompletion();
    
    // キーポイントとマッチングを抽出
    SimpleSuperPoint::LaunchExtractGoodKeysPairs(m_instanceID, m_keyPts[1], m_keyPts[2], m_goodMatches, outKey_[1][0], outKey_[1][1], stream1_);
    stream1_.waitForCompletion();
  }

  return true;
}

// void SimpleSuperPointTool::ConvertFeaturePts(const cv::cuda::GpuMat &inm_keyPts, const cv::cuda::GpuMat &transMat_, cv::cuda::GpuMat &outm_keyPts, cv::cuda::Stream &stream_)
// {
//   if(inm_keyPts.empty() || transMat_.empty())
//   {
//     std::cerr << "Input keypoints or transformation matrix is empty!" << std::endl;
//     return;
//   }

//   if(inm_keyPts.type() != CV_16SC2 || transMat_.type() != CV_16SC2)
//   {
//     std::cerr << "Input keypoints must be CV_16SC2 and transformation matrix must be CV_16SC2!" << std::endl;
//     return;
//   }

//   if(outm_keyPts.size() != inm_keyPts.size() || outm_keyPts.type() != CV_16SC2)
//   {
//     outm_keyPts.create(inm_keyPts.size(), CV_16SC2);
//   }

//   inm_keyPts.copyTo(outm_keyPts, stream_);

//   SimpleSuperPoint::LaunchFeaturePtsConverter(m_instanceID, transMat_, outm_keyPts, stream_);
// }

void SimpleSuperPointTool::ConvertFeaturePts(const cv::cuda::GpuMat &inKeyPts, const std::array<cv::cuda::GpuMat,2> &transMat_, cv::cuda::GpuMat &outKeyPts_, cv::cuda::Stream &stream_)
{
  if(inKeyPts.empty() || transMat_[0].empty() || transMat_[1].empty())
  {
    std::cerr << "Input keypoints or transformation matrix is empty!" << std::endl;
    return;
  }

  if(inKeyPts.type() != CV_16SC2 || transMat_[0].type() != CV_32F || transMat_[1].type() != CV_32F)
  {
    std::cerr << "Input keypoints must be CV_16SC2 and transformation matrix must be CV_32F!" << std::endl;
    return;
  }

  if(outKeyPts_.size() != inKeyPts.size() || outKeyPts_.type() != CV_16SC2)
  {
    outKeyPts_.create(inKeyPts.size(), CV_16SC2);
  }

  inKeyPts.copyTo(outKeyPts_, stream_);

  SimpleSuperPoint::LaunchFeaturePtsConverter(m_instanceID, transMat_[0], transMat_[1], outKeyPts_, stream_);
}

void SimpleSuperPointTool::ConvertFeaturePts(const cv::cuda::GpuMat &transMat_, cv::cuda::GpuMat &keyPts_, cv::cuda::Stream &stream_)
{
  if(keyPts_.empty() || transMat_.empty())
  {
    std::cerr << "Input keypoints or transformation matrix is empty!" << std::endl;
    return;
  }

  if(keyPts_.type() != CV_16SC2 || transMat_.type() != CV_16SC2)
  {
    std::cerr << "Input keypoints must be CV_16SC2 and transformation matrix must be CV_16SC2!" << std::endl;
    return;
  }

  SimpleSuperPoint::LaunchFeaturePtsConverter(m_instanceID, transMat_, keyPts_, stream_);
}

void SimpleSuperPointTool::ConvertFeaturePts(const std::array<cv::cuda::GpuMat,2> &transMat_, cv::cuda::GpuMat &keyPts_, cv::cuda::Stream &stream_)
{
  if(keyPts_.empty() || transMat_[0].empty() || transMat_[1].empty())
  {
    std::cerr << "Input keypoints or transformation matrix is empty!" << std::endl;
    return;
  }

  if(keyPts_.type() != CV_16SC2 || transMat_[0].type() != CV_32F || transMat_[1].type() != CV_32F)
  {
    std::cerr << "Input keypoints must be CV_16SC2 and transformation matrix must be CV_32F!" << std::endl;
    return;
  }

  SimpleSuperPoint::LaunchFeaturePtsConverter(m_instanceID, transMat_[0], transMat_[1], keyPts_, stream_);
}

void SimpleSuperPointTool::ConvertFeaturePts(const cv::cuda::GpuMat &transMat1_, const cv::cuda::GpuMat &transMat2_, cv::cuda::GpuMat &keyPts_, cv::cuda::Stream &stream_)
{
  if(keyPts_.empty() || transMat1_.empty() || transMat2_.empty())
  {
    std::cerr << "Input keypoints or transformation matrix is empty!" << std::endl;
    return;
  }

  if(keyPts_.type() != CV_16SC2 || transMat1_.type() != CV_32F || transMat2_.type() != CV_32F)
  {
    std::cerr << "Input keypoints must be CV_16SC2 and transformation matrix must be CV_32F!" << std::endl;
    return;
  }

  SimpleSuperPoint::LaunchFeaturePtsConverter(m_instanceID, transMat1_, transMat2_, keyPts_, stream_);
}

void SimpleSuperPointTool::ValidFeature(const cv::cuda::GpuMat &inKeyPts, const cv::cuda::GpuMat &validMap_, const bool reverseFlag_, cv::cuda::GpuMat &outKeyPts_, cv::cuda::Stream &stream_)
{
  if(inKeyPts.empty() || validMap_.empty())
  {
    std::cerr << "Input keypoints or transformation matrix is empty!" << std::endl;
    return;
  }

  if(inKeyPts.type() != CV_16SC2)
  {
    std::cerr << "Input keypoints must be CV_16SC2 and transformation matrix must be CV_32F!" << std::endl;
    return;
  }

  if(outKeyPts_.size() != inKeyPts.size() || outKeyPts_.type() != CV_16SC2)
  {
    outKeyPts_.create(inKeyPts.size(), CV_16SC2);
  }

  inKeyPts.copyTo(outKeyPts_, stream_);

  SimpleSuperPoint::LaunchFeatureInvalid(m_instanceID, validMap_, reverseFlag_, outKeyPts_, stream_);
}

void SimpleSuperPointTool::ValidFeature(const cv::cuda::GpuMat &validMap_, const bool reverseFlag_, cv::cuda::GpuMat &keyPts_, cv::cuda::Stream &stream_)
{
  if(keyPts_.empty() || validMap_.empty())
  {
    std::cerr << "Input keypoints or transformation matrix is empty!" << std::endl;
    return;
  }

  if(keyPts_.type() != CV_16SC2)
  {
    std::cerr << "Input keypoints must be CV_16SC2 and transformation matrix must be CV_32F!" << std::endl;
    return;
  }

  SimpleSuperPoint::LaunchFeatureInvalid(m_instanceID, validMap_, reverseFlag_, keyPts_, stream_);
}

void SimpleSuperPointTool::FeatureFilter(const cv::cuda::GpuMat &priorityKey_, const int &radius_, cv::cuda::GpuMat &outKey_, cv::cuda::Stream &stream_)
{
  SimpleSuperPoint::LaunchChangeValidMap(m_instanceID, priorityKey_, radius_, m_validMap, stream_);

  stream_.waitForCompletion();

  SimpleSuperPoint::LaunchFeatureFilter(m_instanceID, m_validMap, outKey_, stream_);

  stream_.waitForCompletion();
}

int SimpleSuperPointTool::StereoFeatureCoordinator(cv::cuda::GpuMat &keyPts1_, cv::cuda::GpuMat &keyPts2_, cv::cuda::Stream &stream_)
{
  if(keyPts1_.empty() || keyPts2_.empty())
  {
    std::cerr << "Input stereo keypoints or stereo transformation matrix is empty!" << std::endl;

    return -1;
  }

  if(keyPts1_.type() != CV_16SC2 || keyPts2_.type() != CV_16SC2)
  {
    std::cerr << "Input keypoints must be CV_16SC2!" << std::endl;

    return -1;
  }

  return SimpleSuperPoint::LaunchFeatureCoordinator(m_instanceID, keyPts1_, keyPts2_, stream_);
}

int SimpleSuperPointTool::StereoFeatureCoordinator(const cv::cuda::GpuMat &inKeyPts1_, const cv::cuda::GpuMat &inKeyPts2_, cv::cuda::GpuMat &outKeyPts1_, cv::cuda::GpuMat &outKeyPts2_, cv::cuda::Stream &stream_)
{
  if(inKeyPts1_.empty() || inKeyPts2_.empty())
  {
    std::cerr << "Input stereo keypoints or stereo transformation matrix is empty!" << std::endl;

    return -1;
  }

  if(inKeyPts1_.type() != CV_16SC2 || inKeyPts2_.type() != CV_16SC2)
  {
    std::cerr << "Input keypoints must be CV_16SC2!" << std::endl;
    
    return -1;
  }

  inKeyPts1_.copyTo(outKeyPts1_, stream_);
  inKeyPts2_.copyTo(outKeyPts2_, stream_);

  return SimpleSuperPoint::LaunchFeatureCoordinator(m_instanceID, outKeyPts1_, outKeyPts2_, stream_);
}