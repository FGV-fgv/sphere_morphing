#include "lightglue_onnx/lightglue_gpu_tool.hpp"

LightGlueGPUTool::LightGlueGPUTool(const std::string modelPath_, const cv::Size imgSize_)
{
  m_originalSize = imgSize_;
  Initilaze(modelPath_, imgSize_);

  {
    int paramTmp_[5];
    paramTmp_[0] = m_imgSize.width;
    paramTmp_[1] = m_imgSize.height;
    paramTmp_[2] = m_imgSize.width*m_imgSize.height;
    paramTmp_[3] = m_featureNum;
    paramTmp_[4] = 1.0;

    LightGlue::setParams(paramTmp_);
  }

  m_resizeFlag = false;
}

LightGlueGPUTool::LightGlueGPUTool(const std::string modelPath_, const cv::Size imgSize_, const int resizeRatio_)
{
  m_originalSize = imgSize_;
  cv::Size resizeImgSize_ = cv::Size((int)(imgSize_.width/resizeRatio_), (int)(imgSize_.height/resizeRatio_));
  Initilaze(modelPath_, resizeImgSize_);

  {
    int paramTmp_[5];
    paramTmp_[0] = m_imgSize.width;
    paramTmp_[1] = m_imgSize.height;
    paramTmp_[2] = m_imgSize.width*m_imgSize.height;
    paramTmp_[3] = m_featureNum;
    paramTmp_[4] = resizeRatio_;

    LightGlue::setParams(paramTmp_);
  }

  m_resizeFlag = true;
}

LightGlueGPUTool::~LightGlueGPUTool()
{
  m_session.release();
  m_inTensor.release();
  m_inBuffer.release();
  cudaFree(m_keyPtr);
  m_outKeyTensor.release();
  m_binding.release();
  cudaStreamDestroy(m_stream[0]);
  cudaStreamDestroy(m_stream[1]);
}

void LightGlueGPUTool::Initilaze(const std::string modelPath_, const cv::Size imgSize_)
{
  m_imgSize = imgSize_;
  std::cout << "LightGlue Image Size = " << m_imgSize << std::endl;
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
  
  // --- Prepare Input Tensor ---
  std::vector<int64_t> inputDims_ = {2, 1, static_cast<int64_t>(m_imgSize.height), static_cast<int64_t>(m_imgSize.width)}; // Batch=2, Channel=1, H, W
  size_t inTensorSize_ = m_imgSize.height*m_imgSize.width*2;

  m_inBuffer.create(inTensorSize_, 1, CV_32FC1);

  float* gpuPtr_ = m_inBuffer.ptr<float>();

  Ort::MemoryInfo memoryInfo_("Cuda", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemType::OrtMemTypeDefault);
  m_inTensor = Ort::Value::CreateTensor<float>(memoryInfo_, gpuPtr_, inTensorSize_, inputDims_.data(), inputDims_.size());

  // === I/O Binding の準備 ===

  // 出力形状
  auto keyShape_ = m_session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  // 出力テンソルのサイズ
  std::cout << "keyShape_ = " << keyShape_[0] << ", " << keyShape_[1] << ", " << keyShape_[2] << std::endl;

  // データ型
  ONNXTensorElementDataType keyType_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;

  size_t keyBytes_ = keyShape_[0]*keyShape_[1]*keyShape_[2]*sizeof(int64_t);

  // 2. 出力用 GPU バッファを cudaMalloc で確保
  cudaMalloc(&m_keyPtr, keyBytes_);

  // 3. 出力用 Ort::Value を作成 (GPU バッファを指す)
  m_outKeyTensor = Ort::Value::CreateTensor(memoryInfo_, m_keyPtr, keyBytes_, keyShape_.data(), keyShape_.size(), keyType_);
  
  // IoBindingオブジェクトを作成
  m_binding = std::make_unique<Ort::IoBinding>(*m_session);

  // 入力をバインド
  m_binding->BindInput("images", m_inTensor);
  m_binding->BindOutput("keypoints", m_outKeyTensor);

  m_featureNum = keyShape_[1];

  cudaStreamCreate(&m_stream[0]);
  cudaStreamCreate(&m_stream[1]);
}

void LightGlueGPUTool::SingleRun(const std::array<cv::cuda::GpuMat, 2> &in_, const double ratio_, std::array<cv::cuda::GpuMat, 3> &outKey_)
{
  if(!m_resizeFlag)
  {
    SingleRunBase(in_, ratio_, outKey_);
  }
  else
  {
    static std::array<cv::cuda::Stream, 2> streamTmp_;
    static std::array<cv::cuda::GpuMat, 2> inTmp_;
    cv::cuda::resize(in_[0], inTmp_[0], m_imgSize, 0, 0, 1, streamTmp_[0]);
    cv::cuda::resize(in_[1], inTmp_[1], m_imgSize, 0, 0, 1, streamTmp_[1]);

    SingleRunBase(inTmp_, ratio_, outKey_);
  }
}

void LightGlueGPUTool::StereoRun(const std::array<cv::cuda::GpuMat, 2> &in_, const std::array<double, 2> &ratio_, std::array<cv::cuda::GpuMat, 4> &outKey_)
{
  if(!m_resizeFlag)
  {
    StereoRunBase(in_, ratio_, outKey_);
  }
  else
  {
    static std::array<cv::cuda::Stream, 2> streamTmp_;
    static std::array<cv::cuda::GpuMat, 2> inTmp_;
    cv::cuda::resize(in_[0], inTmp_[0], m_imgSize, 0, 0, 1, streamTmp_[0]);
    cv::cuda::resize(in_[1], inTmp_[1], m_imgSize, 0, 0, 1, streamTmp_[1]);

    streamTmp_[0].waitForCompletion();
    streamTmp_[1].waitForCompletion();

    StereoRunBase(inTmp_, ratio_, outKey_);
  }
}

void LightGlueGPUTool::OutKeyInitilaze(std::array<cv::cuda::GpuMat, 3> &outKey_)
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

void LightGlueGPUTool::OutKeyInitilaze(std::array<cv::cuda::GpuMat, 4> &outKey_)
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

void LightGlueGPUTool::SingleRunBase(const std::array<cv::cuda::GpuMat, 2> &in_, const double ratio_, std::array<cv::cuda::GpuMat, 3> &outKey_)
{
  static bool initializedFlag_ = false;
  static Ort::MemoryInfo gpuMemInfo_("Cuda", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemType::OrtMemTypeDefault);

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
    LightGlue::LaunchOutKeyReinitilaze(outKey_[0]);
    LightGlue::LaunchOutKeyReinitilaze(outKey_[1]);
    LightGlue::LaunchOutKeyReinitilaze(outKey_[2]);
  }

  // Preprocess images
  LightGlue::LaunchPreSuperPoint(in_[0], 0, m_inBuffer);
  LightGlue::LaunchPreSuperPoint(in_[1], 1, m_inBuffer);

  try
  {
    m_binding->ClearBoundOutputs();
    // 出力を動的にバインド
    m_binding->BindOutput("keypoints", m_outKeyTensor);
    m_binding->BindOutput("matches", gpuMemInfo_);
    m_binding->BindOutput("mscores", gpuMemInfo_);

    // 特徴点検出・マッチング実行
    m_session->Run(Ort::RunOptions{nullptr}, *m_binding);
    std::vector<Ort::Value> outputs_ = m_binding->GetOutputValues();

    // GPU上のメモリポインタを直接取得
    const int64_t* keyPtr_ = outputs_[0].GetTensorMutableData<int64_t>();
    const int64_t* matchesPtr_ = outputs_[1].GetTensorMutableData<int64_t>();

    // キーポイントとマッチングを抽出
    LightGlue::LaunchExtractFromTensor(keyPtr_, matchesPtr_, outputs_[1].GetTensorTypeAndShapeInfo().GetShape()[0], outKey_[0], outKey_[1]);
  }
  catch(const Ort::Exception& e)
  {
    return;
  }

  // 中間座標算出
  LightGlue::LaunchCalcurateTargetPoint(outKey_[0], outKey_[1], ratio_, outKey_[2]);
}

void LightGlueGPUTool::StereoRunBase(const std::array<cv::cuda::GpuMat, 2> &in_, const std::array<double, 2> &ratio_, std::array<cv::cuda::GpuMat, 4> &outKey_)
{
  static bool initializedFlag_ = false;
  static Ort::MemoryInfo gpuMemInfo_("Cuda", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemType::OrtMemTypeDefault);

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
    LightGlue::LaunchOutKeyReinitilaze(outKey_[0]);
    LightGlue::LaunchOutKeyReinitilaze(outKey_[1]);
    LightGlue::LaunchOutKeyReinitilaze(outKey_[2]);
    LightGlue::LaunchOutKeyReinitilaze(outKey_[3]);
  }

  // Preprocess images
  LightGlue::LaunchPreSuperPoint(in_[0], 0, m_inBuffer, m_stream[0]);
  LightGlue::LaunchPreSuperPoint(in_[1], 1, m_inBuffer, m_stream[1]);

  cudaStreamSynchronize(m_stream[0]);
  cudaStreamSynchronize(m_stream[1]);

  try
  {
    m_binding->ClearBoundOutputs();
    // 出力を動的にバインド
    m_binding->BindOutput("keypoints", m_outKeyTensor);
    m_binding->BindOutput("matches", gpuMemInfo_);
    m_binding->BindOutput("mscores", gpuMemInfo_);

    // 特徴点検出・マッチング実行
    m_session->Run(Ort::RunOptions{nullptr}, *m_binding);
    std::vector<Ort::Value> outputs_ = m_binding->GetOutputValues();

    // GPU上のメモリポインタを直接取得
    const int64_t* keyPtr_ = outputs_[0].GetTensorMutableData<int64_t>();
    const int64_t* matchesPtr_ = outputs_[1].GetTensorMutableData<int64_t>();
    const float* scorePtr_ = outputs_[2].GetTensorMutableData<float>();

    // キーポイントとマッチングを抽出
    if(outputs_[1].GetTensorTypeAndShapeInfo().GetShape()[0] == 0)
    {
      return;
    }

    LightGlue::LaunchExtractGoodFromTensor(keyPtr_, matchesPtr_, scorePtr_, outputs_[1].GetTensorTypeAndShapeInfo().GetShape()[0], outKey_[0], outKey_[1]);
    // LaunchExtractFromTensor(keyPtr_, matchesPtr_, outputs_[1].GetTensorTypeAndShapeInfo().GetShape()[0], outKey_[0], outKey_[1]);
  }
  catch(const Ort::Exception& e)
  {
    return;
  }

  // 中間座標算出
  LightGlue::LaunchCalcurateTargetPoint(outKey_[0], outKey_[1], ratio_[0], outKey_[2], m_stream[0]);
  LightGlue::LaunchCalcurateTargetPoint(outKey_[0], outKey_[1], ratio_[1], outKey_[3], m_stream[1]);

  cudaStreamSynchronize(m_stream[0]);
  cudaStreamSynchronize(m_stream[1]);
}