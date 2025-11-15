#include <ros/ros.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudafeatures2d.hpp>
#include <onnxruntime_cxx_api.h>
#include <onnxruntime_c_api.h>
#include <cuda_runtime_api.h>
#include "lightglue_onnx/lightglue_kernel_module.cuh"

class SuperPointTest
{
  public:
    SuperPointTest(const std::string modelPath_, const cv::Size imgSize_);
    ~SuperPointTest();

    void Run(const std::string imgPath1_, const std::string imgPath2_);

  private:
    void GetModelParams();
    std::string ShapeToString(const std::vector<int64_t>& shape);
    const char* DataTypeToString(ONNXTensorElementDataType type);
    void DrawResult(const std::array<cv::cuda::GpuMat, 2> &inImg_, const std::array<cv::cuda::GpuMat, 2> &inKey_,  const bool lineFlag_, cv::Mat &out_);

    std::unique_ptr<Ort::Session> m_session;
    std::unique_ptr<Ort::IoBinding> m_binding;
    std::unique_ptr<Ort::Env> m_env;
    Ort::Value m_inTensor, m_keyTensor, m_scoreTensor, m_desTensor;
    cv::cuda::GpuMat m_inBuffer;
    cv::Size m_imgSize;
    int m_featureNum;
    void* m_keyPtr = nullptr;
    void* m_scorePtr = nullptr;
    void* m_desPtr = nullptr;
};

SuperPointTest::SuperPointTest(const std::string modelPath_, const cv::Size imgSize_)
{
  m_imgSize = imgSize_;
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

  GetModelParams();

  if(m_imgSize.width != input_node_dims[3] || m_imgSize.height != input_node_dims[2])
  {
    std::cerr << "Input image size mismatch!" << std::endl;
    m_session.release();
    return;
  }

  // --- Prepare Input Tensor ---
  std::vector<int64_t> inputDims_ = {2, 1, static_cast<int64_t>(m_imgSize.height), static_cast<int64_t>(m_imgSize.width)}; // Batch=2, Channel=1, H, W
  size_t inTensorSize_ = m_imgSize.height*m_imgSize.width*2;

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

    m_featureNum = shape_[1];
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

  {
    int paramTmp_[5];
    paramTmp_[0] = m_imgSize.width;
    paramTmp_[1] = m_imgSize.height;
    paramTmp_[2] = m_imgSize.width*m_imgSize.height;
    paramTmp_[3] = m_featureNum;
    paramTmp_[4] = 1;

    LightGlue::setParams(paramTmp_);
  }

  std::cout << "Model parameters initialized." << std::endl;
}

SuperPointTest::~SuperPointTest()
{
  m_session.reset();
  m_binding.reset();
  m_inBuffer.release();
}

void SuperPointTest::Run(const std::string imgPath1_, const std::string imgPath2_)
{
  cv::Mat img1_ = cv::imread(imgPath1_);
  cv::Mat img2_ = cv::imread(imgPath2_);
  std::array<cv::cuda::GpuMat, 2> in_, outKey_, matches_, distances_, descriptors_;
  cv::Ptr<cv::cuda::DescriptorMatcher> cvMatcher_ = cv::cuda::DescriptorMatcher::createBFMatcher(cv::NORM_L2);
  std::array<std::vector<cv::DMatch>, 2> matchesCPU_;
  cv::cuda::Stream stream_[2];
  cv::cuda::GpuMat goodMatchesMat_;


  outKey_[0].create(cv::Size(1, m_featureNum), CV_16SC2);
  outKey_[1].create(cv::Size(1, m_featureNum), CV_16SC2);
  // matches_[0].create(cv::Size(1, m_featureNum), CV_16S);
  // matches_[1].create(cv::Size(1, m_featureNum), CV_16S);
  // distances_[0].create(cv::Size(1, m_featureNum), CV_32F);
  // distances_[1].create(cv::Size(1, m_featureNum), CV_32F);
  descriptors_[0].create(cv::Size(256, m_featureNum), CV_32F);
  descriptors_[1].create(cv::Size(256, m_featureNum), CV_32F);
  // goodMatchesMat_.create(cv::Size(1, m_featureNum), CV_16SC2);

  if (img1_.empty() || img2_.empty())
  {
    std::cerr << "Error: Could not load images." << std::endl;
    return;
  }

  // Resize images to match the model input size
  cv::resize(img1_, img1_, m_imgSize);
  cv::resize(img2_, img2_, m_imgSize);

  // Upload images to GPU
  in_[0].upload(img1_.clone());
  in_[1].upload(img2_.clone());

  std::cout << "Start Processing..." << std::endl;
  ros::WallTime start = ros::WallTime::now();
  for(int a = 0; a < 100; a++)
  {
    // Preprocess images
    LightGlue::LaunchPreSuperPoint(in_[0], 0, m_inBuffer);
    LightGlue::LaunchPreSuperPoint(in_[1], 1, m_inBuffer);

    // Run inference
    try
    {
      m_session->Run(Ort::RunOptions{nullptr}, *m_binding);
      std::vector<Ort::Value> outputs_ = m_binding->GetOutputValues();

      // GPU上のメモリポインタを直接取得
      const int64_t* keyPtr_ = outputs_[0].GetTensorMutableData<int64_t>();
      const float* desPtr_ = outputs_[2].GetTensorMutableData<float>();

      // LaunchExtractKeyFromTensor(keyPtr_, outKey_[0], outKey_[1]);
      // LaunchCalcurateMatchDistanceFromTensor(desPtr_, m_featureNum, true, matches_[0], distances_[0]);
      // LaunchCalcurateMatchFromTensor(desPtr_, false, matches_[1], distances_[1]);

      LightGlue::LaunchExtractDescriptorsFromTensor(desPtr_, 0, descriptors_[0]);
      LightGlue::LaunchExtractDescriptorsFromTensor(desPtr_, 1, descriptors_[1]);
      cvMatcher_->matchAsync(descriptors_[0], descriptors_[1], matches_[0], cv::cuda::GpuMat(), stream_[0]);
      cvMatcher_->matchAsync(descriptors_[1], descriptors_[0], matches_[1], cv::cuda::GpuMat(), stream_[1]);
      stream_[0].waitForCompletion();
      stream_[1].waitForCompletion();
      cvMatcher_->matchConvert(matches_[0], matchesCPU_[0]);
      cvMatcher_->matchConvert(matches_[1], matchesCPU_[1]);

      std::vector<std::array<short, 2>> goodMatches_;
      std::array<short, 2> matchTmp_;
      for (size_t i = 0; i < matchesCPU_[0].size(); i++)
      {
        int queryIdx_ = matchesCPU_[0][i].queryIdx;
        int trainIdx_ = matchesCPU_[0][i].trainIdx;
        
        if (matchesCPU_[1][trainIdx_].trainIdx == queryIdx_ && matchesCPU_[1][trainIdx_].distance < 0.8 && matchesCPU_[0][i].distance < 0.8)
        // if (matchesCPU_[0][i].distance < 0.9)
        {
          matchTmp_[0] = queryIdx_;
          matchTmp_[1] = trainIdx_;
          goodMatches_.push_back(matchTmp_);
          // LaunchConvertShort2Mat(queryIdx_, trainIdx_, i, goodMatchesMat_);
        }
        // else
        // {
        //   LaunchConvertShort2Mat(-1, -1, i, goodMatchesMat_);
        // }
      }

      cv::Mat cpu_mat(static_cast<int>(goodMatches_.size()), 1, CV_16SC2, const_cast<void*>(reinterpret_cast<const void*>(goodMatches_.data())));
      goodMatchesMat_.upload(cpu_mat);

      LightGlue::LaunchOutKeyReinitilaze(outKey_[0]);
      LightGlue::LaunchOutKeyReinitilaze(outKey_[1]);
      LightGlue::LaunchExtractGoodKeyFromTensor(keyPtr_, goodMatchesMat_, outKey_[0], outKey_[1]);
    }
    catch (const Ort::Exception& e)
    {
      continue;
    }
  }
  ros::WallTime endTime_ = ros::WallTime::now();

  std::cout << "Processing Time: " << (endTime_ - start).toSec() * 1000.0 / 100.0 << " ms" << std::endl;

  std::cout << "Match Size = " << goodMatchesMat_.size() << std::endl;

  //! Draw results
  // {
  //   cv::Mat outImgTmp_;
  //   std::cout << "Drawing results..." << std::endl;
  //   DrawResult(in_, outKey_, true, outImgTmp_);
  //   cv::imwrite("/home/nir-docker/catkin_ws/src/lightglue_onnx/assets/superpoint_result.png", outImgTmp_);
  //   std::cout << "Result saved to superpoint_result.png" << std::endl;
  // }

  // Process output tensors (keypoints, scores, descriptors) here...
}

void SuperPointTest::GetModelParams()
{
  // 5. アロケータの取得 (名前の取得などに必要)
  Ort::AllocatorWithDefaultOptions allocator;

  // 6. 入力情報の取得
  size_t num_input_nodes = m_session->GetInputCount();
  std::vector<std::string> input_node_names(num_input_nodes);
  std::vector<std::vector<int64_t>> input_node_dims(num_input_nodes);
  std::vector<ONNXTensorElementDataType> input_node_types(num_input_nodes);

  std::cout << "入力情報 (" << num_input_nodes << "個):" << std::endl;
  for (size_t i = 0; i < num_input_nodes; i++)
  {
    // 入力名を取得
    // Ort::Session::GetInputNameは非推奨になったため、GetInputNameAllocatedを使用
    Ort::AllocatedStringPtr name_output = m_session->GetInputNameAllocated(i, allocator);
    input_node_names[i] = name_output.get();

    // 入力の型情報を取得
    Ort::TypeInfo type_info = m_session->GetInputTypeInfo(i);
    auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    input_node_types[i] = tensor_info.GetElementType();
    input_node_dims[i] = tensor_info.GetShape();

    std::cout << "  入力 " << i << ":" << std::endl;
    std::cout << "    名前: " << input_node_names[i] << std::endl;
    std::cout << "    型: " << DataTypeToString(input_node_types[i]) << std::endl;
    std::cout << "    形状: " << ShapeToString(input_node_dims[i]) << std::endl;
    std::cout << "----------------------------------" << std::endl;
  }

  // 7. 出力情報の取得
  size_t num_output_nodes = m_session->GetOutputCount();
  std::vector<std::string> output_node_names(num_output_nodes);
  std::vector<std::vector<int64_t>> output_node_dims(num_output_nodes);
  std::vector<ONNXTensorElementDataType> output_node_types(num_output_nodes);

  std::cout << "\n出力情報 (" << num_output_nodes << "個):" << std::endl;
  for (size_t i = 0; i < num_output_nodes; i++)
  {
    // 出力名を取得
    Ort::AllocatedStringPtr name_output = m_session->GetOutputNameAllocated(i, allocator);
    output_node_names[i] = name_output.get();

    // 出力の型情報を取得
    Ort::TypeInfo type_info = m_session->GetOutputTypeInfo(i);
    auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    output_node_types[i] = tensor_info.GetElementType();
    output_node_dims[i] = tensor_info.GetShape();

    std::cout << "  出力 " << i << ":" << std::endl;
    std::cout << "    名前: " << output_node_names[i] << std::endl;
    std::cout << "    型: " << DataTypeToString(output_node_types[i]) << std::endl;
    std::cout << "    形状: " << ShapeToString(output_node_dims[i]) << std::endl;
    std::cout << "----------------------------------" << std::endl;
  }
}

// テンソルの形状を文字列に変換するヘルパー関数
std::string SuperPointTest::ShapeToString(const std::vector<int64_t>& shape)
{
  if (shape.empty())
  {
    return "[]";
  }
  std::string str = "[";
  for (size_t i = 0; i < shape.size(); ++i)
  {
    str += std::to_string(shape[i]);
    if (i < shape.size() - 1)
    {
      str += ", ";
    }
  }
  str += "]";
  return str;
}

// ONNXTensorElementDataTypeを文字列に変換するヘルパー関数
const char* SuperPointTest::DataTypeToString(ONNXTensorElementDataType type)
{
  switch (type)
  {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED: return "Undefined";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return "Float";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return "UInt8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return "Int8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: return "UInt16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: return "Int16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return "Int32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return "Int64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING: return "String";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return "Bool";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return "Float16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return "Double";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: return "UInt32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: return "UInt64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64: return "Complex64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128: return "Complex128";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16: return "BFloat16";
    default: return "Unknown";
  }
}

void SuperPointTest::DrawResult(const std::array<cv::cuda::GpuMat, 2> &inImg_, const std::array<cv::cuda::GpuMat, 2> &inKey_, const bool lineFlag_, cv::Mat &out_)
{
  cv::Mat in1_, in2_, key1_, key2_;
  inImg_[0].download(in1_);
  inImg_[1].download(in2_);
  inKey_[0].download(key1_);
  inKey_[1].download(key2_);

  out_ = cv::Mat::zeros(cv::Size(in1_.size().width*2, in1_.size().height), CV_8UC3);

  for(int h = 0; h < out_.size().height; h++)
  {
    cv::Vec3b *outPtr_ = out_.ptr<cv::Vec3b>(h);
    cv::Vec3b *inPtr1_ = in1_.ptr<cv::Vec3b>(h);
    cv::Vec3b *inPtr2_ = in2_.ptr<cv::Vec3b>(h);

    for(int w = 0; w < in1_.size().width; w++)
    {
      outPtr_[w] = inPtr1_[w];
      outPtr_[w+in1_.size().width] = inPtr2_[w];
    }
  }

  for(int a = 0; a < key1_.size().height; a++)
  {
    cv::Point2i key1Tmp_, key2Tmp_;

    cv::Vec2s *key1Ptr_ = key1_.ptr<cv::Vec2s>(a);
    cv::Vec2s *key2Ptr_ = key2_.ptr<cv::Vec2s>(a);

    key1Tmp_.x = key1Ptr_[0][0];
    key1Tmp_.y = key1Ptr_[0][1];
    key2Tmp_.x = key2Ptr_[0][0]+in1_.size().width;
    key2Tmp_.y = key2Ptr_[0][1];

    // std::cout << "key1Tmp_[" << a <<  "] = " << key1Tmp_.x << ", " << key1Tmp_.y << std::endl;
    // std::cout << "key2Tmp_[" << a <<  "] = " << key2Tmp_.x << ", " << key2Tmp_.y << std::endl;

    if(key1Tmp_.x < 0 || key1Tmp_.x > in1_.size().width || key1Tmp_.y < 0 || key1Tmp_.y > in1_.size().height)
    {
      continue;
    }

    if(lineFlag_)
    {
      cv::line(out_, key1Tmp_, key2Tmp_, cv::Scalar(255, 255, 0), 2, cv::LINE_AA);
    }
    cv::circle(out_, key1Tmp_, 3, cv::Scalar(0,0,255), -1, cv::LINE_AA);
    cv::circle(out_, key2Tmp_, 3, cv::Scalar(0,0,255), -1, cv::LINE_AA);
  }
}

int main(int argc, char **argv)
{
  ros::init(argc, argv, "superpoint_test");
  // SuperPointTest SuperPointTest("/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/superpoint_320_n512.onnx", cv::Size(480, 480));
  SuperPointTest SuperPointTest("/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/superpoint_240_n256.onnx", cv::Size(240, 240));
  std::string img1_ = "/home/nir-docker/catkin_ws/src/nir_vr_stereo_camera/fisheye_movement_data/input/4cam1.png";
  std::string img2_ = "/home/nir-docker/catkin_ws/src/nir_vr_stereo_camera/fisheye_movement_data/input/4cam4.png";
  SuperPointTest.Run(img1_, img2_);
  return 0;
}