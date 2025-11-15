#include <iostream>
#include <vector>
#include <string>
#include <numeric>
#include <chrono>
#include <fstream> // For profiling output analysis (optional)
// #include <nlohmann/json.hpp> // Optional: for parsing profiling JSON

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <onnxruntime_c_api.h>

// Helper function for SuperPoint preprocessing
// Converts a cv::Mat (BGR, uint8) to a flat float vector (Grayscale, CHW format)
std::vector<float> preprocess_superpoint(const cv::Mat& image, int target_height, int target_width)
{
  cv::Mat resized_image;
  cv::resize(image, resized_image, cv::Size(target_width, target_height));

  cv::Mat gray_image_float;
  gray_image_float.create(resized_image.rows, resized_image.cols, CV_32FC1);

  for (int r = 0; r < resized_image.rows; ++r)
  {
    for (int c = 0; c < resized_image.cols; ++c)
    {
      cv::Vec3b pixel = resized_image.at<cv::Vec3b>(r, c);
      // BGR order in OpenCV
      float blue = static_cast<float>(pixel[0]);
      float green = static_cast<float>(pixel[1]);
      float red = static_cast<float>(pixel[2]);
      // Apply weights and normalize
      gray_image_float.at<float>(r, c) = (0.299f * red + 0.587f * green + 0.114f * blue) / 255.0f;
    }
  }

  // Create flat vector in CHW format (C=1)
  std::vector<float> processed_data(1 * target_height * target_width);
  memcpy(processed_data.data(), gray_image_float.ptr<float>(0), target_height * target_width * sizeof(float));

  return processed_data;
}

bool visualizeMatches(
  const std::vector<cv::Mat>& raw_images,
  const std::vector<Ort::Value>& output_tensors,
  const std::string* output_path = nullptr
)
{
  // 出力テンソルの数をチェック
  if (output_tensors.empty() || output_tensors.size() != 3)
  {
    std::cerr << "Error: Expected 3 output tensors, but received " << output_tensors.size() << std::endl;
    return false;
  }

  // テンソルを取得
  const Ort::Value& keypoints_tensor = output_tensors[0];
  const Ort::Value& matches_tensor = output_tensors[1];
  const Ort::Value& mscores_tensor = output_tensors[2];

  // テンソルの情報を取得
  Ort::TensorTypeAndShapeInfo keypoints_info = keypoints_tensor.GetTensorTypeAndShapeInfo();
  std::vector<int64_t> keypoints_shape = keypoints_info.GetShape();
  
  // dynamo.pyに合わせてデータ型を確認し、適切に処理
  ONNXTensorElementDataType keypoints_type = keypoints_info.GetElementType();
  const int64_t* keypoints_data = nullptr;
  
  // データ型に応じてポインタを取得
  if (keypoints_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
  {
    keypoints_data = keypoints_tensor.GetTensorData<int64_t>();
  } 
  else
  {
    std::cerr << "Unsupported keypoints data type: " << keypoints_type << std::endl;
    return false;
  }

  // matches_tensorとmscores_tensorも同様に処理
  Ort::TensorTypeAndShapeInfo matches_info = matches_tensor.GetTensorTypeAndShapeInfo();
  std::vector<int64_t> matches_shape = matches_info.GetShape();
  
  ONNXTensorElementDataType matches_type = matches_info.GetElementType();
  const int64_t* matches_data = nullptr;
  
  if(matches_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
  {
    matches_data = matches_tensor.GetTensorData<int64_t>();
  }
  else
  {
    std::cerr << "Unsupported matches data type: " << matches_type << std::endl;
    return false;
  }

  Ort::TensorTypeAndShapeInfo mscores_info = mscores_tensor.GetTensorTypeAndShapeInfo();
  std::vector<int64_t> mscores_shape = mscores_info.GetShape();
  const float* mscores_data = mscores_tensor.GetTensorData<float>();

  // 形状情報の整合性をチェック
  if (keypoints_shape.size() != 3 || 
      matches_shape.size() != 2 ||
      mscores_shape.size() != 1 ||
      keypoints_shape[0] != 2 ||
      keypoints_shape[2] != 2 ||
      matches_shape[1] != 3) {
      std::cerr << "Unexpected tensor shapes." << std::endl;
      return false;
  }

  // キーポイント数とマッチング数を取得
  size_t num_kpts_per_image = static_cast<size_t>(keypoints_shape[1]);
  size_t num_matches = static_cast<size_t>(matches_shape[0]);

  // キーポイントをOpenCVのKeyPoint形式に変換
  std::vector<cv::KeyPoint> keypoints0, keypoints1;
  keypoints0.reserve(num_kpts_per_image);
  keypoints1.reserve(num_kpts_per_image);

  // dynamo.pyの動作をよく観察し、適切なデータアクセスを行う
  for (size_t i = 0; i < num_kpts_per_image; ++i)
  {
    // 画像0のキーポイント
    float x0 = static_cast<float>(keypoints_data[i * 2]);
    float y0 = static_cast<float>(keypoints_data[i * 2 + 1]);
    keypoints0.emplace_back(cv::Point2f(x0, y0), 1.0f);
    
    // 画像1のキーポイント
    float x1 = static_cast<float>(keypoints_data[(num_kpts_per_image + i) * 2]);
    float y1 = static_cast<float>(keypoints_data[(num_kpts_per_image + i) * 2 + 1]);
    keypoints1.emplace_back(cv::Point2f(x1, y1), 1.0f);
  }

  // dynamo.pyのコードに合わせてマッチングを抽出
  // viz.plot_matches(keypoints[0][matches[..., 1]], keypoints[1][matches[..., 2]], color="lime", lw=0.2)
  std::vector<cv::DMatch> matches;
  matches.reserve(num_matches);

  for (size_t i = 0; i < num_matches; ++i)
  {
    // dynamo.pyでは matches[..., 1]と matches[..., 2]を使用
    int64_t idx1 = matches_data[i * 3 + 1]; // keypoints[0]用のインデックス
    int64_t idx2 = matches_data[i * 3 + 2]; // keypoints[1]用のインデックス
    float score = mscores_data[i];
    
    // インデックスの有効性チェック
    if (idx1 >= 0 && idx2 >= 0 && 
        static_cast<size_t>(idx1) < keypoints0.size() && 
        static_cast<size_t>(idx2) < keypoints1.size())
    {
      // OpenCVのDMatchはqueryIdx, trainIdx, distanceの順
      matches.emplace_back(static_cast<int>(idx1), static_cast<int>(idx2), score);
    }
  }

  // マッチングの描画
  cv::Mat visualization;
  cv::Scalar matchColor = cv::Scalar(0, 255, 0); // 緑色 (lime)

  // dynamo.pyの細い線幅(lw=0.2)を近似で表現
  // cv::drawMatchesで直接線の太さを指定できないため、薄い緑を使用して見た目を近づける
  cv::drawMatches(
      raw_images[0], keypoints0,
      raw_images[1], keypoints1,
      matches, visualization,
      matchColor, cv::Scalar::all(-1),
      std::vector<char>(), // マスクなし
      cv::DrawMatchesFlags::DEFAULT // デフォルトフラグ
  );

  // 出力処理
  if (output_path == nullptr)
  {
    cv::imshow("Feature Matches", visualization);
    cv::waitKey(0);
  } 
  else
  {
    cv::imwrite(*output_path, visualization);
  }

  return true;
}

void run_superpoint_fp16_inference(
    const std::string& model_path,
    const cv::Mat& left_image,
    const cv::Mat& right_image,
    int height,
    int width,
    bool profile)
{
  // --- Preprocessing ---
  std::vector<float> left_processed = preprocess_superpoint(left_image, height, width);
  std::vector<float> right_processed = preprocess_superpoint(right_image, height, width);

  // Combine into a single batch
  std::vector<float> input_tensor_values;
  input_tensor_values.reserve(left_processed.size() + right_processed.size());
  input_tensor_values.insert(input_tensor_values.end(), left_processed.begin(), left_processed.end());
  input_tensor_values.insert(input_tensor_values.end(), right_processed.begin(), right_processed.end());

  // --- ONNX Runtime Setup ---
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "LightGlueInference");
  Ort::SessionOptions session_options;
  session_options.SetIntraOpNumThreads(1); // Example setting

  // std::string profile_file_prefix = "lightglue_profile";

  // if (profile)
  // {
  //   session_options.EnableProfiling(profile_file_prefix.c_str());
  // }

  // Configure TensorRT provider (V1) with FP16 enabled
  OrtTensorRTProviderOptions trt_options{}; // Use V1 struct
  // Note: Member names might differ slightly in V1. Check onnxruntime_c_api.h if needed.
  // Common V1 options (adjust if necessary based on your ORT version's header):
  // trt_options.device_id = 0; // Usually defaults to 0
  trt_options.trt_fp16_enable = 1; // Enable FP16
  trt_options.trt_engine_cache_enable = 1;
  trt_options.trt_engine_cache_path = "/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/.trtcache_engines_cpp"; // Ensure this directory exists
  // trt_options.trt_timing_cache_enable = 1; // Timing cache might be named differently or part of V2
  // trt_options.trt_timing_cache_path = "weights/.trtcache_timings_cpp"; // Timing cache might be named differently or part of V2
  // Add other TensorRT V1 options if needed

  try
  {
    // Use V1 Append function
    session_options.AppendExecutionProvider_TensorRT(trt_options);
    // TensorRT requires CUDA, so add CUDA provider as well
    OrtCUDAProviderOptions cuda_options{};
    // Configure CUDA options if necessary (e.g., device_id)
    // cuda_options.device_id = 0; // Ensure consistency if setting device_id in both
    session_options.AppendExecutionProvider_CUDA(cuda_options);
    std::cout << "Using TensorRT (V1 options, FP16) and CUDA execution providers." << std::endl;
  }
  catch (const Ort::Exception& e)
  {
    std::cerr << "Error setting up TensorRT/CUDA providers: " << e.what() << std::endl;
    std::cerr << "Falling back to CPU provider." << std::endl;
    // Fallback or handle error appropriately
    // For simplicity, we might just exit or use CPU
    // session_options.AppendExecutionProvider_CPU(0); // Example fallback
    return; // Exit if GPU setup fails
  }


  // --- Create Session ---
  Ort::Session session(env, model_path.c_str(), session_options);
  Ort::AllocatorWithDefaultOptions allocator;

  // --- Prepare Input Tensor ---
  std::vector<int64_t> input_node_dims = {2, 1, static_cast<int64_t>(height), static_cast<int64_t>(width)}; // Batch=2, Channel=1, H, W
  size_t input_tensor_size = input_tensor_values.size();

  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_tensor_values.data(), input_tensor_size, input_node_dims.data(), input_node_dims.size());

  // --- Define Input/Output Names ---
  // These names must match the names in the ONNX model
  // Use a tool like Netron to inspect your model and find the correct names
  const char* input_node_names[] = {"images"}; // Adjust if your model uses a different name
  const char* output_node_names[] = {"keypoints", "matches", "mscores"}; // Adjust if needed

  // --- Run Inference ---
  std::cout << "Running inference..." << std::endl;
  std::vector<Ort::Value> output_tensors;
  int num_runs = profile ? 100 : 1; // Match Python script's profiling loop count

  auto start_time = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < num_runs; ++i)
  {
    output_tensors = session.Run(Ort::RunOptions{nullptr}, input_node_names, &input_tensor, 1, output_node_names, 3);
  }
  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

  std::cout << "Inference finished." << std::endl;

  if (num_runs > 1)
  {
    std::cout << "Total time for " << num_runs << " runs: " << duration.count() << " ms" << std::endl;
    std::cout << "Average inference time: " << static_cast<double>(duration.count()) / num_runs << " ms" << std::endl;
  }


  // --- Process Outputs (Example: Print shapes) ---
  if (!output_tensors.empty())
  {
    // Keypoints
    Ort::Value& keypoints_tensor = output_tensors[0];
    Ort::TensorTypeAndShapeInfo keypoints_info = keypoints_tensor.GetTensorTypeAndShapeInfo();
    std::vector<int64_t> keypoints_shape = keypoints_info.GetShape();
    std::cout << "Keypoints shape: [";
    for (size_t i = 0; i < keypoints_shape.size(); ++i) std::cout << keypoints_shape[i] << (i == keypoints_shape.size() - 1 ? "" : ", ");
    std::cout << "]" << std::endl;
    std::cout << "Keypoints type: " << keypoints_info.GetElementType() << std::endl;

    // Matches
    Ort::Value& matches_tensor = output_tensors[1];
    Ort::TensorTypeAndShapeInfo matches_info = matches_tensor.GetTensorTypeAndShapeInfo();
    std::vector<int64_t> matches_shape = matches_info.GetShape();
    std::cout << "Matches shape: [";
    for (size_t i = 0; i < matches_shape.size(); ++i) std::cout << matches_shape[i] << (i == matches_shape.size() - 1 ? "" : ", ");
    std::cout << "]" << std::endl;
    std::cout << "Matches type: " << matches_info.GetElementType() << std::endl;

    // Match Scores
    Ort::Value& mscores_tensor = output_tensors[2];
    Ort::TensorTypeAndShapeInfo mscores_info = mscores_tensor.GetTensorTypeAndShapeInfo();
    std::vector<int64_t> mscores_shape = mscores_info.GetShape();
    std::cout << "Match Scores shape: [";
    for (size_t i = 0; i < mscores_shape.size(); ++i) std::cout << mscores_shape[i] << (i == mscores_shape.size() - 1 ? "" : ", ");
    std::cout << "]" << std::endl;
    std::cout << "Match Scores type: " << mscores_info.GetElementType() << std::endl;

    std::cout << "Draw keypoints and matches..." << std::endl;
    std::string output_path = "/home/nir-docker/catkin_ws/src/lightglue_onnx/assets/output_image.png";
    if(!visualizeMatches({left_image, right_image}, output_tensors, &output_path))
    {
      
      std::cerr << "Error visualizing matches." << std::endl;
      return; // Exit if visualization fails
    }

    std::cout << "Finish Output"  << std::endl;
  }
}

// Example Usage (replace with your actual image loading and paths)
int main()
{
  std::string model_path = "/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/test_model_512.onnx"; // Or .engine if pre-built
  std::string left_img_path = "/home/nir-docker/catkin_ws/src/lightglue_onnx/assets/sacre_coeur1_512.jpg";
  std::string right_img_path = "/home/nir-docker/catkin_ws/src/lightglue_onnx/assets/sacre_coeur2_512.jpg";
  int height = 512; // Example height
  int width = 512;  // Example width
  bool profile = true;

  cv::Mat left_image, right_image;
  cv::resize(cv::imread(left_img_path, cv::IMREAD_COLOR), left_image, cv::Size(width, height));
  cv::resize(cv::imread(right_img_path, cv::IMREAD_COLOR), right_image, cv::Size(width, height));

  if (left_image.empty() || right_image.empty())
  {
    std::cerr << "Error loading images!" << std::endl;
    return -1;
  }

  try
  {
    run_superpoint_fp16_inference(model_path, left_image, right_image, height, width, profile);
  } 
  catch (const Ort::Exception& e)
  {
    std::cerr << "ONNX Runtime exception: " << e.what() << std::endl;
    return -1;
  }
  catch (const std::exception& e)
  {
    std::cerr << "Standard exception: " << e.what() << std::endl;
    return -1;
  }

  return 0;
}