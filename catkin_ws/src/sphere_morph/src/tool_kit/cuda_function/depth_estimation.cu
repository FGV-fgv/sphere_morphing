#include "sphere_morph/cuda_function/depth_estimation.cuh"

#include <opencv2/cudev.hpp>
#include <opencv2/cudaarithm.hpp>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda/std/array>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <cub/cub.cuh>

namespace DepthEstimation
{
  static const int MAX_INSTANCES_NUM = 16;

  __constant__ short w_imgSize[MAX_INSTANCES_NUM][2];

  __constant__ float w_camBaseLength[MAX_INSTANCES_NUM];

  __constant__ short w_featureNum[MAX_INSTANCES_NUM];

  __constant__ float w_validFOV[MAX_INSTANCES_NUM];

  __device__ float w_adaptiveDepth[MAX_INSTANCES_NUM];

  __constant__ int w_depthNum[MAX_INSTANCES_NUM];

  __constant__ float w_depthMAX[MAX_INSTANCES_NUM];

  static double w_depthMAXHost[MAX_INSTANCES_NUM];


  // インスタンス管理用のグローバル変数
  static int w_nextInstanceId = 0;
  static std::mutex w_instanceMutex;

  // インスタンスIDを取得する関数
  int GetInstanceID()
  {
    std::lock_guard<std::mutex> lock(w_instanceMutex);
    if(w_nextInstanceId >= MAX_INSTANCES_NUM)
    {
      throw std::runtime_error("Maximum number of instances exceeded");
    }
    return w_nextInstanceId++;
  }

  void SetParams(const int &instanceId_, const cv::Size &imgSize_, const float &camBaseLength_, const int &featureNum_, const double &validFOV_, const int &depthNum_, const double &depthMax_)
  {
    if (instanceId_ < 0 || instanceId_ >= MAX_INSTANCES_NUM)
    {
      throw std::out_of_range("Instance ID is out of range.");
    }

    cudaMemcpyToSymbol(w_camBaseLength, &camBaseLength_, sizeof(float), instanceId_*sizeof(float));

    // Copy image size to constant memory
    short imgSizeTmp_[2];
    imgSizeTmp_[0] = (short)imgSize_.width;
    imgSizeTmp_[1] = (short)imgSize_.height;
    cudaMemcpyToSymbol(w_imgSize, imgSizeTmp_, 2*sizeof(short), instanceId_*2*sizeof(short));

    float camBaseLengthTmp_[1];
    camBaseLengthTmp_[0] = camBaseLength_;
    cudaMemcpyToSymbol(w_camBaseLength, camBaseLengthTmp_, sizeof(float), instanceId_*sizeof(float));

    short featureNumTmp_[1] = {(short)featureNum_};
    cudaMemcpyToSymbol(w_featureNum, featureNumTmp_, sizeof(short), instanceId_*sizeof(short));

    float validFOVTmp_[1] = {(float)validFOV_*M_PI/180.0f};
    cudaMemcpyToSymbol(w_validFOV, validFOVTmp_, sizeof(float), instanceId_*sizeof(float));

    int depthNumTmp_[1] = {depthNum_};
    cudaMemcpyToSymbol(w_depthNum, depthNumTmp_, sizeof(int), instanceId_*sizeof(int));

    float depthMaxTmp_[1] = {(float)depthMax_};
    cudaMemcpyToSymbol(w_depthMAX, depthMaxTmp_, sizeof(float), instanceId_*sizeof(float));

    w_depthMAXHost[instanceId_] = depthMax_;
  }

  __global__ void EstimateDepth(const int instanceID_,
                                const cv::cuda::PtrStep<short2> keyPts1_, 
                                const cv::cuda::PtrStep<short2> keyPts2_, 
                                const cv::cuda::PtrStep<float> phiMat1_, 
                                const cv::cuda::PtrStep<float> thetaMat1_, 
                                const cv::cuda::PtrStep<float> phiMat2_,
                                const cv::cuda::PtrStep<float> thetaMat2_,
                                const double ratio_,
                                cv::cuda::PtrStep<float> out1_,
                                cv::cuda::PtrStep<float> out2_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_ < 0 || w_featureNum[instanceID_] <= idx_) 
    {
      return;
    }

    short2 keyPix1_, keyPix2_;
    keyPix1_ = keyPts1_(idx_, 0);
    keyPix2_ = keyPts2_(idx_, 0);

    if(keyPix1_.x < 0 || keyPix1_.y < 0 || keyPix1_.x >= w_imgSize[instanceID_][0] || keyPix1_.y >= w_imgSize[instanceID_][1] ||
      keyPix2_.x < 0 || keyPix2_.y < 0 || keyPix2_.x >= w_imgSize[instanceID_][0] || keyPix2_.y >= w_imgSize[instanceID_][1])
    {
      out1_(idx_, 0) = -1;
      out2_(idx_, 0) = -1;
      return;
    }

    const float phi1_ = phiMat1_(keyPix1_.y, keyPix1_.x);
    const float theta1_ = thetaMat1_(keyPix1_.y, keyPix1_.x);
    const float phi2_ = phiMat2_(keyPix2_.y, keyPix2_.x);
    const float theta2_ = thetaMat2_(keyPix2_.y, keyPix2_.x);

    // 正しい球面座標から3D方向ベクトルへの変換
    // phi: 極角（Z軸からの角度）、theta: 方位角（XY平面での角度）
    float3 ray1_, ray2_;
    ray1_.x = __fmul_rn(__sinf(phi1_), __cosf(theta1_));
    ray1_.y = __fmul_rn(__sinf(phi1_), __sinf(theta1_));
    ray1_.z = __cosf(phi1_);

    ray2_.x = __fmul_rn(__sinf(phi2_), __cosf(theta2_));
    ray2_.y = __fmul_rn(__sinf(phi2_), __sinf(theta2_));
    ray2_.z = __cosf(phi2_);

    // カメラ位置
    // カメラ1: 原点 (0, 0, 0)
    // カメラ2: (baseline, 0, 0) - X軸に沿って配置
    const float3 cam1_pos = make_float3(0.0f, 0.0f, 0.0f);
    const float3 cam2_pos = make_float3(w_camBaseLength[instanceID_], 0.0f, 0.0f);

    // 最小二乗法による3D点の推定
    // 2つの光線の最接近点を求める
    float3 w = make_float3(__fsub_rn(cam1_pos.x, cam2_pos.x), 
                          __fsub_rn(cam1_pos.y, cam2_pos.y), 
                          __fsub_rn(cam1_pos.z, cam2_pos.z));
    
    float a = __fmaf_rn(ray1_.x, ray1_.x, __fmaf_rn(ray1_.y, ray1_.y, __fmul_rn(ray1_.z, ray1_.z)));  // |ray1|^2 = 1
    float b = __fmaf_rn(ray1_.x, ray2_.x, __fmaf_rn(ray1_.y, ray2_.y, __fmul_rn(ray1_.z, ray2_.z)));  // ray1 · ray2
    float c = __fmaf_rn(ray2_.x, ray2_.x, __fmaf_rn(ray2_.y, ray2_.y, __fmul_rn(ray2_.z, ray2_.z)));  // |ray2|^2 = 1
    float d = __fmaf_rn(ray1_.x, w.x, __fmaf_rn(ray1_.y, w.y, __fmul_rn(ray1_.z, w.z)));              // ray1 · w
    float e = __fmaf_rn(ray2_.x, w.x, __fmaf_rn(ray2_.y, w.y, __fmul_rn(ray2_.z, w.z)));              // ray2 · w

    float denom = __fmaf_rn(a, c, __fmul_rn(-b, b));

    // 光線が平行に近い場合
    if (fabsf(denom) < 1e-6f)
    {
      out1_(idx_, 0) = -1;
      out2_(idx_, 0) = -1;
      return;
    }
    
    float t1 = __fdiv_rn(__fmaf_rn(b, e, __fmul_rn(- c, d)), denom);
    float t2 = __fdiv_rn(__fmaf_rn(a, e, __fmul_rn(-b, d)), denom);

    // 負の深度はカメラの後ろなので除外
    if (t1 <= 0.0f || t2 <= 0.0f)
    {
      out1_(idx_, 0) = -1;
      out2_(idx_, 0) = -1;
      return;
    }
    
    // 3D点の計算（2つの最接近点の中点）
    float3 p1 = make_float3(__fmaf_rn(ray1_.x, t1, cam1_pos.x),
                            __fmaf_rn(ray1_.y, t1, cam1_pos.y),
                            __fmaf_rn(ray1_.z, t1, cam1_pos.z));

    float3 p2 = make_float3(__fmaf_rn(ray2_.x, t2, cam2_pos.x),
                            __fmaf_rn(ray2_.y, t2, cam2_pos.y),
                            __fmaf_rn(ray2_.z, t2, cam2_pos.z));

    float3 midpoint = make_float3(__fmul_rn(__fadd_rn(p1.x, p2.x), 0.5f),
                                  __fmul_rn(__fadd_rn(p1.y, p2.y), 0.5f),
                                  __fmul_rn(__fadd_rn(p1.z, p2.z), 0.5f));

    // 深度は3D点までの距離（カメラ1から）
    float depth1_ = sqrtf(__fmaf_rn(midpoint.x, midpoint.x, __fmaf_rn(midpoint.y, midpoint.y, __fmul_rn(midpoint.z, midpoint.z))));
    // 深度は3D点までの距離（カメラ2から）
    float depth2_ = sqrtf(__fmaf_rn(__fsub_rn(midpoint.x, cam2_pos.x), __fsub_rn(midpoint.x, cam2_pos.x), __fmaf_rn(midpoint.y, midpoint.y, __fmul_rn(midpoint.z, midpoint.z))));

    // 再投影誤差のチェック（オプション）
    float3 diff = make_float3(__fsub_rn(p1.x, p2.x), __fsub_rn(p1.y, p2.y), __fsub_rn(p1.z, p2.z));
    float error = sqrtf(__fmaf_rn(diff.x, diff.x, __fmaf_rn(diff.y, diff.y, __fmul_rn(diff.z, diff.z))));
    
    // エラーが大きすぎる場合は無効
    if (error > w_camBaseLength[instanceID_])  // ベースラインの10%以上のエラー
    {
      out1_(idx_, 0) = -1;
      out2_(idx_, 0) = -1;
      return;
    }

    if(0 <= ratio_ && ratio_ <= 1.0f)
    {
      const float3 camMid_pos = make_float3(w_camBaseLength[instanceID_]*ratio_, 0.0f, 0.0f);

      // float vFOV_ = atan2f(__pow(__fsub_rn(midpoint.y, camMid_pos.y),2)+__pow(__fsub_rn(midpoint.x, camMid_pos.x),2), midpoint.z)*2.0f;
      float vFOV_ = atan2f(abs(__fsub_rn(midpoint.x, camMid_pos.x)), midpoint.z)*2.0f;
      float hFOV_ = atan2f(abs(__fsub_rn(midpoint.y, camMid_pos.y)), midpoint.z)*2.0f;

      if(vFOV_ > w_validFOV[instanceID_] || hFOV_ > w_validFOV[instanceID_])
      {
        out1_(idx_, 0) = -1;
        out2_(idx_, 0) = -1;
        return;
      }
    }
    
    out1_(idx_, 0) = depth1_;
    out2_(idx_, 0) = depth2_;
  }

  void LaunchEstimateDepth(const int &instanceID_,
                           const std::array<cv::cuda::GpuMat, 2> &keyPts_,
                           const std::array<cv::cuda::GpuMat, 2> &phiThetaMat1_, 
                           const std::array<cv::cuda::GpuMat, 2> &phiThetaMat2_,
                           const double &ratio_,
                           cv::cuda::GpuMat &out1_,
                           cv::cuda::GpuMat &out2_,
                           cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(keyPts_[0].rows, blockSize_);

    out1_.setTo(-1, stream_);  // 初期化
    out2_.setTo(-1, stream_);  // 初期化
    EstimateDepth<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, keyPts_[0], keyPts_[1], phiThetaMat1_[0], phiThetaMat1_[1], phiThetaMat2_[0], phiThetaMat2_[1], ratio_, out1_, out2_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  void LaunchEstimateDepth(const int &instanceID_,
                           const cv::cuda::GpuMat &keyPts1_,
                           const cv::cuda::GpuMat &keyPts2_,
                           const std::array<cv::cuda::GpuMat, 2> &phiThetaMat1_, 
                           const std::array<cv::cuda::GpuMat, 2> &phiThetaMat2_,
                           const double &ratio_,
                           cv::cuda::GpuMat &out1_,
                           cv::cuda::GpuMat &out2_,
                           cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(keyPts1_.rows, blockSize_);

    out1_.setTo(-1, stream_);  // 初期化
    out2_.setTo(-1, stream_);  // 初期化
    EstimateDepth<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, keyPts1_, keyPts2_, phiThetaMat1_[0], phiThetaMat1_[1], phiThetaMat2_[0], phiThetaMat2_[1], ratio_, out1_, out2_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void KeyDepthThreshold(const int instanceID_,
                                    const cv::cuda::PtrStep<short2> keyPts1_, 
                                    const cv::cuda::PtrStep<short2> keyPts2_, 
                                    const cv::cuda::PtrStep<float> depth_, 
                                    const double minDepth_,
                                    const double maxDepth_,
                                    cv::cuda::PtrStep<short2> outKey1_, 
                                    cv::cuda::PtrStep<short2> outKey2_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_ < 0 || w_featureNum[instanceID_] <= idx_) 
    {
      return;  // 範囲外のスレッドは何もしない
    }

    float depthPix_ = depth_(idx_, 0);

    if(depthPix_ < minDepth_ || depthPix_ > maxDepth_)
    {
      outKey1_(idx_, 0).x = -1;  // 無効なピクセルは-1を設定
      outKey1_(idx_, 0).y = -1;  // 無効なピクセルは-1を設定
      outKey2_(idx_, 0).x = -1;  // 無効なピクセルは-1を設定
      outKey2_(idx_, 0).y = -1;  // 無効なピクセルは-1を設定
      return;
    }
    outKey1_(idx_, 0) = keyPts1_(idx_, 0);
    outKey2_(idx_, 0) = keyPts2_(idx_, 0);
  }

  void LaunchKeyDepthThreshold(const int &instanceID_,
                               const std::array<cv::cuda::GpuMat, 2> &keyPts_,
                               const cv::cuda::GpuMat &depth_,
                               const double &minDepth_,
                               const double &maxDepth_,
                               std::array<cv::cuda::GpuMat, 2> &outKey_,
                               cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(keyPts_[0].rows, blockSize_);

    KeyDepthThreshold<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, keyPts_[0], keyPts_[1], depth_, minDepth_, maxDepth_, outKey_[0], outKey_[1]);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void EstimatePose(const int instanceID_,
                               const cv::cuda::PtrStep<short2> keyPts1_, 
                               const cv::cuda::PtrStep<short2> keyPts2_, 
                               const cv::cuda::PtrStep<float> phiMat1_, 
                               const cv::cuda::PtrStep<float> thetaMat1_, 
                               const cv::cuda::PtrStep<float> phiMat2_,
                               const cv::cuda::PtrStep<float> thetaMat2_,
                               const double ratio_,
                               cv::cuda::PtrStep<float3> out_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_ < 0 || w_featureNum[instanceID_] <= idx_) 
    {
      return;
    }

    short2 keyPix1_, keyPix2_;
    keyPix1_ = keyPts1_(idx_, 0);
    keyPix2_ = keyPts2_(idx_, 0);

    if(keyPix1_.x < 0 || keyPix1_.y < 0 || keyPix1_.x >= w_imgSize[instanceID_][0] || keyPix1_.y >= w_imgSize[instanceID_][1] ||
      keyPix2_.x < 0 || keyPix2_.y < 0 || keyPix2_.x >= w_imgSize[instanceID_][0] || keyPix2_.y >= w_imgSize[instanceID_][1])
    {
      out_(idx_, 0).x = -1;
      out_(idx_, 0).y = -1;
      out_(idx_, 0).z = -1;
      return;
    }

    const float phi1_ = phiMat1_(keyPix1_.y, keyPix1_.x);
    const float theta1_ = thetaMat1_(keyPix1_.y, keyPix1_.x);
    const float phi2_ = phiMat2_(keyPix2_.y, keyPix2_.x);
    const float theta2_ = thetaMat2_(keyPix2_.y, keyPix2_.x);

    // 正しい球面座標から3D方向ベクトルへの変換
    // phi: 極角（Z軸からの角度）、theta: 方位角（XY平面での角度）
    float3 ray1_, ray2_;
    ray1_.x = __fmul_rn(__sinf(phi1_), __cosf(theta1_));
    ray1_.y = __fmul_rn(__sinf(phi1_), __sinf(theta1_));
    ray1_.z = __cosf(phi1_);

    ray2_.x = __fmul_rn(__sinf(phi2_), __cosf(theta2_));
    ray2_.y = __fmul_rn(__sinf(phi2_), __sinf(theta2_));
    ray2_.z = __cosf(phi2_);

    // カメラ位置
    // カメラ1: 原点 (0, 0, 0)
    // カメラ2: (baseline, 0, 0) - X軸に沿って配置
    const float3 cam1_pos = make_float3(0.0f, 0.0f, 0.0f);
    const float3 cam2_pos = make_float3(w_camBaseLength[instanceID_], 0.0f, 0.0f);

    // 最小二乗法による3D点の推定
    // 2つの光線の最接近点を求める
    float3 w = make_float3(__fsub_rn(cam1_pos.x, cam2_pos.x), __fsub_rn(cam1_pos.y, cam2_pos.y), __fsub_rn(cam1_pos.z, cam2_pos.z));
    
    float a = __fmaf_rn(ray1_.x, ray1_.x, __fmaf_rn(ray1_.y, ray1_.y, __fmul_rn(ray1_.z, ray1_.z)));  // |ray1|^2 = 1
    float b = __fmaf_rn(ray1_.x, ray2_.x, __fmaf_rn(ray1_.y, ray2_.y, __fmul_rn(ray1_.z, ray2_.z)));  // ray1 · ray2
    float c = __fmaf_rn(ray2_.x, ray2_.x, __fmaf_rn(ray2_.y, ray2_.y, __fmul_rn(ray2_.z, ray2_.z)));  // |ray2|^2 = 1
    float d = __fmaf_rn(ray1_.x, w.x, __fmaf_rn(ray1_.y, w.y, __fmul_rn(ray1_.z, w.z)));              // ray1 · w
    float e = __fmaf_rn(ray2_.x, w.x, __fmaf_rn(ray2_.y, w.y, __fmul_rn(ray2_.z, w.z)));              // ray2 · w

    float denom = __fmaf_rn(a, c, __fmul_rn(-b, b));

    // 光線が平行に近い場合
    if (fabsf(denom) < 1e-6f)
    {
      out_(idx_, 0).x = -1;
      out_(idx_, 0).y = -1;
      out_(idx_, 0).z = -1;
      return;
    }
    
    float t1 = __fdiv_rn(__fmaf_rn(b, e, __fmul_rn(- c, d)), denom);
    float t2 = __fdiv_rn(__fmaf_rn(a, e, __fmul_rn(-b, d)), denom);

    // 負の深度はカメラの後ろなので除外
    if (t1 <= 0.0f || t2 <= 0.0f)
    {
      out_(idx_, 0).x = -1;
      out_(idx_, 0).y = -1;
      out_(idx_, 0).z = -1;
      return;
    }
    
    // 3D点の計算（2つの最接近点の中点）
    float3 p1 = make_float3(__fmaf_rn(ray1_.x, t1, cam1_pos.x),
                            __fmaf_rn(ray1_.y, t1, cam1_pos.y),
                            __fmaf_rn(ray1_.z, t1, cam1_pos.z));

    float3 p2 = make_float3(__fmaf_rn(ray2_.x, t2, cam2_pos.x),
                            __fmaf_rn(ray2_.y, t2, cam2_pos.y),
                            __fmaf_rn(ray2_.z, t2, cam2_pos.z));

    float3 midpoint = make_float3(__fmul_rn(__fadd_rn(p1.x, p2.x), 0.5f),
                                  __fmul_rn(__fadd_rn(p1.y, p2.y), 0.5f),
                                  __fmul_rn(__fadd_rn(p1.z, p2.z), 0.5f));

    // 再投影誤差のチェック（オプション）
    float3 diff = make_float3(__fsub_rn(p1.x, p2.x), __fsub_rn(p1.y, p2.y), __fsub_rn(p1.z, p2.z));
    float error = sqrtf(__fmaf_rn(diff.x, diff.x, __fmaf_rn(diff.y, diff.y, __fmul_rn(diff.z, diff.z))));
    
    // エラーが大きすぎる場合は無効
    // ベースラインの10%以上のエラー
    if (error > w_camBaseLength[instanceID_])  
    {
      out_(idx_, 0).x = -1;
      out_(idx_, 0).y = -1;
      out_(idx_, 0).z = -1;
      return;
    }

    if(0 <= ratio_ && ratio_ <= 1.0f)
    {
      const float3 camMid_pos = make_float3(w_camBaseLength[instanceID_]*ratio_, 0.0f, 0.0f);

      // float vFOV_ = atan2f(__pow(__fsub_rn(midpoint.y, camMid_pos.y),2)+__pow(__fsub_rn(midpoint.x, camMid_pos.x),2), midpoint.z)*2.0f;
      float hFOV_ = atan2f(fabsf(__fsub_rn(midpoint.x, camMid_pos.x)), midpoint.z)*2.0f;
      float vFOV_ = atan2f(fabsf(__fsub_rn(midpoint.y, camMid_pos.y)), midpoint.z)*2.0f;

      if(vFOV_ > w_validFOV[instanceID_] || hFOV_ > w_validFOV[instanceID_])
      {
        out_(idx_, 0).x = -1;
        out_(idx_, 0).y = -1;
        out_(idx_, 0).z = -1;
        return;
      }
    }
    
    out_(idx_, 0).x = midpoint.x;
    out_(idx_, 0).y = midpoint.y;
    out_(idx_, 0).z = midpoint.z;
  }

  void LaunchEstimatePose(const int &instanceID_,
                          const cv::cuda::GpuMat &keyPts1_,
                          const cv::cuda::GpuMat &keyPts2_,
                          const std::array<cv::cuda::GpuMat, 2> &phiThetaMat1_, 
                          const std::array<cv::cuda::GpuMat, 2> &phiThetaMat2_,
                          const double &ratio_,
                          cv::cuda::GpuMat &out_,
                          cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(keyPts1_.rows, blockSize_);

    out_.setTo(-1, stream_);  // 初期化
    EstimatePose<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, keyPts1_, keyPts2_, phiThetaMat1_[0], phiThetaMat1_[1], phiThetaMat2_[0], phiThetaMat2_[1], ratio_, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void EstimateDepthPhiTheta(const int instanceID_,
                                        const cv::cuda::PtrStep<short2> keyPts1_, 
                                        const cv::cuda::PtrStep<short2> keyPts2_, 
                                        const cv::cuda::PtrStep<float> phiMat1_, 
                                        const cv::cuda::PtrStep<float> thetaMat1_, 
                                        const cv::cuda::PtrStep<float> phiMat2_,
                                        const cv::cuda::PtrStep<float> thetaMat2_,
                                        const double ratio_,
                                        cv::cuda::PtrStep<float3> out1_,
                                        cv::cuda::PtrStep<float3> out2_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_ < 0 || w_featureNum[instanceID_] <= idx_) 
    {
      return;
    }

    short2 keyPix1_, keyPix2_;
    keyPix1_ = keyPts1_(idx_, 0);
    keyPix2_ = keyPts2_(idx_, 0);

    if(keyPix1_.x < 0 || keyPix1_.y < 0 || keyPix1_.x >= w_imgSize[instanceID_][0] || keyPix1_.y >= w_imgSize[instanceID_][1] ||
      keyPix2_.x < 0 || keyPix2_.y < 0 || keyPix2_.x >= w_imgSize[instanceID_][0] || keyPix2_.y >= w_imgSize[instanceID_][1])
    {
      out1_(idx_, 0).x = -1;
      out1_(idx_, 0).y = -1;
      out1_(idx_, 0).z = -1;
      out2_(idx_, 0).x = -1;
      out2_(idx_, 0).y = -1;
      out2_(idx_, 0).z = -1;

      return;
    }

    const float phi1_ = phiMat1_(keyPix1_.y, keyPix1_.x);
    const float theta1_ = thetaMat1_(keyPix1_.y, keyPix1_.x);
    const float phi2_ = phiMat2_(keyPix2_.y, keyPix2_.x);
    const float theta2_ = thetaMat2_(keyPix2_.y, keyPix2_.x);

    // 正しい球面座標から3D方向ベクトルへの変換
    // phi: 極角（Z軸からの角度）、theta: 方位角（XY平面での角度）
    float3 ray1_, ray2_;
    ray1_.x = __fmul_rn(__sinf(phi1_), __cosf(theta1_));
    ray1_.y = __fmul_rn(__sinf(phi1_), __sinf(theta1_));
    ray1_.z = __cosf(phi1_);

    ray2_.x = __fmul_rn(__sinf(phi2_), __cosf(theta2_));
    ray2_.y = __fmul_rn(__sinf(phi2_), __sinf(theta2_));
    ray2_.z = __cosf(phi2_);

    // カメラ位置
    // カメラ1: 原点 (0, 0, 0)
    // カメラ2: (baseline, 0, 0) - X軸に沿って配置
    const float3 cam1_pos = make_float3(0.0f, 0.0f, 0.0f);
    const float3 cam2_pos = make_float3(w_camBaseLength[instanceID_], 0.0f, 0.0f);

    // 最小二乗法による3D点の推定
    // 2つの光線の最接近点を求める
    float3 w = make_float3(__fsub_rn(cam1_pos.x, cam2_pos.x), 
                          __fsub_rn(cam1_pos.y, cam2_pos.y), 
                          __fsub_rn(cam1_pos.z, cam2_pos.z));
    
    float a = __fmaf_rn(ray1_.x, ray1_.x, __fmaf_rn(ray1_.y, ray1_.y, __fmul_rn(ray1_.z, ray1_.z)));  // |ray1|^2 = 1
    float b = __fmaf_rn(ray1_.x, ray2_.x, __fmaf_rn(ray1_.y, ray2_.y, __fmul_rn(ray1_.z, ray2_.z)));  // ray1 · ray2
    float c = __fmaf_rn(ray2_.x, ray2_.x, __fmaf_rn(ray2_.y, ray2_.y, __fmul_rn(ray2_.z, ray2_.z)));  // |ray2|^2 = 1
    float d = __fmaf_rn(ray1_.x, w.x, __fmaf_rn(ray1_.y, w.y, __fmul_rn(ray1_.z, w.z)));              // ray1 · w
    float e = __fmaf_rn(ray2_.x, w.x, __fmaf_rn(ray2_.y, w.y, __fmul_rn(ray2_.z, w.z)));              // ray2 · w

    float denom = __fmaf_rn(a, c, __fmul_rn(-b, b));

    // 光線が平行に近い場合
    if (fabsf(denom) < 1e-6f)
    {
      out1_(idx_, 0).x = -1;
      out1_(idx_, 0).y = -1;
      out1_(idx_, 0).z = -1;
      out2_(idx_, 0).x = -1;
      out2_(idx_, 0).y = -1;
      out2_(idx_, 0).z = -1;

      return;
    }
    
    float t1 = __fdiv_rn(__fmaf_rn(b, e, __fmul_rn(- c, d)), denom);
    float t2 = __fdiv_rn(__fmaf_rn(a, e, __fmul_rn(-b, d)), denom);

    // 負の深度はカメラの後ろなので除外
    if (t1 <= 0.0f || t2 <= 0.0f)
    {
      out1_(idx_, 0).x = -1;
      out1_(idx_, 0).y = -1;
      out1_(idx_, 0).z = -1;
      out2_(idx_, 0).x = -1;
      out2_(idx_, 0).y = -1;
      out2_(idx_, 0).z = -1;

      return;
    }
    
    // 3D点の計算（2つの最接近点の中点）
    float3 p1 = make_float3(__fmaf_rn(ray1_.x, t1, cam1_pos.x),
                            __fmaf_rn(ray1_.y, t1, cam1_pos.y),
                            __fmaf_rn(ray1_.z, t1, cam1_pos.z));

    float3 p2 = make_float3(__fmaf_rn(ray2_.x, t2, cam2_pos.x),
                            __fmaf_rn(ray2_.y, t2, cam2_pos.y),
                            __fmaf_rn(ray2_.z, t2, cam2_pos.z));

    float3 midpoint = make_float3(__fmul_rn(__fadd_rn(p1.x, p2.x), 0.5f),
                                  __fmul_rn(__fadd_rn(p1.y, p2.y), 0.5f),
                                  __fmul_rn(__fadd_rn(p1.z, p2.z), 0.5f));

    // 深度は3D点までの距離（カメラ1から）
    float depth1_ = sqrtf(__fmaf_rn(midpoint.x, midpoint.x, __fmaf_rn(midpoint.y, midpoint.y, __fmul_rn(midpoint.z, midpoint.z))));
    // 深度は3D点までの距離（カメラ2から）
    float depth2_ = sqrtf(__fmaf_rn(__fsub_rn(midpoint.x, cam2_pos.x), __fsub_rn(midpoint.x, cam2_pos.x), __fmaf_rn(midpoint.y, midpoint.y, __fmul_rn(midpoint.z, midpoint.z))));

    // 再投影誤差のチェック（オプション）
    float3 diff = make_float3(__fsub_rn(p1.x, p2.x), __fsub_rn(p1.y, p2.y), __fsub_rn(p1.z, p2.z));
    float error = sqrtf(__fmaf_rn(diff.x, diff.x, __fmaf_rn(diff.y, diff.y, __fmul_rn(diff.z, diff.z))));
    
    // エラーが大きすぎる場合は無効
    if (error > w_camBaseLength[instanceID_])  // ベースラインの10%以上のエラー
    {
      out1_(idx_, 0).x = -1;
      out1_(idx_, 0).y = -1;
      out1_(idx_, 0).z = -1;
      out2_(idx_, 0).x = -1;
      out2_(idx_, 0).y = -1;
      out2_(idx_, 0).z = -1;

      return;
    }

    if(0 <= ratio_ && ratio_ <= 1.0f)
    {
      const float3 camMid_pos = make_float3(w_camBaseLength[instanceID_]*ratio_, 0.0f, 0.0f);

      float hFOV_ = atan2f(fabsf(__fsub_rn(midpoint.x, camMid_pos.x)), midpoint.z)*2.0f;
      float vFOV_ = atan2f(fabsf(__fsub_rn(midpoint.y, camMid_pos.y)), midpoint.z)*2.0f;

      if(vFOV_ > w_validFOV[instanceID_] || hFOV_ > w_validFOV[instanceID_])
      {
        out1_(idx_, 0).x = -1;
        out1_(idx_, 0).y = -1;
        out1_(idx_, 0).z = -1;
        out2_(idx_, 0).x = -1;
        out2_(idx_, 0).y = -1;
        out2_(idx_, 0).z = -1;

        return;
      }
    }
    
    out1_(idx_, 0).x = depth1_;
    out1_(idx_, 0).y = phi1_;
    out1_(idx_, 0).z = theta1_;
    out2_(idx_, 0).x = depth2_;
    out2_(idx_, 0).y = phi2_;
    out2_(idx_, 0).z = theta2_;
  }

  void LaunchEstimateDepthPhiTheta(const int &instanceID_,
                                   const cv::cuda::GpuMat &keyPts1_,
                                   const cv::cuda::GpuMat &keyPts2_,
                                   const std::array<cv::cuda::GpuMat, 2> &phiThetaMat1_, 
                                   const std::array<cv::cuda::GpuMat, 2> &phiThetaMat2_,
                                   const double &ratio_,
                                   cv::cuda::GpuMat &out1_,
                                   cv::cuda::GpuMat &out2_,
                                   cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(keyPts1_.rows, blockSize_);

    out1_.setTo(-1, stream_);  // 初期化
    out2_.setTo(-1, stream_);  // 初期化
    EstimateDepthPhiTheta<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, keyPts1_, keyPts2_, phiThetaMat1_[0], phiThetaMat1_[1], phiThetaMat2_[0], phiThetaMat2_[1], ratio_, out1_, out2_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void CalculateTransDegree(const int instanceID_,
                                       const cv::cuda::PtrStep<float3> depthPhiThetaMat1_, 
                                       const cv::cuda::PtrStep<float3> depthPhiThetaMat2_, 
                                       const double ratio_,
                                       cv::cuda::PtrStep<float> out1_,
                                       cv::cuda::PtrStep<float> out2_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_ < 0 || w_featureNum[instanceID_] <= idx_) 
    {
      return;
    }

    float3 depthphi1_ = depthPhiThetaMat1_(idx_, 0);
    float3 depthphi2_ = depthPhiThetaMat2_(idx_, 0);

    if(depthphi1_.x < 0 || depthphi2_.x < 0)
    {
      out1_(idx_, 0) = -1;
      out2_(idx_, 0) = -1;

      return;
    }

    // 深度と球面座標から平面座標への変換
    float3 pts1_, pts2_, origin1_, origin2_;
    pts1_.x = depthphi1_.x * __sinf(depthphi1_.y) * __cosf(depthphi1_.z)-w_camBaseLength[instanceID_]*ratio_;
    pts1_.y = depthphi1_.x * __sinf(depthphi1_.y) * __sinf(depthphi1_.z);
    pts1_.z = depthphi1_.x * __cosf(depthphi1_.y);
    origin1_.x = -w_camBaseLength[instanceID_]*ratio_;
    origin1_.y = 0.0f;
    origin1_.z = 0.0f;

    pts2_.x = depthphi2_.x * __sinf(depthphi2_.y) * __cosf(depthphi2_.z)+w_camBaseLength[instanceID_]*(1-ratio_);
    pts2_.y = depthphi2_.x * __sinf(depthphi2_.y) * __sinf(depthphi2_.z);
    pts2_.z = depthphi2_.x * __cosf(depthphi2_.y);
    origin2_.x = w_camBaseLength[instanceID_]*(1-ratio_);
    origin2_.y = 0.0f;
    origin2_.z = 0.0f;

    out1_(idx_, 0) = acosf((pts1_.x*origin1_.x+pts1_.y*origin1_.y+pts1_.z*origin1_.z)/(sqrtf(pts1_.x*pts1_.x+pts1_.y*pts1_.y+pts1_.z*pts1_.z)*sqrtf(origin1_.x*origin1_.x+origin1_.y*origin1_.y+origin1_.z*origin1_.z)));
    out2_(idx_, 0) = acosf((pts2_.x*origin2_.x+pts2_.y*origin2_.y+pts2_.z*origin2_.z)/(sqrtf(pts2_.x*pts2_.x+pts2_.y*pts2_.y+pts2_.z*pts2_.z)*sqrtf(origin2_.x*origin2_.x+origin2_.y*origin2_.y+origin2_.z*origin2_.z)));
  }

  void LaunchCalculateTransDegree(const int &instanceID_,
                                  const std::array<cv::cuda::GpuMat, 2> &depthPhiTheta_, 
                                  const double &ratio_,
                                  std::array<cv::cuda::GpuMat, 2> &out_,
                                  cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(depthPhiTheta_[0].rows, blockSize_);

    out_[0].setTo(-1, stream_);  // 初期化
    out_[1].setTo(-1, stream_);  // 初期化
    CalculateTransDegree<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, depthPhiTheta_[0], depthPhiTheta_[1], ratio_, out_[0], out_[1]);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void CalculateDegreeDifference(const int instanceID_,
                                            const cv::cuda::PtrStep<float3> depthPhiThetaMat_, 
                                            const cv::cuda::PtrStep<float> refMat_, 
                                            const cv::cuda::PtrStep<float> depthMat_, 
                                            const double transRatio_,
                                            cv::cuda::PtrStep<float> out_)
  {
    // 縦方向がDepth、横が特徴点ごと
    const int x_ = blockIdx.x * blockDim.x + threadIdx.x;
    const int y_ = blockIdx.y * blockDim.y + threadIdx.y;

    if (x_ < 0 || w_featureNum[instanceID_] <= x_ || y_ < 0 || w_depthNum[instanceID_] <= y_) 
    {
      out_(y_, x_) = -1;
      return;
    }

    float3 depthPhiTheta_ = depthPhiThetaMat_(x_, 0);
    // float depth_ = depthPhiThetaMat_(y_, 0).x;
    float depth_ = depthMat_(y_, 0);
    float refDeg_ = refMat_(x_, 0);

    if(depthPhiTheta_.x < 0 || depth_ < 0)
    {
      out_(y_, x_) = -1;
      return;
    }

    // 深度と球面座標から平面座標への変換
    float3 pts_, origin_;
    pts_.x = __fmaf_rn(__fmul_rn(depth_, __sinf(depthPhiTheta_.y)), __cosf(depthPhiTheta_.z), __fmul_rn(w_camBaseLength[instanceID_],transRatio_));
    pts_.y = __fmul_rn(__fmul_rn(depth_, __sinf(depthPhiTheta_.y)), __sinf(depthPhiTheta_.z));
    pts_.z = __fmul_rn(depth_, __cosf(depthPhiTheta_.y));
    origin_.x = __fmul_rn(w_camBaseLength[instanceID_], transRatio_);
    origin_.y = 0.0f;
    origin_.z = 0.0f;

    float alpha_ = acosf((pts_.x*origin_.x+pts_.y*origin_.y+pts_.z*origin_.z)/(sqrtf(pts_.x*pts_.x+pts_.y*pts_.y+pts_.z*pts_.z)*sqrtf(origin_.x*origin_.x+origin_.y*origin_.y+origin_.z*origin_.z)));

    out_(y_, x_) = abs(alpha_ - refDeg_);
  }

  void LaunchCalculateDegreeDifference(const int &instanceID_,
                                       const std::array<cv::cuda::GpuMat, 2> &depthPhiThetaMat_, 
                                       const std::array<cv::cuda::GpuMat, 2> &refMat_, 
                                       const cv::cuda::GpuMat &depthMat_,
                                       const double &ratio_,
                                       std::array<cv::cuda::GpuMat, 2> &out_,
                                       cv::cuda::Stream &stream_)
  {
    static const dim3 block_(16, 16);
    const dim3 grid_(cv::cudev::divUp(out_[0].cols, block_.x), cv::cudev::divUp(out_[0].rows, block_.y));

    out_[0].setTo(-1, stream_);  // 初期化
    out_[1].setTo(-1, stream_);  // 初期化
    CalculateDegreeDifference<<<grid_, block_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, depthPhiThetaMat_[0], refMat_[0], depthMat_, -ratio_, out_[0]);
    stream_.waitForCompletion();  // ストリームの完了を待つ
    CalculateDegreeDifference<<<grid_, block_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, depthPhiThetaMat_[1], refMat_[1], depthMat_, 1-ratio_, out_[1]);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void CalculatorSumDifference(const int instanceID_,
                                          const cv::cuda::PtrStep<float> differenceMat_, 
                                          cv::cuda::PtrStep<float> out_)
  {
    // 縦方向がDepth、横が特徴点ごと
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_ < 0 || w_depthNum[instanceID_] <= idx_) 
    {
      out_(idx_, 0) = MAXFLOAT;
      return;
    }

    float sum_ = 0.0;
    int count_ = 0;

    for(int a = 0; a < w_featureNum[instanceID_]; a++)
    {
      if(differenceMat_(idx_, a) < 0) 
      {
        continue;  // 無効な値はスキップ
      }
      sum_ += differenceMat_(idx_, a);
      count_++;
    }

    if(count_ == 0)
    {
      out_(idx_, 0) = MAXFLOAT;  // 有効な値がない場合は最大値を設定
    }
    else
    {
      out_(idx_, 0) = sum_;
    }
  }

  __global__ void CalculatorAdaptiveDepth(const int instanceID_,
                                          const cv::cuda::PtrStep<float> sumMat_, 
                                          const cv::cuda::PtrStep<float3> depthPhiThetaMat_, 
                                          const cv::cuda::PtrStep<float> depthMat_, 
                                          const double minValue_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || w_depthNum[instanceID_] <= idx_) 
    {
      return;
    }

    // 最小値に非常に近い場合のみ処理
    if(abs(sumMat_(idx_, 0) - minValue_) <= 0.001)
    {
      w_adaptiveDepth[instanceID_] = depthMat_(idx_,0);
    }
  }

  void LaunchCalculatorAdaptiveDepth(const int &instanceID_,
                                     const cv::cuda::GpuMat &depthPhiThetaMat_, 
                                     const cv::cuda::GpuMat &differenceMat_,
                                     const cv::cuda::GpuMat &depthMat_,
                                     cv::cuda::GpuMat &sumMat_,
                                     double &out_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(depthMat_.rows, blockSize_);
    sumMat_.setTo(MAXFLOAT);

    CalculatorSumDifference<<<gridSize_, blockSize_>>>(instanceID_, differenceMat_, sumMat_);
    cudaDeviceSynchronize();
    double minValue_, maxValue_;
    out_ = MAXFLOAT;
    cv::cuda::minMax(sumMat_, &minValue_, &maxValue_);
    
    if(minValue_ < 50)
    {
      float resultTmp_;
      CalculatorAdaptiveDepth<<<gridSize_, blockSize_>>>(instanceID_, sumMat_, depthPhiThetaMat_, depthMat_, minValue_);
      cudaDeviceSynchronize();
      cudaMemcpyFromSymbol(&resultTmp_, w_adaptiveDepth, sizeof(float), instanceID_*sizeof(float));  // グローバル変数に結果をコピー
      out_ = (double)resultTmp_;
    }

    if(out_ > w_depthMAXHost[instanceID_])
    {
      out_ = w_depthMAXHost[instanceID_];
    }
    else if(out_ < 0.0)
    {
      out_ = 0.0;
    }

    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }
}