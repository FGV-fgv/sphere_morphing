#include "sphere_morph/cuda_function/simple_sphere_rendering.cuh"
#include <opencv2/opencv.hpp>
#include <opencv2/cudev.hpp>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda/std/array>

namespace SimpleSphereRendering
{
  static const int MAX_INSTANCES_NUM = 16;

  __constant__ short w_inImgSize[MAX_INSTANCES_NUM][2];  // 入力画像のサイズ
  //? w_inImgSize[0] … input image width
  //? w_inImgSize[1] … input image height
  __constant__ short w_outImgSize[MAX_INSTANCES_NUM][2];  // 出力画像のサイズ
  //? w_outImgSize[0] … output image width
  //? w_outImgSize[1] … output image height
  __constant__ short w_radius[MAX_INSTANCES_NUM];  // 魚眼画像の半径

  __constant__ float w_sf[MAX_INSTANCES_NUM];  // 魚眼画像のスケーリングファクター
  
  // 最適化: 事前計算された定数
  __constant__ double w_radiusInvPiHalf[MAX_INSTANCES_NUM];  // radius * (2.0 / M_PI)
  __constant__ double w_inImgAspect[MAX_INSTANCES_NUM];   // height / width ratio
  __constant__ float w_inImgSizeHalf[MAX_INSTANCES_NUM][2]; // width/2, height/2

  __constant__ short w_featureNum[MAX_INSTANCES_NUM];  // 特徴点の数

  __constant__ float w_preWeights[11][11];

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

  void SetParams(const int &instanceId_,
                 const cv::Size inSize_, 
                 const cv::Size outSize_, 
                 const int radius_, 
                 const float sf_)
  {
    if(instanceId_ < 0 || instanceId_ >= MAX_INSTANCES_NUM)
    {
      throw std::runtime_error("Invalid instance ID");
      return;
    }

    short inImgSize_[2] = {(short)inSize_.width, (short)inSize_.height};
    cudaMemcpyToSymbol(w_inImgSize, inImgSize_, 2*sizeof(short), instanceId_*2*sizeof(short));

    short outImgSize_[2] = {(short)outSize_.width, (short)outSize_.height};
    cudaMemcpyToSymbol(w_outImgSize, outImgSize_, 2*sizeof(short), instanceId_*2*sizeof(short));

    short radiusTmp_[1] = {(short)radius_};
    cudaMemcpyToSymbol(w_radius, radiusTmp_, sizeof(short), instanceId_*sizeof(short));

    float sfTmp_[1] = {sf_};
    cudaMemcpyToSymbol(w_sf, sfTmp_, sizeof(float), instanceId_*sizeof(float));
    
    // 最適化: 事前計算値を設定
    if(radius_ > 0)
    {
      double radiusInvPiHalf = radius_ / (0.5 * M_PI);
      cudaMemcpyToSymbol(w_radiusInvPiHalf, &radiusInvPiHalf, sizeof(double), instanceId_*sizeof(double));
    }
    else
    {
      double radiusInvPiHalf = (inSize_.width/2.0)/(0.5 * M_PI);
      cudaMemcpyToSymbol(w_radiusInvPiHalf, &radiusInvPiHalf, sizeof(double), instanceId_*sizeof(double));
    }

    double inImgSizeRatio = inSize_.height / (double)inSize_.width;
    cudaMemcpyToSymbol(w_inImgAspect, &inImgSizeRatio, sizeof(double), instanceId_*sizeof(double));

    float inImgSizeHalf[2] = {(float)inSize_.width * 0.5f, (float)inSize_.height * 0.5f};
    cudaMemcpyToSymbol(w_inImgSizeHalf, inImgSizeHalf, 2*sizeof(float), instanceId_*2*sizeof(float));
  }

  void SetFeatureNum(const int &instanceId_, const short featureNum_)
  {
    short featureNumTmp_[1] = {(short)featureNum_};
    cudaMemcpyToSymbol(w_featureNum, featureNumTmp_, sizeof(short), instanceId_*sizeof(short));
  }

  __global__ void TransPointCalculatorMat(const int instanceId_,
                                        const float transX_, // 並進ベクトルX
                                        const float transY_, // 並進ベクトルY
                                        const float transZ_, // 並進ベクトルZ
                                        const cv::cuda::PtrStep<float> rotMat_,   // 3x3回転行列
                                        const float inCenterX_,                   // 入力画像の中心X座標
                                        const float inCenterY_,                   // 入力画像の中心Y座標
                                        const cv::cuda::PtrStep<float3> preRay_,  // 各ピクセルの正規化された3D方向ベクトル
                                        cv::cuda::PtrStep<float> pointMatX_,      // 出力：魚眼画像上の対応点X座標
                                        cv::cuda::PtrStep<float> pointMatY_,      // 出力：魚眼画像上の対応点Y座標
                                        cv::cuda::PtrStep<short2> in2out_)        // 出力：入力画像から出力画像への対応点
{
    const int x_ = blockIdx.x * blockDim.x + threadIdx.x;
    const int y_ = blockIdx.y * blockDim.y + threadIdx.y;

    if (x_ < 0 || w_outImgSize[instanceId_][0] <= x_ || y_ < 0 || w_outImgSize[instanceId_][1] <= y_) 
    {
      return;  // 範囲外のスレッドは何もしない
    }

    // 1. 元の3D方向ベクトルを取得
    float3 preRayPix_ = preRay_(y_, x_);

    // 2. 回転変換を適用: transformedRay = R * originalRay
    float3 rotTransRay_;
    rotTransRay_.x = __fmaf_rn(rotMat_(0, 0), preRayPix_.x, __fmaf_rn(rotMat_(0, 1), preRayPix_.y, __fmul_rn(rotMat_(0, 2), preRayPix_.z)));
    rotTransRay_.y = __fmaf_rn(rotMat_(1, 0), preRayPix_.x, __fmaf_rn(rotMat_(1, 1), preRayPix_.y, __fmul_rn(rotMat_(1, 2), preRayPix_.z)));
    rotTransRay_.z = __fmaf_rn(rotMat_(2, 0), preRayPix_.x, __fmaf_rn(rotMat_(2, 1), preRayPix_.y, __fmul_rn(rotMat_(2, 2), preRayPix_.z)));

    // 3. 最適化された球面交点計算
    const float originDotDir = __fmaf_rn(transX_, rotTransRay_.x, __fmaf_rn(transY_, rotTransRay_.y, __fmul_rn(transZ_, rotTransRay_.z)));
    const float originNormSq = __fmaf_rn(transX_, transX_, __fmaf_rn(transY_, transY_, __fmul_rn(transZ_, transZ_)));

    // 判別式の最適化計算
    const float discriminant = __fmaf_rn(originDotDir, originDotDir, __fsub_rd(1.0f, originNormSq));

    if (discriminant < 0.0f)
    {
      pointMatX_(y_, x_) = -1;
      pointMatY_(y_, x_) = -1;
      return;
    }

    // 4. 交点を計算（高速化版）
    const float sqrt_discriminant = __fsqrt_rn(discriminant);
    const float t1 = -__fadd_rn(originDotDir, sqrt_discriminant);
    const float t2 = __fsub_rn(sqrt_discriminant, originDotDir);

    float t;
    if (t1 > 0.0f)
    {
      t = t1;
    }
    else if (t2 > 0.0f)
    {
      t = t2;
    }
    else
    {
      pointMatX_(y_, x_) = -1;
      pointMatY_(y_, x_) = -1;
      return;
    }

    // 5. 交点座標計算と正規化
    float3 intersectionPoint = make_float3(
      __fmaf_rn(t, rotTransRay_.x, transX_),
      __fmaf_rn(t, rotTransRay_.y, transY_),
      __fmaf_rn(t, rotTransRay_.z, transZ_)
    );
    
    // 正規化
    const float norm_ = __fsqrt_rn(__fmaf_rn(intersectionPoint.x, intersectionPoint.x, __fmaf_rn(intersectionPoint.y, intersectionPoint.y, __fmul_rn(intersectionPoint.z, intersectionPoint.z))));
    
    if (norm_ <= 0.0f)
    {
      pointMatX_(y_, x_) = -1;
      pointMatY_(y_, x_) = -1;
      return;
    }
    
    const float invNorm = __fdividef(1.0f, norm_);
    intersectionPoint.x *= invNorm;
    intersectionPoint.y *= invNorm;
    intersectionPoint.z *= invNorm;

    // 6. 高速球面座標変換
    float sinTheta_, cosTheta_;
    const float theta_ = atan2f(intersectionPoint.y, intersectionPoint.x);
    __sincosf(theta_, &sinTheta_, &cosTheta_);
    
    const float phi_ = acosf(fmaxf(-1.0f, fminf(1.0f, intersectionPoint.z)));
    // const float r_ = phi_ * w_sf[instanceId_];
    const float r_ = __fmul_rn(phi_, w_sf[instanceId_]);

    // 7. 最適化された座標変換（条件分岐削減）
    float2 pointMatPix_;
    const double scaledR_ = __dmul_rn(r_, w_radiusInvPiHalf[instanceId_]);
    pointMatPix_.x = __fma_rn(scaledR_, cosTheta_, inCenterX_);
    // pointMatPix_.y = __fma_rn(__dmul_rn(scaledR_, w_inImgAspect[instanceId_]), sinTheta_, inCenterY_);
    pointMatPix_.y = __fma_rn(scaledR_, sinTheta_, inCenterY_);

    // 8. 境界チェックして結果を格納
    if(0 <= pointMatPix_.x && pointMatPix_.x < w_inImgSize[instanceId_][0] && 
      0 <= pointMatPix_.y && pointMatPix_.y < w_inImgSize[instanceId_][1])
    {
      pointMatX_(y_, x_) = pointMatPix_.x;
      pointMatY_(y_, x_) = pointMatPix_.y;
      // 入力画像から出力画像への対応点を格納
      in2out_((int)pointMatPix_.y, (int)pointMatPix_.x) = make_short2(x_, y_);
    }
    else
    {
      pointMatX_(y_, x_) = -1;
      pointMatY_(y_, x_) = -1;
    }
  }

    // TransPointCalculatorMatXY関数の最適化版
  __global__ void TransPointCalculatorMatXY(const int instanceId_,
                                            const float transX_, // 並進ベクトルX
                                            const float transY_, // 並進ベクトルY
                                            const float transZ_, // 並進ベクトルZ
                                            const cv::cuda::PtrStep<float> rotMat_,   // 3x3回転行列
                                            const cv::cuda::PtrStep<float3> preRay_,  // 各ピクセルの正規化された3D方向ベクトル
                                            cv::cuda::PtrStep<float> pointMatX_,      // 出力：魚眼画像上の対応点X座標
                                            cv::cuda::PtrStep<float> pointMatY_,      // 出力：魚眼画像上の対応点Y座標
                                            cv::cuda::PtrStep<float> in2outX_,        // 出力：入力画像から出力画像への対応点X座標
                                            cv::cuda::PtrStep<float> in2outY_,        // 出力：入力画像から出力画像への対応点Y座標
                                            cv::cuda::PtrStep<float> phiMat_,         // 出力：各ピクセルの極角
                                            cv::cuda::PtrStep<float> thetaMat_)       // 出力：各ピクセルの方位角
  {
    const int x_ = blockIdx.x * blockDim.x + threadIdx.x;
    const int y_ = blockIdx.y * blockDim.y + threadIdx.y;

    if (x_ < 0 || w_outImgSize[instanceId_][0] <= x_ || y_ < 0 || w_outImgSize[instanceId_][1] <= y_) 
    {
      return;  // 範囲外のスレッドは何もしない
    }

    // 1. 元の3D方向ベクトルを取得
    float3 preRayPix_ = preRay_(y_, x_);

    // 2. 回転変換を適用: transformedRay = R * originalRay
    float3 rotTransRay_;
    rotTransRay_.x = __fmaf_rn(rotMat_(0, 0), preRayPix_.x, __fmaf_rn(rotMat_(0, 1), preRayPix_.y, __fmul_rn(rotMat_(0, 2), preRayPix_.z)));
    rotTransRay_.y = __fmaf_rn(rotMat_(1, 0), preRayPix_.x, __fmaf_rn(rotMat_(1, 1), preRayPix_.y, __fmul_rn(rotMat_(1, 2), preRayPix_.z)));
    rotTransRay_.z = __fmaf_rn(rotMat_(2, 0), preRayPix_.x, __fmaf_rn(rotMat_(2, 1), preRayPix_.y, __fmul_rn(rotMat_(2, 2), preRayPix_.z)));

    // 3. 最適化された球面交点計算
    const float originDotDir = __fmaf_rn(transX_, rotTransRay_.x, __fmaf_rn(transY_, rotTransRay_.y, __fmul_rn(transZ_, rotTransRay_.z)));
    const float originNormSq = __fmaf_rn(transX_, transX_, __fmaf_rn(transY_, transY_, __fmul_rn(transZ_, transZ_)));

    // 判別式の最適化計算
    const float discriminant = __fmaf_rn(originDotDir, originDotDir, __fsub_rd(1.0f, originNormSq));

    if (discriminant < 0.0f)
    {
      pointMatX_(y_, x_) = -1;
      pointMatY_(y_, x_) = -1;
      phiMat_(y_, x_) = -1;
      thetaMat_(y_, x_) = -1;
      return;
    }

    // 4. 交点を計算（高速化版）
    const float sqrt_discriminant = __fsqrt_rn(discriminant);
    const float t1 = -__fadd_rn(originDotDir, sqrt_discriminant);
    const float t2 = __fsub_rn(sqrt_discriminant, originDotDir);

    float t;
    if (t1 > 0.0f)
    {
      t = t1;
    }
    else if (t2 > 0.0f)
    {
      t = t2;
    }
    else
    {
      pointMatX_(y_, x_) = -1;
      pointMatY_(y_, x_) = -1;
      phiMat_(y_, x_) = -1;
      thetaMat_(y_, x_) = -1;
      return;
    }

    // 5. 交点座標計算と正規化
    float3 intersectionPoint = make_float3(
      __fmaf_rn(t, rotTransRay_.x, transX_),
      __fmaf_rn(t, rotTransRay_.y, transY_),
      __fmaf_rn(t, rotTransRay_.z, transZ_)
    );
    
    // 正規化
    const float norm_ = __fsqrt_rn(__fmaf_rn(intersectionPoint.x, intersectionPoint.x, __fmaf_rn(intersectionPoint.y, intersectionPoint.y, __fmul_rn(intersectionPoint.z, intersectionPoint.z))));
    
    if (norm_ <= 0.0f)
    {
      pointMatX_(y_, x_) = -1;
      pointMatY_(y_, x_) = -1;
      return;
    }
    
    const float invNorm = __fdividef(1.0f, norm_);
    intersectionPoint.x *= invNorm;
    intersectionPoint.y *= invNorm;
    intersectionPoint.z *= invNorm;

    // 6. 高速球面座標変換
    float sinTheta_, cosTheta_;
    const float theta_ = atan2f(intersectionPoint.y, intersectionPoint.x);
    __sincosf(theta_, &sinTheta_, &cosTheta_);
    
    const float phi_ = acosf(fmaxf(-1.0f, fminf(1.0f, intersectionPoint.z)));
    // const float r_ = phi_ * w_sf[instanceId_];
    const float r_ = __fmul_rn(phi_, w_sf[instanceId_]);

    // 7. 逆回転変換を適用して回転前の座標系での角度を計算
    float3 originalIntersection;
    // 逆回転: originalPoint = R^T * rotatedPoint (Rが直交行列なので R^T = R^-1)
    originalIntersection.x = __fmaf_rn(rotMat_(0, 0), intersectionPoint.x, __fmaf_rn(rotMat_(1, 0), intersectionPoint.y, __fmul_rn(rotMat_(2, 0), intersectionPoint.z)));
    originalIntersection.y = __fmaf_rn(rotMat_(0, 1), intersectionPoint.x, __fmaf_rn(rotMat_(1, 1), intersectionPoint.y, __fmul_rn(rotMat_(2, 1), intersectionPoint.z)));
    originalIntersection.z = __fmaf_rn(rotMat_(0, 2), intersectionPoint.x, __fmaf_rn(rotMat_(1, 2), intersectionPoint.y, __fmul_rn(rotMat_(2, 2), intersectionPoint.z)));

    // 8. 回転前座標系での球面座標を計算
    const float theta_original = atan2f(originalIntersection.y, originalIntersection.x);
    const float phi_original = acosf(fmaxf(-1.0f, fminf(1.0f, originalIntersection.z)));

    // 極角と方位角を格納
    // phiMat_(y_, x_) = phi_;
    // thetaMat_(y_, x_) = theta_;
    phiMat_(y_, x_) = phi_original;
    thetaMat_(y_, x_) = theta_original;

    // 7. 最適化された座標変換
    float2 pointMatPix_;
    const double scaledR_ = __dmul_rn(r_, w_radiusInvPiHalf[instanceId_]);
    pointMatPix_.x = __fma_rn(scaledR_, cosTheta_, w_inImgSizeHalf[instanceId_][0]);
    // pointMatPix_.y = __fma_rn(__dmul_rn(scaledR_, w_inImgAspect[instanceId_]), sinTheta_, w_inImgSizeHalf[instanceId_][1]);
    pointMatPix_.y = __fma_rn(scaledR_, sinTheta_, w_inImgSizeHalf[instanceId_][1]);

    // 8. 境界チェックして結果を格納
    if(0 <= pointMatPix_.x && pointMatPix_.x < w_inImgSize[instanceId_][0] && 
      0 <= pointMatPix_.y && pointMatPix_.y < w_inImgSize[instanceId_][1])
    {
      pointMatX_(y_, x_) = pointMatPix_.x;
      pointMatY_(y_, x_) = pointMatPix_.y;
      // 入力画像から出力画像への対応点を格納
      in2outX_((int)pointMatPix_.y, (int)pointMatPix_.x) = x_;
      in2outY_((int)pointMatPix_.y, (int)pointMatPix_.x) = y_;
    }
    else
    {
      pointMatX_(y_, x_) = -1;
      pointMatY_(y_, x_) = -1;
    }
  }

  void LaunchTransPointCalculator(const int &instanceId_, 
                                  const cv::Vec3f &trans_, 
                                  const cv::cuda::GpuMat &rotMat_,
                                  const cv::Point2f &inCenter_,
                                  const cv::cuda::GpuMat &preMat_,
                                  std::array<cv::cuda::GpuMat, 2> &out_, 
                                  cv::cuda::GpuMat &in2out_,
                                  cv::cuda::Stream &stream_)
  {
    static const dim3 block_(16, 16);
    const dim3 grid_(cv::cudev::divUp(out_[0].cols, block_.x), cv::cudev::divUp(out_[0].rows, block_.y));

    if(instanceId_ < 0 || instanceId_ >= MAX_INSTANCES_NUM)
    {
      throw std::runtime_error("Invalid instance ID");
      return;
    }
    TransPointCalculatorMat<<<grid_, block_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceId_, trans_[0], trans_[1], trans_[2], rotMat_, inCenter_.x, inCenter_.y, preMat_, out_[0], out_[1], in2out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  void LaunchTransPointCalculator(const int &instanceId_, 
                                  const cv::Vec3f &trans_, 
                                  const cv::cuda::GpuMat &rotMat_,
                                  const cv::cuda::GpuMat &preMat_,
                                  std::array<cv::cuda::GpuMat, 2> &out_, 
                                  std::array<cv::cuda::GpuMat, 2> &in2out_,
                                  std::array<cv::cuda::GpuMat, 2> &phiThetaMat_,
                                  cv::cuda::Stream &stream_)
  {
    static const dim3 block_(16, 16);
    const dim3 grid_(cv::cudev::divUp(out_[0].cols, block_.x), cv::cudev::divUp(out_[0].rows, block_.y));

    if(instanceId_ < 0 || instanceId_ >= MAX_INSTANCES_NUM)
    {
      throw std::runtime_error("Invalid instance ID");
      return;
    }

    in2out_[0].setTo(-1, stream_);
    in2out_[1].setTo(-1, stream_);
    
    TransPointCalculatorMatXY<<<grid_, block_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceId_, trans_[0], trans_[1], trans_[2], rotMat_, preMat_, out_[0], out_[1], in2out_[0], in2out_[1], phiThetaMat_[0], phiThetaMat_[1]);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void CalculateRotMatFromQuaternion(const float qw_, const float qx_, const float qy_, const float qz_, cv::cudev::PtrStep<float> out_)
  {
    // 計算を簡略化するための二乗値を事前計算
    float qx2 = __fmul_rn(qx_, qx_);
    float qy2 = __fmul_rn(qy_, qy_);
    float qz2 = __fmul_rn(qz_, qz_);

    // 回転行列の要素を計算
    out_(0,0) = __fmaf_rn(-2.0f, __fadd_rn(qy2, qz2), 1.0f);
    out_(0,1) = __fmul_rn(2.0f, __fsub_rn(__fmul_rn(qx_, qy_), __fmul_rn(qw_, qz_)));
    out_(0,2) = __fmul_rn(2.0f, __fadd_rn(__fmul_rn(qx_, qz_), __fmul_rn(qw_, qy_)));

    out_(1,0) = __fmul_rn(2.0f, __fadd_rn(__fmul_rn(qx_, qy_), __fmul_rn(qw_, qz_)));
    out_(1,1) = __fmaf_rn(-2.0f, __fadd_rn(qx2, qz2), 1.0f);
    out_(1,2) = __fmul_rn(2.0f, __fsub_rn(__fmul_rn(qy_, qz_), __fmul_rn(qw_, qx_)));

    out_(2,0) = __fmul_rn(2.0f, __fsub_rn(__fmul_rn(qx_, qz_), __fmul_rn(qw_, qy_)));
    out_(2,1) = __fmul_rn(2.0f, __fadd_rn(__fmul_rn(qy_, qz_), __fmul_rn(qw_, qx_)));
    out_(2,2) = __fmaf_rn(-2.0f, __fadd_rn(qx2, qy2), 1.0f);
  }

  void LaunchQuat2RotMat(const cv::Vec4f &quat_, 
                         cv::cuda::GpuMat &out_,
                         cv::cuda::Stream &stream_)
  {
    CalculateRotMatFromQuaternion<<<1, 1, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(quat_[3], quat_[0], quat_[1], quat_[2], out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void CalculateRotMatFromEuler(const float pitch_, const float yaw_, const float roll_, cv::cudev::PtrStep<float> out_)
  {
    float sinP_;
    float cosP_;
    __sincosf(pitch_, &sinP_, &cosP_);
    float sinY_;
    float cosY_;
    __sincosf(yaw_, &sinY_, &cosY_);
    float sinR_;
    float cosR_;
    __sincosf(roll_, &sinR_, &cosR_);

    out_(0,0) = __fmul_rn(cosY_, cosR_);
    out_(0,1) = __fmul_rn(-cosY_, sinR_);
    out_(0,2) = sinY_;
    out_(1,0) = __fmaf_rn(__fmul_rn(sinP_,sinY_), cosR_, __fmul_rn(cosP_,sinR_));
    out_(1,1) = __fmaf_rn(__fmul_rn(-sinP_, sinY_), sinR_, __fmul_rn(cosP_, cosR_));
    out_(1,2) = __fmul_rn(-sinP_, cosY_);
    out_(2,0) = __fmaf_rn(-cosP_, __fmul_rn(sinY_, cosR_), __fmul_rn(sinP_, sinR_));
    out_(2,1) = __fmaf_rn(cosP_, __fmul_rn(sinY_, sinR_), __fmul_rn(sinP_, cosR_));
    out_(2,2) = __fmul_rn(cosP_, cosY_);
  }

  void LaunchEuler2RotMat(const cv::Vec3f &euler_,
                          cv::cuda::GpuMat &out_,
                          cv::cuda::Stream &stream_)
  {
    CalculateRotMatFromEuler<<<1, 1, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(euler_[0], euler_[1], euler_[2], out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  // 重みテーブルを初期化する関数
  void InitializeWeightTable()
  {
    static const int searchSize_ = 5;
    static bool initialized = false;
    if(initialized) return;
    
    float weights[searchSize_*2+1][searchSize_*2+1];
    for(int dy = -searchSize_; dy <= searchSize_; dy++)
    {
      for(int dx = -searchSize_; dx <= searchSize_; dx++)
      {
        if(dx == 0 && dy == 0)
        {
          weights[dy+searchSize_][dx+searchSize_] = 0.0f;
        } 
        else
        {
          float dist = sqrtf(dx*dx + dy*dy);
          weights[dy+searchSize_][dx+searchSize_] = 1.0f / (1.0f + dist);
        }
      }
    }
    
    cudaMemcpyToSymbol(w_preWeights, weights, sizeof(weights));
    initialized = true;
  }

  __global__ void FillGapsMap(const int instanceId_, const float inCenterX_, const float inCenterY_, cv::cuda::PtrStep<short2> in2out_)
  {
    const int x_ = blockIdx.x * blockDim.x + threadIdx.x;
    const int y_ = blockIdx.y * blockDim.y + threadIdx.y;

    if (x_ < 0 || w_inImgSize[instanceId_][0] <= x_ || y_ < 0 || w_inImgSize[instanceId_][1] <= y_) 
    {
      return;
    }

    // 早期終了: 既に有効なピクセルの場合
    if(in2out_(y_, x_).x > 0.0f && in2out_(y_, x_).y > 0.0f)
    {
      return;
    }

    // 半径チェック（最適化）
    const float dx_center = __fsub_rn(x_, inCenterX_);
    const float dy_center = __fsub_rn(y_, inCenterY_);
    const float distSq = __fmaf_rn(dx_center, dx_center, __fmul_rn(dy_center, dy_center));
    const float radiusSq = __fmul_rn(w_radius[instanceId_], w_radius[instanceId_]);

    if(distSq > radiusSq)
    {
      in2out_(y_, x_) = make_short2(-1, -1);
      return;
    }

    // 段階1: 3x3範囲での高速検索
    float2 weightedSum_ = make_float2(0.0f, 0.0f);
    float totalWeight_ = 0.0f;
    
    #pragma unroll
    for(int dy_ = -1; dy_ <= 1; dy_++)
    {
      #pragma unroll
      for(int dx_ = -1; dx_ <= 1; dx_++)
      {
        if(dx_ == 0 && dy_ == 0) continue;
        
        const int nx_ = x_ + dx_;
        const int ny_ = y_ + dy_;
        
        if(nx_ >= 0 && nx_ < w_inImgSize[instanceId_][0] && 
          ny_ >= 0 && ny_ < w_inImgSize[instanceId_][1])
        {
          const short2 nearPix_ = in2out_(ny_, nx_);
          
          if(nearPix_.x > 0.0f && nearPix_.y > 0.0f)
          {
            const float weight_ = w_preWeights[dy_ + 5][dx_ + 5];
            weightedSum_.x = __fmaf_rn(nearPix_.x, weight_, weightedSum_.x);
            weightedSum_.y = __fmaf_rn(nearPix_.y, weight_, weightedSum_.y);
            totalWeight_ += weight_;
          }
        }
      }
    }
    
    // 3x3で十分な情報が得られた場合は早期終了
    if(totalWeight_ > 2.0f)
    {
      const float invWeight = __fdividef(1.0f, totalWeight_);
      const short2 interpolatedPix_ = make_short2(
        (short)__fmaf_rn(weightedSum_.x, invWeight, 0.5f),
        (short)__fmaf_rn(weightedSum_.y, invWeight, 0.5f)
      );
      
      if(interpolatedPix_.x >= 0 && interpolatedPix_.x < w_outImgSize[instanceId_][0] && 
        interpolatedPix_.y >= 0 && interpolatedPix_.y < w_outImgSize[instanceId_][1])
      {
        in2out_(y_, x_) = make_short2((short)interpolatedPix_.x, (short)interpolatedPix_.y);
        return;
      }
    }
    
    // 段階2: 5x5範囲での拡張検索（3x3以外の部分）
    #pragma unroll
    for(int dy_ = -2; dy_ <= 2; dy_++)
    {
      #pragma unroll  
      for(int dx_ = -2; dx_ <= 2; dx_++)
      {
        // 3x3範囲は既に検索済みなのでスキップ
        if(abs(dx_) <= 1 && abs(dy_) <= 1) continue;
        
        const int nx_ = x_ + dx_;
        const int ny_ = y_ + dy_;
        
        if(nx_ >= 0 && nx_ < w_inImgSize[instanceId_][0] && 
          ny_ >= 0 && ny_ < w_inImgSize[instanceId_][1])
        {
          const short2 nearPix_ = in2out_(ny_, nx_);
          
          if(nearPix_.x > 0.0f && nearPix_.y > 0.0f)
          {
            const float weight_ = w_preWeights[dy_ + 5][dx_ + 5];
            weightedSum_.x = __fmaf_rn(nearPix_.x, weight_, weightedSum_.x);
            weightedSum_.y = __fmaf_rn(nearPix_.y, weight_, weightedSum_.y);
            totalWeight_ += weight_;
          }
        }
      }
    }
    
    // 5x5で十分な情報が得られた場合は早期終了
    if(totalWeight_ > 4.0f)
    {
      const float invWeight = __fdividef(1.0f, totalWeight_);
      const short2 interpolatedPix_ = make_short2(
        (short)__fmaf_rn(weightedSum_.x, invWeight, 0.5f),
        (short)__fmaf_rn(weightedSum_.y, invWeight, 0.5f)
      );
      
      if(interpolatedPix_.x >= 0 && interpolatedPix_.x < w_outImgSize[instanceId_][0] && 
        interpolatedPix_.y >= 0 && interpolatedPix_.y < w_outImgSize[instanceId_][1])
      {
        in2out_(y_, x_) = make_short2((short)interpolatedPix_.x, (short)interpolatedPix_.y);
        return;
      }
    }
    
    // 段階3: 11x11範囲での最終検索（5x5以外の部分）
    for(int dy_ = -5; dy_ <= 5; dy_++)
    {
      for(int dx_ = -5; dx_ <= 5; dx_++)
      {
        // 5x5範囲は既に検索済みなのでスキップ
        if(abs(dx_) <= 2 && abs(dy_) <= 2) continue;
        
        const int nx_ = x_ + dx_;
        const int ny_ = y_ + dy_;
        
        if(nx_ >= 0 && nx_ < w_inImgSize[instanceId_][0] && 
          ny_ >= 0 && ny_ < w_inImgSize[instanceId_][1])
        {
          const short2 nearPix_ = in2out_(ny_, nx_);
          
          if(nearPix_.x > 0.0f && nearPix_.y > 0.0f)
          {
            const float weight_ = w_preWeights[dy_ + 5][dx_ + 5];
            weightedSum_.x = __fmaf_rn(nearPix_.x, weight_, weightedSum_.x);
            weightedSum_.y = __fmaf_rn(nearPix_.y, weight_, weightedSum_.y);
            totalWeight_ += weight_;
          }
        }
      }
    }

    // 最終的な補間結果
    if(totalWeight_ > 0.0f)
    {
      const float invWeight = __fdividef(1.0f, totalWeight_);
      const short2 interpolatedPix_ = make_short2(
        (short)__fmaf_rn(weightedSum_.x, invWeight, 0.5f),
        (short)__fmaf_rn(weightedSum_.y, invWeight, 0.5f)
      );
      
      if(interpolatedPix_.x >= 0 && interpolatedPix_.x < w_outImgSize[instanceId_][0] && 
        interpolatedPix_.y >= 0 && interpolatedPix_.y < w_outImgSize[instanceId_][1])
      {
        in2out_(y_, x_) = make_short2((short)interpolatedPix_.x, (short)interpolatedPix_.y);
      }
      else
      {
        in2out_(y_, x_) = make_short2(-1, -1);
      }
    }
  }

  void LaunchFillGapsMap(const int &instanceId_,
                         const cv::Point2f &inCenter_,
                         cv::cuda::GpuMat &in2out_,
                         cv::cuda::Stream &stream_)
  {
    static const dim3 block_(32, 32);
    const dim3 grid_(cv::cudev::divUp(in2out_.cols, block_.x), cv::cudev::divUp(in2out_.rows, block_.y));

    if(instanceId_ < 0 || instanceId_ >= MAX_INSTANCES_NUM)
    {
      throw std::runtime_error("Invalid instance ID");
      return;
    }
    
    InitializeWeightTable();
    FillGapsMap<<<grid_, block_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceId_, inCenter_.x, inCenter_.y, in2out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void FillGapsMapXY(const int instanceId_, 
                                cv::cuda::PtrStep<uchar> mask_,
                                cv::cuda::PtrStep<float> in2outX_, 
                                cv::cuda::PtrStep<float> in2outY_)
  {
    const int x_ = blockIdx.x * blockDim.x + threadIdx.x;
    const int y_ = blockIdx.y * blockDim.y + threadIdx.y;

    if (x_ < 0 || w_inImgSize[instanceId_][0] <= x_ || y_ < 0 || w_inImgSize[instanceId_][1] <= y_) 
    {
      return;
    }

    const float2 currentPix_ = make_float2(in2outX_(y_, x_), in2outY_(y_, x_));

    // 早期終了: 既に有効なピクセルの場合
    if(currentPix_.x > 0.0f && currentPix_.y > 0.0f)
    {
      return;
    }

    if(mask_(y_, x_) == 0)
    {
      in2outX_(y_, x_) = -1.0f;
      in2outY_(y_, x_) = -1.0f;
      return;
    }

    // 段階1: 3x3範囲での高速検索
    float2 weightedSum_ = make_float2(0.0f, 0.0f);
    float totalWeight_ = 0.0f;
    
    #pragma unroll
    for(int dy_ = -1; dy_ <= 1; dy_++)
    {
      #pragma unroll
      for(int dx_ = -1; dx_ <= 1; dx_++)
      {
        if(dx_ == 0 && dy_ == 0) continue;
        
        const int nx_ = x_ + dx_;
        const int ny_ = y_ + dy_;
        
        if(nx_ >= 0 && nx_ < w_inImgSize[instanceId_][0] && 
          ny_ >= 0 && ny_ < w_inImgSize[instanceId_][1])
        {
          const float2 nearPix_ = make_float2(in2outX_(ny_, nx_), in2outY_(ny_, nx_));
          
          if(nearPix_.x > 0.0f && nearPix_.y > 0.0f)
          {
            const float weight_ = w_preWeights[dy_ + 5][dx_ + 5];
            weightedSum_.x = __fmaf_rn(nearPix_.x, weight_, weightedSum_.x);
            weightedSum_.y = __fmaf_rn(nearPix_.y, weight_, weightedSum_.y);
            totalWeight_ += weight_;
          }
        }
      }
    }
    
    // 3x3で十分な情報が得られた場合は早期終了
    if(totalWeight_ > 2.0f)
    {
      const float invWeight = __fdividef(1.0f, totalWeight_);
      const short2 interpolatedPix_ = make_short2(
        (short)__fmaf_rn(weightedSum_.x, invWeight, 0.5f),
        (short)__fmaf_rn(weightedSum_.y, invWeight, 0.5f)
      );
      
      if(interpolatedPix_.x >= 0 && interpolatedPix_.x < w_outImgSize[instanceId_][0] && 
        interpolatedPix_.y >= 0 && interpolatedPix_.y < w_outImgSize[instanceId_][1])
      {
        in2outX_(y_, x_) = (float)interpolatedPix_.x;
        in2outY_(y_, x_) = (float)interpolatedPix_.y;
        return;
      }
    }
    
    // 段階2: 5x5範囲での拡張検索（3x3以外の部分）
    #pragma unroll
    for(int dy_ = -2; dy_ <= 2; dy_++)
    {
      #pragma unroll  
      for(int dx_ = -2; dx_ <= 2; dx_++)
      {
        // 3x3範囲は既に検索済みなのでスキップ
        if(abs(dx_) <= 1 && abs(dy_) <= 1) continue;
        
        const int nx_ = x_ + dx_;
        const int ny_ = y_ + dy_;
        
        if(nx_ >= 0 && nx_ < w_inImgSize[instanceId_][0] && 
          ny_ >= 0 && ny_ < w_inImgSize[instanceId_][1])
        {
          const float2 nearPix_ = make_float2(in2outX_(ny_, nx_), in2outY_(ny_, nx_));
          
          if(nearPix_.x > 0.0f && nearPix_.y > 0.0f)
          {
            const float weight_ = w_preWeights[dy_ + 5][dx_ + 5];
            weightedSum_.x = __fmaf_rn(nearPix_.x, weight_, weightedSum_.x);
            weightedSum_.y = __fmaf_rn(nearPix_.y, weight_, weightedSum_.y);
            totalWeight_ += weight_;
          }
        }
      }
    }
    
    // 5x5で十分な情報が得られた場合は早期終了
    if(totalWeight_ > 4.0f)
    {
      const float invWeight = __fdividef(1.0f, totalWeight_);
      const short2 interpolatedPix_ = make_short2(
        (short)__fmaf_rn(weightedSum_.x, invWeight, 0.5f),
        (short)__fmaf_rn(weightedSum_.y, invWeight, 0.5f)
      );
      
      if(interpolatedPix_.x >= 0 && interpolatedPix_.x < w_outImgSize[instanceId_][0] && 
        interpolatedPix_.y >= 0 && interpolatedPix_.y < w_outImgSize[instanceId_][1])
      {
        in2outX_(y_, x_) = (float)interpolatedPix_.x;
        in2outY_(y_, x_) = (float)interpolatedPix_.y;
        return;
      }
    }
    
    // 段階3: 11x11範囲での最終検索（5x5以外の部分）
    for(int dy_ = -5; dy_ <= 5; dy_++)
    {
      for(int dx_ = -5; dx_ <= 5; dx_++)
      {
        // 5x5範囲は既に検索済みなのでスキップ
        if(abs(dx_) <= 2 && abs(dy_) <= 2) continue;
        
        const int nx_ = x_ + dx_;
        const int ny_ = y_ + dy_;
        
        if(nx_ >= 0 && nx_ < w_inImgSize[instanceId_][0] && 
          ny_ >= 0 && ny_ < w_inImgSize[instanceId_][1])
        {
          const float2 nearPix_ = make_float2(in2outX_(ny_, nx_), in2outY_(ny_, nx_));
          
          if(nearPix_.x > 0.0f && nearPix_.y > 0.0f)
          {
            const float weight_ = w_preWeights[dy_ + 5][dx_ + 5];
            weightedSum_.x = __fmaf_rn(nearPix_.x, weight_, weightedSum_.x);
            weightedSum_.y = __fmaf_rn(nearPix_.y, weight_, weightedSum_.y);
            totalWeight_ += weight_;
          }
        }
      }
    }

    // 最終的な補間結果
    if(totalWeight_ > 0.0f)
    {
      const float invWeight = __fdividef(1.0f, totalWeight_);
      const short2 interpolatedPix_ = make_short2(
        (short)__fmaf_rn(weightedSum_.x, invWeight, 0.5f),
        (short)__fmaf_rn(weightedSum_.y, invWeight, 0.5f)
      );
      
      if(interpolatedPix_.x >= 0 && interpolatedPix_.x < w_outImgSize[instanceId_][0] && 
        interpolatedPix_.y >= 0 && interpolatedPix_.y < w_outImgSize[instanceId_][1])
      {
        in2outX_(y_, x_) = (float)interpolatedPix_.x;
        in2outY_(y_, x_) = (float)interpolatedPix_.y;
      }
      else
      {
        in2outX_(y_, x_) = -1.0f;
        in2outY_(y_, x_) = -1.0f;
      }
    }
  }

  void LaunchFillGapsMap(const int &instanceId_,
                         const cv::cuda::GpuMat &mask_,
                         std::array<cv::cuda::GpuMat, 2> &in2out_,
                         cv::cuda::Stream &stream_)
  {
    static const dim3 block_(16, 16);
    const dim3 grid_(cv::cudev::divUp(in2out_[0].cols, block_.x), cv::cudev::divUp(in2out_[0].rows, block_.y));

    if(instanceId_ < 0 || instanceId_ >= MAX_INSTANCES_NUM)
    {
      throw std::runtime_error("Invalid instance ID");
      return;
    }
    InitializeWeightTable();
    FillGapsMapXY<<<grid_, block_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceId_, mask_, in2out_[0], in2out_[1]);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void AddFloat2TransMat(const int instanceId_, 
                                    const cv::cuda::PtrStep<float> inMatX_,
                                    const cv::cuda::PtrStep<float> inMatY_,
                                    const float inValueX_,
                                    const float inValueY_,
                                    cv::cuda::PtrStep<float> outMatX_,
                                    cv::cuda::PtrStep<float> outMatY_)
  {
    const int x_ = blockIdx.x * blockDim.x + threadIdx.x;
    const int y_ = blockIdx.y * blockDim.y + threadIdx.y;

    if (x_ < 0 || w_outImgSize[instanceId_][0] <= x_ || y_ < 0 || w_outImgSize[instanceId_][1] <= y_) 
    {
      return;
    }

    float currentX_ = inMatX_(y_, x_);
    float currentY_ = inMatY_(y_, x_);

    if(currentX_ < 0.0f || currentY_ < 0.0f)
    {
      outMatX_(y_, x_) = -1.0f;
      outMatY_(y_, x_) = -1.0f;

      return;
    }

    float addX_ = __fadd_rn(currentX_, inValueX_);
    float addY_ = __fadd_rn(currentY_, inValueY_);

    if(addX_ < 0.0f || addY_ < 0.0f || addX_ >= w_inImgSize[instanceId_][0] || addY_ >= w_inImgSize[instanceId_][1])
    {
      outMatX_(y_, x_) = -1.0f;
      outMatY_(y_, x_) = -1.0f;
    }
    else
    {
      outMatX_(y_, x_) = addX_;
      outMatY_(y_, x_) = addY_;
    }
  }

  void LaunchAddFloat2TransMat(const int &instanceId_,
                               const std::array<cv::cuda::GpuMat, 2> &in_,
                               const cv::Point2f &add_,
                               std::array<cv::cuda::GpuMat, 2> &out_,
                               cv::cuda::Stream &stream_)
  {
    static const dim3 block_(16, 16);
    const dim3 grid_(cv::cudev::divUp(in_[0].cols, block_.x), cv::cudev::divUp(in_[0].rows, block_.y));

    if(instanceId_ < 0 || instanceId_ >= MAX_INSTANCES_NUM)
    {
      throw std::runtime_error("Invalid instance ID");
      return;
    }

    AddFloat2TransMat<<<grid_, block_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceId_, in_[0], in_[1], add_.x, add_.y, out_[0], out_[1]);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }
}