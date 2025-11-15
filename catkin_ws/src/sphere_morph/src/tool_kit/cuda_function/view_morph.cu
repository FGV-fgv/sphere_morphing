#include "sphere_morph/cuda_function/view_morph.cuh"

#include <opencv2/cudev.hpp>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda/std/array>

namespace ViewMorph
{
  static const int MAX_INSTANCES_NUM = 16;

  __constant__ short w_imgSize[MAX_INSTANCES_NUM][2];
  // w_imgSize[0] 画像サイズ width
  // w_imgSize[1] 画像サイズ height

  __constant__ short w_triNum[MAX_INSTANCES_NUM];

  __constant__ short w_keyNum[MAX_INSTANCES_NUM];

  __constant__ int w_gridRadius[MAX_INSTANCES_NUM];

  __constant__ int w_validRange[MAX_INSTANCES_NUM][4];
  // w_validRange[0] x_min
  // w_validRange[1] y_min
  // w_validRange[2] x_max
  // w_validRange[3] y_max

  void SetImgSize(const int &instanceId_, const cv::Size &imgSize_)
  {
    short params_[2];
    params_[0] = (short)imgSize_.width;
    params_[1] = (short)imgSize_.height;
    cudaMemcpyToSymbol(w_imgSize, params_, 2*sizeof(short), instanceId_*2*sizeof(short));
  }

  void SetGridSize(const int &instanceId_, const int &gridSize_)
  {
    int gridSizeTmp_[1] = {gridSize_/2};
    cudaMemcpyToSymbol(w_gridRadius, gridSizeTmp_, sizeof(int), instanceId_*sizeof(int));
  }

  void SetKeyNum(const int &instanceId_, const int &keyNum_)
  {
    short keyNumTmp_[1] = {(short)keyNum_};
    cudaMemcpyToSymbol(w_keyNum, keyNumTmp_, sizeof(short), instanceId_*sizeof(short));
  }

  void SetValidRange(const int &instanceId_, const cv::Point &topLeft_, const cv::Point &bottomRight_)
  {
    int validRangeTmp_[4] = {topLeft_.x, topLeft_.y, bottomRight_.x, bottomRight_.y};
    cudaMemcpyToSymbol(w_validRange, validRangeTmp_, 4*sizeof(int), instanceId_*4*sizeof(int));
  }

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

  __global__ void ConvertTriList(const int instanceID_, const cv::cudev::PtrStep<short2> triList_, const cv::cudev::PtrStep<short2> keyPts_, const short keyNum_, cv::cudev::PtrStep<short> out_)
  {
    const int x = threadIdx.x;
    const int y = blockDim.y * blockIdx.y + threadIdx.y;

    if (y < w_triNum[instanceID_] && x < 3)
    {
      short2 triPix_ = triList_(y, x);

      // 少数キーポイント用のシンプル検索
      for (int i = 0; i < keyNum_; ++i)
      {
        short2 keyPix_ = keyPts_(i, 0);
        if (keyPix_.x == triPix_.x && keyPix_.y == triPix_.y)
        {
          out_(y,x) = i;
          break;
        }
      }
    }
  }

  void LaunchConvertTriList(const int &instanceID_, const cv::cuda::GpuMat &triList_, const short triNum_, const short keyNum_, const cv::cuda::GpuMat &keys, cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_)
  {
    static const dim3 block_(3, 32);
    const dim3 grid_(1, cv::cudev::divUp(triList_.rows, block_.y));

    short triNumTmp_[1] = {triNum_};
    cudaMemcpyToSymbol(w_triNum, triNumTmp_, sizeof(short), instanceID_*sizeof(short));

    ConvertTriList<<<grid_, block_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, triList_, keys, keyNum_, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      // If the stream is the default stream, synchronize it to ensure all operations are complete.
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void CopytoCUDATriListFirst(const float pts1X_, const float pts1Y_,
                                         const float pts2X_, const float pts2Y_,
                                         const float pts3X_, const float pts3Y_,  
                                         const int count_, cv::cudev::PtrStep<short2> out_)
  {
    out_(count_, 0) = make_short2(pts1X_, pts1Y_);
    out_(count_, 1) = make_short2(pts2X_, pts2Y_);
    out_(count_, 2) = make_short2(pts3X_, pts3Y_);
  }

  void LaunchCopytoCUDATriList(const cv::Vec6f &triPts_, const int count_, cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_)
  {
    CopytoCUDATriListFirst<<<1, 1, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(triPts_[0], triPts_[1], triPts_[2], triPts_[3], triPts_[4], triPts_[5], count_, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // If the stream is the default stream, synchronize it to ensure all operations are complete.
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void ComputeDoubleAffine(const int instanceID_, 
                                      const cv::cudev::PtrStep<short> triList_, 
                                      const cv::cudev::PtrStep<short2> keyPts1_,
                                      const cv::cudev::PtrStep<short2> keyPts2_, 
                                      const cv::cudev::PtrStep<float2> midPts_, 
                                      cv::cudev::PtrStep<float> out1_, 
                                      cv::cudev::PtrStep<float> out2_)
  {
    const int triIdx_ = blockDim.x * blockIdx.x + threadIdx.x;
    
    if(w_triNum == 0 || triIdx_ >= w_triNum[instanceID_])
    {
      return;
    }

    // 三角形の頂点を取得
    short2 triPoint1_[3], triPoint2_[3];
    float2 midPoint_[3];

    triPoint1_[0] = keyPts1_(triList_(triIdx_, 0), 0);
    triPoint1_[1] = keyPts1_(triList_(triIdx_, 1), 0);
    triPoint1_[2] = keyPts1_(triList_(triIdx_, 2), 0);

    triPoint2_[0] = keyPts2_(triList_(triIdx_, 0), 0);
    triPoint2_[1] = keyPts2_(triList_(triIdx_, 1), 0);
    triPoint2_[2] = keyPts2_(triList_(triIdx_, 2), 0);

    midPoint_[0] = midPts_(triList_(triIdx_, 0), 0);
    midPoint_[1] = midPts_(triList_(triIdx_, 1), 0);
    midPoint_[2] = midPts_(triList_(triIdx_, 2), 0);

    float2 minMidPt_, maxMidPt_;
    minMidPt_.x = min(midPoint_[0].x, min(midPoint_[1].x, midPoint_[2].x));
    minMidPt_.y = min(midPoint_[0].y, min(midPoint_[1].y, midPoint_[2].y));
    maxMidPt_.x = max(midPoint_[0].x, max(midPoint_[1].x, midPoint_[2].x));
    maxMidPt_.y = max(midPoint_[0].y, max(midPoint_[1].y, midPoint_[2].y));

    if(w_validRange[instanceID_][2] < minMidPt_.x || 
       w_validRange[instanceID_][0] > maxMidPt_.x || 
       w_validRange[instanceID_][3] < minMidPt_.y || 
       w_validRange[instanceID_][1] > maxMidPt_.y)
    {
      // 三角形が有効範囲外なら、出力を無効にする
      return;
    }
    
    // 解析的アフィン変換算出用のデータ準備（行列構築不要）
    
    // アフィン変換の正しい逆行列計算
    // midPointからtriPointへの逆変換を計算（dst->src）
    for(int h = 0; h < 2; h++)
    {
      float2 src[3], dst[3];
      if(h == 0) {
        src[0] = make_float2(triPoint1_[0].x, triPoint1_[0].y);
        src[1] = make_float2(triPoint1_[1].x, triPoint1_[1].y);
        src[2] = make_float2(triPoint1_[2].x, triPoint1_[2].y);
      } else {
        src[0] = make_float2(triPoint2_[0].x, triPoint2_[0].y);
        src[1] = make_float2(triPoint2_[1].x, triPoint2_[1].y);
        src[2] = make_float2(triPoint2_[2].x, triPoint2_[2].y);
      }
      dst[0] = midPoint_[0];
      dst[1] = midPoint_[1];
      dst[2] = midPoint_[2];
      
      // アフィン変換: [x'] = [a b c] [x]   逆変換: [x] = [a' b' c'] [x']
      //              [y']   [d e f] [y]              [y]   [d' e' f'] [y']
      //                         [1]                          [1]
      
      // デスティネーション三角形の行列式を計算
      const float detDst_ = __fmaf_rn(__fsub_rn(dst[1].x, dst[0].x), __fsub_rn(dst[2].y, dst[0].y),  -__fmul_rn(__fsub_rn(dst[2].x, dst[0].x), __fsub_rn(dst[1].y, dst[0].y)));

      if(fabsf(detDst_) < 1e-10f) continue; // 縮退三角形はスキップ
      
      // dstからsrcへのアフィン変換を計算
      // ベーシスベクトルを使用して正しいアフィン変換を計算
      const float invDet_ = __fdiv_rn(1.0f, detDst_);
      
      // dst三角形のベーシスベクトル
      const float dx1_ = __fsub_rn(dst[1].x, dst[0].x), dy1 = __fsub_rn(dst[1].y, dst[0].y);
      const float dx2_ = __fsub_rn(dst[2].x, dst[0].x), dy2 = __fsub_rn(dst[2].y, dst[0].y);
      
      // src三角形のベーシスベクトル
      const float sx1_ = __fsub_rn(src[1].x, src[0].x), sy1 = __fsub_rn(src[1].y, src[0].y);
      const float sx2_ = __fsub_rn(src[2].x, src[0].x), sy2 = __fsub_rn(src[2].y, src[0].y);
      
      // アフィン変換行列の計算: T = S * D^(-1)
      float* outPtr_ = (h == 0) ? &out1_(triIdx_,0) : &out2_(triIdx_,0);
      
      outPtr_[0] = __fmul_rn(__fmaf_rn(sx1_, dy2, __fmul_rn(-sx2_, dy1)), invDet_);  // a
      outPtr_[1] = __fmul_rn(__fmaf_rn(sx2_, dx1_, __fmul_rn(-sx1_, dx2_)), invDet_);  // b
      outPtr_[2] = __fsub_rn(src[0].x, (__fmaf_rn(outPtr_[0], dst[0].x, __fmul_rn(outPtr_[1], dst[0].y))));  // c

      outPtr_[3] = __fmul_rn(__fmaf_rn(sy1, dy2, __fmul_rn(-sy2, dy1)), invDet_);  // d
      outPtr_[4] = __fmul_rn(__fmaf_rn(sy2, dx1_, __fmul_rn(-sy1, dx2_)), invDet_);  // e
      outPtr_[5] = __fsub_rn(src[0].y, (__fmaf_rn(outPtr_[3], dst[0].x, __fmul_rn(outPtr_[4], dst[0].y))));  // f
    }
  }

  void LaunchComputeDoubleAffine(const int &instanceID_, const cv::cuda::GpuMat &triList_, const std::array<cv::cuda::GpuMat, 2> &keyPts_, 
    const cv::cuda::GpuMat &midPts_, std::array<cv::cuda::GpuMat, 2> &out_, cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(triList_.rows, blockSize_);

    out_[0].setTo(0, stream_);
    out_[1].setTo(0, stream_);

    ComputeDoubleAffine<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, triList_, keyPts_[0], keyPts_[1], midPts_, out_[0], out_[1]);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    
    if(stream_ == cv::cuda::Stream::Null())
    {
      // If the stream is the default stream, synchronize it to ensure all operations are complete.
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void ComputeSimpleAffine(const int instanceID_, const cv::cudev::PtrStep<short> triList_, const cv::cudev::PtrStep<short2> srcPts_,
    const cv::cudev::PtrStep<float2> dstPts_, cv::cudev::PtrStep<float> out_)
  {
    const int triIdx_ = blockDim.x * blockIdx.x + threadIdx.x;
    
    if(w_triNum == 0 || triIdx_ >= w_triNum[instanceID_])
    {
      return;
    }

    // 三角形の頂点を取得
    short2 srcPoint_[3];
    float2 dstPoint_[3];

    srcPoint_[0] = srcPts_(triList_(triIdx_, 0), 0);
    srcPoint_[1] = srcPts_(triList_(triIdx_, 1), 0);
    srcPoint_[2] = srcPts_(triList_(triIdx_, 2), 0);

    dstPoint_[0] = dstPts_(triList_(triIdx_, 0), 0);
    dstPoint_[1] = dstPts_(triList_(triIdx_, 1), 0);
    dstPoint_[2] = dstPts_(triList_(triIdx_, 2), 0);
    
    // 解析的アフィン変換算出用のデータ準備（行列構築不要）
    
    // アフィン変換の正しい逆行列計算
    // dstPointからsrcPointへの逆変換を計算（dst->src）
    
    // デスティネーション三角形の行列式を計算
    float det_dst = (dstPoint_[1].x - dstPoint_[0].x) * (dstPoint_[2].y - dstPoint_[0].y) - 
                    (dstPoint_[2].x - dstPoint_[0].x) * (dstPoint_[1].y - dstPoint_[0].y);
    
    if(fabsf(det_dst) < 1e-10f) return; // 縮退三角形はスキップ
    
    // dstからsrcへのアフィン変換を計算
    // ベーシスベクトルを使用して正しいアフィン変換を計算
    float inv_det = 1.0f / det_dst;
    
    // dst三角形のベーシスベクトル
    float dx1 = dstPoint_[1].x - dstPoint_[0].x, dy1 = dstPoint_[1].y - dstPoint_[0].y;
    float dx2 = dstPoint_[2].x - dstPoint_[0].x, dy2 = dstPoint_[2].y - dstPoint_[0].y;
    
    // src三角形のベーシスベクトル
    float sx1 = srcPoint_[1].x - srcPoint_[0].x, sy1 = srcPoint_[1].y - srcPoint_[0].y;
    float sx2 = srcPoint_[2].x - srcPoint_[0].x, sy2 = srcPoint_[2].y - srcPoint_[0].y;
    
    // アフィン変換行列の計算: T = S * D^(-1)
    out_(triIdx_,0) = (sx1 * dy2 - sx2 * dy1) * inv_det;  // a
    out_(triIdx_,1) = (sx2 * dx1 - sx1 * dx2) * inv_det;  // b
    out_(triIdx_,2) = srcPoint_[0].x - (out_(triIdx_,0) * dstPoint_[0].x + out_(triIdx_,1) * dstPoint_[0].y);  // c
    
    out_(triIdx_,3) = (sy1 * dy2 - sy2 * dy1) * inv_det;  // d
    out_(triIdx_,4) = (sy2 * dx1 - sy1 * dx2) * inv_det;  // e
    out_(triIdx_,5) = srcPoint_[0].y - (out_(triIdx_,3) * dstPoint_[0].x + out_(triIdx_,4) * dstPoint_[0].y);  // f
  }

  void LaunchComputeSimpleAffine(const int &instanceID_, 
                                 const cv::cuda::GpuMat &triList_, 
                                 const cv::cuda::GpuMat &srcPts_, 
                                 const cv::cuda::GpuMat &dstPts_, 
                                 cv::cuda::GpuMat &out_, 
                                 cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(triList_.rows, blockSize_);

    ComputeSimpleAffine<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, triList_, srcPts_, dstPts_, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      // If the stream is the default stream, synchronize it to ensure all operations are complete.
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void TriangleInfoShort2(const int instanceID_, 
                                     const cv::cudev::PtrStep<short> triList_, 
                                     const cv::cudev::PtrStep<short2> keyPts_,
                                     cv::cudev::PtrStep<float> out_)
  {
    const int triIdx_ = blockDim.x * blockIdx.x + threadIdx.x;

    if(w_triNum == 0 || triIdx_ >= w_triNum[instanceID_])
    {
      return;
    }

    float2 triPoint_[3];

    for(int a = 0; a < 3; a++)
    {
      short indexTmp_ = triList_(triIdx_, a);
      triPoint_[a].x = keyPts_(indexTmp_, 0).x;
      triPoint_[a].y = keyPts_(indexTmp_, 0).y;
    }

    float2 minPt_, maxPt_;
    minPt_.x = min(triPoint_[0].x, min(triPoint_[1].x, triPoint_[2].x));
    minPt_.y = min(triPoint_[0].y, min(triPoint_[1].y, triPoint_[2].y));
    maxPt_.x = max(triPoint_[0].x, max(triPoint_[1].x, triPoint_[2].x));
    maxPt_.y = max(triPoint_[0].y, max(triPoint_[1].y, triPoint_[2].y));

    if(w_validRange[instanceID_][2] < minPt_.x || 
       w_validRange[instanceID_][0] > maxPt_.x || 
       w_validRange[instanceID_][3] < minPt_.y || 
       w_validRange[instanceID_][1] > maxPt_.y)
    {
      // 三角形が有効範囲外なら、出力を無効にする
      return;
    }

    out_(triIdx_, 0) = minPt_.x;
    out_(triIdx_, 1) = minPt_.y;
    out_(triIdx_, 2) = maxPt_.x;
    out_(triIdx_, 3) = maxPt_.y;

    const float area_ = __fmul_rn(0.5, (__fmaf_rn(-triPoint_[1].y, triPoint_[2].x, __fmul_rn(triPoint_[0].y, __fsub_rn(triPoint_[2].x, triPoint_[1].x))) + __fmaf_rn(triPoint_[0].x, __fsub_rn(triPoint_[1].y, triPoint_[2].y), __fmul_rn(triPoint_[1].x, triPoint_[2].y))));
    const float sign_ = area_ < 0 ? -1.0f : 1.0f;
    out_(triIdx_, 4) = sign_;
    out_(triIdx_, 5) = __fmul_rn(__fmul_rn(area_, sign_), 2.0f);
    
    // 各項の係数を事前計算
    out_(triIdx_, 6) = __fmaf_rn(triPoint_[0].y, triPoint_[2].x, __fmul_rn(-triPoint_[0].x, triPoint_[2].y));
    out_(triIdx_, 7) = __fsub_rn(triPoint_[2].y, triPoint_[0].y);
    out_(triIdx_, 8) = __fsub_rn(triPoint_[0].x, triPoint_[2].x);
    
    out_(triIdx_, 9) = __fmaf_rn(triPoint_[0].x, triPoint_[1].y, __fmul_rn(-triPoint_[0].y, triPoint_[1].x));
    out_(triIdx_, 10) = __fsub_rn(triPoint_[0].y, triPoint_[1].y);
    out_(triIdx_, 11) = __fsub_rn(triPoint_[1].x, triPoint_[0].x);
  }

  __global__ void TriangleInfoFloat2(const int instanceID_, 
                                     const cv::cudev::PtrStep<short> triList_, 
                                     const cv::cudev::PtrStep<float2> keyPts_,
                                     cv::cudev::PtrStep<float> out_)
  {
    const int triIdx_ = blockDim.x * blockIdx.x + threadIdx.x;

    if(w_triNum == 0 || triIdx_ >= w_triNum[instanceID_])
    {
      return;
    }

    float2 triPoint_[3];

    for(int a = 0; a < 3; a++)
    {
      short indexTmp_ = triList_(triIdx_, a);
      triPoint_[a].x = keyPts_(indexTmp_, 0).x;
      triPoint_[a].y = keyPts_(indexTmp_, 0).y;
    }
    
    float2 minPt_, maxPt_;
    minPt_.x = min(triPoint_[0].x, min(triPoint_[1].x, triPoint_[2].x));
    minPt_.y = min(triPoint_[0].y, min(triPoint_[1].y, triPoint_[2].y));
    maxPt_.x = max(triPoint_[0].x, max(triPoint_[1].x, triPoint_[2].x));
    maxPt_.y = max(triPoint_[0].y, max(triPoint_[1].y, triPoint_[2].y));

    if(w_validRange[instanceID_][2] < minPt_.x || 
       w_validRange[instanceID_][0] > maxPt_.x || 
       w_validRange[instanceID_][3] < minPt_.y || 
       w_validRange[instanceID_][1] > maxPt_.y)
    {
      // 三角形が有効範囲外なら、出力を無効にする
      return;
    }

    out_(triIdx_, 0) = minPt_.x;
    out_(triIdx_, 1) = minPt_.y;
    out_(triIdx_, 2) = maxPt_.x;
    out_(triIdx_, 3) = maxPt_.y;

    const float area_ = __fmul_rn(0.5, (__fmaf_rn(-triPoint_[1].y, triPoint_[2].x, __fmul_rn(triPoint_[0].y, __fsub_rn(triPoint_[2].x, triPoint_[1].x))) + __fmaf_rn(triPoint_[0].x, __fsub_rn(triPoint_[1].y, triPoint_[2].y), __fmul_rn(triPoint_[1].x, triPoint_[2].y))));
    float sign_ = area_ < 0 ? -1.0f : 1.0f;
    out_(triIdx_, 4) = sign_;
    out_(triIdx_, 5) = area_ * sign_ * 2.0f;
    
    // 各項の係数を事前計算
    out_(triIdx_, 6) = __fmaf_rn(triPoint_[0].y, triPoint_[2].x, __fmul_rn(-triPoint_[0].x, triPoint_[2].y));
    out_(triIdx_, 7) = __fsub_rn(triPoint_[2].y, triPoint_[0].y);
    out_(triIdx_, 8) = __fsub_rn(triPoint_[0].x, triPoint_[2].x);
    
    out_(triIdx_, 9) = __fmaf_rn(triPoint_[0].x, triPoint_[1].y, __fmul_rn(-triPoint_[0].y, triPoint_[1].x));
    out_(triIdx_, 10) = __fsub_rn(triPoint_[0].y, triPoint_[1].y);
    out_(triIdx_, 11) = __fsub_rn(triPoint_[1].x, triPoint_[0].x);
  }

  void LaunchTriangleInfo(const int &instanceID_, 
                          const cv::cuda::GpuMat &triList_, 
                          const cv::cuda::GpuMat &keyPts_, 
                          cv::cuda::GpuMat &out_, 
                          cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(triList_.rows, blockSize_);

    out_.setTo(0, stream_);

    if(keyPts_.type() == CV_16SC2)
    {
      // keyPts_がshort2型の場合
      TriangleInfoShort2<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, triList_, keyPts_, out_);
    }
    else if(keyPts_.type() == CV_32FC2)
    {
      // keyPts_がfloat2型の場合
      TriangleInfoFloat2<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, triList_, keyPts_, out_);
    }
    else
    {
      throw std::runtime_error("Unsupported key points type");
    }

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      // If the stream is the default stream, synchronize it to ensure all operations are complete.
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void ComputeTransMatXY(const int instanceID_, 
                                    const cv::cudev::PtrStep<float> triInfo_, 
                                    const cv::cudev::PtrStep<float> affine1_, 
                                    const cv::cudev::PtrStep<float> affine2_, 
                                    cv::cudev::PtrStep<float> outTrans1X_, 
                                    cv::cudev::PtrStep<float> outTrans1Y_, 
                                    cv::cudev::PtrStep<float> outTrans2X_, 
                                    cv::cudev::PtrStep<float> outTrans2Y_)
  {
    const int x = blockDim.x * blockIdx.x + threadIdx.x;
    const int y = blockDim.y * blockIdx.y + threadIdx.y;

    if(x < w_validRange[instanceID_][0] || x >= w_validRange[instanceID_][2] || y < w_validRange[instanceID_][1] || y >= w_validRange[instanceID_][3])
    {
      return;
    }

    float triInfoPix_[12];

    // 少数三角形用の軽量最適化
    for (int triIdx_ = 0; triIdx_ < w_triNum[instanceID_]; triIdx_++)
    {
      for(int i = 0; i < 12; i++)
      {
        triInfoPix_[i] = triInfo_(triIdx_, i);
      }
      // 境界ボックスの高速チェック（無効チェックと統合）
      const float minX = triInfoPix_[0];
      const float minY = triInfoPix_[1];

      // 無効な三角形または明らかに範囲外の場合はスキップ
      if(triInfoPix_[0] < 0 || x < triInfoPix_[0] || y < triInfoPix_[1])
      {
        continue;
      }
      
      // 上限チェック
      if(x > triInfoPix_[2] || y > triInfoPix_[3])
      {
        continue;
      }
        
      // 重心座標の段階的計算（早期終了で効率化）
      const float s1 = __fmul_rn(__fmaf_rn(triInfoPix_[8], y, __fmaf_rn(triInfoPix_[7], x, triInfoPix_[6])), triInfoPix_[4]);

      if(s1 < 0) continue;

      const float s2 = __fmul_rn(__fmaf_rn(triInfoPix_[11], y, __fmaf_rn(triInfoPix_[10], x, triInfoPix_[9])), triInfoPix_[4]);

      if(s2 < 0) continue;

      const float s3 = __fsub_rn(__fsub_rn(triInfoPix_[5], s1), s2);

      if(s3 >= 0)
      {
        // マッド演算での最適化
        outTrans1X_(y, x) = __fmaf_rn(affine1_(triIdx_,0), x, __fmaf_rn(affine1_(triIdx_,1), y, affine1_(triIdx_,2)));
        outTrans1Y_(y, x) = __fmaf_rn(affine1_(triIdx_,3), x, __fmaf_rn(affine1_(triIdx_,4), y, affine1_(triIdx_,5)));
        outTrans2X_(y, x) = __fmaf_rn(affine2_(triIdx_,0), x, __fmaf_rn(affine2_(triIdx_,1), y, affine2_(triIdx_,2)));
        outTrans2Y_(y, x) = __fmaf_rn(affine2_(triIdx_,3), x, __fmaf_rn(affine2_(triIdx_,4), y, affine2_(triIdx_,5)));
        return;
      }
    }
  }

  void LaunchComputeTransMatXY(const int &instanceID_, 
                               const cv::cuda::GpuMat &triInfo_, 
                               const std::array<cv::cuda::GpuMat, 2> &affine_, 
                               std::array<std::array<cv::cuda::GpuMat, 2>, 2> &out_, 
                               cv::cuda::Stream &stream_)
  {
    static const dim3 block_(16, 16);
    const dim3 grid_(cv::cudev::divUp(out_[0][0].cols, block_.x), cv::cudev::divUp(out_[0][0].rows, block_.y));

    out_[0][0].setTo(0, stream_);
    out_[0][1].setTo(0, stream_);
    out_[1][0].setTo(0, stream_);
    out_[1][1].setTo(0, stream_);

    ComputeTransMatXY<<<grid_, block_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, triInfo_, affine_[0], affine_[1], out_[0][0], out_[0][1], out_[1][0], out_[1][1]);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // If the stream is the default stream, synchronize it to ensure all operations are complete.
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void DensityFilterKeyPts(const int instanceID_, 
                                      const cv::cudev::PtrStep<short2> inKey_, 
                                      cv::cudev::PtrStep<uchar> validMap_, 
                                      cv::cudev::PtrStep<short2> outKey_)
  {
    for(int idx_ = 0; idx_ < w_keyNum[instanceID_]; idx_++)
    {
      const short2 keyPix_ = inKey_(idx_, 0);

      if(keyPix_.x < 0 || keyPix_.x >= w_imgSize[instanceID_][0] || keyPix_.y < 0 || keyPix_.y >= w_imgSize[instanceID_][1])
      {
        outKey_(idx_, 0).x = -1;
        outKey_(idx_, 0).y = -1;

        continue;
      }

      if(validMap_(keyPix_.y, keyPix_.x) == 1)
      {
        outKey_(idx_, 0).x = -1;
        outKey_(idx_, 0).y = -1;

        continue;
      }

      outKey_(idx_, 0) = keyPix_;
      
      for(int w = -w_gridRadius[instanceID_]; w < w_gridRadius[instanceID_]; w++)
      {
        for(int h = -w_gridRadius[instanceID_]; h < w_gridRadius[instanceID_]; h++)
        {
          int x_ = keyPix_.x + w;
          int y_ = keyPix_.y + h;

          if(x_ < 0 || x_ >= w_imgSize[instanceID_][0] || y_ < 0 || y_ >= w_imgSize[instanceID_][1])
          {
            continue;
          }

          validMap_(y_, x_) = 1;
        }
      }
    }
  }

  void LaunchDensityFilterKeyPts(const int &instanceID_, 
                                 const cv::cuda::GpuMat &inKey_, 
                                 cv::cuda::GpuMat &validMap_, 
                                 cv::cuda::GpuMat &outKey_, 
                                 cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(inKey_.rows, blockSize_);

    if(validMap_.type() != CV_8U)
    {
      throw std::runtime_error("validMap_ must be of type CV_8UC1 and match the image size.");
      return;
    }
    
    validMap_.setTo(0, stream_);
    DensityFilterKeyPts<<<1, 1, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, inKey_, validMap_, outKey_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // If the stream is the default stream, synchronize it to ensure all operations are complete.
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void RangeFilterKeyPts(const int instanceID_, 
                                    cv::cudev::PtrStep<short2> keyPts1_,
                                    cv::cudev::PtrStep<short2> keyPts2_)
  {
    const int idx_ = blockDim.x * blockIdx.x + threadIdx.x;
    const short2 keyPix1_ = keyPts1_(idx_, 0);
    const short2 keyPix2_ = keyPts2_(idx_, 0);

    if(keyPix1_.x < 0 || keyPix1_.x >= w_imgSize[instanceID_][0] || keyPix1_.y < 0 || keyPix1_.y >= w_imgSize[instanceID_][1] ||
       keyPix2_.x < 0 || keyPix2_.x >= w_imgSize[instanceID_][0] || keyPix2_.y < 0 || keyPix2_.y >= w_imgSize[instanceID_][1])
    {
      // 範囲外のキー点は無効とする
      keyPts1_(idx_, 0).x = -1;
      keyPts1_(idx_, 0).y = -1;
      keyPts2_(idx_, 0).x = -1;
      keyPts2_(idx_, 0).y = -1;
    }
  }

  void LaunchRangeFilterKeyPts(const int &instanceID_, 
                               cv::cuda::GpuMat &keyPts1_, 
                               cv::cuda::GpuMat &keyPts2_, 
                               cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(keyPts1_.rows, blockSize_);

    RangeFilterKeyPts<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, keyPts1_, keyPts2_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // If the stream is the default stream, synchronize it to ensure all operations are complete.
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }
}