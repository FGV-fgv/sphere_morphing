#include "lightglue_onnx/simple_superpoint.cuh"
#include <opencv2/cudev.hpp>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

namespace SimpleSuperPoint
{
  static const short MAX_INSTANCES_NUM = 16;
  static short w_imgNum[MAX_INSTANCES_NUM];

  __constant__ int w_bufferSize[MAX_INSTANCES_NUM];

  __constant__ int w_featureNum[MAX_INSTANCES_NUM];

  __constant__ float w_resizeRatio[MAX_INSTANCES_NUM];

  __constant__ int w_modelSize[MAX_INSTANCES_NUM][2];
  //? w_modelSize[0] … model input image width
  //? w_modelSize[1] … model input image height

  __device__ int w_validNum[MAX_INSTANCES_NUM];

  __device__ float w_validScore[MAX_INSTANCES_NUM];

  void SetParams(const int &instanceID_, const cv::Size &modelSize_, const int &batchNum_, const float &resizeRatio_, const int &featureNum_, const float &score_)
  {
    const int modelSizeTmp_[2] = {(int)modelSize_.width, (int)modelSize_.height};
    cudaMemcpyToSymbol(w_modelSize, modelSizeTmp_, 2*sizeof(int), instanceID_*2*sizeof(int));

    const int bufferSizeTmp_[1] = {(int)(modelSize_.width*modelSize_.height)};
    cudaMemcpyToSymbol(w_bufferSize, bufferSizeTmp_, sizeof(int), instanceID_*sizeof(int));

    const float resizeRatioTmp_[1] = {resizeRatio_};
    cudaMemcpyToSymbol(w_resizeRatio, resizeRatioTmp_, sizeof(float), instanceID_*sizeof(float));

    const int featureNumTmp_[1] = {(int)featureNum_};
    cudaMemcpyToSymbol(w_featureNum, featureNumTmp_, sizeof(int), instanceID_*sizeof(int));

    const float scoreTmp_[1] = {score_};
    cudaMemcpyToSymbol(w_validScore, scoreTmp_, sizeof(float), instanceID_*sizeof(float));

    w_imgNum[instanceID_] = (short)batchNum_;
  }

  // インスタンス管理用のグローバル変数
  static int w_nextInstanceId = 0;
  static std::mutex w_instanceMutex;

  // インスタンスIDを取得する関数
  int GetInstanceID()
  {
    std::lock_guard<std::mutex> lock_(w_instanceMutex);
    if(w_nextInstanceId >= MAX_INSTANCES_NUM)
    {
      throw std::runtime_error("Maximum number of instances exceeded");
    }
    return w_nextInstanceId++;
  }

  __global__ void PreSuperPoint(const int instanceID_, 
                                const cv::cudev::PtrStep<uchar3> src_, 
                                const int offset_, 
                                cv::cudev::PtrStep<float> dst_)
  {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x < 0 || w_modelSize[instanceID_][0] <= x  || y < 0 || w_modelSize[instanceID_][1] <= y)
    {
      return;
    }

    const uchar3 inPix_ = src_(y, x);

    const int dstIdx_ = y*w_modelSize[instanceID_][0] + x;

    if(dstIdx_ >= w_bufferSize[instanceID_])
    {
      return;
    }

    dst_[dstIdx_+offset_] = (0.299f*inPix_.x + 0.587f*inPix_.y + 0.114f*inPix_.z)/255.0f;
  }

  void LaunchPreSuperPoint(const int &instanceID_, 
                           const cv::cuda::GpuMat &in_, 
                           const int &orderFlag_, 
                           cv::cuda::GpuMat &out_, 
                           cv::cuda::Stream &stream_)
  {
    static const dim3 block_(16, 16);
    const dim3 grid_(cv::cudev::divUp(in_.cols, block_.x), cv::cudev::divUp(in_.rows, block_.y));

    if(orderFlag_ < 0 || w_imgNum[instanceID_] <= orderFlag_)
    {
      throw std::runtime_error("Invalid orderFlag value");

      return;
    }

    PreSuperPoint<<<grid_, block_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, in_, in_.rows*in_.cols*orderFlag_, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void ExtractDescriptorsFromTensor(const int instanceID_, 
                                               const float* desTensor_, 
                                               const int offset_, 
                                               cv::cudev::PtrStep<float> out_)
  {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(y < 0 || w_featureNum[instanceID_] <= y || x < 0 || 256 <= x)
    {
      return;
    }

    out_(y, x) = desTensor_[(y+offset_)*256+x];
  }

  void LaunchExtractDescriptorsFromTensor(const int &instanceID_, 
                                          const float* desTensor_, 
                                          const int &orderFlag_, 
                                          cv::cuda::GpuMat &out_, 
                                          cv::cuda::Stream &stream_)
  {
    static const dim3 block_(16, 16);
    const dim3 grid_(cv::cudev::divUp(out_.cols, block_.x), cv::cudev::divUp(out_.rows, block_.y));

    if(orderFlag_ < 0 || w_imgNum[instanceID_] <= orderFlag_)
    {
      throw std::runtime_error("Invalid orderFlag value");

      return;
    }

    out_.setTo(0, stream_);

    ExtractDescriptorsFromTensor<<<grid_, block_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, desTensor_, orderFlag_*out_.rows, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void ExtractKeyPtsFromTensor(const int instanceID_, 
                                          const int64_t* key_, 
                                          const int offset_, 
                                          const int maxNum_, 
                                          cv::cudev::PtrStep<short2> out_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || w_featureNum[instanceID_] <= idx_)
    {
      return;
    }

    const int keyIdx_ = idx_ + offset_;

    if(keyIdx_ < offset_ || maxNum_ <= keyIdx_)
    {
      return;
    }

    out_(idx_, 0).x = key_[keyIdx_*2];
    out_(idx_, 0).y = key_[keyIdx_*2+1];
  }

  void LaunchExtractKeyPtsFromTensor(const int &instanceID_, 
                                     const int64_t* keyTensor_, 
                                     const int &orderFlag_, 
                                     cv::cuda::GpuMat &out_, 
                                     cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(out_.rows, blockSize_);

    if(orderFlag_ < 0 || w_imgNum[instanceID_] <= orderFlag_)
    {
      throw std::runtime_error("Invalid orderFlag value");

      return;
    }

    out_.setTo(cv::Scalar(-1, -1), stream_);

    ExtractKeyPtsFromTensor<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, static_cast<const int64_t*>(keyTensor_), orderFlag_*out_.rows, (orderFlag_+1)*out_.rows, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void ExtractScoreFromTensor(const int instanceID_, 
                                          const float* score_, 
                                          const int offset_, 
                                          const int maxNum_, 
                                          cv::cudev::PtrStep<float> out_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || w_featureNum[instanceID_] <= idx_)
    {
      return;
    }

    const int keyIdx_ = idx_ + offset_;

    if(keyIdx_ < offset_ || maxNum_ <= keyIdx_)
    {
      return;
    }

    out_(idx_, 0) = score_[keyIdx_];
  }

  void LaunchExtractScoreFromTensor(const int &instanceID_, 
                                     const float* scoreTensor_, 
                                     const int &orderFlag_, 
                                     cv::cuda::GpuMat &out_, 
                                     cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(out_.rows, blockSize_);

    if(orderFlag_ < 0 || w_imgNum[instanceID_] <= orderFlag_)
    {
      throw std::runtime_error("Invalid orderFlag value");

      return;
    }

    out_.setTo(-1, stream_);

    stream_.waitForCompletion();

    ExtractScoreFromTensor<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, static_cast<const float*>(scoreTensor_), orderFlag_*out_.rows, (orderFlag_+1)*out_.rows, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void ExtractGoodKeysPairs(const int instanceID_, 
                                       const cv::cudev::PtrStep<short2> inKey1_, 
                                       const cv::cudev::PtrStep<short2> inKey2_, 
                                       const cv::cudev::PtrStep<short2> matches_, 
                                       const int goodMatchNum_, 
                                       cv::cudev::PtrStep<short2> out1_, 
                                       cv::cudev::PtrStep<short2> out2_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || goodMatchNum_ <= idx_)
    {
      return;
    }

    const short2 matchPix_ = matches_(idx_, 0);

    if(matchPix_.x < 0 || w_featureNum[instanceID_] <= matchPix_.x || matchPix_.y < 0 || w_featureNum[instanceID_] <= matchPix_.y)
    {
      out1_(idx_, 0).x = -1;
      out1_(idx_, 0).y = -1;
      out2_(idx_, 0).x = -1;
      out2_(idx_, 0).y = -1;
      return;
    }

    short2 inPix1_ = inKey1_(matchPix_.x, 0);
    short2 inPix2_ = inKey2_(matchPix_.y, 0);

    if(inPix1_.x < 0 || w_modelSize[instanceID_][0] <= inPix1_.x || inPix1_.y < 0 || w_modelSize[instanceID_][1] <= inPix1_.y ||
       inPix2_.x < 0 || w_modelSize[instanceID_][0] <= inPix2_.x || inPix2_.y < 0 || w_modelSize[instanceID_][1] <= inPix2_.y)
    {
      out1_(idx_, 0).x = -1;
      out1_(idx_, 0).y = -1;
      out2_(idx_, 0).x = -1;
      out2_(idx_, 0).y = -1;

      return;
    }

    out1_(idx_, 0).x = inPix1_.x * w_resizeRatio[instanceID_];
    out1_(idx_, 0).y = inPix1_.y * w_resizeRatio[instanceID_];

    out2_(idx_, 0).x = inPix2_.x * w_resizeRatio[instanceID_];
    out2_(idx_, 0).y = inPix2_.y * w_resizeRatio[instanceID_];

    // if((abs(out1_(idx_, 0).y - out2_(idx_, 0).y) > w_wholeSize[1]*0.1 || out1_(idx_, 0).x <= out2_(idx_, 0).x)
    //   && abs(out1_(idx_, 0).x - out2_(idx_, 0).x) > w_wholeSize[0]*0.05)
    if(abs(out1_(idx_, 0).y - out2_(idx_, 0).y) > w_modelSize[instanceID_][1]*0.1)
    {
      out1_(idx_, 0).x = -1;
      out1_(idx_, 0).y = -1;
      out2_(idx_, 0).x = -1;
      out2_(idx_, 0).y = -1;
    }
  }

  void LaunchExtractGoodKeysPairs(const int &instanceID_, 
                                  const cv::cuda::GpuMat &inkey1_, 
                                  const cv::cuda::GpuMat &inkey2_, 
                                  const cv::cuda::GpuMat &match_, 
                                  cv::cuda::GpuMat &outKey1_, 
                                  cv::cuda::GpuMat &outKey2_, 
                                  cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;

    outKey1_.setTo(cv::Scalar(-1, -1), stream_);
    outKey2_.setTo(cv::Scalar(-1, -1), stream_);

    if(match_.rows <= 0)
    {
      return;
    }
    const int gridSize_ = cv::cudev::divUp(match_.rows, blockSize_);
    
    ExtractGoodKeysPairs<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, inkey1_, inkey2_, match_, match_.rows, outKey1_, outKey2_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void FeaturePtsConverter16SC2(const int instanceID_, 
                                           const cv::cudev::PtrStep<short2> transMat_, 
                                           const int featureNum_,
                                           const int width_,
                                           const int height_,
                                           cv::cudev::PtrStep<short2> keyPts_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || featureNum_ <= idx_)
    {
      return;
    }

    const short2 inPix_ = keyPts_(idx_, 0);

    if(inPix_.x < 0 || width_ <= inPix_.x || inPix_.y < 0 || height_ <= inPix_.y)
    {
      keyPts_(idx_, 0).x = -1;
      keyPts_(idx_, 0).y = -1;

      return;
    }

    keyPts_(idx_, 0).x = transMat_(inPix_.y, inPix_.x).x;
    keyPts_(idx_, 0).y = transMat_(inPix_.y, inPix_.x).y;
  }

  __global__ void FeaturePtsConverter32F(const int instanceID_, 
                                           const cv::cudev::PtrStep<float> transMatX_, 
                                           const cv::cudev::PtrStep<float> transMatY_, 
                                           const int featureNum_,
                                           const int width_,
                                           const int height_,
                                           cv::cudev::PtrStep<short2> keyPts_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || featureNum_ <= idx_)
    {
      return;
    }

    const short2 inPix_ = keyPts_(idx_, 0);

    if(inPix_.x < 0 || width_ <= inPix_.x || inPix_.y < 0 || height_ <= inPix_.y)
    {
      keyPts_(idx_, 0).x = -1;
      keyPts_(idx_, 0).y = -1;

      return;
    }

    keyPts_(idx_, 0).x = (short)transMatX_(inPix_.y, inPix_.x);
    keyPts_(idx_, 0).y = (short)transMatY_(inPix_.y, inPix_.x);
  }

  void LaunchFeaturePtsConverter(const int &instanceID_, 
                                 const cv::cuda::GpuMat &transMat_, 
                                 cv::cuda::GpuMat &keyPts_, 
                                 cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(keyPts_.rows, blockSize_);

    FeaturePtsConverter16SC2<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, transMat_, keyPts_.rows, transMat_.cols, transMat_.rows, keyPts_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  void LaunchFeaturePtsConverter(const int &instanceID_, 
                                 const cv::cuda::GpuMat &transMatX_, 
                                 const cv::cuda::GpuMat &transMatY_, 
                                 cv::cuda::GpuMat &keyPts_, 
                                 cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(keyPts_.rows, blockSize_);

    FeaturePtsConverter32F<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, transMatX_, transMatY_, keyPts_.rows, transMatX_.cols, transMatX_.rows, keyPts_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void FeatureInvalid16SC2(const int instanceID_, 
                                      const cv::cuda::PtrStep<short2> validMap_, 
                                      const bool reverseFlag_,
                                      const int keyPtsNum_,
                                      const int width_,
                                      const int height_,
                                      cv::cuda::PtrStep<short2> keyPts_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_ < 0 || keyPtsNum_ <= idx_) 
    {
      return;
    }

    short2 inPix_ = keyPts_(idx_, 0);
    if(inPix_.x < 0 || width_ <= inPix_.x || inPix_.y < 0 || height_ <= inPix_.y)
    {
      keyPts_(idx_, 0) = make_short2(-1, -1);
      return;
    }

    short2 validPix_ = validMap_(inPix_.y, inPix_.x);
    if((validPix_.x < 0 || validPix_.y < 0) && !reverseFlag_)
    {
      keyPts_(idx_, 0) = make_short2(-1, -1);
    }
    else if((validPix_.x >= 0 && validPix_.y >= 0) && reverseFlag_)
    {
      keyPts_(idx_, 0) = make_short2(-1, -1);
    }
    else
    {
      keyPts_(idx_, 0) = inPix_;
    }
  }

  __global__ void FeatureInvalid8U(const int instanceID_, 
                                   const cv::cuda::PtrStep<uchar> validMap_, 
                                   const bool reverseFlag_,
                                   const int keyPtsNum_,
                                   const int width_,
                                   const int height_,
                                   cv::cuda::PtrStep<short2> keyPts_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_ < 0 || keyPtsNum_ <= idx_) 
    {
      return;
    }

    short2 inPix_ = keyPts_(idx_, 0);
    if(inPix_.x < 0 || width_ <= inPix_.x || inPix_.y < 0 || height_ <= inPix_.y)
    {
      keyPts_(idx_, 0) = make_short2(-1, -1);
      return;
    }

    uchar validPix_ = validMap_(inPix_.y, inPix_.x);
    if(validPix_ == 0 && !reverseFlag_)
    {
      keyPts_(idx_, 0) = make_short2(-1, -1);
    }
    else if(validPix_ > 0 && reverseFlag_)
    {
      keyPts_(idx_, 0) = make_short2(-1, -1);
    }
    else
    {
      keyPts_(idx_, 0) = inPix_;
    }
  }

  __global__ void FeatureInvalid32F(const int instanceID_, 
                                    const cv::cuda::PtrStep<float> validMap_, 
                                    const bool reverseFlag_,
                                    const int keyPtsNum_,
                                    const int width_,
                                    const int height_,
                                    cv::cuda::PtrStep<short2> keyPts_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_ < 0 || keyPtsNum_ <= idx_) 
    {
      return;
    }

    short2 inPix_ = keyPts_(idx_, 0);
    if(inPix_.x < 0 || width_ <= inPix_.x || inPix_.y < 0 || height_ <= inPix_.y)
    {
      keyPts_(idx_, 0) = make_short2(-1, -1);
      return;
    }

    float validPix_ = validMap_(inPix_.y, inPix_.x);
    if(validPix_ < 0 && !reverseFlag_)
    {
      keyPts_(idx_, 0) = make_short2(-1, -1);
    }
    else if(validPix_ >= 0 && reverseFlag_)
    {
      keyPts_(idx_, 0) = make_short2(-1, -1);
    }
    else
    {
      keyPts_(idx_, 0) = inPix_;
    }
  }

  void LaunchFeatureInvalid(const int &instanceID_,
                            const cv::cuda::GpuMat &validMap_, 
                            const bool &reverseFlag_,
                            cv::cuda::GpuMat &keyPts_, 
                            cv::cuda::Stream &stream_)
  {
    const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(keyPts_.rows, blockSize_);

    if(validMap_.type() == CV_16SC2)
    {
      FeatureInvalid16SC2<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, validMap_, reverseFlag_, keyPts_.rows, validMap_.cols, validMap_.rows, keyPts_);
    }
    else if(validMap_.type() == CV_8U)
    {
      FeatureInvalid8U<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, validMap_, reverseFlag_, keyPts_.rows, validMap_.cols, validMap_.rows, keyPts_);
    }
    else if(validMap_.type() == CV_32F)
    {
      FeatureInvalid32F<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, validMap_, reverseFlag_, keyPts_.rows, validMap_.cols, validMap_.rows, keyPts_);
    }
    else
    {
      throw std::runtime_error("Unsupported valid map type");
      return;
    }

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void FeatureCoordinator(const int instanceID_,
                                     const int keyNum_,
                                     cv::cuda::PtrStep<short2> keyPts1_,
                                     cv::cuda::PtrStep<short2> keyPts2_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_ < 0 || keyNum_ <= idx_) 
    {
      return;
    }

    short2 keyPix1_ = keyPts1_(idx_, 0);
    short2 keyPix2_ = keyPts2_(idx_, 0);

    if(keyPix1_.x < 0 || keyPix1_.y < 0 || keyPix2_.x < 0 || keyPix2_.y < 0)
    {
      keyPts1_(idx_, 0) = make_short2(-1, -1);
      keyPts2_(idx_, 0) = make_short2(-1, -1);
    }
    else
    {
      atomicAdd(&(w_validNum[instanceID_]), 1);
    }
  }

  int LaunchFeatureCoordinator(const int &instanceID_,
                               cv::cuda::GpuMat &keyPts1_,
                               cv::cuda::GpuMat &keyPts2_,
                               cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(keyPts1_.rows, blockSize_);
    int validNum_ = 0;

    if(keyPts1_.rows != keyPts2_.rows || keyPts1_.type() != keyPts2_.type())
    {
      throw std::runtime_error("Key points matrices must have the same size and type");
      return -1;
    }

    cudaMemcpyToSymbol(w_validNum, &validNum_, sizeof(int), instanceID_*sizeof(int));
    
    // 特徴点をチェックしてカウント
    FeatureCoordinator<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, keyPts1_.rows, keyPts1_, keyPts2_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
    else
    {
      // ストリーム同期してカウント結果を取得
      stream_.waitForCompletion();
    }
        
    // デバイスメモリからホストメモリにカウント結果をコピー
    cudaMemcpyFromSymbol(&validNum_, w_validNum, sizeof(int), instanceID_*sizeof(int));

    return validNum_;
  }

  __global__ void ChangeValidMap(const int instanceID_,
                                 const int keyNum_,
                                 const int radius_,
                                 const cv::cuda::PtrStep<short2> inKey_,
                                 const int mapHight_,
                                 const int mapWidth_,
                                 cv::cuda::PtrStep<short> validMap_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_ < 0 || keyNum_ <= idx_) 
    {
      return;
    }

    short2 keyPix_ = inKey_(idx_, 0);
    if(keyPix_.x < 0 || mapWidth_ <= keyPix_.x || keyPix_.y < 0 || mapHight_ <= keyPix_.y)
    {
      return;
    }

    for(int y = -radius_; y <= radius_; y++)
    {
      for(int x = -radius_; x <= radius_; x++)
      {
        if(__fmaf_rn(x, x, __fmul_rn(y,y)) <= __fmul_rn(radius_,radius_))
        {
          int newX_ = keyPix_.x + x;
          int newY_ = keyPix_.y + y;

          if(0 <= newX_ && newX_ < mapWidth_ && 0 <= newY_ && newY_ < mapHight_)
          {
            validMap_(newY_, newX_) = 1;
          }
        }
      }
    }
  }

  void LaunchChangeValidMap(const int &instanceID_, const cv::cuda::GpuMat &inKey_, const int &radius_, cv::cuda::GpuMat &validMap_, cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(inKey_.rows, blockSize_);
    
    validMap_.setTo(0, stream_);

    ChangeValidMap<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, inKey_.rows, radius_, inKey_, validMap_.size().width, validMap_.size().height, validMap_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
    else
    {
      // ストリーム同期してカウント結果を取得
      stream_.waitForCompletion();
    }
  }

  __global__ void FeatureFilter(const int instanceID_,
                                const int keyNum_,
                                const cv::cuda::PtrStep<short> validMap_,
                                const int mapHight_,
                                const int mapWidth_,
                                cv::cuda::PtrStep<short2> outKey_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_ < 0 || keyNum_ <= idx_) 
    {
      return;
    }

    short2 keyPix_ = outKey_(idx_, 0);
    if(keyPix_.x < 0 || mapWidth_ <= keyPix_.x || keyPix_.y < 0 || mapHight_ <= keyPix_.y)
    {
      outKey_(idx_, 0) = make_short2(-1, -1);

      return;
    }

    if(validMap_(keyPix_.y, keyPix_.x) == 1)
    {
      outKey_(idx_, 0) = make_short2(-1, -1);

      return;
    }
  }

  void LaunchFeatureFilter(const int &instanceID_, const cv::cuda::GpuMat &validMap_, cv::cuda::GpuMat &outKey_, cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(outKey_.rows, blockSize_);

    FeatureFilter<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, outKey_.rows, validMap_, validMap_.size().width, validMap_.size().height, outKey_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
    else
    {
      // ストリーム同期してカウント結果を取得
      stream_.waitForCompletion();
    }
  }

  __global__ void FeatureValidRange(const int instanceID_, 
                                    const int keyPtsNum_,
                                    const int startX_,
                                    const int startY_,
                                    const int width_,
                                    const int height_,
                                    cv::cuda::PtrStep<short2> keyPts_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_ < 0 || keyPtsNum_ <= idx_) 
    {
      return;
    }

    short2 inPix_ = keyPts_(idx_, 0);
    if(!(startX_ <= inPix_.x && inPix_.x < width_+startX_ && startY_ <= inPix_.y && inPix_.y < height_+startY_))
    {
      keyPts_(idx_, 0) = make_short2(-1, -1);
    }
  }

  __global__ void FeatureInvalidRange(const int instanceID_, 
                                      const int keyPtsNum_,
                                      const int startX_,
                                      const int startY_,
                                      const int width_,
                                      const int height_,
                                      cv::cuda::PtrStep<short2> keyPts_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_ < 0 || keyPtsNum_ <= idx_) 
    {
      return;
    }

    short2 inPix_ = keyPts_(idx_, 0);
    if(startX_ <= inPix_.x && inPix_.x < width_+startX_ && startY_ <= inPix_.y && inPix_.y < height_+startY_)
    {
      keyPts_(idx_, 0) = make_short2(-1, -1);
    }
  }

  void LaunchFeatureRangeFilter(const int &instanceID_, 
                                const cv::Rect &validRect_, 
                                const bool &isValid_, 
                                cv::cuda::GpuMat &outKey_, 
                                cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(outKey_.rows, blockSize_);

    if(isValid_)
    {
      FeatureValidRange<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, outKey_.rows, validRect_.x, validRect_.y, validRect_.width, validRect_.height, outKey_);
    }
    else
    {
      FeatureInvalidRange<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, outKey_.rows, validRect_.x, validRect_.y, validRect_.width, validRect_.height, outKey_);
    }

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
    else
    {
      // ストリーム同期してカウント結果を取得
      stream_.waitForCompletion();
    }
  }

  __global__ void MakeMatchMask(const int instanceID_, 
                                const cv::cudev::PtrStep<float> score1_, 
                                const cv::cudev::PtrStep<float> score2_, 
                                const int featureNum_,
                                cv::cudev::PtrStep<uchar> outMask_)
  {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x < 0 || featureNum_ <= x || y < 0 || featureNum_ <= y)
    {
      return;
    }

    const float score1Pix_ = score1_(x, 0);
    const float score2Pix_ = score2_(y, 0);

    // printf("MakeMatchMask: score1Pix: %f, score2Pix: %f\n",score1Pix_, score2Pix_);

    if(score1Pix_ > w_validScore[instanceID_] && score2Pix_ > w_validScore[instanceID_])
    {
      outMask_(y, x) = 255;
    }
    else
    {
      outMask_(y, x) = 0;
    }
  }

  void LaunchMakeMatchMask(const int &instanceID_, 
                           const cv::cuda::GpuMat &score1_, 
                           const cv::cuda::GpuMat &score2_, 
                           cv::cuda::GpuMat &outMask_, 
                           cv::cuda::Stream &stream_)
  {
    static const dim3 block_(16, 16);
    const dim3 grid_(cv::cudev::divUp(outMask_.cols, block_.x), cv::cudev::divUp(outMask_.rows, block_.y));

    outMask_.setTo(0, stream_);

    MakeMatchMask<<<grid_, block_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, score1_, score2_, score1_.rows, outMask_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }
}