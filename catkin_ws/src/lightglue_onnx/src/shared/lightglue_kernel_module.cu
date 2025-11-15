#include "lightglue_onnx/lightglue_kernel_module.cuh"
#include <opencv2/cudev.hpp>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

namespace LightGlue
{
  __constant__ int w_params[5];
  //? w_lightglue_param[0] … input image width
  //? w_lightglue_param[1] … input image height
  //? w_lightglue_param[2] … Buffer size
  //? w_lightglue_param[3] … Feature Max Num
  //? w_lightglue_param[4] … Resize Ratio

  __constant__ int w_desNum;

  void setParams(const int* params_)
  {
    cudaMemcpyToSymbol(w_params, params_, 5*sizeof(int));
    
    int paramsTmp_[1] = {params_[3]*256};
    cudaMemcpyToSymbol(w_desNum, paramsTmp_, 1*sizeof(int));
  }

  __constant__ int w_preOffest;

  __global__ void PreSuperPoint(const cv::cudev::PtrStep<uchar3> src_, cv::cudev::PtrStep<float> dst_)
  {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x < 0 || w_params[0] <= x  || y < 0 || w_params[1] <= y)
    {
      return;
    }

    const uchar3 inPix_ = src_(y, x);
    const int dstIdx_ = y*w_params[0] + x;

    if(dstIdx_ >= w_params[2])
    {
      return;
    }

    dst_[dstIdx_+w_preOffest] = (0.299f*inPix_.x + 0.587f*inPix_.y + 0.114f*inPix_.z)/255.0f;
  }

  void LaunchPreSuperPoint(const cv::cuda::GpuMat &src_, const int order_, cv::cuda::GpuMat &out_)
  {
    static const dim3 block_(16, 16);
    static const dim3 grid_(cv::cudev::divUp(src_.cols, block_.x), cv::cudev::divUp(src_.rows, block_.y));

    if(order_ == 0)
    {
      static const int preOffest_[1] ={0};
      cudaMemcpyToSymbol(w_preOffest, preOffest_, 1*sizeof(int));
    }
    else if(order_ == 1)
    {
      static const int preOffest_[1] ={src_.cols*src_.rows};
      cudaMemcpyToSymbol(w_preOffest, preOffest_, 1*sizeof(int));
    }
    else if(order_ == 2)
    {
      static const int preOffest_[1] ={src_.cols*src_.rows*2};
      cudaMemcpyToSymbol(w_preOffest, preOffest_, 1*sizeof(int));
    }
    else
    {
      CV_Error(cv::Error::StsBadArg, "Invalid order");
    }

    PreSuperPoint<<<grid_, block_>>>(src_, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }

  void LaunchPreSuperPoint(const cv::cuda::GpuMat &src_, const int order_, cv::cuda::GpuMat &out_, cudaStream_t &stream_)
  {
    static const dim3 block_(16, 16);
    static const dim3 grid_(cv::cudev::divUp(src_.cols, block_.x), cv::cudev::divUp(src_.rows, block_.y));

    if(order_ == 0)
    { 
      static const int preOffest_[1] ={0};
      cudaMemcpyToSymbol(w_preOffest, preOffest_, 1*sizeof(int));
    }
    else if(order_ == 1)
    {
      static const int preOffest_[1] ={src_.cols*src_.rows};
      cudaMemcpyToSymbol(w_preOffest, preOffest_, 1*sizeof(int));
    }
    else if(order_ == 2)
    {
      static const int preOffest_[1] ={src_.cols*src_.rows*2};
      cudaMemcpyToSymbol(w_preOffest, preOffest_, 1*sizeof(int));
    }
    else
    {
      CV_Error(cv::Error::StsBadArg, "Invalid order");
    }

    PreSuperPoint<<<grid_, block_, 0, stream_>>>(src_, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
  }

  __global__ void OutKeyReinitilazeShort(cv::cudev::PtrStep<short2> src_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || w_params[3] <= idx_)
    {
      return;
    }

    src_(idx_, 0).x = -1;
    src_(idx_, 0).y = -1;
  }

  __global__ void OutKeyReinitilazeFloat(cv::cudev::PtrStep<float2> src_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || w_params[3] <= idx_)
    {
      return;
    }

    src_(idx_, 0).x = -1.0f;
    src_(idx_, 0).y = -1.0f;
  }

  void LaunchOutKeyReinitilaze(cv::cuda::GpuMat &in_)
  {
    static const int blockSize_ = 32;
    static const int gridSize_ = cv::cudev::divUp(in_.rows, blockSize_);

    if(in_.type() == CV_16SC2)
    {
      OutKeyReinitilazeShort<<<gridSize_, blockSize_>>>(in_);
    }
    else if(in_.type() == CV_32FC2)
    {
      OutKeyReinitilazeShort<<<gridSize_, blockSize_>>>(in_);
    }
    else
    {
      CV_Error(cv::Error::StsBadArg, "Invalid type of out_");
    }

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }

  __constant__ int w_matchNum;

  __global__ void ExtractFromTensor(const int64_t* key_, const int64_t* match_, cv::cudev::PtrStep<short2> outKey1_, cv::cudev::PtrStep<short2> outKey2_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || w_matchNum*3 <= idx_)
    {
      return;
    }

    const int64_t keyIdx1_ = match_[idx_*3+1];
    const int64_t keyIdx2_ = match_[idx_*3+2];

    if(keyIdx1_ < 0 || w_params[3] <= keyIdx1_)
    {
      return;
    }
    if(keyIdx2_ < 0 || w_params[3] <= keyIdx2_)
    {
      return;
    }

    outKey1_(idx_, 0).x = key_[keyIdx1_*2]*w_params[4];
    outKey1_(idx_, 0).y = key_[keyIdx1_*2+1]*w_params[4];

    outKey2_(idx_, 0).x = key_[(w_params[3]+keyIdx2_)*2]*w_params[4];
    outKey2_(idx_, 0).y = key_[(w_params[3]+keyIdx2_)*2+1]*w_params[4];
  }

  void LaunchExtractFromTensor(const int64_t* key_, const int64_t* match_, const int matchNum_, cv::cuda::GpuMat &outKey1_, cv::cuda::GpuMat &outKey2_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(matchNum_, blockSize_);

    int params_[1] = {matchNum_};
    cudaMemcpyToSymbol(w_matchNum, params_, 1*sizeof(int));

    ExtractFromTensor<<<gridSize_, blockSize_>>>(static_cast<const int64_t*>(key_), static_cast<const int64_t*>(match_), outKey1_, outKey2_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }

  __global__ void ExtractGoodFromTensor(const int64_t* key_, const int64_t* match_, const float* score_, cv::cudev::PtrStep<short2> outKey1_, cv::cudev::PtrStep<short2> outKey2_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || w_matchNum*3 <= idx_)
    {
      return;
    }

    const int64_t keyIdx1_ = match_[idx_*3+1];
    const int64_t keyIdx2_ = match_[idx_*3+2];
    const float scorePix_ = score_[idx_];

    if(keyIdx1_ < 0 || w_params[3] <= keyIdx1_)
    {
      return;
    }
    if(keyIdx2_ < 0 || w_params[3] <= keyIdx2_)
    {
      return;
    }
    if(scorePix_ < 0.2f)
    {
      return;
    }

    outKey1_(idx_, 0).x = key_[keyIdx1_*2]*w_params[4];
    outKey1_(idx_, 0).y = key_[keyIdx1_*2+1]*w_params[4];

    outKey2_(idx_, 0).x = key_[(w_params[3]+keyIdx2_)*2]*w_params[4];
    outKey2_(idx_, 0).y = key_[(w_params[3]+keyIdx2_)*2+1]*w_params[4];

    // if(abs(outKey1_(idx_, 0).y-outKey2_(idx_, 0).y) > w_lightglue_param[1]*0.05)
    // {
    //   outKey1_(idx_, 0).x = -1;
    //   outKey1_(idx_, 0).y = -1;
    //   outKey2_(idx_, 0).x = -1;
    //   outKey2_(idx_, 0).y = -1;
    // }
  }

  void LaunchExtractGoodFromTensor(const int64_t* key_, const int64_t* match_, const float* score_, const int matchNum_, cv::cuda::GpuMat &outKey1_, cv::cuda::GpuMat &outKey2_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(matchNum_, blockSize_);

    int params_[1] = {matchNum_};
    cudaMemcpyToSymbol(w_matchNum, params_, 1*sizeof(int));

    ExtractGoodFromTensor<<<gridSize_, blockSize_>>>(static_cast<const int64_t*>(key_), static_cast<const int64_t*>(match_), static_cast<const float*>(score_), outKey1_, outKey2_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }

  __constant__ float w_ratio[2];

  __global__ void CalcurateTargetPoint(const cv::cudev::PtrStep<short2> inKey1_, const cv::cudev::PtrStep<short2> inKey2_, cv::cudev::PtrStep<float2> out_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || w_params[3] <= idx_)
    {
      return;
    }

    const short2 inPix1_ = inKey1_(idx_, 0);
    const short2 inPix2_ = inKey2_(idx_, 0);

    out_(idx_, 0).x = inPix1_.x*w_ratio[0]+inPix2_.x*w_ratio[1];
    out_(idx_, 0).y = inPix1_.y*w_ratio[0]+inPix2_.y*w_ratio[1];
  }

  void LaunchCalcurateTargetPoint(const cv::cuda::GpuMat &inKey1_, const cv::cuda::GpuMat &inKey2_, const double ratio_, cv::cuda::GpuMat &out_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(inKey1_.rows, blockSize_);

    const float params_[2] = {(float)ratio_, 1.0f - (float)ratio_};
    cudaMemcpyToSymbol(w_ratio, params_, 2*sizeof(float));

    CalcurateTargetPoint<<<gridSize_, blockSize_>>>(inKey1_, inKey2_, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }

  void LaunchCalcurateTargetPoint(const cv::cuda::GpuMat &inKey1_, const cv::cuda::GpuMat &inKey2_, const double ratio_, cv::cuda::GpuMat &out_, cudaStream_t &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(inKey1_.rows, blockSize_);

    const float params_[2] = {(float)ratio_, 1.0f - (float)ratio_};
    cudaMemcpyToSymbol(w_ratio, params_, 2*sizeof(float));

    CalcurateTargetPoint<<<gridSize_, blockSize_, 0, stream_>>>(inKey1_, inKey2_, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
  }

  __global__ void ExtractKeyFromTensor(const int64_t* keyTensor_, cv::cudev::PtrStep<short2> outKey1_, cv::cudev::PtrStep<short2> outKey2_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || w_params[3] <= idx_)
    {
      return;
    }

    outKey1_(idx_, 0).x = keyTensor_[idx_*2]*w_params[4];
    outKey1_(idx_, 0).y = keyTensor_[idx_*2+1]*w_params[4];

    outKey2_(idx_, 0).x = keyTensor_[(w_params[3]+idx_)*2]*w_params[4];
    outKey2_(idx_, 0).y = keyTensor_[(w_params[3]+idx_)*2+1]*w_params[4];
  }

  void LaunchExtractKeyFromTensor(const int64_t* keyTensor_, cv::cuda::GpuMat &outKey1_, cv::cuda::GpuMat &outKey2_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(outKey1_.rows, blockSize_);

    ExtractKeyFromTensor<<<gridSize_, blockSize_>>>(keyTensor_, outKey1_, outKey2_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }

  struct IndexValuePair
  { 
    int index;
    float value;
  };

  __global__ void CalcurateMatchDistanceFromTensorFirst(const float* desTensor_, cv::cudev::PtrStep<short> match_, cv::cudev::PtrStep<float> distance_)
  {
    __shared__ float desPix1_[256];
    extern __shared__ IndexValuePair distanceData_[];
    const int blockIdx_ = blockIdx.x;
    const int threadIdx_ = threadIdx.x;
    const int blockDim_ = blockDim.x;

    if(blockIdx_ < 0 || w_params[3] <= blockIdx_)
    {
      return;
    }

    if(threadIdx_ < 256)
    {
      desPix1_[threadIdx_] = desTensor_[blockIdx_*256+threadIdx_];
    }

    __syncthreads();

    float distancePix_ = 0.0f;

    for(int a = 0; a < 256; a++)
    {
      const float desPix2_ = desTensor_[threadIdx_*256+a+w_desNum];
      distancePix_ += (desPix1_[a]-desPix2_)*(desPix1_[a]-desPix2_);
    }

    distanceData_[threadIdx_].index = threadIdx_;
    distanceData_[threadIdx_].value = distancePix_;

    __syncthreads();

    for (int stride = blockDim_ / 2; stride > 0; stride >>= 1)
    {
      if (threadIdx_ < stride)
      {
        if (distanceData_[threadIdx_ + stride].value < distanceData_[threadIdx_].value)
        {
          distanceData_[threadIdx_] = distanceData_[threadIdx_ + stride]; // より小さい値を持つペアで更新
        }
        else if (distanceData_[threadIdx_ + stride].value == distanceData_[threadIdx_].value)
        {
          if (distanceData_[threadIdx_ + stride].index < distanceData_[threadIdx_].index)
          {
            distanceData_[threadIdx_] = distanceData_[threadIdx_ + stride];
          }
        }
      }
      __syncthreads();
    }

    if(threadIdx_ == 0)
    {
      distance_(blockIdx_, 0) = sqrt(distanceData_[0].value);
      match_(blockIdx_, 0) = distanceData_[0].index;
    }
  }

  __global__ void CalcurateMatchDistanceFromTensorSecond(const float* desTensor_, cv::cudev::PtrStep<short> match_, cv::cudev::PtrStep<float> distance_)
  {
    __shared__ float desPix1_[256];
    extern __shared__ IndexValuePair distanceData_[];
    const int blockIdx_ = blockIdx.x;
    const int threadIdx_ = threadIdx.x;
    const int blockDim_ = blockDim.x;

    if(blockIdx_ < 0 || w_params[3] <= blockIdx_)
    {
      return;
    }

    if(threadIdx_ < 256)
    {
      desPix1_[threadIdx_] = desTensor_[blockIdx_*256+threadIdx_+w_desNum];
    }

    __syncthreads();

    float distancePix_ = 0.0f;

    for(int a = 0; a < 256; a++)
    {
      const float desPix2_ = desTensor_[threadIdx_*256+a];
      distancePix_ += (desPix1_[a]-desPix2_)*(desPix1_[a]-desPix2_);
    }

    distanceData_[threadIdx_].index = threadIdx_;
    distanceData_[threadIdx_].value = distancePix_;

    __syncthreads();

    for (int stride = blockDim_ / 2; stride > 0; stride >>= 1)
    {
      if (threadIdx_ < stride)
      {
        if (distanceData_[threadIdx_ + stride].value < distanceData_[threadIdx_].value)
        {
          distanceData_[threadIdx_] = distanceData_[threadIdx_ + stride]; // より小さい値を持つペアで更新
        }
        else if (distanceData_[threadIdx_ + stride].value == distanceData_[threadIdx_].value)
        {
          if (distanceData_[threadIdx_ + stride].index < distanceData_[threadIdx_].index)
          {
            distanceData_[threadIdx_] = distanceData_[threadIdx_ + stride];
          }
        }
      }
      __syncthreads();
    }

    if(threadIdx_ == 0)
    {
      distance_(blockIdx_, 0) = sqrt(distanceData_[0].value);
      match_(blockIdx_, 0) = distanceData_[0].index;
    }
  }

  void LaunchCalcurateMatchDistanceFromTensor(const float* desTensor_, const int keyNum_, const bool firstFlag_, cv::cuda::GpuMat &match_, cv::cuda::GpuMat &distance_)
  {
    const int blockSize_ = keyNum_;
    const int gridSize_ = match_.rows;

    if(firstFlag_)
    {
      CalcurateMatchDistanceFromTensorFirst<<<gridSize_, blockSize_, blockSize_*sizeof(IndexValuePair)>>>(desTensor_, match_, distance_);
    }
    else
    {
      CalcurateMatchDistanceFromTensorSecond<<<gridSize_, blockSize_>>>(desTensor_, match_, distance_);
    }

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }

  __constant__ int w_desOffset;

  __global__ void ExtractDescriptorsFromTensor(const float* desTensor_, cv::cudev::PtrStep<float> out_)
  {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(y < 0 || w_params[3] <= y || x < 0 || 256 <= x)
    {
      return;
    }

    out_(y, x) = desTensor_[y*256+x+w_desOffset];
  }

  void LaunchExtractDescriptorsFromTensor(const float* desTensor_, const int order_, cv::cuda::GpuMat &out_)
  {
    static const dim3 block_(16, 16);
    static const dim3 grid_(cv::cudev::divUp(out_.cols, block_.x), cv::cudev::divUp(out_.rows, block_.y));

    if(order_ == 0)
    {
      static const int desOffset_[1] = {0};
      cudaMemcpyToSymbol(w_desOffset, desOffset_, 1*sizeof(int));
    }
    else if(order_ == 1)
    {
      static const int desOffset_[1] = {out_.rows*256};
      cudaMemcpyToSymbol(w_desOffset, desOffset_, 1*sizeof(int));
    }
    else if(order_ == 2)
    {
      static const int desOffset_[1] = {out_.rows*256*2};
      cudaMemcpyToSymbol(w_desOffset, desOffset_, 1*sizeof(int));
    }
    else
    {
      CV_Error(cv::Error::StsBadArg, "Invalid order");
    }

    ExtractDescriptorsFromTensor<<<grid_, block_>>>(desTensor_, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }

  void LaunchExtractDescriptorsFromTensor(const float* desTensor_, const int order_, cv::cuda::GpuMat &out_, cudaStream_t &stream_)
  {
    static const dim3 block_(16, 16);
    static const dim3 grid_(cv::cudev::divUp(out_.cols, block_.x), cv::cudev::divUp(out_.rows, block_.y));

    if(order_ == 0)
    {
      static const int desOffset_[1] = {0};
      cudaMemcpyToSymbol(w_desOffset, desOffset_, 1*sizeof(int));
    }
    else if(order_ == 1)
    {
      static const int desOffset_[1] = {out_.rows*256};
      cudaMemcpyToSymbol(w_desOffset, desOffset_, 1*sizeof(int));
    }
    else if(order_ == 2)
    {
      static const int desOffset_[1] = {out_.rows*256*2};
      cudaMemcpyToSymbol(w_desOffset, desOffset_, 1*sizeof(int));
    }
    else
    {
      CV_Error(cv::Error::StsBadArg, "Invalid order");
    }

    ExtractDescriptorsFromTensor<<<grid_, block_, 0, stream_>>>(desTensor_, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
  }

  __constant__ int w_goodMatchNum;
  __constant__ int w_goodMatchOffset[2];

  __global__ void ExtractGoodKeyFromTensor(const int64_t* key_, const cv::cudev::PtrStep<short2> matches_, cv::cudev::PtrStep<short2> out1_, cv::cudev::PtrStep<short2> out2_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || w_goodMatchNum <= idx_)
    {
      return;
    }

    const short2 matchPix_ = matches_(idx_, 0);

    if(matchPix_.x < 0 || w_params[3] <= matchPix_.x || matchPix_.y < 0 || w_params[3] <= matchPix_.y)
    {
      return;
    }

    out1_(idx_, 0).x = key_[(w_goodMatchOffset[0]+matchPix_.x)*2]*w_params[4];
    out1_(idx_, 0).y = key_[(w_goodMatchOffset[0]+matchPix_.x)*2+1]*w_params[4];

    out2_(idx_, 0).x = key_[(w_goodMatchOffset[1]+matchPix_.y)*2]*w_params[4];
    out2_(idx_, 0).y = key_[(w_goodMatchOffset[1]+matchPix_.y)*2+1]*w_params[4];

    // if(abs(out1_(idx_, 0).y -out2_(idx_, 0).y) > w_params[1]*0.2)
    if((abs(out1_(idx_, 0).y - out2_(idx_, 0).y) > w_params[1]*0.1 || out1_(idx_, 0).x <= out2_(idx_, 0).x)
      && abs(out1_(idx_, 0).x - out2_(idx_, 0).x) > w_params[0]*0.05)
    {
      out1_(idx_, 0).x = -1;
      out1_(idx_, 0).y = -1;
      out2_(idx_, 0).x = -1;
      out2_(idx_, 0).y = -1;
    }
  }

  void LaunchExtractGoodKeyFromTensor(const int64_t* key_, const cv::cuda::GpuMat &match_, const int order_, cv::cuda::GpuMat &outKey1_, cv::cuda::GpuMat &outKey2_)
  {
    const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(match_.rows, blockSize_);

    const int params_[1] = {match_.rows};
    cudaMemcpyToSymbol(w_goodMatchNum, params_, 1*sizeof(int));

    if(order_ == 0)
    {
      static const int goodMatchOffset_[2] = {0, outKey1_.rows-8};
      cudaMemcpyToSymbol(w_goodMatchOffset, goodMatchOffset_, 2*sizeof(int));
    }
    else if(order_ == 1)
    {
      static const int goodMatchOffset_[2] = {outKey1_.rows-8, (outKey1_.rows-8)*2};
      cudaMemcpyToSymbol(w_goodMatchOffset, goodMatchOffset_, 2*sizeof(int));
    }
    else
    {
      CV_Error(cv::Error::StsBadArg, "Invalid order");
    }

    ExtractGoodKeyFromTensor<<<gridSize_, blockSize_>>>(static_cast<const int64_t*>(key_), match_ ,outKey1_, outKey2_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }

  void LaunchExtractGoodKeyFromTensor(const int64_t* key_, const cv::cuda::GpuMat &match_, cv::cuda::GpuMat &outKey1_, cv::cuda::GpuMat &outKey2_)
  {
    const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(match_.rows, blockSize_);

    const int params_[1] = {match_.rows};
    cudaMemcpyToSymbol(w_goodMatchNum, params_, 1*sizeof(int));

    static const int goodMatchOffset_[2] = {0, outKey1_.rows-8};
    cudaMemcpyToSymbol(w_goodMatchOffset, goodMatchOffset_, 2*sizeof(int));
    ExtractGoodKeyFromTensor<<<gridSize_, blockSize_>>>(static_cast<const int64_t*>(key_), match_ ,outKey1_, outKey2_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }
}