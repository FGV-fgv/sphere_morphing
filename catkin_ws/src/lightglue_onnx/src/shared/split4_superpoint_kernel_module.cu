#include "lightglue_onnx/split4_superpoint_kernel_module.cuh"
#include <opencv2/cudev.hpp>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

namespace Split4SuperPoint
{
  __constant__ int w_params[5];
  //? w_params[0] … whole inout image width
  //? w_params[1] … whole input image height
  //? w_params[2] … Split Buffer size
  //? w_params[3] … Feature Max Num
  //? w_params[4] … Resize Ratio

  __constant__ int w_splitFeatureNum;

  __constant__ int w_modelSize[2];
  //? w_split_superpoint_modelSize[0] … model inout image width
  //? w_split_superpoint_modelSize[1] … model input image height


  void setParams(const int* params_)
  {
    cudaMemcpyToSymbol(w_params, params_, 5*sizeof(int));
    
    //! -------------------- 分割数4用 --------------------
    int paramsTmp_[1] = {params_[3]/4};
    cudaMemcpyToSymbol(w_splitFeatureNum, paramsTmp_, 1*sizeof(int));

    
    int paramsTmp2_[2] = {params_[0]/2, params_[1]/2};
    cudaMemcpyToSymbol(w_modelSize, paramsTmp2_, 2*sizeof(int));
  }

  __global__ void PreSplit4SuperPoint(const cv::cudev::PtrStep<uchar3> src_, cv::cudev::PtrStep<float> dst_)
  {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x < 0 || w_params[0] <= x  || y < 0 || w_params[1] <= y)
    {
      return;
    }

    const uchar3 inPix_ = src_(y, x);

    if(x < w_modelSize[0] && y < w_modelSize[1])
    {
      const int dstIdx_ = y*w_modelSize[0] + x;

      if(dstIdx_ >= w_params[2])
      {
        return;
      }

      dst_[dstIdx_] = (0.299f*inPix_.x + 0.587f*inPix_.y + 0.114f*inPix_.z)/255.0f;
    }
    else if(w_modelSize[0] <= x && y < w_modelSize[1])
    {
      const int dstIdx_ = y*w_modelSize[0] + x - w_modelSize[0];

      if(dstIdx_ >= w_params[2])
      {
        return;
      }

      dst_[dstIdx_+w_params[2]] = (0.299f*inPix_.x + 0.587f*inPix_.y + 0.114f*inPix_.z)/255.0f;
    }
    else if(x < w_modelSize[0] && w_modelSize[1] <= y)
    {
      const int dstIdx_ = (y-w_modelSize[1])*w_modelSize[0] + x;

      if(dstIdx_ >= w_params[2])
      {
        return;
      }

      dst_[dstIdx_+w_params[2]*2] = (0.299f*inPix_.x + 0.587f*inPix_.y + 0.114f*inPix_.z)/255.0f;
    }
    else if(w_modelSize[0] <= x && w_modelSize[1] <= y)
    {
      const int dstIdx_ = (y-w_modelSize[1])*w_modelSize[0] + x - w_modelSize[0];

      if(dstIdx_ >= w_params[2])
      {
        return;
      }

      dst_[dstIdx_+w_params[2]*3] = (0.299f*inPix_.x + 0.587f*inPix_.y + 0.114f*inPix_.z)/255.0f;
    }
  }

  void LaunchPreSplit4SuperPoint(const cv::cuda::GpuMat &in_, cv::cuda::GpuMat &out_)
  {
    static const dim3 block_(16, 16);
    static const dim3 grid_(cv::cudev::divUp(in_.cols, block_.x), cv::cudev::divUp(in_.rows, block_.y));
    
    PreSplit4SuperPoint<<<grid_, block_>>>(in_, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }

  __global__ void ExtractDescriptorsFromSplitTensor(const float* desTensor_, cv::cudev::PtrStep<float> out_)
  {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(y < 0 || w_params[3] <= y || x < 0 || 256 <= x)
    {
      return;
    }

    out_(y, x) = desTensor_[y*256+x];
  }

  void LaunchExtractDescriptorsFromSplitTensor(const float* desTensor_, cv::cuda::GpuMat &out_)
  {
    static const dim3 block_(16, 16);
    static const dim3 grid_(cv::cudev::divUp(out_.cols, block_.x), cv::cudev::divUp(out_.rows, block_.y));

    ExtractDescriptorsFromSplitTensor<<<grid_, block_>>>(desTensor_, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }

  __global__ void ExtractKeyPtsFromSplit4Tensor(const int64_t* key_, cv::cudev::PtrStep<short2> out_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || w_params[3] <= idx_)
    {
      return;
    }

    if(idx_ < w_splitFeatureNum)
    {
      out_(idx_, 0).x = key_[idx_*2];
      out_(idx_, 0).y = key_[idx_*2+1];
    }
    else if(idx_ < w_splitFeatureNum*2)
    {
      out_(idx_, 0).x = key_[idx_*2] + w_modelSize[0];
      out_(idx_, 0).y = key_[idx_*2+1];
    }
    else if(idx_ < w_splitFeatureNum*3)
    {
      out_(idx_, 0).x = key_[idx_*2];
      out_(idx_, 0).y = key_[idx_*2+1] + w_modelSize[1];
    }
    else if(idx_ < w_splitFeatureNum*4)
    {
      out_(idx_, 0).x = key_[idx_*2] + w_modelSize[0];
      out_(idx_, 0).y = key_[idx_*2+1] + w_modelSize[1];
    }
  }

  void LaunchExtractKeyPtsFromSplit4Tensor(const int64_t* keyTensor_, cv::cuda::GpuMat &out_)
  {
    const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(out_.rows, blockSize_);

    ExtractKeyPtsFromSplit4Tensor<<<gridSize_, blockSize_>>>(static_cast<const int64_t*>(keyTensor_), out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }

  __constant__ int w_goodMatchNum;

  __global__ void ExtractGoodKeyFromSplit4Tensor(const cv::cudev::PtrStep<short2> inKey1_, const cv::cudev::PtrStep<short2> inKey2_, const cv::cudev::PtrStep<short2> matches_, cv::cudev::PtrStep<short2> out1_, cv::cudev::PtrStep<short2> out2_)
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

    out1_(idx_, 0).x = inKey1_(matchPix_.x,0).x*w_params[4];
    out1_(idx_, 0).y = inKey1_(matchPix_.x,0).y*w_params[4];

    out2_(idx_, 0).x = inKey2_(matchPix_.y,0).x*w_params[4];
    out2_(idx_, 0).y = inKey2_(matchPix_.y,0).y*w_params[4];

    if((abs(out1_(idx_, 0).y - out2_(idx_, 0).y) > w_params[1]*0.1 || out1_(idx_, 0).x <= out2_(idx_, 0).x)
      && abs(out1_(idx_, 0).x - out2_(idx_, 0).x) > w_params[0]*0.05)
    {
      out1_(idx_, 0).x = -1;
      out1_(idx_, 0).y = -1;
      out2_(idx_, 0).x = -1;
      out2_(idx_, 0).y = -1;
    }
  }

  void LaunchExtractGoodKey(const cv::cuda::GpuMat &inkey1_, const cv::cuda::GpuMat &inkey2_, const cv::cuda::GpuMat &match_, cv::cuda::GpuMat &outKey1_, cv::cuda::GpuMat &outKey2_)
  {
    const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(match_.rows, blockSize_);

    const int params_[1] = {match_.rows};
    cudaMemcpyToSymbol(w_goodMatchNum, params_, 1*sizeof(int));

    ExtractGoodKeyFromSplit4Tensor<<<gridSize_, blockSize_>>>(inkey1_, inkey2_, match_ ,outKey1_, outKey2_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
  }
}