#include "lightglue_onnx/split2_superpoint.cuh"
#include <opencv2/cudev.hpp>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

namespace Split2SuperPoint
{
  static const short MAX_INSTANCES_NUM = 16;
  static short w_imgNum[MAX_INSTANCES_NUM];

  __constant__ int w_wholeFeatureNum[MAX_INSTANCES_NUM];

  __constant__ int w_splitFeatureNum[MAX_INSTANCES_NUM];

  __constant__ int w_modelSize[MAX_INSTANCES_NUM][2];
  //? w_split_superpoint_modelSize[0] … model inout image width
  //? w_split_superpoint_modelSize[1] … model input image height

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

  void SetParams(const int &instanceID_, const cv::Size &modelSize_, const int batchNum_, const int &wholeFeatureNum_)
  {
    //! -------------------- 分割数2用 上下2分割 --------------------
    const int modelSizeTmp_[2] = {(int)modelSize_.width, (int)modelSize_.height};
    cudaMemcpyToSymbol(w_modelSize, modelSizeTmp_, sizeof(int)*2, instanceID_*sizeof(int)*2);

    const int wholeFeatureNumTmp_[1] = {(int)wholeFeatureNum_};
    cudaMemcpyToSymbol(w_wholeFeatureNum, wholeFeatureNumTmp_, sizeof(int), instanceID_*sizeof(int));

    const int splitFeatureNumTmp_[1] = {(int)(wholeFeatureNum_/2)};
    cudaMemcpyToSymbol(w_splitFeatureNum, splitFeatureNumTmp_, sizeof(int), instanceID_*sizeof(int));

    w_imgNum[instanceID_] = (short)(batchNum_/2);
  }

  __global__ void ExtractKeyPtsFromSplit2Tensor(const int instanceID_, 
                                                const int64_t* key_, 
                                                const int offset_, 
                                                const int maxNum_, 
                                                cv::cudev::PtrStep<short2> out_)
  {
    const int idx_ = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx_ < 0 || w_wholeFeatureNum[instanceID_] <= idx_)
    {
      return;
    }

    const int keyIdx_ = idx_ + offset_;

    if(keyIdx_ < offset_ || maxNum_ <= keyIdx_)
    {
      return;
    }

    if(idx_ < w_splitFeatureNum[instanceID_])
    {
      out_(idx_, 0).x = key_[keyIdx_*2];
      out_(idx_, 0).y = key_[keyIdx_*2+1];
    }
    else if(idx_ < w_splitFeatureNum[instanceID_]*2)
    {
      out_(idx_, 0).x = key_[keyIdx_*2];
      out_(idx_, 0).y = key_[keyIdx_*2+1] + w_modelSize[instanceID_][1];
    }
  }

  void LaunchExtractKeyPtsFromSplit2Tensor(const int &instanceID_, const int64_t* keyTensor_, const int orderFlag_, cv::cuda::GpuMat &out_, cv::cuda::Stream &stream_)
  {
    static const int blockSize_ = 32;
    const int gridSize_ = cv::cudev::divUp(out_.rows, blockSize_);

    if(orderFlag_ < 0 || w_imgNum[instanceID_] <= orderFlag_)
    {
      throw std::runtime_error("Invalid orderFlag value");

      return;
    }

    out_.setTo(cv::Scalar(-1, -1), stream_);

    ExtractKeyPtsFromSplit2Tensor<<<gridSize_, blockSize_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, static_cast<const int64_t*>(keyTensor_), orderFlag_*out_.rows, (orderFlag_+1)*out_.rows, out_);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());

    if(stream_ == cv::cuda::Stream::Null())
    {
      // If the stream is null, we need to synchronize to ensure the kernel execution is complete
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }
}