#include "sphere_morph/cuda_function/expand_sphere_rendering.cuh"
#include <opencv2/opencv.hpp>
#include <opencv2/cudev.hpp>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda/std/array>

namespace ExpandSphereRendering
{
  static const int MAX_INSTANCES_NUM = 16;

  __constant__ short w_inImgSize[MAX_INSTANCES_NUM][2];  // 入力画像のサイズ
  //? w_inImgSize[0] … input image width
  //? w_inImgSize[1] … input image height

  __constant__ short w_outImgSize[MAX_INSTANCES_NUM][2];  // 出力画像のサイズ
  //? w_outImgSize[0] … output image width
  //? w_outImgSize[1] … output image height

  __constant__ short w_finalImgSize[MAX_INSTANCES_NUM][2];  // 最終的な画像サイズ
  //? w_finalImgSize[0] … final image width
  //? w_finalImgSize[1] … final image height

  void SetParams(const int &instanceId_, const cv::Size inSize_, const cv::Size outSize_)
  {
    short inImgSize_[2] = {(short)inSize_.width, (short)inSize_.height};
    cudaMemcpyToSymbol(w_inImgSize, inImgSize_, 2*sizeof(short), instanceId_*2*sizeof(short));

    short outImgSize_[2] = {(short)outSize_.width, (short)outSize_.height};
    cudaMemcpyToSymbol(w_outImgSize, outImgSize_, 2*sizeof(short), instanceId_*2*sizeof(short));
  }

  void SetFinalImgSize(const int &instanceId_, const cv::Size finalSize_)
  {
    short finalImgSize_[2] = {(short)finalSize_.width, (short)finalSize_.height};
    cudaMemcpyToSymbol(w_finalImgSize, finalImgSize_, 2*sizeof(short), instanceId_*2*sizeof(short));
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

  __global__ void CalurateFinalizeMap(const int instanceID_,
                                      const cv::cuda::PtrStep<float> sphereMatX_, 
                                      const cv::cuda::PtrStep<float> sphereMatY_, 
                                      const cv::cuda::PtrStep<float> morphMatX_, 
                                      const cv::cuda::PtrStep<float> morphMatY_, 
                                      const cv::cuda::PtrStep<float> n2wMatX_,
                                      const cv::cuda::PtrStep<float> n2wMatY_,
                                      cv::cuda::PtrStep<float> outX_,
                                      cv::cuda::PtrStep<float> outY_)
  {
    int x_ = blockIdx.x * blockDim.x + threadIdx.x;
    int y_ = blockIdx.y * blockDim.y + threadIdx.y;

    if (x_ < 0 || w_finalImgSize[instanceID_][0] <= x_ || y_ < 0 || w_finalImgSize[instanceID_][1] <= y_) 
    {
      return;  // 範囲外のスレッドは何もしない
    }

    float2 n2wPts_;
    n2wPts_.x = n2wMatX_(y_, x_);
    n2wPts_.y = n2wMatY_(y_, x_);

    if(n2wPts_.x < 0 || n2wPts_.y < 0 || n2wPts_.x >= w_outImgSize[instanceID_][0] || n2wPts_.y >= w_outImgSize[instanceID_][1])
    {
      outX_(y_, x_) = -1;
      outY_(y_, x_) = -1;
      return;  // 無効なピクセルは何もしない
    }

    float2 morphPts_;
    morphPts_.x = morphMatX_(n2wPts_.y, n2wPts_.x);
    morphPts_.y = morphMatY_(n2wPts_.y, n2wPts_.x);

    if(morphPts_.x < 0 || morphPts_.y < 0 || morphPts_.x >= w_outImgSize[instanceID_][0] || morphPts_.y >= w_outImgSize[instanceID_][1])
    {
      outX_(y_, x_) = -1;
      outY_(y_, x_) = -1;
      return;  // 無効なピクセルは何もしない
    }

    float2 spherePts_;
    spherePts_.x = sphereMatX_(morphPts_.y, morphPts_.x);
    spherePts_.y = sphereMatY_(morphPts_.y, morphPts_.x);

    if(spherePts_.x < 0 || spherePts_.y < 0 || spherePts_.x >= w_inImgSize[instanceID_][0] || spherePts_.y >= w_inImgSize[instanceID_][1])
    {
      outX_(y_, x_) = -1;
      outY_(y_, x_) = -1;
      return;  // 無効なピクセルは何もしない
    }
    
    outX_(y_, x_) = spherePts_.x;
    outY_(y_, x_) = spherePts_.y;
  }

  void LaunchCalurateFinalizeMap(const int &instanceID_,
                                 const std::array<cv::cuda::GpuMat, 2> &sphereMat_,
                                 const std::array<cv::cuda::GpuMat, 2> &morphMat_, 
                                 const std::array<cv::cuda::GpuMat, 2> &n2wMat_,
                                 std::array<cv::cuda::GpuMat, 2> &out_,
                                 cv::cuda::Stream &stream_)
  {
    static const dim3 block_(16, 16);
    const dim3 grid_(cv::cudev::divUp(out_[0].cols, block_.x), cv::cudev::divUp(out_[0].rows, block_.y));

    CalurateFinalizeMap<<<grid_, block_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, sphereMat_[0], sphereMat_[1], morphMat_[0], morphMat_[1], n2wMat_[0], n2wMat_[1], out_[0], out_[1]);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }

  __global__ void CalurateSphereTransMap(const int instanceID_,
                                         const cv::cuda::PtrStep<float> sphereMatX_,
                                         const cv::cuda::PtrStep<float> sphereMatY_,
                                         const cv::cuda::PtrStep<float> n2wMatX_,
                                         const cv::cuda::PtrStep<float> n2wMatY_,
                                         cv::cuda::PtrStep<float> outX_,
                                         cv::cuda::PtrStep<float> outY_)
  {
    int x_ = blockIdx.x * blockDim.x + threadIdx.x;
    int y_ = blockIdx.y * blockDim.y + threadIdx.y;

    if (x_ < 0 || w_finalImgSize[instanceID_][0] <= x_ || y_ < 0 || w_finalImgSize[instanceID_][1] <= y_) 
    {
      return;  // 範囲外のスレッドは何もしない
    }

    float2 n2wPts_;
    n2wPts_.x = n2wMatX_(y_, x_);
    n2wPts_.y = n2wMatY_(y_, x_);

    if(n2wPts_.x < 0 || n2wPts_.y < 0 || n2wPts_.x >= w_outImgSize[instanceID_][0] || n2wPts_.y >= w_outImgSize[instanceID_][1])
    {
      outX_(y_, x_) = -1;
      outY_(y_, x_) = -1;
      return;  // 無効なピクセルは何もしない
    }

    float2 spherePts_;
    spherePts_.x = sphereMatX_(n2wPts_.y, n2wPts_.x);
    spherePts_.y = sphereMatY_(n2wPts_.y, n2wPts_.x);

    if(spherePts_.x < 0 || spherePts_.y < 0 || spherePts_.x >= w_inImgSize[instanceID_][0] || spherePts_.y >= w_inImgSize[instanceID_][1])
    {
      outX_(y_, x_) = -1;
      outY_(y_, x_) = -1;
      return;  // 無効なピクセルは何もしない
    }
    
    outX_(y_, x_) = spherePts_.x;
    outY_(y_, x_) = spherePts_.y;
  }

  void LaunchCalurateSphereTransMap(const int &instanceID_,
                                    const std::array<cv::cuda::GpuMat, 2> &sphereMat_,
                                    const std::array<cv::cuda::GpuMat, 2> &n2wMat_,
                                    std::array<cv::cuda::GpuMat, 2> &out_,
                                    cv::cuda::Stream &stream_)
  {
    static const dim3 block_(16, 16);
    const dim3 grid_(cv::cudev::divUp(out_[0].cols, block_.x), cv::cudev::divUp(out_[0].rows, block_.y));

    CalurateSphereTransMap<<<grid_, block_, 0, cv::cuda::StreamAccessor::getStream(stream_)>>>(instanceID_, sphereMat_[0], sphereMat_[1], n2wMat_[0], n2wMat_[1], out_[0], out_[1]);

    CV_CUDEV_SAFE_CALL(cudaGetLastError());
    if(stream_ == cv::cuda::Stream::Null())
    {
      // デフォルトストリームを使用している場合は同期
      CV_CUDEV_SAFE_CALL(cudaDeviceSynchronize());
    }
  }
}