#pragma once

#include <chrono>
#include <onnxruntime_cxx_api.h>
#include <onnxruntime_c_api.h>
#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/cudafeatures2d.hpp>
#include "lightglue_onnx/split2_superpoint.cuh"
#include "lightglue_onnx/simple_superpoint.cuh"
#include "nir_shared_lib/tool/thread_pool_tool.hpp"

class Split2SuperPointTool
{
  public:
    Split2SuperPointTool(const std::string modelPath_, const cv::Size inSize_, double distance_ = 0.8, const double score_ = 0.03);
    ~Split2SuperPointTool();

    bool SingleRun(const std::array<cv::cuda::GpuMat, 2> &in_, std::array<cv::cuda::GpuMat, 2> &outKey_, cv::cuda::Stream &stream1_ = cv::cuda::Stream::Null(), cv::cuda::Stream &stream2_ = cv::cuda::Stream::Null());
    bool DoubleRun(const std::array<cv::cuda::GpuMat, 3> &in_, std::array<std::array<cv::cuda::GpuMat, 2>, 2> &outKey_, cv::cuda::Stream &stream1_ = cv::cuda::Stream::Null(), cv::cuda::Stream &stream2_ = cv::cuda::Stream::Null(), cv::cuda::Stream &stream3_ = cv::cuda::Stream::Null(), cv::cuda::Stream &stream4_ = cv::cuda::Stream::Null());
    // void ConvertFeaturePts(const cv::cuda::GpuMat &inKeyPts_, const cv::cuda::GpuMat &transMat_, cv::cuda::GpuMat &outKeyPts_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void ConvertFeaturePts(const cv::cuda::GpuMat &inKeyPts_, const std::array<cv::cuda::GpuMat,2> &transMat_, cv::cuda::GpuMat &outKeyPts_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void ConvertFeaturePts(const cv::cuda::GpuMat &transMat_, cv::cuda::GpuMat &keyPts_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void ConvertFeaturePts(const std::array<cv::cuda::GpuMat,2> &transMat_, cv::cuda::GpuMat &keyPts_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void ConvertFeaturePts(const cv::cuda::GpuMat &transMat1_, const cv::cuda::GpuMat &transMat2_, cv::cuda::GpuMat &keyPts_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void ValidFeature(const cv::cuda::GpuMat &inKeyPts_, const cv::cuda::GpuMat &validMap_, const bool reverseFlag_, cv::cuda::GpuMat &outKeyPts_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void ValidFeature(const cv::cuda::GpuMat &validMap_, const bool reverseFlag_, cv::cuda::GpuMat &keyPts_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    int StereoFeatureCoordinator(cv::cuda::GpuMat &keyPts1_, cv::cuda::GpuMat &keyPts2_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    int StereoFeatureCoordinator(const cv::cuda::GpuMat &inKeyPts1_, const cv::cuda::GpuMat &inKeyPts2_, cv::cuda::GpuMat &outKeyPts1_, cv::cuda::GpuMat &outKeyPts2_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    void FeatureFilter(const cv::cuda::GpuMat &priorityKey_, const int &radius_, cv::cuda::GpuMat &outKey_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());

    int GetFeatureNum()
    { 
      return m_featureNum;
    }

    void FeatureRangeFilter(const cv::Rect &validRect_, const bool &isValid_, cv::cuda::GpuMat &outKey_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null())
    {
      SimpleSuperPoint::LaunchFeatureRangeFilter(m_simpleID, validRect_, isValid_, outKey_, stream_);
    }

    cv::Size GetModelSize()
    {
      return m_modelSize;
    }

    cv::Size GetInSize()
    {
      return m_inSize;
    }

    cv::Size GetWholeSize()
    {
      return m_wholeSize;
    }

  private:
    void Initialize(const std::string modelPath_);
    bool SingleRunBase(const std::array<cv::cuda::GpuMat, 2> &in_, std::array<cv::cuda::GpuMat, 2> &outKey_, cv::cuda::Stream &stream1_ = cv::cuda::Stream::Null(), cv::cuda::Stream &stream2_ = cv::cuda::Stream::Null());
    bool DoubleRunBase(const std::array<cv::cuda::GpuMat, 3> &in_, std::array<std::array<cv::cuda::GpuMat, 2>, 2> &outKey_, cv::cuda::Stream &stream1_ = cv::cuda::Stream::Null(), cv::cuda::Stream &stream2_ = cv::cuda::Stream::Null(), cv::cuda::Stream &stream3_ = cv::cuda::Stream::Null(), cv::cuda::Stream &stream4_ = cv::cuda::Stream::Null());

    cv::Size m_modelSize, m_wholeSize, m_inSize;
    std::unique_ptr<Ort::Session> m_session;
    std::unique_ptr<Ort::IoBinding> m_binding;
    std::unique_ptr<Ort::Env> m_env;
    std::unique_ptr<ThreadPoolTool> m_tpt;
    Ort::Value m_inTensor, m_keyTensor, m_scoreTensor, m_desTensor;
    Ort::RunOptions m_runOptions;
    cv::cuda::GpuMat m_inBuffer, m_goodMatches, m_validMap;
    std::array<cv::cuda::Stream, 2> m_threadStream;
    std::array<cv::cuda::GpuMat, 2> m_resizeImg2;
    std::array<cv::cuda::GpuMat, 3> m_descriptors, m_keyPts, m_resizeImg3, m_scores, m_keyMasks;
    std::array<std::array<cv::cuda::GpuMat, 2>, 2> m_matches;
    std::array<std::array<cv::Ptr<cv::cuda::DescriptorMatcher>, 2>, 2> m_cvMatcher;
    std::array<std::future<void>, 2> m_threads;
    std::array<short, 2> m_matchPix;
    std::array<std::vector<cv::DMatch>, 2> m_matchesCPU;
    std::vector<std::array<short, 2>> m_goodMatchesCPU;
    cudaStream_t m_cudaStream = nullptr;
    
    int m_featureNum, m_batchSize, m_simpleID, m_splitID;
    double m_distance;
    void* m_keyPtr = nullptr;
    void* m_scorePtr = nullptr;
    void* m_desPtr = nullptr;
    bool m_resizeFlag = false;
    bool m_initFlag = true;
};