#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaarithm.hpp>
#include <omp.h>
#include "sphere_morph/cuda_function/view_morph.cuh"

class ViewMorphTool
{
  public:
    ViewMorphTool(const cv::Size imgSize_, const int featureNum_, const cv::Rect &validRect_ = cv::Rect(), const int &gridSize_ = 0);
    ~ViewMorphTool();

    bool GetTransMatSingle(const std::array<cv::cuda::GpuMat, 2> &keyPoints_, const float &ratio_, std::array<std::array<cv::cuda::GpuMat, 2>, 2> &transMat_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());

  private:
    void KeyPointsInitialize(cv::cuda::GpuMat &outKey_);
    void KeyPointADDtoSubdiv(const cv::cuda::GpuMat &keyPoints_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());

    void GetTriangleList(const cv::cuda::GpuMat &keyPoints_, cv::cuda::GpuMat &outList_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());
    
    void GetTriangleInfo(const cv::cuda::GpuMat &keyPoints_, const cv::cuda::GpuMat &triList_, cv::cuda::GpuMat &outInfo_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());

    void GetAffineMat(const std::array<cv::cuda::GpuMat, 2> &keyPoints_, const cv::cuda::GpuMat &midPts_, const cv::cuda::GpuMat &triList_, std::array<cv::cuda::GpuMat, 2> &outAffineMat_, cv::cuda::Stream &stream_ = cv::cuda::Stream::Null());

    cv::Size m_imgSize; // 画像サイズ
    cv::Rect m_rect, m_validRect; 
    cv::Subdiv2D m_subdiv; // 三角形分割
    short m_triListSize; // 三角形リストのサイズ
    int m_featureNum, m_instanceID;
    bool m_filterFlag = false;
    bool m_validRectFlag = false;
    std::array<cv::cuda::GpuMat, 2> m_keyPoints, m_affineMat;
    std::vector<cv::Vec6f> m_triListCPU;
    cv::Mat m_ketPysCPU;
    cv::cuda::GpuMat m_validMat, m_triListGPU, m_triInfo, m_midPts, m_filteredKeyPts;
    cv::cuda::HostMem m_pinnedTriangleBuffer;
    cv::cuda::GpuMat m_triangleListGpu; 
};