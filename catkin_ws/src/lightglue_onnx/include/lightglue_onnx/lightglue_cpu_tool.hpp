#ifndef   LIGHTGLUE_CPU_HPP
#define   LIGHTGLUE_CPU_HPP

#include <iostream>
#include <vector>
#include <string>
#include <numeric>
#include <chrono>
#include <fstream>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <onnxruntime_c_api.h>
#include <omp.h>
#include <opencv2/core/cuda.hpp>

class LightGlueCPUTool
{
  public:
    LightGlueCPUTool(const std::string modelPath_, const cv::Size imgSize_);
    ~LightGlueCPUTool();
  
    void Run(const std::array<cv::Mat, 2> &in_, const double ratio_, std::array<cv::Mat, 3> &outKey_);
    void Run(const std::array<cv::cuda::GpuMat, 2> &in_, const double ratio_, std::array<cv::cuda::GpuMat, 3> &outKey_);

  private:
    void PreprocessSuperPoint(const cv::Mat &in_, std::vector<float> &out_);
    void OutKeyInitilaze(std::array<cv::Mat, 3> &outKey_);
    void OutKeyReinitilaze(std::array<cv::Mat, 3> &outKey_);
    void ExtractFromTensors(const std::vector<Ort::Value> &in_, std::array<std::vector<cv::KeyPoint>, 2> &key_, std::vector<cv::DMatch> &matches_);

    cv::Size m_imgSize;
    std::unique_ptr<Ort::Session> m_session;
    std::unique_ptr<Ort::Env> m_env;
    Ort::Value m_inTensor;
    std::vector<float> m_inputBuffer;
    int m_bufferSize, m_featureNum;
};

#endif // LIGHTGLUE_CPU_HPP