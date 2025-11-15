#include <ros/ros.h>
#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <experimental/filesystem>
#include <opencv2/opencv.hpp>
#include "sphere_morph/fisheye_movement/simple_sphere_rendering_tool.hpp"
#include "sphere_morph/fisheye_movement/virtual_sphere_rendering_tool.hpp"
#include "sphere_morph/fisheye_movement/view_morph_tool.hpp"
#include "sphere_morph/fisheye_movement/depth_estimation_tool.hpp"
#include "lightglue_onnx/simple_superpoint_tool.hpp"
#include "lightglue_onnx/split2_superpoint_tool.hpp"

namespace fs = std::experimental::filesystem;

bool ends_with(const std::string& str, const std::string& suffix)
{
  if (suffix.length() > str.length()) 
  {
    return false;
  }
  
  return str.compare(str.length() - suffix.length(), suffix.length(), suffix) == 0;
}

void AroundSphereRenderingDepth(const cv::Mat &inImg1_, 
                                const cv::Mat &inImg2_,  
                                const cv::Vec3f &euler_, 
                                const cv::Point &center1_, 
                                const cv::Point &center2_, 
                                const double camBase_,
                                const double ratio_,
                                std::unique_ptr<VirtualSphereRenderingTool> &vsrt_,
                                std::unique_ptr<Split2SuperPointTool> &s2sptWide_,
                                double &fovDeg_,
                                std::array<cv::cuda::GpuMat, 2> &outImg_, 
                                std::array<cv::Vec3f, 2> &trans_,
                                std::array<cv::cuda::GpuMat, 2> &aroundKey_,
                                std::array<std::array<cv::cuda::GpuMat, 2>, 2> &wideTrans_,
                                std::array<std::array<cv::cuda::GpuMat, 2>, 2> &wideIn2Out_)
{
  static std::array<cv::cuda::GpuMat, 2> widePhiTheta_, inImgGPU_;
  static std::unique_ptr<DepthEstimationTool> det_(new DepthEstimationTool(vsrt_->GetMidSize(), s2sptWide_->GetFeatureNum(), camBase_, 80));
  static std::vector<double> depthVec_(2);

  vsrt_->DoubleRendering(cv::Vec3f(0,0,0), euler_, center1_, center2_, wideTrans_, wideIn2Out_, widePhiTheta_);

  inImgGPU_[0].upload(inImg1_);
  inImgGPU_[1].upload(inImg2_);

  cv::cuda::remap(inImgGPU_[0], outImg_[0], wideTrans_[0][0], wideTrans_[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
  cv::cuda::remap(inImgGPU_[1], outImg_[1], wideTrans_[1][0], wideTrans_[1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

  s2sptWide_->SingleRun(outImg_, aroundKey_);

  cudaDeviceSynchronize();

  det_->MinimizeDistortion(aroundKey_[0], aroundKey_[1], widePhiTheta_, widePhiTheta_, ratio_, depthVec_);

  trans_[0][0] = ratio_*camBase_/depthVec_[0];
  trans_[1][0] = -(1-ratio_)*camBase_/depthVec_[1];

  double aveTmp_ = (camBase_/depthVec_[0]+camBase_/depthVec_[1])/2.0;
  if(aveTmp_ >= 1)
  {
    aveTmp_ = 1.0;
  }
  else if(aveTmp_ <= 0)
  {
    aveTmp_ = 0.0;
  }
  double beta_ = 80.0*0.5*M_PI/180.0;
  double fovRad_ = (beta_+asin(aveTmp_*cos(beta_)))*2.0;
  fovDeg_ = fovRad_*180.0/M_PI;
  if(fovDeg_ > 180.0*0.8)
  {
    fovDeg_ = 180.0*0.8;
  }

  if(trans_[0][0] <= 0)
  {
    trans_[0][0] = 0;
  }
  else if(1 <= trans_[0][0])
  {
    trans_[0][0] = 1;
  }
    
  if(trans_[1][0] <= -1)
  {
    trans_[1][0] = -1;
  }
  else if(0 <= trans_[1][0])
  {
    trans_[1][0] = 0;
  }
}

void NarrowSphereRenderingFeature(const cv::Mat &inImg1_, 
                                  const cv::Mat &inImg2_,
                                  const std::array<cv::Vec3f, 2> &trans_,
                                  const cv::Vec3f &euler_, 
                                  const cv::Point center1_, 
                                  const cv::Point center2_, 
                                  std::unique_ptr<SimpleSphereRenderingTool> &ssrt_, 
                                  std::unique_ptr<SimpleSuperPointTool> &sssptNarrow_,
                                  std::array<cv::cuda::GpuMat, 2> &outImg_, 
                                  std::array<cv::cuda::GpuMat, 2> &narrowKey_,
                                  std::array<std::array<cv::cuda::GpuMat, 2>, 2> &narrowTrans_,
                                  std::array<std::array<cv::cuda::GpuMat, 2>, 2> &narrowIn2Out_)
{
  static std::array<cv::cuda::GpuMat, 2> narrowPhiTheta_, inImgGPU_;

  ssrt_->SingleRendering(trans_[0], euler_, center1_, narrowTrans_[0], narrowIn2Out_[0], narrowPhiTheta_);
  ssrt_->SingleRendering(trans_[1], euler_, center2_, narrowTrans_[1], narrowIn2Out_[1], narrowPhiTheta_);

  inImgGPU_[0].upload(inImg1_);
  inImgGPU_[1].upload(inImg2_);

  cv::cuda::remap(inImgGPU_[0], outImg_[0], narrowTrans_[0][0], narrowTrans_[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
  cv::cuda::remap(inImgGPU_[1], outImg_[1], narrowTrans_[1][0], narrowTrans_[1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

  cudaDeviceSynchronize();

  sssptNarrow_->SingleRun(outImg_, narrowKey_);

  cudaDeviceSynchronize();
}

void NarrowSphereRendering(const cv::Mat &inImg1_, 
                           const cv::Mat &inImg2_,
                           const std::array<cv::Vec3f, 2> &trans_,
                           const cv::Vec3f &euler_, 
                           const cv::Point center1_, 
                           const cv::Point center2_, 
                           std::unique_ptr<SimpleSphereRenderingTool> &ssrt_, 
                           std::array<cv::cuda::GpuMat, 2> &outImg_, 
                           std::array<std::array<cv::cuda::GpuMat, 2>, 2> &narrowTrans_,
                           std::array<std::array<cv::cuda::GpuMat, 2>, 2> &narrowIn2Out_)
{
  static std::array<cv::cuda::GpuMat, 2> narrowPhiTheta_, inImgGPU_;

  ssrt_->SingleRendering(trans_[0], euler_, center1_, narrowTrans_[0], narrowIn2Out_[0], narrowPhiTheta_);
  ssrt_->SingleRendering(trans_[1], euler_, center2_, narrowTrans_[1], narrowIn2Out_[1], narrowPhiTheta_);

  inImgGPU_[0].upload(inImg1_);
  inImgGPU_[1].upload(inImg2_);

  cv::cuda::remap(inImgGPU_[0], outImg_[0], narrowTrans_[0][0], narrowTrans_[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
  cv::cuda::remap(inImgGPU_[1], outImg_[1], narrowTrans_[1][0], narrowTrans_[1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

  cudaDeviceSynchronize();
}

void TrimFeature(const cv::cuda::GpuMat &aroundImg1_, 
                 const cv::cuda::GpuMat &aroundImg2_,
                 const cv::Rect midRect_,
                 const std::array<std::array<cv::cuda::GpuMat, 2>, 2> &wideTrans_,
                 std::unique_ptr<SimpleSuperPointTool> &ssptTrim_,
                 std::array<cv::cuda::GpuMat, 2> &trimKey_,
                 std::array<std::array<cv::cuda::GpuMat, 2>, 2> &trimTrans_)
{
  static std::array<cv::cuda::GpuMat, 2> resizeImg_, trimImg_, keyTmp_;

  aroundImg1_(midRect_).copyTo(trimImg_[0]);
  aroundImg2_(midRect_).copyTo(trimImg_[1]);
  
  cv::cuda::resize(trimImg_[0], resizeImg_[0], ssptTrim_->GetInSize(), 0, 0, 1);
  cv::cuda::resize(trimImg_[1], resizeImg_[1], ssptTrim_->GetInSize(), 0, 0, 1);

  wideTrans_[0][0](midRect_).copyTo(trimTrans_[0][0]);
  wideTrans_[0][1](midRect_).copyTo(trimTrans_[0][1]);
  wideTrans_[1][0](midRect_).copyTo(trimTrans_[1][0]);
  wideTrans_[1][1](midRect_).copyTo(trimTrans_[1][1]);

  cudaDeviceSynchronize();

  ssptTrim_->SingleRun(resizeImg_, keyTmp_);

  double ratio_ = trimImg_[0].size().width/(double)resizeImg_[0].size().width;

  keyTmp_[0].convertTo(trimKey_[0], CV_16SC2, ratio_);
  keyTmp_[1].convertTo(trimKey_[1], CV_16SC2, ratio_);

  cudaDeviceSynchronize();
}

void AroundSphereRendering(const cv::Mat &inImg1_, 
                           const cv::Mat &inImg2_,
                           const std::array<cv::Vec3f, 2> &trans_,
                           const cv::Vec3f &euler_, 
                           const cv::Point center1_, 
                           const cv::Point center2_, 
                           std::unique_ptr<VirtualSphereRenderingTool> &vsrt_, 
                           std::array<cv::cuda::GpuMat, 2> &outImg_, 
                           std::array<std::array<cv::cuda::GpuMat, 2>, 2> &wideTrans_,
                           std::array<std::array<cv::cuda::GpuMat, 2>, 2> &wideIn2Out_)
{
  static std::array<cv::cuda::GpuMat, 2> widePhiTheta_, inImgGPU_;

  vsrt_->SingleRendering(trans_[0], euler_, center1_, wideTrans_[0], wideIn2Out_[0], widePhiTheta_);
  vsrt_->SingleRendering(trans_[1], euler_, center2_, wideTrans_[1], wideIn2Out_[1], widePhiTheta_);

  inImgGPU_[0].upload(inImg1_);
  inImgGPU_[1].upload(inImg2_);

  cv::cuda::remap(inImgGPU_[0], outImg_[0], wideTrans_[0][0], wideTrans_[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
  cv::cuda::remap(inImgGPU_[1], outImg_[1], wideTrans_[1][0], wideTrans_[1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
}

void NormalMorph(const std::array<cv::cuda::GpuMat, 2> &narrowImg_,
                 const std::array<cv::cuda::GpuMat, 2> &narrowKey_,
                 const double ratio_,
                 std::unique_ptr<SimpleSphereRenderingTool> &ssrt_, 
                 std::unique_ptr<SimpleSuperPointTool> &ssptNarrow_,
                 cv::Mat &outImg_)
{
  static ViewMorphTool vmtNormal_(ssrt_->GetOutSize(), ssptNarrow_->GetFeatureNum());
  static std::array<std::array<cv::cuda::GpuMat, 2>, 2> morphTransMat_;
  std::array<cv::cuda::GpuMat, 2> morphImg_, inKey_;
  cv::cuda::GpuMat addMorphImg_;

  narrowKey_[0].copyTo(inKey_[0]);
  narrowKey_[1].copyTo(inKey_[1]);

  ssptNarrow_->StereoFeatureCoordinator(inKey_[0], inKey_[1]);

  vmtNormal_.GetTransMatSingle(inKey_, ratio_, morphTransMat_);

  cv::cuda::remap(narrowImg_[0], morphImg_[0], morphTransMat_[0][0], morphTransMat_[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
  cv::cuda::remap(narrowImg_[1], morphImg_[1], morphTransMat_[1][0], morphTransMat_[1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

  cv::cuda::addWeighted(morphImg_[0], 1.0-ratio_, morphImg_[1], ratio_, 0, addMorphImg_);

  addMorphImg_.download(outImg_);
}

void AroundMorph(const std::array<cv::cuda::GpuMat, 2> &wideImg_,
                  const std::array<cv::cuda::GpuMat, 2> &aroundKey_,
                  const std::array<cv::cuda::GpuMat, 2> &narrowKey_,
                  const std::array<std::array<cv::cuda::GpuMat, 2>, 2> &narrowTrans_,
                  const std::array<std::array<cv::cuda::GpuMat, 2>, 2> &wideIn2Out_,
                  const double ratio_,
                  std::unique_ptr<VirtualSphereRenderingTool> &vsrt_, 
                  std::unique_ptr<Split2SuperPointTool> &s2sptWide_,
                  std::unique_ptr<SimpleSuperPointTool> &ssptNarrow_,
                  cv::Mat &outImg_)
{
  static ViewMorphTool vmtAround2_(vsrt_->GetMidSize(), s2sptWide_->GetFeatureNum()+ssptNarrow_->GetFeatureNum(), vsrt_->GetOutROI());
  static std::array<std::array<cv::cuda::GpuMat, 2>, 2> morphTransMat_;
  std::array<cv::cuda::GpuMat, 2> morphImg_, inAroundKey_, inNarrowKey_, sumKey_;
  cv::cuda::GpuMat addMorphImg_;

  sumKey_[0].create(s2sptWide_->GetFeatureNum()+ssptNarrow_->GetFeatureNum(), 1, CV_16SC2);
  sumKey_[1].create(s2sptWide_->GetFeatureNum()+ssptNarrow_->GetFeatureNum(), 1, CV_16SC2);

  sumKey_[0].setTo(-1);
  sumKey_[1].setTo(-1);

  aroundKey_[0].copyTo(inAroundKey_[0]);
  aroundKey_[1].copyTo(inAroundKey_[1]);
  narrowKey_[0].copyTo(inNarrowKey_[0]);
  narrowKey_[1].copyTo(inNarrowKey_[1]);

  ssptNarrow_->ConvertFeaturePts(narrowTrans_[0], inNarrowKey_[0]);
  ssptNarrow_->ConvertFeaturePts(narrowTrans_[1], inNarrowKey_[1]);
  ssptNarrow_->ConvertFeaturePts(wideIn2Out_[0], inNarrowKey_[0]);
  ssptNarrow_->ConvertFeaturePts(wideIn2Out_[1], inNarrowKey_[1]);

  s2sptWide_->FeatureRangeFilter(vsrt_->GetOutROI(), false, inAroundKey_[0]);
  s2sptWide_->FeatureRangeFilter(vsrt_->GetOutROI(), false, inAroundKey_[1]);
  s2sptWide_->FeatureRangeFilter(vsrt_->GetOutROI(), true, inNarrowKey_[0]);
  s2sptWide_->FeatureRangeFilter(vsrt_->GetOutROI(), true, inNarrowKey_[1]);

  inAroundKey_[0].copyTo(sumKey_[0].rowRange(0, inAroundKey_[0].rows));
  inAroundKey_[1].copyTo(sumKey_[1].rowRange(0, inAroundKey_[1].rows));
  inNarrowKey_[0].copyTo(sumKey_[0].rowRange(inAroundKey_[0].rows, sumKey_[0].rows));
  inNarrowKey_[1].copyTo(sumKey_[1].rowRange(inAroundKey_[1].rows, sumKey_[1].rows));

  s2sptWide_->StereoFeatureCoordinator(sumKey_[0], sumKey_[1]);

  vmtAround2_.GetTransMatSingle(sumKey_, ratio_, morphTransMat_);

  cv::cuda::remap(wideImg_[0], morphImg_[0], morphTransMat_[0][0](vsrt_->GetOutROI()), morphTransMat_[0][1](vsrt_->GetOutROI()), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
  cv::cuda::remap(wideImg_[1], morphImg_[1], morphTransMat_[1][0](vsrt_->GetOutROI()), morphTransMat_[1][1](vsrt_->GetOutROI()), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

  cv::cuda::addWeighted(morphImg_[0], 1.0-ratio_, morphImg_[1], ratio_, 0, addMorphImg_);

  addMorphImg_.download(outImg_);
}

void TranslationMorph(const std::array<cv::cuda::GpuMat, 2> &transNarrowImg_,
                   const std::array<cv::cuda::GpuMat, 2> &transNarrowKey_,
                   const std::array<std::array<cv::cuda::GpuMat, 2>, 2> &narrowTrans_,
                   const std::array<std::array<cv::cuda::GpuMat, 2>, 2> &transNarrowIn2Out_,
                   const double ratio_,
                   std::unique_ptr<SimpleSphereRenderingTool> &ssrtTrans_, 
                   std::unique_ptr<SimpleSuperPointTool> &ssptNarrow_,
                   cv::Mat &outImg_)
{
  static ViewMorphTool vmtParallel_(ssrtTrans_->GetOutSize(), ssptNarrow_->GetFeatureNum());
  static std::array<std::array<cv::cuda::GpuMat, 2>, 2> morphTransMat_;
  std::array<cv::cuda::GpuMat, 2> morphImg_, inKey_;
  cv::cuda::GpuMat addMorphImg_;

  transNarrowKey_[0].copyTo(inKey_[0]);
  transNarrowKey_[1].copyTo(inKey_[1]);

  ssptNarrow_->ConvertFeaturePts(narrowTrans_[0], inKey_[0]);
  ssptNarrow_->ConvertFeaturePts(narrowTrans_[1], inKey_[1]);
  ssptNarrow_->ConvertFeaturePts(transNarrowIn2Out_[0], inKey_[0]);
  ssptNarrow_->ConvertFeaturePts(transNarrowIn2Out_[1], inKey_[1]);

  ssptNarrow_->StereoFeatureCoordinator(inKey_[0], inKey_[1]);

  vmtParallel_.GetTransMatSingle(inKey_, ratio_, morphTransMat_);

  cv::cuda::remap(transNarrowImg_[0], morphImg_[0], morphTransMat_[0][0], morphTransMat_[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
  cv::cuda::remap(transNarrowImg_[1], morphImg_[1], morphTransMat_[1][0], morphTransMat_[1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

  cv::cuda::addWeighted(morphImg_[0], 1.0-ratio_, morphImg_[1], ratio_, 0, addMorphImg_);

  addMorphImg_.download(outImg_);
}

void ProposalMorph(const std::array<cv::cuda::GpuMat, 2> &transAroundImg_,
                 const std::array<cv::cuda::GpuMat, 2> &aroundKey_,
                 const std::array<cv::cuda::GpuMat, 2> &trimKey_,
                 const std::array<std::array<cv::cuda::GpuMat, 2>, 2> &wideTrans_,
                 const std::array<std::array<cv::cuda::GpuMat, 2>, 2> &trimTrans_,
                 const std::array<std::array<cv::cuda::GpuMat, 2>, 2> &transWideIn2Out_,
                 const double ratio_,
                 std::unique_ptr<VirtualSphereRenderingTool> &vsrtTrans_, 
                 std::unique_ptr<Split2SuperPointTool> &s2sptWide_,
                 std::unique_ptr<SimpleSuperPointTool> &ssptNarrow_,
                 cv::Mat &outImg_)
{
  static ViewMorphTool vmtExpand_(vsrtTrans_->GetMidSize(), s2sptWide_->GetFeatureNum()+ssptNarrow_->GetFeatureNum(), vsrtTrans_->GetOutROI());
  static std::array<std::array<cv::cuda::GpuMat, 2>, 2> morphTransMat_;
  std::array<cv::cuda::GpuMat, 2> morphImg_, inAroundKey_, inNarrowKey_, sumKey_;
  cv::cuda::GpuMat addMorphImg_;

  sumKey_[0].create(s2sptWide_->GetFeatureNum()+ssptNarrow_->GetFeatureNum(), 1, CV_16SC2);
  sumKey_[1].create(s2sptWide_->GetFeatureNum()+ssptNarrow_->GetFeatureNum(), 1, CV_16SC2);

  sumKey_[0].setTo(-1);
  sumKey_[1].setTo(-1);

  aroundKey_[0].copyTo(inAroundKey_[0]);
  aroundKey_[1].copyTo(inAroundKey_[1]);
  trimKey_[0].copyTo(inNarrowKey_[0]);
  trimKey_[1].copyTo(inNarrowKey_[1]);

  s2sptWide_->ConvertFeaturePts(wideTrans_[0], inAroundKey_[0]);
  s2sptWide_->ConvertFeaturePts(wideTrans_[1], inAroundKey_[1]);
  s2sptWide_->ConvertFeaturePts(transWideIn2Out_[0], inAroundKey_[0]);
  s2sptWide_->ConvertFeaturePts(transWideIn2Out_[1], inAroundKey_[1]);

  s2sptWide_->ConvertFeaturePts(trimTrans_[0], inNarrowKey_[0]);
  s2sptWide_->ConvertFeaturePts(trimTrans_[1], inNarrowKey_[1]);
  s2sptWide_->ConvertFeaturePts(transWideIn2Out_[0], inNarrowKey_[0]);
  s2sptWide_->ConvertFeaturePts(transWideIn2Out_[1], inNarrowKey_[1]);

  s2sptWide_->FeatureRangeFilter(vsrtTrans_->GetOutROI(), false, inAroundKey_[0]);
  s2sptWide_->FeatureRangeFilter(vsrtTrans_->GetOutROI(), false, inAroundKey_[1]);
  s2sptWide_->FeatureRangeFilter(vsrtTrans_->GetOutROI(), true, inNarrowKey_[0]);
  s2sptWide_->FeatureRangeFilter(vsrtTrans_->GetOutROI(), true, inNarrowKey_[1]);

  inAroundKey_[0].copyTo(sumKey_[0].rowRange(0, inAroundKey_[0].rows));
  inAroundKey_[1].copyTo(sumKey_[1].rowRange(0, inAroundKey_[1].rows));
  inNarrowKey_[0].copyTo(sumKey_[0].rowRange(inAroundKey_[0].rows, sumKey_[0].rows));
  inNarrowKey_[1].copyTo(sumKey_[1].rowRange(inAroundKey_[1].rows, sumKey_[1].rows));

  s2sptWide_->StereoFeatureCoordinator(sumKey_[0], sumKey_[1]);

  vmtExpand_.GetTransMatSingle(sumKey_, ratio_, morphTransMat_);

  cv::cuda::remap(transAroundImg_[0], morphImg_[0], morphTransMat_[0][0](vsrtTrans_->GetOutROI()), morphTransMat_[0][1](vsrtTrans_->GetOutROI()), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
  cv::cuda::remap(transAroundImg_[1], morphImg_[1], morphTransMat_[1][0](vsrtTrans_->GetOutROI()), morphTransMat_[1][1](vsrtTrans_->GetOutROI()), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

  cv::cuda::addWeighted(morphImg_[0], 1.0-ratio_, morphImg_[1], ratio_, 0, addMorphImg_);

  addMorphImg_.download(outImg_);
}

int main(int argc, char* argv[]) 
{
  ros::init(argc, argv, "quality_test_data_generator");
  std::string basePath, outBasePath;
  bool cam6EnableFlag_ = true;
  bool changeRatioFlag_ = false;
  int outputNum_ = 100;
  double ratio = 0.5;
  std::vector<std::string> methodName;
  cv::Size inSize_;

  methodName.push_back("normal");
  methodName.push_back("around");
  methodName.push_back("translation");
  methodName.push_back("proposal");

  // Get rosparam
  ros::NodeHandle pnh_("~");
  pnh_.param<std::string>("input_folder_path", basePath, "/home/nir-docker/shared_storage/2025-6-24_data/scene1/");
  pnh_.param<std::string>("output_folder_path", outBasePath, "/home/nir-docker/shared_storage/2025-6-24_data/scene1/");
  pnh_.param<bool>("cam6_flag", cam6EnableFlag_, true);
  pnh_.param<bool>("change_ratio_flag", changeRatioFlag_, false);
  pnh_.param<int>("output_num", outputNum_, 100);
  pnh_.param<int>("input_image_width", inSize_.width, 1280);
  pnh_.param<int>("input_image_height", inSize_.height, 960);
  pnh_.param<double>("ratio", ratio, 0.5);

  if (outputNum_ <= 0)
  {
    std::cerr << "Output count must be an integer greater than or equal to 1." << std::endl;
    return 1;
  }

  double camBase_ = 0;
  if(cam6EnableFlag_)
  {
    camBase_ = 0.063; // baseline for cam6
  }
  else
  {
    camBase_ = 0.12; // baseline for cam12
  }

  // Processing parameters (modify as needed)
  cv::Point center1(630, 480);
  cv::Point center2(645, 460);
  cv::Vec3f euler(0.0f, 0.0f, 0.0f);
  double radius_ = 570.0;

  std::unique_ptr<VirtualSphereRenderingTool> vsrt_(new VirtualSphereRenderingTool(180, inSize_, 80, radius_));
  std::unique_ptr<VirtualSphereRenderingTool> vsrtTrans_(new VirtualSphereRenderingTool(180, inSize_, 80, radius_));
  std::unique_ptr<SimpleSphereRenderingTool> ssrt_(new SimpleSphereRenderingTool(180, inSize_, 80, radius_));
  std::unique_ptr<SimpleSphereRenderingTool> ssrtTrans_(new SimpleSphereRenderingTool(180, inSize_, 80, radius_));
  std::unique_ptr<SimpleSuperPointTool> ssptNarrow_(new SimpleSuperPointTool("/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/superpoint_240_n256.onnx", ssrt_->GetOutSize(), 0.7, 0.0001));
  std::unique_ptr<SimpleSuperPointTool> ssptTrim_(new SimpleSuperPointTool("/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/superpoint_240_n256.onnx", vsrt_->GetOutSize(), 0.7, 0.0001));
  std::unique_ptr<Split2SuperPointTool> s2sptWide_(new Split2SuperPointTool("/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/superpoint_368_184_n512_b4.onnx", vsrt_->GetMidSize(), 0.7, 0.00001));
  
  // Generate 40 folder names
  std::vector<std::string> folders;
  std::vector<std::string> types = {"solid", "real"};
  std::vector<std::string> cameras = {"cam6", "cam12"};
  
  for (const auto& type : types)
  {
    for (const auto& camera : cameras)
    {
      for (int obj = 0; obj < 10; ++obj)
      {
        std::string folderName = type + "_" + camera + "_obj" + std::to_string(obj);
        folders.push_back(folderName);
      }
    }
  }
    
  std::cout << "=== Processing images in 40 folders ===" << std::endl;
  std::cout << "Base path: " << basePath << std::endl;
    
  int totalProcessed = 0;
  int totalFailed = 0;
    
  // Process each folder
  for(size_t h = 0; h < outputNum_; h++)
  {
    if(changeRatioFlag_ && outputNum_ > 1)
    {
      ratio = static_cast<double>(h) / (double)(outputNum_-1); // Generate ratio from 0.0 to 1.0
    }

    if(!ros::ok())
    {
      break; // Exit loop if ROS is shutting down
    }

    std::string outParentFolderPath = outBasePath + "/output" + std::to_string(h);
    if(cam6EnableFlag_)
    {
      fs::remove_all(outParentFolderPath);
      fs::create_directories(outParentFolderPath);
    }
    for (size_t i = 0; i < folders.size(); ++i)
    {
      std::string folderPath = basePath + "/" + folders[i];
      std::string outFolderPath = outBasePath + "/output" + std::to_string(h) + "/" + folders[i];
      std::string currentFolder = folders[i];

      // Determine camera type from folder name
      bool isCam6 = currentFolder.find("cam6") != std::string::npos;
      bool isCam12 = currentFolder.find("cam12") != std::string::npos;

      std::cout << "\n[" << (i+1) << "/" << folders.size() << "] " << folders[i];
      if (isCam6 && cam6EnableFlag_)
      {
        std::cout << " (using morphTool6)";
      } 
      else if (isCam12 && !cam6EnableFlag_)
      {
        std::cout << " (using morphTool12)";
      }
      else
      {
        std::cout << " (invalid camera type)";
        continue;
      }
      std::cout << std::endl;

      if (!fs::exists(folderPath))
      {
        std::cout << "  Skip: Folder does not exist" << std::endl;
        continue;
      }

      // Search for image pairs in the folder
      std::vector<std::pair<std::string, std::string>> imagePairs;

      try
      {
        for (const auto& entry : fs::directory_iterator(folderPath))
        {
          std::string filename = entry.path().filename().string();

          if (ends_with(filename, "_camL.png"))
          {
            std::string baseName = filename.substr(0, filename.length() - 9); // Remove "_camL.png"
            std::string rightFile = baseName + "_camR.png";

            if (fs::exists(folderPath + "/" + rightFile))
            {
              imagePairs.push_back({folderPath + "/" + filename, folderPath + "/" + rightFile});
            }
          }
        }
      } 
      catch (const std::exception& e) 
      {
        std::cout << "  Error: " << e.what() << std::endl;
        continue;
      }

      if (imagePairs.empty())
      {
        std::cout << "  No image pairs found" << std::endl;
        continue;
      }

      std::cout << "  Found image pairs: " << imagePairs.size() << std::endl;
      // Create output folders
      for(int a = 0; a < methodName.size(); a++)
      {
        std::string outputDir = outFolderPath + "/" + methodName[a] + "_result";

        fs::create_directories(outputDir);
      }

      // 各画像ペアを処理
      for (size_t j = 0; j < imagePairs.size(); ++j)
      {
        std::string leftPath = imagePairs[j].first;
        std::string rightPath = imagePairs[j].second;

        cv::Mat leftImg = cv::imread(leftPath);
        cv::Mat rightImg = cv::imread(rightPath);

        if (leftImg.empty() || rightImg.empty())
        {
          std::cout << "      Error: Failed to load images" << std::endl;
          totalFailed++;
          
          continue;
        }

        std::array<cv::cuda::GpuMat, 2> narrowImg_, transNarrowImg_, aroundImg_, transAroundImg_, aroundKey_, narrowKey_, trimKey_;
        std::array<cv::Vec3f, 2> trans_;
        std::array<std::array<cv::cuda::GpuMat, 2>, 2> aroundTrans_, aroundIn2Out_, narrowTrans_, narrowIn2Out_, transNarrowIn2Out_, transNarrowTrans_, transAroundTrans_, transAroundIn2Out_, trimTrans_;
        cv::Rect midROI_;
        double fovDeg_;

        AroundSphereRenderingDepth(leftImg, rightImg, euler, center1, center2, camBase_, ratio, vsrt_, s2sptWide_, fovDeg_, aroundImg_, trans_, aroundKey_, aroundTrans_, aroundIn2Out_);
        midROI_ = vsrt_->GetOutROI(fovDeg_);

        AroundSphereRendering(leftImg, rightImg, trans_, euler, center1, center2, vsrtTrans_, transAroundImg_, transAroundTrans_, transAroundIn2Out_);

        NarrowSphereRendering(leftImg, rightImg, trans_, euler, center1, center2, ssrtTrans_, transNarrowImg_, transNarrowTrans_, transNarrowIn2Out_);

        TrimFeature(aroundImg_[0], aroundImg_[1], midROI_, aroundTrans_, ssptTrim_, trimKey_, trimTrans_);

        NarrowSphereRenderingFeature(leftImg, rightImg, {cv::Vec3f(0, 0, 0), cv::Vec3f(0, 0, 0)}, euler, center1, center2, ssrt_, ssptNarrow_, narrowImg_, narrowKey_, narrowTrans_, narrowIn2Out_);

        std::string leftFilename = fs::path(leftPath).filename().string();
        std::string baseName = leftFilename.substr(0, leftFilename.length() - 9);

        for(int d = 0; d < methodName.size(); d++)
        {
          std::cout << "OutNum = " << h << "/" << outputNum_ << ", folderNum = " << i << "/" << folders.size() << ", imagePairNum = " << j << "/" << imagePairs.size() << ", methodNum = " << d << "/" << methodName.size() << std::endl;
          std::string outputPath = outFolderPath + "/" + methodName[d] + "_result/" + baseName + "_" + methodName[d] + "_result.png";
          cv::Mat outImg_;
          bool processedFlag_ = false;

          if(methodName[d] == "normal")
          {
            NormalMorph(narrowImg_, narrowKey_, ratio, ssrt_, ssptNarrow_, outImg_);
            processedFlag_ = true;
          }
          else if(methodName[d] == "around")
          {
            AroundMorph(aroundImg_, aroundKey_, narrowKey_, narrowTrans_, aroundIn2Out_, ratio, vsrt_, s2sptWide_, ssptNarrow_, outImg_);
            processedFlag_ = true;
          }
          else if(methodName[d] == "translation")
          {
            TranslationMorph(transNarrowImg_, trimKey_, trimTrans_, transNarrowIn2Out_, ratio, ssrtTrans_, ssptTrim_, outImg_);
            processedFlag_ = true;
          }
          else if(methodName[d] == "proposal")
          {
            ProposalMorph(transAroundImg_, aroundKey_, trimKey_, aroundTrans_, trimTrans_, transAroundIn2Out_, ratio, vsrtTrans_, s2sptWide_, ssptTrim_, outImg_);
            processedFlag_ = true;
          }

          if(processedFlag_)
          {
            if(cv::imwrite(outputPath, outImg_))
            {
              std::cout << "      Success: Save completed" << outputPath << std::endl;
              
              totalProcessed++;
              std::cout << totalProcessed*100.0/(double)(outputNum_*(folders.size()/2)*imagePairs.size()*methodName.size()) << " \% Complete" << std::endl;
            }
            else
            {
              std::cout << "      Error: Save failed" << std::endl;
              totalFailed++;
            }
          }
          else
          {
            std::cout << "      Error: Processing skipped" << std::endl;
            totalFailed++;
          }
        }
      }
    }
  }

  std::cout << "\n=== Finish ===" << std::endl;
  std::cout << "Success: " << totalProcessed  << std::endl;
  std::cout << "Failed: " << totalFailed << std::endl;

  ros::shutdown();
  return totalFailed == 0 ? 0 : 1;
}