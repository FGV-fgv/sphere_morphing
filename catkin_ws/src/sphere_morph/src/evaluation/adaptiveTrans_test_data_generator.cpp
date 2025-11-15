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

bool containsSuffix(const std::string& filename, const std::string& suffix = "10cm")
{
    return filename.find(suffix) != std::string::npos;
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
                                std::array<cv::Vec3f, 2> &adaptiveTrans_,
                                std::array<cv::Vec3f, 2> &minTrans_)
{
  static std::array<cv::cuda::GpuMat, 2> widePhiTheta_, inImgGPU_, outImg_, aroundKey_;
  static std::array<std::array<cv::cuda::GpuMat, 2>, 2> wideTrans_, wideIn2Out_;
  static std::unique_ptr<DepthEstimationTool> det_(new DepthEstimationTool(vsrt_->GetMidSize(), s2sptWide_->GetFeatureNum(), camBase_, 80));
  static std::unique_ptr<DepthEstimationTool> detMin_(new DepthEstimationTool(vsrt_->GetMidSize(), s2sptWide_->GetFeatureNum(), camBase_, 80));
  static std::vector<double> depthVec_(2), depthMinVec_(2);

  vsrt_->DoubleRendering(cv::Vec3f(0,0,0), euler_, center1_, center2_, wideTrans_, wideIn2Out_, widePhiTheta_);

  inImgGPU_[0].upload(inImg1_);
  inImgGPU_[1].upload(inImg2_);

  cv::cuda::remap(inImgGPU_[0], outImg_[0], wideTrans_[0][0], wideTrans_[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
  cv::cuda::remap(inImgGPU_[1], outImg_[1], wideTrans_[1][0], wideTrans_[1][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

  s2sptWide_->SingleRun(outImg_, aroundKey_);

  cudaDeviceSynchronize();

  detMin_->StereoEstimationMin(aroundKey_[0], aroundKey_[1], widePhiTheta_, widePhiTheta_, depthMinVec_, 1, 0, ratio_);
  det_->MinimizeDistortion(aroundKey_[0], aroundKey_[1], widePhiTheta_, widePhiTheta_, ratio_, depthVec_);

  adaptiveTrans_[0][0] = ratio_*camBase_/depthVec_[0];
  adaptiveTrans_[1][0] = -(1-ratio_)*camBase_/depthVec_[1];

  minTrans_[0][0] = ratio_*camBase_/depthMinVec_[0];
  minTrans_[1][0] = -(1-ratio_)*camBase_/depthMinVec_[1];
}

int main(int argc, char* argv[]) 
{
  ros::init(argc, argv, "adaptiveTrans_quality_test");
  std::string basePath, outBasePath;
  bool cam6EnableFlag_ = true;
  bool changeRatioFlag_ = false;
  int outputNum_ = 1;
  double ratio = 0.5;
  std::vector<std::string> methodName, distanceName;
  cv::Size inSize_;

  methodName.push_back("adaptive");
  methodName.push_back("minimal");
  methodName.push_back("static");
  methodName.push_back("none");

  distanceName.push_back("10cm");
  distanceName.push_back("20cm");
  distanceName.push_back("30cm");
  distanceName.push_back("40cm");
  distanceName.push_back("50cm");
  distanceName.push_back("60cm");
  distanceName.push_back("70cm");
  distanceName.push_back("80cm");
  distanceName.push_back("90cm");
  distanceName.push_back("100cm");

  // Get rosparam
  ros::NodeHandle pnh_("~");
  pnh_.param<std::string>("input_folder_path", basePath, "/home/nir-docker/shared_storage/2025-6-24_data/scene1/");
  pnh_.param<std::string>("output_folder_path", outBasePath, "/home/nir-docker/shared_storage/2025-6-24_data/scene1/");
  pnh_.param<bool>("cam6_flag", cam6EnableFlag_, true);
  pnh_.param<bool>("change_ratio_flag", changeRatioFlag_, false);
  pnh_.param<int>("output_num", outputNum_, 1);
  pnh_.param<int>("input_image_width", inSize_.width, 1280);
  pnh_.param<int>("input_image_height", inSize_.height, 960);
  pnh_.param<double>("ratio", ratio, 0.5);

  if (outputNum_ <= 0)
  {
    std::cerr << "Output number must be an integer greater than or equal to 1." << std::endl;
    return 1;
  }

  double camBase_ = 0;
  if(cam6EnableFlag_)
  {
    camBase_ = 0.063; // cam6 baseline
  }
  else
  {
    camBase_ = 0.12; // cam12 baseline
  }

  std::unique_ptr<VirtualSphereRenderingTool> vsrt_(new VirtualSphereRenderingTool(180, inSize_, 80, 570));
  std::unique_ptr<SimpleSphereRenderingTool> ssrtTrans_(new SimpleSphereRenderingTool(180, inSize_, 80, 570));
  std::unique_ptr<Split2SuperPointTool> s2sptWide_(new Split2SuperPointTool("/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/superpoint_368_184_n512_b4.onnx", vsrt_->GetMidSize(), 0.7, 0.00001));

  // Parameters for rendering
  cv::Point center1(630, 480);
  cv::Point center2(645, 460);
  cv::Vec3f euler(0.0f, 0.0f, 0.0f);
  
  std::vector<std::string> folders;
  std::vector<std::string> types = {"solid", "real"};
  std::vector<std::string> cameras = {"cam6", "cam12"};
  
  for (const auto& type : types)
  {
    for (const auto& camera : cameras)
    {
      for (int obj = 0; obj < 12; ++obj)
      {
        std::string folderName = type + "_" + camera + "_obj" + std::to_string(obj);
        folders.push_back(folderName);
      }
    }
  }

  std::cout << "=== Start Processing ===" << std::endl;
  std::cout << "Path : " << basePath << std::endl;
    
  int totalProcessed = 0;
  int totalFailed = 0;
    
  // Process each folder
  for(size_t h = 0; h < outputNum_; h++)
  {
    if(changeRatioFlag_ && outputNum_ > 1)
    {
      ratio = static_cast<double>(h) / (double)(outputNum_-1);
    }

    if(!ros::ok())
    {
      break; // Exit loop if ROS is shut down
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
        std::cout << " (Invalid camera type)";
        continue;
      }
      std::cout << std::endl;

      if (!fs::exists(folderPath))
      {
        std::cout << "Skip: Folder does not exist" << std::endl;
        continue;
      }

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
        std::cout << "  No image pair found" << std::endl;
        continue;
      }

      std::cout << "  Found image pairs: " << imagePairs.size() << " pairs" << std::endl;

      // Create output folders
      for(int a = 0; a < methodName.size(); a++)
      {
        std::string outputDir = outFolderPath + "/" + methodName[a] + "_result";

        fs::create_directories(outputDir);
      }

      // Process each image pair
      for (size_t j = 0; j < imagePairs.size(); ++j)
      {
        std::string leftPath = imagePairs[j].first;
        std::string rightPath = imagePairs[j].second;

        cv::Mat leftImg = cv::imread(leftPath);
        cv::Mat rightImg = cv::imread(rightPath);

        if (leftImg.empty() || rightImg.empty())
        {
          std::cout << "      Error: Failed to load image" << std::endl;
          totalFailed++;
          
          continue;
        }

        std::array<cv::cuda::GpuMat, 2> narrowImg_, transNarrowImg_, aroundImg_, transAroundImg_, aroundKey_, narrowKey_, trimKey_, phiTheta_, inImgGPU_;
        std::array<cv::Vec3f, 2> adaptiveTrans_, minTrans_, staticTrans_;
        std::array<std::array<cv::cuda::GpuMat, 2>, 2> aroundTrans_, aroundIn2Out_, narrowTrans_, narrowIn2Out_, transNarrowIn2Out_, transNarrowTrans_, transAroundTrans_, transAroundIn2Out_, trimTrans_;

        AroundSphereRenderingDepth(leftImg, rightImg, euler, center1, center2, camBase_, ratio, vsrt_, s2sptWide_, adaptiveTrans_, minTrans_);

        inImgGPU_[0].upload(leftImg);
        inImgGPU_[1].upload(rightImg);

        // Generate output file name
        std::string leftFilename = fs::path(leftPath).filename().string();
        std::string baseName = leftFilename.substr(0, leftFilename.length() - 9); // Remove "_camL.png"

        for(int disID = 0; disID < distanceName.size(); disID++)
        {
          if(containsSuffix(baseName, distanceName[disID]))
          {
            staticTrans_[0][0] = ratio*camBase_/(0.1 + disID*0.1);
            staticTrans_[1][0] = -(1-ratio)*camBase_/(0.1 + disID*0.1);
            break;
          }
        }

        for(int d = 0; d < methodName.size(); d++)
        {
          std::cout << "OutNum = " << h << "/" << outputNum_ << ", folderNum = " << i << "/" << folders.size() << ", imagePairNum = " << j << "/" << imagePairs.size() << ", methodNum = " << d << "/" << methodName.size() << std::endl;
          std::string outputPath = outFolderPath + "/" + methodName[d] + "_result/" + baseName + "_" + methodName[d] + "_result.png";
          cv::Mat outImg_;
          cv::cuda::GpuMat outImgGPU_;
          bool processedFlag_ = false;

          if(methodName[d] == "adaptive")
          {
            ssrtTrans_->SingleRendering(adaptiveTrans_[0], euler, center1, transNarrowTrans_[0], transNarrowIn2Out_[0], phiTheta_);
            cv::cuda::remap(inImgGPU_[0], outImgGPU_, transNarrowTrans_[0][0], transNarrowTrans_[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

            processedFlag_ = true;
          }
          else if(methodName[d] == "minimal")
          {
            ssrtTrans_->SingleRendering(minTrans_[0], euler, center1, transNarrowTrans_[0], transNarrowIn2Out_[0], phiTheta_);
            cv::cuda::remap(inImgGPU_[0], outImgGPU_, transNarrowTrans_[0][0], transNarrowTrans_[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
            
            processedFlag_ = true;
          }
          else if(methodName[d] == "static")
          {
            ssrtTrans_->SingleRendering(staticTrans_[0], euler, center1, transNarrowTrans_[0], transNarrowIn2Out_[0], phiTheta_);
            cv::cuda::remap(inImgGPU_[0], outImgGPU_, transNarrowTrans_[0][0], transNarrowTrans_[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
            
            processedFlag_ = true;
          }
          else if(methodName[d] == "none")
          {
            ssrtTrans_->SingleRendering(cv::Vec3f(0,0,0), euler, center1, transNarrowTrans_[0], transNarrowIn2Out_[0], phiTheta_);
            cv::cuda::remap(inImgGPU_[0], outImgGPU_, transNarrowTrans_[0][0], transNarrowTrans_[0][1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
            
            processedFlag_ = true;
          }

          outImgGPU_.download(outImg_);

          if(processedFlag_)
          {
            if(cv::imwrite(outputPath, outImg_))
            {
              std::cout << "      Saved successfully: " << outputPath << std::endl;
              
              totalProcessed++;
              std::cout << totalProcessed*100.0/(double)(outputNum_*(folders.size()/2)*imagePairs.size()*methodName.size()) << " \% Complete" << std::endl;
            }
            else
            {
              std::cout << "      Error: Failed to save" << std::endl;
              totalFailed++;
            }
          }
          else
          {
            std::cout << "      Error: Skipped processing" << std::endl;
            totalFailed++;
          }
        }
      }
    }
  }

  std::cout << "\n=== Processing Complete ===" << std::endl;
  std::cout << "Success: " << totalProcessed << " images" << std::endl;
  std::cout << "Failed: " << totalFailed << " images" << std::endl;

  ros::shutdown();
  return totalFailed == 0 ? 0 : 1;
}