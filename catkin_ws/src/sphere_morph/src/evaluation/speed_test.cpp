#include <ros/ros.h>
#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <experimental/filesystem>
#include <opencv2/opencv.hpp>
#include "sphere_morph/fisheye_movement/expand_mono_morph_tool.hpp"
#include "sphere_morph/fisheye_movement/normal_mono_morph_tool.hpp"

namespace fs = std::experimental::filesystem;

bool ends_with(const std::string& str, const std::string& suffix)
{
  if (suffix.length() > str.length()) 
  {
    return false;
  }
  
  return str.compare(str.length() - suffix.length(), suffix.length(), suffix) == 0;
}

int main(int argc, char* argv[]) 
{
  ros::init(argc, argv, "quality_test_data_generator");
  std::string basePath, outBasePath;
  bool cam6EnableFlag_ = true;
  bool changeRatioFlag_ = false;
  bool initFlag_ = true;
  int outputNum_ = 100;
  double ratio = 0.5;
  cv::Size inSize_;

  //! rosparam取得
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
    std::cerr << "The output count must be an integer greater than or equal to 1." << std::endl;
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

  ExpandMonoMorphTool emmt_(180, 80, 570, 0.7, camBase_, inSize_, false);
  NormalMonoMorphTool nmmt_(180, 80, 570, 0.7, camBase_, inSize_, false);
  
  // Generate 40 folder names
  std::vector<std::string> folders;
  std::vector<std::string> types = {"solid", "real"};
  std::vector<std::string> cameras = {"cam6", "cam12"};

  std::string csvExpand, csvNormal;

  if(cam6EnableFlag_)
  {
    csvExpand = outBasePath + "/proposed_cam6_result_processing_times.csv";
    csvNormal = outBasePath + "/normal_cam6_result_processing_times.csv";
  }
  else
  {
    csvExpand = outBasePath + "/proposed_cam12_result_processing_times.csv";
    csvNormal = outBasePath + "/normal_cam12_result_processing_times.csv";
  }

  std::ofstream csvFileExpand(csvExpand);
  std::ofstream csvFileNormal(csvNormal);
    
  if (csvFileExpand.is_open())
  {
    // CSV header
    csvFileExpand << "folder_name,file_name,total_time_ms,avg_time_ms,success\n";
  } 
  else
  {
    std::cout << "\n=== CSV output error ===" << std::endl;
    std::cout << "Failed to create CSV file: " << csvExpand << std::endl;

    return 1;
  }

  if (csvFileNormal.is_open())
  {
    // CSV header
    csvFileNormal << "folder_name,file_name,total_time_ms,avg_time_ms,success\n";
  } 
  else
  {
    std::cout << "\n=== CSV output error ===" << std::endl;
    std::cout << "Failed to create CSV file: " << csvNormal << std::endl;

    return 1;
  }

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
      // Process each image pair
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
        
        cv::Mat outImg_;
        cv::Vec4f quatVec_(0, 0, 0, 1);

        std::string leftFilename = fs::path(leftPath).filename().string();
        std::string baseName = leftFilename.substr(0, leftFilename.length() - 9);

        if(initFlag_)
        {
          // initialize
          for(int a = 0; a < 3; a++)
          {
            emmt_.Run(leftImg, rightImg, center1, center2, ratio, quatVec_, outImg_);
            nmmt_.Run(leftImg, rightImg, center1, center2, ratio, quatVec_, outImg_);
          }
          initFlag_ = false;
        }

        {
          ros::Time startTime = ros::Time::now();
          for(int a = 0; a < 10; a++)
          {
            emmt_.Run(leftImg, rightImg, center1, center2, ratio, quatVec_, outImg_);
          }
          ros::Duration totalTime = ros::Time::now() - startTime;
          double avgTime = totalTime.toSec() * 1000.0 / 10.0;

          csvFileExpand << folders[i] << ","
                    << baseName << ","
                    << std::fixed << std::setprecision(3) << totalTime.toSec() * 1000.0 << ","
                    << std::fixed << std::setprecision(3) << avgTime << ","
                    << "true" << "\n";
        }

        {
          ros::Time startTime = ros::Time::now();
          for(int a = 0; a < 10; a++)
          {
            nmmt_.Run(leftImg, rightImg, center1, center2, ratio, quatVec_, outImg_);
          }
          ros::Duration totalTime = ros::Time::now() - startTime;
          double avgTime = totalTime.toSec() * 1000.0 / 10.0;

          csvFileNormal << folders[i] << ","
                    << baseName << ","
                    << std::fixed << std::setprecision(3) << totalTime.toSec() * 1000.0 << ","
                    << std::fixed << std::setprecision(3) << avgTime << ","
                    << "true" << "\n";
        }
      }
    }
  }

  std::cout << "\n=== Finish ===" << std::endl;

  ros::shutdown();
  return totalFailed == 0 ? 0 : 1;
}