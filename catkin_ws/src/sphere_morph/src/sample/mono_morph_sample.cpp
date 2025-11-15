#include <ros/ros.h>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <sensor_msgs/CompressedImage.h>
#include <geometry_msgs/Quaternion.h>
#include <geometry_msgs/Vector3.h>
#include "sphere_morph/fisheye_movement/expand_mono_morph_tool.hpp"
#include "sphere_morph/fisheye_movement/normal_mono_morph_tool.hpp"
#include "sphere_morph/fisheye_movement/nvjpeg_encode_tool.hpp"

class MonoMorphSample
{
  public:
    MonoMorphSample();

  private:
    ros::NodeHandle m_nh;
};

MonoMorphSample::MonoMorphSample()
{
  std::string inputLPath_, inputRPath_;
  std::array<cv::Mat, 2> inImg_;
  //! rosparam取得
  ros::NodeHandle pnh_("~");
  pnh_.param<std::string>("input_pathL", inputLPath_, "~/catkin_ws/src/hsrb_whill_test/calibration_image/checker_000.png");
  pnh_.param<std::string>("input_pathR", inputRPath_, "~/catkin_ws/src/hsrb_whill_test/calibration_image/checker_000.png");

  //! 画像読み込み
  std::cout << "Reading Left Image at" << inputLPath_ << std::endl;
  inImg_[0] = cv::imread(inputLPath_);
  if(inImg_[0].data == NULL)
  {
    std::cout << "Faild Reading Image" << std::endl;
    
    return;
  }
  else
  {
    std::cout << "Left Image Width = " << inImg_[0].size().width << std::endl;
    std::cout << "Left Image Height = " << inImg_[0].size().height << std::endl;
  }
  
  std::cout << "Reading Right Image at" << inputRPath_ << std::endl;
  inImg_[1] = cv::imread(inputRPath_);
  if(inImg_[1].data == NULL)
  {
    std::cout << "Faild Reading Image" << std::endl;
    
    return;
  }
  else
  {
    std::cout << "Right Image Width = " << inImg_[1].size().width << std::endl;
    std::cout << "Right Image Height = " << inImg_[1].size().height << std::endl;
  }

  ExpandMonoMorphTool emmt_(180, 80, 570, 0.7, 0.063, inImg_[0].size(), false);
  NvJpegEncodeTool net_(emmt_.GetOutSize());
  // NormalMonoMorphTool nmmt_(180, 80, 570, 0.7, 0.063, inImg_[0].size(), false);
  // NvJpegEncodeTool net_(nmmt_.GetOutSize());
  std::array<cv::Point, 2> center_;
  center_[0] = cv::Point(630, 480);
  center_[1] = cv::Point(640, 480);
  std::array<cv::cuda::GpuMat, 2> inImgGPU_;
  cv::cuda::GpuMat outImgVecGPU_;
  sensor_msgs::CompressedImage::Ptr outImgPtr_;
  ros::Publisher imgPub_ = m_nh.advertise<sensor_msgs::CompressedImage>("/view_morph/sample/compressed", 1);
  geometry_msgs::Quaternion quat_;
  cv::Vec4f quatVec_(0, 0, 0, 1);
  double ratio_;
  cv::cuda::Stream m_cudaStream[6];

  inImgGPU_[0].upload(inImg_[0]);
  inImgGPU_[1].upload(inImg_[1]);

  ros::WallTime startTime_ = ros::WallTime::now();

  while(ros::ok())
  {
    ratio_ = 0.5 + 0.5*sin(2*M_PI*(ros::WallTime::now()-startTime_).toSec()/10.0);
    emmt_.Run(inImgGPU_[0], inImgGPU_[1], center_[0], center_[1], ratio_, quatVec_, outImgVecGPU_);
    // nmmt_.Run(inImgGPU_[0], inImgGPU_[1], center_[0], center_[1], ratio_, quatVec_, outImgVecGPU_);

    if(outImgVecGPU_.empty())
    {
      std::cout << "Empty Image" << std::endl;
      continue;
    }

    net_.Encode(outImgVecGPU_, outImgPtr_);

    imgPub_.publish(*(outImgPtr_));
  }
}

int main(int argc, char **argv)
{
  ros::init(argc, argv, "mono_morph_sample");
  MonoMorphSample MonoMorphSample;
  ros::waitForShutdown();
  return 0;
}