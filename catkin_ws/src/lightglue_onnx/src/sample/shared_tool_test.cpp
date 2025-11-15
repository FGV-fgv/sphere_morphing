#include <ros/ros.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include "lightglue_onnx/lightglue_cpu_tool.hpp"

class SharedToolTest
{
  public:
    SharedToolTest();

  private:
};

SharedToolTest::SharedToolTest()
{
  std::cout << "SharedToolTest" << std::endl;

  cv::Mat img1_ = cv::imread("/home/nir-docker/catkin_ws/src/lightglue_onnx/assets/sacre_coeur1_512.jpg");
  cv::Mat img2_ = cv::imread("/home/nir-docker/catkin_ws/src/lightglue_onnx/assets/sacre_coeur2_512.jpg");
  std::array<cv::Mat, 2> inImg_;
  std::array<cv::cuda::GpuMat, 2> inImgGPU_;

  if (img1_.empty() || img2_.empty())
  {
    std::cerr << "Error: Could not load images." << std::endl;
    return;
  }

  cv::resize(img1_, inImg_[0], cv::Size(512, 512));
  cv::resize(img2_, inImg_[1], cv::Size(512, 512));

  inImgGPU_[0].upload(inImg_[0]);
  inImgGPU_[1].upload(inImg_[1]);

  
  std::array<cv::Mat, 3> outKey_;
  std::array<cv::cuda::GpuMat, 3> outKeyGPU_;

  {
    LightGlueCPUTool lct_("/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/test_model_512_n256.onnx", inImg_[0].size());
    lct_.Run(inImgGPU_, 0.7, outKeyGPU_);
    std::cout << "Start GPU Process" << std::endl;
    ros::WallTime startTime_ = ros::WallTime::now();
    for(int a = 0; a < 100; a++)
    {
      lct_.Run(inImgGPU_, 0.7, outKeyGPU_);
    }
    ros::WallTime endTime_ = ros::WallTime::now();

    std::cout << "GPU Process Time: " << (endTime_ - startTime_).toSec()*1000.0/100.0 << " msec" << std::endl;
  }
}

int main(int argc, char **argv)
{
  ros::init(argc, argv, "shared_tool_test");
  SharedToolTest SharedToolTest;
  return 0;
}