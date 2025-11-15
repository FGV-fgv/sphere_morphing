#include <ros/ros.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <opencv2/ccalib/omnidir.hpp>
#include <iostream>

using namespace std;
using namespace cv;

class OutCircleDetector
{
  public:
    OutCircleDetector();
    ~OutCircleDetector();

  private: 
    ros::NodeHandle m_nh;
};

OutCircleDetector::OutCircleDetector()
{
	string outputPath_, inputPath_;
	Mat inputImg_;

	cv::Point2i center_;
  int radius_ = 0.0;
	Size imgSize_;

	//! rosparam取得
  ros::NodeHandle pnh_("~");
  pnh_.param<string>("input_path", inputPath_, "~/catkin_ws/src/hsrb_whill_test/calibration_image/checker_000.png");
	pnh_.param<string>("output_path", outputPath_, "~/catkin_ws/src/hsrb_whill_test/output/");
  pnh_.param<int>("center_x", center_.x, 0);
  pnh_.param<int>("center_y", center_.y, 0);
  pnh_.param<int>("radius", radius_, 0);

	//! 画像読み込み
	cout << "Reading Image at" << inputPath_ << endl;
	inputImg_ = imread(inputPath_);
	imgSize_ = inputImg_.size();
  if(inputImg_.data == NULL)
  {
    cout << "Faild Reading Image" << endl;
    
    return;
  }
  else
  {
    cout << "Image Width = " << imgSize_.width << endl;
    cout << "Image Height = " << imgSize_.height << endl;
  }

  cout << "Drawing Circle..."  << endl;
  cv::circle(inputImg_, center_, radius_, (0, 0, 255), 3);

	//! 補正結果書き出し
  cout << "Outputing Result..."  << endl;
	imwrite(outputPath_, inputImg_.clone());

	ros::shutdown();
}

OutCircleDetector::~OutCircleDetector()
{
  ros::shutdown();
}

int main(int argc, char **argv)
{
	ros::init(argc, argv, "out_circle_ditector");
	OutCircleDetector OutCircleDetector;
	ros::spin();
	return 0;
}