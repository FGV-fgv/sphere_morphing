#ifndef   IMAGE_TOOL_H
#define   IMAGE_TOOL_H

#include <ros/ros.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/core.hpp>
#include <opencv2/calib3d/calib3d.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <iostream>
#include <experimental/filesystem>
#include <boost/thread.hpp>
#include <boost/thread/thread.hpp>
#include <boost/filesystem/path.hpp>
#include <boost/filesystem/operations.hpp>

using namespace std;
using namespace cv;
namespace fs = std::experimental::filesystem;

class ImageTool
{
  public:
		ImageTool();

		vector<Mat> LoadImage(const string imagePath_, const string extension_);
		vector<string> fileList(string dir_, string ext_);
		vector<string> fileList(string dir_, string ext_, string nameFilter_);
		void ImageDivideMono(const vector<Mat> &inputImg_, vector<Mat> &leftImg_, vector<Mat> &rightImg_);
		void ImageDivide(const vector<Mat> &inputImg_, vector<Mat> &leftImg_, vector<Mat> &rightImg_);
		void DrawFeatureMatchingResult(const std::array<cv::cuda::GpuMat, 2> &inImg_, const std::array<cv::cuda::GpuMat, 2> &inKey_, cv::Mat &out_, const bool lineFlag_ = true);
};

#endif // IMAGE_TOOL_H