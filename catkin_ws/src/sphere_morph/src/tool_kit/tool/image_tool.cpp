#include "sphere_morph/tool/image_tool.h"

ImageTool::ImageTool(){

}

vector<Mat> ImageTool::LoadImage(const string imagePath_, const string extension_)
{
	vector<Mat> result_;
	vector<string> imgList_ = fileList(imagePath_, extension_);

	for(string imgPath_ : imgList_)
	{
    Mat image_ = imread(imgPath_);

		if(image_.data != NULL)
		{
			result_.push_back(image_);
		}
		else
		{
			cout << "couldn't read the image file(" << imgPath_ << ")!!" << endl; 
		}

		if(!ros::ok())
		{
			break;
		}
  }

  return result_;
}

vector<string> ImageTool::fileList(string dir_, string ext_)
{
	//! 対象のディレクトリ直下のファイルのリスト取得
	vector<string> flist_;
	for (auto ent_ : fs::directory_iterator(dir_)){
		if(!fs::is_directory(ent_)){
			string path_ = ent_.path().string();
			if(ext_ != ""){
				auto pos_ = path_.rfind(ext_);
				if(pos_ == std::string::npos)
					continue;
				if(pos_ + ext_.length() != path_.length())
					continue;
			}
			flist_.push_back(path_);
		}
	}
	sort(flist_.begin(), flist_.end());
	return flist_;
}

vector<string> ImageTool::fileList(string dir_, string ext_, string nameFilter_)
{
	//! 対象のディレクトリ直下のファイルのリスト取得（ファイル名フィルタ付き）
	vector<string> flist_;
	for (auto ent_ : fs::directory_iterator(dir_))
	{
		if(!fs::is_directory(ent_))
		{
			string path_ = ent_.path().string();
			string filename_ = ent_.path().filename().string();
			
			// ファイル名フィルタリング
			if(!nameFilter_.empty())
			{
					if(filename_.find(nameFilter_) == std::string::npos)
							continue;
			}
			
			// 拡張子フィルタリング
			if(ext_ != "")
			{
				auto pos_ = path_.rfind(ext_);
				if(pos_ == std::string::npos)
					continue;
				if(pos_ + ext_.length() != path_.length())
					continue;
			}
			flist_.push_back(path_);
		}
	}
	sort(flist_.begin(), flist_.end());
	return flist_;
}

void ImageTool::ImageDivideMono(const vector<Mat> &inputImg_, vector<Mat> &leftImg_, vector<Mat> &rightImg_){
	Mat grayR_, grayL_;
	for(int a = 0; a < inputImg_.size(); a++){
		cvtColor(inputImg_.at(a)(Rect(0, 0, inputImg_.at(a).size().width/2, inputImg_.at(a).size().height)).clone(), grayL_, CV_BGR2GRAY);
		cvtColor(inputImg_.at(a)(Rect(inputImg_.at(a).size().width/2, 0, inputImg_.at(a).size().width/2, inputImg_.at(a).size().height)).clone(), grayR_, CV_BGR2GRAY);

		leftImg_.push_back(grayL_);
		rightImg_.push_back(grayR_);
	}
}

void ImageTool::ImageDivide(const vector<Mat> &inputImg_, vector<Mat> &leftImg_, vector<Mat> &rightImg_){
	Mat trimL_, trimR_;
	for(int a = 0; a < inputImg_.size(); a++){
		trimL_ = inputImg_.at(a)(Rect(0, 0, inputImg_.at(a).size().width/2, inputImg_.at(a).size().height)).clone();
		trimR_ = inputImg_.at(a)(Rect(inputImg_.at(a).size().width/2, 0, inputImg_.at(a).size().width/2, inputImg_.at(a).size().height)).clone();

		leftImg_.push_back(trimL_);
		rightImg_.push_back(trimR_);
	}
}

void ImageTool::DrawFeatureMatchingResult(const std::array<cv::cuda::GpuMat, 2> &inImg_, const std::array<cv::cuda::GpuMat, 2> &inKey_, cv::Mat &out_, const bool lineFlag_)
{
	int featureNum_ = 0;
  cv::Mat in1_, in2_, key1_, key2_;
  inImg_[0].download(in1_);
  inImg_[1].download(in2_);
  inKey_[0].download(key1_);
  inKey_[1].download(key2_);

  out_ = cv::Mat::zeros(cv::Size(in1_.size().width*2, in1_.size().height), CV_8UC3);

  for(int h = 0; h < out_.size().height; h++)
  {
    cv::Vec3b *outPtr_ = out_.ptr<cv::Vec3b>(h);
    cv::Vec3b *inPtr1_ = in1_.ptr<cv::Vec3b>(h);
    cv::Vec3b *inPtr2_ = in2_.ptr<cv::Vec3b>(h);

    for(int w = 0; w < in1_.size().width; w++)
    {
      outPtr_[w] = inPtr1_[w];
      outPtr_[w+in1_.size().width] = inPtr2_[w];
    }
  }

  for(int a = 0; a < key1_.size().height; a++)
  {
    cv::Point2i key1Tmp_, key2Tmp_;

    cv::Vec2s *key1Ptr_ = key1_.ptr<cv::Vec2s>(a);
    cv::Vec2s *key2Ptr_ = key2_.ptr<cv::Vec2s>(a);

    key1Tmp_.x = key1Ptr_[0][0];
    key1Tmp_.y = key1Ptr_[0][1];
    key2Tmp_.x = key2Ptr_[0][0]+in1_.size().width;
    key2Tmp_.y = key2Ptr_[0][1];

		featureNum_++;

		if(lineFlag_)
		{
			cv::line(out_, key1Tmp_, key2Tmp_, cv::Scalar(0, 0, 255), 5, cv::LINE_AA);
		}
		if(in1_.size().width < 300 || in1_.size().height < 300)
		{
			cv::circle(out_, key1Tmp_, 1, cv::Scalar(0,255,0), -1, cv::LINE_AA);
    	cv::circle(out_, key2Tmp_, 1, cv::Scalar(0,255,0), -1, cv::LINE_AA);
		}
		else
		{
			cv::circle(out_, key1Tmp_, 3, cv::Scalar(0,255,0), -1, cv::LINE_AA);
			cv::circle(out_, key2Tmp_, 3, cv::Scalar(0,255,0), -1, cv::LINE_AA);
		}
  }

	if(featureNum_ > 0)
	{
		std::cout << "Feature Matching Result: " << featureNum_ << " features found." << std::endl;
	}
	else
	{
		std::cout << "No features found." << std::endl;
	}
}