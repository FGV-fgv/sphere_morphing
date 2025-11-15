#include <ros/ros.h>
#include <opencv2/opencv.hpp>
#include <filesystem>
#include "sphere_morph/fisheye_movement/virtual_sphere_rendering_tool.hpp"
#include "sphere_morph/fisheye_movement/simple_sphere_rendering_tool.hpp"
#include "sphere_morph/tool/image_tool.h"

class AllSphereRendering
{
  public:
    AllSphereRendering();
    ~AllSphereRendering();
    
    void Run();

  private:
    cv::Point2i m_centerPts;
    std::vector<std::string> m_imgPath;

    std::string m_outPath;
    int m_radius;
};

AllSphereRendering::AllSphereRendering()
{
  std::string inputPath_, filterName_, fileName_;
  ImageTool it_;

  //! rosparam取得
  ros::NodeHandle pnh_("~");
  pnh_.param<std::string>("input_folder_path", inputPath_, "/home/nir-docker/shared_storage/calib_data/");
  pnh_.param<std::string>("output_folder_path", m_outPath, "~/catkin_ws/src/hsrb_whill_test/calibration_image/checker_000.png");
  pnh_.param<int>("center_x", m_centerPts.x, 743);
  pnh_.param<int>("center_y", m_centerPts.y, 743);
  pnh_.param<int>("radius", m_radius, 743);
  pnh_.param<std::string>("filter_name", filterName_, "default");

  if(filterName_ == "default")
  {
    // デフォルトのフィルタ名を使用
    fileName_ = ".png";
  }
  else
  {
    // ユーザー指定のフィルタ名を使用
    fileName_ = filterName_+".png";
  }

  m_imgPath = it_.fileList(inputPath_, fileName_);
}

AllSphereRendering::~AllSphereRendering()
{

}

void AllSphereRendering::Run()
{
  cv::cuda::GpuMat inImgGPU_, outImgGPU_, in2out_;
  std::array<cv::cuda::GpuMat, 2> transMat_;
  cv::Mat inImg_, outImg_;
  cv::Size inSize_;
  std::unique_ptr<VirtualSphereRenderingTool> vsrt_;
  std::unique_ptr<SimpleSphereRenderingTool> ssrt_;

  for(int a = 0; a < m_imgPath.size(); a++)
  {
    std::cout << "Readimg Image at " << m_imgPath[a] << std::endl;

    inImg_ = cv::imread(m_imgPath[a]);

    if(inImg_.data == NULL)
    {
      std::cout << "Failed Reading Image at " << m_imgPath[a] << std::endl;
      continue;
    }
    else
    {
      std::cout << "Image Width = " << inImg_.size().width << std::endl;
      std::cout << "Image Height = " << inImg_.size().height << std::endl;
      inSize_ = inImg_.size();

      vsrt_ = std::make_unique<VirtualSphereRenderingTool>(180, inSize_, 80, m_radius);

      vsrt_->SingleRendering(cv::Vec3f(0,0,0), cv::Vec4f(0,0,0,1), m_centerPts, transMat_, in2out_);

      break;
    }
  }

  for(int a = 0; a < m_imgPath.size(); a++)
  {
    std::cout << "Readimg Image " << a << "/" << m_imgPath.size() << " at " << m_imgPath[a] << std::endl;

    inImg_ = cv::imread(m_imgPath[a]);

    if(inImg_.data == NULL)
    {
      std::cout << "Failed Reading Image at " << m_imgPath[a] << std::endl;
      continue;
    }
    else
    {
      if(inImg_.size() != inSize_)
      {
        std::cout << "Image Size is not same as first image. Skipping..." << std::endl;
        continue;
      }

      inImgGPU_.upload(inImg_);

      vsrt_->SingleRendering(cv::Vec3f(0,0,0), cv::Vec4f(0,0,0,1), m_centerPts, transMat_, in2out_);

      cv::cuda::remap(inImgGPU_, outImgGPU_, transMat_[0](vsrt_->GetOutROI()), transMat_[1](vsrt_->GetOutROI()), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

      outImgGPU_.download(outImg_);
      // 拡張子なしのファイル名を取得
      std::string stem_ = std::experimental::filesystem::path(m_imgPath[a]).stem().string();
      std::string outputFileName = m_outPath + stem_ + "_sphere.png";
      cv::imwrite(outputFileName, outImg_);
    }
  }
}

int main(int argc, char **argv)
{
  ros::init(argc, argv, "all_sphere_rendering");
  AllSphereRendering allSphereRendering;
  allSphereRendering.Run();
  ros::waitForShutdown();
  return 0;
}