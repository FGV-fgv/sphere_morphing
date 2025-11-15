#include <ros/ros.h>
#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>
#include <experimental/filesystem>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <algorithm>
#include "lightglue_onnx/simple_superpoint_tool.hpp"

namespace fs = std::experimental::filesystem;

struct ImagePair {
    std::string output_path;
    std::string input_path;
    std::string prefix;
    std::string output_folder_name; // e.g., "output0", "output1"
};

class FeatureMatcher {
private:
    std::vector<ImagePair> image_pairs;
    std::string output_csv_path;
    cv::Size input_size;
    std::unique_ptr<SimpleSuperPointTool> sspt_;
    
public:
    FeatureMatcher(const std::string& csv_output_path, const cv::Size &inSize_) : output_csv_path(csv_output_path)
    {
      input_size = inSize_;
      sspt_ = std::make_unique<SimpleSuperPointTool>("/home/nir-docker/catkin_ws/src/lightglue_onnx/weights/superpoint_240_n256.onnx", input_size, 0.7, 0.00001);
    }
    
    void scanDirectories(const std::string& output_base_dir, const std::string& input_dir) {
        std::map<std::string, std::string> input_images;
        
        // Scan input directory sphere_result folders (only once)
        scanInputDirectory(input_dir, input_images);
        std::cout << "Found " << input_images.size() << " images in input directory." << std::endl;
        
        // Find all output directories (output0, output1, etc.)
        std::vector<std::string> output_dirs;
        findOutputDirectories(output_base_dir, output_dirs);
        
        // Process each output directory
        for (const std::string& output_dir : output_dirs) {
            std::cout << "Processing output directory: " << output_dir << std::endl;
            
            std::map<std::string, std::vector<std::string>> output_images;
            scanOutputDirectory(output_dir, output_images);
            std::cout << "Found " << output_images.size() << " unique prefixes in " << fs::path(output_dir).filename().string() << std::endl;
            
            // Create image pairs for this output directory
            createImagePairs(output_images, input_images, fs::path(output_dir).filename().string());
        }
        
        std::cout << "Found " << image_pairs.size() << " total image pairs for matching." << std::endl;
    }
    
    void performMatching() {
        std::ofstream csv_file(output_csv_path);
        if (!csv_file.is_open()) {
            std::cerr << "Error: Could not open CSV file for writing: " << output_csv_path << std::endl;
            return;
        }
        
        // Write CSV header
        csv_file << "Output_Folder,Output_Image,Input_Image,Match_Count,Average_Distance\n";
        
        for (const auto& pair : image_pairs) {
            double distanceResult_ = 0.0;
            int match_count = matchImages(pair.output_path, pair.input_path, distanceResult_);
            
            // Extract filenames for CSV output
            std::string output_filename = fs::path(pair.output_path).filename().string();
            std::string input_filename = fs::path(pair.input_path).filename().string();
            
            csv_file << pair.output_folder_name << "," << output_filename << "," << input_filename << "," << match_count << "," << distanceResult_ << std::endl;
            
            std::cout << "Matched " << output_filename << " with " << input_filename 
                      << ": " << match_count << " matches" << std::endl;
        }
        
        csv_file.close();
        std::cout << "Results saved to: " << output_csv_path << std::endl;
    }
    
private:
    void scanOutputDirectory(const std::string& output_dir, std::map<std::string, std::vector<std::string>>& output_images) {
        for (const auto& obj_entry : fs::directory_iterator(output_dir)) {
            if (fs::is_directory(obj_entry.status())) {
                // Look for all result subdirectories (adaptive_result, median_result, etc.)
                // but exclude sphere_result folders
                for (const auto& result_entry : fs::directory_iterator(obj_entry.path())) {
                    if (fs::is_directory(result_entry.status())) {
                        std::string folder_name = result_entry.path().filename().string();
                        if (folder_name == "sphere_result") {
                            continue; // Skip sphere_result folders in output directory
                        }
                        for (const auto& file_entry : fs::directory_iterator(result_entry.path())) {
                            if (file_entry.path().extension() == ".png") {
                                std::string filename = file_entry.path().filename().string();
                                std::string prefix = extractPrefix(filename);
                                if (!prefix.empty()) {
                                    output_images[prefix].push_back(file_entry.path().string());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    
    void scanInputDirectory(const std::string& input_dir, std::map<std::string, std::string>& input_images) {
        for (const auto& obj_entry : fs::directory_iterator(input_dir)) {
            if (fs::is_directory(obj_entry.status())) {
                std::string sphere_result_path = obj_entry.path().string() + "/sphere_result";
                if (fs::exists(sphere_result_path) && fs::is_directory(fs::status(sphere_result_path))) {
                    for (const auto& file_entry : fs::directory_iterator(sphere_result_path)) {
                        if (file_entry.path().extension() == ".png") {
                            std::string filename = file_entry.path().filename().string();
                            std::string prefix = extractPrefix(filename);
                            if (!prefix.empty()) {
                                input_images[prefix] = file_entry.path().string();
                            }
                        }
                    }
                }
            }
        }
    }
    
    std::string extractPrefix(const std::string& filename) {
        // Extract prefix before "_result.png"
        // Example: "cloud_cam12_obj0_100cm_adaptive_result.png" -> "cloud_cam12_obj0_100cm"
        // Example: "cloud_cam12_obj0_100cm_sphere_result.png" -> "cloud_cam12_obj0_100cm"
        std::regex pattern(R"(^(.+)_[^_]+_result\.(png|jpg|jpeg)$)");
        std::smatch matches;
        
        if (std::regex_match(filename, matches, pattern)) {
            std::cout << "Extracted prefix: '" << matches[1].str() << "' from filename: '" << filename << "'" << std::endl;
            return matches[1].str();
        }
        std::cout << "Failed to extract prefix from filename: '" << filename << "'" << std::endl;
        return "";
    }
    
    void createImagePairs(const std::map<std::string, std::vector<std::string>>& output_images,
                         const std::map<std::string, std::string>& input_images,
                         const std::string& output_folder_name) {
        for (const auto& output_pair : output_images) {
            const std::string& prefix = output_pair.first;
            const std::vector<std::string>& output_paths = output_pair.second;
            
            auto input_it = input_images.find(prefix);
            if (input_it != input_images.end()) {
                // Create pairs for all output images with this prefix
                for (const std::string& output_path : output_paths) {
                    ImagePair pair;
                    pair.output_path = output_path;
                    pair.input_path = input_it->second;
                    pair.prefix = prefix;
                    pair.output_folder_name = output_folder_name;
                    image_pairs.push_back(pair);
                }
            }
        }
    }
    
    void findOutputDirectories(const std::string& base_dir, std::vector<std::string>& output_dirs) {
        if (!fs::exists(base_dir) || !fs::is_directory(fs::status(base_dir))) {
            std::cerr << "Base directory does not exist: " << base_dir << std::endl;
            return;
        }
        
        for (const auto& entry : fs::directory_iterator(base_dir)) {
            if (fs::is_directory(entry.status())) {
                std::string folder_name = entry.path().filename().string();
                // Check if folder name starts with "output"
                if (folder_name.substr(0, 6) == "output") {
                    output_dirs.push_back(entry.path().string());
                    std::cout << "Found output directory: " << folder_name << std::endl;
                }
            }
        }
        
        // Sort directories for consistent processing order
        std::sort(output_dirs.begin(), output_dirs.end());
    }
    
    int matchImages(const std::string& image1_path, const std::string& image2_path, double &average_distance) {
        // Load images
        cv::Mat img1 = cv::imread(image1_path, cv::IMREAD_GRAYSCALE);
        cv::Mat img2 = cv::imread(image2_path, cv::IMREAD_GRAYSCALE);
        
        if (img1.empty() || img2.empty()) {
            std::cerr << "Error: Could not load images: " << image1_path << " or " << image2_path << std::endl;
            return 0;
        }

        static std::array<cv::cuda::GpuMat, 2> inImgGPU_, keyGPU_;
        inImgGPU_[0].upload(img1);
        inImgGPU_[1].upload(img2);

        sspt_->SingleRun(inImgGPU_, keyGPU_);

        static std::array<cv::Mat, 2> keyCPUMat_;
        keyGPU_[0].download(keyCPUMat_[0]);
        keyGPU_[1].download(keyCPUMat_[1]);

        if (keyCPUMat_[0].empty() || keyCPUMat_[1].empty())
        {
            std::cerr << "Error: Keypoints for image " << " are empty." << std::endl;
            return 0;
        }
        
        double sumDistance_ = 0.0;
        int validKeyNum_ = 0;
        for(int i = 0; i < keyCPUMat_[0].size().height; ++i)
        {
            cv::Vec2s kp1 = keyCPUMat_[0].at<cv::Vec2s>(i);
            cv::Vec2s kp2 = keyCPUMat_[1].at<cv::Vec2s>(i);

            if(kp1[0] < 0 || kp1[1] < 0 || kp2[0] < 0 || kp2[1] < 0)
            {
                continue; // Skip invalid keypoints
            }

            double distance = cv::norm(kp1 - kp2);
            sumDistance_ += distance;
            validKeyNum_++;
        }

        if(validKeyNum_ == 0)
        {
          average_distance = 0.0;
        }
        else
        {
          average_distance = sumDistance_ / (double)validKeyNum_;
        }

        return validKeyNum_;
    }
};

int main(int argc, char* argv[]) {
    ros::init(argc, argv, "adaptiveTrans_distance_test");
    std::string output_base_dir = "/home/nir-docker/shared_storage/quality_evaluation_data/adaptive";
    std::string input_dir = "/home/nir-docker/shared_storage/quality_evaluation_data/input";
    std::string csv_output = "/home/nir-docker/shared_storage/quality_evaluation_data/adaptive/feature_matching_results.csv";
    cv::Size inSize_;

    //! rosparam取得
    ros::NodeHandle pnh_("~");
    pnh_.param<std::string>("input_folder_path", input_dir, "/home/nir-docker/shared_storage/quality_evaluation_data/input");
    pnh_.param<std::string>("output_base_path", output_base_dir, "/home/nir-docker/shared_storage/quality_evaluation_data/adaptive");
    pnh_.param<std::string>("output_name", csv_output, "/home/nir-docker/shared_storage/quality_evaluation_data/adaptive/feature_matching_results.csv");
    pnh_.param<int>("input_image_width", inSize_.width, 506);
    pnh_.param<int>("input_image_height", inSize_.height, 506);
    
    // Parse command line arguments if provided
    if (argc >= 2) csv_output = argv[1];
    if (argc >= 3) output_base_dir = argv[2];
    if (argc >= 4) input_dir = argv[3];
    
    std::cout << "Feature Matching Program" << std::endl;
    std::cout << "Output base directory: " << output_base_dir << std::endl;
    std::cout << "Input directory: " << input_dir << std::endl;
    std::cout << "CSV output file: " << csv_output << std::endl;
    std::cout << "------------------------" << std::endl;
    
    try {
        FeatureMatcher matcher(csv_output, inSize_);
        
        std::cout << "Scanning directories..." << std::endl;
        matcher.scanDirectories(output_base_dir, input_dir);
        
        std::cout << "Starting feature matching..." << std::endl;
        matcher.performMatching();
        
        std::cout << "Feature matching completed successfully!" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}