#pragma once

#include <ros/ros.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include <sensor_msgs/CompressedImage.h>
#include <nvjpeg.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

class NvJpegEncodeTool
{
	public:
    // コンストラクタ（品質設定：0-100、デフォルト85、固定サイズ指定可能）
    NvJpegEncodeTool(const cv::Size& fixedSize_ = cv::Size(-1, -1), const int quality_ = 85);
    ~NvJpegEncodeTool();

    // 同期版エンコード
    void Encode(const cv::cuda::GpuMat& gpuMat_, sensor_msgs::CompressedImage::Ptr& compressedMsg_);
    
    // 非同期版エンコード（高速）
    void EncodeAsync(const cv::cuda::GpuMat& gpuMat_, sensor_msgs::CompressedImage::Ptr& compressedMsg_);
    
    // 複数画像のバッチエンコード
    void EncodeBatch(const std::vector<cv::cuda::GpuMat>& gpuMats_, std::vector<sensor_msgs::CompressedImage::Ptr>& compressedMsgs_);
    
    // 品質設定変更
    void SetQuality(const int quality);
    
    // ストリーム同期（非同期版使用時に必要に応じて呼び出し）
    void Synchronize();

	private:
    void Initialize();
    void EncodeInternal(const cv::cuda::GpuMat& gpuMat_, sensor_msgs::CompressedImage::Ptr& compressedMsg_, bool sync = true);
    
    // 固定サイズ用高速エンコード
    void EncodeFixedSize(const cv::cuda::GpuMat& gpuMat_, sensor_msgs::CompressedImage::Ptr& compressedMsg_, bool sync = true);
    void EncodeBatchFixedSize(const std::vector<cv::cuda::GpuMat>& gpuMats_, std::vector<sensor_msgs::CompressedImage::Ptr>& compressedMsgs_);
    
    // バッチ処理用ヘルパー
    void InitializeBatchEncoders();
    void InitializeFixedSizeBuffers();
    
    // メモリ管理
    void ResizeHostBuffer(size_t requiredSize);

    nvjpegHandle_t m_nvjpegHandle;
    nvjpegEncoderState_t m_encoderState;
    nvjpegEncoderParams_t m_encoderParams;
    cudaStream_t m_cudaStream;
    
    // エンコード品質と固定サイズ
    int m_quality;
    cv::Size m_fixedSize;
    bool m_isFixedSize;
    
    // バッチ処理用
    std::vector<nvjpegEncoderState_t> m_batchEncoders;
    static constexpr int MAX_BATCH_SIZE = 8;

    
    // ホストメモリバッファ（エンコード結果受け取り用）
    std::vector<unsigned char> m_hostBuffer;
    size_t m_hostBufferSize;
    
    // 固定サイズ用最適化バッファ
    size_t m_fixedEncodedSize;
    std::vector<std::vector<unsigned char>> m_fixedBatchBuffers;
};