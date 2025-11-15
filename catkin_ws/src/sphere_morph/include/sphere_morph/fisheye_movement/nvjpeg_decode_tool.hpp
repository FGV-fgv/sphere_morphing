#pragma once

#include <ros/ros.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include <sensor_msgs/CompressedImage.h>
#include <nvjpeg.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>
#include "nir_shared_lib/tool/thread_pool_tool.hpp"

class NvJpegDecodeTool
{
	public:
		// デフォルトは可変サイズ
		NvJpegDecodeTool(const cv::Size decodeSize = cv::Size(-1, -1));
		~NvJpegDecodeTool();

		// 同期版（従来互換）
		void Decode(const sensor_msgs::CompressedImage::ConstPtr &compressedMsg_, cv::cuda::GpuMat& gpuMat_);
		
		// 非同期版（高速）
		void DecodeAsync(const sensor_msgs::CompressedImage::ConstPtr &compressedMsg_, cv::cuda::GpuMat& gpuMat_);
		
		// 複数画像のバッチデコード
		void DecodeBatch(const std::vector<sensor_msgs::CompressedImage::ConstPtr> &compressedMsgs_, 
		                std::vector<cv::cuda::GpuMat>& gpuMats_);
		                
		// ストリーム同期（非同期版使用時に必要に応じて呼び出し）
		void Synchronize();

	private:
		void Initialize();
		void DecodeFast(const sensor_msgs::CompressedImage::ConstPtr &compressedMsg_, cv::cuda::GpuMat& gpuMat_, bool sync = true);
		void DecodeVariable(const sensor_msgs::CompressedImage::ConstPtr &compressedMsg_, cv::cuda::GpuMat& gpuMat_, bool sync = true);

		// バッチ処理用ヘルパー
		void InitializeBatchStates();
		cv::cuda::GpuMat& GetPooledMat(int width, int height);

		nvjpegHandle_t m_nvjpegHandle;
		nvjpegJpegState_t m_jpegState;
		nvjpegBufferPinned_t m_pinnedBuffer;
		nvjpegBufferDevice_t m_deviceBuffer;
		nvjpegJpegStream_t m_jpegStream;
		nvjpegDecodeParams_t m_decodeParams;
		cudaStream_t m_cudaStream;
		
		// 固定サイズ用の最適化
		cv::Size m_decodeSize;
		cv::cuda::GpuMat m_preAllocatedMat;
		nvjpegImage_t m_nvjpegImg;
		
		// バッチ処理用
		std::vector<nvjpegJpegState_t> m_batchStates;
		std::vector<nvjpegImage_t> m_batchImages;
		static constexpr int MAX_BATCH_SIZE = 8;
		std::unique_ptr<ThreadPoolTool> m_tpt;
    std::array<std::future<void>, MAX_BATCH_SIZE> m_threads;
		std::array<cudaStream_t, MAX_BATCH_SIZE> m_batchStreams;
		
		// メモリプール（可変サイズ用）
		std::vector<cv::cuda::GpuMat> m_memoryPool;
		size_t m_poolIndex;
};