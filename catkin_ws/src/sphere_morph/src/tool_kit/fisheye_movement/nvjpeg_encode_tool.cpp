#include "sphere_morph/fisheye_movement/nvjpeg_encode_tool.hpp"

NvJpegEncodeTool::NvJpegEncodeTool(const cv::Size& fixedSize_, const int quality_) 
																	: m_quality(quality_), m_fixedSize(fixedSize_), m_hostBufferSize(1024 * 1024), // 1MB初期サイズ
																		m_isFixedSize(fixedSize_.width > 0 && fixedSize_.height > 0), m_fixedEncodedSize(0)
{
	Initialize();
	InitializeBatchEncoders();

	if (m_isFixedSize)
	{
		std::cout << "Encode Size = " << m_fixedSize.width << "x" << m_fixedSize.height << std::endl;
		InitializeFixedSizeBuffers();
	}
	else
	{
		// ホストバッファ初期化（可変サイズ用）
		m_hostBuffer.resize(m_hostBufferSize);
	}
}

void NvJpegEncodeTool::Initialize()
{
	nvjpegStatus_t status_;
	cudaError_t cudaStatus_;

	// nvJPEGハンドル作成
	status_ = nvjpegCreateSimple(&m_nvjpegHandle);
	if (status_ != NVJPEG_STATUS_SUCCESS)
	{
		throw std::runtime_error("nvjpegCreateSimple failed");
	}

	// CUDAストリーム作成（エンコーダー作成前に必要）
	cudaStatus_ = cudaStreamCreate(&m_cudaStream);
	if (cudaStatus_ != cudaSuccess)
	{
		throw std::runtime_error("cudaStreamCreate failed");
	}

	// エンコーダーステート作成
	status_ = nvjpegEncoderStateCreate(m_nvjpegHandle, &m_encoderState, m_cudaStream);
	if (status_ != NVJPEG_STATUS_SUCCESS)
	{
		throw std::runtime_error("nvjpegEncoderStateCreate failed");
	}

	// エンコーダーパラメータ作成
	status_ = nvjpegEncoderParamsCreate(m_nvjpegHandle, &m_encoderParams, m_cudaStream);
	if (status_ != NVJPEG_STATUS_SUCCESS)
	{
		throw std::runtime_error("nvjpegEncoderParamsCreate failed");
	}

	// 品質設定
	SetQuality(m_quality);

	// 入力フォーマット設定（BGRインターリーブ）
	status_ = nvjpegEncoderParamsSetSamplingFactors(m_encoderParams, NVJPEG_CSS_444, m_cudaStream);
	if (status_ != NVJPEG_STATUS_SUCCESS)
	{
		throw std::runtime_error("nvjpegEncoderParamsSetSamplingFactors failed");
	}
	if (cudaStatus_ != cudaSuccess)
	{
		throw std::runtime_error("cudaStreamCreate failed");
	}
}

void NvJpegEncodeTool::InitializeBatchEncoders()
{
	m_batchEncoders.resize(MAX_BATCH_SIZE);

	for (int i = 0; i < MAX_BATCH_SIZE; ++i)
	{
		nvjpegStatus_t status_ = nvjpegEncoderStateCreate(m_nvjpegHandle, &m_batchEncoders[i], m_cudaStream);
		if (status_ != NVJPEG_STATUS_SUCCESS)
		{
			throw std::runtime_error("nvjpegEncoderStateCreate failed for batch encoder");
		}
	}
}

void NvJpegEncodeTool::SetQuality(const int quality)
{
	if (quality < 0 || quality > 100)
	{
		throw std::invalid_argument("Quality must be between 0 and 100");
	}

	m_quality = quality;

	nvjpegStatus_t status_ = nvjpegEncoderParamsSetQuality(m_encoderParams, quality, m_cudaStream);
	if (status_ != NVJPEG_STATUS_SUCCESS)
	{
		throw std::runtime_error("nvjpegEncoderParamsSetQuality failed");
	}
}

void NvJpegEncodeTool::Encode(const cv::cuda::GpuMat& gpuMat_, sensor_msgs::CompressedImage::Ptr& compressedMsg_)
{
	if (m_isFixedSize)
	{
		EncodeFixedSize(gpuMat_, compressedMsg_, true);
	}
	else
	{
		EncodeInternal(gpuMat_, compressedMsg_, true);
	}
}

void NvJpegEncodeTool::EncodeAsync(const cv::cuda::GpuMat& gpuMat_, sensor_msgs::CompressedImage::Ptr& compressedMsg_)
{
	if (m_isFixedSize)
	{
		EncodeFixedSize(gpuMat_, compressedMsg_, false);
	}
	else
	{
		EncodeInternal(gpuMat_, compressedMsg_, false);
	}
}

void NvJpegEncodeTool::Synchronize()
{
	cudaStreamSynchronize(m_cudaStream);
}

void NvJpegEncodeTool::EncodeInternal(const cv::cuda::GpuMat& gpuMat_, sensor_msgs::CompressedImage::Ptr& compressedMsg_, bool sync)
{
	nvjpegStatus_t status_;

	// 入力検証
	if (gpuMat_.empty() || gpuMat_.type() != CV_8UC3)
	{
		throw std::invalid_argument("Input GpuMat must be non-empty and CV_8UC3 format");
	}

	// CompressedImageメッセージ初期化
	if (!compressedMsg_)
	{
		compressedMsg_ = boost::make_shared<sensor_msgs::CompressedImage>();
	}
	compressedMsg_->format = "jpeg";

	// nvjpegImage構造体設定（BGRインターリーブ形式）
	nvjpegImage_t inputImg_;
	inputImg_.channel[0] = const_cast<unsigned char*>(gpuMat_.ptr<unsigned char>());
	inputImg_.pitch[0] = gpuMat_.step;
	inputImg_.channel[1] = nullptr;  // インターリーブ形式では不使用
	inputImg_.channel[2] = nullptr;
	inputImg_.channel[3] = nullptr;

	// エンコードサイズ取得
	size_t encodedSize_ = 0;
	status_ = nvjpegEncodeGetBufferSize(m_nvjpegHandle, m_encoderParams, gpuMat_.cols, gpuMat_.rows, &encodedSize_);
	if (status_ != NVJPEG_STATUS_SUCCESS)
	{
		throw std::runtime_error("nvjpegEncodeGetBufferSize failed");
	}

	// バッファサイズ確保
	if (encodedSize_ > m_hostBufferSize)
	{
		ResizeHostBuffer(encodedSize_);
	}

	// GPU上でJPEGエンコード実行
	status_ = nvjpegEncodeImage(m_nvjpegHandle, m_encoderState, m_encoderParams,
															&inputImg_, NVJPEG_INPUT_BGRI, gpuMat_.cols, gpuMat_.rows, m_cudaStream);
	if (status_ != NVJPEG_STATUS_SUCCESS)
	{
		throw std::runtime_error("nvjpegEncodeImage failed");
	}

	// エンコード結果をホストメモリに取得
	size_t actualSize_ = 0;
	status_ = nvjpegEncodeRetrieveBitstream(m_nvjpegHandle, m_encoderState, 
																					m_hostBuffer.data(), &actualSize_, m_cudaStream);
	if (status_ != NVJPEG_STATUS_SUCCESS)
	{
		throw std::runtime_error("nvjpegEncodeRetrieveBitstream failed");
	}

	// 同期（必要な場合のみ）
	if (sync)
	{
		cudaStreamSynchronize(m_cudaStream);
	}

	// ROSメッセージにデータコピー
	compressedMsg_->data.resize(actualSize_);
	std::memcpy(compressedMsg_->data.data(), m_hostBuffer.data(), actualSize_);

	// タイムスタンプ設定
	compressedMsg_->header.stamp = ros::Time::now();
}

void NvJpegEncodeTool::InitializeFixedSizeBuffers()
{
	// 固定サイズのエンコードバッファサイズを事前計算
	nvjpegStatus_t status_ = nvjpegEncodeGetBufferSize(m_nvjpegHandle, m_encoderParams, 
																										m_fixedSize.width, m_fixedSize.height, &m_fixedEncodedSize);

	if (status_ != NVJPEG_STATUS_SUCCESS)
	{
		throw std::runtime_error("nvjpegEncodeGetBufferSize failed for fixed size");
	}

	// 単一エンコード用バッファ
	m_hostBuffer.resize(m_fixedEncodedSize);
	m_hostBufferSize = m_fixedEncodedSize;

	// バッチ処理用の事前割り当てバッファ
	m_fixedBatchBuffers.resize(MAX_BATCH_SIZE);
	for (int i = 0; i < MAX_BATCH_SIZE; ++i)
	{
		m_fixedBatchBuffers[i].resize(m_fixedEncodedSize);
	}
}

void NvJpegEncodeTool::EncodeFixedSize(const cv::cuda::GpuMat& gpuMat_, sensor_msgs::CompressedImage::Ptr& compressedMsg_, bool sync)
{
	// 入力サイズ検証（固定サイズと一致するか）
	if (gpuMat_.cols != m_fixedSize.width || gpuMat_.rows != m_fixedSize.height || gpuMat_.type() != CV_8UC3)
	{
		throw std::invalid_argument("Input GpuMat size/type does not match fixed size configuration");
	}

	// CompressedImageメッセージ初期化
	if (!compressedMsg_)
	{
		compressedMsg_ = boost::make_shared<sensor_msgs::CompressedImage>();
	}
	compressedMsg_->format = "jpeg";

	// nvjpegImage構造体設定（サイズ検証済みのため高速パス）
	nvjpegImage_t inputImg_;
	inputImg_.channel[0] = const_cast<unsigned char*>(gpuMat_.ptr<unsigned char>());
	inputImg_.pitch[0] = gpuMat_.step;
	inputImg_.channel[1] = nullptr;
	inputImg_.channel[2] = nullptr;
	inputImg_.channel[3] = nullptr;

	// GPU上でJPEGエンコード実行（サイズ計算スキップ）
	nvjpegStatus_t status_ = nvjpegEncodeImage(m_nvjpegHandle, m_encoderState, m_encoderParams,
																						&inputImg_, NVJPEG_INPUT_BGRI, 
																						m_fixedSize.width, m_fixedSize.height, m_cudaStream);

	if (status_ != NVJPEG_STATUS_SUCCESS)
	{
		throw std::runtime_error("nvjpegEncodeImage failed in fixed size encoding");
	}

	// エンコード結果を事前割り当て済みバッファに取得
	size_t actualSize_ = m_fixedEncodedSize;
	status_ = nvjpegEncodeRetrieveBitstream(m_nvjpegHandle, m_encoderState, 
																					m_hostBuffer.data(), &actualSize_, m_cudaStream);

	if (status_ != NVJPEG_STATUS_SUCCESS)
	{
		throw std::runtime_error("nvjpegEncodeRetrieveBitstream failed in fixed size encoding");
	}

	// 同期（必要な場合のみ）
	if (sync)
	{
		cudaStreamSynchronize(m_cudaStream);
	}

	// ROSメッセージにデータコピー
	compressedMsg_->data.resize(actualSize_);
	std::memcpy(compressedMsg_->data.data(), m_hostBuffer.data(), actualSize_);
	compressedMsg_->header.stamp = ros::Time::now();
}

void NvJpegEncodeTool::EncodeBatchFixedSize(const std::vector<cv::cuda::GpuMat>& gpuMats_, std::vector<sensor_msgs::CompressedImage::Ptr>& compressedMsgs_)
{
	if (gpuMats_.size() > MAX_BATCH_SIZE)
	{
		throw std::runtime_error("Batch size exceeds maximum");
	}

	if (compressedMsgs_.size() != gpuMats_.size())
	{
		compressedMsgs_.resize(gpuMats_.size());
	}

	// 入力検証とエンコード準備（サイズ計算不要）
	for (size_t i = 0; i < gpuMats_.size(); ++i)
	{
		const cv::cuda::GpuMat& gpuMatTmp_ = gpuMats_[i];

		// 固定サイズ検証
		if (gpuMatTmp_.cols != m_fixedSize.width || gpuMatTmp_.rows != m_fixedSize.height || gpuMatTmp_.type() != CV_8UC3)
		{
			throw std::invalid_argument("All input GpuMats must match fixed size configuration");
		}

		if (!compressedMsgs_[i])
		{
			compressedMsgs_[i] = boost::make_shared<sensor_msgs::CompressedImage>();
		}
		compressedMsgs_[i]->format = "jpeg";

		// nvjpegImage構造体設定
		nvjpegImage_t inputImg_;
		inputImg_.channel[0] = const_cast<unsigned char*>(gpuMatTmp_.ptr<unsigned char>());
		inputImg_.pitch[0] = gpuMatTmp_.step;
		inputImg_.channel[1] = nullptr;
		inputImg_.channel[2] = nullptr;
		inputImg_.channel[3] = nullptr;

		// バッチエンコード実行（固定サイズのため高速）
		nvjpegStatus_t status_ = nvjpegEncodeImage(m_nvjpegHandle, m_batchEncoders[i], m_encoderParams, 
																							&inputImg_, NVJPEG_INPUT_BGRI, m_fixedSize.width, m_fixedSize.height, m_cudaStream);

		if (status_ != NVJPEG_STATUS_SUCCESS)
		{
			throw std::runtime_error("nvjpegEncodeImage failed in fixed size batch processing");
		}
	}

	// 全エンコード完了を待機
	cudaStreamSynchronize(m_cudaStream);

	// 各エンコード結果を事前割り当て済みバッファに取得
	for (size_t i = 0; i < gpuMats_.size(); ++i)
	{
		size_t actualSize_ = m_fixedEncodedSize;
		nvjpegStatus_t status_ = nvjpegEncodeRetrieveBitstream(m_nvjpegHandle, m_batchEncoders[i], m_fixedBatchBuffers[i].data(), &actualSize_, 0);

		if (status_ != NVJPEG_STATUS_SUCCESS)
		{
			throw std::runtime_error("nvjpegEncodeRetrieveBitstream failed in fixed size batch processing");
		}

		// ROSメッセージにデータコピー
		compressedMsgs_[i]->data.resize(actualSize_);
		std::memcpy(compressedMsgs_[i]->data.data(), m_fixedBatchBuffers[i].data(), actualSize_);
		compressedMsgs_[i]->header.stamp = ros::Time::now();
	}
}

void NvJpegEncodeTool::EncodeBatch(const std::vector<cv::cuda::GpuMat>& gpuMats_, std::vector<sensor_msgs::CompressedImage::Ptr>& compressedMsgs_)
{
	if (m_isFixedSize)
	{
		EncodeBatchFixedSize(gpuMats_, compressedMsgs_);
	}
	else
	{
		// 元の可変サイズ用バッチ処理
		if (gpuMats_.size() > MAX_BATCH_SIZE)
		{
			throw std::runtime_error("Batch size exceeds maximum");
		}

		if (compressedMsgs_.size() != gpuMats_.size())
		{
			compressedMsgs_.resize(gpuMats_.size());
		}

		// 各画像用の個別バッファを準備
		std::vector<std::vector<unsigned char>> batchBuffers_(gpuMats_.size());
		std::vector<size_t> batchBufferSizes_(gpuMats_.size());

		// バッファサイズ計算と事前確保
		for (size_t i = 0; i < gpuMats_.size(); ++i)
		{
			const cv::cuda::GpuMat& gpuMatTmp_ = gpuMats_[i];

			// 入力検証
			if (gpuMatTmp_.empty() || gpuMatTmp_.type() != CV_8UC3)
			{
				throw std::invalid_argument("All input GpuMats must be non-empty and CV_8UC3 format");
			}

			// エンコードサイズ見積もり
			size_t estimatedSize_ = 0;
			nvjpegStatus_t status_ = nvjpegEncodeGetBufferSize(m_nvjpegHandle, m_encoderParams, gpuMatTmp_.cols, gpuMatTmp_.rows, &estimatedSize_);

			if (status_ != NVJPEG_STATUS_SUCCESS)
			{
				throw std::runtime_error("nvjpegEncodeGetBufferSize failed in batch processing");
			}

			batchBufferSizes_[i] = estimatedSize_;
			batchBuffers_[i].resize(estimatedSize_);
		}

		// バッチ処理：各画像を並列エンコード
		for (size_t i = 0; i < gpuMats_.size(); ++i)
		{
			if (!compressedMsgs_[i])
			{
				compressedMsgs_[i] = boost::make_shared<sensor_msgs::CompressedImage>();
			}
			compressedMsgs_[i]->format = "jpeg";

			const cv::cuda::GpuMat& gpuMatTmp_ = gpuMats_[i];

			// nvjpegImage構造体設定
			nvjpegImage_t inputImage;
			inputImage.channel[0] = const_cast<unsigned char*>(gpuMatTmp_.ptr<unsigned char>());
			inputImage.pitch[0] = gpuMatTmp_.step;
			inputImage.channel[1] = nullptr;
			inputImage.channel[2] = nullptr;
			inputImage.channel[3] = nullptr;

			// 個別のエンコーダーステートを使用してエンコード
			nvjpegStatus_t status_ = nvjpegEncodeImage(m_nvjpegHandle, m_batchEncoders[i], m_encoderParams, &inputImage, 
																								NVJPEG_INPUT_BGRI, gpuMatTmp_.cols, gpuMatTmp_.rows, m_cudaStream);

			if (status_ != NVJPEG_STATUS_SUCCESS)
			{
				throw std::runtime_error("nvjpegEncodeImage failed in batch processing");
			}
		}

		// 全エンコード完了を待機
		cudaStreamSynchronize(m_cudaStream);

		// 各エンコード結果を個別バッファに取得
		for (size_t i = 0; i < gpuMats_.size(); ++i)
		{
			size_t actualSize_ = batchBufferSizes_[i];
			nvjpegStatus_t status_ = nvjpegEncodeRetrieveBitstream(m_nvjpegHandle, m_batchEncoders[i],
			batchBuffers_[i].data(), &actualSize_, 0);

			if (status_ != NVJPEG_STATUS_SUCCESS)
			{
				throw std::runtime_error("nvjpegEncodeRetrieveBitstream failed in batch processing");
			}

			// ROSメッセージにデータコピー
			compressedMsgs_[i]->data.resize(actualSize_);
			std::memcpy(compressedMsgs_[i]->data.data(), batchBuffers_[i].data(), actualSize_);
			compressedMsgs_[i]->header.stamp = ros::Time::now();
		}
	}
}

void NvJpegEncodeTool::ResizeHostBuffer(size_t requiredSize)
{
	// バッファサイズを1.5倍に拡張（余裕を持たせる）
	m_hostBufferSize = static_cast<size_t>(requiredSize * 1.5);
	m_hostBuffer.resize(m_hostBufferSize);
}

NvJpegEncodeTool::~NvJpegEncodeTool()
{
	// バッチエンコーダーをクリーンアップ
	for (auto& encoder : m_batchEncoders)
	{
		nvjpegEncoderStateDestroy(encoder);
	}

	cudaStreamDestroy(m_cudaStream);
	nvjpegEncoderParamsDestroy(m_encoderParams);
	nvjpegEncoderStateDestroy(m_encoderState);
	nvjpegDestroy(m_nvjpegHandle);
}