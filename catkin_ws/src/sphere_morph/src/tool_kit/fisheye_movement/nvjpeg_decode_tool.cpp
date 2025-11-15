#include "sphere_morph/fisheye_movement/nvjpeg_decode_tool.hpp"

constexpr int NvJpegDecodeTool::MAX_BATCH_SIZE;

// 固定サイズ用コンストラクタ
NvJpegDecodeTool::NvJpegDecodeTool(const cv::Size decodeSize_) : m_decodeSize(decodeSize_), m_poolIndex(0)
{
  Initialize();
  InitializeBatchStates();

  if(m_decodeSize.width > 0 && m_decodeSize.height > 0)
  {
    // 固定サイズの場合、GpuMatとnvjpegImageを事前設定
    m_preAllocatedMat.create(m_decodeSize.height, m_decodeSize.width, CV_8UC3);

    m_nvjpegImg.channel[0] = m_preAllocatedMat.ptr<unsigned char>();
    m_nvjpegImg.pitch[0] = m_preAllocatedMat.step;
    m_nvjpegImg.channel[1] = nullptr;
    m_nvjpegImg.channel[2] = nullptr;
    m_nvjpegImg.channel[3] = nullptr;

    std::cout << "Decode Size = " << m_decodeSize.width << "x" << m_decodeSize.height << std::endl;
  }
  
  // メモリプール初期化（可変サイズ用）
  m_memoryPool.resize(4); // 4個のプールサイズ

  m_tpt = std::make_unique<ThreadPoolTool>(MAX_BATCH_SIZE); // スレッドプールの初期化
}

void NvJpegDecodeTool::Initialize() 
{
  nvjpegStatus_t status_;
  cudaError_t cudaStatus_;

  status_ = nvjpegCreateSimple(&m_nvjpegHandle);
  if (status_ != NVJPEG_STATUS_SUCCESS)
  {
    throw std::runtime_error("nvjpegCreateSimple failed");
  }

  status_ = nvjpegJpegStateCreate(m_nvjpegHandle, &m_jpegState);
  if (status_ != NVJPEG_STATUS_SUCCESS)
  {
    throw std::runtime_error("nvjpegJpegStateCreate failed");
  }

  status_ = nvjpegBufferPinnedCreate(m_nvjpegHandle, nullptr, &m_pinnedBuffer);
  if (status_ != NVJPEG_STATUS_SUCCESS)
  {
    throw std::runtime_error("nvjpegBufferPinnedCreate failed");
  }

  status_ = nvjpegBufferDeviceCreate(m_nvjpegHandle, nullptr, &m_deviceBuffer);
  if (status_ != NVJPEG_STATUS_SUCCESS)
  {
    throw std::runtime_error("nvjpegBufferDeviceCreate failed");
  }

  status_ = nvjpegJpegStreamCreate(m_nvjpegHandle, &m_jpegStream);
  if (status_ != NVJPEG_STATUS_SUCCESS)
  {
    throw std::runtime_error("nvjpegJpegStreamCreate failed");
  }

  status_ = nvjpegDecodeParamsCreate(m_nvjpegHandle, &m_decodeParams);
  if (status_ != NVJPEG_STATUS_SUCCESS)
  {
    throw std::runtime_error("nvjpegDecodeParamsCreate failed");
  }

  status_ = nvjpegDecodeParamsSetOutputFormat(m_decodeParams, NVJPEG_OUTPUT_BGRI);
  if (status_ != NVJPEG_STATUS_SUCCESS)
  {
    throw std::runtime_error("nvjpegDecodeParamsSetOutputFormat failed");
  }
  
  // バックエンド最適化（GPUハードウェアデコーダを優先）
  status_ = nvjpegDecodeParamsSetAllowCMYK(m_decodeParams, 0);
  if (status_ != NVJPEG_STATUS_SUCCESS)
  {
    throw std::runtime_error("nvjpegDecodeParamsSetAllowCMYK failed");
  }

  cudaStatus_ = cudaStreamCreate(&m_cudaStream);
  if (cudaStatus_ != cudaSuccess)
  {
    throw std::runtime_error("cudaStreamCreate failed");
  }

  for(int a = 0; a < MAX_BATCH_SIZE; ++a) 
  {
    cudaStatus_ = cudaStreamCreate(&m_batchStreams[a]);
    if (cudaStatus_ != cudaSuccess) 
    {
      throw std::runtime_error("cudaStreamCreate for batch failed");
    }
  }
}

void NvJpegDecodeTool::Decode(const sensor_msgs::CompressedImage::ConstPtr &compressedMsg_, cv::cuda::GpuMat &gpuMat_) 
{
  if (m_decodeSize.width > 0 && m_decodeSize.height > 0)
  {
    // 固定サイズ用の高速パス
    DecodeFast(compressedMsg_, gpuMat_, true);
  } 
  else 
  {
    // 可変サイズ用の通常パス  
    DecodeVariable(compressedMsg_, gpuMat_, true);
  }
};

void NvJpegDecodeTool::DecodeAsync(const sensor_msgs::CompressedImage::ConstPtr &compressedMsg_, cv::cuda::GpuMat &gpuMat_)
{
  if (m_decodeSize.width > 0 && m_decodeSize.height > 0)
  {
    DecodeFast(compressedMsg_, gpuMat_, false);
  } 
  else 
  {
    DecodeVariable(compressedMsg_, gpuMat_, false);
  }
}

void NvJpegDecodeTool::Synchronize()
{
  cudaStreamSynchronize(m_cudaStream);
}

void NvJpegDecodeTool::DecodeFast(const sensor_msgs::CompressedImage::ConstPtr &compressedMsg_, cv::cuda::GpuMat &gpuMat_, bool sync)
{
  nvjpegStatus_t status_;
  
  // 事前割り当て済みのGpuMatを使用
  gpuMat_ = m_preAllocatedMat;
  
  // GPU上で直接デコード（画像サイズ取得をスキップ）
  status_ = nvjpegDecode(m_nvjpegHandle, m_jpegState, compressedMsg_->data.data(), compressedMsg_->data.size(), NVJPEG_OUTPUT_BGRI, &m_nvjpegImg, m_cudaStream);
  
  if (status_ != NVJPEG_STATUS_SUCCESS)
  {
    throw std::runtime_error("nvjpegDecode failed");
  }

  // 同期（必要な場合のみ）
  if (sync)
  {
    cudaStreamSynchronize(m_cudaStream);
  }
}
    
void NvJpegDecodeTool::DecodeVariable(const sensor_msgs::CompressedImage::ConstPtr &compressedMsg_, cv::cuda::GpuMat &gpuMat_, bool sync)
{
  nvjpegStatus_t status_;

  // JPEGストリームをパース
  status_ = nvjpegJpegStreamParse(m_nvjpegHandle, compressedMsg_->data.data(), compressedMsg_->data.size(), 0, 0, m_jpegStream);
  if (status_ != NVJPEG_STATUS_SUCCESS)
  {
    throw std::runtime_error("nvjpegJpegStreamParse failed");
  }

  // 画像情報を取得
  nvjpegImage_t nvjpegImageVar_;
  int width_, height_, ncomp_;
  nvjpegChromaSubsampling_t subsampling;

  status_ = nvjpegGetImageInfo(m_nvjpegHandle, compressedMsg_->data.data(), compressedMsg_->data.size(), &ncomp_, &subsampling, &width_, &height_);
  if (status_ != NVJPEG_STATUS_SUCCESS)
  {
    throw std::runtime_error("nvjpegGetImageInfo failed");
  }

  // メモリプールからGpuMatを取得
  gpuMat_ = GetPooledMat(width_, height_);

  // nvjpegImageを設定 (interleaved format)
  nvjpegImageVar_.channel[0] = gpuMat_.ptr<unsigned char>();
  nvjpegImageVar_.pitch[0] = gpuMat_.step;
  nvjpegImageVar_.channel[1] = nullptr;
  nvjpegImageVar_.channel[2] = nullptr;
  nvjpegImageVar_.channel[3] = nullptr;

  // GPU上で直接デコード
  status_ = nvjpegDecode(m_nvjpegHandle, m_jpegState, compressedMsg_->data.data(), compressedMsg_->data.size(), NVJPEG_OUTPUT_BGRI, &nvjpegImageVar_, m_cudaStream);
  if (status_ != NVJPEG_STATUS_SUCCESS) 
  {
    throw std::runtime_error("nvjpegDecode failed");
  }

  // 同期（必要な場合のみ）
  if (sync)
  {
    cudaStreamSynchronize(m_cudaStream);
  }
}

void NvJpegDecodeTool::InitializeBatchStates()
{
  m_batchStates.resize(MAX_BATCH_SIZE);
  m_batchImages.resize(MAX_BATCH_SIZE);
  
  for (int i = 0; i < MAX_BATCH_SIZE; ++i)
  {
    nvjpegJpegStateCreate(m_nvjpegHandle, &m_batchStates[i]);
  }
}

cv::cuda::GpuMat& NvJpegDecodeTool::GetPooledMat(int width, int height)
{
  // シンプルなラウンドロビンプール
  cv::cuda::GpuMat& mat = m_memoryPool[m_poolIndex];
  m_poolIndex = (m_poolIndex + 1) % m_memoryPool.size();
  
  // サイズが異なる場合のみ再作成
  if (mat.rows != height || mat.cols != width || mat.type() != CV_8UC3) {
    mat.create(height, width, CV_8UC3);
  }
  
  return mat;
}

void NvJpegDecodeTool::DecodeBatch(const std::vector<sensor_msgs::CompressedImage::ConstPtr> &compressedMsgs_, 
                                  std::vector<cv::cuda::GpuMat> &gpuMats_)
{
  if (compressedMsgs_.size() > MAX_BATCH_SIZE)
  {
    throw std::runtime_error("Batch size exceeds maximum");
  }
  
  if(gpuMats_.size() != compressedMsgs_.size())
  {
    // サイズが異なる場合はリサイズ
    gpuMats_.resize(compressedMsgs_.size());
  }
  
  // 固定サイズの場合のみバッチ処理対応
  if (m_decodeSize.width > 0 && m_decodeSize.height > 0)
  {
    for (size_t i = 0; i < compressedMsgs_.size(); ++i)
    {
      m_threads[i] = m_tpt->enqueue([this, i, &compressedMsgs_, &gpuMats_]() 
      {
        if(gpuMats_[i].size() != m_decodeSize || gpuMats_[i].type() != CV_8UC3)
        {
          // サイズが異なる場合は事前割り当て済みのGpuMatを使用
          gpuMats_[i].create(m_decodeSize, CV_8UC3);
        }
        
        nvjpegImage_t batchImg;
        batchImg.channel[0] = gpuMats_[i].ptr<unsigned char>();
        batchImg.pitch[0] = gpuMats_[i].step;
        batchImg.channel[1] = nullptr;
        batchImg.channel[2] = nullptr;
        batchImg.channel[3] = nullptr;
        
        nvjpegDecode(m_nvjpegHandle, m_batchStates[i], 
                    compressedMsgs_[i]->data.data(), compressedMsgs_[i]->data.size(), 
                    NVJPEG_OUTPUT_BGRI, &batchImg, m_batchStreams[i]);
        
        cudaStreamSynchronize(m_batchStreams[i]);
      });
    }
    
    // 全スレッドの完了を待機
    for (size_t i = 0; i < compressedMsgs_.size(); ++i)
    {
      m_threads[i].wait();
    }
  } 
  else 
  {
    // 可変サイズの場合は順次処理
    for (size_t i = 0; i < compressedMsgs_.size(); ++i)
    {
      DecodeVariable(compressedMsgs_[i], gpuMats_[i], false);
    }
    cudaStreamSynchronize(m_cudaStream);
  }
}

NvJpegDecodeTool::~NvJpegDecodeTool()
{
  // バッチステートをクリーンアップ
  for (auto& state : m_batchStates)
  {
    nvjpegJpegStateDestroy(state);
  }
  
  cudaStreamDestroy(m_cudaStream);
  nvjpegDecodeParamsDestroy(m_decodeParams);
  nvjpegJpegStreamDestroy(m_jpegStream);
  nvjpegBufferDeviceDestroy(m_deviceBuffer);
  nvjpegBufferPinnedDestroy(m_pinnedBuffer);
  nvjpegJpegStateDestroy(m_jpegState);
  nvjpegDestroy(m_nvjpegHandle);
}