#include "nir_shared_lib/tool/thread_pool_tool.hpp"

ThreadPoolTool::ThreadPoolTool(size_t threadNum_)
{
  m_stopFlag.store(false);
  for(size_t i = 0; i < threadNum_; ++i)
  {
    m_workers.emplace_back([this]
    {
      for(;;)
      {
        std::function<void()> task;
        {
          std::unique_lock<std::mutex> lock(this->m_queueMutex);
          this->m_condition.wait(lock, [this]() { return this->m_stopFlag.load() || !this->m_tasks.empty(); });
          if(this->m_stopFlag.load() && this->m_tasks.empty()) 
          {
            return;
          }
          
          task = std::move(this->m_tasks.front());
          this->m_tasks.pop();
        }
        task();
      }
    });
  }
}

ThreadPoolTool::~ThreadPoolTool()
{
  {
    std::unique_lock<std::mutex> lock(m_queueMutex);
    m_stopFlag.store(true);
  }
  m_condition.notify_all();
  for(std::thread &worker: m_workers) worker.join();
}