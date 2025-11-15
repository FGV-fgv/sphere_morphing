#ifndef   THREAD_POOL_TOOL_HPP
#define   THREAD_POOL_TOOL_HPP

#include <future>
#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <functional>

// ...existing code...

// クラスのprivateメンバーとして追加
class ThreadPoolTool
{
  public:
    ThreadPoolTool(size_t threadNum_ = 2);
    ~ThreadPoolTool();

    template<class F>
    auto enqueue(F&& f) -> std::future<typename std::result_of<F()>::type>
    {
      using return_type = typename std::result_of<F()>::type;
      auto task_ = std::make_shared<std::packaged_task<return_type()>>(std::forward<F>(f));
      std::future<return_type> res_ = task_->get_future();
      {
        std::unique_lock<std::mutex> lock(m_queueMutex);
        if(m_stopFlag) throw std::runtime_error("enqueue on stopped ThreadPool");
        m_tasks.emplace([task_](){ (*task_)(); });
      }
      m_condition.notify_one();
      
      return res_;
    }
  
  private:
    std::vector<std::thread> m_workers;
    std::queue<std::function<void()>> m_tasks;
    std::mutex m_queueMutex;
    std::condition_variable m_condition;
    std::atomic<bool> m_stopFlag;
};

#endif // THREAD_POOL_TOOL_HPP