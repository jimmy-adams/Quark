// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#ifndef GUARD_ONNX_CUSTOM_OPS_DEFERRED_INIT_POOL
#define GUARD_ONNX_CUSTOM_OPS_DEFERRED_INIT_POOL

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace ryzenai::onnx_utils {

class DeferredInitPool {
 public:
  static DeferredInitPool& instance() {
    static DeferredInitPool pool;
    return pool;
  }

  bool asyncEnabled() const { return async_enabled_; }

  void submit(const std::string& group, std::function<void()> task) {
    if (!async_enabled_) {
      task();
      return;
    }
    std::lock_guard lock(global_mtx_);
    auto& gq = getOrCreateGroup(group);
    {
      std::lock_guard glock(gq->mtx);
      gq->tasks.push_back({std::move(task), group, gq->task_idx++});
    }
    gq->cv.notify_one();
  }

  void launchAll() {}

  void ensureInitComplete() {
    if (!async_enabled_) return;
    std::call_once(join_flag_, [this]() { joinAll(); });
  }

  void joinAll() {
    if (!async_enabled_) return;
    auto t0 = std::chrono::steady_clock::now();
    std::lock_guard lock(global_mtx_);
    for (auto& [name, gq] : groups_) {
      {
        std::lock_guard glock(gq->mtx);
        gq->drain = true;
      }
      gq->cv.notify_one();
      if (gq->worker.joinable()) gq->worker.join();
    }
    if (profile_) {
      auto ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0
      )
                  .count();
      std::fprintf(stderr, "4,DeferredPool,,joinAll_wait,%.3f,\n", ms);
    }
    groups_.clear();
  }

 private:
  struct Task {
    std::function<void()> fn;
    std::string group;
    int idx = 0;
  };

  struct GroupQueue {
    std::deque<Task> tasks;
    std::thread worker;
    std::mutex mtx;
    std::condition_variable cv;
    bool drain = false;
    int task_idx = 0;
  };

  static bool envFlagEnabled(const char* name) {
    const auto* val = std::getenv(name);
    if (!val) {
      return false;
    }
    const std::string flag(val);
    return flag == "1" || flag == "true" || flag == "TRUE" || flag == "True";
  }

  DeferredInitPool() {
    async_enabled_ = envFlagEnabled("RYZENAI_LLM_ASYNC_INIT");
    profile_ = envFlagEnabled("RYZENAI_LLM_PROFILE_INIT");
  }

  DeferredInitPool(const DeferredInitPool&) = delete;
  DeferredInitPool& operator=(const DeferredInitPool&) = delete;

  std::unique_ptr<GroupQueue>& getOrCreateGroup(const std::string& group) {
    auto& gq = groups_[group];
    if (!gq) {
      gq = std::make_unique<GroupQueue>();
      gq->worker = std::thread([raw = gq.get(), this]() {
        while (true) {
          Task task;
          {
            std::unique_lock lock(raw->mtx);
            raw->cv.wait(lock, [raw]() {
              return !raw->tasks.empty() || raw->drain;
            });
            if (raw->tasks.empty()) return;
            task = std::move(raw->tasks.front());
            raw->tasks.pop_front();
          }
          auto t0 = std::chrono::steady_clock::now();
          task.fn();
          if (profile_) {
            auto ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0
            )
                        .count();
            std::fprintf(
              stderr, "4,HeavyPhase,%s,#%d,%.3f,\n", task.group.c_str(),
              task.idx, ms
            );
          }
        }
      });
    }
    return gq;
  }

  bool async_enabled_ = false;
  bool profile_ = false;
  std::once_flag join_flag_;
  std::mutex global_mtx_;
  std::unordered_map<std::string, std::unique_ptr<GroupQueue>> groups_;
};

}  // namespace ryzenai::onnx_utils

#endif  // GUARD_ONNX_CUSTOM_OPS_DEFERRED_INIT_POOL
