// Copyright (c) 2024 Advanced Micro Devices, Inc.

#pragma once

#include <future>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "jit_node.hpp"
#include "ryzenai/ryzen_mm.h"

namespace ryzenai::onnx_utils {

template <typename T>
JitNode<T>::JitNode(
  JitNode<T>* op_inter,
  const std::unordered_map<std::string, std::string>& session_configs) {
  static int offset = 0;

  topo_order_.push_back(this);
  jit_futures_.emplace_back();
  idx_ = offset;

  offset += 1;

  setReadAhead(session_configs);
}

template <typename T>
void JitNode<T>::loadFirstData() {
  loadJitData(idx_, true);
}

template <typename T>
void JitNode<T>::loadJitData(int idx, bool is_constructor) {
  if (idx < read_ahead_ || !jit_enable_) {
    JitNode::topo_order_[idx]->readDataImpl(read_offset_);
    bo_idx_ = read_offset_;
    // std::cout << "Read in " << idx << " to " << read_offset_ << std::endl;
    read_offset_ =
      jit_enable_ ? (read_offset_ + 1) % read_ahead_ : (read_offset_ + 1);
    if (is_constructor) {
      jit_state_.push_back(JitState::Read);
    } else {
      jit_state_[idx] = JitState::Read;
    }

    if (idx < kJitLoadAhead || !jit_enable_) {
      JitNode::topo_order_[idx]->loadDataImpl(load_offset_);
      jit_state_[idx] = JitState::Loaded;
      // std::cout << "Loaded in " << idx << " to " << load_offset_ <<
      // std::endl;
      load_offset_ =
        jit_enable_ ? (load_offset_ + 1) % read_ahead_ : (load_offset_ + 1);
    }

  } else if (is_constructor) {
    jit_state_.push_back(JitState::Unloaded);
  }
}

template <typename T>
void JitNode<T>::loadData() const {
  auto idx = (idx_ + kJitLoadAhead) % jit_state_.size();
  auto bo_offset = load_offset_;
  // std::cout << "Initiating load in node " << idx << std::endl;
  auto state = jit_state_[idx];
  if (state == JitState::Loaded) {
    return;
  }
  if (state == JitState::Reading) {
    JitNode::jit_futures_[idx].get();
  } else if (state == JitState::Unloaded && kJitLoadAhead == 0) {
    // in this case, weightReady() will handle loading data
    return;
  } else if (state != JitState::Read) {
    throw std::invalid_argument("Loading weights that haven't been read? " +
                                std::to_string(idx_) + " " +
                                std::to_string(static_cast<int>(state)));
  }
  jit_state_[idx] = JitState::Loading;
  load_offset_ = (load_offset_ + 1) % read_ahead_;
  jit_futures_[idx] = std::async(std::launch::async, [idx, bo_offset]() {
    JitNode::topo_order_[idx]->loadDataImpl(bo_offset);
    JitNode::topo_order_[idx]->bo_idx_ = bo_offset;
    JitNode::jit_state_[idx] = JitState::Loaded;
    // std::cout << "Loaded in node " << idx << " to bo " << bo_offset
    //           << std::endl;
  });
}

template <typename T>
void JitNode<T>::readData() const {
  if (read_ahead_ < 0) {
    read_ahead_ = jit_state_.size();
  }
  // we cannot read more than all of them so clamp it at the number of nodes
  auto max_read_ahead =
    std::min(static_cast<size_t>(read_ahead_), jit_state_.size());
  auto idx = (idx_ + max_read_ahead - 1) % jit_state_.size();
  auto bo_offset = read_offset_;
  // std::cout << "Initiating read in node " << idx << std::endl;
  auto state = jit_state_[idx];
  if (state == JitState::Read || state == JitState::Loaded) {
    return;
  }
  if (state != JitState::Unloaded) {
    throw std::invalid_argument("Reading weights that haven't been unloaded? " +
                                std::to_string(idx_) + " " +
                                std::to_string(static_cast<int>(state)));
  }
  jit_state_[idx] = JitState::Reading;
  read_offset_ = (read_offset_ + 1) % read_ahead_;
  jit_futures_[idx] = std::async(std::launch::async, [idx, bo_offset]() {
    JitNode::topo_order_[idx]->readDataImpl(bo_offset);
    JitNode::topo_order_[idx]->bo_idx_ = bo_offset;
    JitNode::jit_state_[idx] = JitState::Read;
    // std::cout << "Read in node " << idx << " to bo " << bo_offset
    //           << std::endl;
  });
}

template <typename T>
void JitNode<T>::unloadData() const {
  // std::cout << "Initiating unloading in node " << idx_ << std::endl;
  auto idx = idx_;
  if (jit_state_[idx] != JitState::Loaded) {
    throw std::invalid_argument("Weights should have been loaded to unload");
  }
  if (!isJitEnabled()) {
    return;
  }
  jit_state_[idx] = JitState::Unloading;
  jit_futures_[idx] = std::async(std::launch::async, [idx]() {
    JitNode::topo_order_[idx]->unloadDataImpl(
      JitNode::topo_order_[idx]->bo_idx_);
    // std::cout << "Unloaded in node " << idx << " from bo "
    //           << JitNode::topo_order_[idx]->bo_idx_ << std::endl;
    JitNode::jit_state_[idx] = JitState::Unloaded;
  });
}

template <typename T>
int JitNode<T>::weightsReady() const {
  auto state = JitNode::jit_state_[idx_];
  switch (state) {
    case JitState::Loaded:
      return bo_idx_;
    case JitState::Loading:
      // std::cout << "Waiting for weights to load\n";
      JitNode::jit_futures_[idx_].get();
      return bo_idx_;
    case JitState::Read:
      if (kJitLoadAhead != 0) {
        std::cout << "Read\n";
        return -1;
      }
      loadData();
      JitNode::jit_futures_[idx_].get();
      return bo_idx_;
    case JitState::Reading:
      // std::cout << "Waiting for weights to read\n";
      if (kJitLoadAhead != 0) {
        std::cout << "Read\n";
        return -1;
      }
      JitNode::jit_futures_[idx_].get();
      loadData();
      JitNode::jit_futures_[idx_].get();
      return bo_idx_;
    case JitState::Unloaded:
      std::cout << "unloaded\n";
      return -1;
    case JitState::Unloading:
      std::cout << "unloading\n";
      JitNode::jit_futures_[idx_].get();
      return -1;

    default:
      throw std::invalid_argument("Unhandled switch");
  }
}

template <typename T>
void JitNode<T>::setReadAhead(
  const std::unordered_map<std::string, std::string>& session_configs) {
  auto& option = session_configs.at("hybrid_opt_npu_read_ahead");
  auto option_int = option.empty() ? kJitReadAhead : std::stoi(option);
  if (option_int < 0) {
    jit_enable_ = false;
  }
  // allow setting negative number here. It gets overwritten during readData()
  read_ahead_ =
    option_int > kJitLoadAhead || option_int < 0 ? option_int : kJitReadAhead;
}

template <typename T>
int JitNode<T>::readAhead() const {
  return read_ahead_;
}

template <typename T>
bool JitNode<T>::isJitEnabled() const {
  return jit_enable_;
}

template <typename T>
void JitNode<T>::initializeSharedBuffers(
  std::vector<RyzenMM::BufferRef>& buffers) const {
  if (read_ahead_ < 0) {
    buffers.emplace_back();
  } else if (buffers.empty()) {
    buffers.resize(read_ahead_);
  }
}

}  // namespace ryzenai::onnx_utils
