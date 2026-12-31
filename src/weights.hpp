#pragma once

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace pi3d {

struct Tensor {
    std::string dtype;
    std::vector<std::size_t> shape;
    std::size_t bytes = 0;
    std::size_t offset = 0;
};

class Weights {
  public:
    explicit Weights(const std::filesystem::path& path);
    std::size_t tensor_count() const { return tensors_.size(); }
    std::size_t data_bytes() const { return data_bytes_; }
    std::size_t preload(std::size_t bytes);
    std::size_t cached() const { return cached_; }
    void release() {
        prefix_.reset();
        cached_ = 0;
    }
    bool contains(const std::string& name) const;
    const Tensor& at(const std::string& name) const;
    void read(const Tensor& tensor, void* dst, std::size_t bytes) const;
    void require_convrot(const std::string& prefix) const;

  private:
    mutable std::ifstream file_;
    std::unique_ptr<std::byte[]> prefix_;
    std::size_t cached_ = 0;
    std::size_t data_start_;
    std::size_t data_bytes_;
    std::unordered_map<std::string, Tensor> tensors_;
};

void write_f32(const std::filesystem::path& path, const std::string& name,
               const std::vector<std::size_t>& shape, std::span<const float> values);

} // namespace pi3d
