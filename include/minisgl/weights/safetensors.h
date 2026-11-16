#pragma once
// Minimal safetensors reader (https://github.com/huggingface/safetensors#format):
//   [u64 little-endian N][N bytes JSON header][raw tensor bytes]
// The header maps name -> {dtype, shape, data_offsets:[begin,end)} relative to the end of the header.
// Header parsing is pure C++ (testable anywhere); materialising tensors is the GPU layer's job.
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace minisgl {

enum class StDType { F32, F16, BF16, I64, I32, U8, Unknown };
size_t st_dtype_size(StDType);
const char* st_dtype_name(StDType);

struct StTensorInfo {
  std::string name;
  StDType dtype = StDType::Unknown;
  std::vector<int64_t> shape;
  uint64_t begin = 0, end = 0;  // byte range relative to data start
  int64_t numel() const;
};

class SafeTensorsFile {
 public:
  // Memory-maps the file. Throws minisgl::Error on any structural problem (truncated file, overlapping ranges,
  // offsets beyond EOF, shape/size mismatch) -- a corrupted checkpoint must fail at load, not produce garbage.
  explicit SafeTensorsFile(const std::string& path);
  ~SafeTensorsFile();
  SafeTensorsFile(const SafeTensorsFile&) = delete;
  SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;

  const std::vector<StTensorInfo>& tensors() const { return infos_; }  // file order of the header (sorted by offset)
  const StTensorInfo* find(const std::string& name) const;
  // Pointer to the raw bytes of a tensor inside the mapping (valid while this object lives).
  const void* data(const StTensorInfo& t) const;
  const std::string& path() const { return path_; }

  // Parse a header from an in-memory buffer (used by tests). `file_size` is the total size of the buffer.
  static std::vector<StTensorInfo> parse_header(const uint8_t* buf, uint64_t file_size, uint64_t* data_start);

 private:
  std::string path_;
  void* map_ = nullptr;
  uint64_t size_ = 0;
  uint64_t data_start_ = 0;
  std::vector<StTensorInfo> infos_;
  std::map<std::string, size_t> by_name_;
};

}  // namespace minisgl
