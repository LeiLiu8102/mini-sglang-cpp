#include "minisgl/weights/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <optional>

#include "minisgl/common/error.h"

namespace minisgl {

using json = nlohmann::json;

size_t st_dtype_size(StDType d) {
  switch (d) {
    case StDType::F32: case StDType::I32: return 4;
    case StDType::F16: case StDType::BF16: return 2;
    case StDType::I64: return 8;
    case StDType::U8: return 1;
    default: return 0;
  }
}
const char* st_dtype_name(StDType d) {
  switch (d) {
    case StDType::F32: return "F32"; case StDType::F16: return "F16"; case StDType::BF16: return "BF16";
    case StDType::I64: return "I64"; case StDType::I32: return "I32"; case StDType::U8: return "U8";
    default: return "?";
  }
}
static StDType parse_dtype(const std::string& s) {
  if (s == "F32") return StDType::F32;
  if (s == "F16") return StDType::F16;
  if (s == "BF16") return StDType::BF16;
  if (s == "I64") return StDType::I64;
  if (s == "I32") return StDType::I32;
  if (s == "U8") return StDType::U8;
  return StDType::Unknown;
}

int64_t StTensorInfo::numel() const {
  // Only called on shapes parse_header() has already validated (non-negative, product fits in int64).
  int64_t n = 1;
  for (auto d : shape) n *= d;
  return n;
}

namespace {
// Product of the dimensions, or nullopt on int64 overflow. A hostile shape like [2^32, 2^32] must not be allowed to
// wrap to 0 and "match" an empty byte range.
std::optional<int64_t> checked_numel(const std::vector<int64_t>& shape) {
  int64_t n = 1;
  for (int64_t d : shape)
    if (__builtin_mul_overflow(n, d, &n)) return std::nullopt;
  return n;
}
}  // namespace

std::vector<StTensorInfo> SafeTensorsFile::parse_header(const uint8_t* buf, uint64_t file_size, uint64_t* data_start) {
  if (file_size < 8) throw Error("safetensors: file smaller than the 8-byte length prefix");
  uint64_t n = 0;
  std::memcpy(&n, buf, 8);  // little-endian on every platform we run on (x86-64, arm64)
  // The header length is attacker/corruption controlled: bound it before using it for any arithmetic.
  if (n > file_size - 8) throw Error("safetensors: header length " + std::to_string(n) + " exceeds file size");
  if (n > (100ull << 20)) throw Error("safetensors: header larger than 100MB, refusing");
  json h;
  try {
    h = json::parse(buf + 8, buf + 8 + n);
  } catch (const json::exception& e) {
    throw Error(std::string("safetensors: bad JSON header: ") + e.what());
  }
  if (!h.is_object()) throw Error("safetensors: header is not a JSON object");
  const uint64_t start = 8 + n;
  const uint64_t data_size = file_size - start;

  std::vector<StTensorInfo> out;
  for (auto it = h.begin(); it != h.end(); ++it) {
    if (it.key() == "__metadata__") continue;
    const json& v = it.value();
    StTensorInfo t;
    t.name = it.key();
    try {
      t.dtype = parse_dtype(v.at("dtype").get<std::string>());
      t.shape = v.at("shape").get<std::vector<int64_t>>();
      const auto& off = v.at("data_offsets");
      if (!off.is_array() || off.size() != 2) throw Error("data_offsets must have 2 entries");
      t.begin = off[0].get<uint64_t>();
      t.end = off[1].get<uint64_t>();
    } catch (const json::exception& e) {
      throw Error("safetensors: tensor '" + t.name + "': " + e.what());
    }
    if (t.dtype == StDType::Unknown) throw Error("safetensors: tensor '" + t.name + "' has an unsupported dtype");
    for (auto d : t.shape)
      if (d < 0) throw Error("safetensors: tensor '" + t.name + "' has a negative dimension");
    if (t.begin > t.end || t.end > data_size)
      throw Error("safetensors: tensor '" + t.name + "' data range [" + std::to_string(t.begin) + "," + std::to_string(t.end) +
                  ") lies outside the " + std::to_string(data_size) + "-byte data section");
    // numel * dtype size must equal the byte range; both multiplications are overflow-checked.
    const auto numel = checked_numel(t.shape);
    if (!numel) throw Error("safetensors: tensor '" + t.name + "' has a shape whose element count overflows");
    unsigned __int128 expect = static_cast<unsigned __int128>(*numel) * st_dtype_size(t.dtype);
    if (expect != t.end - t.begin)
      throw Error("safetensors: tensor '" + t.name + "' byte range does not match its shape and dtype");
    out.push_back(std::move(t));
  }
  // Ranges must not overlap (two tensors aliasing the same bytes would silently share/overwrite data).
  std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.begin < b.begin; });
  for (size_t i = 1; i < out.size(); ++i)
    if (out[i].begin < out[i - 1].end)
      throw Error("safetensors: tensors '" + out[i - 1].name + "' and '" + out[i].name + "' overlap");
  if (data_start) *data_start = start;
  return out;
}

SafeTensorsFile::SafeTensorsFile(const std::string& path) : path_(path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw Error("cannot open " + path);
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    throw Error("cannot stat " + path);
  }
  size_ = static_cast<uint64_t>(st.st_size);
  if (size_ == 0) {
    ::close(fd);
    throw Error("safetensors: empty file " + path);
  }
  map_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);  // the mapping stays valid
  if (map_ == MAP_FAILED) {
    map_ = nullptr;
    throw Error("mmap failed for " + path);
  }
  try {
    infos_ = parse_header(static_cast<const uint8_t*>(map_), size_, &data_start_);
  } catch (...) {
    ::munmap(map_, size_);
    map_ = nullptr;
    throw;
  }
  for (size_t i = 0; i < infos_.size(); ++i) by_name_[infos_[i].name] = i;
}

SafeTensorsFile::~SafeTensorsFile() {
  if (map_) ::munmap(map_, size_);
}

const StTensorInfo* SafeTensorsFile::find(const std::string& name) const {
  auto it = by_name_.find(name);
  return it == by_name_.end() ? nullptr : &infos_[it->second];
}

const void* SafeTensorsFile::data(const StTensorInfo& t) const {
  return static_cast<const uint8_t*>(map_) + data_start_ + t.begin;
}

}  // namespace minisgl
