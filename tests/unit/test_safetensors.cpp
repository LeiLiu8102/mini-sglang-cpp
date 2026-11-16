#include <gtest/gtest.h>

#include <nlohmann/json.hpp>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "minisgl/common/error.h"
#include "minisgl/weights/safetensors.h"

using namespace minisgl;
using json = nlohmann::json;

namespace {
// Build a safetensors image in memory: 8-byte length + header JSON + `data_size` bytes of payload.
std::vector<uint8_t> image(const json& header, size_t data_size, std::optional<uint64_t> header_len_override = {}) {
  std::string h = header.dump();
  uint64_t n = header_len_override.value_or(h.size());
  std::vector<uint8_t> b(8 + h.size() + data_size, 0);
  std::memcpy(b.data(), &n, 8);
  std::memcpy(b.data() + 8, h.data(), h.size());
  for (size_t i = 0; i < data_size; ++i) b[8 + h.size() + i] = static_cast<uint8_t>(i * 7 + 1);
  return b;
}
std::vector<StTensorInfo> parse(const std::vector<uint8_t>& b) { return SafeTensorsFile::parse_header(b.data(), b.size(), nullptr); }
json t(const char* dtype, std::vector<int64_t> shape, uint64_t b, uint64_t e) {
  return {{"dtype", dtype}, {"shape", shape}, {"data_offsets", {b, e}}};
}
std::string tmpfile_with(const std::vector<uint8_t>& b) {
  char path[] = "/tmp/minisgl_st_XXXXXX";
  int fd = ::mkstemp(path);
  EXPECT_GE(fd, 0);
  EXPECT_EQ(::write(fd, b.data(), b.size()), static_cast<ssize_t>(b.size()));
  ::close(fd);
  return path;
}
}  // namespace

TEST(SafeTensors, ParsesAValidHeader) {
  json h = {{"__metadata__", {{"format", "pt"}}}, {"a", t("BF16", {2, 3}, 0, 12)}, {"b", t("F32", {4}, 12, 28)}};
  uint64_t start = 0;
  auto b = image(h, 28);
  auto infos = SafeTensorsFile::parse_header(b.data(), b.size(), &start);
  ASSERT_EQ(infos.size(), 2u);
  EXPECT_EQ(infos[0].name, "a");
  EXPECT_EQ(infos[0].dtype, StDType::BF16);
  EXPECT_EQ(infos[0].shape, (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(infos[1].numel(), 4);
  EXPECT_EQ(start, b.size() - 28);
}

TEST(SafeTensors, EmptyTensorsAndScalarsAreLegal) {
  json h = {{"empty", t("F32", {0, 5}, 0, 0)}, {"scalar", t("I64", {}, 0, 8)}};
  EXPECT_EQ(parse(image(h, 8)).size(), 2u);
}

// ---- hostile / corrupted inputs: all must be a clean Error, never UB ----
TEST(SafeTensorsMalformed, TruncatedLengthPrefix) {
  std::vector<uint8_t> b(5, 0);
  EXPECT_THROW(parse(b), Error);
}
TEST(SafeTensorsMalformed, HeaderLengthLargerThanFile) {
  EXPECT_THROW(parse(image({}, 0, 1ull << 40)), Error);
}
TEST(SafeTensorsMalformed, HeaderLengthOverflowsWhenAdded) {
  EXPECT_THROW(parse(image({}, 0, ~0ull)), Error);  // 8 + n would wrap around
}
TEST(SafeTensorsMalformed, NotJson) {
  std::vector<uint8_t> b(8 + 5, 'x');
  uint64_t n = 5;
  std::memcpy(b.data(), &n, 8);
  EXPECT_THROW(parse(b), Error);
}
TEST(SafeTensorsMalformed, HeaderNotAnObject) {
  EXPECT_THROW(parse(image(json::array({1, 2}), 0)), Error);
}
TEST(SafeTensorsMalformed, DataOffsetsBeyondEof) {
  EXPECT_THROW(parse(image({{"a", t("F32", {4}, 0, 16)}}, 8)), Error);
}
TEST(SafeTensorsMalformed, BeginAfterEnd) {
  EXPECT_THROW(parse(image({{"a", t("F32", {1}, 8, 4)}}, 16)), Error);
}
TEST(SafeTensorsMalformed, ShapeDoesNotMatchByteRange) {
  EXPECT_THROW(parse(image({{"a", t("F32", {4}, 0, 8)}}, 16)), Error);   // 4*4=16 != 8
  EXPECT_THROW(parse(image({{"a", t("F32", {2}, 0, 16)}}, 16)), Error);  // 2*4=8 != 16
}
TEST(SafeTensorsMalformed, ShapeProductOverflowIsCaught) {
  // 2^32 * 2^32 * 4 bytes would wrap a 64-bit multiply to a tiny number and "match" a 0-byte range.
  EXPECT_THROW(parse(image({{"a", t("F32", {1ll << 32, 1ll << 32}, 0, 0)}}, 8)), Error);
}
TEST(SafeTensorsMalformed, NegativeDimension) {
  EXPECT_THROW(parse(image({{"a", t("F32", {-1}, 0, 0)}}, 8)), Error);
}
TEST(SafeTensorsMalformed, OverlappingTensors) {
  json h = {{"a", t("F32", {4}, 0, 16)}, {"b", t("F32", {2}, 8, 16)}};
  EXPECT_THROW(parse(image(h, 16)), Error);
}
TEST(SafeTensorsMalformed, UnknownDtype) {
  EXPECT_THROW(parse(image({{"a", t("F8_E4M3", {1}, 0, 1)}}, 4)), Error);
}
TEST(SafeTensorsMalformed, MissingFields) {
  EXPECT_THROW(parse(image({{"a", {{"dtype", "F32"}, {"shape", {1}}}}}, 4)), Error);
  EXPECT_THROW(parse(image({{"a", {{"dtype", "F32"}, {"shape", {1}}, {"data_offsets", {0}}}}}, 4)), Error);
}

TEST(SafeTensorsFileTest, MapsAndExposesData) {
  json h = {{"w", t("U8", {4}, 0, 4)}};
  auto b = image(h, 4);
  const std::string path = tmpfile_with(b);
  {
    SafeTensorsFile f(path);
    const auto* w = f.find("w");
    ASSERT_NE(w, nullptr);
    EXPECT_EQ(f.find("nope"), nullptr);
    const auto* p = static_cast<const uint8_t*>(f.data(*w));
    for (int i = 0; i < 4; ++i) EXPECT_EQ(p[i], static_cast<uint8_t>(i * 7 + 1));
  }
  ::unlink(path.c_str());
}
TEST(SafeTensorsFileTest, MissingAndEmptyFilesAreErrors) {
  EXPECT_THROW(SafeTensorsFile("/nonexistent/file.safetensors"), Error);
  const std::string path = tmpfile_with({});
  EXPECT_THROW(SafeTensorsFile{path}, Error);
  ::unlink(path.c_str());
}

// ---- gaps found by mutation testing ---------------------------------------------------------------------------
#include <sys/mman.h>

// With a plain std::vector an out-of-bounds read of the header usually "works" by luck, so a missing bounds check
// goes unnoticed. Place the buffer so it ENDS exactly at an inaccessible page: any read past the end faults.
TEST(SafeTensorsMalformed, HeaderLengthBeyondFileNeverReadsOutOfBounds) {
  const size_t page = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
  void* base = ::mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(base, MAP_FAILED);
  ASSERT_EQ(::mprotect(static_cast<char*>(base) + page, page, PROT_NONE), 0);  // guard page
  const size_t file_size = 64;
  uint8_t* buf = static_cast<uint8_t*>(base) + page - file_size;  // buffer ends exactly at the guard page
  // Whitespace is valid JSON, so the parser keeps scanning for the opening brace instead of failing on the first byte.
  // (A buffer of '{' would abort at the 2nd character and never reach the guard page, hiding a missing check.)
  std::memset(buf, ' ', file_size);
  const uint64_t claimed = 4096;  // far more than the 56 bytes that actually follow the prefix
  std::memcpy(buf, &claimed, 8);
  EXPECT_THROW(SafeTensorsFile::parse_header(buf, file_size, nullptr), Error);  // must throw, not fault
  ::munmap(base, 2 * page);
}

TEST(SafeTensorsMalformed, UnknownDtypeIsRejectedEvenForAnEmptyTensor) {
  // byte range [0,0) is consistent with ANY shape of zero elements, so only the dtype check can reject this.
  EXPECT_THROW(parse(image({{"a", t("F8_E4M3", {0}, 0, 0)}}, 4)), Error);
}
TEST(SafeTensorsMalformed, NegativeDimensionWithAnEmptyRange) {
  // -1 * 0-sized range: the negative dimension itself must be named as the problem.
  try {
    parse(image({{"a", t("F32", {-1, 0}, 0, 0)}}, 4));
    FAIL() << "expected an exception";
  } catch (const Error& e) {
    EXPECT_NE(std::string(e.what()).find("negative"), std::string::npos) << e.what();
  }
}
TEST(SafeTensorsMalformed, BeginAfterEndIsNamedAsTheProblem) {
  try {
    parse(image({{"a", t("U8", {0}, 3, 2)}}, 8));
    FAIL() << "expected an exception";
  } catch (const Error& e) {
    EXPECT_NE(std::string(e.what()).find("outside"), std::string::npos) << e.what();  // range check, not a vague mismatch
  }
}
