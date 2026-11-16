#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>

#include "minisgl/message/codec.h"

using namespace minisgl;
namespace fs = std::filesystem;

namespace {
std::string read_file(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  EXPECT_TRUE(f.good()) << p;
  return std::string(std::istreambuf_iterator<char>(f), {});
}
std::string golden(const std::string& name) { return read_file(fs::path(MINISGL_GOLDEN_DIR) / (name + ".bin")); }

// Decode Python bytes -> re-encode in C++ -> must be byte-identical -> decode again -> equal.
template <class Msg>
Msg check_golden(const std::string& name) {
  const std::string raw = golden(name);
  Msg m = codec::decode<Msg>(raw);
  EXPECT_EQ(codec::encode(m), raw) << name << ": C++ encoding differs from Python bytes";
  EXPECT_EQ(codec::decode<Msg>(codec::encode(m)), m) << name << ": roundtrip";
  return m;
}
SamplingParams sp() { return {0.6, 40, 0.9, true, 77}; }
}  // namespace

// ---------- Python -> C++ (golden) ----------
TEST(CodecGolden, BackendSimple) {
  EXPECT_NO_THROW(check_golden<BackendMsg>("backend_exit"));
  auto m = std::get<UserMsg>(check_golden<BackendMsg>("backend_user_small"));
  EXPECT_EQ(m.uid, 7);
  EXPECT_EQ(m.input_ids, (std::vector<int32_t>{1, 2, 3}));
  EXPECT_EQ(m.sampling_params, SamplingParams{});
  EXPECT_EQ(std::get<AbortBackendMsg>(check_golden<BackendMsg>("backend_abort")).uid, 12345);
}
TEST(CodecGolden, EmptyAndExtremeTensors) {
  EXPECT_TRUE(std::get<UserMsg>(check_golden<BackendMsg>("backend_user_empty")).input_ids.empty());
  auto m = std::get<UserMsg>(check_golden<BackendMsg>("backend_user_neg_ids"));
  EXPECT_EQ(m.input_ids, (std::vector<int32_t>{-1, 2147483647, -2147483647 - 1}));
}
TEST(CodecGolden, Big) {
  auto m = std::get<UserMsg>(check_golden<BackendMsg>("backend_user_big"));
  ASSERT_EQ(m.input_ids.size(), 100000u);
  EXPECT_EQ(m.input_ids[99999], 99999);
  EXPECT_EQ(m.uid, int64_t{1} << 40);
}
TEST(CodecGolden, NestedBatch) {
  auto m = std::get<BatchBackendMsg>(check_golden<BackendMsg>("backend_batch"));
  ASSERT_EQ(m.data.size(), 4u);
  EXPECT_TRUE(std::holds_alternative<UserMsg>(m.data[0]));
  EXPECT_TRUE(std::holds_alternative<AbortBackendMsg>(m.data[1]));
  EXPECT_TRUE(std::holds_alternative<ExitMsg>(m.data[2]));
  auto& inner = std::get<BatchBackendMsg>(m.data[3]);
  EXPECT_EQ(std::get<AbortBackendMsg>(inner.data.at(0)).uid, 3);
  EXPECT_TRUE(std::get<BatchBackendMsg>(check_golden<BackendMsg>("backend_batch_empty")).data.empty());
}
TEST(CodecGolden, IntInFloatField) {
  // Python sent temperature=1 (int) -> msgpack int. Decoding to double is OK; re-encoding becomes float64,
  // so bytes legitimately differ here. Only check decode.
  auto m = std::get<UserMsg>(codec::decode<BackendMsg>(golden("backend_user_int_in_float")));
  EXPECT_DOUBLE_EQ(m.sampling_params.temperature, 1.0);
  EXPECT_DOUBLE_EQ(m.sampling_params.top_p, 1.0);
}
TEST(CodecGolden, TokenizerFamily) {
  auto d = std::get<DetokenizeMsg>(check_golden<TokenizerMsg>("tok_detok"));
  EXPECT_EQ(d.next_token, 151645);
  EXPECT_TRUE(d.finished);
  auto t = std::get<TokenizeMsg>(check_golden<TokenizerMsg>("tok_tokenize_str"));
  EXPECT_EQ(std::get<std::string>(t.text), "hello 你好 \U0001F600 \n\t\"quote\"");
  EXPECT_EQ(t.sampling_params, sp());
  auto c = std::get<TokenizeMsg>(check_golden<TokenizerMsg>("tok_tokenize_chat"));
  auto& chat = std::get<std::vector<ChatMessage>>(c.text);
  ASSERT_EQ(chat.size(), 2u);
  EXPECT_EQ(chat[0][0], (std::pair<std::string, std::string>{"role", "system"}));
  EXPECT_EQ(chat[1][1].second, "你好，世界");
  // An empty list must decode as the list alternative, not the string one.
  auto e = std::get<TokenizeMsg>(check_golden<TokenizerMsg>("tok_tokenize_empty_chat"));
  EXPECT_TRUE(std::get<std::vector<ChatMessage>>(e.text).empty());
  EXPECT_EQ(std::get<AbortMsg>(check_golden<TokenizerMsg>("tok_abort")).uid, 8);
  auto b = std::get<BatchTokenizerMsg>(check_golden<TokenizerMsg>("tok_batch"));
  EXPECT_EQ(b.data.size(), 2u);
}
TEST(CodecGolden, FrontendFamily) {
  auto r = std::get<UserReply>(check_golden<FrontendMsg>("front_reply"));
  EXPECT_EQ(r.incremental_output, "héllo 世界 \U0001F600");
  EXPECT_FALSE(r.finished);
  EXPECT_EQ(std::get<UserReply>(check_golden<FrontendMsg>("front_reply_empty")).incremental_output, "");
  EXPECT_EQ(std::get<BatchFrontendMsg>(check_golden<FrontendMsg>("front_batch")).data.size(), 2u);
}

// ---------- error paths (wire is local, but a bad message must fail loudly) ----------
TEST(CodecErrors, UnknownType) {
  auto raw = codec::encode(AbortMsg{1});  // valid, but the wrong family for BackendMsg
  EXPECT_THROW(codec::decode<BackendMsg>(raw), DecodeError);
}
TEST(CodecErrors, TruncatedAndGarbage) {
  auto raw = golden("backend_user_small");
  EXPECT_THROW(codec::decode<BackendMsg>(raw.substr(0, raw.size() / 2)), DecodeError);
  EXPECT_THROW(codec::decode<BackendMsg>(""), DecodeError);
  EXPECT_THROW(codec::decode<BackendMsg>(std::string("\xc1\xc1\xc1", 3)), DecodeError);  // 0xc1 is never used
}
TEST(CodecErrors, MissingField) {
  msgpack::sbuffer sb;
  msgpack::packer<msgpack::sbuffer> pk(sb);
  pk.pack_map(2);
  pk.pack(std::string("__type__")); pk.pack(std::string("AbortBackendMsg"));
  pk.pack(std::string("not_uid")); pk.pack(1);
  EXPECT_THROW(codec::decode<BackendMsg>(std::string(sb.data(), sb.size())), DecodeError);
}
TEST(CodecErrors, WrongFieldType) {
  msgpack::sbuffer sb;
  msgpack::packer<msgpack::sbuffer> pk(sb);
  pk.pack_map(2);
  pk.pack(std::string("__type__")); pk.pack(std::string("AbortBackendMsg"));
  pk.pack(std::string("uid")); pk.pack(std::string("seven"));
  EXPECT_THROW(codec::decode<BackendMsg>(std::string(sb.data(), sb.size())), DecodeError);
}
TEST(CodecErrors, ExtraFieldsIgnored) {
  msgpack::sbuffer sb;
  msgpack::packer<msgpack::sbuffer> pk(sb);
  pk.pack_map(3);
  pk.pack(std::string("__type__")); pk.pack(std::string("AbortBackendMsg"));
  pk.pack(std::string("uid")); pk.pack(5);
  pk.pack(std::string("future_field")); pk.pack(true);
  EXPECT_EQ(std::get<AbortBackendMsg>(codec::decode<BackendMsg>(std::string(sb.data(), sb.size()))).uid, 5);
}
TEST(CodecErrors, UnsupportedTensorDtype) {
  msgpack::sbuffer sb;
  msgpack::packer<msgpack::sbuffer> pk(sb);
  pk.pack_map(3);
  pk.pack(std::string("__type__")); pk.pack(std::string("Tensor"));
  pk.pack(std::string("buffer")); pk.pack_bin(4); pk.pack_bin_body("abcd", 4);
  pk.pack(std::string("dtype")); pk.pack(std::string("torch.float32"));
  EXPECT_THROW(codec::unpack_int32_tensor(msgpack::unpack(sb.data(), sb.size()).get()), DecodeError);
}
TEST(CodecErrors, TensorBufferSizeNotMultipleOf4) {
  msgpack::sbuffer sb;
  msgpack::packer<msgpack::sbuffer> pk(sb);
  pk.pack_map(3);
  pk.pack(std::string("__type__")); pk.pack(std::string("Tensor"));
  pk.pack(std::string("buffer")); pk.pack_bin(3); pk.pack_bin_body("abc", 3);
  pk.pack(std::string("dtype")); pk.pack(std::string("torch.int32"));
  EXPECT_THROW(codec::unpack_int32_tensor(msgpack::unpack(sb.data(), sb.size()).get()), DecodeError);
}
TEST(CodecErrors, Int64TensorOutOfRange) {
  msgpack::sbuffer sb;
  msgpack::packer<msgpack::sbuffer> pk(sb);
  int64_t v = int64_t{1} << 40;
  pk.pack_map(3);
  pk.pack(std::string("__type__")); pk.pack(std::string("Tensor"));
  pk.pack(std::string("buffer")); pk.pack_bin(8); pk.pack_bin_body(reinterpret_cast<const char*>(&v), 8);
  pk.pack(std::string("dtype")); pk.pack(std::string("torch.int64"));
  EXPECT_THROW(codec::unpack_int32_tensor(msgpack::unpack(sb.data(), sb.size()).get()), DecodeError);
}

// ---------- C++-originated values (no Python involved) ----------
TEST(CodecRoundtrip, EveryTypeFromCpp) {
  UserMsg u{99, {1, 2, 3}, sp()};
  BackendMsg b = BatchBackendMsg{{u, AbortBackendMsg{4}, ExitMsg{}}};
  EXPECT_EQ(codec::decode<BackendMsg>(codec::encode(b)), b);
  TokenizerMsg t = TokenizeMsg{1, std::vector<ChatMessage>{{{"role", "user"}, {"content", "x"}}}, sp()};
  EXPECT_EQ(codec::decode<TokenizerMsg>(codec::encode(t)), t);
  FrontendMsg f = UserReply{1, "x", true};
  EXPECT_EQ(codec::decode<FrontendMsg>(codec::encode(f)), f);
}
TEST(CodecRoundtrip, DoubleBitsPreserved) {
  SamplingParams p{0.1 + 0.2, -1, 1.0 / 3.0, false, 1};  // values that are not exactly representable in float32
  UserMsg u{1, {}, p};
  auto back = std::get<UserMsg>(codec::decode<BackendMsg>(codec::encode(BackendMsg{u})));
  EXPECT_EQ(back.sampling_params.temperature, p.temperature);  // exact equality on purpose
  EXPECT_EQ(back.sampling_params.top_p, p.top_p);
}
TEST(CodecRoundtrip, DeepNesting) {
  BackendMsg m = AbortBackendMsg{1};
  for (int i = 0; i < 50; ++i) m = BatchBackendMsg{{m}};
  EXPECT_EQ(codec::decode<BackendMsg>(codec::encode(m)), m);
}
