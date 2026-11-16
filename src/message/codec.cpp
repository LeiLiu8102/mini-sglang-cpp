#include "minisgl/message/codec.h"

#include <bit>
#include <cstring>
#include <limits>

namespace minisgl::codec {

static_assert(std::endian::native == std::endian::little,
              "Tensor buffers are raw little-endian bytes on the wire (matches numpy on x86/ARM64)");

namespace {
std::string_view sv(const msgpack::object_str& s) { return {s.ptr, s.size}; }
const char* type_str(msgpack::type::object_type t) {
  switch (t) {
    case msgpack::type::NIL: return "nil";
    case msgpack::type::BOOLEAN: return "bool";
    case msgpack::type::POSITIVE_INTEGER:
    case msgpack::type::NEGATIVE_INTEGER: return "int";
    case msgpack::type::FLOAT32:
    case msgpack::type::FLOAT64: return "float";
    case msgpack::type::STR: return "str";
    case msgpack::type::BIN: return "bin";
    case msgpack::type::ARRAY: return "array";
    case msgpack::type::MAP: return "map";
    case msgpack::type::EXT: return "ext";
  }
  return "?";
}
}  // namespace

void throw_type_mismatch(const char* want, const msgpack::object& got) {
  throw DecodeError(std::string("expected ") + want + ", got " + type_str(got.type));
}

const msgpack::object& require_field(const msgpack::object_map& m, std::string_view key) {
  for (uint32_t i = 0; i < m.size; ++i) {
    const auto& k = m.ptr[i].key;
    if (k.type == msgpack::type::STR && sv(k.via.str) == key) return m.ptr[i].val;
  }
  throw DecodeError("missing field '" + std::string(key) + "'");
}

std::string_view type_name_of(const msgpack::object& o) {
  if (o.type != msgpack::type::MAP) throw_type_mismatch("map", o);
  const auto& v = require_field(o.via.map, "__type__");
  if (v.type != msgpack::type::STR) throw_type_mismatch("str (__type__)", v);
  return sv(v.via.str);
}

void pack_float64(Packer& pk, double v) {
  uint64_t bits;
  static_assert(sizeof bits == sizeof v);
  std::memcpy(&bits, &v, sizeof v);
  char buf[9];
  buf[0] = static_cast<char>(0xcb);
  for (int i = 0; i < 8; ++i) buf[1 + i] = static_cast<char>((bits >> (56 - 8 * i)) & 0xff);  // big-endian
  pk.write_raw(buf, 9);
}

// ---- Tensor: { "__type__": "Tensor", "buffer": bin, "dtype": "torch.int32" } ----
void pack_int32_tensor(Packer& pk, const std::vector<int32_t>& v) {
  pk.pack_map(3);
  pk.pack(std::string_view("__type__"));
  pk.pack(std::string_view("Tensor"));
  pk.pack(std::string_view("buffer"));
  const uint32_t nbytes = static_cast<uint32_t>(v.size() * sizeof(int32_t));
  pk.pack_bin(nbytes);
  pk.pack_bin_body(reinterpret_cast<const char*>(v.data()), nbytes);
  pk.pack(std::string_view("dtype"));
  pk.pack(std::string_view("torch.int32"));
}

std::vector<int32_t> unpack_int32_tensor(const msgpack::object& o) {
  if (type_name_of(o) != "Tensor") throw DecodeError("expected __type__=Tensor");
  const auto& m = o.via.map;
  const auto& buf = require_field(m, "buffer");
  const auto& dt = require_field(m, "dtype");
  if (buf.type != msgpack::type::BIN) throw_type_mismatch("bin (buffer)", buf);
  if (dt.type != msgpack::type::STR) throw_type_mismatch("str (dtype)", dt);
  const std::string_view dtype = sv(dt.via.str);
  const char* p = buf.via.bin.ptr;
  const size_t n = buf.via.bin.size;
  std::vector<int32_t> out;
  if (dtype == "torch.int32") {
    if (n % 4) throw DecodeError("int32 tensor buffer size not a multiple of 4");
    out.resize(n / 4);
    if (n) std::memcpy(out.data(), p, n);
  } else if (dtype == "torch.int64") {  // accepted for robustness; narrowed with a range check
    if (n % 8) throw DecodeError("int64 tensor buffer size not a multiple of 8");
    out.resize(n / 8);
    for (size_t i = 0; i < out.size(); ++i) {
      int64_t x;
      std::memcpy(&x, p + i * 8, 8);
      if (x < std::numeric_limits<int32_t>::min() || x > std::numeric_limits<int32_t>::max())
        throw DecodeError("int64 value out of int32 range");
      out[i] = static_cast<int32_t>(x);
    }
  } else {
    throw DecodeError("unsupported tensor dtype '" + std::string(dtype) + "' (only int32/int64)");
  }
  return out;
}

// ---- dict[str, str] (no __type__) ----
void pack_chat_message(Packer& pk, const ChatMessage& m) {
  pk.pack_map(static_cast<uint32_t>(m.size()));
  for (const auto& [k, v] : m) {
    pk.pack(k);
    pk.pack(v);
  }
}

ChatMessage unpack_chat_message(const msgpack::object& o) {
  if (o.type != msgpack::type::MAP) throw_type_mismatch("map (chat message)", o);
  ChatMessage out;
  out.reserve(o.via.map.size);
  for (uint32_t i = 0; i < o.via.map.size; ++i) {
    const auto& kv = o.via.map.ptr[i];
    if (kv.key.type != msgpack::type::STR || kv.val.type != msgpack::type::STR)
      throw DecodeError("chat message must be dict[str,str]");
    out.emplace_back(std::string(sv(kv.key.via.str)), std::string(sv(kv.val.via.str)));
  }
  return out;
}

}  // namespace minisgl::codec
