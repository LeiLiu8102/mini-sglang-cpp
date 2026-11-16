#pragma once
// Wire format = Python's serialize_type() + msgpack (use_bin_type=True):
//   dataclass     -> map { "__type__": "<ClassName>", <field>: <value>, ... }   (declaration order)
//   1D int tensor -> map { "__type__": "Tensor", "buffer": bin, "dtype": "torch.int32" }
//   list/tuple    -> array;  str -> str;  bool/int/float -> native
// Static reflection via per-type field tables (design.md §7.2).
#include <msgpack.hpp>

#include <cstdint>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

#include "minisgl/common/error.h"
#include "minisgl/message/types.h"

namespace minisgl::codec {

// ---------- field table ----------
template <class T, class M>
struct Field {
  std::string_view name;
  M T::*ptr;
};
template <class T, class M>
constexpr Field<T, M> field(std::string_view n, M T::*p) {
  return {n, p};
}

template <class T>
struct Fields;  // specialised per message type below; provides `name` and `get()`

}  // namespace minisgl::codec

// Field-table macros. Up to 5 fields (enough for every message); extend the ladder if needed.
#define MINISGL_FIELD_(T, f) ::minisgl::codec::field(#f, &T::f)
#define MINISGL_F1_(T, a) MINISGL_FIELD_(T, a)
#define MINISGL_F2_(T, a, b) MINISGL_F1_(T, a), MINISGL_FIELD_(T, b)
#define MINISGL_F3_(T, a, b, c) MINISGL_F2_(T, a, b), MINISGL_FIELD_(T, c)
#define MINISGL_F4_(T, a, b, c, d) MINISGL_F3_(T, a, b, c), MINISGL_FIELD_(T, d)
#define MINISGL_F5_(T, a, b, c, d, e) MINISGL_F4_(T, a, b, c, d), MINISGL_FIELD_(T, e)
#define MINISGL_SEL_(_1, _2, _3, _4, _5, NAME, ...) NAME
#define MINISGL_FOR_EACH_(T, ...) \
  MINISGL_SEL_(__VA_ARGS__, MINISGL_F5_, MINISGL_F4_, MINISGL_F3_, MINISGL_F2_, MINISGL_F1_)(T, __VA_ARGS__)

// Must be used at global scope. `Name` is the bare class name as Python's cls.__name__ spells it
// (it goes on the wire as "__type__"); `T` is the qualified C++ type.
#define MINISGL_FIELDS(T, Name, ...)                                                \
  template <>                                                                       \
  struct minisgl::codec::Fields<T> {                                                \
    static constexpr std::string_view name = Name;                                  \
    static constexpr auto get() { return std::make_tuple(MINISGL_FOR_EACH_(T, __VA_ARGS__)); } \
  }
#define MINISGL_FIELDS_NONE(T, Name)                                                \
  template <>                                                                       \
  struct minisgl::codec::Fields<T> {                                                \
    static constexpr std::string_view name = Name;                                  \
    static constexpr auto get() { return std::tuple<>{}; }                          \
  }

namespace minisgl::codec {

// ---------- traits ----------
template <class T> inline constexpr bool is_vector_v = false;
template <class T, class A> inline constexpr bool is_vector_v<std::vector<T, A>> = true;
template <class T> inline constexpr bool is_variant_v = false;
template <class... Ts> inline constexpr bool is_variant_v<std::variant<Ts...>> = true;
template <class T, class = void> struct has_fields : std::false_type {};
template <class T> struct has_fields<T, std::void_t<decltype(Fields<T>::name)>> : std::true_type {};
template <class T> inline constexpr bool has_fields_v = has_fields<T>::value;

// Thin wrapper so we can append raw bytes (msgpack::packer::append_buffer is private) for the few
// places where msgpack-c's own encoder does not match Python's (see pack_float64).
class Packer : public msgpack::packer<msgpack::sbuffer> {
 public:
  explicit Packer(msgpack::sbuffer& sb) : msgpack::packer<msgpack::sbuffer>(sb), sb_(sb) {}
  void write_raw(const char* p, size_t n) { sb_.write(p, n); }
 private:
  msgpack::sbuffer& sb_;
};
using TextVariant = std::variant<std::string, std::vector<ChatMessage>>;

// ---------- out-of-line helpers (message/codec.cpp) ----------
// msgpack-c's pack_double() silently turns integral-valued doubles (1.0) into msgpack ints. Python's
// msgpack never does that, so wire bytes would differ and a strict peer would see int instead of float.
// Always emit a real float64 (0xcb + 8 big-endian bytes).
void pack_float64(Packer& pk, double v);
void pack_int32_tensor(Packer& pk, const std::vector<int32_t>& v);
void pack_chat_message(Packer& pk, const ChatMessage& m);
const msgpack::object& require_field(const msgpack::object_map& m, std::string_view key);
std::string_view type_name_of(const msgpack::object& o);  // reads "__type__"; throws DecodeError
std::vector<int32_t> unpack_int32_tensor(const msgpack::object& o);
ChatMessage unpack_chat_message(const msgpack::object& o);
[[noreturn]] void throw_type_mismatch(const char* want, const msgpack::object& got);

// ---------- encode ----------
template <class T> void pack(Packer& pk, const T& v);

template <class T>
void pack_struct(Packer& pk, const T& v) {
  constexpr auto fields = Fields<T>::get();
  pk.pack_map(static_cast<uint32_t>(std::tuple_size_v<decltype(fields)> + 1));
  pk.pack(std::string_view("__type__"));
  pk.pack(Fields<T>::name);
  std::apply([&](const auto&... f) { ((pk.pack(f.name), pack(pk, v.*(f.ptr))), ...); }, fields);
}

template <class T>
void pack(Packer& pk, const T& v) {
  if constexpr (std::is_same_v<T, bool>) pk.pack(v);
  else if constexpr (std::is_integral_v<T>) pk.pack(static_cast<int64_t>(v));
  else if constexpr (std::is_floating_point_v<T>) pack_float64(pk, static_cast<double>(v));
  else if constexpr (std::is_same_v<T, std::string>) pk.pack(v);
  else if constexpr (std::is_same_v<T, std::vector<int32_t>>) pack_int32_tensor(pk, v);
  else if constexpr (std::is_same_v<T, ChatMessage>) pack_chat_message(pk, v);
  else if constexpr (is_vector_v<T>) {
    pk.pack_array(static_cast<uint32_t>(v.size()));
    for (const auto& e : v) pack(pk, e);
  } else if constexpr (is_variant_v<T>) {
    std::visit([&](const auto& alt) { pack(pk, alt); }, v);
  } else if constexpr (has_fields_v<T>) {
    pack_struct(pk, v);
  } else {
    static_assert(!sizeof(T), "pack: unsupported type");
  }
}

// ---------- decode ----------
template <class T> void unpack(const msgpack::object& o, T& out);

template <class T>
void unpack_struct(const msgpack::object& o, T& out) {
  if (o.type != msgpack::type::MAP) throw_type_mismatch("map", o);
  const auto tn = type_name_of(o);
  if (tn != Fields<T>::name)
    throw DecodeError("expected __type__=" + std::string(Fields<T>::name) + ", got " + std::string(tn));
  const auto& m = o.via.map;
  std::apply([&](const auto&... f) { (unpack(require_field(m, f.name), out.*(f.ptr)), ...); }, Fields<T>::get());
  // Extra keys are ignored (forward compatible); missing keys threw in require_field.
}

// Pick the variant alternative whose class name equals `tn` (polymorphic Batch*Msg::data elements).
template <class V, size_t I = 0>
void unpack_variant_by_type(const msgpack::object& o, V& out, std::string_view tn) {
  if constexpr (I == std::variant_size_v<V>) {
    throw DecodeError("unknown __type__ '" + std::string(tn) + "'");
  } else {
    using Alt = std::variant_alternative_t<I, V>;
    if (Fields<Alt>::name == tn) {
      Alt a{};
      unpack(o, a);
      out = std::move(a);
    } else {
      unpack_variant_by_type<V, I + 1>(o, out, tn);
    }
  }
}

template <class T>
void unpack(const msgpack::object& o, T& out) {
  if constexpr (std::is_same_v<T, bool>) {
    if (o.type != msgpack::type::BOOLEAN) throw_type_mismatch("bool", o);
    out = o.via.boolean;
  } else if constexpr (std::is_integral_v<T>) {
    // Python's msgpack picks the narrowest integer encoding; accept any.
    if (o.type == msgpack::type::POSITIVE_INTEGER) out = static_cast<T>(o.via.u64);
    else if (o.type == msgpack::type::NEGATIVE_INTEGER) out = static_cast<T>(o.via.i64);
    else throw_type_mismatch("int", o);
  } else if constexpr (std::is_floating_point_v<T>) {
    // A Python int is a valid value for a float field (e.g. temperature=1 coming from JSON).
    if (o.type == msgpack::type::FLOAT32 || o.type == msgpack::type::FLOAT64) out = static_cast<T>(o.via.f64);
    else if (o.type == msgpack::type::POSITIVE_INTEGER) out = static_cast<T>(o.via.u64);
    else if (o.type == msgpack::type::NEGATIVE_INTEGER) out = static_cast<T>(o.via.i64);
    else throw_type_mismatch("float", o);
  } else if constexpr (std::is_same_v<T, std::string>) {
    if (o.type != msgpack::type::STR) throw_type_mismatch("str", o);
    out.assign(o.via.str.ptr, o.via.str.size);
  } else if constexpr (std::is_same_v<T, std::vector<int32_t>>) {
    out = unpack_int32_tensor(o);
  } else if constexpr (std::is_same_v<T, ChatMessage>) {
    out = unpack_chat_message(o);
  } else if constexpr (is_vector_v<T>) {
    if (o.type != msgpack::type::ARRAY) throw_type_mismatch("array", o);
    out.clear();
    out.reserve(o.via.array.size);
    for (uint32_t i = 0; i < o.via.array.size; ++i) {
      typename T::value_type e{};
      unpack(o.via.array.ptr[i], e);
      out.push_back(std::move(e));
    }
  } else if constexpr (is_variant_v<T>) {
    if constexpr (std::is_same_v<T, TextVariant>) {
      // TokenizeMsg::text is `str | list[dict[str,str]]`: discriminated by msgpack type, not __type__.
      if (o.type == msgpack::type::STR) { std::string s; unpack(o, s); out = std::move(s); }
      else if (o.type == msgpack::type::ARRAY) { std::vector<ChatMessage> v; unpack(o, v); out = std::move(v); }
      else throw_type_mismatch("str|list", o);
    } else {
      unpack_variant_by_type(o, out, type_name_of(o));
    }
  } else if constexpr (has_fields_v<T>) {
    unpack_struct(o, out);
  } else {
    static_assert(!sizeof(T), "unpack: unsupported type");
  }
}

// ---------- public API ----------
template <class T>
std::string encode(const T& v) {
  msgpack::sbuffer sb;
  Packer pk(sb);
  pack(pk, v);
  return std::string(sb.data(), sb.size());
}

template <class T>
T decode(std::string_view bytes) {
  msgpack::object_handle oh;
  try {
    oh = msgpack::unpack(bytes.data(), bytes.size());
  } catch (const std::exception& e) {
    throw DecodeError(std::string("msgpack: ") + e.what());
  }
  T out{};
  unpack(oh.get(), out);
  return out;
}

}  // namespace minisgl::codec

// ---- field tables for every message type (global scope) ----
MINISGL_FIELDS(minisgl::SamplingParams, "SamplingParams", temperature, top_k, top_p, ignore_eos, max_tokens);
MINISGL_FIELDS_NONE(minisgl::ExitMsg, "ExitMsg");
MINISGL_FIELDS(minisgl::UserMsg, "UserMsg", uid, input_ids, sampling_params);
MINISGL_FIELDS(minisgl::AbortBackendMsg, "AbortBackendMsg", uid);
MINISGL_FIELDS(minisgl::BatchBackendMsg, "BatchBackendMsg", data);
MINISGL_FIELDS(minisgl::DetokenizeMsg, "DetokenizeMsg", uid, next_token, finished);
MINISGL_FIELDS(minisgl::TokenizeMsg, "TokenizeMsg", uid, text, sampling_params);
MINISGL_FIELDS(minisgl::AbortMsg, "AbortMsg", uid);
MINISGL_FIELDS(minisgl::BatchTokenizerMsg, "BatchTokenizerMsg", data);
MINISGL_FIELDS(minisgl::UserReply, "UserReply", uid, incremental_output, finished);
MINISGL_FIELDS(minisgl::BatchFrontendMsg, "BatchFrontendMsg", data);
