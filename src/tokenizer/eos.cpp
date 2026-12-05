#include "minisgl/tokenizer/eos.h"

#include <nlohmann/json.hpp>
#include <tokenizers_cpp.h>

#include <fstream>
#include <sstream>

#include "minisgl/common/error.h"

namespace minisgl {

namespace {
std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw Error("resolve_eos_token_id: cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
}  // namespace

TokenId resolve_eos_token_id(const std::string& snapshot_dir) {
  auto tok = tokenizers::Tokenizer::FromBlobJSON(read_file(snapshot_dir + "/tokenizer.json"));
  nlohmann::json cfg = nlohmann::json::parse(read_file(snapshot_dir + "/tokenizer_config.json"));
  if (!cfg.contains("eos_token")) return -1;

  // Same AddedToken-dict-or-plain-string handling as TokenizeManager's constructor (tokenize.cpp).
  const nlohmann::json& v = cfg["eos_token"];
  std::string eos_token;
  if (v.is_string()) eos_token = v.get<std::string>();
  else if (!v.is_null()) eos_token = v.value("content", "");
  if (eos_token.empty()) return -1;

  return tok->TokenToId(eos_token);
}

}  // namespace minisgl
