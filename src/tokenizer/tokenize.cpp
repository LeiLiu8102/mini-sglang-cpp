#include "minisgl/tokenizer/tokenize.h"

#include <minja/chat-template.hpp>
#include <nlohmann/json.hpp>
#include <tokenizers_cpp.h>

#include <fstream>
#include <sstream>

#include "minisgl/common/error.h"

namespace minisgl {

namespace {
std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw Error("TokenizeManager: cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
}  // namespace

TokenizeManager::TokenizeManager(const std::string& snapshot_dir) {
  tok_ = tokenizers::Tokenizer::FromBlobJSON(read_file(snapshot_dir + "/tokenizer.json"));

  nlohmann::json cfg = nlohmann::json::parse(read_file(snapshot_dir + "/tokenizer_config.json"));

  // tokenizer_config.json's token fields are either a plain string or {"content": "...", ...} (AddedToken
  // dict form); only `content` matters here (matches HF's own AddedToken.content field name).
  auto token_str = [](const nlohmann::json& v) -> std::string {
    if (v.is_null()) return "";
    if (v.is_string()) return v.get<std::string>();
    return v.value("content", "");
  };
  const std::string bos_token = cfg.contains("bos_token") ? token_str(cfg["bos_token"]) : "";
  const std::string eos_token = cfg.contains("eos_token") ? token_str(cfg["eos_token"]) : "";
  if (!eos_token.empty()) eos_token_id_ = tok_->TokenToId(eos_token);
  if (!bos_token.empty()) bos_token_id_ = tok_->TokenToId(bos_token);

  std::string chat_template_src;
  if (cfg.contains("chat_template") && cfg["chat_template"].is_string()) {
    chat_template_src = cfg["chat_template"].get<std::string>();
  } else {
    // Mistral fallback: some snapshots keep the template in a sibling chat_template.json instead of
    // tokenizer_config.json (python/minisgl/utils/hf.py::load_tokenizer). Unlike the Python original (which
    // silently swallows a missing file via `except Exception: pass`), a totally absent template is a startup
    // Error here -- see this class's header comment.
    std::ifstream f(snapshot_dir + "/chat_template.json", std::ios::binary);
    if (f) {
      std::ostringstream ss;
      ss << f.rdbuf();
      nlohmann::json ct = nlohmann::json::parse(ss.str());
      if (ct.contains("chat_template") && ct["chat_template"].is_string()) {
        chat_template_src = ct["chat_template"].get<std::string>();
      }
    }
  }
  if (chat_template_src.empty()) {
    throw Error("TokenizeManager: no chat_template found in tokenizer_config.json or chat_template.json under " +
                snapshot_dir);
  }
  chat_template_ = std::make_unique<minja::chat_template>(chat_template_src, bos_token, eos_token);
}

TokenizeManager::~TokenizeManager() = default;

std::string TokenizeManager::render_chat_template(const std::vector<ChatMessage>& messages) const {
  nlohmann::ordered_json json_messages = nlohmann::ordered_json::array();
  for (const auto& msg : messages) {
    nlohmann::ordered_json m;
    for (const auto& [k, v] : msg) m[k] = v;
    json_messages.push_back(std::move(m));
  }
  minja::chat_template_inputs inputs;
  inputs.messages = std::move(json_messages);
  inputs.add_generation_prompt = true;
  // apply_polyfills=false: matches transformers.apply_chat_template's raw Jinja render exactly (no
  // minja-added normalization) -- verified byte-for-byte against all 4 target model families before this file
  // was written (see docs/design.md §9 Phase 4... Phase 5 commit message for the diff results).
  minja::chat_template_options opts;
  opts.apply_polyfills = false;
  return chat_template_->apply(inputs, opts);
}

std::vector<std::vector<TokenId>> TokenizeManager::tokenize(const std::vector<TokenizeMsg>& msgs) {
  std::vector<std::vector<TokenId>> results;
  results.reserve(msgs.size());
  for (const auto& msg : msgs) {
    std::string prompt;
    if (const auto* chat = std::get_if<std::vector<ChatMessage>>(&msg.text)) {
      prompt = render_chat_template(*chat);
    } else {
      prompt = std::get<std::string>(msg.text);
    }
    std::vector<TokenId> ids = tok_->Encode(prompt);
    if (bos_token_id_ != -1) ids.insert(ids.begin(), bos_token_id_);
    results.push_back(std::move(ids));
  }
  return results;
}

}  // namespace minisgl
