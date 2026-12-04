#pragma once
// python/minisgl/tokenizer/tokenize.py::TokenizeManager + python/minisgl/utils/hf.py::load_tokenizer, ported
// (design.md §6.5). Owns a tokenizers::Tokenizer (HF tokenizer.json) and a minja chat_template for rendering
// `TokenizeMsg::text`'s List[ChatMessage] variant into a prompt string before encoding.
#include <memory>
#include <string>
#include <vector>

#include "minisgl/message/types.h"
#include "minisgl/radix/prefix_cache.h"  // TokenId

namespace tokenizers {
class Tokenizer;
}
namespace minja {
class chat_template;
}

namespace minisgl {

// Loads tokenizer.json + tokenizer_config.json from `snapshot_dir` (a local HF snapshot directory -- this
// mirrors load_tokenizer(model_path)'s AutoTokenizer.from_pretrained, minus the from-hub-id case: by the time
// this runs, Phase 3's weight loader has already resolved the model to a local directory). Mistral's
// chat_template.json fallback (hf.py's exception-swallowing `except Exception: pass`) is NOT replicated as
// silent -- missing BOTH tokenizer_config.json's chat_template AND chat_template.json is a startup Error, since
// a chat-style request with no template to render it is not a recoverable runtime condition.
//
// Double-BOS trap (design.md §6.5): Python's `tokenizer.encode(prompt)` defaults to add_special_tokens=True,
// which for every target model's tokenizer.json runs a TemplateProcessing post-processor that prepends
// bos_token -- on TOP OF the chat-template-rendered text, which (for Llama-3/Mistral) already starts with the
// literal BOS string. The result genuinely has two BOS tokens; this is Python's real behavior, not a bug the
// port should "fix". tokenizers-cpp's base `Tokenizer::Encode` interface hardcodes add_special_tokens=false
// (the 2-arg overload that takes it isn't exposed through the abstract base), so `tokenize()` replicates the
// TemplateProcessing "single" case manually: prepend bos_token_id_ when the tokenizer config has one.
// Verified byte-for-byte against all 4 target model families' token ids (tests/unit/test_chat_template.cpp).
class TokenizeManager {
 public:
  explicit TokenizeManager(const std::string& snapshot_dir);
  ~TokenizeManager();
  TokenizeManager(TokenizeManager&&) = delete;

  TokenId eos_token_id() const { return eos_token_id_; }
  // Shared with DetokenizeManager by the tokenizer worker process (python/minisgl/tokenizer/server.py's
  // tokenize_worker constructs exactly one tokenizer and hands it to both managers).
  tokenizers::Tokenizer& tokenizer() { return *tok_; }

  // One result per TokenizeMsg, in order (matches Python's per-message loop; design.md §6.5 notes batching is a
  // TODO upstream too, not something this port needs to add).
  std::vector<std::vector<TokenId>> tokenize(const std::vector<TokenizeMsg>& msgs);

 private:
  std::string render_chat_template(const std::vector<ChatMessage>& messages) const;

  std::unique_ptr<tokenizers::Tokenizer> tok_;
  std::unique_ptr<minja::chat_template> chat_template_;
  TokenId eos_token_id_ = -1;
  TokenId bos_token_id_ = -1;  // -1 when the tokenizer has no bos_token (e.g. Qwen)
};

}  // namespace minisgl
