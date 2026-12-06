#include "minisgl/weights/loader.h"

#include <algorithm>
#include <filesystem>
#include <map>
#include <optional>
#include <regex>
#include <set>

#include "minisgl/common/div.h"
#include "minisgl/common/error.h"
#include "minisgl/core/module.h"
#include "minisgl/weights/safetensors.h"

namespace minisgl {

namespace fs = std::filesystem;

namespace {

// python/minisgl/models/weight.py's _shard_tensor: extracts rank `r`'s (of `n`) shard of a single checkpoint
// tensor, BEFORE any qkv/gate_up merging. A no-op (returns `value` as-is) when n == 1 or the key matches none
// of the three sharding rules below (norms, biases that aren't part of a sharded projection, etc.).
at::Tensor shard_tensor(const std::string& key, const at::Tensor& value, int64_t r, int64_t n, int64_t num_kv_heads) {
  if (n == 1) return value;
  auto contains = [&](const char* sub) { return key.find(sub) != std::string::npos; };
  const bool split_dim0 =
      contains(".q_proj") || contains(".k_proj") || contains(".v_proj") || contains(".gate_proj") || contains(".up_proj");
  if (split_dim0) {
    const bool is_kv_proj = contains(".k_proj") || contains(".v_proj");
    if (is_kv_proj && num_kv_heads < n) {
      // KV head REPLICATION (design.md Phase 8's div_even(..., allow_replicate=True)): multiple ranks read
      // the SAME kv head slice -- head_idx = r * num_kv_heads / n maps consecutive ranks to the same head
      // whenever n is a multiple of num_kv_heads, matching layers/linear.h's LinearQKVMerged sizing.
      const int64_t head_dim = value.size(0) / num_kv_heads;
      const int64_t head_idx = r * num_kv_heads / n;
      return value.slice(0, head_idx * head_dim, (head_idx + 1) * head_dim).clone();
    }
    return value.chunk(n, 0)[r].clone();
  }
  const bool split_dim1 = contains(".o_proj") || contains(".down_proj");
  if (split_dim1) return value.chunk(n, 1)[r].clone();
  if (contains("lm_head") || contains("embed_tokens")) {
    const int64_t num_embeddings = value.size(0);
    const int64_t per_partition = div_ceil(num_embeddings, n);
    const int64_t start = r * per_partition;
    const int64_t end = std::min(start + per_partition, num_embeddings);
    return value.slice(0, start, end).clone();
  }
  return value;
}

at::ScalarType to_at_dtype(StDType d) {
  switch (d) {
    case StDType::F32: return at::kFloat;
    case StDType::F16: return at::kHalf;
    case StDType::BF16: return at::kBFloat16;
    case StDType::I64: return at::kLong;
    case StDType::I32: return at::kInt;
    case StDType::U8: return at::kByte;
    default: throw Error(std::string("unsupported safetensors dtype '") + st_dtype_name(d) + "'");
  }
}

// Reads one tensor out of the mmap'd file into freshly-owned CPU storage, decoupling its lifetime from the
// mapping (we may hold onto it across other files while a merge group is incomplete).
at::Tensor read_cpu_tensor(const SafeTensorsFile& f, const StTensorInfo& t) {
  auto opts = at::TensorOptions().dtype(to_at_dtype(t.dtype));
  at::Tensor view = at::from_blob(const_cast<void*>(f.data(t)), t.shape, opts);
  return view.clone();
}

// python/minisgl/models/weight.py _MERGE_GROUPS / _SLOT_NAMES.
struct MergeInfo {
  std::string fused_key;
  std::string slot;
  std::vector<std::string> all_slots;
};
std::optional<MergeInfo> merge_info_for(const std::string& key) {
  static const std::vector<std::tuple<std::string, std::string, std::string, std::vector<std::string>>> kGroups = {
      {".q_proj", ".qkv_proj", "q", {"q", "k", "v"}},
      {".k_proj", ".qkv_proj", "k", {"q", "k", "v"}},
      {".v_proj", ".qkv_proj", "v", {"q", "k", "v"}},
      {".gate_proj", ".gate_up_proj", "gate", {"gate", "up"}},
      {".up_proj", ".gate_up_proj", "up", {"gate", "up"}},
  };
  for (auto& [suffix, fused, slot, slots] : kGroups) {
    auto pos = key.find(suffix);
    if (pos != std::string::npos) {
      std::string fused_key = key;
      fused_key.replace(pos, suffix.size(), fused);
      return MergeInfo{fused_key, slot, slots};
    }
  }
  return std::nullopt;
}

bool starts_with(const std::string& s, const std::string& p) { return s.size() >= p.size() && s.compare(0, p.size(), p) == 0; }

// python/minisgl/models/weight.py::_get_expert_stack_info. Matches a (possibly already qkv/gate_up-merged)
// checkpoint key like "...mlp.experts.3.gate_up_proj.weight" -> (packed_key="...mlp.experts.gate_up_proj", idx=3).
std::optional<std::pair<std::string, int64_t>> expert_stack_info_for(const std::string& key) {
  static const std::regex kExpertPattern(R"(^(.+\.experts)\.(\d+)\.(.+)$)");
  std::smatch m;
  if (!std::regex_match(key, m, kExpertPattern)) return std::nullopt;
  std::string packed_name = m[3].str();
  const std::string kWeightSuffix = ".weight";
  if (packed_name.size() >= kWeightSuffix.size() &&
      packed_name.compare(packed_name.size() - kWeightSuffix.size(), kWeightSuffix.size(), kWeightSuffix) == 0)
    packed_name.erase(packed_name.size() - kWeightSuffix.size());
  return std::make_pair(m[1].str() + "." + packed_name, std::stoll(m[2].str()));
}

std::vector<fs::path> list_safetensors_files(const std::string& dir) {
  std::vector<fs::path> files;
  for (auto& e : fs::directory_iterator(dir))
    if (e.path().extension() == ".safetensors") files.push_back(e.path());
  if (files.empty()) throw Error("no .safetensors files found in " + dir);
  std::sort(files.begin(), files.end());  // deterministic order; the original's glob() order is arbitrary but
                                           // irrelevant since results only populate a dict keyed by tensor name
  std::vector<fs::path> without_consolidated;
  for (auto& f : files)
    if (f.filename() != "consolidated.safetensors") without_consolidated.push_back(f);
  return without_consolidated.empty() ? files : without_consolidated;
}

}  // namespace

void load_weights_into(Module& model, const ModelConfig& cfg, const std::string& model_dir, at::TensorOptions opts,
                       TpInfo tp) {
  // Pass 1: read every file, merge qkv/gate_up groups, land in `out` keyed by the runtime parameter name.
  // The original materialises the same full dict at the Engine level (a dict comprehension over the generator),
  // so this does not exceed its peak memory.
  std::map<std::string, std::map<std::string, at::Tensor>> merge_buf;  // fused_key -> slot -> tensor
  std::map<std::string, std::map<int64_t, at::Tensor>> expert_buf;     // packed_key -> expert_idx -> tensor
  std::map<std::string, at::Tensor> out;

  for (const auto& path : list_safetensors_files(model_dir)) {
    SafeTensorsFile st(path.string());
    for (const auto& info : st.tensors()) {
      std::string name = info.name;
      if (starts_with(name, "vision_tower.") || starts_with(name, "multi_modal_projector.")) continue;
      const std::string kLangPrefix = "language_model.";
      if (starts_with(name, kLangPrefix)) name = name.substr(kLangPrefix.size());

      at::Tensor tensor = shard_tensor(name, read_cpu_tensor(st, info), tp.rank, tp.size, cfg.num_kv_heads);

      std::string final_name;
      at::Tensor final_tensor;
      if (auto mi = merge_info_for(name)) {
        auto& slots = merge_buf[mi->fused_key];
        slots[mi->slot] = std::move(tensor);
        if (!std::all_of(mi->all_slots.begin(), mi->all_slots.end(), [&](const std::string& s) { return slots.count(s) != 0; }))
          continue;  // wait for the remaining slots
        std::vector<at::Tensor> parts;
        parts.reserve(mi->all_slots.size());
        for (auto& s : mi->all_slots) parts.push_back(slots.at(s));
        final_tensor = at::cat(parts, 0);
        merge_buf.erase(mi->fused_key);
        final_name = mi->fused_key;
      } else {
        final_name = std::move(name);
        final_tensor = std::move(tensor);
      }

      if (cfg.is_moe()) {
        if (auto ei = expert_stack_info_for(final_name)) {
          auto& [packed_key, expert_idx] = *ei;
          auto& slots = expert_buf[packed_key];
          slots[expert_idx] = std::move(final_tensor);
          if (static_cast<int64_t>(slots.size()) != cfg.num_experts) continue;  // wait for the remaining experts
          std::vector<at::Tensor> parts;
          parts.reserve(slots.size());
          for (int64_t e = 0; e < cfg.num_experts; ++e) parts.push_back(slots.at(e));
          expert_buf.erase(packed_key);
          if (out.count(packed_key)) throw Error("duplicate checkpoint key after merging: '" + packed_key + "'");
          out.emplace(packed_key, at::stack(parts, 0));
          continue;
        }
      }
      if (out.count(final_name)) throw Error("duplicate checkpoint key after merging: '" + final_name + "'");
      out.emplace(std::move(final_name), std::move(final_tensor));
    }
  }
  if (!merge_buf.empty()) {
    std::string keys;
    for (auto& [k, _] : merge_buf) keys += (keys.empty() ? "" : ", ") + k;
    throw Error("incomplete merge groups in checkpoint: " + keys);
  }
  if (!expert_buf.empty()) {
    std::string keys;
    for (auto& [k, _] : expert_buf) keys += (keys.empty() ? "" : ", ") + k;
    throw Error("incomplete expert tensors in checkpoint: " + keys);
  }

  // python's ParallelLMHead.load_state_dict: when tie_word_embeddings is set, LMHead registers no parameter
  // of its own (embedding.cpp), but some checkpoints still SHIP an "lm_head.weight"/"lm_head.bias" tensor
  // anyway (redundant with the tied embed_tokens) -- python explicitly pops and discards it; without the same
  // here, it would fail pass 2's "unexpected checkpoint tensor" check below.
  if (cfg.tie_word_embeddings) {
    out.erase("lm_head.weight");
    out.erase("lm_head.bias");
  }

  // Pass 2: copy into the model's registered parameters (design.md §3.4 "one allocation" rule: the destination
  // tensors already exist; this is a plain copy_, no further allocation beyond what pass 1 needed).
  std::set<std::string> consumed;
  for (auto& [pname, ptr] : model.named_parameters()) {
    auto it = out.find(pname);
    if (it == out.end()) throw Error("missing checkpoint tensor for parameter '" + pname + "'");
    if (it->second.sizes() != ptr->sizes()) {
      auto fmt = [](at::IntArrayRef s) {
        std::string out = "[";
        for (size_t i = 0; i < s.size(); ++i) out += (i ? ", " : "") + std::to_string(s[i]);
        return out + "]";
      };
      throw Error("shape mismatch for '" + pname + "': checkpoint has " + fmt(it->second.sizes()) + ", model expects " +
                  fmt(ptr->sizes()));
    }
    ptr->copy_(it->second);
    consumed.insert(pname);
  }
  if (consumed.size() != out.size()) {
    std::string extra;
    for (auto& [k, _] : out)
      if (!consumed.count(k)) extra += (extra.empty() ? "" : ", ") + k;
    throw Error("unexpected checkpoint tensors (no matching model parameter): " + extra);
  }
  (void)opts;  // dtype/device conversion happens in copy_() via the destination tensor's own options
}

}  // namespace minisgl
