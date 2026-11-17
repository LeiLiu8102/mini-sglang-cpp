#include "minisgl/weights/loader.h"

#include <algorithm>
#include <filesystem>
#include <map>
#include <optional>
#include <regex>
#include <set>

#include "minisgl/common/error.h"
#include "minisgl/core/module.h"
#include "minisgl/weights/safetensors.h"

namespace minisgl {

namespace fs = std::filesystem;

namespace {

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

void load_weights_into(Module& model, const ModelConfig& cfg, const std::string& model_dir, at::TensorOptions opts) {
  // Pass 1: read every file, merge qkv/gate_up groups, land in `out` keyed by the runtime parameter name.
  // The original materialises the same full dict at the Engine level (a dict comprehension over the generator),
  // so this does not exceed its peak memory.
  std::map<std::string, std::map<std::string, at::Tensor>> merge_buf;  // fused_key -> slot -> tensor
  std::map<std::string, at::Tensor> out;

  for (const auto& path : list_safetensors_files(model_dir)) {
    SafeTensorsFile st(path.string());
    for (const auto& info : st.tensors()) {
      std::string name = info.name;
      if (starts_with(name, "vision_tower.") || starts_with(name, "multi_modal_projector.")) continue;
      const std::string kLangPrefix = "language_model.";
      if (starts_with(name, kLangPrefix)) name = name.substr(kLangPrefix.size());

      at::Tensor tensor = read_cpu_tensor(st, info);  // TP=1: no sharding (design.md defers TP to Phase 8)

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
        static const std::regex kExpertPattern(R"(^(.+\.experts)\.(\d+)\.(.+)$)");
        if (std::smatch m; std::regex_match(final_name, m, kExpertPattern))
          throw Error("MoE expert weight stacking is not implemented yet (deferred to a later phase, design.md §5.5): '" +
                      final_name + "'");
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
