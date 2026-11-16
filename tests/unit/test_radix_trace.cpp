// Replays traces generated from the ORIGINAL Python RadixPrefixCache (tools/gen_radix_trace.py) and compares
// the result of every operation plus the ENTIRE tree after every operation.
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>

#include "minisgl/radix/radix_cache.h"

using namespace minisgl;
using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

// Canonical dump identical in shape to the Python `dump`: [key, value, ref_count, [children sorted by first page]]
json dump(const RadixNode& n, bool root) {
  json ch = json::array();
  for (const auto& [_, c] : n.children) ch.push_back(dump(*c, false));  // std::map => sorted by page key
  return json::array({root ? json::array() : json(n.key), root ? json::array() : json(n.value), n.ref_count, ch});
}

template <class T>
std::vector<T> as_vec(const json& j) { return j.get<std::vector<T>>(); }

void replay(const fs::path& file) {
  json trace = json::parse(std::ifstream(file));
  const int page_size = trace["page_size"];
  RadixPrefixCache cache(page_size);
  std::map<int, CacheHandlePtr> handles;  // hid -> handle
  int step = 0;
  for (const json& op : trace["ops"]) {
    const std::string kind = op["op"];
    SCOPED_TRACE(file.filename().string() + " step " + std::to_string(step) + " op=" + kind);
    if (kind == "insert") {
      auto r = cache.insert_prefix(as_vec<TokenId>(op["ids"]), as_vec<SlotIdx>(op["slots"]));
      ASSERT_EQ(r.cached_len, op["cached_len"].get<int64_t>());
      ASSERT_EQ(r.handle->cached_len(), op["handle_len"].get<int64_t>());
      handles[op["hid"]] = r.handle;
    } else if (kind == "match") {
      auto m = cache.match_prefix(as_vec<TokenId>(op["ids"]));
      ASSERT_EQ(m.handle->cached_len(), op["handle_len"].get<int64_t>());
      std::vector<SlotIdx> got;
      m.handle->matched_indices(got);
      ASSERT_EQ(got, as_vec<SlotIdx>(op["matched"]));
      handles[op["hid"]] = m.handle;
    } else if (kind == "lock" || kind == "unlock") {
      cache.lock_handle(*handles.at(op["hid"]), kind == "unlock");
    } else if (kind == "evict") {
      auto freed = cache.evict(op["size"]);
      auto expect = as_vec<SlotIdx>(op["freed"]);
      // Python orders by wall-clock timestamp, we by logical clock: compare as SETS (documented deviation).
      ASSERT_EQ(std::set<SlotIdx>(freed.begin(), freed.end()), std::set<SlotIdx>(expect.begin(), expect.end()));
      ASSERT_EQ(freed.size(), expect.size());
      // evict invalidates exactly the handles that were NOT locked. Forget them so that a generator bug that
      // reuses one crashes here (std::map::at) instead of silently reading freed memory.
      for (int hid : op["dropped"]) handles.erase(hid);
    }
    const auto si = cache.size_info();
    ASSERT_EQ(si.evictable_size, op["evictable"].get<int64_t>());
    ASSERT_EQ(si.protected_size, op["protected"].get<int64_t>());
    ASSERT_NO_FATAL_FAILURE(cache.check_integrity());
    ASSERT_EQ(dump(cache.root(), true), op["tree"]) << "tree structure diverged from the Python original";
    ++step;
  }
}

}  // namespace

TEST(RadixTrace, ReplayAllTraces) {
  // MINISGL_TRACE_DIR lets a developer point at a larger, uncommitted set of traces generated with tools/gen_*_trace.py.
  const char* override_dir = std::getenv("MINISGL_TRACE_DIR");
  const fs::path dir = override_dir ? fs::path(override_dir) : fs::path(MINISGL_GOLDEN_DIR) / "radix";
  int n = 0;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.path().extension() != ".json") continue;
    replay(e.path());
    ++n;
  }
  EXPECT_GE(n, 1) << "no traces found in " << dir;
}
