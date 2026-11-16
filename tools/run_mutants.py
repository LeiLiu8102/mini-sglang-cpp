#!/usr/bin/env python3
"""Run a list of mutants through tools/mutate.sh.  usage: run_mutants.py <suite> [--no-integrity]
Each mutant is (name, file, old, new). `--no-integrity` is not handled here; build a variant test binary instead.
"""
import subprocess, sys

RADIX = "src/radix/radix_cache.cpp"
RADIX_MUTANTS = [
    ("split drops ref_count inheritance", RADIX, "fresh->ref_count = node->ref_count;", "fresh->ref_count = 0;"),
    ("evict does not cascade to parent", RADIX,
     "if (parent->is_leaf() && parent->ref_count == 0 && !parent->is_root()) heap.push(parent);", ""),
    ("walk forgets align_down", RADIX, "match_len = match_len / page_size_ * page_size_;  // align_down", ""),
    ("insert takes wrong slot range", RADIX,
     "fresh->value.assign(indices.begin() + prefix_len, indices.end());",
     "fresh->value.assign(indices.begin(), indices.end() - prefix_len);"),
    ("evict newest first", RADIX,
     "return a->timestamp != b->timestamp ? a->timestamp > b->timestamp : a->uid > b->uid;",
     "return a->timestamp != b->timestamp ? a->timestamp < b->timestamp : a->uid < b->uid;"),
    ("evict forgets to subtract evictable_size", RADIX, "    evictable_size_ -= node->length();\n    RadixNode* parent", "    RadixNode* parent"),
    ("insert forgets evictable_size", RADIX, "    evictable_size_ += raw->length();\n", ""),
    ("match returns off-by-one length", RADIX, "return {std::make_shared<RadixHandle>(prefix_len, node)};\n}\n\nInsertResult",
     "return {std::make_shared<RadixHandle>(prefix_len > 0 ? prefix_len - 1 : 0, node)};\n}\n\nInsertResult"),
]

MGR = "src/sched_core/managers.cpp"
SCHED_MUTANTS = [
    ("allocate takes from the back", MGR,
     "std::vector<SlotIdx> out(free_slots_.begin(), free_slots_.begin() + needed_pages);\n  free_slots_.erase(free_slots_.begin(), free_slots_.begin() + needed_pages);",
     "std::vector<SlotIdx> out(free_slots_.end() - needed_pages, free_slots_.end());\n  free_slots_.erase(free_slots_.end() - needed_pages, free_slots_.end());"),
    ("table manager FIFO instead of LIFO", MGR, "int32_t s = free_.back();\n  free_.pop_back();", "int32_t s = free_.front();\n  free_.erase(free_.begin());"),
    ("evict amount not scaled by page_size", MGR, "prefix_cache_->evict((needed_pages - free_pages) * page_size_)", "prefix_cache_->evict(needed_pages - free_pages)"),
    ("evicted pages not strided", MGR, "i += static_cast<size_t>(page_size_)) free_slots_.push_back(evicted[i]);", "i += 1) free_slots_.push_back(evicted[i]);"),
    ("match includes the last token", MGR, "static_cast<size_t>(input_len - 1)));", "static_cast<size_t>(input_len)));"),
    ("lock not re-checked after locking", MGR,
     "    if (estimated_len + reserved_size > cache.available_size()) {\n      cache.unlock(*handle);\n      return std::nullopt;\n    }\n", ""),
    ("cache_req forgets to free the duplicated part", MGR,
     "free_tokens(row + old_handle->cached_len(), result.cached_len - old_handle->cached_len());", ""),
    ("cache_req never frees the tail when finished", MGR,
     "free_tokens(row + result.handle->cached_len(), req.cached_len - result.handle->cached_len());", ""),
    ("cache_req unlocks old handle too early (before insert)", MGR,
     "auto result = prefix_cache_->insert_prefix(insert_ids, page_indices);\n  unlock(*old_handle);  // only now: all operations that needed the old handle are done",
     "unlock(*old_handle);\n  auto result = prefix_cache_->insert_prefix(insert_ids, page_indices);"),
    ("unfinished req keeps old handle", MGR, "req.cache_handle = result.handle;\n    lock(*req.cache_handle);", "lock(*result.handle);"),
    ("decode keeps non-decodable reqs", MGR, "it = (*it)->can_decode() ? std::next(it) : running_.erase(it);", "it = std::next(it);"),
    ("inflight forgets the reserved page", MGR, "int64_t reserved = static_cast<int64_t>(page_size_ - 1) * static_cast<int64_t>(running_.size());", "int64_t reserved = 0;"),
    ("prefill ignores token budget", MGR, "const int64_t chunk_size = std::min(token_budget, remain_len);", "const int64_t chunk_size = remain_len;"),
    ("chunked requests dropped from pending", MGR, "pending.chunked_req = req;\n      chunked_list.push_back(pending);", "chunked_list.push_back(pending);"),
    ("pending order: untouched tail first", MGR,
     "std::vector<PendingReq> next = std::move(chunked_list);\n  for (size_t i = reqs.size(); i < pending_.size(); ++i) next.push_back(std::move(pending_[i]));",
     "std::vector<PendingReq> next;\n  for (size_t i = reqs.size(); i < pending_.size(); ++i) next.push_back(std::move(pending_[i]));\n  for (auto& c : chunked_list) next.push_back(std::move(c));"),
    ("cached prefix not seeded in page_table", MGR,
     "for (int64_t i = 0; i < cached_len; ++i) table.page_table().at(table_idx, i) = matched[static_cast<size_t>(i)];", ""),
    ("lazy free applied immediately", MGR, "if (lazy_) lazy_->push_back(indices[i]);\n    else free_slots_.push_back(indices[i]);", "free_slots_.push_back(indices[i]);"),
]

ST = "src/weights/safetensors.cpp"
CFG = "src/models/config.cpp"
IO_MUTANTS = [
    ("st: header length not bounded by file size", ST, "if (n > file_size - 8) throw Error(", "if (false) throw Error("),
    ("st: data range end not checked against file", ST, "if (t.begin > t.end || t.end > data_size)", "if (t.begin > t.end)"),
    ("st: begin<=end not checked", ST, "if (t.begin > t.end || t.end > data_size)", "if (t.end > data_size)"),
    ("st: shape/byte-range mismatch accepted", ST, "if (expect != t.end - t.begin)", "if (false)"),
    ("st: numel overflow not detected", ST, "if (__builtin_mul_overflow(n, d, &n)) return std::nullopt;", "n *= d;"),
    ("st: overlap check removed", ST, "if (out[i].begin < out[i - 1].end)", "if (false)"),
    ("st: unknown dtype accepted", ST, "if (t.dtype == StDType::Unknown) throw Error(", "if (false) throw Error("),
    ("st: negative dim accepted", ST, "if (d < 0) throw Error(", "if (false) throw Error("),
    ("cfg: rope_theta from rope_scaling ignored", CFG, 'else if (j.contains("rope_scaling") && j["rope_scaling"].is_object() && j["rope_scaling"].contains("rope_theta"))', 'else if (false)'),
    ("cfg: top-level rope_theta not inherited from wrapper", CFG, 'for (const char* k : {"architectures", "rope_theta", "rope_scaling"})', 'for (const char* k : {"architectures", "rope_scaling"})'),
    ("cfg: head_dim not derived", CFG, "c.hidden_size / c.num_qo_heads;", "0;"),
    ("cfg: kv heads default wrong", CFG, 'get_or<int64_t>(j, "num_key_value_heads", c.num_qo_heads)', 'get_or<int64_t>(j, "num_key_value_heads", 1)'),
    ("cfg: unsupported rope accepted", CFG, 'if (r.rope_type != "default" && r.rope_type != "llama3" && r.rope_type != "yarn")', 'if (false)'),
    ("cfg: moe expert count key ignored", CFG, 'get_or<int64_t>(j, "num_local_experts", get_or<int64_t>(j, "num_experts", 0))', '0'),
]

MUTANTS = {
  "io": (["build/tests/unit/test_safetensors", "build/tests/unit/test_model_config"], IO_MUTANTS),
  "sched": (["build/tests/unit/test_sched_trace", "build/tests/unit/test_sched_core"], SCHED_MUTANTS),
  "radix_property": (["build/tests/unit/test_radix"], RADIX_MUTANTS),
  "radix": (["build/tests/unit/test_radix_trace"], [
    ("split drops ref_count inheritance", RADIX, "fresh->ref_count = node->ref_count;", "fresh->ref_count = 0;"),
    ("evict does not cascade to parent", RADIX,
     "if (parent->is_leaf() && parent->ref_count == 0 && !parent->is_root()) heap.push(parent);", ""),
    ("walk forgets align_down", RADIX, "match_len = match_len / page_size_ * page_size_;  // align_down", ""),
    ("lock/unlock never walk the path", RADIX,
     "for (; !node->is_root(); node = node->parent) {\n      if (node->ref_count == 0) {",
     "for (; node && false; node = node->parent) {\n      if (node->ref_count == 0) {"),
    ("evict newest first", RADIX,
     "return a->timestamp != b->timestamp ? a->timestamp > b->timestamp : a->uid > b->uid;",
     "return a->timestamp != b->timestamp ? a->timestamp < b->timestamp : a->uid < b->uid;"),
    ("insert takes wrong slot range", RADIX,
     "fresh->value.assign(indices.begin() + prefix_len, indices.end());",
     "fresh->value.assign(indices.begin(), indices.end() - prefix_len);"),
    ("split forgets to copy timestamp", RADIX, "fresh->timestamp = node->timestamp;  // original: RadixTreeNode(key_fn, self.timestamp)", ""),
    ("walk skips timestamp refresh on full match", RADIX,
     "    node->timestamp = tic;\n  }\n  return {node, prefix_len};", "  }\n  return {node, prefix_len};"),
    ("tie-break by uid reversed", RADIX, ": a->uid > b->uid;", ": a->uid < b->uid;"),
  ]),
}

def main():
    suite = sys.argv[1]
    binaries, muts = MUTANTS[suite]
    binaries = [binaries] if isinstance(binaries, str) else binaries
    survived = []
    for name, f, old, new in muts:
        killed_by = []
        for b in binaries:
            r = subprocess.run(["tools/mutate.sh", name, b, f, old, new], capture_output=True, text=True)
            out = (r.stdout or r.stderr).strip()
            if "KILLED" in out: killed_by.append(b.rsplit("/", 1)[-1])
            elif "BUILD FAILED" in out or "PATTERN NOT FOUND" in out:
                print(out); killed_by = None; break
        if killed_by is None:
            survived.append(name + " (BAD MUTANT)")
        elif killed_by:
            print(f"[{name}] KILLED by {', '.join(killed_by)}")
        else:
            print(f"[{name}] SURVIVED all of: {[b.rsplit('/',1)[-1] for b in binaries]}")
            survived.append(name)
    subprocess.run(["cmake", "--build", "build", "-j8"], capture_output=True)  # always leave a clean build
    print(f"\n{len(muts) - len(survived)}/{len(muts)} killed; survivors: {survived or 'none'}")

main()
