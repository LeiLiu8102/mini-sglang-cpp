#pragma once
// Design B from design.md §3.4: an explicit registration Module base instead of torch::nn::Module (full control,
// no deep coupling to libtorch's nn API, maps 1:1 to the original's reflective BaseOP for easy porting).
//
// A model builds its tree of parameters/children in its constructor via register_param()/register_child(); the
// base class can then do named_parameters() / load into them without any reflection magic.
#include <ATen/ATen.h>

#include <string>
#include <utility>
#include <vector>

namespace minisgl {

class Module {
 public:
  virtual ~Module() = default;

  // Every (dotted.name, Tensor&) pair in this subtree, in registration order (deterministic, matches the
  // original's __dict__ iteration order for a freshly constructed object).
  void named_parameters(std::vector<std::pair<std::string, at::Tensor*>>& out, const std::string& prefix = "") const {
    for (auto& [name, t] : params_) out.emplace_back(prefix.empty() ? name : prefix + "." + name, t);
    for (auto& [name, c] : children_) c->named_parameters(out, prefix.empty() ? name : prefix + "." + name);
  }
  std::vector<std::pair<std::string, at::Tensor*>> named_parameters() const {
    std::vector<std::pair<std::string, at::Tensor*>> out;
    named_parameters(out);
    return out;
  }

 protected:
  // `t` must outlive the Module (it is normally a direct member of the subclass). Registration order is
  // preserved: it becomes the order weight loading reports missing/unexpected keys in.
  void register_param(std::string name, at::Tensor* t) { params_.emplace_back(std::move(name), t); }
  void register_child(std::string name, Module* m) { children_.emplace_back(std::move(name), m); }

 private:
  std::vector<std::pair<std::string, at::Tensor*>> params_;
  std::vector<std::pair<std::string, Module*>> children_;
};

// Mirrors the original's OPList (python/minisgl/layers/base.py): a numbered sequence of child modules
// ("0", "1", ... as the dotted-name segment), e.g. the stack of decoder layers.
template <class T>
class ModuleList : public Module {
 public:
  explicit ModuleList(std::vector<std::unique_ptr<T>> items) : items_(std::move(items)) {
    for (size_t i = 0; i < items_.size(); ++i) register_child(std::to_string(i), items_[i].get());
  }
  size_t size() const { return items_.size(); }
  T& operator[](size_t i) { return *items_[i]; }
  const T& operator[](size_t i) const { return *items_[i]; }

 private:
  std::vector<std::unique_ptr<T>> items_;
};

}  // namespace minisgl
