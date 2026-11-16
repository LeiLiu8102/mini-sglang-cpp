// S1: load sgl_kernel common_ops without Python, call rmsnorm via c10 dispatcher.
#include <dlfcn.h>
#include <torch/torch.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : "common_ops.abi3.so";
  int mode = (argc > 2 && std::string(argv[2]) == "now") ? RTLD_NOW : RTLD_LAZY;
  void* h = dlopen(path, mode | RTLD_GLOBAL);
  if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 2; }
  std::printf("dlopen OK (%s)\n", mode == RTLD_NOW ? "RTLD_NOW" : "RTLD_LAZY");

  auto op = c10::Dispatcher::singleton().findSchema({"sgl_kernel::rmsnorm", ""});
  if (!op) { std::fprintf(stderr, "op sgl_kernel::rmsnorm not found\n"); return 3; }
  std::printf("schema: %s\n", toString(op->schema()).c_str());

  auto opts = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat16);
  torch::manual_seed(0);
  auto x = torch::randn({8, 1024}, opts);
  auto w = torch::randn({1024}, opts);
  auto out = torch::empty_like(x);
  double eps = 1e-6;
  // schema: rmsnorm(Tensor! output, Tensor input, Tensor weight, float eps, bool enable_pdl) -> ()
  torch::jit::Stack st;
  st.emplace_back(out); st.emplace_back(x); st.emplace_back(w);
  st.emplace_back(eps); st.emplace_back(false);
  op->callBoxed(&st);
  torch::cuda::synchronize();

  auto xf = x.to(torch::kFloat32);
  auto ref = xf * torch::rsqrt(xf.pow(2).mean(-1, true) + eps) * w.to(torch::kFloat32);
  double err = (out.to(torch::kFloat32) - ref).abs().max().item<double>();
  std::printf("max abs err = %g\n", err);
  std::printf(err < 1e-2 ? "S1 PASS\n" : "S1 FAIL\n");
  return err < 1e-2 ? 0 : 1;
}
