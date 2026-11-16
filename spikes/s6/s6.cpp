// S6: capture {y = x*2; allreduce(y); y += 1} into a CUDA graph on each rank, replay with new inputs.
#include <torch/torch.h>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdio>

int main(int argc, char** argv) {
  int rank = std::atoi(argv[1]), world = std::atoi(argv[2]);
  c10::cuda::set_device(rank);
  c10d::TCPStoreOptions o; o.port = 29534; o.isServer = (rank == 0); o.numWorkers = world; o.waitWorkers = true;
  auto store = c10::make_intrusive<c10d::TCPStore>("127.0.0.1", o);
  auto pg = c10::make_intrusive<c10d::ProcessGroupNCCL>(
      c10::make_intrusive<c10d::PrefixStore>("nccl", store), rank, world,
      c10::make_intrusive<c10d::ProcessGroupNCCL::Options>());

  auto opts = torch::TensorOptions().device(torch::kCUDA, rank).dtype(torch::kFloat32);
  auto x = torch::zeros({4096}, opts);  // static input buffer
  auto y = torch::empty({4096}, opts);  // static output buffer

  auto body = [&] {
    y.copy_(x * 2);
    std::vector<at::Tensor> v{y};
    pg->allreduce(v)->wait();   // on capture, wait() must not block the host
    y.add_(1);
  };

  // warmup (initialises NCCL comm on the *same* stream we will capture on)
  auto side = c10::cuda::getStreamFromPool();
  {
    c10::cuda::CUDAStreamGuard g(side);
    for (int i = 0; i < 3; ++i) body();
  }
  side.synchronize();

  at::cuda::CUDAGraph graph;
  {
    c10::cuda::CUDAStreamGuard g(side);
    graph.capture_begin();
    body();
    graph.capture_end();
  }
  std::printf("rank %d: captured\n", rank);

  bool ok = true;
  for (int it = 1; it <= 5; ++it) {
    x.fill_((float)(rank + it));   // new data into the static buffer
    graph.replay();
    torch::cuda::synchronize();
    float sum = 0; for (int r = 0; r < world; ++r) sum += (r + it);
    float expect = sum * 2 + 1;
    float got = y[0].item<float>();
    if (got != expect || y[4095].item<float>() != expect) { ok = false; std::printf("rank %d it %d: got %g want %g\n", rank, it, got, expect); }
  }
  std::printf("rank %d: replay %s\n", rank, ok ? "OK" : "FAIL");
  graph.reset();   // destroy graph before the PG (design rule)
  pg = nullptr;
  return ok ? 0 : 1;
}
