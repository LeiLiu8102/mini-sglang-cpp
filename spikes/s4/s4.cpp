// S4: c10d from C++: TCPStore + ProcessGroupNCCL allreduce; probe ProcessGroupGloo; time store barrier.
#include <torch/torch.h>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>
#include <c10/cuda/CUDAFunctions.h>
#include <chrono>
#include <cstdio>
// NOTE: ProcessGroupGloo.hpp is unusable: it includes <gloo/algorithm.h>, which the pip torch wheel does not ship.

int main(int argc, char** argv) {
  int rank = std::atoi(argv[1]), world = std::atoi(argv[2]);
  c10::cuda::set_device(rank);
  c10d::TCPStoreOptions o; o.port = 29533; o.isServer = (rank == 0); o.numWorkers = world; o.waitWorkers = true;
  auto store = c10::make_intrusive<c10d::TCPStore>("127.0.0.1", o);

  auto opts = c10::make_intrusive<c10d::ProcessGroupNCCL::Options>();
  auto pg = c10::make_intrusive<c10d::ProcessGroupNCCL>(
      c10::make_intrusive<c10d::PrefixStore>("nccl", store), rank, world, opts);
  auto t = torch::full({1024}, (float)(rank + 1), torch::TensorOptions().device(torch::kCUDA, rank));
  std::vector<at::Tensor> v{t};
  pg->allreduce(v)->wait();
  torch::cuda::synchronize();
  float expect = world * (world + 1) / 2.0f;
  bool ok = t[0].item<float>() == expect && t[1023].item<float>() == expect;
  std::printf("rank %d: NCCL allreduce %s (got %g want %g)\n", rank, ok ? "OK" : "FAIL", t[0].item<float>(), expect);

  // store-based barrier latency (the fallback CpuComm idea)
  auto t0 = std::chrono::steady_clock::now();
  int N = 300;
  for (int i = 0; i < N; ++i) {
    std::string k = "bar" + std::to_string(i);
    store->add(k, 1);
    while (store->add(k, 0) < world) {}
  }
  double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
  if (rank == 0) std::printf("TCPStore add-barrier avg %.1f us\n", us);
  return ok ? 0 : 1;
}
