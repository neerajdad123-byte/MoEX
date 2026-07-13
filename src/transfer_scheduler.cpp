// MoEx — TransferScheduler implementation (#9).
#include "moex/transfer_scheduler.h"
#include <cuda_runtime.h>

namespace moex {

TransferScheduler::TransferScheduler() {
    cudaStreamCreate(&copy_stream_);
}
TransferScheduler::~TransferScheduler() {
    if (copy_stream_) cudaStreamDestroy(copy_stream_);
}
void TransferScheduler::prefetch_async(void* dst, const void* src, size_t bytes) {
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, copy_stream_);
}
void TransferScheduler::sync_copy() {
    cudaStreamSynchronize(copy_stream_);
}

}  // namespace moex
