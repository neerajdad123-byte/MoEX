// MoEx — TransferScheduler (#9)
// Owns the pinnded-host -> VRAM DMA via cudaMemcpyAsync on a COPY
// stream, so expert prefetch OVERLAPS compute (COMPUTE stream). On a
// predicting miss, compute STALLS (waits on the COPY stream) -- we
// never substitute (#5/#7 reframes).
//
// Phase A: a thin-but-real loader. Phase B adds batch prefetch
// coalescing across the in-flight batch (#7 dual-load: prefetch pred +
// runner-up via overlapped DMA, execute one).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace moex {

class TransferScheduler {
public:
    TransferScheduler();
    ~TransferScheduler();

    // Issue an async DMA of `bytes` from pinned `src` to VRAM `dst`
    // on the COPY stream (non-blocking w.r.t. COMPUTE).
    void prefetch_async(void* dst, const void* src, size_t bytes);

    // Block the host until the COPY stream drains (used when we MUST
    // have the data before the GEMM -- the stall-on-miss path).
    void sync_copy();

    cudaStream_t copy_stream() const { return copy_stream_; }

private:
    cudaStream_t copy_stream_ = nullptr;
};

}  // namespace moex
