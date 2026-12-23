#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 128
#endif

#ifndef BATCH_SIZE
#define BATCH_SIZE 1024
#endif

static_assert(BLOCK_SIZE % 32 == 0, "BLOCK_SIZE must be a multiple of 32");

constexpr int INF = (1 << 30) - 1;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int WARPS_PER_BLOCK = BLOCK_SIZE / 32;

struct RawEdge {
    int src;
    int dst;
    int weight;
};

struct alignas(4) Edge {
    uint16_t dst;
    uint16_t weight;
};

// test and set flags
__device__ __forceinline__ bool smem_bit_test_and_set(unsigned int* __restrict__ flags, int vertex) {
    const int word = vertex >> 5;
    const unsigned int mask = 1u << (vertex & 31);
    const unsigned int old = atomicOr(&flags[word], mask);
    return (old & mask) == 0;
}

// clear flags
__device__ __forceinline__ void smem_bit_clear(unsigned int* __restrict__ flags, int vertex) {
    const int word = vertex >> 5;
    const unsigned int mask = 1u << (vertex & 31);
    atomicAnd(&flags[word], ~mask);
}

// Warp-aggregated 
__device__ __forceinline__ void warp_append_u16(
    uint16_t* __restrict__ queue,
    unsigned int* __restrict__ queue_count,
    uint16_t vertex,
    bool valid)
{
    // collect 32 threads in a warp
    const unsigned int mask = __ballot_sync(FULL_MASK, valid);
    if (mask == 0) return;

    const int lane = threadIdx.x & 31;
    const int leader = __ffs(mask) - 1;
    unsigned int base = 0;

    // only one thread to get base index from queue
    if (lane == leader) {
        base = atomicAdd(queue_count, __popc(mask));
    }

    // broad cast base index to threads in warp
    // each thread write result
    base = __shfl_sync(FULL_MASK, base, leader);
    const unsigned int rank = __popc(mask & ((1u << lane) - 1u));

    if (valid) {
        queue[base + rank] = vertex;
    }
}

// edge relax
template <bool LIGHT, bool HAS_HEAVY, int SUBWARP_SZ>
__device__ __forceinline__ void block_expand_worklist(
    const uint16_t* __restrict__ queue,
    unsigned int count,
    const int* __restrict__ row_ptr,
    const Edge* __restrict__ edges,
    int* __restrict__ dist_row,
    int delta,
    int cur_b,
    int* __restrict__ next_b_ptr,
    unsigned int* __restrict__ in_frontier_cur,
    unsigned int* __restrict__ in_frontier_next,
    unsigned int* __restrict__ in_bucket,
    unsigned int* __restrict__ in_pending,
    uint16_t* __restrict__ next_frontier,
    unsigned int* __restrict__ next_frontier_count,
    uint16_t* __restrict__ bucket_vertices,
    unsigned int* __restrict__ bucket_count,
    uint16_t* __restrict__ pending,
    unsigned int* __restrict__ pending_count)
{
    constexpr int VERTICES_PER_WARP = 32 / SUBWARP_SZ;

    const int lane = threadIdx.x & 31;              // idx in warp
    const int warp_in_block = threadIdx.x >> 5;     // warp_in_block
    const int group_id = lane / SUBWARP_SZ;         // which subwarp
    const int sub_lane = lane & (SUBWARP_SZ - 1);   // idx in subwarp

    const unsigned int block_warp_stride = WARPS_PER_BLOCK * VERTICES_PER_WARP;
    const int b_low = cur_b * delta;
    const int b_high = b_low + delta;

    // for each vertices
    for (unsigned int base = warp_in_block * VERTICES_PER_WARP; base < count; base += block_warp_stride) {
        int v_du = INF;
        int v_edge_begin = 0;
        int v_edge_end = 0;

        if (lane < VERTICES_PER_WARP && (base + (unsigned int)lane) < count) {
            const int u = (int)queue[base + (unsigned int)lane];
            if constexpr (LIGHT) {
                smem_bit_clear(in_frontier_cur, u);
            }
            const int du = __ldcg(&dist_row[u]);
            if (du >= b_low && du < b_high) {
                v_du = du;
                v_edge_begin = row_ptr[u];
                v_edge_end = row_ptr[u + 1];
            }
        }

        const int deg = v_edge_end - v_edge_begin;
        const bool has_hub = (SUBWARP_SZ < 32) && __any_sync(FULL_MASK, deg > 64);

        // normal situation, use subwarp
        if (!has_hub) {
            // broadcast data to subwarps
            const int du = __shfl_sync(FULL_MASK, v_du, group_id);
            const int edge_begin = __shfl_sync(FULL_MASK, v_edge_begin, group_id);
            const int edge_end = __shfl_sync(FULL_MASK, v_edge_end, group_id);

            int e = edge_begin + sub_lane;
            bool active_edge = (e < edge_end);
            unsigned int edge_mask = __ballot_sync(FULL_MASK, active_edge);

            while (edge_mask != 0) {
                Edge edge{0, 0};
                if (active_edge) {
                    edge = edges[e];
                }

                bool success = false;
                int new_dist = INF;
                int dst_v = 0;
                // relax edge
                if (active_edge) {
                    const int w = (int)edge.weight;
                    if (w < INF - du) {
                        new_dist = du + w;
                        dst_v = (int)edge.dst;
                    
                        if (new_dist < __ldcg(&dist_row[dst_v])) {
                            const int old_dist = atomicMin(&dist_row[dst_v], new_dist);
                            if (new_dist < old_dist) {
                                success = true;
                            }
                        }
                    }
                }

                if (__any_sync(FULL_MASK, success)) {
                    if constexpr (LIGHT) {
                        // light stage, same bucket or other buckets
                        bool push_frontier = false, push_bucket = false, push_pending = false;

                        if (success) {
                            if (new_dist < b_high) {
                                push_frontier = smem_bit_test_and_set(in_frontier_next, dst_v);
                                if constexpr (HAS_HEAVY) {
                                    push_bucket = smem_bit_test_and_set(in_bucket, dst_v);
                                }
                            } else {
                                atomicMin(next_b_ptr, new_dist / delta);
                                push_pending = smem_bit_test_and_set(in_pending, dst_v);
                            }
                        }
                        // warp aggegate write
                        if (__any_sync(FULL_MASK, push_frontier)) {
                            warp_append_u16(next_frontier, next_frontier_count, (uint16_t)dst_v, push_frontier);
                        }
                        // put to heavy queue
                        if constexpr (HAS_HEAVY) {
                            if (__any_sync(FULL_MASK, push_bucket)) {
                                warp_append_u16(bucket_vertices, bucket_count, (uint16_t)dst_v, push_bucket);
                            }
                        }
                        if (__any_sync(FULL_MASK, push_pending)) {
                            warp_append_u16(pending, pending_count, (uint16_t)dst_v, push_pending);
                        }
                    } else {
                        bool push_pending = false;
                        // heavy stage, relax once
                        if (success && new_dist >= b_high) {
                            atomicMin(next_b_ptr, new_dist / delta);
                            push_pending = smem_bit_test_and_set(in_pending, dst_v);
                        }

                        if (__any_sync(FULL_MASK, push_pending)) {
                            warp_append_u16(pending, pending_count, (uint16_t)dst_v, push_pending);
                        }
                    }
                }

                e += SUBWARP_SZ;
                active_edge = (e < edge_end);
                edge_mask = __ballot_sync(FULL_MASK, active_edge);
            }
        } else {
            // large vertices, not to use subwarp, go through each vertice
            #pragma unroll
            for (int slot = 0; slot < VERTICES_PER_WARP; ++slot) {
                const int edge_begin = __shfl_sync(FULL_MASK, v_edge_begin, slot);
                const int edge_end = __shfl_sync(FULL_MASK, v_edge_end, slot);
                if (edge_begin >= edge_end) continue;

                const int du = __shfl_sync(FULL_MASK, v_du, slot);

                for (int e_base = edge_begin; e_base < edge_end; e_base += 32) {
                    const int e = e_base + lane;
                    const bool active_edge = (e < edge_end);

                    bool success = false;
                    int new_dist = INF;
                    int dst_v = 0;

                    if (active_edge) {
                        const Edge edge = edges[e];
                        const int w = (int)edge.weight;
                        if (w < INF - du) {
                            new_dist = du + w;
                            dst_v = (int)edge.dst;
                            if (new_dist < __ldcg(&dist_row[dst_v])) {
                                const int old_dist = atomicMin(&dist_row[dst_v], new_dist);
                                if (new_dist < old_dist) {
                                    success = true;
                                }
                            }
                        }
                    }

                    if (__any_sync(FULL_MASK, success)) {
                        if constexpr (LIGHT) {
                            bool push_frontier = false, push_bucket = false, push_pending = false;

                            if (success) {
                                if (new_dist < b_high) {
                                    push_frontier = smem_bit_test_and_set(in_frontier_next, dst_v);
                                    if constexpr (HAS_HEAVY) {
                                        push_bucket = smem_bit_test_and_set(in_bucket, dst_v);
                                    }
                                } else {
                                    atomicMin(next_b_ptr, new_dist / delta);
                                    push_pending = smem_bit_test_and_set(in_pending, dst_v);
                                }
                            }

                            if (__any_sync(FULL_MASK, push_frontier)) {
                                warp_append_u16(next_frontier, next_frontier_count, (uint16_t)dst_v, push_frontier);
                            }
                            if constexpr (HAS_HEAVY) {
                                if (__any_sync(FULL_MASK, push_bucket)) {
                                    warp_append_u16(bucket_vertices, bucket_count, (uint16_t)dst_v, push_bucket);
                                }
                            }
                            if (__any_sync(FULL_MASK, push_pending)) {
                                warp_append_u16(pending, pending_count, (uint16_t)dst_v, push_pending);
                            }
                        } else {
                            bool push_pending = false;

                            if (success && new_dist >= b_high) {
                                atomicMin(next_b_ptr, new_dist / delta);
                                push_pending = smem_bit_test_and_set(in_pending, dst_v);
                            }

                            if (__any_sync(FULL_MASK, push_pending)) {
                                warp_append_u16(pending, pending_count, (uint16_t)dst_v, push_pending);
                            }
                        }
                    }
                }
            }
        }
    }
}

// one source per block
template <bool HAS_HEAVY, int SUBWARP_SZ>
__global__ void __launch_bounds__(BLOCK_SIZE, 12) k_solve_batch_per_block(
    int* __restrict__ dist,
    const int* __restrict__ light_row_ptr,
    const Edge* __restrict__ light_edges,
    const int* __restrict__ heavy_row_ptr,
    const Edge* __restrict__ heavy_edges,
    uint16_t* __restrict__ global_worklists,
    unsigned int* __restrict__ next_src_counter,
    int n,
    int delta,
    int start_src,
    int batch_count)
{
    extern __shared__ unsigned int smem[];

    const int flag_words = (n + 31) >> 5;
    unsigned int* in_pending = smem;
    unsigned int* in_frontier_a = smem + flag_words;
    unsigned int* in_frontier_b = smem + 2 * flag_words;
    unsigned int* in_bucket = smem + 3 * flag_words;

    __shared__ unsigned int s_pending_cnt_a;
    __shared__ unsigned int s_pending_cnt_b;
    __shared__ unsigned int s_frontier_cnt_a;
    __shared__ unsigned int s_frontier_cnt_b;
    __shared__ unsigned int s_bucket_cnt;
    __shared__ int s_cur_bucket;
    __shared__ int s_last_bucket;
    __shared__ int s_next_bucket;
    __shared__ int s_claimed_src;

    uint16_t* block_wl_base = global_worklists + (size_t)blockIdx.x * (size_t)(5 * n);
    uint16_t* pending = block_wl_base;
    uint16_t* pending_alt = block_wl_base + n;
    uint16_t* frontier = block_wl_base + 2 * n;
    uint16_t* frontier_alt = block_wl_base + 3 * n;
    uint16_t* bucket_vertices = block_wl_base + 4 * n;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_in_block = tid >> 5;


    while (true) {
        // Work-Stealing, one source per block
        if (tid == 0) {
            s_claimed_src = (int)atomicAdd(next_src_counter, 1u);
        }
        __syncthreads();
        
        // init
        const int s = s_claimed_src;
        if (s >= batch_count) break;

        const int global_src = start_src + s;
        int* __restrict__ dist_row = dist + (size_t)s * (size_t)n;

        for (int v = tid; v < n; v += BLOCK_SIZE) {
            dist_row[v] = (v == global_src) ? 0 : INF;
        }
        for (int w = tid; w < flag_words; w += BLOCK_SIZE) {
            in_pending[w] = 0;
            in_frontier_a[w] = 0;
            in_frontier_b[w] = 0;
            if constexpr (HAS_HEAVY) {
                in_bucket[w] = 0;
            }
        }
        __syncthreads();

        if (tid == 0) {
            pending[0] = (uint16_t)global_src;
            smem_bit_test_and_set(in_pending, global_src);
            s_pending_cnt_a = 1;
            s_cur_bucket = 0;
            s_last_bucket = -1;
            s_next_bucket = INF;
        }
        __syncthreads();

        unsigned int* pending_cnt_ptr = &s_pending_cnt_a;
        unsigned int* pending_alt_cnt_ptr = &s_pending_cnt_b;
        unsigned int* frontier_cnt_ptr = &s_frontier_cnt_a;
        unsigned int* frontier_alt_cnt_ptr = &s_frontier_cnt_b;
        unsigned int* in_frontier_cur = in_frontier_a;
        unsigned int* in_frontier_next = in_frontier_b;

        // Bucket Extraction
        while (true) {
            const unsigned int pending_size = *pending_cnt_ptr;
            if (pending_size == 0) break;

            if (tid == 0) {
                s_next_bucket = INF;
                *pending_alt_cnt_ptr = 0;
                *frontier_cnt_ptr = 0;
                *frontier_alt_cnt_ptr = 0;
                if constexpr (HAS_HEAVY) {
                    s_bucket_cnt = 0;
                }
            }
            __syncthreads();

            const int cb = s_cur_bucket;
            const int last = s_last_bucket;
            
            // for each vertices
            for (unsigned int base = warp_in_block * 32; base < pending_size; base += WARPS_PER_BLOCK * 32) {
                const unsigned int idx = base + (unsigned int)lane;
                const bool valid = idx < pending_size;
                const uint16_t u = valid ? pending[idx] : 0;

                bool move_to_frontier = false, move_to_bucket = false, keep_pending = false;

                if (valid) {
                    const int d = dist_row[u];
                    const int b = (d == INF) ? INF : (d / delta);

                    if (d == INF || cb == INF || b <= last) {
                        // Expired 
                        smem_bit_clear(in_pending, (int)u);
                    } else if (b == cb) {
                        // frontier bucket
                        smem_bit_clear(in_pending, (int)u);
                        move_to_frontier = smem_bit_test_and_set(in_frontier_cur, (int)u);
                        if constexpr (HAS_HEAVY) {
                            move_to_bucket = smem_bit_test_and_set(in_bucket, (int)u);
                        }
                    } else {
                        // future bucket
                        keep_pending = true;
                        atomicMin(&s_next_bucket, b);
                    }
                }

                if (__any_sync(FULL_MASK, move_to_frontier)) {
                    warp_append_u16(frontier, frontier_cnt_ptr, u, move_to_frontier);
                }
                if constexpr (HAS_HEAVY) {
                    if (__any_sync(FULL_MASK, move_to_bucket)) {
                        warp_append_u16(bucket_vertices, &s_bucket_cnt, u, move_to_bucket);
                    }
                }
                if (__any_sync(FULL_MASK, keep_pending)) {
                    warp_append_u16(pending_alt, pending_alt_cnt_ptr, u, keep_pending);
                }
            }

            __syncthreads();

            {
                uint16_t* tmp_q = pending;
                pending = pending_alt;
                pending_alt = tmp_q;

                unsigned int* tmp_c = pending_cnt_ptr;
                pending_cnt_ptr = pending_alt_cnt_ptr;
                pending_alt_cnt_ptr = tmp_c;
            }

            // Light edge relax
            while (true) {
                const unsigned int f_count = *frontier_cnt_ptr;
                if (f_count == 0) break;

                block_expand_worklist<true, HAS_HEAVY, SUBWARP_SZ>(
                    frontier, f_count, light_row_ptr, light_edges, dist_row, delta,
                    cb, &s_next_bucket,
                    in_frontier_cur, in_frontier_next, in_bucket, in_pending,
                    frontier_alt, frontier_alt_cnt_ptr, bucket_vertices, &s_bucket_cnt,
                    pending, pending_cnt_ptr);

                if (tid == 0) {
                    *frontier_cnt_ptr = 0;
                }
                __syncthreads();

                {
                    uint16_t* tmp_q = frontier;
                    frontier = frontier_alt;
                    frontier_alt = tmp_q;

                    unsigned int* tmp_c = frontier_cnt_ptr;
                    frontier_cnt_ptr = frontier_alt_cnt_ptr;
                    frontier_alt_cnt_ptr = tmp_c;

                    unsigned int* tmp_f = in_frontier_cur;
                    in_frontier_cur = in_frontier_next;
                    in_frontier_next = tmp_f;
                }
            }

            // Hwavy edge relax
            if constexpr (HAS_HEAVY) {
                const unsigned int b_count = s_bucket_cnt;
                if (b_count > 0) {
                    for (unsigned int i = tid; i < b_count; i += BLOCK_SIZE) {
                        smem_bit_clear(in_bucket, (int)bucket_vertices[i]);
                    }
                    __syncthreads();

                    block_expand_worklist<false, true, SUBWARP_SZ>(
                        bucket_vertices, b_count, heavy_row_ptr, heavy_edges, dist_row, delta,
                        cb, &s_next_bucket,
                        nullptr, nullptr, nullptr, in_pending,
                        nullptr, nullptr, nullptr, nullptr,
                        pending, pending_cnt_ptr);

                    __syncthreads();
                }
            }

            if (tid == 0) {
                if (s_cur_bucket != INF) {
                    s_last_bucket = s_cur_bucket;
                }
                s_cur_bucket = s_next_bucket;
            }
            __syncthreads();
        }
    }
}

// build CSR and split light/heavy
static void build_direct_split_csr(
    int n, const std::vector<RawEdge>& raw, int delta,
    std::vector<int>& light_row_ptr, std::vector<Edge>& light_edges,
    std::vector<int>& heavy_row_ptr, std::vector<Edge>& heavy_edges)
{
    const size_t m = raw.size();
    std::vector<int> light_deg(n, 0), heavy_deg(n, 0);

    for (size_t i = 0; i < m; ++i) {
        const RawEdge& e = raw[i];
        if (e.weight <= delta) ++light_deg[e.src];
        else ++heavy_deg[e.src];
    }

    light_row_ptr.assign((size_t)n + 1, 0);
    heavy_row_ptr.assign((size_t)n + 1, 0);
    for (int u = 0; u < n; ++u) {
        light_row_ptr[u + 1] = light_row_ptr[u] + light_deg[u];
        heavy_row_ptr[u + 1] = heavy_row_ptr[u] + heavy_deg[u];
    }

    light_edges.resize((size_t)light_row_ptr[n]);
    heavy_edges.resize((size_t)heavy_row_ptr[n]);

    std::vector<int> light_cur(light_row_ptr.begin(), light_row_ptr.end() - 1);
    std::vector<int> heavy_cur(heavy_row_ptr.begin(), heavy_row_ptr.end() - 1);

    for (size_t i = 0; i < m; ++i) {
        const RawEdge& e = raw[i];
        const Edge packed_edge{static_cast<uint16_t>(e.dst), static_cast<uint16_t>(e.weight)};
        if (e.weight <= delta) {
            light_edges[(size_t)light_cur[e.src]++] = packed_edge;
        } else {
            heavy_edges[(size_t)heavy_cur[e.src]++] = packed_edge;
        }
    }

    auto cmp_edge = [](const Edge& a, const Edge& b) {
        return (a.dst != b.dst) ? (a.dst < b.dst) : (a.weight < b.weight);
    };

    // sorting, help spatial locality and cache hit
    for (int u = 0; u < n; ++u) {
        if (light_deg[u] > 1) {
            std::sort(
                light_edges.begin() + (size_t)light_row_ptr[u],
                light_edges.begin() + (size_t)light_row_ptr[u + 1],
                cmp_edge);
        }
        if (heavy_deg[u] > 1) {
            std::sort(
                heavy_edges.begin() + (size_t)heavy_row_ptr[u],
                heavy_edges.begin() + (size_t)heavy_row_ptr[u + 1],
                cmp_edge);
        }
    }
}

static int compute_safe_delta_raw(int n, const std::vector<RawEdge>& raw) {
    const size_t m = raw.size();
    if (m == 0) return 1;

    long double weight_sum = 0.0L;
    int max_w = 0;
    for (size_t i = 0; i < m; ++i) {
        const RawEdge& e = raw[i];
        if (e.src < 0 || e.src >= n || e.dst < 0 || e.dst >= n || e.weight < 0) exit(EXIT_FAILURE);
        weight_sum += (long double)e.weight;
        if (e.weight > max_w) max_w = e.weight;
    }

    long double avg_w = weight_sum / (long double)m;

    if (m >= 100 && max_w > 0) {
        std::vector<uint16_t> w_copy;
        w_copy.reserve(m);
        for (size_t i = 0; i < m; ++i) w_copy.push_back(static_cast<uint16_t>(raw[i].weight));

        const size_t p90_idx = (m * 90) / 100;
        std::nth_element(w_copy.begin(), w_copy.begin() + p90_idx, w_copy.end());
        const int p90_w = (int)w_copy[p90_idx];

        if (p90_w > 0 && (long long)max_w > 100LL * (long long)p90_w) {
            const size_t p99_idx = (m * 99) / 100;
            std::nth_element(w_copy.begin() + p90_idx, w_copy.begin() + p99_idx, w_copy.end());
            const int cap_w = (int)w_copy[p99_idx];

            long double trimmed_sum = 0.0L;
            size_t trimmed_cnt = 0;
            for (size_t i = 0; i < m; ++i) {
                if (raw[i].weight <= cap_w) {
                    trimmed_sum += (long double)raw[i].weight;
                    ++trimmed_cnt;
                }
            }
            if (trimmed_cnt > 0) avg_w = trimmed_sum / (long double)trimmed_cnt;
        }
    }

    const long double avg_degree = std::max(1.0L, (long double)m / (long double)n);
    const long double raw_delta = 1.0L * avg_w * 32.0L / avg_degree;

    return std::max(1, (int)raw_delta);
}

// a Double Buffering Consumer-Producer writer
struct AsyncDiskWriter {
    FILE* fout;
    int* buffers[2];
    size_t slot_elements[2] = {0, 0};
    bool slot_ready[2] = {false, false};
    bool done = false;
    std::mutex mtx;
    std::condition_variable cv_producer;
    std::condition_variable cv_consumer;
    std::thread worker;

    AsyncDiskWriter(FILE* f, int* b0, int* b1) : fout(f) {
        buffers[0] = b0;
        buffers[1] = b1;
        worker = std::thread([this]() { run(); });
    }

    void wait_slot_free(int slot) {
        std::unique_lock<std::mutex> lock(mtx);
        cv_producer.wait(lock, [&]() { return !slot_ready[slot]; });
    }

    void submit_slot(int slot, size_t elements) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            slot_elements[slot] = elements;
            slot_ready[slot] = true;
        }
        cv_consumer.notify_one();
    }

    void finish() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            done = true;
        }
        cv_consumer.notify_one();
        if (worker.joinable()) worker.join();
    }

    void run() {
        int slot = 0;
        while (true) {
            size_t elems = 0;
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv_consumer.wait(lock, [&]() { return slot_ready[slot] || done; });
                if (!slot_ready[slot] && done) break;
                elems = slot_elements[slot];
            }
            if (elems > 0) {
                fwrite(buffers[slot], sizeof(int), elems, fout);
            }
            {
                std::lock_guard<std::mutex> lock(mtx);
                slot_ready[slot] = false;
            }
            cv_producer.notify_one();
            slot ^= 1;
        }
    }
};

// 3-Stage Async Pipeline for GPU, D2H, and disk writer
template <bool HAS_HEAVY, int SUBWARP_SZ>
static void run_batches_per_block(
    int n, int delta, int num_blocks,
    int* d_light_row_ptr, Edge* d_light_edges,
    int* d_heavy_row_ptr, Edge* d_heavy_edges,
    int* d_dist_buf[2],
    uint16_t* d_global_worklists,
    unsigned int* d_next_src_counter,
    int* h_matrix_buf[2], FILE* fout)
{
    const size_t flag_words = ((size_t)n + 31) / 32;
    const size_t smem_bytes = (HAS_HEAVY ? 4 : 3) * flag_words * sizeof(unsigned int);

    const dim3 grid(num_blocks, 1, 1);
    const dim3 block(BLOCK_SIZE, 1, 1);

    cudaStream_t compute_stream, copy_stream;
    cudaStreamCreate(&compute_stream);          // GPU
    cudaStreamCreate(&copy_stream);             // D2H

    cudaEvent_t dist_ready_event[2];
    cudaEventCreateWithFlags(&dist_ready_event[0], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&dist_ready_event[1], cudaEventDisableTiming);

    AsyncDiskWriter writer(fout, h_matrix_buf[0], h_matrix_buf[1]);         // disk writer

    int slot = 0;
    int prev_slot = -1;
    size_t prev_elements = 0;
    cudaEvent_t copy_done_event[2];
    cudaEventCreateWithFlags(&copy_done_event[0], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&copy_done_event[1], cudaEventDisableTiming);

    // batch-wise
    for (int start_src = 0; start_src < n; start_src += BATCH_SIZE) {
        const int cur_batch_size = std::min(BATCH_SIZE, n - start_src);
        const size_t cur_total_dist = (size_t)cur_batch_size * (size_t)n;
        int* d_dist = d_dist_buf[slot];

        if (start_src >= 2 * BATCH_SIZE) {
            cudaStreamWaitEvent(compute_stream, copy_done_event[slot], 0);
        }

        cudaMemsetAsync(d_next_src_counter, 0, sizeof(unsigned int), compute_stream);
        // compute current batch
        k_solve_batch_per_block<HAS_HEAVY, SUBWARP_SZ><<<grid, block, smem_bytes, compute_stream>>>(
            d_dist,
            d_light_row_ptr,
            d_light_edges,
            d_heavy_row_ptr,
            d_heavy_edges,
            d_global_worklists,
            d_next_src_counter,
            n,
            delta,
            start_src,
            cur_batch_size);

        // write previous batch
        if (prev_slot != -1) {
            cudaEventSynchronize(copy_done_event[prev_slot]);
            writer.submit_slot(prev_slot, prev_elements);
        }

        writer.wait_slot_free(slot);

        // move results of current batch from GPU to CPU
        cudaEventRecord(dist_ready_event[slot], compute_stream);
        cudaStreamWaitEvent(copy_stream, dist_ready_event[slot], 0);
        cudaMemcpyAsync(h_matrix_buf[slot], d_dist, cur_total_dist * sizeof(int), cudaMemcpyDeviceToHost, copy_stream);
        cudaEventRecord(copy_done_event[slot], copy_stream);

        prev_slot = slot;
        prev_elements = cur_total_dist;
        slot ^= 1;
    }

    if (prev_slot != -1) {
        cudaEventSynchronize(copy_done_event[prev_slot]);
        writer.submit_slot(prev_slot, prev_elements);
    }

    writer.finish();

    cudaEventDestroy(dist_ready_event[0]);
    cudaEventDestroy(dist_ready_event[1]);
    cudaEventDestroy(copy_done_event[0]);
    cudaEventDestroy(copy_done_event[1]);
    cudaStreamDestroy(compute_stream);
    cudaStreamDestroy(copy_stream);
}

int main(int argc, char* argv[]) {
    if (argc < 3) return EXIT_FAILURE;

    FILE* fin = fopen(argv[1], "rb");
    if (!fin) return EXIT_FAILURE;

    int n_in = 0, m_in = 0;
    if (fread(&n_in, sizeof(int), 1, fin) != 1 || fread(&m_in, sizeof(int), 1, fin) != 1 || n_in <= 0 || m_in < 0) {
        fclose(fin);
        return EXIT_FAILURE;
    }

    const int n = n_in;
    // printf("n %d m %d\n", n_in, m_in);
    if (n > 65535) {
        fclose(fin);
        return EXIT_FAILURE;
    }

    const size_t m = (size_t)m_in;
    const size_t total_matrix_elements = (size_t)BATCH_SIZE * (size_t)n;
    const size_t flag_words = ((size_t)n + 31) / 32;
    const size_t max_smem_bytes = 4 * flag_words * sizeof(unsigned int);

    int* d_dist_buf[2] = {nullptr, nullptr};
    uint16_t* d_global_worklists = nullptr;
    unsigned int* d_next_src_counter = nullptr;
    int* h_matrix_buf[2] = {nullptr, nullptr};
    int num_blocks = 1;

    std::thread gpu_alloc_thread([&]() {
        cudaSetDevice(0);
        int sm_count = 1;
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);

        int max_blocks_per_sm = 1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_per_sm,
            k_solve_batch_per_block<true, 8>,
            BLOCK_SIZE,
            max_smem_bytes);
        num_blocks = sm_count * std::max(1, max_blocks_per_sm);
        // printf("blocks: %d\n", num_blocks);
        cudaMalloc((void**)&d_dist_buf[0], total_matrix_elements * sizeof(int));
        cudaMalloc((void**)&d_dist_buf[1], total_matrix_elements * sizeof(int));

        const size_t wl_elements = (size_t)num_blocks * 5 * (size_t)n;
        cudaMalloc((void**)&d_global_worklists, wl_elements * sizeof(uint16_t));
        cudaMalloc((void**)&d_next_src_counter, sizeof(unsigned int));

        cudaMallocHost((void**)&h_matrix_buf[0], total_matrix_elements * sizeof(int));
        cudaMallocHost((void**)&h_matrix_buf[1], total_matrix_elements * sizeof(int));
    });

    std::vector<RawEdge> raw(m);
    if (m > 0 && fread(raw.data(), sizeof(RawEdge), m, fin) != m) {
        fclose(fin);
        gpu_alloc_thread.join();
        return EXIT_FAILURE;
    }
    fclose(fin);

    int delta = compute_safe_delta_raw(n, raw);

    std::vector<int> light_row_ptr, heavy_row_ptr;
    std::vector<Edge> light_edges, heavy_edges;
    build_direct_split_csr(n, raw, delta, light_row_ptr, light_edges, heavy_row_ptr, heavy_edges);
    std::vector<RawEdge>().swap(raw);

    gpu_alloc_thread.join();

    int *d_light_row_ptr = nullptr, *d_heavy_row_ptr = nullptr;
    Edge *d_light_edges = nullptr, *d_heavy_edges = nullptr;

    const size_t light_m = light_edges.size();
    const size_t heavy_m = heavy_edges.size();
    const bool has_heavy = heavy_m > 0;

    cudaMalloc((void**)&d_light_row_ptr, ((size_t)n + 1) * sizeof(int));
    cudaMalloc((void**)&d_light_edges, std::max((size_t)1, light_m) * sizeof(Edge));
    cudaMemcpyAsync(d_light_row_ptr, light_row_ptr.data(), ((size_t)n + 1) * sizeof(int), cudaMemcpyHostToDevice);
    if (light_m > 0) cudaMemcpyAsync(d_light_edges, light_edges.data(), light_m * sizeof(Edge), cudaMemcpyHostToDevice);

    if (has_heavy) {
        cudaMalloc((void**)&d_heavy_row_ptr, ((size_t)n + 1) * sizeof(int));
        cudaMalloc((void**)&d_heavy_edges, heavy_m * sizeof(Edge));
        cudaMemcpyAsync(d_heavy_row_ptr, heavy_row_ptr.data(), ((size_t)n + 1) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpyAsync(d_heavy_edges, heavy_edges.data(), heavy_m * sizeof(Edge), cudaMemcpyHostToDevice);
    }

    FILE* fout = fopen(argv[2], "wb");
    if (!fout) return EXIT_FAILURE;
    setvbuf(fout, nullptr, _IOFBF, 32 << 20);

    const double avg_deg = (n > 0) ? ((double)m / (double)n) : 0.0;
    const bool sparse = (avg_deg <= 8.0);

    if (has_heavy) {
        if (sparse) {
            run_batches_per_block<true, 8>(
                n, delta, num_blocks,
                d_light_row_ptr, d_light_edges, d_heavy_row_ptr, d_heavy_edges, d_dist_buf,
                d_global_worklists, d_next_src_counter, h_matrix_buf, fout);
        } else {
            run_batches_per_block<true, 16>(
                n, delta, num_blocks,
                d_light_row_ptr, d_light_edges, d_heavy_row_ptr, d_heavy_edges, d_dist_buf,
                d_global_worklists, d_next_src_counter, h_matrix_buf, fout);
        }
    } else {
        if (sparse) {
            run_batches_per_block<false, 8>(
                n, delta, num_blocks,
                d_light_row_ptr, d_light_edges, d_heavy_row_ptr, d_heavy_edges, d_dist_buf,
                d_global_worklists, d_next_src_counter, h_matrix_buf, fout);
        } else {
            run_batches_per_block<false, 16>(
                n, delta, num_blocks,
                d_light_row_ptr, d_light_edges, d_heavy_row_ptr, d_heavy_edges, d_dist_buf,
                d_global_worklists, d_next_src_counter, h_matrix_buf, fout);
        }
    }

    fclose(fout);

    cudaFreeHost(h_matrix_buf[0]);
    cudaFreeHost(h_matrix_buf[1]);
    cudaFree(d_light_row_ptr);
    cudaFree(d_light_edges);
    if (has_heavy) {
        cudaFree(d_heavy_row_ptr);
        cudaFree(d_heavy_edges);
    }
    cudaFree(d_global_worklists);
    cudaFree(d_next_src_counter);
    cudaFree(d_dist_buf[0]);
    cudaFree(d_dist_buf[1]);

    return EXIT_SUCCESS;
}