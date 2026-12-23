#include <mpi.h>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cstdint>
#include "hash.h"

static inline uint32_t float_to_uint(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(float));
    uint32_t mask = (u & 0x80000000U) ? 0xFFFFFFFFU : 0x80000000U;
    return u ^ mask;
}

static inline float uint_to_float(uint32_t u) {
    uint32_t mask = (u & 0x80000000U) ? 0x80000000U : 0xFFFFFFFFU;
    u ^= mask;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static void radix_sort_floats(
    std::vector<float>& data,
    std::vector<uint32_t>& src,
    std::vector<uint32_t>& dst) 
{
    size_t n = data.size();
    if (n <= 1) return;

    // 256 Bins * 4 Pass
    uint32_t count0[256] = {0}, count1[256] = {0};
    uint32_t count2[256] = {0}, count3[256] = {0};

    size_t i = 0;
    for (; i < n; i++) {
        uint32_t u0 = float_to_uint(data[i]);
        src[i]   = u0;
        count0[u0 & 0xFF]++;
        count1[(u0 >> 8) & 0xFF]++;
        count2[(u0 >> 16) & 0xFF]++;
        count3[u0 >> 24]++;
    }

    
    auto build_offsets = [](uint32_t* count, uint32_t* offset) {
        offset[0] = 0;
        for (int j = 1; j < 256; ++j) {
            offset[j] = offset[j - 1] + count[j - 1];
        }
    };

    uint32_t offset[256];

    // Pass 0 (bits 0..7) -> src to dst
    build_offsets(count0, offset);
    for (size_t j = 0; j < n; ++j) {
        uint32_t u = src[j];
        dst[offset[u & 0xFF]++] = u;
    }

    // Pass 1 (bits 8..15) -> dst to src
    build_offsets(count1, offset);
    for (size_t j = 0; j < n; ++j) {
        uint32_t u = dst[j];
        src[offset[(u >> 8) & 0xFF]++] = u;
    }

    // Pass 2 (bits 16..23) -> src to dst
    build_offsets(count2, offset);
    for (size_t j = 0; j < n; ++j) {
        uint32_t u = src[j];
        dst[offset[(u >> 16) & 0xFF]++] = u;
    }

    // Pass 3 (bits 24..31) -> dst to data
    build_offsets(count3, offset);
    for (size_t j = 0; j < n; ++j) {
        uint32_t u = dst[j];
        data[offset[u >> 24]++] = uint_to_float(u);
    }
}

// Process exchange data
static bool exchange(
    std::vector<float>& local_data, 
    int rank, 
    int neighbor_rank, 
    std::vector<float>& recv_buf, 
    std::vector<float>& merged_buf) 
{
    int local_size = static_cast<int>(local_data.size());
    if (!local_size) return false;

    // Boundary Check
    float local_bound = (rank < neighbor_rank) ? local_data.back() : local_data.front();
    float neighbor_bound = 0.0f;

    MPI_Sendrecv(&local_bound,    1, MPI_FLOAT, neighbor_rank, 1,
                 &neighbor_bound, 1, MPI_FLOAT, neighbor_rank, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    if (rank < neighbor_rank && local_bound <= neighbor_bound) {
        return false;
    } else if (rank > neighbor_rank && local_bound >= neighbor_bound) {
        return false;
    }

    // Calculate transmission range
    int send_count = 0;
    int send_offset = 0;

    if (rank < neighbor_rank) {
        // Small Proc: find data > neighbor_bound
        const float* data = local_data.data();
        const float* it = std::upper_bound(data, data + local_size, neighbor_bound);
        send_offset = static_cast<int>(it - data);
        send_count = local_size - send_offset;
    } else {
        // Big Proc: find data < neighbor_bound
        const float* data = local_data.data();
        const float* it = std::lower_bound(data, data + local_size, neighbor_bound);
        send_offset = 0;
        send_count = static_cast<int>(it - data);
    }

    // exchange data
    int recv_count = 0;
    MPI_Sendrecv(&send_count, 1, MPI_INT, neighbor_rank, 2,
                 &recv_count, 1, MPI_INT, neighbor_rank, 2,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);


    MPI_Request data_reqs[2];
    MPI_Isend(local_data.data() + send_offset, send_count, MPI_FLOAT, neighbor_rank, 3, MPI_COMM_WORLD, &data_reqs[1]);
    MPI_Irecv(recv_buf.data(), recv_count, MPI_FLOAT, neighbor_rank, 3, MPI_COMM_WORLD, &data_reqs[0]);
    
    MPI_Waitall(2, data_reqs, MPI_STATUSES_IGNORE);

    // Galloping Merge
    constexpr int MIN_GALLOP = 7;
    if (rank < neighbor_rank) {
        // Small Proc
        if (send_offset > 0)
            std::copy_n(local_data.data(), send_offset, merged_buf.data());

        int i = send_offset;
        int j = 0;
        int k = send_offset;

        int a_wins = 0;
        int b_wins = 0;

        while (k < local_size) {
            // Galloping Mode
            if (a_wins >= MIN_GALLOP) {
                int step = 1;
                while (i + step < local_size && local_data[i + step] <= recv_buf[j]) {
                    step <<= 1;
                }
                int search_right = std::min(i + step + 1, local_size);
                const float* base = local_data.data();
                const float* it = std::upper_bound(base + i, base + search_right, recv_buf[j]);
                int count = static_cast<int>(it - (base + i));
                count = std::min(count, local_size - k);

                std::copy_n(base + i, count, merged_buf.data() + k);
                i += count;
                k += count;
                a_wins = 0;
                b_wins = 0;
                continue;
            } else if (b_wins >= MIN_GALLOP) {
                int step = 1;
                while (j + step < recv_count && recv_buf[j + step] <= local_data[i]) {
                    step <<= 1;
                }
                int search_right = std::min(j + step + 1, recv_count);
                const float* base = recv_buf.data();
                const float* it = std::upper_bound(base + j, base + search_right, local_data[i]);
                int count = static_cast<int>(it - (base + j));
                count = std::min(count, local_size - k);

                std::copy_n(base + j, count, merged_buf.data() + k);
                j += count;
                k += count;
                a_wins = 0;
                b_wins = 0;
                continue;
            }

            // Normal Merge
            if (j < recv_count && i < local_size ) {
                if (local_data[i] <= recv_buf[j]) {
                    merged_buf[k++] = local_data[i++];
                    a_wins++;
                    b_wins = 0;
                } else {
                    merged_buf[k++] = recv_buf[j++];
                    b_wins++;
                    a_wins = 0;
                }
            } else if (i < local_size) {
                int rem = local_size - k;
                std::copy_n(local_data.data() + i, rem, merged_buf.data() + k);
                break;
            } else {
                int rem = local_size - k;
                std::copy_n(recv_buf.data() + j, rem, merged_buf.data() + k);
                break;
            }
        }
    } else {
        // Big Proc
        int keep_tail_count = local_size - send_count;
        if (keep_tail_count > 0)
            std::copy_n(local_data.data() + send_count, keep_tail_count, merged_buf.data() + send_count);

        int i = send_count - 1;
        int j = recv_count - 1;
        int k = send_count - 1;

        int a_wins = 0;
        int b_wins = 0;

        while (k >= 0) {
            // Galloping Mode
            if (a_wins >= MIN_GALLOP) {
                int step = 1;
                while (i - step >= 0 && local_data[i - step] >= recv_buf[j]) {
                    step <<= 1;
                }
                int search_left = std::max(i - step, 0);
                const float* base = local_data.data();
                const float* it = std::lower_bound(base + search_left, base + i + 1, recv_buf[j]);
                int match_idx = static_cast<int>(it - base);
                int count = i - match_idx + 1;
                count = std::min(count, k + 1);

                std::copy_n(base + i - count + 1, count, merged_buf.data() + k - count + 1);
                i -= count;
                k -= count;
                a_wins = 0;
                b_wins = 0;
                continue;
            } else if (b_wins >= MIN_GALLOP) {
                int step = 1;
                while (j - step >= 0 && recv_buf[j - step] >= local_data[i]) {
                    step <<= 1;
                }
                int search_left = std::max(j - step, 0);
                const float* base = recv_buf.data();
                const float* it = std::lower_bound(base + search_left, base + j + 1, local_data[i]);
                int match_idx = static_cast<int>(it - base);
                int count = j - match_idx + 1;
                count = std::min(count, k + 1);

                std::copy_n(base + j - count + 1, count, merged_buf.data() + k - count + 1);
                j -= count;
                k -= count;
                a_wins = 0;
                b_wins = 0;
                continue;
            }

            // Mormal Merge
            if (j >= 0 && i >= 0) {
                if (local_data[i] >= recv_buf[j]) {
                    merged_buf[k--] = local_data[i--];
                    a_wins++;
                    b_wins = 0;
                } else {
                    merged_buf[k--] = recv_buf[j--];
                    b_wins++;
                    a_wins = 0;
                }
            } else if (i >= 0) {
                int rem = k + 1;
                std::copy_n(local_data.data() + i - rem + 1, rem, merged_buf.data());
                break;
            } else {
                int rem = k + 1;
                std::copy_n(recv_buf.data() + j - rem + 1, rem, merged_buf.data());
                break;
            }
        }
    }

    local_data.swap(merged_buf);
    return true;
}

// Even-Odd Sort
static void global_sort(
    std::vector<float>& data, 
    int rank, 
    int size, 
    int total_n,
    std::vector<float>& recv_buf, 
    std::vector<float>& merged_buf,
    std::vector<uint32_t>& radix_src,
    std::vector<uint32_t>& radix_dst) 
{
    radix_sort_floats(data, radix_src, radix_dst);

    int local_size = static_cast<int>(data.size());
    int even_neighbor, odd_neighbor;

    if (local_size == 0) {
        even_neighbor = -1;
        odd_neighbor = -1;
    } else {
        even_neighbor = rank ^ 1;
        odd_neighbor = ((rank + 1) ^ 1) - 1;

        int max_active_rank = std::min(size, total_n);

        if (even_neighbor < 0 || even_neighbor >= max_active_rank)
            even_neighbor = -1;

        if (odd_neighbor  < 0 || odd_neighbor  >= max_active_rank)
            odd_neighbor  = -1;
    }

    int hsize = size >> 1;
    int hhsize = (hsize >> 1) + (hsize >> 2);
    for (int step = 0; step <= hsize; step++) {
        int local_swapped = 0;
        int global_swapped = 0;

        if (even_neighbor != -1)
            local_swapped += exchange(data, rank, even_neighbor, recv_buf, merged_buf);

        if (odd_neighbor != -1)
            local_swapped += exchange(data, rank, odd_neighbor, recv_buf, merged_buf);
        
        if (step >= hhsize)
            continue;

        MPI_Allreduce(&local_swapped, &global_swapped, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if (!global_swapped) 
            break;
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    auto fail = [&](const char *message) {
        if (rank == 0) std::fprintf(stderr, "%s\n", message);
        MPI_Abort(MPI_COMM_WORLD, 1);
    };
    auto check = [&](int error) {
        if (error != MPI_SUCCESS) fail("MPI-IO operation failed");
    };

    if (argc != 4 && argc != 5) fail("Usage: mpiio N input output [rounds=25]");

    auto positive = [&](const char *s) {
        char *end;
        long long value = std::strtoll(s, &end, 10);
        if (!*s || *end || value < 1 || value > INT_MAX) fail("Invalid positive integer");
        return static_cast<int>(value);
    };

    const int n = positive(argv[1]);
    const int rounds = argc == 5 ? positive(argv[4]) : 25;

    int local_n = n / size + (rank < n % size);
    int global_start = rank * (n / size) + (rank < n % size ? rank : n % size);

    std::vector<float> data(local_n);
    std::vector<float> recv_buf(local_n + 1);
    std::vector<float> merged_buf(local_n);
    std::vector<uint32_t> radix_src(local_n);
    std::vector<uint32_t> radix_dst(local_n);

    MPI_Info io_info;
    MPI_Info_create(&io_info);
    MPI_Info_set(io_info, "romio_cb_read", "disable");
    MPI_Info_set(io_info, "romio_cb_write", "disable");
    MPI_Info_set(io_info, "romio_no_indep_rw", "true");

    MPI_File file;
    check(MPI_File_open(MPI_COMM_WORLD, argv[2], MPI_MODE_RDONLY, io_info, &file));
    MPI_Offset bytes;
    check(MPI_File_get_size(file, &bytes));
    if (bytes != static_cast<MPI_Offset>(n) * static_cast<MPI_Offset>(sizeof(float))) fail("Input size does not match N");

    check(MPI_File_read_at(file, static_cast<MPI_Offset>(global_start) * sizeof(float),
                               data.data(), local_n, MPI_FLOAT, MPI_STATUS_IGNORE));
    check(MPI_File_close(&file));

    for (float value : data) if (!std::isfinite(value)) fail("Input must contain finite floats");

    for (int round = 0; round < rounds; ++round) {
        global_sort(data, rank, size, n, recv_buf, merged_buf, radix_src, radix_dst);

        local_n = static_cast<int>(data.size());

        MPI_Exscan(&local_n, &global_start, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if (rank == 0) global_start = 0;

        if (round + 1 < rounds) {
            for (int i = 0; i < local_n; ++i)
                data[i] = hw1_hash(data[i], global_start + i, round + 1);
        }
    }

    check(MPI_File_open(MPI_COMM_WORLD, argv[3], MPI_MODE_CREATE | MPI_MODE_WRONLY,
                        io_info, &file));
    check(MPI_File_set_size(file, static_cast<MPI_Offset>(n) * static_cast<MPI_Offset>(sizeof(float))));
    check(MPI_File_write_at(file, static_cast<MPI_Offset>(global_start) * sizeof(float),
                                data.data(), local_n, MPI_FLOAT, MPI_STATUS_IGNORE));
    check(MPI_File_close(&file));
    MPI_Info_free(&io_info);

    MPI_Finalize();
    return 0;
}