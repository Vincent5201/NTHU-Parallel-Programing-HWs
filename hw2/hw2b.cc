#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define PNG_NO_SETJMP
#include <sched.h>
#include <assert.h>
#include <png.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <mpi.h>
#include <immintrin.h>

#define BLOCK_SIZE 32 

void write_png(const char* filename, int iters, int width, int height, const int* buffer) {
    FILE* fp = fopen(filename, "wb");
    assert(fp);
    png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    assert(png_ptr);
    png_infop info_ptr = png_create_info_struct(png_ptr);
    assert(info_ptr);
    png_init_io(png_ptr, fp);
    png_set_IHDR(png_ptr, info_ptr, width, height, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_set_filter(png_ptr, 0, PNG_NO_FILTERS);
    png_write_info(png_ptr, info_ptr);
    png_set_compression_level(png_ptr, 1);
    size_t row_size = 3 * width * sizeof(png_byte);
    png_bytep row = (png_bytep)malloc(row_size);
    for (int y = 0; y < height; ++y) {
        memset(row, 0, row_size);
        for (int x = 0; x < width; ++x) {
            int p = buffer[(height - 1 - y) * width + x];
            png_bytep color = row + x * 3;
            if (p != iters) {
                if (p & 16) {
                    color[0] = 240;
                    color[1] = color[2] = p % 16 * 16;
                } else {
                    color[0] = p % 16 * 16;
                }
            }
        }
        png_write_row(png_ptr, row);
    }
    free(row);
    png_write_end(png_ptr, NULL);
    png_destroy_write_struct(&png_ptr, &info_ptr);
    fclose(fp);
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    assert(argc == 9);
    const char* filename = argv[1];
    int iters = strtol(argv[2], 0, 10);
    double left = strtod(argv[3], 0);
    double right = strtod(argv[4], 0);
    double lower = strtod(argv[5], 0);
    double upper = strtod(argv[6], 0);
    int width = strtol(argv[7], 0, 10);
    int height = strtol(argv[8], 0, 10);

    int total_pixels = width * height;

    // Rolling
    int stride = BLOCK_SIZE * world_size;
    int num_full_cycles = total_pixels / stride;
    int remainder_pixels = total_pixels % stride;

    int my_num_pixels = num_full_cycles * BLOCK_SIZE;
    int rem_for_rank = remainder_pixels - (world_rank * BLOCK_SIZE);
    if (rem_for_rank > 0)
        my_num_pixels += (rem_for_rank > BLOCK_SIZE) ? BLOCK_SIZE : rem_for_rank;
    
    int* local_image = (int*)malloc((my_num_pixels > 0 ? my_num_pixels : 1) * sizeof(int));
    assert(local_image);


    int* image = NULL;
    int** rank_buffers = NULL;
    MPI_Request* reqs = NULL;

    if (world_rank == 0) {
        // rank 0
        image = (int*)malloc(total_pixels * sizeof(int));
        assert(image);

        rank_buffers = (int**)malloc(world_size * sizeof(int*));
        assert(rank_buffers);
        rank_buffers[0] = local_image;

        if (world_size > 1) {
            // rank 0 prepare to recieve other rank's data
            reqs = (MPI_Request*)malloc((world_size - 1) * sizeof(MPI_Request));
            assert(reqs);

            for (int r = 1; r < world_size; ++r) {
                int r_num_pixels = num_full_cycles * BLOCK_SIZE;
                int r_rem = remainder_pixels - (r * BLOCK_SIZE);
                if (r_rem > 0)
                    r_num_pixels += (r_rem > BLOCK_SIZE) ? BLOCK_SIZE : r_rem;

                rank_buffers[r] = (int*)malloc((r_num_pixels > 0 ? r_num_pixels : 1) * sizeof(int));
                assert(rank_buffers[r]);
                MPI_Irecv(rank_buffers[r], r_num_pixels, MPI_INT, r, 0, MPI_COMM_WORLD, &reqs[r - 1]);
            }
        }
    }

    double x_scale = (right - left) / width;
    double y_scale = (upper - lower) / height;
    int total_blocks_for_me = (my_num_pixels + BLOCK_SIZE - 1) / BLOCK_SIZE;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < total_blocks_for_me; ++b) {
        int global_block_start = b * stride + (world_rank * BLOCK_SIZE);
        int local_start = b * BLOCK_SIZE;
        int actual_block_size = BLOCK_SIZE;

        if (global_block_start + actual_block_size > total_pixels)
            actual_block_size = total_pixels - global_block_start;

        if (actual_block_size <= 0) continue;

        const __m512d zero = _mm512_setzero_pd();
        const __m512d two = _mm512_set1_pd(2.0);
        const __m512d four = _mm512_set1_pd(4.0);

        int current_j = global_block_start / width;
        int current_i = global_block_start % width;

        // group 1 preparation
        double x0_arr0[8] = {0}, y0_arr0[8] = {0};
        int repeats_0[8] = {0};
        __mmask8 mask_0 = 0;
        int batch_count_0 = (actual_block_size >= 8) ? 8 : actual_block_size;

        if (batch_count_0 > 0) {
            for (int lane = 0; lane < batch_count_0; ++lane) {
                int i = current_i; int j = current_j;
                current_i++; if (current_i == width) { current_i = 0; current_j++; }
                x0_arr0[lane] = i * x_scale + left;
                y0_arr0[lane] = j * y_scale + lower;
                mask_0 |= (1 << lane);
            }
        }
        __m512d x0_0 = _mm512_loadu_pd(x0_arr0);
        __m512d y0_0 = _mm512_loadu_pd(y0_arr0);
        __m512d x_0 = zero, y_0 = zero, ls_0 = zero;

        // group 2 preparation
        double x0_arr1[8] = {0}, y0_arr1[8] = {0};
        int repeats_1[8] = {0};
        __mmask8 mask_1 = 0;
        int batch_count_1 = (actual_block_size >= 16) ? 8 : ((actual_block_size > 8) ? (actual_block_size - 8) : 0);

        if (batch_count_1 > 0) {
            for (int lane = 0; lane < batch_count_1; ++lane) {
                int i = current_i; int j = current_j;
                current_i++; if (current_i == width) { current_i = 0; current_j++; }
                x0_arr1[lane] = i * x_scale + left;
                y0_arr1[lane] = j * y_scale + lower;
                mask_1 |= (1 << lane);
            }
        }
        __m512d x0_1 = _mm512_loadu_pd(x0_arr1);
        __m512d y0_1 = _mm512_loadu_pd(y0_arr1);
        __m512d x_1 = zero, y_1 = zero, ls_1 = zero;

        // group 3 preparation
        double x0_arr2[8] = {0}, y0_arr2[8] = {0};
        int repeats_2[8] = {0};
        __mmask8 mask_2 = 0;
        int batch_count_2 = (actual_block_size >= 24) ? 8 : ((actual_block_size > 16) ? (actual_block_size - 16) : 0);

        if (batch_count_2 > 0) {
            for (int lane = 0; lane < batch_count_2; ++lane) {
                int i = current_i; int j = current_j;
                current_i++; if (current_i == width) { current_i = 0; current_j++; }
                x0_arr2[lane] = i * x_scale + left;
                y0_arr2[lane] = j * y_scale + lower;
                mask_2 |= (1 << lane);
            }
        }
        __m512d x0_2 = _mm512_loadu_pd(x0_arr2);
        __m512d y0_2 = _mm512_loadu_pd(y0_arr2);
        __m512d x_2 = zero, y_2 = zero, ls_2 = zero;

        // group 4 preparation
        double x0_arr3[8] = {0}, y0_arr3[8] = {0};
        int repeats_3[8] = {0};
        __mmask8 mask_3 = 0;
        int batch_count_3 = (actual_block_size == 32) ? 8 : ((actual_block_size > 24) ? (actual_block_size - 24) : 0);

        if (batch_count_3 > 0) {
            for (int lane = 0; lane < batch_count_3; ++lane) {
                int i = current_i; int j = current_j;
                current_i++; if (current_i == width) { current_i = 0; current_j++; }
                x0_arr3[lane] = i * x_scale + left;
                y0_arr3[lane] = j * y_scale + lower;
                mask_3 |= (1 << lane);
            }
        }
        __m512d x0_3 = _mm512_loadu_pd(x0_arr3);
        __m512d y0_3 = _mm512_loadu_pd(y0_arr3);
        __m512d x_3 = zero, y_3 = zero, ls_3 = zero;

        // calculation
        while (mask_0 != 0 || mask_1 != 0 || mask_2 != 0 || mask_3 != 0) {
            if (mask_0 != 0) {
                __mmask8 inside_mask = _mm512_cmp_pd_mask(ls_0, four, _CMP_LT_OQ);
                __mmask8 count_mask = 0;
                for (int lane = 0; lane < 8; ++lane) {
                    if (repeats_0[lane] < iters) count_mask |= (1 << lane);
                }
                __mmask8 active_mask = mask_0 & inside_mask & count_mask;
                if (active_mask != 0) {
                    __m512d xx = _mm512_mul_pd(x_0, x_0);
                    __m512d yy = _mm512_mul_pd(y_0, y_0);
                    __m512d xy = _mm512_mul_pd(x_0, y_0);
                    __m512d x_new = _mm512_add_pd(_mm512_sub_pd(xx, yy), x0_0);
                    __m512d y_new = _mm512_add_pd(_mm512_mul_pd(two, xy), y0_0);
                    x_0 = _mm512_mask_mov_pd(x_0, active_mask, x_new);
                    y_0 = _mm512_mask_mov_pd(y_0, active_mask, y_new);
                    xx = _mm512_mul_pd(x_0, x_0);
                    yy = _mm512_mul_pd(y_0, y_0);
                    ls_0 = _mm512_mask_mov_pd(ls_0, active_mask, _mm512_add_pd(xx, yy));
                    for (int lane = 0; lane < 8; ++lane) {
                        if (active_mask & (1 << lane)) ++repeats_0[lane];
                    }
                }
                mask_0 &= inside_mask & count_mask;
            }

            if (mask_1 != 0) {
                __mmask8 inside_mask = _mm512_cmp_pd_mask(ls_1, four, _CMP_LT_OQ);
                __mmask8 count_mask = 0;
                for (int lane = 0; lane < 8; ++lane) {
                    if (repeats_1[lane] < iters) count_mask |= (1 << lane);
                }
                __mmask8 active_mask = mask_1 & inside_mask & count_mask;
                if (active_mask != 0) {
                    __m512d xx = _mm512_mul_pd(x_1, x_1);
                    __m512d yy = _mm512_mul_pd(y_1, y_1);
                    __m512d xy = _mm512_mul_pd(x_1, y_1);
                    __m512d x_new = _mm512_add_pd(_mm512_sub_pd(xx, yy), x0_1);
                    __m512d y_new = _mm512_add_pd(_mm512_mul_pd(two, xy), y0_1);
                    x_1 = _mm512_mask_mov_pd(x_1, active_mask, x_new);
                    y_1 = _mm512_mask_mov_pd(y_1, active_mask, y_new);
                    xx = _mm512_mul_pd(x_1, x_1);
                    yy = _mm512_mul_pd(y_1, y_1);
                    ls_1 = _mm512_mask_mov_pd(ls_1, active_mask, _mm512_add_pd(xx, yy));
                    for (int lane = 0; lane < 8; ++lane) {
                        if (active_mask & (1 << lane)) ++repeats_1[lane];
                    }
                }
                mask_1 &= inside_mask & count_mask;
            }

            if (mask_2 != 0) {
                __mmask8 inside_mask = _mm512_cmp_pd_mask(ls_2, four, _CMP_LT_OQ);
                __mmask8 count_mask = 0;
                for (int lane = 0; lane < 8; ++lane) {
                    if (repeats_2[lane] < iters) count_mask |= (1 << lane);
                }
                __mmask8 active_mask = mask_2 & inside_mask & count_mask;
                if (active_mask != 0) {
                    __m512d xx = _mm512_mul_pd(x_2, x_2);
                    __m512d yy = _mm512_mul_pd(y_2, y_2);
                    __m512d xy = _mm512_mul_pd(x_2, y_2);
                    __m512d x_new = _mm512_add_pd(_mm512_sub_pd(xx, yy), x0_2);
                    __m512d y_new = _mm512_add_pd(_mm512_mul_pd(two, xy), y0_2);
                    x_2 = _mm512_mask_mov_pd(x_2, active_mask, x_new);
                    y_2 = _mm512_mask_mov_pd(y_2, active_mask, y_new);
                    xx = _mm512_mul_pd(x_2, x_2);
                    yy = _mm512_mul_pd(y_2, y_2);
                    ls_2 = _mm512_mask_mov_pd(ls_2, active_mask, _mm512_add_pd(xx, yy));
                    for (int lane = 0; lane < 8; ++lane) {
                        if (active_mask & (1 << lane)) ++repeats_2[lane];
                    }
                }
                mask_2 &= inside_mask & count_mask;
            }

            if (mask_3 != 0) {
                __mmask8 inside_mask = _mm512_cmp_pd_mask(ls_3, four, _CMP_LT_OQ);
                __mmask8 count_mask = 0;
                for (int lane = 0; lane < 8; ++lane) {
                    if (repeats_3[lane] < iters) count_mask |= (1 << lane);
                }
                __mmask8 active_mask = mask_3 & inside_mask & count_mask;
                if (active_mask != 0) {
                    __m512d xx = _mm512_mul_pd(x_3, x_3);
                    __m512d yy = _mm512_mul_pd(y_3, y_3);
                    __m512d xy = _mm512_mul_pd(x_3, y_3);
                    __m512d x_new = _mm512_add_pd(_mm512_sub_pd(xx, yy), x0_3);
                    __m512d y_new = _mm512_add_pd(_mm512_mul_pd(two, xy), y0_3);
                    x_3 = _mm512_mask_mov_pd(x_3, active_mask, x_new);
                    y_3 = _mm512_mask_mov_pd(y_3, active_mask, y_new);
                    xx = _mm512_mul_pd(x_3, x_3);
                    yy = _mm512_mul_pd(y_3, y_3);
                    ls_3 = _mm512_mask_mov_pd(ls_3, active_mask, _mm512_add_pd(xx, yy));
                    for (int lane = 0; lane < 8; ++lane) {
                        if (active_mask & (1 << lane)) ++repeats_3[lane];
                    }
                }
                mask_3 &= inside_mask & count_mask;
            }
        }

        if (batch_count_0 > 0)
            memcpy(&local_image[local_start + 0],  repeats_0, batch_count_0 * sizeof(int));
        if (batch_count_1 > 0)
            memcpy(&local_image[local_start + 8],  repeats_1, batch_count_1 * sizeof(int));
        if (batch_count_2 > 0)
            memcpy(&local_image[local_start + 16], repeats_2, batch_count_2 * sizeof(int));
        if (batch_count_3 > 0)
            memcpy(&local_image[local_start + 24], repeats_3, batch_count_3 * sizeof(int));
    }

    if (world_rank != 0) {
        // no rank0, send data
        MPI_Send(local_image, my_num_pixels, MPI_INT, 0, 0, MPI_COMM_WORLD);
    } else {
        // rank 0, wait data
        if (world_size > 1) {
            MPI_Waitall(world_size - 1, reqs, MPI_STATUSES_IGNORE);
            free(reqs);
        }

        for (int r = 0; r < world_size; ++r) {
            int r_num_pixels = num_full_cycles * BLOCK_SIZE;
            int r_rem = remainder_pixels - (r * BLOCK_SIZE);
            if (r_rem > 0) {
                r_num_pixels += (r_rem > BLOCK_SIZE) ? BLOCK_SIZE : r_rem;
            }
            int r_blocks = (r_num_pixels + BLOCK_SIZE - 1) / BLOCK_SIZE;

            #pragma omp parallel for schedule(static)
            for (int b = 0; b < r_blocks; ++b) {
                int global_block_start = b * stride + (r * BLOCK_SIZE);
                int local_start = b * BLOCK_SIZE;
                int actual_block_size = BLOCK_SIZE;

                if (global_block_start + actual_block_size > total_pixels)
                    actual_block_size = total_pixels - global_block_start;

                if (actual_block_size > 0)
                    memcpy(&image[global_block_start], &rank_buffers[r][local_start], actual_block_size * sizeof(int));
            }

            if (r > 0) free(rank_buffers[r]);
        }
        free(rank_buffers);

        write_png(filename, iters, width, height, image);
        free(image);
    }

    free(local_image);
    MPI_Finalize();
    return 0;
}