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
#include <pthread.h>
#include <immintrin.h>

static int global_task_idx = 0;
static cpu_set_t g_system_cpu_set;

typedef struct {
    int thread_id;
    int num_threads;
    int height;
    int width;
    int iters;
    double left, right, lower, upper;
    int* image;
    int total_pixels;
    int chunk_size;
} thread_arg_t;

void* worker(void* arg) {
    thread_arg_t* t_arg = (thread_arg_t*)arg;

    // CPU Core Pinning
    {
        int cpu_count = CPU_COUNT(&g_system_cpu_set);
        int target_cpu_idx = t_arg->thread_id % cpu_count;
        int current_found = -1;
        int target_core = 0;

        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (CPU_ISSET(i, &g_system_cpu_set)) {
                current_found++;
                if (current_found == target_cpu_idx) {
                    target_core = i;
                    break;
                }
            }
        }
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(target_core, &cpuset);
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    }

    const int total_pixels = t_arg->total_pixels;
    const int chunk_size = t_arg->chunk_size;

    const int width = t_arg->width;
    const int height = t_arg->height;
    const int iters = t_arg->iters;
    int* global_image = t_arg->image;

    const double left = t_arg->left;
    const double right = t_arg->right;
    const double lower = t_arg->lower;
    const double upper = t_arg->upper;

    const double x_scale = (right - left) / width;
    const double y_scale = (upper - lower) / height;

    const __m512d zero = _mm512_setzero_pd();
    const __m512d two = _mm512_set1_pd(2.0);
    const __m512d four = _mm512_set1_pd(4.0);

    while (1) {
        int start = __atomic_fetch_add(
            &global_task_idx,
            chunk_size,
            __ATOMIC_RELAXED
        );
        if (start >= total_pixels)
            break;

        int end = start + chunk_size;
        if (end > total_pixels)
            end = total_pixels;
        
        int actual_chunk_size = end - start;

        // 4 group, 32 pixels at one time
        for (int c_idx = 0; c_idx < actual_chunk_size; c_idx += 32) {
            int next_pixel = start + c_idx;
            int current_j = next_pixel / width;
            int current_i = next_pixel % width;

            // Preparation stage, group 1, pixel 0~7
            double x0_arr0[8] = {0}, y0_arr0[8] = {0};
            int repeats_0[8] = {0};
            __mmask8 mask_0 = 0;
            int batch_start_0 = c_idx;
            int batch_count_0 = (batch_start_0 + 8 <= actual_chunk_size) ? 8 : (actual_chunk_size - batch_start_0);

            if (batch_count_0 > 0) {
                for (int lane = 0; lane < batch_count_0; ++lane) {
                    int i = current_i;
                    int j = current_j;
                    current_i++;
                    if (current_i == width) { current_i = 0; current_j++; }
                    x0_arr0[lane] = i * x_scale + left;
                    y0_arr0[lane] = j * y_scale + lower;
                    mask_0 |= (1 << lane);
                }
            }
            __m512d x0_0 = _mm512_loadu_pd(x0_arr0);
            __m512d y0_0 = _mm512_loadu_pd(y0_arr0);
            __m512d x_0 = zero, y_0 = zero, ls_0 = zero;

           // Preparation stage, group 2, pixel 8~15
            double x0_arr1[8] = {0}, y0_arr1[8] = {0};
            int repeats_1[8] = {0};
            __mmask8 mask_1 = 0;
            int batch_start_1 = c_idx + 8;
            int batch_count_1 = (batch_start_1 + 8 <= actual_chunk_size) ? 8 : (actual_chunk_size - batch_start_1);

            if (batch_count_1 > 0) {
                for (int lane = 0; lane < batch_count_1; ++lane) {
                    int i = current_i;
                    int j = current_j;
                    current_i++;
                    if (current_i == width) { current_i = 0; current_j++; }
                    x0_arr1[lane] = i * x_scale + left;
                    y0_arr1[lane] = j * y_scale + lower;
                    mask_1 |= (1 << lane);
                }
            }
            __m512d x0_1 = _mm512_loadu_pd(x0_arr1);
            __m512d y0_1 = _mm512_loadu_pd(y0_arr1);
            __m512d x_1 = zero, y_1 = zero, ls_1 = zero;

            // Preparation stage, group 3, pixel 16~23
            double x0_arr2[8] = {0}, y0_arr2[8] = {0};
            int repeats_2[8] = {0};
            __mmask8 mask_2 = 0;
            int batch_start_2 = c_idx + 16;
            int batch_count_2 = (batch_start_2 + 8 <= actual_chunk_size) ? 8 : (actual_chunk_size - batch_start_2);

            if (batch_count_2 > 0) {
                for (int lane = 0; lane < batch_count_2; ++lane) {
                    int i = current_i;
                    int j = current_j;
                    current_i++;
                    if (current_i == width) { current_i = 0; current_j++; }
                    x0_arr2[lane] = i * x_scale + left;
                    y0_arr2[lane] = j * y_scale + lower;
                    mask_2 |= (1 << lane);
                }
            }
            __m512d x0_2 = _mm512_loadu_pd(x0_arr2);
            __m512d y0_2 = _mm512_loadu_pd(y0_arr2);
            __m512d x_2 = zero, y_2 = zero, ls_2 = zero;

            // Preparation stage, group 4, pixel 24~31
            double x0_arr3[8] = {0}, y0_arr3[8] = {0};
            int repeats_3[8] = {0};
            __mmask8 mask_3 = 0;
            int batch_start_3 = c_idx + 24;
            int batch_count_3 = (batch_start_3 + 8 <= actual_chunk_size) ? 8 : (actual_chunk_size - batch_start_3);

            if (batch_count_3 > 0) {
                for (int lane = 0; lane < batch_count_3; ++lane) {
                    int i = current_i;
                    int j = current_j;
                    current_i++;
                    if (current_i == width) { current_i = 0; current_j++; }
                    x0_arr3[lane] = i * x_scale + left;
                    y0_arr3[lane] = j * y_scale + lower;
                    mask_3 |= (1 << lane);
                }
            }
            __m512d x0_3 = _mm512_loadu_pd(x0_arr3);
            __m512d y0_3 = _mm512_loadu_pd(y0_arr3);
            __m512d x_3 = zero, y_3 = zero, ls_3 = zero;

            // Calculation Stage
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
                memcpy(&global_image[start + batch_start_0], repeats_0, batch_count_0 * sizeof(int));
            
            if (batch_count_1 > 0)
                memcpy(&global_image[start + batch_start_1], repeats_1, batch_count_1 * sizeof(int));
            
            if (batch_count_2 > 0)
                memcpy(&global_image[start + batch_start_2], repeats_2, batch_count_2 * sizeof(int));
            
            if (batch_count_3 > 0)
                memcpy(&global_image[start + batch_start_3], repeats_3, batch_count_3 * sizeof(int));
            
        }
    }

    return NULL;
}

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
    CPU_ZERO(&g_system_cpu_set);
    sched_getaffinity(0, sizeof(g_system_cpu_set), &g_system_cpu_set);
    int available_cpus = CPU_COUNT(&g_system_cpu_set);
    //printf("%d cpus available\n", available_cpus);

    assert(argc == 9);
    const char* filename = argv[1];
    int iters = strtol(argv[2], 0, 10);
    double left = strtod(argv[3], 0);
    double right = strtod(argv[4], 0);
    double lower = strtod(argv[5], 0);
    double upper = strtod(argv[6], 0);
    int width = strtol(argv[7], 0, 10);
    int height = strtol(argv[8], 0, 10);

    int* image = (int*)malloc(width * height * sizeof(int));
    assert(image);

    int total_pixels = (int)width * height;

    if (total_pixels <= 4096) {
        double x_scale = (right - left) / width;
        double y_scale = (upper - lower) / height;
        for (int j = 0; j < height; ++j) {
            double y0 = j * y_scale + lower;
            for (int i = 0; i < width; ++i) {
                double x0 = i * x_scale + left;
                int repeats = 0;
                double x = 0, y = 0, length_squared = 0;
                while (repeats < iters && length_squared < 4) {
                    double temp = x * x - y * y + x0;
                    y = 2 * x * y + y0;
                    x = temp;
                    length_squared = x * x + y * y;
                    ++repeats;
                }
                image[j * width + i] = repeats;
            }
        }
    } else {
        int num_threads = available_cpus;

        int chunk_size = 2048;
        int min_chunks = 8 * num_threads;
        int target_chunk_size = total_pixels / min_chunks;
        if (target_chunk_size < chunk_size) {
            chunk_size = target_chunk_size;
        }
        chunk_size = (chunk_size / 32) * 32;
        if (chunk_size < 256) {
            chunk_size = 256;
        }

        pthread_t* threads = (pthread_t*)malloc(num_threads * sizeof(pthread_t));
        thread_arg_t* args = (thread_arg_t*)malloc(num_threads * sizeof(thread_arg_t));
        assert(threads && args);

        global_task_idx = 0;

        for (int t = 0; t < num_threads; ++t) {
            args[t].thread_id = t;
            args[t].num_threads = num_threads;
            args[t].height = height;
            args[t].width = width;
            args[t].iters = iters;
            args[t].left = left;
            args[t].right = right;
            args[t].lower = lower;
            args[t].upper = upper;
            args[t].image = image;
            args[t].total_pixels = total_pixels;
            args[t].chunk_size = chunk_size;
        }

        for (int t = 1; t < num_threads; ++t) {
            pthread_create(&threads[t], NULL, worker, &args[t]);
        }

        worker(&args[0]);

        for (int t = 1; t < num_threads; ++t) {
            pthread_join(threads[t], NULL);
        }

        free(threads);
        free(args);
    }

    write_png(filename, iters, width, height, image);

    free(image);
    return 0;
}