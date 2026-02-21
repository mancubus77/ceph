/*
 * fs-bench - Standalone POSIX filesystem benchmark tool
 *
 * Companion to cephfs-tool: performs the same write/read/rename benchmark
 * using standard POSIX filesystem syscalls instead of libcephfs.
 * This lets you compare kernel-mounted CephFS (or any filesystem) against
 * the direct libcephfs userspace client.
 *
 * Build:
 *   gcc -std=c11 -D_GNU_SOURCE -O3 -Wall -o fs-bench fs-bench.c -lpthread -lm
 *
 * Usage:
 *   ./fs-bench --path /mnt/cephfs --files 256 --size 4MB --threads 16 --iterations 3
 *
 * Note: Between write and read phases, this tool attempts to drop the Linux
 * page cache (sync + /proc/sys/vm/drop_caches). If running without root,
 * a warning is printed and read results may include page cache effects.
 * To clear caches manually: sync; echo 3 > /proc/sys/vm/drop_caches
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <math.h>
#include <errno.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <pthread.h>
#include <getopt.h>

#define MAX_PATH_LEN 4096
#define MAX_ERR_LEN  8192
#define INITIAL_LAT_CAP 1024

/* ========================================================================
 *  Dynamic array for latency samples
 * ======================================================================== */
typedef struct {
    double *data;
    size_t  size;
    size_t  capacity;
} LatArray;

static void lat_init(LatArray *la) {
    la->data = NULL;
    la->size = 0;
    la->capacity = 0;
}

static void lat_push(LatArray *la, double val) {
    if (la->size >= la->capacity) {
        la->capacity = la->capacity == 0 ? INITIAL_LAT_CAP : la->capacity * 2;
        la->data = realloc(la->data, la->capacity * sizeof(double));
        if (!la->data) {
            fprintf(stderr, "Fatal: out of memory for latency array\n");
            exit(1);
        }
    }
    la->data[la->size++] = val;
}

static void lat_free(LatArray *la) {
    free(la->data);
    la->data = NULL;
    la->size = la->capacity = 0;
}

/* Append src array into dst */
static void lat_extend(LatArray *dst, const LatArray *src) {
    for (size_t i = 0; i < src->size; i++)
        lat_push(dst, src->data[i]);
}

/* ========================================================================
 *  Configuration
 * ======================================================================== */
typedef struct {
    int      num_threads;
    int      iterations;
    int      num_files;
    uint64_t file_size;
    uint64_t block_size;
    uint64_t fsync_every_bytes;
    char     prefix[256];
    char     dir_prefix[256];
    char     base_path[MAX_PATH_LEN];   /* filesystem path to benchmark on */
    char     subdir[MAX_PATH_LEN];      /* full path: base_path/dir_prefix+hex */
    bool     cleanup;
} BenchConfig;

/* ========================================================================
 *  Per-thread statistics
 * ======================================================================== */
typedef struct {
    uint64_t bytes_transferred;
    uint64_t ops;       /* individual read/write syscalls */
    uint64_t files;     /* files successfully operated on */
    int      errors;
    LatArray latencies_us;  /* per-file latency in microseconds */
} ThreadStats;

/* ========================================================================
 *  Worker argument bundle (one per thread)
 * ======================================================================== */
typedef struct {
    int          thread_id;
    int          file_count;
    BenchConfig  config;
    ThreadStats  stats;
    atomic_bool *stop_signal;
    char         errbuf[MAX_ERR_LEN];
    size_t       errlen;
} WorkerArgs;

/* ========================================================================
 *  Helpers
 * ======================================================================== */

/* Printf into the per-thread error buffer */
__attribute__((format(printf, 2, 3)))
static void err_printf(WorkerArgs *wa, const char *fmt, ...) {
    if (wa->errlen >= sizeof(wa->errbuf) - 1) return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(wa->errbuf + wa->errlen,
                      sizeof(wa->errbuf) - wa->errlen, fmt, ap);
    va_end(ap);
    if (n > 0) wa->errlen += (size_t)n;
}

/* Parse size strings like "4MB", "1G", "512K" */
static uint64_t parse_size(const char *val) {
    if (!val || !*val) return 0;
    char *end = NULL;
    uint64_t num = strtoull(val, &end, 10);
    if (end && *end) {
        switch (*end | 0x20) { /* tolower */
            case 'k': num *= 1024ULL; break;
            case 'm': num *= 1024ULL * 1024; break;
            case 'g': num *= 1024ULL * 1024 * 1024; break;
            case 't': num *= 1024ULL * 1024 * 1024 * 1024; break;
        }
    }
    return num;
}

/* Fill buffer with pseudo-random data (fast LCG, seeded from /dev/urandom) */
static void fill_random(char *buf, size_t size) {
    unsigned int seed = 0;
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        (void)read(fd, &seed, sizeof(seed));
        close(fd);
    } else {
        seed = (unsigned int)(time(NULL) ^ getpid());
    }
    for (size_t i = 0; i < size; i++) {
        seed = seed * 1103515245u + 12345u;
        buf[i] = (char)(seed >> 16);
    }
}

/* Generate a random 4-hex-digit suffix */
static void generate_hex_suffix(char *out, size_t outlen) {
    unsigned int val = 0;
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        (void)read(fd, &val, sizeof(val));
        close(fd);
    } else {
        val = (unsigned int)(time(NULL) ^ getpid());
    }
    snprintf(out, outlen, "%x", val & 0xFFFF);
}

/* Monotonic time in microseconds */
static double time_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

/* Attempt to drop Linux page cache (best-effort, requires root) */
static void attempt_drop_caches(void) {
    sync();
    int fd = open("/proc/sys/vm/drop_caches", O_WRONLY);
    if (fd >= 0) {
        if (write(fd, "3\n", 2) < 0) {
            fprintf(stderr, "Warning: Could not drop caches (write failed: %s).\n"
                    "  Read results may include page cache effects.\n"
                    "  Run as root or: sync; echo 3 > /proc/sys/vm/drop_caches\n",
                    strerror(errno));
        }
        close(fd);
    } else {
        fprintf(stderr, "Warning: Could not open /proc/sys/vm/drop_caches: %s\n"
                "  Read results may include page cache effects.\n"
                "  Run as root or: sync; echo 3 > /proc/sys/vm/drop_caches\n",
                strerror(errno));
    }
}

/* Build filename: <subdir>/<prefix><thread_id>_<file_idx>
 * snprintf guarantees no overflow; paths beyond MAX_PATH_LEN are truncated. */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-truncation"
static void build_fname(char *out, size_t outlen,
                         const BenchConfig *cfg, int tid, int idx) {
    snprintf(out, outlen, "%s/%s%d_%d", cfg->subdir, cfg->prefix, tid, idx);
}
#pragma GCC diagnostic pop

/* ========================================================================
 *  Write Worker
 * ======================================================================== */
static void *bench_write_worker(void *arg) {
    WorkerArgs *wa = (WorkerArgs *)arg;
    BenchConfig *cfg = &wa->config;
    ThreadStats *st = &wa->stats;

    char *buffer = malloc(cfg->block_size);
    if (!buffer) {
        err_printf(wa, "Thread %d: malloc(%lu) failed\n",
                   wa->thread_id, (unsigned long)cfg->block_size);
        st->errors++;
        atomic_store(wa->stop_signal, true);
        return NULL;
    }
    fill_random(buffer, cfg->block_size);

    for (int i = 0; i < wa->file_count; i++) {
        if (atomic_load(wa->stop_signal)) break;

        char fname[MAX_PATH_LEN];
        build_fname(fname, sizeof(fname), cfg, wa->thread_id, i);

        double file_start = time_us();

        int fd = open(fname, O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (fd < 0) {
            err_printf(wa, "Thread %d open failed %s: %s\n",
                       wa->thread_id, fname, strerror(errno));
            st->errors++;
            atomic_store(wa->stop_signal, true);
            break;
        }

        uint64_t written = 0;
        uint64_t last_sync = 0;
        bool write_error = false;

        while (written < cfg->file_size) {
            if (atomic_load(wa->stop_signal)) break;

            uint64_t to_write = cfg->block_size;
            if (to_write > cfg->file_size - written)
                to_write = cfg->file_size - written;

            ssize_t rc = write(fd, buffer, (size_t)to_write);
            if (rc < 0) {
                err_printf(wa, "Thread %d write error: %s\n",
                           wa->thread_id, strerror(errno));
                st->errors++;
                atomic_store(wa->stop_signal, true);
                write_error = true;
                break;
            }
            written += (uint64_t)rc;
            st->bytes_transferred += (uint64_t)rc;
            st->ops++;

            if (cfg->fsync_every_bytes > 0 &&
                (written - last_sync) >= cfg->fsync_every_bytes) {
                if (fsync(fd) < 0) {
                    err_printf(wa, "Thread %d fsync error: %s\n",
                               wa->thread_id, strerror(errno));
                    st->errors++;
                    atomic_store(wa->stop_signal, true);
                    write_error = true;
                    break;
                }
                last_sync = written;
            }
        }

        if (!write_error && !atomic_load(wa->stop_signal)) {
            if (close(fd) < 0) {
                err_printf(wa, "Thread %d close error %s: %s\n",
                           wa->thread_id, fname, strerror(errno));
                st->errors++;
                atomic_store(wa->stop_signal, true);
                break;
            }
            double file_end = time_us();
            lat_push(&st->latencies_us, file_end - file_start);
            st->files++;
        } else {
            close(fd); /* best-effort close on error */
            break;
        }
    }

    free(buffer);
    return NULL;
}

/* ========================================================================
 *  Read Worker
 * ======================================================================== */
static void *bench_read_worker(void *arg) {
    WorkerArgs *wa = (WorkerArgs *)arg;
    BenchConfig *cfg = &wa->config;
    ThreadStats *st = &wa->stats;

    char *buffer = malloc(cfg->block_size);
    if (!buffer) {
        err_printf(wa, "Thread %d: malloc(%lu) failed\n",
                   wa->thread_id, (unsigned long)cfg->block_size);
        st->errors++;
        atomic_store(wa->stop_signal, true);
        return NULL;
    }

    for (int i = 0; i < wa->file_count; i++) {
        if (atomic_load(wa->stop_signal)) break;

        char fname[MAX_PATH_LEN];
        build_fname(fname, sizeof(fname), cfg, wa->thread_id, i);

        double file_start = time_us();

        int fd = open(fname, O_RDONLY);
        if (fd < 0) {
            err_printf(wa, "Thread %d open failed %s: %s\n",
                       wa->thread_id, fname, strerror(errno));
            st->errors++;
            atomic_store(wa->stop_signal, true);
            break;
        }

        uint64_t total_read = 0;
        bool read_error = false;
        while (total_read < cfg->file_size) {
            if (atomic_load(wa->stop_signal)) break;

            ssize_t rc = read(fd, buffer, (size_t)cfg->block_size);
            if (rc < 0) {
                err_printf(wa, "Thread %d read error: %s\n",
                           wa->thread_id, strerror(errno));
                st->errors++;
                atomic_store(wa->stop_signal, true);
                read_error = true;
                break;
            }
            if (rc == 0) break; /* EOF */

            total_read += (uint64_t)rc;
            st->bytes_transferred += (uint64_t)rc;
            st->ops++;
        }

        if (read_error) {
            close(fd);
            break;
        }

        if (close(fd) < 0) {
            err_printf(wa, "Thread %d close error %s: %s\n",
                       wa->thread_id, fname, strerror(errno));
            st->errors++;
            atomic_store(wa->stop_signal, true);
            break;
        }

        double file_end = time_us();
        lat_push(&st->latencies_us, file_end - file_start);
        st->files++;
    }

    free(buffer);
    return NULL;
}

/* ========================================================================
 *  Rename Worker
 * ======================================================================== */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-truncation"
static void *bench_rename_worker(void *arg) {
    WorkerArgs *wa = (WorkerArgs *)arg;
    BenchConfig *cfg = &wa->config;
    ThreadStats *st = &wa->stats;

    for (int i = 0; i < wa->file_count; i++) {
        if (atomic_load(wa->stop_signal)) break;

        char src[MAX_PATH_LEN], dst[MAX_PATH_LEN];
        build_fname(src, sizeof(src), cfg, wa->thread_id, i);
        snprintf(dst, sizeof(dst), "%s_renamed", src);

        double op_start = time_us();
        int rc = rename(src, dst);
        double op_end = time_us();

        if (rc < 0) {
            err_printf(wa, "Thread %d rename failed %s -> %s: %s\n",
                       wa->thread_id, src, dst, strerror(errno));
            st->errors++;
            atomic_store(wa->stop_signal, true);
            break;
        }

        st->ops++;
        st->files++;
        lat_push(&st->latencies_us, op_end - op_start);
    }

    return NULL;
}
#pragma GCC diagnostic pop

/* ========================================================================
 *  Cleanup Worker (unlink)
 * ======================================================================== */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-truncation"
static void *bench_cleanup_worker(void *arg) {
    WorkerArgs *wa = (WorkerArgs *)arg;
    BenchConfig *cfg = &wa->config;

    for (int i = 0; i < wa->file_count; i++) {
        if (atomic_load(wa->stop_signal)) break;

        char fname[MAX_PATH_LEN], renamed[MAX_PATH_LEN];
        build_fname(fname, sizeof(fname), cfg, wa->thread_id, i);
        snprintf(renamed, sizeof(renamed), "%s_renamed", fname);

        /* Try both original and renamed; ignore ENOENT */
        if (unlink(fname) < 0 && errno != ENOENT) {
            err_printf(wa, "Thread %d unlink error %s: %s\n",
                       wa->thread_id, fname, strerror(errno));
        }
        if (unlink(renamed) < 0 && errno != ENOENT) {
            err_printf(wa, "Thread %d unlink error %s: %s\n",
                       wa->thread_id, renamed, strerror(errno));
        }
    }

    return NULL;
}
#pragma GCC diagnostic pop

/* ========================================================================
 *  Statistics printing
 * ======================================================================== */

static void print_statistics(const char *type, const double *rates,
                             int count, const char *unit) {
    if (count <= 0) return;

    double sum = 0, sq_sum = 0, min_val = rates[0], max_val = rates[0];
    for (int i = 0; i < count; i++) {
        sum += rates[i];
        sq_sum += rates[i] * rates[i];
        if (rates[i] < min_val) min_val = rates[i];
        if (rates[i] > max_val) max_val = rates[i];
    }
    double mean = sum / count;
    double stdev = sqrt(sq_sum / count - mean * mean);

    printf("\n%s Statistics (%d runs):\n", type, count);
    printf("  Mean:    %.2f %s\n", mean, unit);
    printf("  Std Dev: %.2f %s\n", stdev, unit);
    printf("  Min:     %.2f %s\n", min_val, unit);
    printf("  Max:     %.2f %s\n", max_val, unit);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db) return -1;
    if (da > db) return  1;
    return 0;
}

static void print_latency_statistics(const char *type, LatArray *la) {
    if (la->size == 0) return;

    qsort(la->data, la->size, sizeof(double), cmp_double);

    size_t n = la->size;
    double sum = 0;
    for (size_t i = 0; i < n; i++) sum += la->data[i];

    double mean_ms = sum / n / 1000.0;
    double min_ms  = la->data[0] / 1000.0;
    double max_ms  = la->data[n - 1] / 1000.0;

    /* Percentile helper (nearest-rank) */
    #define PCTILE(p) (la->data[(size_t)((p) / 100.0 * (n - 1))] / 1000.0)

    printf("\n%s Latency (%zu operations):\n", type, n);
    printf("  Mean: %.3f ms\n", mean_ms);
    printf("  Min:  %.3f ms\n", min_ms);
    printf("  P50:  %.3f ms\n", PCTILE(50));
    printf("  P95:  %.3f ms\n", PCTILE(95));
    printf("  P99:  %.3f ms\n", PCTILE(99));
    printf("  Max:  %.3f ms\n", max_ms);

    #undef PCTILE
}

/* ========================================================================
 *  Check thread errors and print them
 * ======================================================================== */
static bool check_and_report_errors(atomic_bool *stop_signal,
                                    WorkerArgs *workers, int n) {
    bool has_output = false;
    for (int i = 0; i < n; i++) {
        if (workers[i].errlen > 0) { has_output = true; break; }
    }

    if (atomic_load(stop_signal) || has_output) {
        if (atomic_load(stop_signal))
            fprintf(stderr, "\n*** ERRORS ENCOUNTERED ***\n");
        else
            fprintf(stderr, "\n*** WARNINGS/LOGS ***\n");

        for (int i = 0; i < n; i++) {
            if (workers[i].errlen > 0)
                fprintf(stderr, "%s", workers[i].errbuf);
        }
        return atomic_load(stop_signal);
    }
    return false;
}

/* ========================================================================
 *  Helper: initialise WorkerArgs array
 * ======================================================================== */
static WorkerArgs *alloc_workers(int n, const BenchConfig *cfg,
                                 int files_per_thread, int remainder,
                                 atomic_bool *stop_signal) {
    WorkerArgs *wa = calloc((size_t)n, sizeof(WorkerArgs));
    if (!wa) { fprintf(stderr, "Fatal: out of memory\n"); exit(1); }
    for (int i = 0; i < n; i++) {
        wa[i].thread_id   = i;
        wa[i].file_count  = files_per_thread + (i < remainder ? 1 : 0);
        wa[i].config      = *cfg;
        wa[i].stop_signal = stop_signal;
        wa[i].errlen      = 0;
        wa[i].errbuf[0]   = '\0';
        memset(&wa[i].stats, 0, sizeof(ThreadStats));
        lat_init(&wa[i].stats.latencies_us);
    }
    return wa;
}

static void free_workers(WorkerArgs *wa, int n) {
    for (int i = 0; i < n; i++)
        lat_free(&wa[i].stats.latencies_us);
    free(wa);
}

/* ========================================================================
 *  Main benchmark driver
 * ======================================================================== */
static int do_bench(BenchConfig *cfg) {
    /* Build unique subdirectory */
    char hex[16];
    generate_hex_suffix(hex, sizeof(hex));
    snprintf(cfg->subdir, sizeof(cfg->subdir), "%s/%s%s",
             cfg->base_path, cfg->dir_prefix, hex);

    printf("Benchmark Configuration:\n");
    printf("  Threads: %d | Iterations: %d\n", cfg->num_threads, cfg->iterations);
    printf("  Files: %d | Size: %lu\n", cfg->num_files, (unsigned long)cfg->file_size);
    printf("  Block Size: %lu\n", (unsigned long)cfg->block_size);
    printf("  Base Path: %s\n", cfg->base_path);
    printf("  Subdirectory: %s\n", cfg->subdir);

    if (mkdir(cfg->subdir, 0755) < 0) {
        fprintf(stderr, "Failed to create bench directory '%s': %s\n",
                cfg->subdir, strerror(errno));
        return 1;
    }

    int files_per_thread = cfg->num_files / cfg->num_threads;
    int remainder = cfg->num_files % cfg->num_threads;

    /* Per-iteration rate accumulators (max iterations = 1000 should be plenty) */
    double write_mbps[1000], write_fps[1000];
    double read_mbps[1000],  read_fps[1000];
    double rename_fps_arr[1000];
    int iter_count = 0;

    /* Cross-iteration latency accumulators */
    LatArray all_write_lat, all_read_lat, all_rename_lat;
    lat_init(&all_write_lat);
    lat_init(&all_read_lat);
    lat_init(&all_rename_lat);

    atomic_bool stop_signal = false;

    for (int iter = 1; iter <= cfg->iterations; iter++) {
        printf("\n--- Iteration %d of %d ---\n", iter, cfg->iterations);

        /* ----- WRITE PHASE ----- */
        printf("Starting Write Phase...\n");
        WorkerArgs *wa = alloc_workers(cfg->num_threads, cfg,
                                       files_per_thread, remainder, &stop_signal);
        pthread_t *threads = calloc((size_t)cfg->num_threads, sizeof(pthread_t));

        double t_start = time_us();

        for (int i = 0; i < cfg->num_threads; i++)
            pthread_create(&threads[i], NULL, bench_write_worker, &wa[i]);
        for (int i = 0; i < cfg->num_threads; i++)
            pthread_join(threads[i], NULL);

        double t_end = time_us();

        if (check_and_report_errors(&stop_signal, wa, cfg->num_threads)) {
            free_workers(wa, cfg->num_threads); free(threads);
            return 1;
        }

        uint64_t total_bytes = 0, total_files = 0;
        LatArray iter_lat;
        lat_init(&iter_lat);
        for (int i = 0; i < cfg->num_threads; i++) {
            total_bytes += wa[i].stats.bytes_transferred;
            total_files += wa[i].stats.files;
            lat_extend(&iter_lat, &wa[i].stats.latencies_us);
        }
        lat_extend(&all_write_lat, &iter_lat);

        double elapsed_s = (t_end - t_start) / 1e6;
        double w_rate = (double)total_bytes / 1024.0 / 1024.0 / elapsed_s;
        double w_fps  = (double)total_files / elapsed_s;
        double w_avg_lat_ms = iter_lat.size == 0 ? 0.0 : ({
            double s = 0; for (size_t j = 0; j < iter_lat.size; j++) s += iter_lat.data[j];
            s / iter_lat.size / 1000.0;
        });

        write_mbps[iter_count] = w_rate;
        write_fps[iter_count]  = w_fps;

        printf("  Write: ");
        if (cfg->file_size > 0) printf("%.2f MB/s, ", w_rate);
        printf("%.2f files/s, avg latency: %.3f ms (%.2fs)\n",
               w_fps, w_avg_lat_ms, elapsed_s);

        lat_free(&iter_lat);
        free_workers(wa, cfg->num_threads);
        free(threads);

        /* ----- CACHE CLEAR ----- */
        printf("Dropping page caches...\n");
        attempt_drop_caches();

        /* ----- READ PHASE ----- */
        printf("Starting Read Phase...\n");
        wa = alloc_workers(cfg->num_threads, cfg,
                           files_per_thread, remainder, &stop_signal);
        threads = calloc((size_t)cfg->num_threads, sizeof(pthread_t));

        t_start = time_us();

        for (int i = 0; i < cfg->num_threads; i++)
            pthread_create(&threads[i], NULL, bench_read_worker, &wa[i]);
        for (int i = 0; i < cfg->num_threads; i++)
            pthread_join(threads[i], NULL);

        t_end = time_us();

        if (check_and_report_errors(&stop_signal, wa, cfg->num_threads)) {
            free_workers(wa, cfg->num_threads); free(threads);
            return 1;
        }

        total_bytes = 0; total_files = 0;
        lat_init(&iter_lat);
        for (int i = 0; i < cfg->num_threads; i++) {
            total_bytes += wa[i].stats.bytes_transferred;
            total_files += wa[i].stats.files;
            lat_extend(&iter_lat, &wa[i].stats.latencies_us);
        }
        lat_extend(&all_read_lat, &iter_lat);

        elapsed_s = (t_end - t_start) / 1e6;
        double r_rate = (double)total_bytes / 1024.0 / 1024.0 / elapsed_s;
        double r_fps  = (double)total_files / elapsed_s;
        double r_avg_lat_ms = iter_lat.size == 0 ? 0.0 : ({
            double s = 0; for (size_t j = 0; j < iter_lat.size; j++) s += iter_lat.data[j];
            s / iter_lat.size / 1000.0;
        });

        read_mbps[iter_count] = r_rate;
        read_fps[iter_count]  = r_fps;

        printf("  Read:  ");
        if (cfg->file_size > 0) printf("%.2f MB/s, ", r_rate);
        printf("%.2f files/s, avg latency: %.3f ms (%.2fs)\n",
               r_fps, r_avg_lat_ms, elapsed_s);

        lat_free(&iter_lat);
        free_workers(wa, cfg->num_threads);
        free(threads);

        /* ----- RENAME PHASE ----- */
        printf("Starting Rename Phase...\n");
        wa = alloc_workers(cfg->num_threads, cfg,
                           files_per_thread, remainder, &stop_signal);
        threads = calloc((size_t)cfg->num_threads, sizeof(pthread_t));

        t_start = time_us();

        for (int i = 0; i < cfg->num_threads; i++)
            pthread_create(&threads[i], NULL, bench_rename_worker, &wa[i]);
        for (int i = 0; i < cfg->num_threads; i++)
            pthread_join(threads[i], NULL);

        t_end = time_us();

        if (check_and_report_errors(&stop_signal, wa, cfg->num_threads)) {
            free_workers(wa, cfg->num_threads); free(threads);
            return 1;
        }

        total_files = 0;
        lat_init(&iter_lat);
        for (int i = 0; i < cfg->num_threads; i++) {
            total_files += wa[i].stats.files;
            lat_extend(&iter_lat, &wa[i].stats.latencies_us);
        }
        lat_extend(&all_rename_lat, &iter_lat);

        elapsed_s = (t_end - t_start) / 1e6;
        double ren_fps = (double)total_files / elapsed_s;
        double ren_avg_lat_ms = iter_lat.size == 0 ? 0.0 : ({
            double s = 0; for (size_t j = 0; j < iter_lat.size; j++) s += iter_lat.data[j];
            s / iter_lat.size / 1000.0;
        });

        rename_fps_arr[iter_count] = ren_fps;

        printf("  Rename: %.2f renames/s, avg latency: %.3f ms (%.2fs)\n",
               ren_fps, ren_avg_lat_ms, elapsed_s);

        lat_free(&iter_lat);
        free_workers(wa, cfg->num_threads);
        free(threads);

        iter_count++;

        /* ----- INTER-ITERATION CLEANUP ----- */
        if (iter < cfg->iterations) {
            printf("Cleaning up for next iteration...\n");
            atomic_store(&stop_signal, false);
            wa = alloc_workers(cfg->num_threads, cfg,
                               files_per_thread, remainder, &stop_signal);
            threads = calloc((size_t)cfg->num_threads, sizeof(pthread_t));

            for (int i = 0; i < cfg->num_threads; i++)
                pthread_create(&threads[i], NULL, bench_cleanup_worker, &wa[i]);
            for (int i = 0; i < cfg->num_threads; i++)
                pthread_join(threads[i], NULL);

            if (check_and_report_errors(&stop_signal, wa, cfg->num_threads)) {
                free_workers(wa, cfg->num_threads); free(threads);
                return 1;
            }
            free_workers(wa, cfg->num_threads);
            free(threads);
        }
    }

    /* ==== FINAL REPORT ==== */
    printf("\n\n*** Final Report ***\n");

    if (cfg->file_size > 0) {
        print_statistics("Write Throughput", write_mbps, iter_count, "MB/s");
        print_statistics("Read Throughput",  read_mbps,  iter_count, "MB/s");
    }
    print_statistics("File Creates",      write_fps,      iter_count, "files/s");
    print_statistics("File Reads (Opens)", read_fps,       iter_count, "files/s");
    print_statistics("File Renames",       rename_fps_arr, iter_count, "renames/s");

    print_latency_statistics("Write",  &all_write_lat);
    print_latency_statistics("Read",   &all_read_lat);
    print_latency_statistics("Rename", &all_rename_lat);

    lat_free(&all_write_lat);
    lat_free(&all_read_lat);
    lat_free(&all_rename_lat);

    /* ==== FINAL CLEANUP ==== */
    if (cfg->cleanup) {
        printf("\nCleaning up...\n");
        atomic_store(&stop_signal, false);
        WorkerArgs *wa = alloc_workers(cfg->num_threads, cfg,
                                       files_per_thread, remainder, &stop_signal);
        pthread_t *threads = calloc((size_t)cfg->num_threads, sizeof(pthread_t));

        for (int i = 0; i < cfg->num_threads; i++)
            pthread_create(&threads[i], NULL, bench_cleanup_worker, &wa[i]);
        for (int i = 0; i < cfg->num_threads; i++)
            pthread_join(threads[i], NULL);

        check_and_report_errors(&stop_signal, wa, cfg->num_threads);
        free_workers(wa, cfg->num_threads);
        free(threads);

        if (rmdir(cfg->subdir) < 0) {
            fprintf(stderr, "Warning: Failed to cleanup (rmdir) %s: %s\n",
                    cfg->subdir, strerror(errno));
        }
    }

    return 0;
}

/* ========================================================================
 *  Main — argument parsing with getopt_long
 * ======================================================================== */
static void print_usage(const char *prog) {
    printf("Usage: %s [options]\n\n", prog);
    printf("POSIX filesystem benchmark (write, read, rename with latency).\n");
    printf("Companion to cephfs-tool — uses standard syscalls instead of libcephfs.\n\n");
    printf("Options:\n");
    printf("  -h, --help                 Show this help\n");
    printf("  -p, --path DIR             Filesystem path to benchmark on (required)\n");
    printf("  -t, --threads N            Number of threads          [default: 1]\n");
    printf("  -n, --iterations N         Number of iterations       [default: 1]\n");
    printf("  -f, --files N              Total number of files      [default: 100]\n");
    printf("  -s, --size SIZE            File size (e.g. 4MB, 0)    [default: 4MB]\n");
    printf("  -b, --block-size SIZE      IO block size (e.g. 1MB)   [default: 4MB]\n");
    printf("      --fsync-every SIZE     Call fsync every N bytes    [default: 0]\n");
    printf("      --prefix STR           Filename prefix             [default: benchmark_]\n");
    printf("      --dir-prefix STR       Directory prefix            [default: bench_run_]\n");
    printf("      --no-cleanup           Disable cleanup of files\n");
    printf("\nSize suffixes: K, M, G, T (e.g. 128M, 4GB, 512K)\n");
}

int main(int argc, char **argv) {
    /* Disable stdout buffering so output streams in real-time
     * (important when running inside a container via oc logs -f) */
    setvbuf(stdout, NULL, _IOLBF, 0);
    setvbuf(stderr, NULL, _IOLBF, 0);

    BenchConfig cfg;
    memset(&cfg, 0, sizeof(cfg));

    /* Defaults */
    cfg.num_threads = 1;
    cfg.iterations  = 1;
    cfg.num_files   = 100;
    cfg.cleanup     = true;
    strncpy(cfg.prefix, "benchmark_", sizeof(cfg.prefix) - 1);
    strncpy(cfg.dir_prefix, "bench_run_", sizeof(cfg.dir_prefix) - 1);

    const char *size_str       = "4MB";
    const char *block_size_str = "4MB";
    const char *fsync_str      = "0";
    bool no_cleanup = false;
    bool path_set   = false;

    static struct option long_opts[] = {
        {"help",        no_argument,       NULL, 'h'},
        {"path",        required_argument, NULL, 'p'},
        {"threads",     required_argument, NULL, 't'},
        {"iterations",  required_argument, NULL, 'n'},
        {"files",       required_argument, NULL, 'f'},
        {"size",        required_argument, NULL, 's'},
        {"block-size",  required_argument, NULL, 'b'},
        {"fsync-every", required_argument, NULL,  1 },
        {"prefix",      required_argument, NULL,  2 },
        {"dir-prefix",  required_argument, NULL,  3 },
        {"no-cleanup",  no_argument,       NULL,  4 },
        {NULL, 0, NULL, 0}
    };

    int opt;
    while ((opt = getopt_long(argc, argv, "hp:t:n:f:s:b:", long_opts, NULL)) != -1) {
        switch (opt) {
        case 'h':
            print_usage(argv[0]);
            return 0;
        case 'p':
            strncpy(cfg.base_path, optarg, sizeof(cfg.base_path) - 1);
            path_set = true;
            break;
        case 't':
            cfg.num_threads = atoi(optarg);
            break;
        case 'n':
            cfg.iterations = atoi(optarg);
            break;
        case 'f':
            cfg.num_files = atoi(optarg);
            break;
        case 's':
            size_str = optarg;
            break;
        case 'b':
            block_size_str = optarg;
            break;
        case 1: /* --fsync-every */
            fsync_str = optarg;
            break;
        case 2: /* --prefix */
            strncpy(cfg.prefix, optarg, sizeof(cfg.prefix) - 1);
            break;
        case 3: /* --dir-prefix */
            strncpy(cfg.dir_prefix, optarg, sizeof(cfg.dir_prefix) - 1);
            break;
        case 4: /* --no-cleanup */
            no_cleanup = true;
            break;
        default:
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!path_set) {
        fprintf(stderr, "Error: --path is required.\n");
        print_usage(argv[0]);
        return 1;
    }

    if (cfg.num_threads < 1) {
        fprintf(stderr, "Error: --threads must be >= 1\n");
        return 1;
    }
    if (cfg.num_files < 1) {
        fprintf(stderr, "Error: --files must be >= 1\n");
        return 1;
    }
    if (cfg.iterations < 1 || cfg.iterations > 1000) {
        fprintf(stderr, "Error: --iterations must be 1..1000\n");
        return 1;
    }

    cfg.cleanup          = !no_cleanup;
    cfg.file_size        = parse_size(size_str);
    cfg.block_size       = parse_size(block_size_str);
    cfg.fsync_every_bytes = parse_size(fsync_str);

    if (cfg.block_size == 0) {
        fprintf(stderr, "Error: --block-size must be > 0\n");
        return 1;
    }

    /* Strip trailing slash from base_path */
    size_t plen = strlen(cfg.base_path);
    while (plen > 1 && cfg.base_path[plen - 1] == '/')
        cfg.base_path[--plen] = '\0';

    return do_bench(&cfg);
}
