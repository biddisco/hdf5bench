/*
 * bp5bench -- ADIOS2 BP5 aggregation IO microbenchmark.
 *
 * Mirrors hdf5bench (same payload pattern, per-iteration timing, CSVData-2
 * output) so HDF5 and BP5 numbers land on the same axes: every iteration
 * opens a fresh .bp dataset, writes the payload, commits and closes, with
 * barriers around each phase and MPI reductions for the rank statistics.
 *
 * BP5 aggregation parameters follow the ADIOS2 aggregation docs:
 *   AggregationType  TwoLevelShm (default) | EveryoneWritesSerial |
 *                    EveryoneWrites | DataSizeBased
 *   NumAggregators   how many ranks write to disk (default: one per node)
 *   NumSubFiles      how many files they write (default: one per aggregator)
 * The output is always ONE logical .bp dataset; NumAggregators/NumSubFiles
 * only control how it is physically gathered/fragmented.
 */

#include <adios2.h>

#include <mpi.h>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <unistd.h>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>

#define VERSION "1.0"

static const double GB = 1e9;
static const double GiB = 1073741824.0;
static const char *DATASET_NAME = "bp5bench";

static const char *AGG_TYPES[] = {"TwoLevelShm", "EveryoneWritesSerial",
                                  "EveryoneWrites", "DataSizeBased"};

struct stats {
    double max, min, mean, std;
};

static void collect_stats(double local, struct stats *s, int size) {
    double sum = 0, sum2 = 0;
    MPI_Reduce(&local, &s->max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local, &s->min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local, &sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local, &sum2, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (size > 0) {
        s->mean = sum / size;
        s->std = sqrt(sum2 / size - s->mean * s->mean);
    }
}

static void usage(int rank) {
    if (rank == 0) {
        printf("Usage:\n");
        printf("  -t total_size_bytes OR -p per_rank_size_bytes\n");
        printf("  -f num_fields\n");
        printf("  [-o output_prefix]\n");
        printf("  [-i num_iterations]\n");
        printf("  [-A aggregation_type]  TwoLevelShm (default) |\n"
               "                         EveryoneWritesSerial | EveryoneWrites |\n"
               "                         DataSizeBased\n");
        printf("  [-n num_aggregators]   ranks that write to disk\n");
        printf("  [-F num_sub_files]     files the aggregators write\n");
        printf("  --no-fsync  do NOT fsync: the timed region includes a real fsync of\n"
               "              the dataset; disabling measures kernel page-cache writes,\n"
               "              not disk bandwidth\n");
    }
}

/* create the parent directory of the output prefix (rank 0 does it and
 * broadcasts the result); mirrors hdf5bench */
static int create_output_dir(const std::string &prefix, int rank) {
    int dirStatus = 0;
    if (rank == 0) {
        std::filesystem::path outDir = std::filesystem::path(prefix).parent_path();
        if (!outDir.empty()) {
            std::error_code ec;
            if (!std::filesystem::create_directories(outDir, ec) && ec) {
                fprintf(stderr, "ERROR: cannot create output directory %s: %s\n",
                        outDir.c_str(), ec.message().c_str());
                dirStatus = 1;
            }
        }
    }
    MPI_Bcast(&dirStatus, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return dirStatus;
}

/* fsync every file in the dataset directory (and the directory itself):
 * ADIOS2 Close() writes through the kernel page cache, so without this
 * a truncated/re-created dataset may never reach the disks */
static void sync_dataset(const std::string &dirname) {
    std::error_code ec;
    for (const auto &entry : std::filesystem::directory_iterator(dirname, ec)) {
        int fd = open(entry.path().c_str(), O_RDONLY);
        if (fd >= 0) {
            fsync(fd);
            close(fd);
        }
    }
    int dirfd = open(dirname.c_str(), O_RDONLY);
    if (dirfd >= 0) {
        fsync(dirfd);
        close(dirfd);
    }
}

int main(int argc, char **argv) {
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, nullptr);

    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    size_t total_size = 0, per_rank_size = 0;
    int num_fields = 1;
    int iterations = 1;
    int num_aggregators = 0;   // 0 = unset, ADIOS2 default (one per node)
    int use_fsync = 1;   // default ON: without fsync the numbers measure
                         // page-cache writes, not disk bandwidth
    int num_sub_files = 0;     // 0 = unset, derived from aggregators
    std::string agg_type;      // empty = unset, ADIOS2 default (TwoLevelShm)
    std::string output_prefix = "bp5bench_dump";

    for (int i = 1; i < argc; i++) {
        if      (strcmp(argv[i], "-t") == 0) total_size = atoll(argv[++i]);
        else if (strcmp(argv[i], "-p") == 0) per_rank_size = atoll(argv[++i]);
        else if (strcmp(argv[i], "-f") == 0) num_fields = atoi(argv[++i]);
        else if (strcmp(argv[i], "-i") == 0) iterations = atoi(argv[++i]);
        else if (strcmp(argv[i], "-A") == 0) agg_type = argv[++i];
        else if (strcmp(argv[i], "-n") == 0) num_aggregators = atoi(argv[++i]);
        else if (strcmp(argv[i], "-F") == 0) num_sub_files = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-fsync") == 0) use_fsync = 0;
        else if (strcmp(argv[i], "-o") == 0) output_prefix = argv[++i];
        else {
            if (rank == 0) { fprintf(stderr, "ERROR: unknown argument %s\n", argv[i]); usage(rank); }
            MPI_Finalize();
            return 1;
        }
    }

    if ((total_size == 0 && per_rank_size == 0) ||
        (total_size && per_rank_size)) {
        usage(rank);
        MPI_Finalize();
        return 1;
    }
    if (total_size) per_rank_size = total_size / size;
    if (per_rank_size == 0) {
        if (rank == 0) fprintf(stderr, "ERROR: per-rank size must be greater than zero\n");
        MPI_Finalize();
        return 1;
    }
    if (num_fields <= 0) num_fields = 1;
    if (iterations <= 0) iterations = 1;
    if (num_aggregators < 0 || num_sub_files < 0) {
        if (rank == 0) fprintf(stderr, "ERROR: -n/-F must be positive\n");
        MPI_Finalize();
        return 1;
    }
    if (!agg_type.empty()) {
        bool ok = false;
        for (const char *t : AGG_TYPES)
            if (agg_type == t) { ok = true; break; }
        if (!ok) {
            if (rank == 0)
                fprintf(stderr, "ERROR: unknown aggregation type '%s'\n", agg_type.c_str());
            MPI_Finalize();
            return 1;
        }
    }

    if (create_output_dir(output_prefix, rank) != 0) {
        MPI_Finalize();
        return 1;
    }

    size_t elems_rank = per_rank_size / sizeof(double);
    size_t elems_field = elems_rank / num_fields;
    size_t local_bytes = elems_field * sizeof(double) * num_fields;
    double total_bytes = (double)local_bytes * size;

    double *data = (double *)malloc(elems_field * sizeof(double));
    for (size_t i = 0; i < elems_field; i++) data[i] = rank + i * 1e-3;

    // ---------------------------
    // ADIOS2 setup
    // ---------------------------
    adios2::ADIOS adios(MPI_COMM_WORLD);
    adios2::IO io = adios.DeclareIO("bp5bench");
    io.SetEngine("BP5");
    if (!agg_type.empty()) io.SetParameter("AggregationType", agg_type);
    if (num_aggregators > 0)
        io.SetParameter("NumAggregators", std::to_string(num_aggregators));
    if (num_sub_files > 0)
        io.SetParameter("NumSubFiles", std::to_string(num_sub_files));

    // shared-file layout: each rank owns a contiguous block of each variable
    uint64_t gsize = elems_field * size;
    uint64_t start = (uint64_t)rank * elems_field;
    std::vector<adios2::Variable<double>> vars;
    for (int f = 0; f < num_fields; f++) {
        char name[64];
        snprintf(name, sizeof(name), "%s_%d", DATASET_NAME, f);
        vars.push_back(io.DefineVariable<double>(
            name, adios2::Dims{gsize}, adios2::Dims{start}, adios2::Dims{elems_field}));
    }

    // CSVData-2 summary: one line per iteration (rank 0), flushed immediately
    FILE *csv = nullptr;
    if (rank == 0) {
        csv = fopen("io_summary.csv", "w");
        if (!csv) fprintf(stderr, "ERROR: cannot open io_summary.csv for writing\n");
    }
    {
        int csvStatus = (rank == 0 && !csv) ? 1 : 0;
        MPI_Bcast(&csvStatus, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (csvStatus == 1) {
            MPI_Finalize();
            return 1;
        }
    }

    // the BP5 dataset is a directory named exactly after the output prefix
    // (ADIOS2 2.12 does not append a .bp suffix); BP5 Open appends steps to
    // an existing dataset, so remove the previous one before every iteration
    // to keep each iteration a fresh, comparable single-step dataset
    const std::string &dirname = output_prefix;

    for (int iter = 1; iter <= iterations; iter++) {
        // fresh dataset per iteration (BP5 Open appends steps to an existing
        // file, so remove the previous one first)
        if (rank == 0) {
            std::error_code ec;
            std::filesystem::remove_all(dirname, ec);
        }
        MPI_Barrier(MPI_COMM_WORLD);

        double t_start, t_open = 0, t_put = 0, t_endstep = 0, t_close = 0;

        MPI_Barrier(MPI_COMM_WORLD);
        t_start = MPI_Wtime();

        adios2::Engine writer = io.Open(output_prefix, adios2::Mode::Write);
        double t1 = MPI_Wtime();

        for (int f = 0; f < num_fields; f++) writer.Put<double>(vars[f], data);
        double t2 = MPI_Wtime();

        writer.EndStep();
        double t3 = MPI_Wtime();

        writer.Close();
        if (use_fsync) sync_dataset(dirname);
        double t4 = MPI_Wtime();

        MPI_Barrier(MPI_COMM_WORLD);
        double t_end = MPI_Wtime();

        // ---------------------------
        // REDUCTION
        // ---------------------------
        double t_total = t_end - t_start;
        struct stats stats_open, stats_put, stats_endstep, stats_close;

        collect_stats(t_open, &stats_open, size);
        collect_stats(t_put, &stats_put, size);
        collect_stats(t_endstep, &stats_endstep, size);
        collect_stats(t_close, &stats_close, size);

        if (rank == 0) {
            printf("===== BEGIN REPORT v%s =====\n", VERSION);
            printf("Ranks: %d\nFields: %d\nPer-rank size: %zu bytes\n", size, num_fields,
                   local_bytes);
            printf("Aggregation: %s\nNumAggregators: %s\nNumSubFiles: %s\n",
                   agg_type.empty() ? "TwoLevelShm (default)" : agg_type.c_str(),
                   num_aggregators > 0 ? std::to_string(num_aggregators).c_str() : "default",
                   num_sub_files > 0 ? std::to_string(num_sub_files).c_str() : "default");
            printf("Total data: %.3f GiB\n", total_bytes / GiB);
            printf("Iteration: %i of %i\n", iter, iterations);
            printf("Fsync: %s\n", use_fsync ? "yes" : "no");
            printf("\n");
            printf("Open:     %11.6f s   Put: %11.6f s   EndStep: %11.6f s   Close: %11.6f s "
                   "(max over ranks)\n",
                   stats_open.max, stats_put.max, stats_endstep.max, stats_close.max);
            printf("Total time: %11.6f s\n", t_total);
            printf("Bandwidth: %8.3f GiB/s\n", total_bytes / t_total / GiB);
            printf("===== END REPORT =====\n\n");
            fflush(stdout);

            // CSVData-2 line for this iteration (phase max/min/mean/std)
            fprintf(csv,
                    "CSVData-2"
                    ", benchmark, bp5bench"
                    ", iteration, %d"
                    ", iterations, %d"
                    ", ranks, %d"
                    ", fields, %d"
                    ", per_rank_bytes, %zu"
                    ", total_bytes, %.8g"
                    ", aggregation_type, %s"
                    ", num_aggregators, %s"
                    ", num_sub_files, %s"
                    ", fsync, %d"
                    ", open_max_s, %.8g"
                    ", open_min_s, %.8g"
                    ", open_mean_s, %.8g"
                    ", open_std_s, %.8g"
                    ", put_max_s, %.8g"
                    ", put_min_s, %.8g"
                    ", put_mean_s, %.8g"
                    ", put_std_s, %.8g"
                    ", endstep_max_s, %.8g"
                    ", endstep_min_s, %.8g"
                    ", endstep_mean_s, %.8g"
                    ", endstep_std_s, %.8g"
                    ", close_max_s, %.8g"
                    ", close_min_s, %.8g"
                    ", close_mean_s, %.8g"
                    ", close_std_s, %.8g"
                    ", total_s, %.8g"
                    ", bandwidth_GiB_s, %.8g"
                    "\n",
                    iter, iterations, size, num_fields, local_bytes, total_bytes,
                    agg_type.empty() ? "default" : agg_type.c_str(),
                    num_aggregators > 0 ? std::to_string(num_aggregators).c_str() : "default",
                    num_sub_files > 0 ? std::to_string(num_sub_files).c_str() : "default",
                    use_fsync,
                    stats_open.max, stats_open.min, stats_open.mean, stats_open.std,
                    stats_put.max, stats_put.min, stats_put.mean, stats_put.std,
                    stats_endstep.max, stats_endstep.min, stats_endstep.mean, stats_endstep.std,
                    stats_close.max, stats_close.min, stats_close.mean, stats_close.std, t_total,
                    total_bytes / t_total / GiB);
            fflush(csv);
        }
    }

    free(data);

    if (rank == 0 && csv) fclose(csv);

    MPI_Finalize();
    return 0;
}
