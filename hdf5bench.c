//
// uenv start  prgenv-gnu/25.11:v1 --view=default
// h5cc -o hdf5bench hdf5bench.c
//
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <mpi.h>
#include <hdf5.h>
#include <math.h>

extern char **environ;

const float GiB = 1024*1024*1024;
const float GB  = 1000*1000*1000;

#define VERSION "1.1"
#define FILENAME "benchmark"
#define DATASET_NAME "field"

struct stats
{
    double min, max;
    double mean, std;
};

void usage(int rank) {
    if (rank == 0) {
        printf("Usage:\n");
        printf("  -m [shared|perrank]\n");
        printf("  -t total_size_bytes OR -p per_rank_size_bytes\n");
        printf("  -f num_fields\n");
        printf("  [-a alignment_bytes]\n");
        printf("  [-T alignment_threshold_bytes]\n");
        printf("  [-c chunk_elements]\n");
        printf("  [-o output_prefix]\n");
        printf("  [-i num_iterations]\n");
        printf("  [-v vfd]  mpio (default) or subfiling\n");
        printf("  [-S stripe_size_bytes]  subfiling stripe size (default 33554432 = 32 MiB;\n"
               "                          subfiling only; overrides H5FD_SUBFILING_STRIPE_SIZE)\n");
        printf("  [-I]  subfiling: select every-Nth-rank IOCs; the stride N MUST be set via\n"
               "        the environment variable H5FD_SUBFILING_IOC_SELECTION_CRITERIA\n"
               "        (subfiling only)\n");
        printf("  --no-fsync  do NOT fsync: H5Fflush only reaches the kernel page\n"
               "              cache, and re-created files can be dropped without ever\n"
               "              touching disk -- the numbers then measure cache writes,\n"
               "              not disk bandwidth (fsync is the default)\n");
        printf("  [--printenv]\n");
    }
}

void collect_stats(double v, struct stats *stats, int N)
{
    double sum, sq_sum;
    double v2 = v * v;

    MPI_Reduce(&v,  &sum,       1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&v2, &sq_sum,    1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&v,  &stats->min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&v,  &stats->max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    stats->mean = sum / N;
    stats->std  = sqrt((sq_sum / N) - stats->mean * stats->mean);
}

int main(int argc, char **argv) {

    char mode[16] = "shared";
    char scaling[16] = "weak";
    size_t total_size = 0, per_rank_size = 0;
    int num_fields = 1;
    int print_env = 0;

    size_t alignment = 0, threshold = 0;
    hsize_t chunk_size = 0;

    char output_prefix[4096-256] = "benchmark";
    char filename[4096];

    int iterations = 1;
    int use_subfiling = 0;
    int use_fsync = 1;   // default ON: without fsync the numbers measure
                         // page-cache writes, not disk bandwidth
    int ioc_every_nth = 0;         // -I: SELECT_IOC_EVERY_NTH_RANK (N from env)
    size_t user_stripe_size = 0;   // -S: 0 = unset, driver default (32 MiB)
    int stripe_given = 0;          // -S seen (0 is not a valid stripe size)
    char vfd_error[64] = "";       // invalid -v argument, reported after init

    // ---------------------------
    // Parse args
    // ---------------------------
    for (int i = 1; i < argc; i++) {
        if      (strcmp(argv[i], "-m") == 0) strncpy(mode, argv[++i], sizeof(mode)-1);
        else if (strcmp(argv[i], "-t") == 0) total_size = atoll(argv[++i]);
        else if (strcmp(argv[i], "-p") == 0) per_rank_size = atoll(argv[++i]);
        else if (strcmp(argv[i], "-f") == 0) num_fields = atoi(argv[++i]);
        else if (strcmp(argv[i], "-a") == 0) alignment = atoll(argv[++i]);
        else if (strcmp(argv[i], "-T") == 0) threshold = atoll(argv[++i]);
        else if (strcmp(argv[i], "-c") == 0) chunk_size = atoll(argv[++i]);
        else if (strcmp(argv[i], "-i") == 0) iterations = atoi(argv[++i]);
        else if (strcmp(argv[i], "-v") == 0) {
            if (strcmp(argv[++i], "subfiling") == 0) use_subfiling = 1;
            else if (strcmp(argv[i], "mpio") != 0) {
                // rank is not known yet (before MPI_Init): defer the error
                snprintf(vfd_error, sizeof(vfd_error), "%s", argv[i]);
            }
        }
        else if (strcmp(argv[i], "-S") == 0) {
            user_stripe_size = atoll(argv[++i]);
            stripe_given = 1;
        }
        else if (strcmp(argv[i], "-I") == 0) ioc_every_nth = 1;
        else if (strcmp(argv[i], "--no-fsync") == 0) use_fsync = 0;
        else if (strcmp(argv[i], "-o") == 0) strncpy(output_prefix, argv[++i], sizeof(output_prefix)-1);
        else if (strcmp(argv[i], "--printenv") == 0) print_env = 1;
    }

    if (print_env)
    {
        setenv("MPICH_MPIIO_HINTS_DISPLAY", "1", 1);
        setenv("MPICH_MPIIO_STATS", "1", 1);
    }
    /* subfiling VFD requires MPI_THREAD_MULTIPLE */
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);

    int rank, size, rank_comm;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if ((total_size == 0 && per_rank_size == 0) ||
        (total_size && per_rank_size)) {
        usage(rank);
        MPI_Finalize();
        return 1;
    }
    if (vfd_error[0]) {
        if (rank == 0)
            fprintf(stderr, "ERROR: unknown VFD '%s' (expected mpio or subfiling)\n", vfd_error);
        MPI_Finalize();
        return 1;
    }
    if (use_subfiling && stripe_given && user_stripe_size == 0) {
        if (rank == 0) fprintf(stderr, "ERROR: -S requires a stripe size > 0\n");
        MPI_Finalize();
        return 1;
    }
    if (!use_subfiling && (user_stripe_size || ioc_every_nth)) {
        if (rank == 0)
            fprintf(stderr, "ERROR: -S/-I are subfiling options; add -v subfiling\n");
        MPI_Finalize();
        return 1;
    }
    if (ioc_every_nth && !getenv("H5FD_SUBFILING_IOC_SELECTION_CRITERIA")) {
        // the stride N for SELECT_IOC_EVERY_NTH_RANK is only read from the
        // environment (there is no FAPL field for it)
        if (rank == 0)
            fprintf(stderr, "ERROR: -I needs the IOC stride N in the environment: "
                            "export H5FD_SUBFILING_IOC_SELECTION_CRITERIA=<N>\n");
        MPI_Finalize();
        return 1;
    }

    if (print_env && rank == 0)
    {
        int found=0;
        for (char **env = environ; *env != NULL; env++) 
        {
            if (strstr(*env, "MPIIO") != NULL) 
            {
                printf("%s\n", *env);
                found=1;
            }
        }
        if (!found)
        {
            printf("NO MPIIO ENVVARS FOUND\n");
        }
    }


    if (total_size > 0)
    {
        per_rank_size = total_size / size;
        strcpy(scaling, "strong");
    }

    // create the parent directory of the output prefix if needed (rank 0
    // does it and broadcasts the result, so no rank races on a missing
    // directory).  Campaign harnesses only create the per-run working
    // directory, not the output directory the -o prefix points into;
    // MPI_File_open then fails with "File does not exist".
    {
        int dirStatus = 0; // 0: ok, 1: error
        if (rank == 0)
        {
            char outDir[4096];
            strncpy(outDir, output_prefix, sizeof(outDir) - 1);
            outDir[sizeof(outDir) - 1] = '\0';
            char *slash = strrchr(outDir, '/');
            if (slash && slash != outDir)
            {
                *slash = '\0';
                if (mkdir(outDir, 0755) != 0 && errno != EEXIST)
                {
                    // tolerate existing parents; create_parents one level at a time
                    char *p = outDir + 1;
                    while ((slash = strchr(p, '/')) != NULL)
                    {
                        *slash = '\0';
                        mkdir(outDir, 0755); // ignore EEXIST
                        *slash = '/';
                        p = slash + 1;
                    }
                    if (mkdir(outDir, 0755) != 0 && errno != EEXIST)
                    {
                        if (rank == 0)
                            fprintf(stderr, "ERROR: cannot create output directory %s: %s\n",
                                    outDir, strerror(errno));
                        dirStatus = 1;
                    }
                }
            }
        }
        MPI_Bcast(&dirStatus, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (dirStatus == 1)
        {
            MPI_Finalize();
            return 1;
        }
    }

    size_t elems_rank = per_rank_size / sizeof(double);
    size_t elems_field = elems_rank / num_fields;

    double *data = malloc(elems_field * sizeof(double));
    for (size_t i = 0; i < elems_field; i++)
        data[i] = rank + i * 1e-3;


    if (strcmp(mode, "perrank") == 0)
        MPI_Comm_split(MPI_COMM_WORLD, rank, 0, &rank_comm);
    else
        rank_comm = MPI_COMM_WORLD;

    if (strcmp(mode, "perrank") == 0)
        sprintf(filename, "%s_rank_%d.h5", output_prefix, rank);
    else
        sprintf(filename, "%s_shared.h5", output_prefix);

    // CSVData-2 summary: one self-describing name, value line per iteration
    // (no header row), so runs concatenate into one file and stay readable;
    // see benchkit.plot.  Rank 0 writes and flushes after every iteration so
    // a killed run still leaves one line per completed iteration.
    FILE *csv = NULL;
    if (rank == 0) {
        csv = fopen("io_summary.csv", "w");
        if (!csv) {
            fprintf(stderr, "ERROR: cannot open io_summary.csv for writing\n");
        }
    }
    {
        int csvStatus = (rank == 0 && !csv) ? 1 : 0;
        MPI_Bcast(&csvStatus, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (csvStatus == 1) {
            MPI_Finalize();
            return 1;
        }
    }

    for (int iter = 1; iter <= iterations; iter++) {

        // ---------------------------
        // HDF5 setup
        // ---------------------------
        hid_t plist = H5Pcreate(H5P_FILE_ACCESS);
        H5Pset_fapl_mpio(plist, rank_comm, MPI_INFO_NULL);
        if (use_subfiling)
        {
#ifdef H5_HAVE_SUBFILING_VFD
            // stack the subfiling VFD on the mpio fapl.  Precedence:
            // CLI (-S/-I) > exported H5FD_SUBFILING_* env vars > driver
            // defaults (one IOC per node, 32 MiB stripes); env beats FAPL
            // at file-open time, so -S mediates through the env too.
            if (user_stripe_size) {
                char stripe[32];
                snprintf(stripe, sizeof(stripe), "%zu", user_stripe_size);
                setenv("H5FD_SUBFILING_STRIPE_SIZE", stripe, 1);
            }
            if (ioc_every_nth) {
                // select the method in the FAPL; the stride N comes from
                // H5FD_SUBFILING_IOC_SELECTION_CRITERIA (validated above)
                H5FD_subfiling_config_t sf;
                if (H5Pget_fapl_subfiling(plist, &sf) < 0) {
                    if (rank == 0) fprintf(stderr, "ERROR: H5Pget_fapl_subfiling failed\n");
                    MPI_Finalize();
                    return 1;
                }
                sf.shared_cfg.ioc_selection = SELECT_IOC_EVERY_NTH_RANK;
                if (H5Pset_fapl_subfiling(plist, &sf) < 0) {
                    if (rank == 0) fprintf(stderr, "ERROR: H5Pset_fapl_subfiling failed\n");
                    MPI_Finalize();
                    return 1;
                }
            }
            else if (H5Pset_fapl_subfiling(plist, NULL) < 0) {
                if (rank == 0) fprintf(stderr, "ERROR: H5Pset_fapl_subfiling failed\n");
                MPI_Finalize();
                return 1;
            }
#else
            if (rank == 0)
                fprintf(stderr, "ERROR: this HDF5 library was built without the subfiling VFD "
                                "(H5_HAVE_SUBFILING_VFD undefined); -s is not available\n");
            MPI_Finalize();
            return 1;
#endif
        }

        H5Pset_file_locking(plist, 0, 0);

        if (alignment > 0)
            H5Pset_alignment(plist, threshold, alignment);


        fflush(stdout);
        MPI_Barrier(MPI_COMM_WORLD);

        hid_t file = H5Fcreate(filename, H5F_ACC_TRUNC, H5P_DEFAULT, plist);
        MPI_Barrier(MPI_COMM_WORLD);

        H5Pclose(plist);

        hid_t dxpl = H5Pcreate(H5P_DATASET_XFER);
        if (strcmp(mode, "perrank") == 0)
            H5Pset_dxpl_mpio(dxpl, H5FD_MPIO_INDEPENDENT);
        else
            H5Pset_dxpl_mpio(dxpl, H5FD_MPIO_COLLECTIVE);

        double t_start, t_create = 0, t_write = 0;

        MPI_Barrier(MPI_COMM_WORLD);
        t_start = MPI_Wtime();

        for (int f = 0; f < num_fields; f++) {
            char name[64];
            sprintf(name, "%s_%d", DATASET_NAME, f);

            hsize_t gsize, lsize, start;

            if (strcmp(mode, "shared") == 0) {
                gsize = elems_field * size;
                lsize = elems_field;
                start = rank * elems_field;
            } else {
                gsize = elems_field;
                lsize = elems_field;
                start = 0;
            }

            hid_t filespace = H5Screate_simple(1, &gsize, NULL);

            // dataset creation properties
            hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
            if (chunk_size > 0)
                H5Pset_chunk(dcpl, 1, &chunk_size);

            double t1 = MPI_Wtime();
            hid_t dset = H5Dcreate(file, name, H5T_NATIVE_DOUBLE,
                                   filespace, H5P_DEFAULT, dcpl, H5P_DEFAULT);
            t_create += MPI_Wtime() - t1;

            H5Pclose(dcpl);

            H5Sselect_hyperslab(filespace, H5S_SELECT_SET,
                                &start, NULL, &lsize, NULL);

            hid_t memspace = H5Screate_simple(1, &lsize, NULL);

            t1 = MPI_Wtime();
            H5Dwrite(dset, H5T_NATIVE_DOUBLE, memspace, filespace, dxpl, data);
            t_write += MPI_Wtime() - t1;

            H5Sclose(memspace);
            H5Sclose(filespace);
            H5Dclose(dset);
        }

        MPI_Barrier(MPI_COMM_WORLD);
        double t_bar_write = MPI_Wtime();

        double t_flush_start = MPI_Wtime();
        H5Fflush(file, H5F_SCOPE_GLOBAL);
        if (use_fsync) {
            // H5Fflush only reaches the kernel page cache; sync the VFD
            // handle (an MPI_File under the mpio VFD, shared or per-rank)
            // so the timing covers actual disk arrival
            void *handle = NULL;
            if (H5Fget_vfd_handle(file, H5P_DEFAULT, &handle) >= 0 && handle)
                MPI_File_sync(*(MPI_File *)handle);
        }
        double t_flush = MPI_Wtime() - t_flush_start;

        MPI_Barrier(MPI_COMM_WORLD);
        double t_bar_flush = MPI_Wtime();

        double t_close_start = MPI_Wtime();
        H5Pclose(dxpl);
        H5Fclose(file);
        double t_close = MPI_Wtime() - t_close_start;

        MPI_Barrier(MPI_COMM_WORLD);
        double t_end = MPI_Wtime();

        // ---------------------------
        // REDUCTION
        // ---------------------------
        double t_total = t_end - t_start;
        struct stats stats_create, stats_write, stats_flush, stats_close;

        collect_stats(t_create, &stats_create, size);
        collect_stats(t_write,  &stats_write, size);
        collect_stats(t_flush,  &stats_flush, size);
        collect_stats(t_close,  &stats_close, size);

        double total_bytes = (double)per_rank_size * size;

        if (rank == 0) {
            printf("===== BEGIN REPORT v%s =====\n", VERSION);

            printf("Mode: %s\nScaling: %s\nRanks: %d\nFields: %d\n", mode, scaling, size, num_fields);
            printf("Output prefix: %s\n", output_prefix);
            printf("Per-rank size: %zu bytes = %.3f GB = %.3f GiB\n", per_rank_size, per_rank_size / GB, per_rank_size / GiB);
            if (alignment) printf("Alignment: %zu (threshold %zu)\n", alignment, threshold);
            if (chunk_size) printf("Chunk size: %llu elements\n", (unsigned long long)chunk_size);

            printf("Total data: %.3f GiB\n", total_bytes / GiB);
            printf("Iteration: %i of %i\n", iter, iterations);
            if (use_subfiling) {
                // env vars override the driver defaults at open time
                const char *ioc_per_node = getenv("H5FD_SUBFILING_IOC_PER_NODE");
                const char *stripe_size  = getenv("H5FD_SUBFILING_STRIPE_SIZE");
                if (ioc_every_nth) {
                    const char *criteria = getenv("H5FD_SUBFILING_IOC_SELECTION_CRITERIA");
                    printf("Subfiling: yes (every %s-th rank is an IOC, stripe size: %s)\n",
                           criteria ? criteria : "?",
                           stripe_size ? stripe_size : "33554432 (default)");
                }
                else
                    printf("Subfiling: yes (IOCs per node: %s, stripe size: %s)\n",
                           ioc_per_node ? ioc_per_node : "1 (default)",
                           stripe_size ? stripe_size : "33554432 (default)");
            }

            printf("\n");
            printf("Stats (max, min, mean, std)\n");
            printf("--------------------------------------------\n");
            printf("Create time: %11.6f s %11.6f %11.6f %11.6f\n", stats_create.max, stats_create.min, stats_create.mean, stats_create.std);
            printf(" Write time: %11.6f s %11.6f %11.6f %11.6f\n", stats_write.max,  stats_write.min,  stats_write.mean,  stats_write.std);
            printf(" Flush time: %11.6f s %11.6f %11.6f %11.6f\n", stats_flush.max,  stats_flush.min,  stats_flush.mean,  stats_flush.std);
            printf(" Close time: %11.6f s %11.6f %11.6f %11.6f\n", stats_close.max,  stats_close.min,  stats_close.mean,  stats_close.std);
            printf(" Total time: %11.6f s\n", t_total);
            printf("Fsync: %s\n", use_fsync ? "yes" : "no");

            printf("\n");
            printf("Bandwidth (create+write): %8.3f GiB/s\n", total_bytes / (t_bar_write - t_start) / GiB);
            printf("Bandwidth (+flush):       %8.3f GiB/s\n", total_bytes / (t_bar_flush - t_start) / GiB);
            printf("Bandwidth (+close):       %8.3f GiB/s\n", total_bytes / t_total / GiB);
            printf("===== END REPORT =====\n\n");
            fflush(stdout);

            // CSVData-2 line for this iteration
            fprintf(csv,
                    "CSVData-2"
                    ", benchmark, hdf5bench"
                    ", iteration, %d"
                    ", iterations, %d"
                    ", mode, %s"
                    ", scaling, %s"
                    ", ranks, %d"
                    ", fields, %d"
                    ", per_rank_bytes, %zu"
                    ", total_bytes, %.8g"
                    ", alignment_bytes, %zu"
                    ", alignment_threshold_bytes, %zu"
                    ", chunk_elements, %llu"
                    ", vfd, %s"
                    ", subfiling, %d"
                    ", fsync, %d"
                    ", create_max_s, %.8g"
                    ", create_min_s, %.8g"
                    ", create_mean_s, %.8g"
                    ", create_std_s, %.8g"
                    ", write_max_s, %.8g"
                    ", write_min_s, %.8g"
                    ", write_mean_s, %.8g"
                    ", write_std_s, %.8g"
                    ", flush_max_s, %.8g"
                    ", flush_min_s, %.8g"
                    ", flush_mean_s, %.8g"
                    ", flush_std_s, %.8g"
                    ", close_max_s, %.8g"
                    ", close_min_s, %.8g"
                    ", close_mean_s, %.8g"
                    ", close_std_s, %.8g"
                    ", total_s, %.8g"
                    ", bandwidth_write_GiB_s, %.8g"
                    ", bandwidth_flush_GiB_s, %.8g"
                    ", bandwidth_close_GiB_s, %.8g"
                    ", subfiling_ioc_selection, %s",
                    iter, iterations, mode, scaling, size, num_fields, per_rank_size, total_bytes,
                    alignment, threshold, (unsigned long long)chunk_size,
                    use_subfiling ? "subfiling" : "mpio", use_subfiling, use_fsync,
                    stats_create.max, stats_create.min, stats_create.mean, stats_create.std,
                    stats_write.max, stats_write.min, stats_write.mean, stats_write.std,
                    stats_flush.max, stats_flush.min, stats_flush.mean, stats_flush.std,
                    stats_close.max, stats_close.min, stats_close.mean, stats_close.std, t_total,
                    total_bytes / (t_bar_write - t_start) / GiB,
                    total_bytes / (t_bar_flush - t_start) / GiB, total_bytes / t_total / GiB,
                    use_subfiling ? (ioc_every_nth ? "every-nth-rank" : "one-per-node")
                                  : "n/a");
            // record the governing H5FD_SUBFILING_* env vars (H5Pget_fapl_subfiling
            // does not reflect them): the tuning knobs with their effective
            // values, and the placement prefixes only when actually set
            if (use_subfiling) {
                const char *stripe_size = getenv("H5FD_SUBFILING_STRIPE_SIZE");
                fprintf(csv, ", subfiling_stripe_size, %s",
                        stripe_size ? stripe_size : "33554432");
                if (ioc_every_nth)
                    fprintf(csv, ", subfiling_ioc_stride, %s",
                            getenv("H5FD_SUBFILING_IOC_SELECTION_CRITERIA"));
                else {
                    const char *ioc_per_node = getenv("H5FD_SUBFILING_IOC_PER_NODE");
                    fprintf(csv, ", subfiling_ioc_per_node, %s",
                            ioc_per_node ? ioc_per_node : "1");
                }
                const char *subfile_prefix = getenv("H5FD_SUBFILING_SUBFILE_PREFIX");
                const char *config_prefix  = getenv("H5FD_SUBFILING_CONFIG_FILE_PREFIX");
                if (subfile_prefix)
                    fprintf(csv, ", subfiling_subfile_prefix, %s", subfile_prefix);
                if (config_prefix)
                    fprintf(csv, ", subfiling_config_file_prefix, %s", config_prefix);
            }
            fputc('\n', csv);
            fflush(csv);
        }
    }

    free(data);

    if (rank == 0 && csv)
        fclose(csv);

    MPI_Finalize();
    return 0;
}

