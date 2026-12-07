# hdf5bench

A minimal MPI + HDF5 benchmark for measuring parallel I/O performance on HPC systems.

## Overview

`hdf5bench` is a lightweight benchmarking tool designed to evaluate the
performance of parallel HDF5 writes under controlled conditions. It
focuses on a simple and transparent access pattern:

-   Multiple MPI ranks
-   Writing to a shared HDF5 file
-   Fixed per-rank data size
-   Basic dataset layout

The goal is to provide clear, reproducible measurements of:

-   Dataset creation time
-   Write bandwidth
-   Flush/synchronization cost
-   End-to-end I/O time

## Features

-   MPI-parallel HDF5 I/O
-   Shared-file access pattern
-   Optional HDF5 subfiling VFD (`-v subfiling`) stacked on MPI-IO
-   Configurable:
    -   Number of ranks
    -   Number of datasets (fields)
    -   Per-rank data size
    -   Number of iterations
-   Human-readable report plus `CSVData-2` lines in `io_summary.csv`
-   No external dependencies beyond MPI and HDF5

## Build

### Requirements

-   MPI (e.g., OpenMPI, MPICH, Cray MPI)
-   Parallel HDF5 (built with MPI support)

### Compile

With CMake (reports whether the found HDF5 supports the
subfiling VFD at configure time):

``` bash
cmake -S . -B build -DCMAKE_PREFIX_PATH=<hdf5-prefix>[:<mpi-prefix>]
cmake --build build
```

or with the provided Makefile, which wraps `h5cc`:

``` bash
make
```

or with the wrapper directly:

``` bash
h5cc -o hdf5bench hdf5bench.c
```

On CSCS systems, first startup a prgenv-gnu uenv, e.g.
```bash
uenv start  prgenv-gnu/25.11:v1 --view=default
```

## Usage

``` bash
srun -n <ranks> ./hdf5bench [options]

where options are

  -m [shared|perrank]
  -t total_size_bytes OR -p per_rank_size_bytes
  -f num_fields
  [-a alignment_bytes]
  [-T alignment_threshold_bytes]
  [-c chunk_elements]
  [-o output_prefix]
  [-i num_iterations]
  [-v vfd]  mpio (default) or subfiling
  [-S stripe_size_bytes]  subfiling stripe size (default 32 MiB; overrides
                          H5FD_SUBFILING_STRIPE_SIZE)
  [-I]  subfiling: every-Nth-rank IOCs; the stride N MUST be set via
        the environment variable H5FD_SUBFILING_IOC_SELECTION_CRITERIA
  --no-fsync  do NOT fsync (fsync is ON by default: the timed region
        includes a real fsync, so bandwidths measure disk arrival; without
        it, re-created files may be dropped by the kernel page cache
        without ever touching disk, inflating the numbers arbitrarily)
```

## Subfiling VFD (`-v subfiling`)

`-v subfiling` stacks the HDF5 subfiling VFD on top of MPI-IO with the
**driver defaults**: one I/O concentrator (IOC) per node, 32 MiB stripes,
one subfile per IOC.  MPI ranks acting as IOCs aggregate the data of the
other ranks on their node into per-IOC subfiles, striped round-robin by
stripe size.  It requires an HDF5 built with the subfiling VFD
(`H5_HAVE_SUBFILING_VFD`; the CMake probe above reports this) and MPI-IO
with `MPI_THREAD_MULTIPLE`, which the benchmark requests itself.

Two command line options tune the subfiling configuration; the precedence
is **CLI > exported `H5FD_SUBFILING_*` env vars > driver defaults**
(env vars override FAPL settings at file-open time and are not reflected
in `H5Pget_fapl_subfiling()`, so `-S` mediates through the env too):

| Option / Variable | Effect with hdf5bench |
|-------------------|-----------------------|
| `-S bytes` | Subfile stripe size in bytes (must be > 0). Sets `H5FD_SUBFILING_STRIPE_SIZE`, overriding an exported value. Default 33554432 = 32 MiB. |
| `-I` | Select `SELECT_IOC_EVERY_NTH_RANK`: every N-th rank is an IOC. The stride N **must** come from `H5FD_SUBFILING_IOC_SELECTION_CRITERIA` (there is no FAPL field for it); without it the benchmark exits with an error. Without `-I`, the driver default `SELECT_IOC_ONE_PER_NODE` applies. |
| `H5FD_SUBFILING_IOC_PER_NODE` | Number of MPI ranks per node to use as IOCs (each IOC gets one subfile), when `-I` is **not** given. Default 1 = one IOC (subfile) per node. |
| `H5FD_SUBFILING_SUBFILE_PREFIX` | Optional directory prefix for the generated subfiles (default: alongside the logical file). |
| `H5FD_SUBFILING_CONFIG_FILE_PREFIX` | Optional directory for the subfiling config file (`<file>.subfile_<inode>.config`); must exist. Keep it short (~900 char limit in the driver info). |

Note: `stripe_count` (the target number of subfiles) is left at the
driver default `-1` (one subfile per IOC): an explicit count only matters
when pre-creating the file on a single rank, which the benchmark does not
do, and a count that disagrees with the IOC selection breaks the
rank-to-subfile mapping.

On reopen of an existing file, an existing subfiling config file takes
precedence over both the environment and the FAPL (HDF5 reads the stripe
size and subfile count used at creation time).

The configuration in force is written into the `CSVData-2` summary line:
`vfd` (always), `subfiling_ioc_selection` (always: the method used or
`n/a` for MPIO), `subfiling_stripe_size` plus `subfiling_ioc_stride`
(`-I` runs) or `subfiling_ioc_per_node` (default method) for subfiling
runs — env values when set, the defaults otherwise — and
`subfiling_subfile_prefix` / `subfiling_config_file_prefix` when those
variables are set.

Examples:

``` bash
# driver defaults: one IOC (and subfile) per node, 32 MiB stripes
srun -n 256 ./hdf5bench -p 1G -v subfiling -o /scratch/bench

# every rank is an IOC (one subfile per rank), 16 MiB stripes
srun -n 256 ./hdf5bench -p 1G -v subfiling -S 16777216 \
    -e H5FD_SUBFILING_IOC_PER_NODE=8

# every 4th rank is an IOC (stride N from the env), 8 MiB stripes
srun -n 256 ./hdf5bench -p 1G -v subfiling -S 8388608 -I \
    -e H5FD_SUBFILING_IOC_SELECTION_CRITERIA=4

# put subfiles on the striped filesystem, config file elsewhere
export H5FD_SUBFILING_SUBFILE_PREFIX=/capstor/scratch/subfiles
export H5FD_SUBFILING_CONFIG_FILE_PREFIX=/capstor/scratch/cfg
```

## Output

Each iteration prints a human-readable report (create/write/flush/close
times with max, min, mean, std across ranks, and the bandwidths):

```
===== BEGIN REPORT =====
Mode: shared
Ranks: 512
Fields: 8
Per-rank size: 4294967296 bytes
Iteration: 1 of 10
Total data: 2048.000 GiB
Output prefix: bench.128
Subfiling: no

Create time: 0.000993 s 0.000991 s 0.000992 s 0.000001 s
 Write time:  2.192139 s 2.191523 s 2.191831 s 0.000308 s
 Flush time:  0.010273 s 0.009871 s 0.010072 s 0.000201 s
 Close time:  0.003056 s 0.002988 s 0.003022 s 0.000034 s
 Total time:  2.516212 s

Bandwidth (create+write):      23.012 GiB/s
Bandwidth (+flush):            22.935 GiB/s
Bandwidth (+close):            22.933 GiB/s
===== END REPORT =====
```

Additionally, rank 0 appends one `CSVData-2` line per iteration to
`io_summary.csv` in the current directory — no header row, name/value
pairs on every line, so runs concatenate into one machine- and
human-readable file:

```
CSVData-2, benchmark, hdf5bench, iteration, 2, iterations, 2, mode, shared, scaling, weak, ranks, 2, fields, 1, per_rank_bytes, 1048576, total_bytes, 2097152, ..., subfiling, 0, create_max_s, 0.00211..., ..., bandwidth_close_GiB_s, 0.156...
```

## I/O Pattern

The benchmark implements a shared-file parallel write:

-   One HDF5 file
-   Multiple datasets (fields)
-   Each rank writes its own contiguous hyperslab
-   Collective or independent I/O depending on implementation

## Use Cases

-   Comparing parallel filesystems (e.g., Lustre vs NFS)
-   Evaluating MPI-IO behavior under HDF5
-   Identifying metadata bottlenecks and flush latency

## Limitations

-   Single access pattern
-   No async I/O
-   No compression or advanced HDF5 features

