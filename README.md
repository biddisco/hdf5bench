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
-   Optional HDF5 subfiling VFD (`-s`) stacked on MPI-IO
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
  [-s] use the HDF5 subfiling VFD (shared mode)
```

## Subfiling VFD (`-s`)

`-s` stacks the HDF5 subfiling VFD on top of MPI-IO with the **driver
defaults**: one I/O concentrator (IOC) per node, 32 MiB stripes, one
subfile per IOC.  MPI ranks acting as IOCs aggregate the data of the
other ranks on their node into per-IOC subfiles, striped round-robin by
stripe size.  It requires an HDF5 built with the subfiling VFD
(`H5_HAVE_SUBFILING_VFD`; the CMake probe above reports this) and MPI-IO
with `MPI_THREAD_MULTIPLE`, which the benchmark requests itself.

The benchmark sets no subfiling parameters itself: everything is tuned
through the documented `H5FD_SUBFILING_*` environment variables, which
override the driver defaults at file-open time (they take precedence over
FAPL settings and are not reflected in `H5Pget_fapl_subfiling()`):

| Variable | Effect with hdf5bench |
|----------|-----------------------|
| `H5FD_SUBFILING_IOC_PER_NODE` | Number of MPI ranks per node to use as IOCs (each IOC gets one subfile). Default 1 = one IOC (subfile) per node. The main knob. |
| `H5FD_SUBFILING_STRIPE_SIZE` | Subfile stripe size in bytes (interpreted as long long, must be > 0). Default 33554432 = 32 MiB. |
| `H5FD_SUBFILING_IOC_SELECTION_CRITERIA` | Only meaningful for the `SELECT_IOC_EVERY_NTH_RANK` / `SELECT_IOC_TOTAL` selection methods, which the benchmark does not use (it keeps the driver default, one IOC per node) — **ignored**. |
| `H5FD_SUBFILING_SUBFILE_PREFIX` | Optional directory prefix for the generated subfiles (default: alongside the logical file). |
| `H5FD_SUBFILING_CONFIG_FILE_PREFIX` | Optional directory for the subfiling config file (`<file>.subfile_<inode>.config`); must exist. Keep it short (~900 char limit in the driver info). |

On reopen of an existing file, an existing subfiling config file takes
precedence over both the environment and the FAPL (HDF5 reads the stripe
size and subfile count used at creation time).

The actual settings in force are written into the `CSVData-2` summary
line: `subfiling_ioc_per_node` and `subfiling_stripe_size` always
(env values when set, the defaults otherwise), plus
`subfiling_subfile_prefix` and `subfiling_config_file_prefix` when those
variables are set.

Examples:

``` bash
# driver defaults: one IOC (and subfile) per node, 32 MiB stripes
srun -n 256 ./hdf5bench -p 1G -s -o /scratch/bench

# every rank is an IOC (one subfile per rank), 16 MiB stripes
srun -n 256 ./hdf5bench -p 1G -s -o /scratch/bench \
    -e H5FD_SUBFILING_IOC_PER_NODE=8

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

