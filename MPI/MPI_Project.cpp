// ============================================================================
// Mandelbrot Set Generator - MPI PARALLEL VERSION (C++)
//
// Parallelised from the group's sequential baseline (mandelbrot_serial.cpp),
// which is based on mandelbrot_serial.cpp from
// github.com/proxy-pylon/mandelbrot-fractal-generation (Adilet Akimshe).
//
// Parallel strategy (SPMD, data decomposition by rows):
//   - Every rank runs the same program and gets the same arguments.
//   - Rows are dealt out CYCLICALLY: row r is computed by rank (r % P).
//     Mandelbrot work is very uneven (rows through the black "inside" region
//     take n_max iterations per pixel, rows outside escape quickly). A cyclic
//     split spreads the expensive rows evenly across all ranks, which a plain
//     block split (rank 0 = top rows, rank P-1 = bottom rows) does not.
//   - Each rank computes its rows into a local buffer and a local checksum.
//   - MPI_Gatherv collects all rows on rank 0, which puts them back in
//     image order. MPI_Reduce sums the checksums on rank 0.
//   - Only rank 0 prints and writes PPM files.
//
// The result is bit-for-bit identical to the serial version: the same
// formula is used for every pixel, so the checksum must match the serial run.
//
// Timing (all measured on rank 0 with MPI_Wtime, after a barrier so every
// rank starts the frame together):
//   Compute time   = parallel computation + gather of the frame to rank 0
//                    (the time until rank 0 holds the full frame, i.e. the
//                    same point the serial version reaches). USE THIS AS Tp.
//     of which:  local compute   (slowest rank's own computation)
//                communication   (gather + checksum reduce + reordering)
//   I/O time       = PPM writing on rank 0 (only when store_images = 1)
//
// Compile:  mpic++ -O2 -std=c++17 mandelbrot_mpi.cpp -o mandelbrot_mpi
// Run:      mpirun -np 16 ./mandelbrot_mpi n_max x_center y_center N_x N_y
//                               init_pixel_size zoom_per_second n_frames store_images
// Example:  mpirun -np 16 ./mandelbrot_mpi 1000 -0.5 0.0 800 600 0.005 1.5 10 0
// If the machine has fewer than 16 cores (Open MPI):
//           mpirun --oversubscribe -np 16 ./mandelbrot_mpi 1000 -0.5 0.0 800 600 0.005 1.5 10 0
// ============================================================================
#include <mpi.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
#include <string>
#include <iomanip>
#include <algorithm>

struct RGB {
    unsigned char r, g, b;
};

// Colour mapping function (unchanged from serial)
RGB get_color(int iterations, int max_iterations) {
    if (iterations == max_iterations) {
        return { 0, 0, 0 };  // Black for points in the set
    }
    double t = static_cast<double>(iterations) / max_iterations;
    RGB color;
    color.r = static_cast<unsigned char>(9 * (1 - t) * t * t * t * 255);
    color.g = static_cast<unsigned char>(15 * (1 - t) * (1 - t) * t * t * 255);
    color.b = static_cast<unsigned char>(8.5 * (1 - t) * (1 - t) * (1 - t) * t * 255);
    return color;
}

// Escape-time iteration count for one point c = (cx, cy) (unchanged from serial)
int mandelbrot_iterations(double cx, double cy, int max_iter) {
    double zx = 0.0, zy = 0.0;
    int iter = 0;
    while (zx * zx + zy * zy <= 4.0 && iter < max_iter) {
        double temp = zx * zx - zy * zy + cx;
        zy = 2.0 * zx * zy + cy;
        zx = temp;
        iter++;
    }
    return iter;
}

// Write PPM (P3) file from iteration counts (unchanged from serial)
void write_ppm(const std::string& filename, int width, int height,
    const std::vector<int>& iters, int n_max) {
    std::ofstream out(filename);
    if (!out) {
        std::cerr << "Error opening file: " << filename << std::endl;
        return;
    }
    out << "P3\n" << width << " " << height << "\n255\n";
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            RGB p = get_color(iters[y * width + x], n_max);
            out << static_cast<int>(p.r) << ' '
                << static_cast<int>(p.g) << ' '
                << static_cast<int>(p.b) << ' ';
        }
        out << '\n';
    }
}

// Number of rows owned by 'rank' under the cyclic distribution
int rows_for_rank(int rank, int size, int ny) {
    return (rank < ny) ? (ny - 1 - rank) / size + 1 : 0;
}

// Compute this rank's rows of one frame (rows rank, rank+P, rank+2P, ...).
// local_iters holds them one after another. Returns the local checksum.
unsigned long long generate_local_rows(int n_max, double x_center, double y_center,
    int nx, int ny, double pixel_size, int rank, int size,
    std::vector<int>& local_iters) {
    double x_min = x_center - (nx / 2.0) * pixel_size;
    double y_min = y_center - (ny / 2.0) * pixel_size;

    unsigned long long checksum = 0;
    int local_row = 0;
    for (int py = rank; py < ny; py += size, ++local_row) {
        int* row = &local_iters[static_cast<size_t>(local_row) * nx];
        for (int px = 0; px < nx; ++px) {
            double cx = x_min + px * pixel_size;
            double cy = y_min + py * pixel_size;
            int it = mandelbrot_iterations(cx, cy, n_max);
            row[px] = it;
            checksum += it;
        }
    }
    return checksum;
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc != 10) {
        if (rank == 0) {
            std::cerr << "Usage: mpirun -np P " << argv[0]
                << " n_max x_center y_center N_x N_y init_pixel_size zoom_per_second n_frames store_images\n";
            std::cerr << "Example: mpirun -np 16 " << argv[0]
                << " 1000 -0.5 0.0 800 600 0.005 1.5 10 0\n";
        }
        MPI_Finalize();
        return 1;
    }

    int n_max = 0, nx = 0, ny = 0, n_frames = 0;
    double x_center = 0, y_center = 0, init_pixel_size = 0, zoom_per_second = 0;
    bool store_images = false;
    bool ok = true;
    try {
        n_max = std::stoi(argv[1]);
        x_center = std::stod(argv[2]);
        y_center = std::stod(argv[3]);
        nx = std::stoi(argv[4]);
        ny = std::stoi(argv[5]);
        init_pixel_size = std::stod(argv[6]);
        zoom_per_second = std::stod(argv[7]);
        n_frames = std::stoi(argv[8]);
        store_images = (std::stoi(argv[9]) != 0);
    }
    catch (const std::exception&) {
        if (rank == 0) std::cerr << "Error: invalid numeric argument.\n";
        ok = false;
    }
    if (ok && (n_max <= 0 || nx <= 0 || ny <= 0 || n_frames <= 0 ||
        init_pixel_size <= 0.0 || zoom_per_second <= 0.0)) {
        if (rank == 0)
            std::cerr << "Error: n_max, N_x, N_y, n_frames, pixel size and zoom must be positive.\n";
        ok = false;
    }
    if (!ok) {   // every rank parses the same argv, so all ranks agree
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        std::cout << "Mandelbrot Set Generator (MPI)\n";
        std::cout << "==============================\n";
        std::cout << "MPI processes: " << size << "\n";
        std::cout << "Max iterations: " << n_max << "\n";
        std::cout << "Center: (" << x_center << ", " << y_center << ")\n";
        std::cout << "Resolution: " << nx << " x " << ny << "\n";
        std::cout << "Initial pixel size: " << init_pixel_size << "\n";
        std::cout << "Zoom per second: " << zoom_per_second << "\n";
        std::cout << "Number of frames: " << n_frames << "\n";
        std::cout << "Store images: " << (store_images ? "yes" : "no") << "\n\n";
    }

    // Rows per rank (cyclic) -> element counts and displacements for Gatherv
    std::vector<int> counts(size), displs(size);
    for (int r = 0, off = 0; r < size; ++r) {
        counts[r] = rows_for_rank(r, size, ny) * nx;
        displs[r] = off;
        off += counts[r];
    }
    std::vector<int> local_iters(static_cast<size_t>(counts[rank]));
    std::vector<int> gathered, iters;          // only used on rank 0
    if (rank == 0) {
        gathered.resize(static_cast<size_t>(nx) * ny);
        iters.resize(static_cast<size_t>(nx) * ny);
    }

    double compute_time = 0.0, local_compute_max = 0.0, comm_time = 0.0, io_time = 0.0;
    unsigned long long total_checksum = 0;

    double zoom_per_frame = std::pow(zoom_per_second, 1.0 / 60.0);  // assumes 60 fps

    MPI_Barrier(MPI_COMM_WORLD);
    double total_start = MPI_Wtime();

    for (int frame = 1; frame <= n_frames; ++frame) {
        double current_pixel_size = init_pixel_size / std::pow(zoom_per_frame, frame - 1);

        MPI_Barrier(MPI_COMM_WORLD);           // all ranks start the frame together
        double t0 = MPI_Wtime();

        unsigned long long local_sum = generate_local_rows(n_max, x_center, y_center,
            nx, ny, current_pixel_size, rank, size, local_iters);
        double t1 = MPI_Wtime();

        // Gather every rank's rows onto rank 0 and sum the checksums
        MPI_Gatherv(local_iters.data(), counts[rank], MPI_INT,
            rank == 0 ? gathered.data() : nullptr, counts.data(), displs.data(), MPI_INT,
            0, MPI_COMM_WORLD);
        unsigned long long frame_sum = 0;
        MPI_Reduce(&local_sum, &frame_sum, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

        // Rank 0: put the rows back in image order (row i of rank r = global row r + i*P)
        if (rank == 0) {
            for (int r = 0; r < size; ++r) {
                int nrows = counts[r] / nx;
                for (int i = 0; i < nrows; ++i) {
                    int global_row = r + i * size;
                    std::copy_n(&gathered[displs[r] + static_cast<size_t>(i) * nx], nx,
                        &iters[static_cast<size_t>(global_row) * nx]);
                }
            }
            total_checksum += frame_sum;
        }
        double t2 = MPI_Wtime();

        // Slowest rank's own computation time for this frame
        double my_local = t1 - t0, max_local = 0.0;
        MPI_Reduce(&my_local, &max_local, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            compute_time += t2 - t0;             // full frame available on rank 0
            local_compute_max += max_local;
            comm_time += std::max(0.0, (t2 - t0) - max_local);  // clocks differ slightly per rank

            if (store_images) {
                std::ostringstream filename;
                filename << "frame_" << std::setw(4) << std::setfill('0') << frame << ".ppm";
                double w0 = MPI_Wtime();
                write_ppm(filename.str(), nx, ny, iters, n_max);
                io_time += MPI_Wtime() - w0;
            }

            if (frame % 10 == 0) {
                std::cout << "Progress: " << frame << "/" << n_frames << " frames\n";
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double total_time = MPI_Wtime() - total_start;

    if (rank == 0) {
        std::cout << "\nChecksum (sum of iterations): " << total_checksum << "\n";
        std::cout << "Compute time: " << compute_time << " seconds   (= " << compute_time * 1000.0
            << " ms, use this as Tp)\n";
        std::cout << "  local compute (slowest rank): " << local_compute_max << " seconds\n";
        std::cout << "  communication / wait:         " << comm_time << " seconds\n";
        std::cout << "I/O time:     " << io_time << " seconds\n";
        std::cout << "Total time:   " << total_time << " seconds\n";
        std::cout << "Compute time per frame: " << compute_time / n_frames << " seconds\n";
    }

    MPI_Finalize();
    return 0;
}
