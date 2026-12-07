//   - added #include <omp.h>
// ============================================================================
// Mandelbrot Set Generator - OPENMP PARALLEL VERSION (C++)
//
// Based on: mandelbrot_serial.cpp from github.com/proxy-pylon/mandelbrot-fractal-generation
// Original author: Adilet Akimshe  (check the repo's LICENSE before reuse)
// TODO (your group): confirm the license and fill in the access date.
//
// OpenMP changes (compared to the sequential version):
//   - added #include <omp.h>
//   - generate_frame(): the row loop (py) is split between threads using
//     #pragma omp parallel for schedule(...) reduction(+:checksum)
//   - schedule type (static / dynamic / guided) is chosen when running
//   - added arguments: number of threads, schedule type
//   - prints whether OpenMP is enabled and how many threads are really used
//
// Visual Studio: Project Properties -> C/C++ -> Language ->
//                OpenMP Support = Yes (/openmp)
//   Note: "auto" schedule is NOT used, because the old /openmp option
//   (OpenMP 2.0) does not support schedule(auto).
//
// Arguments: n_max x_center y_center N_x N_y init_pixel_size zoom_per_second
//            n_frames n_threads schedule
// Example:   1000 -0.5 0.0 2000 1000 0.002 1.5 10 16 dynamic
// ============================================================================
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <string>      // for std::stoi, std::stod
#include <stdexcept>   // for std::exception
#include <omp.h>       // OpenMP

const int RUNS = 4;    // run the test 4 times, then take the average

// Count how many jumps before the point c = (cx, cy) runs away
int mandelbrot_iterations(double cx, double cy, int max_iter) {
    double zx = 0.0, zy = 0.0;   // moving point starts at (0, 0)
    int iter = 0;
    while (zx * zx + zy * zy <= 4.0 && iter < max_iter) {
        double temp = zx * zx - zy * zy + cx;   // new x
        zy = 2.0 * zx * zy + cy;                // new y
        zx = temp;
        iter++;
    }
    return iter;
}

// Compute one row (py) of the image. Returns the row's sum of iterations.
unsigned long long compute_row(int py, int n_max, double x_min, double y_min,
    int nx, double pixel_size, std::vector<int>& iters) {
    unsigned long long row_sum = 0;
    double cy = y_min + py * pixel_size;
    for (int px = 0; px < nx; ++px) {           // go through each pixel in the row
        double cx = x_min + px * pixel_size;
        int it = mandelbrot_iterations(cx, cy, n_max);
        iters[py * nx + px] = it;
        row_sum += it;
    }
    return row_sum;
}

// Compute one frame. Returns the frame's checksum (sum of iteration counts).
// schedule_type: 0 = static, 1 = dynamic, 2 = guided
unsigned long long generate_frame(int n_max, double x_center, double y_center,
    int nx, int ny, double pixel_size,
    std::vector<int>& iters, int schedule_type) {
    double x_min = x_center - (nx / 2.0) * pixel_size;
    double y_min = y_center - (ny / 2.0) * pixel_size;

    unsigned long long checksum = 0;

    // ---------------- OpenMP part ----------------
    // parallel for          -> rows (py) are shared between threads.
    //                          Every pixel is independent, so no locks are needed.
    // schedule(...)         -> how the rows are given to the threads
    //   static  : rows are split into equal blocks before starting
    //   dynamic : a thread takes the next row when it finishes one
    //   guided  : like dynamic, but starts with big blocks, then smaller ones
    // reduction(+:checksum) -> each thread adds into its own private checksum;
    //                          OpenMP adds them together at the end (no race condition).
    // ---------------------------------------------
    if (schedule_type == 0) {
#pragma omp parallel for schedule(static) reduction(+:checksum)
        for (int py = 0; py < ny; ++py)
            checksum += compute_row(py, n_max, x_min, y_min, nx, pixel_size, iters);
    }
    else if (schedule_type == 1) {
#pragma omp parallel for schedule(dynamic) reduction(+:checksum)
        for (int py = 0; py < ny; ++py)
            checksum += compute_row(py, n_max, x_min, y_min, nx, pixel_size, iters);
    }
    else {
#pragma omp parallel for schedule(guided) reduction(+:checksum)
        for (int py = 0; py < ny; ++py)
            checksum += compute_row(py, n_max, x_min, y_min, nx, pixel_size, iters);
    }
    return checksum;
}

int main(int argc, char* argv[]) {
    if (argc != 11) {
        std::cerr << "Usage: " << argv[0]
            << " n_max x_center y_center N_x N_y init_pixel_size zoom_per_second n_frames n_threads schedule\n";
        std::cerr << "Example: " << argv[0] << " 1000 -0.5 0.0 2000 1000 0.002 1.5 10 16 dynamic\n";
        return 1;
    }

    int n_max, nx, ny, n_frames, n_threads;
    double x_center, y_center, init_pixel_size, zoom_per_second;
    std::string schedule_name = argv[10];
    try {
        n_max = std::stoi(argv[1]);
        x_center = std::stod(argv[2]);
        y_center = std::stod(argv[3]);
        nx = std::stoi(argv[4]);
        ny = std::stoi(argv[5]);
        init_pixel_size = std::stod(argv[6]);
        zoom_per_second = std::stod(argv[7]);
        n_frames = std::stoi(argv[8]);
        n_threads = std::stoi(argv[9]);
    }
    catch (const std::exception&) {
        std::cerr << "Error: invalid numeric argument.\n";
        return 1;
    }
    if (n_max <= 0 || nx <= 0 || ny <= 0 || n_frames <= 0 ||
        init_pixel_size <= 0.0 || zoom_per_second <= 0.0 || n_threads <= 0) {
        std::cerr << "Error: all values must be positive.\n";
        return 1;
    }

    // Change the schedule name into a number
    int schedule_type;
    if (schedule_name == "static")       schedule_type = 0;
    else if (schedule_name == "dynamic") schedule_type = 1;
    else if (schedule_name == "guided")  schedule_type = 2;
    else {
        std::cerr << "Error: schedule must be static, dynamic or guided.\n";
        return 1;
    }
    omp_set_num_threads(n_threads);   // choose how many threads OpenMP uses

    std::cout << "Mandelbrot Set Generator (OpenMP)\n";
    std::cout << "=================================\n";
    std::cout << "Resolution: " << nx << " x " << ny << "\n";
    std::cout << "Max iterations: " << n_max << ", frames: " << n_frames << "\n";
    std::cout << "Threads: " << n_threads << ", schedule: " << schedule_name << "\n";

    // ---- check that OpenMP really works ----
#ifdef _OPENMP
    std::cout << "OpenMP enabled, _OPENMP = " << _OPENMP << "\n";
#else
    std::cout << "OpenMP NOT enabled!\n";
#endif
#pragma omp parallel
    {
#pragma omp single
        std::cout << "Threads actually used: " << omp_get_num_threads() << "\n";
    }
    std::cout << "\n";

    using clock = std::chrono::steady_clock;
    double zoom_per_frame = std::pow(zoom_per_second, 1.0 / 60.0);  // assumes 60 fps
    std::vector<int> iters(static_cast<size_t>(nx) * ny);

    double sum_ms = 0.0;
    unsigned long long first_checksum = 0;

    for (int run = 1; run <= RUNS; ++run) {          // repeat the test 4 times
        double compute_time = 0.0;
        unsigned long long total_checksum = 0;

        for (int frame = 1; frame <= n_frames; ++frame) {
            double current_pixel_size = init_pixel_size / std::pow(zoom_per_frame, frame - 1);

            auto t0 = clock::now();   // start timer
            total_checksum += generate_frame(n_max, x_center, y_center, nx, ny,
                current_pixel_size, iters, schedule_type);
            auto t1 = clock::now();   // stop timer
            compute_time += std::chrono::duration<double>(t1 - t0).count();
        }

        double ms = compute_time * 1000.0;   // seconds -> milliseconds
        sum_ms += ms;
        if (run == 1) first_checksum = total_checksum;

        std::cout << "Run " << run << ": " << ms << " ms   (checksum " << total_checksum << ")\n";
        if (total_checksum != first_checksum)
            std::cout << "  WARNING: checksum is different!\n";
    }

    std::cout << "\nAverage: " << sum_ms / RUNS << " ms\n";
    return 0;
}