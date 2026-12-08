// ============================================================================
// Mandelbrot Set Generator - SEQUENTIAL BASELINE (C++)
//
// Based on: mandelbrot_serial.cpp from github.com/proxy-pylon/mandelbrot-fractal-generation
// Original author: Adilet Akimshe  (check the repo's LICENSE before reuse)
// TODO (your group): confirm the license, fill in the access date, and list
// below what your group changed.
//
// Changes made in this version:
//   - added <sstream> (needed for std::ostringstream)
//   - removed unused <complex>
//   - iteration counts are stored first; colours are computed only when images
//     are saved, so timing tests measure the Mandelbrot computation itself
//   - added a checksum (sum of all iteration counts) to verify that parallel
//     versions give the same result
//   - compute time and file-writing time are measured separately
//   - uses std::chrono::steady_clock
//   - added basic input validation
//
// Compile:  g++ -O2 -std=c++17 mandelbrot_serial.cpp -o mandelbrot_serial
// Run:      ./mandelbrot_serial n_max x_center y_center N_x N_y
//                               init_pixel_size zoom_per_second n_frames store_images
// Example:  ./mandelbrot_serial 1000 -0.5 0.0 800 600 0.005 1.5 10 0
// ============================================================================
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
#include <string>
#include <iomanip>
#include <chrono>

struct RGB {
    unsigned char r, g, b;
};

// Colour mapping function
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

// Escape-time iteration count for one point c = (cx, cy)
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

// Write PPM (P3) file from iteration counts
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

// Compute one frame. Returns the frame's checksum (sum of iteration counts).
unsigned long long generate_frame(int n_max, double x_center, double y_center,
    int nx, int ny, double pixel_size,
    std::vector<int>& iters) {
    double x_min = x_center - (nx / 2.0) * pixel_size;
    double y_min = y_center - (ny / 2.0) * pixel_size;

    unsigned long long checksum = 0;
    for (int py = 0; py < ny; ++py) {
        for (int px = 0; px < nx; ++px) {
            double cx = x_min + px * pixel_size;
            double cy = y_min + py * pixel_size;
            int it = mandelbrot_iterations(cx, cy, n_max);
            iters[py * nx + px] = it;
            checksum += it;
        }
    }
    return checksum;
}

int main(int argc, char* argv[]) {
    if (argc != 10) {
        std::cerr << "Usage: " << argv[0]
            << " n_max x_center y_center N_x N_y init_pixel_size zoom_per_second n_frames store_images\n";
        std::cerr << "Example: " << argv[0]
            << " 1000 -0.5 0.0 800 600 0.005 1.5 10 0\n";
        return 1;
    }

    int n_max, nx, ny, n_frames;
    double x_center, y_center, init_pixel_size, zoom_per_second;
    bool store_images;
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
        std::cerr << "Error: invalid numeric argument.\n";
        return 1;
    }
    if (n_max <= 0 || nx <= 0 || ny <= 0 || n_frames <= 0 ||
        init_pixel_size <= 0.0 || zoom_per_second <= 0.0) {
        std::cerr << "Error: n_max, N_x, N_y, n_frames, pixel size and zoom must be positive.\n";
        return 1;
    }

    std::cout << "Mandelbrot Set Generator (Serial)\n";
    std::cout << "==================================\n";
    std::cout << "Max iterations: " << n_max << "\n";
    std::cout << "Center: (" << x_center << ", " << y_center << ")\n";
    std::cout << "Resolution: " << nx << " x " << ny << "\n";
    std::cout << "Initial pixel size: " << init_pixel_size << "\n";
    std::cout << "Zoom per second: " << zoom_per_second << "\n";
    std::cout << "Number of frames: " << n_frames << "\n";
    std::cout << "Store images: " << (store_images ? "yes" : "no") << "\n\n";

    using clock = std::chrono::steady_clock;
    double compute_time = 0.0, io_time = 0.0;
    unsigned long long total_checksum = 0;

    double zoom_per_frame = std::pow(zoom_per_second, 1.0 / 60.0);  // assumes 60 fps
    std::vector<int> iters(static_cast<size_t>(nx) * ny);

    auto total_start = clock::now();

    for (int frame = 1; frame <= n_frames; ++frame) {
        double current_pixel_size = init_pixel_size / std::pow(zoom_per_frame, frame - 1);

        auto t0 = clock::now();
        total_checksum += generate_frame(n_max, x_center, y_center, nx, ny,
            current_pixel_size, iters);
        auto t1 = clock::now();
        compute_time += std::chrono::duration<double>(t1 - t0).count();

        if (store_images) {
            std::ostringstream filename;
            filename << "frame_" << std::setw(4) << std::setfill('0') << frame << ".ppm";
            auto w0 = clock::now();
            write_ppm(filename.str(), nx, ny, iters, n_max);
            auto w1 = clock::now();
            io_time += std::chrono::duration<double>(w1 - w0).count();
        }

        if (frame % 10 == 0) {
            std::cout << "Progress: " << frame << "/" << n_frames << " frames\n";
        }
    }

    double total_time = std::chrono::duration<double>(clock::now() - total_start).count();

    std::cout << "\nChecksum (sum of iterations): " << total_checksum << "\n";
    std::cout << "Compute time: " << compute_time << " seconds\n";
    std::cout << "I/O time:     " << io_time << " seconds\n";
    std::cout << "Total time:   " << total_time << " seconds\n";
    std::cout << "Compute time per frame: " << compute_time / n_frames << " seconds\n";

    return 0;
}