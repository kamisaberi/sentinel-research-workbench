
#include "ics_guard/pipeline/guard_engine.hpp"
#include "motion_guard/pipeline/guard_engine.hpp"
#include "ccsds_guard/pipeline/guard_engine.hpp"
#include "vision_guard/pipeline/guard_engine.hpp"
#include "net_guard/pipeline/guard_engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <new>
#include <span>
#include <string>
#include <vector>

static std::atomic<bool> g_track_alloc{false};
static std::atomic<uint64_t> g_alloc_count{0};

void* operator new(std::size_t sz) {
    if (g_track_alloc.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t sz) { return ::operator new(sz); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

static long read_status_kb(const std::string& key) {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind(key, 0) == 0) {
            return std::stol(line.substr(key.size()));
        }
    }
    return -1;
}

static int count_open_fds() {
    int cnt = 0;
    DIR* d = opendir("/proc/self/fd");
    if (!d) return -1;
    while (readdir(d) != nullptr) ++cnt;
    closedir(d);
    return cnt - 2;
}

template <typename Fn>
void bench_guard(const char* name, size_t n_frames, Fn&& fn, bool last) {
    std::vector<uint64_t> ns(n_frames);
    for (size_t i = 0; i < 1000; ++i) fn();

    g_alloc_count.store(0, std::memory_order_seq_cst);
    g_track_alloc.store(true, std::memory_order_seq_cst);
    for (size_t i = 0; i < n_frames; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        ns[i] = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    }
    g_track_alloc.store(false, std::memory_order_seq_cst);
    uint64_t allocs = g_alloc_count.load(std::memory_order_seq_cst);

    std::sort(ns.begin(), ns.end());
    double sum = 0.0;
    for (auto v : ns) sum += static_cast<double>(v);
    double mean = sum / static_cast<double>(n_frames);
    uint64_t p50 = ns[n_frames / 2];
    uint64_t p99 = ns[(n_frames * 99) / 100];
    uint64_t p999 = ns[(n_frames * 999) / 1000];
    uint64_t p9999 = ns[(n_frames * 9999) / 10000];

    std::cout << "  \"" << name << "\": {"
              << "\"frames\": " << n_frames
              << ", \"heap_allocs\": " << allocs
              << ", \"mean_ns\": " << std::fixed << std::setprecision(2) << mean
              << ", \"p50_ns\": " << p50
              << ", \"p99_ns\": " << p99
              << ", \"p999_ns\": " << p999
              << ", \"p9999_ns\": " << p9999
              << "}" << (last ? "\n" : ",\n");
}

int main() {
    constexpr size_t N = 1000000;
    long rss_before = read_status_kb("VmRSS:");
    int fds_before = count_open_fds();

    ics_guard::pipeline::GuardEngine ics_eng;
    motion_guard::pipeline::GuardEngine mot_eng;
    ccsds_guard::pipeline::GuardEngine ccsds_eng;
    vision_guard::pipeline::GuardEngine vis_eng;
    net_guard::pipeline::GuardEngine net_eng;

    const uint8_t modbus_frame[12] = {0x00,0x01,0x00,0x00,0x00,0x06,0x01,0x03,0x00,0x00,0x00,0x02};
    const uint8_t canfd_frame[16]  = {0x12,0x01,0x00,0x00,0x08,0x00,0x00,0x00,0x10,0x20,0x30,0x40,0x50,0x60,0x70,0x80};
    const uint8_t ccsds_frame[16]  = {0x18,0x01,0xC0,0x00,0x00,0x09,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x1D,0x0F};
    const uint8_t vis_frame[32]    = {'V','I','S','1',0x01,0x00,0x00,0x00,0x80,0x02,0xE0,0x01};
    const uint8_t gtpu_frame[16]   = {0x30,0xFF,0x00,0x08,0x00,0x00,0x00,0x01,0x45,0x00,0x00,0x14,0x00,0x00,0x00,0x00};

    volatile int sink = 0;
    std::cout << "{\n \"guards\": {\n";
    bench_guard("ics_guard_modbus", N, [&]() { sink += static_cast<int>(ics_eng.process_modbus(modbus_frame)); }, false);
    bench_guard("motion_guard_canfd", N, [&]() { sink += static_cast<int>(mot_eng.process_canfd(canfd_frame)); }, false);
    bench_guard("ccsds_guard_tc", N, [&]() { sink += static_cast<int>(ccsds_eng.process_ccsds_frame(ccsds_frame)); }, false);
    bench_guard("vision_guard_shm", N, [&]() { sink += static_cast<int>(vis_eng.process_shm_vision(vis_frame)); }, false);
    bench_guard("net_guard_gtpu", N, [&]() { sink += static_cast<int>(net_eng.process_gtpu(gtpu_frame)); }, true);

    long rss_after = read_status_kb("VmRSS:");
    long hwm_after = read_status_kb("VmHWM:");
    int fds_after = count_open_fds();
    std::cout << " },\n"
              << " \"total_frames\": " << (N * 5) << ",\n"
              << " \"vm_rss_before_kb\": " << rss_before << ",\n"
              << " \"vm_rss_after_kb\": " << rss_after << ",\n"
              << " \"vm_hwm_kb\": " << hwm_after << ",\n"
              << " \"fds_before\": " << fds_before << ",\n"
              << " \"fds_after\": " << fds_after << "\n"
              << "}\n";
    (void)sink;
    return 0;
}
