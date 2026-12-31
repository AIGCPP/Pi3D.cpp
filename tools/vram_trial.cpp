// Linux x86-64: g++ -m64 -O2 -std=c++20 -I/opt/cuda/include tools/vram_trial.cpp -lnvidia-ml -pthread -o
// vram_trial
// ./vram_trial 4096 /absolute/path/to/pi3d image trellis MODELS IMAGE OUTPUT.glb --vram-mib 3072
// For pi3d-server, stdin/stdout carry the protocol and the final JSON goes to stderr.
// This checks sampled process memory including CUDA overhead, not whether a smaller card can run the job.
#include <nvml.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

namespace {
static_assert(sizeof(void*) == 8);
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr std::uint64_t MiB = 1 << 20;
volatile sig_atomic_t cancelled = 0;

void handle_signals() {
    // Never signal a PID from a handler: it could have been reaped and reused.
    // Restore normal zombie retention even if the caller ignored SIGCHLD.
    struct sigaction action{};
    sigemptyset(&action.sa_mask);
    action.sa_handler = SIG_DFL;
    if (sigaction(SIGCHLD, &action, nullptr) < 0)
        throw std::system_error(errno, std::generic_category(), "SIGCHLD");
    constexpr int signals[] = {SIGINT, SIGTERM, SIGHUP, SIGQUIT};
    action.sa_handler = [](int sig) { cancelled = sig; };
    for (int sig : signals)
        sigaddset(&action.sa_mask, sig);
    for (int sig : signals) {
        if (sigaction(sig, &action, nullptr) < 0)
            throw std::system_error(errno, std::generic_category(), "sigaction");
    }
    if (sigprocmask(SIG_UNBLOCK, &action.sa_mask, nullptr) < 0)
        throw std::system_error(errno, std::generic_category(), "sigprocmask");
}

pid_t launch(char** args, bool server) {
    posix_spawn_file_actions_t actions;
    int rc = posix_spawn_file_actions_init(&actions);
    if (rc) throw std::system_error(rc, std::generic_category(), "posix_spawn_file_actions_init");
    if (!server) rc = posix_spawn_file_actions_adddup2(&actions, STDERR_FILENO, STDOUT_FILENO);
    pid_t pid;
    if (!rc) rc = posix_spawn(&pid, args[0], &actions, nullptr, args, environ);
    posix_spawn_file_actions_destroy(&actions);
    if (rc) throw std::system_error(rc, std::generic_category(), "posix_spawn");
    return pid;
}

bool reap(pid_t& child, int& exit_code, int flags) {
    int status;
    pid_t result;
    do {
        result = waitpid(child, &status, flags);
    } while (result < 0 && errno == EINTR);
    if (result == 0) return false;
    child = -1;
    if (result < 0)
        std::perror("waitpid");
    else if (WIFEXITED(status))
        exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status))
        exit_code = 128 + WTERMSIG(status);
    return true;
}

void check(nvmlReturn_t rc) {
    if (rc != NVML_SUCCESS) throw std::runtime_error(nvmlErrorString(rc));
}

// Sum only this PID across physical GPUs; CUDA ordinals can be remapped by the caller.
std::uint64_t sample(const std::vector<nvmlDevice_t>& devices, std::vector<nvmlProcessInfo_t>& processes,
                     unsigned pid) {
    std::uint64_t bytes = 0;
    for (auto device : devices) {
        unsigned count;
        for (;;) {
            count = static_cast<unsigned>(processes.size());
            const auto rc = nvmlDeviceGetComputeRunningProcesses_v3(device, &count, processes.data());
            if (rc == NVML_ERROR_INSUFFICIENT_SIZE && count > processes.size()) {
                processes.resize(count + 8u);
                continue;
            }
            check(rc);
            break;
        }
        for (unsigned i = 0; i < count; ++i) {
            const auto& process = processes[i];
            if (process.pid != pid) continue;
            if (process.usedGpuMemory == static_cast<unsigned long long>(NVML_VALUE_NOT_AVAILABLE))
                throw std::runtime_error("NVML cannot report child GPU memory");
            bytes += process.usedGpuMemory;
        }
    }
    return bytes;
}
} // namespace

int main(int argc, char** argv) {
    std::uint64_t budget = 0;
    const std::string_view text = argc > 1 ? argv[1] : "";
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, budget);
    if (argc < 3 || argv[2][0] != '/' || parsed.ec != std::errc{} || parsed.ptr != end || !budget ||
        budget > UINT64_MAX / MiB) {
        std::cerr << "Usage: vram_trial BUDGET_MIB /absolute/path/to/program [args...]\n";
        return 2;
    }
    const bool server = std::string_view(argv[2]).ends_with("/pi3d-server");
    std::uint64_t peak = 0, samples = 0;
    pid_t child = -1;
    int exit_code = -1;
    bool initialized = false, failed = false;
    auto start = Clock::now();
    try {
        handle_signals();
        check(nvmlInit_v2());
        initialized = true;
        unsigned count = 0;
        check(nvmlDeviceGetCount_v2(&count));
        if (!count) throw std::runtime_error("NVML found no GPUs");
        std::vector<nvmlDevice_t> devices(count);
        for (unsigned i = 0; i < count; ++i)
            check(nvmlDeviceGetHandleByIndex_v2(i, &devices[i]));
        std::vector<nvmlProcessInfo_t> processes(16);
        auto deadline = Clock::time_point::max();
        start = Clock::now();
        if (!cancelled) child = launch(argv + 2, server);
        while (child > 0 && !reap(child, exit_code, WNOHANG)) {
            const auto now = Clock::now();
            if (cancelled && deadline == Clock::time_point::max()) {
                if (kill(child, cancelled) < 0 && errno != ESRCH)
                    throw std::system_error(errno, std::generic_category(), "forward cancellation");
                deadline = now + 2s;
            }
            if (now >= deadline) break;
            peak = std::max(peak, sample(devices, processes, static_cast<unsigned>(child)));
            ++samples;
            if (peak > budget * MiB) break;
            std::this_thread::sleep_until(now + 8ms);
        }
    } catch (const std::exception& error) {
        std::cerr << "vram_trial: " << error.what() << '\n';
        failed = true;
    }
    // An overrun, monitor failure or ignored cancellation must not leave a running job.
    if (child > 0) {
        if (kill(child, SIGKILL) < 0 && errno != ESRCH) std::perror("SIGKILL");
        reap(child, exit_code, 0);
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start);
    if (initialized) {
        if (const auto rc = nvmlShutdown(); rc != NVML_SUCCESS) {
            std::cerr << "vram_trial: " << nvmlErrorString(rc) << '\n';
            failed = true;
        }
    }
    const std::string_view result = failed                ? "monitor_error"
                                    : peak > budget * MiB ? "over_budget"
                                    : cancelled           ? "cancelled"
                                    : exit_code < 0       ? "wait_failed"
                                    : exit_code           ? "child_failed"
                                    : !peak               ? "no_gpu_memory"
                                                          : "ok";
    auto& out = server ? std::cerr : std::cout;
    out << "{\"result\":\"" << result << "\",\"budget_mib\":" << budget << ",\"peak_bytes\":" << peak
        << ",\"samples\":" << samples << ",\"elapsed_ms\":" << elapsed.count()
        << ",\"child_status\":" << exit_code << "}\n";
    if (cancelled) return 128 + cancelled;
    return result == "ok" ? 0 : 1;
}
