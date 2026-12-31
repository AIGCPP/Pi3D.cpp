#pragma once

#include <pi3d/pi3d.h>

#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pi3d {
struct Reconstruction;
struct CudaError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct BudgetExceeded : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct Control {
    void* state;
    bool (*stop)(void*);
    bool (*report)(void*, const char*, int, int, double);
};
struct Cancelled : std::exception {
    const char* what() const noexcept override { return "cancelled"; }
};
// The inference path stays synchronous on the calling thread. A callback may drive a different engine.
inline thread_local Control active{};
class Scope {
    Control previous;

  public:
    explicit Scope(Control current) : previous(std::exchange(active, current)) {}
    Scope(const Scope&) = delete;
    ~Scope() { active = previous; }
};
inline void checkpoint() {
    if (active.stop && active.stop(active.state)) throw Cancelled{};
}
inline void progress(const char* phase, int step, int total, double fraction) {
    checkpoint();
    if (active.report && active.report(active.state, phase, step, total, fraction)) throw Cancelled{};
    checkpoint();
}
void set_models(Reconstruction& job, const std::filesystem::path& root, bool pixal,
                const std::vector<std::pair<std::string, std::filesystem::path>>& overrides);
void validate_job(const Reconstruction& job, bool check_only);
void validate_reuse(const Reconstruction& job);
void probe_device(int index, pi3d_device_info& info);
} // namespace pi3d
