// SPDX-License-Identifier: Apache-2.0
// pi3d-server: one JSON object per line, using only the installed C interface.
#include <pi3d/pi3d.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {
using nlohmann::json;
using namespace std::chrono_literals;
constexpr std::size_t max_line = 1 << 20;

struct Error {
    const char* code;
    std::string message;

    json data() const { return {{"code", code}, {"message", message}}; }
};

[[noreturn]] void invalid(std::string reason) {
    throw Error{"invalid_params", std::move(reason)};
}

json current_error() {
    try {
        throw;
    } catch (const Error& error) {
        return error.data();
    } catch (const std::bad_alloc&) {
        return Error{"out_of_memory", "out of host memory"}.data();
    } catch (const std::exception& error) {
        return Error{"internal", error.what()}.data();
    }
}

const char* status_code(pi3d_status status) {
    switch (status) {
    case PI3D_CANCELLED:
        return "cancelled";
    case PI3D_ERR_INVALID_ARGUMENT:
        return "invalid_params";
    case PI3D_ERR_ABI_MISMATCH:
        return "abi_mismatch";
    case PI3D_ERR_NOT_SUPPORTED:
        return "not_supported";
    case PI3D_ERR_BUSY:
        return "busy";
    case PI3D_ERR_OUT_OF_MEMORY:
        return "out_of_memory";
    case PI3D_ERR_MODEL:
        return "model";
    case PI3D_ERR_IO:
        return "io";
    case PI3D_ERR_CUDA:
        return "cuda";
    default:
        return "internal";
    }
}

void require(pi3d_status status) {
    if (status != PI3D_OK) throw Error{status_code(status), pi3d_last_error_message()};
}

json report(pi3d_status status, pi3d_result* result) {
    std::unique_ptr<pi3d_result, decltype(&pi3d_result_free)> owner(result, pi3d_result_free);
    if (status != PI3D_CANCELLED) require(status);
    if (status == PI3D_CANCELLED && !result) return {{"cancelled", true}};
    const char* text = pi3d_result_report_json(result);
    if (!text) throw Error{"internal", "missing engine report"};
    return json::parse(text);
}

bool valid_id(const json& value) {
    return value.is_null() || value.is_number_integer() ||
           (value.is_string() && value.get_ref<const std::string&>().find('\0') == std::string::npos);
}

void only(const json& params, std::initializer_list<std::string_view> names) {
    for (const auto& [key, value] : params.items())
        if (std::find(names.begin(), names.end(), key) == names.end())
            invalid("unknown parameter \"" + key + "\"");
}

json parse_request(const std::string& line, json& id) {
    if (line.find('\0') != line.npos) throw Error{"parse_error", "NUL in JSON"};
    // Like the weights reader, count keys before the DOM can merge a repeated member.
    std::vector<std::size_t> keys;
    std::size_t values = 0, ids = 0;
    bool duplicate_request = false, duplicate_param = false;
    using Event = json::parse_event_t;
    json request;
    try {
        request = json::parse(line, [&](int depth, Event event, const json& value) {
            const bool container = event == Event::object_start || event == Event::array_start;
            if (container && depth >= 128) throw Error{"parse_error", "JSON nesting exceeds 128"};
            if ((container || event == Event::value) && ++values > 65536)
                throw Error{"parse_error", "too many JSON values"};
            if (event == Event::object_start) keys.push_back(0);
            if (event == Event::key) {
                ++keys.back();
                if (depth == 1 && value == "id") ++ids;
            }
            if (event == Event::object_end) {
                if (keys.back() != value.size()) (depth == 0 ? duplicate_request : duplicate_param) = true;
                keys.pop_back();
            }
            return true;
        });
    } catch (const json::exception&) {
        throw Error{"parse_error", "malformed JSON or invalid UTF-8"};
    }
    if (!request.is_object()) throw Error{"invalid_request", "expected a JSON object"};
    if (request.contains("id")) {
        if (ids > 1 || !valid_id(request.at("id")))
            throw Error{"invalid_request", "id must be a single string, integer or null"};
        id = std::move(request.at("id"));
    }
    if (duplicate_request) throw Error{"invalid_request", "duplicate request member"};
    for (const auto& [key, value] : request.items())
        if (key != "id" && key != "method" && key != "params")
            throw Error{"invalid_request", "unknown request member \"" + key + "\""};
    if (!request.contains("method") || !request.at("method").is_string() ||
        request.at("method").get_ref<const std::string&>().find('\0') != std::string::npos)
        throw Error{"invalid_request", "method must be a string without NUL characters"};
    if (duplicate_param) invalid("duplicate parameter");
    if (!request.contains("params")) request["params"] = json::object();
    if (!request.at("params").is_object()) invalid("params must be an object");
    return request;
}

const std::string& text(const json& value, const char* name) {
    if (!value.is_string()) invalid(std::string(name) + " must be a string");
    const auto& s = value.get_ref<const std::string&>();
    if (s.find('\0') != s.npos) invalid(std::string(name) + " must not contain NUL");
    return s;
}

const char* path(const json& p, const char* key, bool required = true) {
    if (!p.contains(key)) {
        if (required) invalid(std::string(key) + " is required");
        return nullptr;
    }
    const auto& s = text(p.at(key), key);
    if (s.empty()) invalid(std::string(key) + " must not be empty");
    return s.c_str();
}

bool flag(const json& p, const char* key, bool fallback) {
    if (!p.contains(key)) return fallback;
    if (!p.at(key).is_boolean()) invalid(std::string(key) + " must be a boolean");
    return p.at(key).get<bool>();
}

template <typename T> T number(const json& p, const char* key, T fallback) {
    if (!p.contains(key)) return fallback;
    const auto& n = p.at(key);
    if (!n.is_number_integer() || (!n.is_number_unsigned() && n.get<int64_t>() < 0) ||
        n.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<T>::max()))
        invalid(std::string(key) + " must be a nonnegative integer in range");
    return n.get<T>();
}

json probe(bool list) {
    json devices = json::array();
    int count = 0, supported = 0;
    std::string message;
    // Even an unsupported first device can tell us about the other ordinals.
    for (int i = 0; i == 0 || i < count; ++i) {
        pi3d_device_info device{};
        device.struct_size = sizeof device;
        const auto status = pi3d_probe_device(i, &device);
        if (status != PI3D_ERR_CUDA && status != PI3D_ERR_NOT_SUPPORTED) require(status);
        if (i == 0) count = device.device_count;
        if (status == PI3D_OK)
            ++supported;
        else if (message.empty())
            message = pi3d_last_error_message();
        if (list && i < count)
            devices.push_back({{"index", i},
                               {"name", device.name},
                               {"supported", status == PI3D_OK},
                               {"total_bytes", device.total_bytes},
                               {"free_bytes", device.free_bytes},
                               {"major", device.major},
                               {"minor", device.minor}});
    }
    if (message.empty()) message = std::to_string(supported) + " supported CUDA device(s)";
    json result = {{"device_count", count}, {"supported_device_count", supported}, {"message", message}};
    if (list) result["devices"] = std::move(devices);
    return result;
}

json hello(const json& p) {
    only(p, {"client", "protocol_version", "devices"});
    if (p.contains("client")) text(p.at("client"), "client");
    if (number(p, "protocol_version", PI3D_PROTOCOL_VERSION) != PI3D_PROTOCOL_VERSION)
        throw Error{"unsupported_protocol", "expected protocol " + std::to_string(PI3D_PROTOCOL_VERSION)};
    return {
        {"server", "pi3d-server"},
        {"version", pi3d_version()},
        {"abi_version", pi3d_abi_version()},
        {"protocol_version", PI3D_PROTOCOL_VERSION},
        {"capabilities",
         {{"check", true},
          {"inspect", true},
          {"preload", true},
          {"release", true},
          {"progress_fraction", true},
          {"preview", true},
          {"model_files", true}}},
        {"values",
         {{"family", {"trellis", "pixal"}}, {"resolution", {512, 1024}}, {"texture", {1024, 2048, 4096}}}},
        {"probe", probe(flag(p, "devices", false))}};
}

// Input strings borrow the request document until the corresponding C call returns.
struct Load {
    pi3d_engine_params params{};
    std::vector<pi3d_weight> weights;

    explicit Load(const json& p) {
        only(p, {"family", "model", "weights", "device", "vram_budget_bytes"});
        require(pi3d_engine_params_init(&params, sizeof params));
        params.model = path(p, "model");
        params.family = path(p, "family");
        const std::string_view family = params.family;
        if (family != "trellis" && family != "pixal") invalid("family must be trellis or pixal");
        params.device = number(p, "device", params.device);
        params.vram_budget_bytes = number(p, "vram_budget_bytes", params.vram_budget_bytes);
        if (!p.contains("weights")) return;
        const auto& files = p.at("weights");
        if (!files.is_object()) invalid("weights must be an object");
        weights.reserve(files.size());
        for (const auto& [name, value] : files.items()) {
            const auto& file = text(value, "weight path");
            if (name.empty() || name.find_first_of("/\0", 0, 2) != name.npos || !file.starts_with('/'))
                invalid("weights must map canonical basenames to absolute paths");
            weights.push_back({name.c_str(), file.c_str()});
        }
        params.weights = weights.data();
        params.weight_count = weights.size();
    }
};

pi3d_gen_params generation(const json& p, bool dry_run) {
    only(p, {"image", "output", "preview_output", "seed", "fill", "resolution", "texture", "faces", "stages",
             "reuse"});
    pi3d_gen_params gen{};
    require(pi3d_gen_params_init(&gen, sizeof gen));
    gen.image = path(p, "image");
    gen.output = path(p, "output", !dry_run);
    gen.preview_output = path(p, "preview_output", false);
    gen.stages = path(p, "stages", false);
    gen.reuse = path(p, "reuse", false);
    gen.seed = number(p, "seed", gen.seed);
    gen.resolution = number(p, "resolution", gen.resolution);
    gen.texture = number(p, "texture", gen.texture);
    gen.faces = number(p, "faces", gen.faces);
    if (p.contains("fill")) {
        if (!p.at("fill").is_number()) invalid("fill must be a number");
        gen.fill = p.at("fill").get<double>();
    }
    if (!dry_run) require(pi3d_gen_params_validate(&gen));
    return gen;
}

json inspect(const json& p) {
    pi3d_result* result = nullptr;
    const auto status = pi3d_inspect_file(p.at("path").get_ref<const std::string&>().c_str(), &result);
    return report(status, result);
}

json refusal(const char* by, const Error& e) {
    return {{"ok", false}, {"refused_by", by}, {"error", e.data()}, {"planned", false}, {"plan", nullptr}};
}

json check(const json& p) {
    try {
        Load load(p.at("load"));
        pi3d_gen_params gen{};
        json invalid_gen;
        try {
            gen = generation(p.at("generate"), true);
        } catch (const Error& e) {
            if (e.code != std::string_view("invalid_params")) throw;
            // A real load refusal takes precedence over a malformed generation.
            invalid_gen = refusal("generate", e);
            require(pi3d_gen_params_init(&gen, sizeof gen));
        }
        pi3d_result* result = nullptr;
        const auto status = pi3d_check(&load.params, &gen, &result);
        auto answer = report(status, result);
        if (!invalid_gen.is_null() && answer.at("refused_by") != "load") return invalid_gen;
        return answer;
    } catch (const Error& e) {
        if (e.code != std::string_view("invalid_params")) throw;
        return refusal("load", e);
    }
}

class Server {
    enum class Kind { generate, preload, release };
    struct Job {
        Kind kind;
        json id, params;
        pi3d_gen_params gen{};
        uint64_t budget = 0;
        bool keep = true, cancelling = false;
        std::atomic<bool> returned = false;
        std::exception_ptr callback_error;
        json last = {
            {"phase", nullptr}, {"step", 0}, {"total_steps", 0}, {"fraction", 0.0}, {"elapsed_seconds", 0.0}};
    };
    struct Slot {
        bool busy = false;
        std::jthread thread;
    };

    std::FILE* output_;
    std::atomic<bool> broken_ = false;
    // Protect state transitions and their wire order. Only already-finished workers are replaced under this
    // lock.
    std::mutex mutex_;
    std::condition_variable finished_;
    std::unique_ptr<pi3d_engine, decltype(&pi3d_engine_free)> engine_{nullptr, pi3d_engine_free};
    json model_;
    Job* active_ = nullptr; // owned by the worker, published and cleared under mutex_
    std::jthread worker_;
    std::array<Slot, 2> inspections_;
    std::array<Slot, 1> checks_;

    void emit(const json& message) {
        if (broken_) return;
        const auto line = message.dump(-1, ' ', false, json::error_handler_t::replace);
        if (std::fwrite(line.data(), 1, line.size(), output_) != line.size() ||
            std::fputc('\n', output_) == EOF || std::fflush(output_) != 0)
            broken_ = true;
    }

    void idle() {
        if (active_) throw Error{"busy", "a job is running; cancel it or wait for it to finish"};
    }

    json load(const json& p) {
        Load load(p);
        {
            std::lock_guard lock(mutex_);
            idle();
        }
        const auto& config = load.params;
        json model = {{"model", config.model}, {"family", config.family}, {"device", config.device}};
        pi3d_engine* next = nullptr;
        require(pi3d_engine_create(&config, &next));
        // Only the input thread replaces an engine, and only after its replacement has succeeded.
        engine_.reset(next);
        model_ = std::move(model);
        return {{"loaded", true}};
    }

    json status() const {
        if (!engine_) return {{"state", "unloaded"}};
        auto state = model_;
        state["state"] = "idle";
        if (active_) {
            const auto kind = active_->kind;
            state["state"] = kind == Kind::generate  ? "generating"
                             : kind == Kind::preload ? "preloading"
                                                     : "releasing";
            state["generating_id"] = active_->id;
            state["cancelling"] = active_->cancelling;
            if (kind != Kind::release) {
                state.update(active_->last);
                state["eta_seconds"] = nullptr;
            }
        }
        return state;
    }

    void cancel_job(std::unique_lock<std::mutex>& lock) {
        active_->cancelling = true;
        // A cancel can arrive between acceptance and the ABI marking the engine busy. It is not sticky:
        // bridge just that window, never a subsequent job (only this input thread can start one).
        while (active_ && !active_->returned && pi3d_cancel(engine_.get()) == PI3D_ERR_BUSY)
            finished_.wait_for(lock, 1ms);
    }

    void cancel(const json& id, const json& p) {
        only(p, {"id"});
        if (p.contains("id") && !valid_id(p.at("id"))) invalid("cancel id must be a string, integer or null");
        std::unique_lock lock(mutex_);
        const bool match = active_ && !active_->returned &&
                           (!p.contains("id") || p.at("id").is_null() || p.at("id") == active_->id);
        json answer = {{"cancelling", match}};
        if (active_) answer["generating_id"] = active_->id;
        emit({{"id", id}, {"result", std::move(answer)}});
        if (match) cancel_job(lock); // may release the lock, so the answer must already be out
    }

    int progress(const pi3d_progress& update) {
        std::lock_guard lock(mutex_);
        if (active_->cancelling) return 1;
        active_->last = {{"phase", update.phase},
                         {"step", update.step},
                         {"total_steps", update.total_steps},
                         {"fraction", update.fraction},
                         {"elapsed_seconds", update.elapsed_seconds}};
        auto event = active_->last;
        event["event"] = "progress";
        event["id"] = active_->id;
        emit(event);
        return broken_ ? 1 : 0;
    }

    static int32_t on_progress(const pi3d_progress* update, void* user) noexcept {
        auto& server = *static_cast<Server*>(user);
        try {
            return server.progress(*update);
        } catch (...) {
            server.active_->callback_error = std::current_exception();
            return 1;
        }
    }

    void run(Job& job) {
        const bool release = job.kind == Kind::release;
        json reply = {{"id", job.id}};
        if (!release) {
            reply["event"] = "done";
            reply["warnings"] = json::array();
        }
        try {
            bool cancelled;
            {
                std::lock_guard lock(mutex_); // acceptance precedes any event, even for a very short job
                cancelled = job.cancelling;
            }
            if (!cancelled && job.kind == Kind::preload)
                cancelled = progress({sizeof(pi3d_progress), "preload", 0, 1, 0, 0}) != 0;
            pi3d_result* result = nullptr;
            pi3d_status code = PI3D_CANCELLED;
            if (!cancelled) {
                if (release)
                    code = pi3d_engine_release(engine_.get(), job.keep, &result);
                else if (job.kind == Kind::preload)
                    code = pi3d_engine_preload(engine_.get(), job.budget, &result);
                else
                    code = pi3d_generate(engine_.get(), &job.gen, &result);
            }
            job.returned = true;
            auto data = report(code, result);
            if (job.callback_error) std::rethrow_exception(job.callback_error);
            if (release) {
                if (cancelled) {
                    data["note"] = "cancelled before it started";
                    data["vram_released_bytes"] = 0;
                    data["keep_host_copy"] = job.keep;
                }
                reply["result"] = std::move(data);
            } else {
                reply["status"] = code == PI3D_CANCELLED ? "cancelled" : "ok";
                reply["report"] = std::move(data);
            }
        } catch (...) {
            if (!release) {
                reply["status"] = "error";
                reply["report"] = json::object();
            }
            reply["error"] = current_error();
        }
        if (job.kind == Kind::generate && !reply["report"].contains("seed_used"))
            reply["report"]["seed_used"] = job.gen.seed;
        std::lock_guard lock(mutex_);
        active_ = nullptr;
        emit(reply);
        finished_.notify_one();
    }

    void start(const json& id, Kind kind, json params) {
        auto job = std::make_unique<Job>();
        job->kind = kind;
        job->id = id;
        job->params = std::move(params);
        if (kind == Kind::generate) {
            job->gen = generation(job->params, false);
            job->gen.progress = on_progress;
            job->gen.user = this;
        } else if (kind == Kind::preload) {
            only(job->params, {"host_budget_bytes"});
            job->budget = number<uint64_t>(job->params, "host_budget_bytes", 64 << 20);
        } else {
            only(job->params, {"keep_host_copy"});
            job->keep = flag(job->params, "keep_host_copy", true);
        }
        std::lock_guard lock(mutex_);
        if (!engine_) throw Error{"no_engine", "no model loaded; send load first"};
        idle();
        auto* raw = job.get();
        worker_ = std::jthread([this, work = std::move(job)] { run(*work); });
        active_ = raw;
        if (kind != Kind::release) emit({{"id", id}, {"result", {{"accepted", true}}}});
    }

    // File reads and dry runs have bounded, separate slots. Neither can stall status or cancellation.
    template <std::size_t N>
    void read_only(std::array<Slot, N>& slots, const json& id, json params, json (*operation)(const json&)) {
        std::lock_guard lock(mutex_);
        auto slot = std::find_if(slots.begin(), slots.end(), [](const Slot& s) { return !s.busy; });
        if (slot == slots.end()) throw Error{"busy", "no free slot for this request"};
        slot->thread = std::jthread([this, slot, id, p = std::move(params), operation] {
            json reply = {{"id", id}};
            try {
                reply["result"] = operation(p);
            } catch (...) {
                reply["error"] = current_error();
            }
            std::lock_guard lock(mutex_);
            slot->busy = false;
            emit(reply);
        });
        slot->busy = true;
    }

    void stop() {
        {
            std::unique_lock lock(mutex_);
            if (active_) cancel_job(lock);
        }
        if (worker_.joinable()) worker_.join();
        for (auto& slot : inspections_)
            if (slot.thread.joinable()) slot.thread.join();
        for (auto& slot : checks_)
            if (slot.thread.joinable()) slot.thread.join();
        engine_.reset();
    }

  public:
    explicit Server(std::FILE* output) : output_(output) {}
    ~Server() { stop(); }

    bool handle(const std::string& line) {
        json id;
        try {
            if (line.size() > max_line) throw Error{"invalid_request", "request line longer than 1 MiB"};
            auto request = parse_request(line, id);
            const auto& method = request.at("method").get_ref<const std::string&>();
            auto& p = request.at("params");
            if (method == "generate")
                start(id, Kind::generate, std::move(p));
            else if (method == "preload")
                start(id, Kind::preload, std::move(p));
            else if (method == "release")
                start(id, Kind::release, std::move(p));
            else if (method == "cancel")
                cancel(id, p);
            else if (method == "inspect") {
                only(p, {"path"});
                path(p, "path");
                read_only(inspections_, id, std::move(p), inspect);
            } else if (method == "check") {
                only(p, {"load", "generate"});
                for (const char* key : {"load", "generate"})
                    if (!p.contains(key) || !p.at(key).is_object())
                        invalid(std::string(key) + " must be an object");
                read_only(checks_, id, std::move(p), check);
            } else if (method == "status") {
                only(p, {});
                std::lock_guard lock(mutex_);
                emit({{"id", id}, {"result", status()}});
            } else {
                json result;
                if (method == "hello")
                    result = hello(p);
                else if (method == "load")
                    result = load(p);
                else if (method == "unload") {
                    only(p, {});
                    {
                        std::lock_guard lock(mutex_);
                        idle();
                    }
                    result = {{"unloaded", engine_ != nullptr}};
                    engine_.reset();
                    model_ = nullptr;
                } else if (method == "shutdown") {
                    only(p, {});
                    stop();
                    result = json::object();
                } else
                    throw Error{"method_not_found", "unknown method \"" + method + "\""};
                std::lock_guard lock(mutex_);
                emit({{"id", id}, {"result", std::move(result)}});
                if (method == "shutdown") return false;
            }
        } catch (...) {
            std::lock_guard lock(mutex_);
            emit({{"id", id}, {"error", current_error()}});
        }
        return !broken_;
    }
};

// Keep the protocol on a private, non-inherited descriptor. CUDA, the engine and their dependencies
// can then print diagnostics to either standard stream, including when a launcher used 2>&1.
std::FILE* claim_stdout() {
    for (int fd = 0; fd <= 2; ++fd) {
        if (fcntl(fd, F_GETFD) >= 0) continue;
        if (errno != EBADF || open("/dev/null", fd == 0 ? O_RDONLY : O_WRONLY) != fd) return nullptr;
    }
    const int output = fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3);
    struct stat out{}, err{};
    if (output < 0 || fstat(output, &out) || fstat(STDERR_FILENO, &err)) return nullptr;
    if (out.st_dev == err.st_dev && out.st_ino == err.st_ino && !isatty(STDERR_FILENO)) {
        const int null = open("/dev/null", O_WRONLY | O_CLOEXEC);
        if (null < 0 || dup2(null, STDERR_FILENO) < 0 || close(null)) return nullptr;
    }
    if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return nullptr;
    std::signal(SIGPIPE, SIG_IGN);
    return fdopen(output, "w");
}

bool watch_parent(pid_t pid) {
    // A pidfd also notices an unreaped launcher, without ever following a recycled process ID.
    const int fd = static_cast<int>(syscall(SYS_pidfd_open, pid, 0));
    const auto alive = [pid, parent = getppid() == pid] {
        return parent ? getppid() == pid : kill(pid, 0) == 0 || errno == EPERM;
    };
    pollfd watch{fd, POLLIN, 0};
    if (fd >= 0 ? poll(&watch, 1, 0) != 0 : !alive()) return false;
    std::thread([watch, alive, pid]() mutable {
        if (watch.fd >= 0) {
            while (poll(&watch, 1, -1) < 0 && errno == EINTR) {
            }
        } else {
            // Older kernels or launchers that restrict pidfd_open.
            while (alive())
                std::this_thread::sleep_for(250ms);
        }
        std::fprintf(stderr, "pi3d-server: parent process %d exited; exiting\n", pid);
        std::_Exit(3);
    }).detach();
    return true;
}

bool read_line(std::string& line) {
    line.clear();
    for (;;) {
        const int c = std::fgetc(stdin);
        if (c == EOF) return !line.empty();
        if (c == '\n') return true;
        // Keep a single overflow byte; drain the rest of this line without growing the buffer.
        if (line.size() <= max_line) line.push_back(static_cast<char>(c));
    }
}
} // namespace

int main(int argc, char** argv) {
    pid_t parent = 0;
    if (argc == 2 && std::string_view(argv[1]) == "--version") {
        std::printf("pi3d-server %s (protocol %d, ABI %d)\n", pi3d_version(), PI3D_PROTOCOL_VERSION,
                    pi3d_abi_version());
        return 0;
    }
    if (argc == 3 && std::string_view(argv[1]) == "--parent-pid") {
        const std::string_view arg = argv[2];
        const auto end = arg.data() + arg.size();
        const auto parsed = std::from_chars(arg.data(), end, parent);
        if (parsed.ec != std::errc{} || parsed.ptr != end) parent = 0;
    }
    if (argc != 1 && parent <= 0) {
        std::fprintf(stderr,
                     "usage: pi3d-server [--version | --parent-pid PID]\nJSON lines over stdin/stdout.\n");
        const std::string_view option = argv[1];
        return option == "--help" || option == "-h" ? 0 : 2;
    }
    std::unique_ptr<std::FILE, decltype(&std::fclose)> output(claim_stdout(), std::fclose);
    if (!output || pi3d_abi_version() != PI3D_ABI_VERSION) {
        std::fprintf(stderr, "pi3d-server: %s\n",
                     output ? "incompatible libpi3d ABI" : "cannot set up protocol stream");
        return 1;
    }
    try {
        if (parent && !watch_parent(parent)) {
            std::fprintf(stderr, "pi3d-server: parent process %d is not running\n", parent);
            return 1;
        }
        Server server(output.get());
        std::string line;
        while (read_line(line)) {
            if (line.size() <= max_line && line.find_first_not_of(" \t\r") == line.npos) continue;
            if (!server.handle(line)) break;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "pi3d-server: %s\n", e.what());
        return 1;
    }
}
