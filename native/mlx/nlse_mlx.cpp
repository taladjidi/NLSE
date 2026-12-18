// _nlse_mlx: an MLX primitive that encodes libnlse_metal's run into MLX's own command
// buffer, so a run is one node of the caller's graph and waits for nothing.
#include <algorithm>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "mlx/backend/metal/device.h"
#include "mlx/mlx.h"
#include "mlx/primitives.h"
#include "mlx/version.h"
#include "nlse_metal.h"

namespace nb = nanobind;
namespace mx = mlx::core;

// float32 values of one step's drive rates: NLSE_METAL_DRIVE_TERMS complex64.
constexpr size_t RATE_FLOATS = 2 * NLSE_METAL_DRIVE_TERMS;

// A propagator a run binds: (NLSE_METAL_LINEAR_* kind, sub-step, complex64 array).
using Binding = std::tuple<int, int, mx::array>;
// A map a run binds: (NLSE_METAL_MAP_* kind, its grids), of a type map_typed takes.
using Map = std::tuple<int, mx::array>;
// A chi run's arrays, the last inputs of its NativeRun: its table, below and peak.
constexpr size_t CHI_ARRAYS = 3;
// A radial line's run binds its Hankel matrix and scale (nlse_metal_run_params.hankel_matrix).
constexpr size_t HANKEL_ARRAYS = 2;

// Stands in for a propagator bound at evaluation, which prepare only checks is there.
static char bound_at_evaluation;

// What a command buffer _fail_next_runs marked reports as Metal's description.
constexpr const char* INJECTED_FAILURE = "injected by _fail_next_runs, as a test's GPU failure";
// What a failed command buffer reports when Metal gives no error with it.
constexpr const char* NO_METAL_ERROR = "Metal gave no error";

// Runs this thread issues next whose command buffers read as failed (_fail_next_runs):
// tests only, and per thread, so another thread's runs take none of a test's marks.
static thread_local int runs_to_fail = 0;

// A command buffer a run was encoded into, held until it ends, and whether a test
// marked it failed (status_of).
struct Watch {
    NS::SharedPtr<MTL::CommandBuffer> cb;
    bool injected = false;
};

// A thread's watched command buffers, and the first failure among those that ended
// since its last failed_runs. A run reports to the thread that issued it, whichever
// thread evaluates it.
struct Ledger {
    std::mutex mutex;
    std::vector<Watch> watched;
    std::string failure;
};

// The event that orders MLX's passes and the library's on one stream, and the fence
// that orders the library's among themselves: a fence holds within one queue, and
// each MLX stream has its own.
struct Order {
    MTL::Event* event = nullptr;
    uint64_t value = 0;
    MTL::Fence* fence = nullptr;
};

// A thread's Orders, by stream, released with the thread: a command buffer still in
// flight then holds its own references (hold_until_done).
struct Orders {
    std::unordered_map<int, Order> by_stream;

    ~Orders() {
        for (auto& [stream, o] : by_stream) {
            o.event->release();
            o.fence->release();
        }
    }
};

// This thread's Order for the stream: MLX gives each thread its own streams, so no
// other thread signals its event.
static Order& order(MTL::Device* device, int stream) {
    thread_local Orders orders;
    auto [it, made] = orders.by_stream.try_emplace(stream);
    if (made) {
        it->second = Order{device->newEvent(), 0, device->newFence()};
    }
    return it->second;
}

// Keeps o's event and fence alive until cb completes: MLX's command buffers do not
// retain what they encode, and the thread that owns them may end first.
static void hold_until_done(MTL::CommandBuffer* cb, const Order& o) {
    o.event->retain();
    o.fence->retain();
    cb->addCompletedHandler([event = o.event, fence = o.fence](MTL::CommandBuffer*) {
        event->release();
        fence->release();
    });
}

// This thread's Ledger, shared with the runs it issues: a run may outlive the thread.
static std::shared_ptr<Ledger> thread_ledger() {
    thread_local std::shared_ptr<Ledger> ledger = std::make_shared<Ledger>();
    return ledger;
}

// Whether the run this thread issues now is one _fail_next_runs marked, counted down if so.
static bool take_injected() {
    const bool injected = runs_to_fail > 0;
    runs_to_fail -= injected ? 1 : 0;
    return injected;
}

// w's command buffer's status, read once: Error for one a test marked, once it completed.
static MTL::CommandBufferStatus status_of(const Watch& w) {
    const MTL::CommandBufferStatus status = w.cb->status();
    return w.injected && status == MTL::CommandBufferStatusCompleted ? MTL::CommandBufferStatusError : status;
}

// Metal's description of w's failure, w's status Error.
static std::string failure_of(const Watch& w) {
    NS::Error* error = w.cb->error();
    return error != nullptr ? error->localizedDescription()->utf8String()
           : w.injected     ? INJECTED_FAILURE
                            : NO_METAL_ERROR;
}

// Drops l's command buffers that ended, the first failure among them kept; l's mutex held.
// One status read decides both: a buffer failing in between is never dropped unreported.
static void settle(Ledger& l) {
    std::vector<Watch> open;
    for (Watch& w : l.watched) {
        switch (status_of(w)) {
            case MTL::CommandBufferStatusError:
                l.failure = l.failure.empty() ? failure_of(w) : l.failure;
                break;
            case MTL::CommandBufferStatusCompleted:
                break;  // ended clean: dropped
            default:
                open.push_back(std::move(w));  // in flight, or its stream's open buffer
        }
    }
    l.watched.swap(open);
}

// Watches cb, which carries a run l's thread issued (injected: one a test marked), until
// it ends: MLX raises for only some failed buffers (its error is reset by the next
// encoder it opens).
static void watch(Ledger& l, MTL::CommandBuffer* cb, bool injected) {
    std::lock_guard<std::mutex> lock(l.mutex);
    settle(l);
    if (!l.watched.empty() && l.watched.back().cb.get() == cb) {  // the run before shares it
        l.watched.back().injected = l.watched.back().injected || injected;
    } else {
        l.watched.push_back(Watch{NS::RetainPtr(cb), injected});
    }
}

// Metal's description of the first failure of the command buffers that carried the runs
// this thread issued since its last call, "" for none, once those committed have ended.
// One not committed yet is its stream's open buffer (MLX commits every buffer it opens, its
// encoder's destructor too): at most one a stream, it stays for the next call.
static std::string failed_runs() {
    const std::shared_ptr<Ledger> ledger = thread_ledger();
    std::string failure;
    {
        nb::gil_scoped_release unlocked;  // the wait needs no Python
        NS::SharedPtr<NS::AutoreleasePool> pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        std::lock_guard<std::mutex> lock(ledger->mutex);
        for (const Watch& w : ledger->watched) {
            if (w.cb->status() >= MTL::CommandBufferStatusCommitted) {  // one not committed would never end
                w.cb->waitUntilCompleted();
            }
        }
        settle(*ledger);
        failure.swap(ledger->failure);
    }
    return failure;
}

// Marks the command buffers of the next count runs this thread issues failed once they
// complete (status_of): a test's stand-in for a GPU hang. 0 disarms it.
static void fail_next_runs(int count) {
    if (count < 0) {
        throw std::invalid_argument("count must be >= 0, got " + std::to_string(count));
    } else {
        runs_to_fail = count;
    }
}

// A barrier between every pass before it in cb and every pass after it: MLX's
// encoder is concurrent, and VkFFT's passes have no barriers of their own.
static void full_barrier(MTL::CommandBuffer* cb, Order& o) {
    ++o.value;
    cb->encodeSignalEvent(o.event, o.value);
    cb->encodeWait(o.event, o.value);
}

class NativeRun : public mx::Primitive {
   public:
    NativeRun(mx::Stream stream, nlse_metal_step* step, const nlse_metal_run_params& params,
              std::vector<std::pair<int, int>> slots, std::vector<int> map_kinds, std::vector<float> rates,
              std::shared_ptr<Ledger> ledger, bool injected, bool hankel)
        : mx::Primitive(stream),
          step_(step),
          params_(params),
          slots_(std::move(slots)),
          map_kinds_(std::move(map_kinds)),
          rates_(std::move(rates)),
          ledger_(std::move(ledger)),
          injected_(injected),
          hankel_(hankel) {}

    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("NativeRun runs on the GPU only");
    }

    // outputs: the field, and a chi run's peak, its input raised.
    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        const mx::array& in = inputs[0];
        mx::array& out = outputs[0];
        const bool chi = params_.chi == 1;
        mx::metal::Device& d = mx::metal::device(stream().device);
        mx::metal::CommandEncoder& ce = mx::metal::get_command_encoder(stream());
        Order& o = order(d.mtl_device(), stream().index);
        nlse_metal_run_params p = params_;
        p.drive_rates = rates_.empty() ? nullptr : rates_.data();
        for (size_t i = 0; i < slots_.size(); ++i) {
            p.linear[slots_[i].first][slots_[i].second] = const_cast<void*>(inputs[i + 1].buffer().ptr());
        }
        for (size_t i = 0; i < map_kinds_.size(); ++i) {
            const mx::array& map = inputs[1 + slots_.size() + i];
            if (map.offset() != 0) {  // the library binds a map from its buffer's start
                throw std::runtime_error("a map starts " + std::to_string(map.offset()) + " values into its buffer");
            } else {
                p.maps[map_kinds_[i]] = const_cast<void*>(map.buffer().ptr());
            }
        }
        if (hankel_) {  // past the maps; the library binds each from its buffer's start
            const size_t first = 1 + slots_.size() + map_kinds_.size();
            for (size_t k = 0; k < HANKEL_ARRAYS; ++k) {
                if (inputs[first + k].offset() != 0) {
                    throw std::runtime_error("a Hankel array starts " + std::to_string(inputs[first + k].offset()) +
                                             " values into its buffer");
                }
            }
            p.hankel_matrix = const_cast<void*>(inputs[first].buffer().ptr());
            p.hankel_scale = const_cast<void*>(inputs[first + 1].buffer().ptr());
        }
        if (chi) {
            const size_t first = inputs.size() - CHI_ARRAYS;
            outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
            p.chi_table = const_cast<void*>(inputs[first].buffer().ptr());
            p.chi_below = const_cast<void*>(inputs[first + 1].buffer().ptr());
            p.chi_peak = outputs[1].buffer().ptr();
        }
        // Everything that can refuse does so here, before anything is encoded: past this,
        // only Metal can fail (a lone plane's convolution may still be made at encode), and
        // the buffer is then closed coherent before the throw.
        if (nlse_metal_prepare(step_, &p, (long long)out.nbytes()) != 0) {
            throw std::runtime_error(nlse_metal_last_error(step_));
        }
        const bool donate = in.is_donatable() && in.offset() == 0 && in.flags().row_contiguous;
        if (donate) {
            out.copy_shared_buffer(in);
        } else {
            out.set_data(mx::allocator::malloc(out.nbytes()));
        }
        for (size_t i = 0; i < inputs.size(); ++i) {
            ce.set_input_array(inputs[i], (int)i);  // MLX's pass waits for every input's producer
        }
        ce.end_encoding();
        MTL::CommandBuffer* cb = ce.get_command_buffer();
        hold_until_done(cb, o);
        full_barrier(cb, o);
        if (!donate || chi) {
            MTL::BlitCommandEncoder* blit = cb->blitCommandEncoder();
            if (!donate) {
                blit->copyFromBuffer(static_cast<const MTL::Buffer*>(in.buffer().ptr()), in.offset() * in.itemsize(),
                                     static_cast<MTL::Buffer*>(out.buffer().ptr()), 0, out.nbytes());
            }
            if (chi) {  // the peak the run raises starts at the one it was given
                const mx::array& peak = inputs.back();
                blit->copyFromBuffer(static_cast<const MTL::Buffer*>(peak.buffer().ptr()),
                                     peak.offset() * peak.itemsize(),
                                     static_cast<MTL::Buffer*>(outputs[1].buffer().ptr()), 0, outputs[1].nbytes());
            }
            blit->updateFence(o.fence);
            blit->endEncoding();
        } else {
            MTL::ComputeCommandEncoder* pass = cb->computeCommandEncoder();
            pass->updateFence(o.fence);  // the library's first pass waits for one
            pass->endEncoding();
        }
        const int failed = nlse_metal_encode(step_, &p, out.buffer().ptr(), cb, o.fence);
        full_barrier(cb, o);
        ce.barrier();  // MLX's next pass, after ours: it carries the output's fence
        if (failed != 0) {
            throw std::runtime_error(nlse_metal_last_error(step_));
        } else {
            watch(*ledger_, cb, injected_);
            for (mx::array& output : outputs) {
                ce.register_output_array(output);
            }
        }
    }

    const char* name() const override { return "NativeRun"; }

   private:
    nlse_metal_step* step_;
    nlse_metal_run_params params_;
    std::vector<std::pair<int, int>> slots_;  // (kind, sub-step) of inputs[1:]
    std::vector<int> map_kinds_;              // NLSE_METAL_MAP_* kind of each map, the inputs past slots_'
    std::vector<float> rates_;                // params' drive rates, owned: read at evaluation
    std::shared_ptr<Ledger> ledger_;          // the issuing thread's: failed_runs reports its failures there
    bool injected_;                           // a test marked its command buffer failed (_fail_next_runs)
    bool hankel_;                             // inputs hold the Hankel matrix and scale, past the maps
};

// A row-major complex64 array of field's values: the array itself where it is one.
static mx::array row_major(const mx::array& field, const mx::Stream& s) {
    return mx::contiguous(mx::astype(field, mx::complex64, s), false, s);
}

// Whether a map of kind and dtype is of the type a run of p reads: float32 for a REAL
// potential or a medium's term, complex64 for a COMPLEX potential or a drive; any where it reads
// none, which prepare refuses.
static bool map_typed(const nlse_metal_run_params& p, int kind, mx::Dtype dtype) {
    switch (kind) {
        case NLSE_METAL_MAP_POTENTIAL:
        case NLSE_METAL_MAP_POTENTIAL2:
            return p.potential == NLSE_METAL_POTENTIAL_REAL      ? dtype == mx::float32
                   : p.potential == NLSE_METAL_POTENTIAL_COMPLEX ? dtype == mx::complex64
                                                                 : true;
        case NLSE_METAL_MAP_DRIVE:
            return dtype == mx::complex64;
        case NLSE_METAL_MAP_ALPHA:
        case NLSE_METAL_MAP_G:
        case NLSE_METAL_MAP_INV_ISAT:
        case NLSE_METAL_MAP_ALPHA2:
        case NLSE_METAL_MAP_G2:
        case NLSE_METAL_MAP_INV_ISAT2:
        case NLSE_METAL_MAP_G12:
        case NLSE_METAL_MAP_G21:
            return dtype == mx::float32;
        default:
            throw std::invalid_argument("map kind must be 0 to " + std::to_string(NLSE_METAL_MAP_KINDS - 1) +
                                        ", got " + std::to_string(kind));
    }
}

// [the field after params' run on step, an array of field's shape], and a chi run's
// peak after it, one float32. params (an nlse_metal_run_params) and its drive rates are
// copied; linear binds propagators, maps the run's maps (params' own are ignored), chi a
// chi run's (table, below, peak), [] for Kerr, hankel a radial line's (matrix, scale) as float32,
// [] for any other.
static std::vector<mx::array> run(const mx::array& field, uintptr_t step, uintptr_t params,
                                  const std::vector<Binding>& linear, const std::vector<mx::array>& chi,
                                  const std::vector<Map>& maps, const std::vector<mx::array>& hankel) {
    nlse_metal_run_params p;
    std::memcpy(&p, reinterpret_cast<const void*>(params), sizeof p);
    nlse_metal_step* handle = reinterpret_cast<nlse_metal_step*>(step);
    const mx::Stream s = mx::default_stream(mx::Device::gpu);
    std::vector<mx::array> inputs{row_major(field, s)};
    std::vector<std::pair<int, int>> slots;
    for (const auto& [kind, j, array] : linear) {
        if (kind < 0 || kind >= NLSE_METAL_LINEAR_KINDS || j < 0 || j >= NLSE_METAL_MAX_LINEAR) {
            throw std::invalid_argument("a propagator binding's kind or sub-step is out of range");
        } else {
            slots.emplace_back(kind, j);
            inputs.push_back(row_major(array, s));
            p.linear[kind][j] = nullptr;  // bound at evaluation; prepare checks the rest
        }
    }
    std::vector<int> map_kinds;
    std::fill(std::begin(p.maps), std::end(p.maps), nullptr);
    std::fill(std::begin(p.map_bytes), std::end(p.map_bytes), 0);
    for (const auto& [kind, array] : maps) {
        if (!map_typed(p, kind, array.dtype())) {  // no cast: a map is bound as it is
            throw std::invalid_argument("map " + std::to_string(kind) + " is not of the type the run reads");
        } else if (std::find(map_kinds.begin(), map_kinds.end(), kind) != map_kinds.end()) {
            throw std::invalid_argument("map " + std::to_string(kind) + " is bound twice");
        } else {
            map_kinds.push_back(kind);
            inputs.push_back(mx::contiguous(array, false, s));
            p.map_bytes[kind] = (int64_t)array.nbytes();  // its buffer is bound at evaluation
        }
    }
    if (!hankel.empty() && hankel.size() != HANKEL_ARRAYS) {
        throw std::invalid_argument("a radial line's run binds its Hankel matrix and scale; any other none");
    } else if (!hankel.empty() && (hankel[0].size() != field.shape().back() * (size_t)field.shape().back() ||
                                   hankel[1].size() != (size_t)field.shape().back())) {
        // the library reads nodes^2 and nodes floats from them
        throw std::invalid_argument("the Hankel matrix and scale must be of the field's nodes: nodes^2 and nodes");
    } else {
        for (const mx::array& array : hankel) {
            inputs.push_back(mx::contiguous(mx::astype(array, mx::float32, s), false, s));
        }
    }
    p.hankel_matrix = p.hankel_scale = nullptr;  // bound at evaluation
    if (chi.size() != (p.chi == 1 ? CHI_ARRAYS : 0)) {
        throw std::invalid_argument("a chi run binds its table, below and peak; a Kerr run none");
    } else if (p.chi == 1 &&
               (chi[0].size() != (size_t)p.chi_tables * p.chi_points || chi[1].size() != (size_t)p.chi_tables ||
                chi[2].size() != 1 || chi[2].dtype() != mx::float32)) {
        throw std::invalid_argument("the chi table, below or peak is not of the run's tables and nodes");
    } else {
        for (size_t k = 0; k < chi.size(); ++k) {  // the peak stays float32
            inputs.push_back(k + 1 < CHI_ARRAYS ? row_major(chi[k], s) : mx::contiguous(chi[k], false, s));
        }
    }
    // prepare checks the bindings as present: any non-null pointer stands in for them
    nlse_metal_run_params checked = p;
    for (const auto& [kind, j] : slots) {
        checked.linear[kind][j] = &bound_at_evaluation;
    }
    for (int kind : map_kinds) {
        checked.maps[kind] = &bound_at_evaluation;
    }
    if (!hankel.empty()) {
        checked.hankel_matrix = checked.hankel_scale = &bound_at_evaluation;
    }
    p.chi_table = p.chi_below = p.chi_peak = nullptr;  // bound at evaluation
    if (p.chi == 1) {
        checked.chi_table = checked.chi_below = checked.chi_peak = &bound_at_evaluation;
    }
    std::vector<float> rates;
    if (p.drive == 1 && p.drive_rates != nullptr) {
        rates.assign(p.drive_rates, p.drive_rates + (size_t)p.n_steps * RATE_FLOATS);
    }
    if (nlse_metal_prepare(handle, &checked, (long long)inputs[0].nbytes()) != 0) {
        throw std::runtime_error(nlse_metal_last_error(handle));
    } else {
        auto primitive = std::make_shared<NativeRun>(s, handle, p, std::move(slots), std::move(map_kinds),
                                                      std::move(rates), thread_ledger(), take_injected(), !hankel.empty());
        if (p.chi == 1) {
            return mx::array::make_arrays({inputs[0].shape(), {1}}, {mx::complex64, mx::float32}, primitive,
                                          std::move(inputs));
        } else {
            return {mx::array(inputs[0].shape(), mx::complex64, primitive, std::move(inputs))};
        }
    }
}

// The MLX this module was built against, "major.minor.patch": the one it can run with.
static std::string built_against() {
    return std::to_string(MLX_VERSION_MAJOR) + "." + std::to_string(MLX_VERSION_MINOR) + "." +
           std::to_string(MLX_VERSION_PATCH);
}

NB_MODULE(_nlse_mlx, m) {
    m.def("run", &run, nb::arg("field"), nb::arg("step"), nb::arg("params"), nb::arg("linear"), nb::arg("chi"),
          nb::arg("maps") = std::vector<Map>(), nb::arg("hankel") = std::vector<mx::array>());
    m.def("built_against", &built_against);
    m.def("failed_runs", &failed_runs);
    m.def("_fail_next_runs", &fail_next_runs, nb::arg("count"));
}
