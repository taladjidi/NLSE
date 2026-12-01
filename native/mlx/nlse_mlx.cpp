// _nlse_mlx: an MLX primitive that encodes libnlse_metal's run into MLX's own command
// buffer, so a run is one node of the caller's graph and waits for nothing.
#include <cstring>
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

// Stands in for a propagator bound at evaluation, which prepare only checks is there.
static char bound_at_evaluation;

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
    } else {
        // made on this thread's first run on the stream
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
              std::vector<std::pair<int, int>> slots, std::vector<float> rates)
        : mx::Primitive(stream), step_(step), params_(params), slots_(std::move(slots)), rates_(std::move(rates)) {}

    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("NativeRun runs on the GPU only");
    }

    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        const mx::array& in = inputs[0];
        mx::array& out = outputs[0];
        mx::metal::Device& d = mx::metal::device(stream().device);
        mx::metal::CommandEncoder& ce = mx::metal::get_command_encoder(stream());
        Order& o = order(d.mtl_device(), stream().index);
        nlse_metal_run_params p = params_;
        p.drive_rates = rates_.empty() ? nullptr : rates_.data();
        for (size_t i = 0; i < slots_.size(); ++i) {
            p.linear[slots_[i].first][slots_[i].second] = const_cast<void*>(inputs[i + 1].buffer().ptr());
        }
        // Everything that can refuse does so here, before anything is encoded: past this,
        // only Metal can fail, and the buffer is then closed coherent before the throw.
        if (nlse_metal_prepare(step_, &p, (long long)out.nbytes()) != 0) {
            throw std::runtime_error(nlse_metal_last_error(step_));
        } else {
            // the bound propagators and the field's size are the ones run() checked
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
        if (!donate) {
            MTL::BlitCommandEncoder* blit = cb->blitCommandEncoder();
            blit->copyFromBuffer(static_cast<const MTL::Buffer*>(in.buffer().ptr()), in.offset() * in.itemsize(),
                                 static_cast<MTL::Buffer*>(out.buffer().ptr()), 0, out.nbytes());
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
            ce.register_output_array(out);
        }
    }

    const char* name() const override { return "NativeRun"; }

   private:
    nlse_metal_step* step_;
    nlse_metal_run_params params_;
    std::vector<std::pair<int, int>> slots_;  // (kind, sub-step) of inputs[1:]
    std::vector<float> rates_;                // params' drive rates, owned: read at evaluation
};

// A row-major complex64 array of field's values: the array itself where it is one.
static mx::array row_major(const mx::array& field, const mx::Stream& s) {
    return mx::contiguous(mx::astype(field, mx::complex64, s), false, s);
}

// The field after params' run on step, an array of field's shape. params (an
// nlse_metal_run_params) and its drive rates are copied; linear binds propagators.
static mx::array run(const mx::array& field, uintptr_t step, uintptr_t params, const std::vector<Binding>& linear) {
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
    // prepare checks the bindings as present: any non-null pointer stands in for them
    nlse_metal_run_params checked = p;
    for (const auto& [kind, j] : slots) {
        checked.linear[kind][j] = &bound_at_evaluation;
    }
    std::vector<float> rates;
    if (p.drive == 1 && p.drive_rates != nullptr) {
        rates.assign(p.drive_rates, p.drive_rates + (size_t)p.n_steps * RATE_FLOATS);
    } else {
        // no drive, or a refusal prepare reports
    }
    if (nlse_metal_prepare(handle, &checked, (long long)inputs[0].nbytes()) != 0) {
        throw std::runtime_error(nlse_metal_last_error(handle));
    } else {
        return mx::array(inputs[0].shape(), mx::complex64,
                         std::make_shared<NativeRun>(s, handle, p, std::move(slots), std::move(rates)),
                         std::move(inputs));
    }
}

// The MLX this module was built against, "major.minor.patch": the one it can run with.
static std::string built_against() {
    return std::to_string(MLX_VERSION_MAJOR) + "." + std::to_string(MLX_VERSION_MINOR) + "." +
           std::to_string(MLX_VERSION_PATCH);
}

NB_MODULE(_nlse_mlx, m) {
    m.def("run", &run, nb::arg("field"), nb::arg("step"), nb::arg("params"), nb::arg("linear"));
    m.def("built_against", &built_against);
}
