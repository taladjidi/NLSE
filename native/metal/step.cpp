// The lossless 2D Lie step on one MTLCommandQueue: the kernels of
// kernels.metal around VkFFT's in-place Metal transform (VKFFT_BACKEND=5).
// vkFFT.h defines metal-cpp's implementation, so it is included here only.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>

#include "vkFFT.h"

#include "kernels_source.h"
#include "nlse_metal.h"

// Command buffers committed and not yet waited for, one a step: past it the
// host waits on the oldest. Metal's own default (maxCommandBufferCount): 8, 64
// and 1024 time within 4% at 256² to 2048², none fastest at every grid
// (docs/optimization-log.md, "The Metal step"), so it is kept, not tuned.
constexpr NS::UInteger MAX_IN_FLIGHT = 64;
constexpr int VKFFT_FORWARD = -1;  // VkFFTAppend's direction (vkFFT_RunApp.h)
constexpr int VKFFT_INVERSE = 1;
constexpr size_t COMPLEX64_BYTES = 8;
constexpr size_t FLOAT32_BYTES = 4;

struct NlParams {  // matches kernels.metal
    float dz;
    float g;
    float inv_isat;
    uint32_t size;
};

struct nlse_metal_step {
    uint32_t ny = 0;
    uint32_t nx = 0;
    MTL::Device* device = nullptr;
    MTL::CommandQueue* queue = nullptr;
    MTL::ComputePipelineState* nl_pipe = nullptr;      // with a potential
    MTL::ComputePipelineState* nl_nov_pipe = nullptr;  // without
    MTL::ComputePipelineState* prop_pipe = nullptr;
    MTL::Size nl_threads;    // threadgroups, from the pipelines
    MTL::Size prop_threads;
    MTL::Buffer* field = nullptr;
    MTL::Buffer* potential = nullptr;
    MTL::Buffer* rows = nullptr;
    MTL::Buffer* columns = nullptr;
    pfUINT field_bytes = 0;  // VkFFT keeps a pointer to it
    VkFFTApplication* vkfft = nullptr;
    std::deque<MTL::CommandBuffer*> in_flight;
    std::string error;
};

enum class Work { nonlinear, step };

// An autorelease pool drained on every way out of its scope, an exception's too.
struct Pool {
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    Pool() = default;
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    ~Pool() { pool->release(); }
};

// What the exception being handled says; called only inside a catch block.
static const char* caught() noexcept {
    try {
        throw;
    } catch (const std::exception& e) {
        return e.what();
    } catch (...) {
        return "unknown C++ exception";
    }
}

// Sets a context's message to a caught exception's, without throwing itself.
static void note_exception(nlse_metal_step* s, const char* what) noexcept {
    try {
        s->error = std::string("C++ exception: ") + what;
    } catch (...) {
        // no memory for the message: the status still reports the failure
    }
}

static void copy_error(const char* message, char* err, int errlen) noexcept {
    if (err != nullptr && errlen > 0) {
        snprintf(err, (size_t)errlen, "%s", message);
    } else {
        fprintf(stderr, "libnlse_metal: %s\n", message);
    }
}

static std::string describe(NS::Error* error) {
    return error ? std::string(error->localizedDescription()->utf8String()) : std::string("unknown error");
}

static MTL::ComputePipelineState* make_pipeline(MTL::Device* device, MTL::Library* library, const char* name,
                                                std::string& error) {
    MTL::Function* function = library->newFunction(NS::String::string(name, NS::UTF8StringEncoding));
    if (function == nullptr) {
        error = std::string("no kernel named ") + name;
        return nullptr;
    } else {
        NS::Error* ns_error = nullptr;
        MTL::ComputePipelineState* pipe = device->newComputePipelineState(function, &ns_error);
        function->release();
        if (pipe == nullptr) {
            error = std::string(name) + ": " + describe(ns_error);
        } else {
            error.clear();
        }
        return pipe;
    }
}

// The most threads a group of this pipeline takes, along x.
static MTL::Size threads_1d(const MTL::ComputePipelineState* pipe) {
    return MTL::Size(pipe->maxTotalThreadsPerThreadgroup(), 1, 1);
}

// One SIMD group wide, as many rows as the pipeline allows.
static MTL::Size threads_2d(const MTL::ComputePipelineState* pipe) {
    const NS::UInteger width = pipe->threadExecutionWidth();
    return MTL::Size(width, pipe->maxTotalThreadsPerThreadgroup() / width, 1);
}

static bool build_kernels(nlse_metal_step* s) {
    NS::Error* ns_error = nullptr;
    NS::String* source = NS::String::string(NLSE_METAL_KERNELS, NS::UTF8StringEncoding);
    MTL::CompileOptions* options = MTL::CompileOptions::alloc()->init();
    MTL::Library* library = s->device->newLibrary(source, options, &ns_error);
    options->release();
    if (library == nullptr) {
        s->error = "kernels.metal: " + describe(ns_error);
        return false;
    } else {
        s->nl_pipe = make_pipeline(s->device, library, "nl_lossless_v", s->error);
        s->nl_nov_pipe = s->nl_pipe ? make_pipeline(s->device, library, "nl_lossless", s->error) : nullptr;
        s->prop_pipe = s->nl_nov_pipe ? make_pipeline(s->device, library, "propagator_mul", s->error) : nullptr;
        library->release();
        s->nl_threads = s->nl_pipe ? threads_1d(s->nl_pipe) : MTL::Size(1, 1, 1);
        s->prop_threads = s->prop_pipe ? threads_2d(s->prop_pipe) : MTL::Size(1, 1, 1);
        return s->prop_pipe != nullptr;
    }
}

static bool allocate_buffers(nlse_metal_step* s) {
    const size_t points = (size_t)s->ny * (size_t)s->nx;
    const MTL::ResourceOptions shared = MTL::ResourceStorageModeShared;
    s->field_bytes = points * COMPLEX64_BYTES;
    s->field = s->device->newBuffer(points * COMPLEX64_BYTES, shared);
    s->potential = s->device->newBuffer(points * FLOAT32_BYTES, shared);
    s->rows = s->device->newBuffer((size_t)s->ny * COMPLEX64_BYTES, shared);
    s->columns = s->device->newBuffer((size_t)s->nx * COMPLEX64_BYTES, shared);
    if (!s->field || !s->potential || !s->rows || !s->columns) {
        s->error = "buffer allocation failed for " + std::to_string(s->ny) + " x " + std::to_string(s->nx);
        return false;
    } else {
        memset(s->field->contents(), 0, points * COMPLEX64_BYTES);
        memset(s->potential->contents(), 0, points * FLOAT32_BYTES);
        memset(s->rows->contents(), 0, (size_t)s->ny * COMPLEX64_BYTES);
        memset(s->columns->contents(), 0, (size_t)s->nx * COMPLEX64_BYTES);
        return true;
    }
}

static bool build_transform(nlse_metal_step* s, int coalesced_bytes) {
    VkFFTConfiguration config = {};
    config.FFTdim = 2;
    config.size[0] = (pfUINT)s->nx;  // the contiguous axis first
    config.size[1] = (pfUINT)s->ny;
    config.device = s->device;
    config.queue = s->queue;
    config.buffer = &s->field;
    config.bufferSize = &s->field_bytes;
    config.normalize = 0;  // the rows carry 1/N
    config.coalescedMemory = (pfUINT)coalesced_bytes;  // 0 keeps VkFFT's
    VkFFTApplication* app = new VkFFTApplication();
    *app = {};
    VkFFTResult result = initializeVkFFT(app, config);
    if (result != VKFFT_SUCCESS) {
        s->error = "initializeVkFFT failed with VkFFTResult " + std::to_string((int)result);
        delete app;
        return false;
    } else {
        s->vkfft = app;
        return true;
    }
}

static bool build(nlse_metal_step* s, int coalesced_bytes) {
    s->device = MTL::CreateSystemDefaultDevice();
    if (s->device == nullptr) {
        s->error = "no Metal device";
        return false;
    } else {
        s->queue = s->device->newCommandQueue(MAX_IN_FLIGHT);
        if (s->queue == nullptr) {
            s->error = "the Metal device made no command queue";
            return false;
        } else {
            return build_kernels(s) && allocate_buffers(s) && build_transform(s, coalesced_bytes);
        }
    }
}

static bool valid_request(int ny, int nx, int coalesced_bytes, nlse_metal_step** out, std::string& error) {
    if (out == nullptr) {
        error = "out is null";
        return false;
    } else if (ny < 1 || nx < 1) {
        error = "grid must be at least 1 x 1, got " + std::to_string(ny) + " x " + std::to_string(nx);
        return false;
    } else if ((uint64_t)ny * (uint64_t)nx > UINT32_MAX) {
        error = "grid of more points than the kernels index (2^32 - 1)";
        return false;
    } else if (coalesced_bytes < 0) {
        error = "coalesced_bytes must be >= 0, got " + std::to_string(coalesced_bytes);
        return false;
    } else {
        return true;
    }
}

static int retire_oldest(nlse_metal_step* s) {
    MTL::CommandBuffer* cb = s->in_flight.front();
    s->in_flight.pop_front();
    cb->waitUntilCompleted();
    int status = 0;
    if (cb->status() != MTL::CommandBufferStatusCompleted) {
        s->error = "command buffer failed: " + describe(cb->error());
        status = 1;
    } else {
        status = 0;
    }
    cb->release();
    return status;
}

static int retire_all(nlse_metal_step* s) {
    int status = 0;
    while (!s->in_flight.empty()) {
        status |= retire_oldest(s);
    }
    return status;
}

extern "C" int nlse_metal_vkfft_version(void) { return VkFFTGetVersion(); }

extern "C" int nlse_metal_device_name(char* out, int outlen) {
    if (out == nullptr || outlen < 1) {
        return 1;
    } else {
        out[0] = '\0';
        try {
            Pool pool;
            MTL::Device* device = MTL::CreateSystemDefaultDevice();
            if (device == nullptr) {
                return 1;
            } else {
                snprintf(out, (size_t)outlen, "%s", device->name()->utf8String());
                device->release();
                return 0;
            }
        } catch (...) {
            out[0] = '\0';
            return 1;
        }
    }
}

extern "C" int nlse_metal_create(int ny, int nx, int coalesced_bytes, nlse_metal_step** out, char* err,
                                 int errlen) {
    nlse_metal_step* s = nullptr;
    try {
        std::string error;
        if (!valid_request(ny, nx, coalesced_bytes, out, error)) {
            copy_error(error.c_str(), err, errlen);
            return 1;
        } else {
            *out = nullptr;
            s = new nlse_metal_step();
            s->ny = (uint32_t)ny;
            s->nx = (uint32_t)nx;
            bool ok = false;
            {
                Pool pool;
                ok = build(s, coalesced_bytes);
            }
            if (!ok) {
                copy_error(s->error.c_str(), err, errlen);
                nlse_metal_destroy(s);
                return 1;
            } else {
                *out = s;
                return 0;
            }
        }
    } catch (...) {
        copy_error(caught(), err, errlen);
        nlse_metal_destroy(s);
        return 1;
    }
}

// Waits for the work in flight, then frees what the context holds.
static void release(nlse_metal_step* s) {
    Pool pool;
    retire_all(s);
    if (s->vkfft != nullptr) {
        deleteVkFFT(s->vkfft);
        delete s->vkfft;
    } else {
        // create failed before the transform was made
    }
    MTL::Buffer* buffers[] = {s->field, s->potential, s->rows, s->columns};
    for (MTL::Buffer* b : buffers) {
        b->release();  // a message to nil where allocation failed: a no-op
    }
    MTL::ComputePipelineState* pipes[] = {s->nl_pipe, s->nl_nov_pipe, s->prop_pipe};
    for (MTL::ComputePipelineState* p : pipes) {
        p->release();
    }
    s->queue->release();
    s->device->release();
}

extern "C" void nlse_metal_destroy(nlse_metal_step* s) {
    if (s == nullptr) {
        return;
    } else {
        try {
            release(s);
        } catch (...) {
            fprintf(stderr, "libnlse_metal: destroying a context: %s\n", caught());
        }
        delete s;
    }
}

extern "C" const char* nlse_metal_last_error(const nlse_metal_step* s) {
    return s ? s->error.c_str() : "null step";
}

extern "C" void* nlse_metal_field(nlse_metal_step* s) { return s ? s->field->contents() : nullptr; }
extern "C" void* nlse_metal_potential(nlse_metal_step* s) { return s ? s->potential->contents() : nullptr; }
extern "C" void* nlse_metal_rows(nlse_metal_step* s) { return s ? s->rows->contents() : nullptr; }
extern "C" void* nlse_metal_columns(nlse_metal_step* s) { return s ? s->columns->contents() : nullptr; }

static void encode_nonlinear(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc, const NlParams& p,
                             bool has_v) {
    enc->setComputePipelineState(has_v ? s->nl_pipe : s->nl_nov_pipe);
    enc->setBuffer(s->field, 0, 0);
    enc->setBuffer(s->potential, 0, 1);
    enc->setBytes(&p, sizeof p, 2);
    enc->dispatchThreads(MTL::Size(p.size, 1, 1), s->nl_threads);
}

static void encode_propagator(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc) {
    const uint32_t shape[2] = {s->nx, s->ny};
    enc->setComputePipelineState(s->prop_pipe);
    enc->setBuffer(s->field, 0, 0);
    enc->setBuffer(s->rows, 0, 1);
    enc->setBuffer(s->columns, 0, 2);
    enc->setBytes(shape, sizeof shape, 3);
    enc->dispatchThreads(MTL::Size(s->nx, s->ny, 1), s->prop_threads);
}

static int encode_transform(nlse_metal_step* s, MTL::CommandBuffer* cb, MTL::ComputeCommandEncoder* enc,
                            int direction) {
    VkFFTLaunchParams launch = {};
    launch.commandBuffer = cb;
    launch.commandEncoder = enc;
    VkFFTResult result = VkFFTAppend(s->vkfft, direction, &launch);
    if (result != VKFFT_SUCCESS) {
        s->error = "VkFFTAppend failed with VkFFTResult " + std::to_string((int)result);
        return 1;
    } else {
        return 0;
    }
}

// One command buffer, one serial encoder: a step, or a nonlinear step alone.
static int submit(nlse_metal_step* s, Work work, const NlParams& p, bool has_v) {
    Pool pool;
    int status = s->in_flight.size() >= MAX_IN_FLIGHT ? retire_oldest(s) : 0;
    MTL::CommandBuffer* cb = s->queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb ? cb->computeCommandEncoder() : nullptr;
    if (cb == nullptr) {
        s->error = "the command queue made no command buffer";
        return 1;
    } else if (enc == nullptr) {
        s->error = "the command buffer made no compute encoder";
        return 1;  // cb is autoreleased and never committed
    } else {
        if (work == Work::step) {
            status |= encode_transform(s, cb, enc, VKFFT_FORWARD);
            encode_propagator(s, enc);
            status |= encode_transform(s, cb, enc, VKFFT_INVERSE);
        } else {
            // the half step that opens or closes a merged Strang run
        }
        encode_nonlinear(s, enc, p, has_v);
        enc->endEncoding();
        cb->commit();
        s->in_flight.push_back(cb->retain());
        return status;
    }
}

static int run_steps(nlse_metal_step* s, int n_steps, float dz, float open_dz, float close_dz, float g,
                     float inv_isat, bool v) {
    Pool pool;
    const uint32_t size = s->ny * s->nx;
    int status = open_dz != 0.0f ? submit(s, Work::nonlinear, NlParams{open_dz, g, inv_isat, size}, v) : 0;
    for (int i = 0; i < n_steps && status == 0; ++i) {
        status = submit(s, Work::step, NlParams{dz, g, inv_isat, size}, v);
    }
    if (status == 0 && close_dz != 0.0f) {
        status = submit(s, Work::nonlinear, NlParams{close_dz, g, inv_isat, size}, v);
    } else {
        // nothing to close, or a failure already to report
    }
    status |= retire_all(s);
    return status;
}

extern "C" int nlse_metal_run(nlse_metal_step* s, int n_steps, float dz, float open_dz, float close_dz, float g,
                              float inv_isat, int has_v) {
    if (s == nullptr) {
        return 1;
    } else {
        try {
            if (n_steps < 0) {
                s->error = "n_steps must be >= 0, got " + std::to_string(n_steps);
                return 1;
            } else {
                return run_steps(s, n_steps, dz, open_dz, close_dz, g, inv_isat, has_v != 0);
            }
        } catch (...) {
            const char* what = caught();
            try {
                retire_all(s);  // nothing may still write the field once this returns
            } catch (...) {
                // the first exception's message is the one reported
            }
            note_exception(s, what);
            return 1;
        }
    }
}
