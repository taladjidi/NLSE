// 1D, 2D and 3D split steps on one MTLCommandQueue: the kernels of kernels.metal around
// VkFFT's in-place Metal transform (VKFFT_BACKEND=5), as nlse_metal_run's
// program says. vkFFT.h defines metal-cpp's implementation: included here only.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "vkFFT.h"

#include "kernels_source.h"
#include "nlse_metal.h"

constexpr int VKFFT_FORWARD = -1;  // VkFFTAppend's direction (vkFFT_RunApp.h)
constexpr int VKFFT_INVERSE = 1;
constexpr size_t COMPLEX64_BYTES = 8;
constexpr int POTENTIAL_KINDS = 3;    // NLSE_METAL_POTENTIAL_NONE to _COMPLEX
constexpr size_t MEMBER_VALUES = 3;  // alpha, g, inv_isat: kernels.metal's packed_float3
// Nonlinear applications per pass; kernels.metal reads it as the macro below.
constexpr uint32_t MAX_APPLICATIONS = 2;
constexpr const char* MAX_APPLICATIONS_MACRO = "NLSE_MAX_APPLICATIONS";
constexpr NS::UInteger POTENTIAL_CONSTANT = 0;  // kernels.metal's function_constant(0)

struct NlParams {  // matches kernels.metal
    float dz[MAX_APPLICATIONS];
    uint32_t count;
    uint32_t size;
    uint32_t v_stride;
};

struct GridParams {  // matches kernels.metal
    float scale;
    uint32_t size;
};

// The device and the kernels' pipelines, built once a process and kept until
// it exits: a pipeline is safe to share between queues and threads.
struct Shared {
    MTL::Device* device = nullptr;
    MTL::ComputePipelineState* nl[POTENTIAL_KINDS] = {};
    MTL::ComputePipelineState* prop = nullptr;
    MTL::ComputePipelineState* grid = nullptr;
    MTL::Size nl_threads[POTENTIAL_KINDS];
    MTL::Size prop_threads;
    MTL::Size grid_threads;
};

static std::mutex shared_mutex;
static const Shared* shared = nullptr;  // set once built; a failed build leaves it null

struct nlse_metal_step {
    uint32_t batch = 1;
    uint32_t ny = 0;
    uint32_t nx = 0;
    uint32_t nz = 1;
    const Shared* shared = nullptr;
    MTL::CommandQueue* queue = nullptr;
    MTL::Buffer* field = nullptr;  // the caller's, bound for one run; nullptr between runs
    // orders the command buffers on a bound field Metal does not track (MLX's)
    MTL::Fence* fence = nullptr;
    MTL::Buffer* members = nullptr;  // batch x MEMBER_VALUES float32, made at create
    MTL::Buffer* rows[NLSE_METAL_MAX_LINEAR] = {};  // each made on first request
    MTL::Buffer* columns[NLSE_METAL_MAX_LINEAR] = {};
    MTL::Buffer* grid[NLSE_METAL_MAX_LINEAR] = {};
    MTL::Buffer* potential = nullptr;
    uint32_t potential_members = 0;  // its grids; 0 before the first request
    // potential's length: context_bytes reads it from another thread, and the
    // buffer itself is released when the member count changes
    std::atomic<long long> potential_bytes{0};
    pfUINT field_bytes = 0;  // VkFFT keeps a pointer to it, as to field
    VkFFTApplication* vkfft = nullptr;
    std::vector<MTL::CommandBuffer*> ring;  // in flight, oldest at head; sized at create
    size_t head = 0;
    size_t count = 0;
    std::string error;
};

// Up to MAX_APPLICATIONS nonlinear lengths waiting for one pass; zeros dropped.
struct Pending {
    float dz[MAX_APPLICATIONS] = {};
    uint32_t count = 0;
    void add(double length) {
        const float d = (float)length;
        if (d != 0.0f) {
            dz[count++] = d;  // never past 2: see nlse_metal_run_params
        } else {
            // no application
        }
    }
};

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

// kernels.metal's kernel name, specialised by POTENTIAL = potential when it is >= 0.
static MTL::ComputePipelineState* make_pipeline(MTL::Device* device, MTL::Library* library, const char* name,
                                                int potential, std::string& error) {
    NS::String* ns_name = NS::String::string(name, NS::UTF8StringEncoding);
    NS::Error* ns_error = nullptr;
    MTL::Function* function = nullptr;
    if (potential >= 0) {
        MTL::FunctionConstantValues* values = MTL::FunctionConstantValues::alloc()->init();
        values->setConstantValue(&potential, MTL::DataTypeInt, POTENTIAL_CONSTANT);
        function = library->newFunction(ns_name, values, &ns_error);
        values->release();
    } else {
        function = library->newFunction(ns_name);
    }
    if (function == nullptr) {
        error = std::string(name) + ": " + describe(ns_error);
        return nullptr;
    } else {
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

static void release_shared(Shared& made) {
    for (MTL::ComputePipelineState* p : made.nl) {
        p->release();  // a message to nil where it was never made: a no-op
    }
    made.prop->release();
    made.grid->release();
    made.device->release();
}

static bool build_pipelines(Shared& made, MTL::Library* library, std::string& error) {
    for (int kind = 0; kind < POTENTIAL_KINDS; ++kind) {
        made.nl[kind] = make_pipeline(made.device, library, "nl_step", kind, error);
        if (made.nl[kind] == nullptr) {
            return false;
        } else {
            made.nl_threads[kind] = threads_1d(made.nl[kind]);
        }
    }
    made.prop = make_pipeline(made.device, library, "propagator_mul", -1, error);
    made.grid = made.prop ? make_pipeline(made.device, library, "propagator_grid_mul", -1, error) : nullptr;
    if (made.grid == nullptr) {
        return false;
    } else {
        made.prop_threads = threads_2d(made.prop);
        made.grid_threads = threads_1d(made.grid);
        return true;
    }
}

static bool build_shared(Shared& made, std::string& error) {
    made.device = MTL::CreateSystemDefaultDevice();
    if (made.device == nullptr) {
        error = "no Metal device";
        return false;
    } else {
        NS::Error* ns_error = nullptr;
        NS::String* source = NS::String::string(NLSE_METAL_KERNELS, NS::UTF8StringEncoding);
        MTL::CompileOptions* options = MTL::CompileOptions::alloc()->init();
        // MTLCompileOptions.preprocessorMacros (Metal.framework MTLLibrary.h)
        options->setPreprocessorMacros(NS::Dictionary::dictionary(
            NS::Number::number(MAX_APPLICATIONS), NS::String::string(MAX_APPLICATIONS_MACRO, NS::UTF8StringEncoding)));
        MTL::Library* library = made.device->newLibrary(source, options, &ns_error);
        options->release();
        if (library == nullptr) {
            error = "kernels.metal: " + describe(ns_error);
            return false;
        } else {
            const bool ok = build_pipelines(made, library, error);
            library->release();
            return ok;
        }
    }
}

// The process's Shared, built by the first call; a failed build keeps nothing,
// so the next call builds again and reports its own error.
static const Shared* acquire_shared(std::string& error) {
    std::lock_guard<std::mutex> guard(shared_mutex);
    if (shared != nullptr) {
        return shared;
    } else {
        Pool pool;
        Shared made;
        if (build_shared(made, error)) {
            shared = new Shared(made);
        } else {
            release_shared(made);
        }
        return shared;
    }
}

static MTL::Buffer* new_zeroed(const nlse_metal_step* s, size_t bytes) {
    MTL::Buffer* buffer = s->shared->device->newBuffer(bytes, MTL::ResourceStorageModeShared);
    if (buffer != nullptr) {
        memset(buffer->contents(), 0, bytes);
    } else {
        // the caller reports it
    }
    return buffer;
}

// One member's points, ny * nx * nz.
static uint32_t member_points(const nlse_metal_step* s) { return s->ny * s->nx * s->nz; }

// One member's grid of complex64: the size of the propagator grid and the potential.
static size_t plane_bytes(const nlse_metal_step* s) { return (size_t)member_points(s) * COMPLEX64_BYTES; }

static bool build_transform(nlse_metal_step* s, int coalesced_bytes) {
    VkFFTConfiguration config = {};
    // The contiguous axis first; an axis of 1 is dropped, so a line is a 1D transform.
    const uint32_t axes[3] = {s->nz, s->nx, s->ny};
    for (uint32_t n : axes) {
        if (n > 1) {
            config.size[config.FFTdim++] = (pfUINT)n;
        } else {
            // nothing to transform along it
        }
    }
    config.numberBatches = (pfUINT)s->batch;  // members, one after another
    config.device = s->shared->device;
    config.queue = s->queue;
    config.buffer = &s->field;  // read when a transform is encoded, never at plan time
    config.bufferSize = &s->field_bytes;
    config.normalize = 0;  // the propagator carries 1/N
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

// Commits one pass that updates the fence, so the first run's wait has one to
// wait for: Apple documents waitForFence as waiting "until another pass updates
// a fence", and no fence never updated.
static bool prime_fence(nlse_metal_step* s) {
    MTL::CommandBuffer* cb = s->queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb ? cb->computeCommandEncoder() : nullptr;
    if (enc == nullptr) {
        s->error = "the command queue made no pass to update the fence";
        return false;
    } else {
        enc->updateFence(s->fence);
        enc->endEncoding();
        cb->commit();  // ahead of every run's in the queue, which orders them
        return true;
    }
}

static bool build(nlse_metal_step* s, int coalesced_bytes, int queue_depth) {
    s->shared = acquire_shared(s->error);
    if (s->shared == nullptr) {
        return false;  // s->error says why
    } else {
        s->queue = s->shared->device->newCommandQueue((NS::UInteger)queue_depth);
        s->field_bytes = (pfUINT)s->batch * plane_bytes(s);
        s->members = s->queue ? new_zeroed(s, (size_t)s->batch * MEMBER_VALUES * sizeof(float)) : nullptr;
        s->fence = s->members ? s->shared->device->newFence() : nullptr;
        if (s->queue == nullptr) {
            s->error = "the Metal device made no command queue";
            return false;
        } else if (s->members == nullptr) {
            s->error = "buffer allocation failed for the members' parameters";
            return false;
        } else if (s->fence == nullptr) {
            s->error = "the Metal device made no fence";
            return false;
        } else if (!prime_fence(s)) {
            return false;  // s->error says why
        } else {
            s->ring.assign((size_t)queue_depth, nullptr);
            return build_transform(s, coalesced_bytes);
        }
    }
}

static bool valid_request(int batch, int ny, int nx, int nz, int coalesced_bytes, int queue_depth,
                          nlse_metal_step** out, std::string& error) {
    if (out == nullptr) {
        error = "out is null";
        return false;
    } else if (batch < 1) {
        error = "batch must be >= 1, got " + std::to_string(batch);
        return false;
    } else if (ny < 1 || nx < 1 || nz < 1) {
        error = "grid must be at least 1 x 1 x 1, got " + std::to_string(ny) + " x " + std::to_string(nx) + " x " +
                std::to_string(nz);
        return false;
    } else if ((uint64_t)ny * (uint64_t)nx * (uint64_t)nz > UINT32_MAX) {
        error = "grid of more points than the kernels index (2^32 - 1)";
        return false;
    } else if ((uint64_t)batch * (uint64_t)ny * (uint64_t)nx * (uint64_t)nz > UINT32_MAX) {
        error = "batch of more points than the kernels index (2^32 - 1)";
        return false;
    } else if (coalesced_bytes < 0) {
        error = "coalesced_bytes must be >= 0, got " + std::to_string(coalesced_bytes);
        return false;
    } else if (queue_depth < 1) {
        error = "queue_depth must be >= 1, got " + std::to_string(queue_depth);
        return false;
    } else {
        return true;
    }
}

static int retire_oldest(nlse_metal_step* s) {
    MTL::CommandBuffer* cb = s->ring[s->head];
    s->ring[s->head] = nullptr;
    s->head = (s->head + 1) % s->ring.size();
    --s->count;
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
    while (s->count > 0) {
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

extern "C" long long nlse_metal_working_set_bytes(void) {
    try {
        Pool pool;
        MTL::Device* device = MTL::CreateSystemDefaultDevice();
        if (device == nullptr) {
            return -1;
        } else {
            const long long bytes = (long long)device->recommendedMaxWorkingSetSize();
            device->release();
            return bytes;
        }
    } catch (...) {
        return -1;
    }
}

extern "C" int nlse_metal_create(int batch, int ny, int nx, int nz, int coalesced_bytes, int queue_depth,
                                 nlse_metal_step** out, char* err, int errlen) {
    nlse_metal_step* s = nullptr;
    try {
        std::string error;
        if (!valid_request(batch, ny, nx, nz, coalesced_bytes, queue_depth, out, error)) {
            copy_error(error.c_str(), err, errlen);
            return 1;
        } else {
            *out = nullptr;
            s = new nlse_metal_step();
            s->batch = (uint32_t)batch;
            s->ny = (uint32_t)ny;
            s->nx = (uint32_t)nx;
            s->nz = (uint32_t)nz;
            bool ok = false;
            {
                Pool pool;
                ok = build(s, coalesced_bytes, queue_depth);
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

// Waits for the work in flight, then frees what the context holds; the
// shared device and pipelines stay.
static void release(nlse_metal_step* s) {
    Pool pool;
    retire_all(s);
    if (s->vkfft != nullptr) {
        deleteVkFFT(s->vkfft);
        delete s->vkfft;
    } else {
        // create failed before the transform was made
    }
    s->members->release();  // a message to nil where allocation failed: a no-op
    s->fence->release();
    s->potential->release();
    for (int j = 0; j < NLSE_METAL_MAX_LINEAR; ++j) {
        s->rows[j]->release();
        s->columns[j]->release();
        s->grid[j]->release();
    }
    s->queue->release();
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

// slot's contents, the buffer made zeroed on the first call; nullptr and
// last_error where j is out of range or allocation fails.
static void* lazy(nlse_metal_step* s, MTL::Buffer** slot, int j, size_t bytes, const char* name) noexcept {
    try {
        if (j < 0 || j >= NLSE_METAL_MAX_LINEAR) {
            s->error = std::string(name) + ": sub-step " + std::to_string(j) + " out of 0 to " +
                       std::to_string(NLSE_METAL_MAX_LINEAR - 1);
            return nullptr;
        } else if (slot[j] == nullptr) {
            Pool pool;
            slot[j] = new_zeroed(s, bytes);
            if (slot[j] == nullptr) {
                s->error = std::string(name) + ": buffer allocation failed";
                return nullptr;
            } else {
                return slot[j]->contents();
            }
        } else {
            return slot[j]->contents();
        }
    } catch (...) {
        note_exception(s, caught());
        return nullptr;
    }
}

extern "C" void* nlse_metal_rows(nlse_metal_step* s, int j) {
    return s ? lazy(s, s->rows, j, (size_t)s->ny * COMPLEX64_BYTES, "rows") : nullptr;
}

extern "C" void* nlse_metal_columns(nlse_metal_step* s, int j) {
    return s ? lazy(s, s->columns, j, (size_t)s->nx * s->nz * COMPLEX64_BYTES, "columns") : nullptr;
}

extern "C" void* nlse_metal_grid(nlse_metal_step* s, int j) {
    return s ? lazy(s, s->grid, j, plane_bytes(s), "grid") : nullptr;
}

extern "C" void* nlse_metal_members(nlse_metal_step* s) { return s ? s->members->contents() : nullptr; }

// The potential's grids for members, remade zeroed when their count changes.
static void* potential_grids(nlse_metal_step* s, int members) {
    if (s->potential != nullptr && s->potential_members != (uint32_t)members) {
        // nlse_metal_run returns with nothing in flight, so nothing reads it now
        s->potential_bytes = 0;
        s->potential->release();
        s->potential = nullptr;
        s->potential_members = 0;
    } else {
        // none yet, or this count: lazy keeps it
    }
    void* contents = lazy(s, &s->potential, 0, (size_t)members * plane_bytes(s), "potential");  // complex capacity
    s->potential_members = contents ? (uint32_t)members : 0;
    s->potential_bytes = contents ? (long long)s->potential->length() : 0;
    return contents;
}

extern "C" void* nlse_metal_potential(nlse_metal_step* s, int kind, int members) {
    if (s == nullptr) {
        return nullptr;
    } else {
        try {
            if (kind != NLSE_METAL_POTENTIAL_REAL && kind != NLSE_METAL_POTENTIAL_COMPLEX) {
                s->error = "potential: kind must be REAL (1) or COMPLEX (2), got " + std::to_string(kind);
                return nullptr;
            } else if (members != 1 && (int64_t)members != (int64_t)s->batch) {
                s->error = "potential: members must be 1 or the batch (" + std::to_string(s->batch) +
                           "), got " + std::to_string(members);
                return nullptr;
            } else {
                return potential_grids(s, members);
            }
        } catch (...) {
            note_exception(s, caught());
            return nullptr;
        }
    }
}

extern "C" long long nlse_metal_context_bytes(const nlse_metal_step* s) {
    if (s == nullptr) {
        return -1;
    } else {
        long long bytes = (long long)s->members->length() + s->potential_bytes;
        const MTL::Buffer* lazies[] = {s->rows[0], s->rows[1], s->rows[2], s->columns[0], s->columns[1],
                                       s->columns[2], s->grid[0], s->grid[1], s->grid[2]};
        for (const MTL::Buffer* b : lazies) {
            bytes += b ? (long long)b->length() : 0;
        }
        const VkFFTConfiguration& config = s->vkfft->configuration;
        bytes += config.allocateTempBuffer ? (long long)config.tempBufferSize[0] : 0;  // VkFFT's scratch
        return bytes;
    }
}

static void encode_nonlinear(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc,
                             const nlse_metal_run_params& p, const Pending& pending) {
    const uint32_t size = member_points(s);
    const NlParams params{{pending.dz[0], pending.dz[1]}, pending.count, size, s->potential_members > 1 ? size : 0};
    enc->setComputePipelineState(s->shared->nl[p.potential]);
    enc->setBuffer(s->field, 0, 0);
    enc->setBuffer(s->members, 0, 4);
    if (p.potential == NLSE_METAL_POTENTIAL_REAL) {
        enc->setBuffer(s->potential, 0, 1);
    } else if (p.potential == NLSE_METAL_POTENTIAL_COMPLEX) {
        enc->setBuffer(s->potential, 0, 3);
    } else {
        // NONE binds no potential
    }
    enc->setBytes(&params, sizeof params, 2);
    enc->dispatchThreads(MTL::Size(params.size, s->batch, 1), s->shared->nl_threads[p.potential]);
}

static void encode_propagator(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc,
                              const nlse_metal_run_params& p, int j) {
    enc->setBuffer(s->field, 0, 0);
    if (p.propagator == NLSE_METAL_PROPAGATOR_GRID) {
        const GridParams params{(float)p.grid_scale, member_points(s)};
        enc->setComputePipelineState(s->shared->grid);
        enc->setBuffer(s->grid[j], 0, 1);
        enc->setBytes(&params, sizeof params, 2);
        enc->dispatchThreads(MTL::Size(params.size, s->batch, 1), s->shared->grid_threads);
    } else {
        const uint32_t shape[2] = {s->nx * s->nz, s->ny};  // a column is an (x, z) plane
        enc->setComputePipelineState(s->shared->prop);
        enc->setBuffer(s->rows[j], 0, 1);
        enc->setBuffer(s->columns[j], 0, 2);
        enc->setBytes(shape, sizeof shape, 3);
        enc->dispatchThreads(MTL::Size(shape[0], s->ny, s->batch), s->shared->prop_threads);
    }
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

// One command buffer, one serial encoder: a whole step (whole = true), or the
// pending lengths alone. pending is what is left for the next buffer.
static int submit(nlse_metal_step* s, const nlse_metal_run_params& p, bool whole, Pending& pending) {
    Pool pool;
    int status = s->count == s->ring.size() ? retire_oldest(s) : 0;
    MTL::CommandBuffer* cb = s->queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb ? cb->computeCommandEncoder() : nullptr;
    if (cb == nullptr) {
        s->error = "the command queue made no command buffer";
        return 1;
    } else if (enc == nullptr) {
        s->error = "the command buffer made no compute encoder";
        return 1;  // cb is autoreleased and never committed
    } else {
        enc->waitForFence(s->fence);  // the previous command buffer's writes
        for (int j = 0; whole && j < p.n_linear; ++j) {
            pending.add(p.before[j]);
            if (pending.count > 0) {
                encode_nonlinear(s, enc, p, pending);
            } else {
                // nothing waits for this linear sub-step
            }
            status |= encode_transform(s, cb, enc, VKFFT_FORWARD);
            encode_propagator(s, enc, p, j);
            status |= encode_transform(s, cb, enc, VKFFT_INVERSE);
            pending = Pending();
            pending.add(p.after[j]);
        }
        if (!whole && pending.count > 0) {
            encode_nonlinear(s, enc, p, pending);
            pending = Pending();
        } else {
            // a step's last lengths wait for the next one
        }
        enc->updateFence(s->fence);
        enc->endEncoding();
        cb->commit();
        s->ring[(s->head + s->count) % s->ring.size()] = cb->retain();
        ++s->count;
        return status;
    }
}

// Why a member's parameter cannot run, or "" where they are all finite.
static std::string member_refusal(const nlse_metal_step* s) {
    const float* values = (const float*)s->members->contents();
    for (size_t k = 0; k < (size_t)s->batch * MEMBER_VALUES; ++k) {
        if (!std::isfinite(values[k])) {
            return "a member's parameter is not finite";
        } else {
            // finite: look at the next
        }
    }
    return std::string();
}

// Why params cannot run on s->field, or "" where they can.
static std::string refusal(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    if (s->field == nullptr) {
        return "the field is null";
    } else if (s->field->length() < s->field_bytes) {
        return "the field buffer holds " + std::to_string(s->field->length()) + " bytes, the context " +
               std::to_string(s->field_bytes);
    } else if (s->field->device() != s->shared->device) {
        return "the field buffer is on another device";
    } else if (p.n_steps < 0) {
        return "n_steps must be >= 0, got " + std::to_string(p.n_steps);
    } else if (p.n_linear < 1 || p.n_linear > NLSE_METAL_MAX_LINEAR) {
        return "n_linear must be 1 to " + std::to_string(NLSE_METAL_MAX_LINEAR) + ", got " +
               std::to_string(p.n_linear);
    } else if (p.potential < 0 || p.potential >= POTENTIAL_KINDS) {
        return "potential kind must be 0 to 2, got " + std::to_string(p.potential);
    } else if (p.potential != NLSE_METAL_POTENTIAL_NONE && s->potential == nullptr) {
        return "the potential was never requested (nlse_metal_potential)";
    } else if (p.propagator != NLSE_METAL_PROPAGATOR_SEPARABLE && p.propagator != NLSE_METAL_PROPAGATOR_GRID) {
        return "propagator kind must be 0 or 1, got " + std::to_string(p.propagator);
    } else {
        bool finite = std::isfinite(p.open) && std::isfinite(p.close) && std::isfinite(p.grid_scale);
        for (int j = 0; j < p.n_linear; ++j) {
            const bool grid = p.propagator == NLSE_METAL_PROPAGATOR_GRID;
            const bool missing = grid ? s->grid[j] == nullptr : s->rows[j] == nullptr || s->columns[j] == nullptr;
            if (p.n_steps > 0 && missing) {
                return "sub-step " + std::to_string(j) + "'s propagator was never requested";
            } else {
                finite = finite && std::isfinite(p.before[j]) && std::isfinite(p.after[j]);
            }
        }
        if (!finite) {
            return "a length or a parameter is not finite";
        } else {
            return member_refusal(s);
        }
    }
}

static int run_program(nlse_metal_step* s, const nlse_metal_run_params& p) {
    Pool pool;
    Pending pending;
    pending.add(p.open);
    int status = 0;
    for (int i = 0; i < p.n_steps && status == 0; ++i) {
        status = submit(s, p, true, pending);
    }
    pending.add(p.close);
    if (status == 0 && pending.count > 0) {
        status = submit(s, p, false, pending);
    } else {
        // nothing left to apply, or a failure already to report
    }
    status |= retire_all(s);
    return status;
}

// Binds a buffer as s->field for one run: VkFFT reads s->field when it encodes.
struct FieldBinding {
    nlse_metal_step* s;
    FieldBinding(nlse_metal_step* step, MTL::Buffer* bound) : s(step) { s->field = bound; }
    ~FieldBinding() { s->field = nullptr; }
};

extern "C" int nlse_metal_run(nlse_metal_step* s, const nlse_metal_run_params* p, void* field) {
    if (s == nullptr) {
        return 1;
    } else {
        // unbound after the catch below has waited for the work in flight
        FieldBinding binding(s, (MTL::Buffer*)field);
        try {
            const std::string why = p ? refusal(s, *p) : std::string("params is null");
            if (!why.empty()) {
                s->error = why;
                return 1;
            } else {
                return run_program(s, *p);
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
