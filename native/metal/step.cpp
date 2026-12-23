// 1D, 2D and 3D split and RK4 steps encoded into a caller's command buffer: the kernels of
// kernels.metal around VkFFT's Metal transform (VKFFT_BACKEND=5), forward from the field to
// the context's increment and inverse in place there, or a plane's two fused passes
// (fused_axis.metal), as nlse_metal_run_params' program says. vkFFT.h defines metal-cpp's
// implementation: included here only.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <string>

#include "vkFFT.h"

#include "kernels_source.h"
#include "nlse_metal.h"

constexpr int VKFFT_FORWARD = -1;  // VkFFTAppend's direction (vkFFT_RunApp.h)
constexpr int VKFFT_INVERSE = 1;
constexpr size_t COMPLEX64_BYTES = 8;
constexpr int POTENTIAL_KINDS = 3;    // NLSE_METAL_POTENTIAL_NONE to _COMPLEX
constexpr size_t MEMBER_VALUES = 3;  // alpha, g, inv_isat: kernels.metal's packed_float3
constexpr uint32_t MAX_APPLICATIONS = 2;  // nonlinear applications per pass
constexpr NS::UInteger POTENTIAL_CONSTANT = 0;  // kernels.metal's function_constant(0)
constexpr NS::UInteger NONLOCAL_CONSTANT = 1;   // kernels.metal's function_constant(1)
constexpr NS::UInteger GRID_MEDIUM_CONSTANT = 2;  // kernels.metal's function_constant(2)
constexpr size_t FLOAT32_BYTES = 4;  // bytes, IEEE 754 binary32: the response's values
// kernels.metal's hankel_gemm function constants: HANKEL_REAL, HANKEL_FORWARD, HANKEL_ALIGNED.
constexpr NS::UInteger HANKEL_REAL_CONSTANT = 3;
constexpr NS::UInteger HANKEL_FORWARD_CONSTANT = 4;
constexpr NS::UInteger HANKEL_ALIGNED_CONSTANT = 5;
// Real columns (two a complex row, one a real row) up to which a class serves, and the most nodes
// whose T the mid class reads straight from device memory (36 MiB of float32 at 3072): past it the
// staged class is faster at 9 rows (docs/optimization-log.md, NLSE_radial, its tile classes).
constexpr uint32_t HANKEL_NARROW_COLUMNS = 16;
constexpr uint32_t HANKEL_MID_COLUMNS = 32;
constexpr uint32_t HANKEL_DIRECT_NODES = 3072;
constexpr int HANKEL_MODES = 2;  // complex (0) or real (1) rows; forward (1) or back (0); aligned or not
struct HankelClass {
    const char* name;
    uint32_t nodes;    // TM: output nodes a group
    uint32_t columns;  // TJ: real columns a group
    uint32_t threads;  // 32 WM WJ SK
    uint32_t align;    // nodes a multiple of which it reads unguarded: of BK SK, TM and 4 (float4 loads)
};
constexpr HankelClass HANKEL_CLASSES[] = {  // the instantiations at the end of kernels.metal
    {"hankel_gemm_narrow", 16, 8, 256, 128},
    {"hankel_gemm_mid", 32, 32, 256, 64},
    {"hankel_gemm_mid_staged", 64, 32, 256, 64},
    {"hankel_gemm_wide", 32, 32, 128, 32},
};
constexpr int HANKEL_CLASS_COUNT = sizeof(HANKEL_CLASSES) / sizeof(HANKEL_CLASSES[0]);
constexpr int NONLOCAL_KINDS = 2;  // nl_step reads |A|^2 (0) or its smoothing (1)
constexpr uint32_t FLOATS_PER_COMPLEX = 2;  // a complex64 is two float32
// An R2C transform of n real points keeps n / SPECTRUM_HALVES + 1 bins, the rest their conjugates.
constexpr uint32_t SPECTRUM_HALVES = 2;
// RK4's buffers, each a field's size: the state A, the stage's argument and the
// slopes' sum, bound from kernels.metal's buffer(RK4_FIRST_SLOT) on.
constexpr int RK4_BUFFERS = 3;
constexpr NS::UInteger RK4_FIRST_SLOT = 6;
constexpr uint32_t RK4_STAGES = 4;
// An RK4 pass of one axis (fused_axis.metal's rk4_pass) ends a stage and opens the next: pass 0 opens
// the run's first, pass RK4_LAST ends its last. The same buffers, from buffer(RK4_PASS_SLOT) on.
constexpr uint32_t RK4_LAST = RK4_STAGES + 1;
constexpr uint32_t RK4_PASSES = RK4_LAST + 1;
constexpr uint32_t RK4_PASS_SLOT = 23;
// A coupled run: its pairs' members (g_x, omega_half), kernels.metal's float2 at
// buffer(COUPLING_SLOT), and the second component's grid at GRID2_SLOT.
constexpr size_t COUPLING_VALUES = 2;
constexpr NS::UInteger COUPLING_SLOT = 9;
constexpr NS::UInteger GRID2_SLOT = 3;
// A coupled run's drive map: NLSE_METAL_DRIVE_TERMS complex64 grids, kernels.metal's buffer(10).
constexpr NS::UInteger DRIVE_SLOT = 10;
constexpr size_t DRIVE_FLOATS = 2 * NLSE_METAL_DRIVE_TERMS;  // a term's complex64, as floats
constexpr uint32_t PAIR = 2;  // members a coupled field has
// chi_step's buffers past the field, the potential and its params (kernels.metal), and its
// largest group: kernels.metal's CHI_GROUP.
constexpr NS::UInteger CHI_TABLE_SLOT = 3;
constexpr NS::UInteger CHI_BELOW_SLOT = 4;
constexpr NS::UInteger CHI_PEAK_SLOT = 5;
constexpr NS::UInteger CHI_GROUP = 256;
// The increment IFFT(M FFT(A)), kernels.metal's buffer(INCREMENT_SLOT), and the offsets
// of the separable P - 1, propagator_mul's and propagator_outer's buffer(4).
constexpr NS::UInteger INCREMENT_SLOT = 11;
constexpr NS::UInteger OFFSETS_SLOT = 4;
constexpr NS::UInteger FACTORS_SLOT = 5;  // propagator_mul's alone
// A coupled pair's second potential map, kernels.metal's REAL_V2_SLOT and COMPLEX_V2_SLOT.
constexpr NS::UInteger REAL_V2_SLOT = 12;
constexpr NS::UInteger COMPLEX_V2_SLOT = 13;
// A grid medium's maps from kernels.metal's MEDIUM_FIRST_SLOT, a term each from NLSE_METAL_MAP_ALPHA
// on, and its MediumParams at MEDIUM_SLOT.
constexpr NS::UInteger MEDIUM_FIRST_SLOT = 14;
constexpr NS::UInteger MEDIUM_SLOT = 22;
// A plane's passes of one axis (fused_axis.metal): their function constants, buffers, and the
// lengths they transform.
constexpr uint32_t AXIS_POINTS_CONSTANT = 6;
constexpr uint32_t AXIS_COLUMNS_CONSTANT = 7;
constexpr uint32_t LINE_LENGTHS_CONSTANT = 8;
constexpr uint32_t LOSSLESS_CONSTANT = 9;
constexpr uint32_t RK4_STAGE_CONSTANT = 10;
constexpr uint32_t PASS_END_CONSTANT = 11;
// What else a non-local step's pass does: intensity_pass ends a linear sub-step, nonlocal_pass begins one
// (LINEAR) or transforms |A|^2 again for a second length (INTENSITY).
constexpr uint32_t PASS_END_NONE = 0;
constexpr uint32_t PASS_END_LINEAR = 1;
constexpr uint32_t PASS_END_INTENSITY = 2;
constexpr int PASS_ENDS = 3;
constexpr int PLANE_AXES = 2;  // lines (0) and columns (1)
constexpr uint32_t AXIS_TWIDDLE_SLOT = 6;
constexpr uint32_t AXIS_FACTOR_SLOT = 7;  // the rows, or the lines' factors; line_factors' columns
constexpr uint32_t AXIS_OFFSETS_SLOT = 8;  // line_factors' alone
constexpr uint32_t AXIS_PARAMS_SLOT = 9;
constexpr uint32_t RESPONSE_SLOT = 8;   // smooth_pass' alone
constexpr uint32_t SPECTRUM_SLOT = 10;  // the non-local passes' alone: half_spectrum
constexpr uint32_t AXIS_RADIX = 16;       // points of a line a thread holds
constexpr uint32_t AXIS_SPLIT_RADIX = 8;  // and where its group's exchange is split
constexpr uint32_t AXIS_MIN_POINTS = 32;    // two stages, the first of 2 points
constexpr uint32_t AXIS_MAX_POINTS = 4096;  // three of 16, a line of 32 KB, every Apple GPU's threadgroup memory
constexpr uint32_t AXIS_MAX_GROUP_POINTS = 2 * AXIS_MAX_POINTS;  // of a group of columns, its exchange split

struct Macro {
    const char* name;
    uint32_t value;
};
// What the shaders read of the constants above, as preprocessor macros.
constexpr Macro SHADER_MACROS[] = {
    {"NLSE_MAX_APPLICATIONS", MAX_APPLICATIONS},
    {"AXIS_POINTS_CONSTANT", AXIS_POINTS_CONSTANT},
    {"AXIS_COLUMNS_CONSTANT", AXIS_COLUMNS_CONSTANT},
    {"LINE_LENGTHS_CONSTANT", LINE_LENGTHS_CONSTANT},
    {"LOSSLESS_CONSTANT", LOSSLESS_CONSTANT},
    {"RK4_STAGE_CONSTANT", RK4_STAGE_CONSTANT},
    {"RK4_LAST", RK4_LAST},
    {"PASS_END_CONSTANT", PASS_END_CONSTANT},
    {"PASS_END_LINEAR", PASS_END_LINEAR},
    {"PASS_END_INTENSITY", PASS_END_INTENSITY},
    {"RK4_PASS_SLOT", RK4_PASS_SLOT},
    {"AXIS_TWIDDLE_SLOT", AXIS_TWIDDLE_SLOT},
    {"AXIS_FACTOR_SLOT", AXIS_FACTOR_SLOT},
    {"AXIS_OFFSETS_SLOT", AXIS_OFFSETS_SLOT},
    {"AXIS_PARAMS_SLOT", AXIS_PARAMS_SLOT},
    {"RESPONSE_SLOT", RESPONSE_SLOT},
    {"SPECTRUM_SLOT", SPECTRUM_SLOT},
    {"AXIS_RADIX", AXIS_RADIX},
    {"AXIS_SPLIT_RADIX", AXIS_SPLIT_RADIX},
    {"AXIS_WHOLE_POINTS", AXIS_MAX_POINTS},
};
// What a profiled pass nlse_metal_fail_next_passes marked reports as Metal's description.
constexpr const char* INJECTED_FAILURE = "injected by nlse_metal_fail_next_passes, as a test's GPU failure";
// What a failed command buffer reports when Metal gives no error with it.
constexpr const char* NO_METAL_ERROR = "Metal gave no error";

// Profiled passes this thread commits next that read as failed: tests only.
static thread_local int passes_to_fail = 0;

// A command buffer that failed on the GPU: nlse_metal_profile returns NLSE_METAL_DEVICE_FAILED.
struct BufferFailed : std::runtime_error {
    using std::runtime_error::runtime_error;
};
constexpr int MEDIUM_TERMS = NLSE_METAL_MAP_KINDS - NLSE_METAL_MAP_ALPHA;
// The interaction kernels a run steps by, interaction_kernel's index into them.
constexpr int INTERACTION_KERNELS = 4;
constexpr const char* INTERACTION_NAMES[INTERACTION_KERNELS] = {"nl_step", "rk4_stage", "coupled_step",
                                                                "rk4_stage_coupled"};
// Each NLSE_METAL_MAP_* kind's name, for a refusal.
constexpr const char* MAP_NAMES[] = {"potential", "second potential", "drive", "alpha", "g", "inv_isat",
                                     "second alpha", "second g", "second inv_isat", "g12", "g21"};
static_assert(sizeof MAP_NAMES / sizeof MAP_NAMES[0] == NLSE_METAL_MAP_KINDS, "a name a map kind");
// The radices VkFFT transforms by itself; any other prime factor goes through Rader's or
// Bluestein's algorithm (its README, "Radix-2/3/4/5/7/8/11/13 FFT").
constexpr uint32_t VKFFT_RADICES[] = {2, 3, 5, 7, 11, 13};
// bytes, a 1024^2 complex64 plane: from it a batch convolves plane by plane, its field and
// increment in the GPU's cache, below it its separable step is faster (512^2 x 8: 0.293
// against 0.265 ms, 1024^2 x 2: 0.253 against 0.319; docs/optimization-log.md).
constexpr size_t MEMBER_CONVOLUTION_BYTES = (size_t)1 << 23;

struct NlParams {  // matches kernels.metal
    float dz[MAX_APPLICATIONS];
    uint32_t count;
    uint32_t size;
    uint32_t v_stride;
    uint32_t inner;
    uint32_t padded;
    uint32_t add;
};

struct AxisParams {  // matches fused_axis.metal
    uint32_t ny;
    uint32_t nx;
    uint32_t factors;
    float scale;
};

struct NonlocalParams {  // matches fused_axis.metal
    uint32_t ny;
    uint32_t nx;
    uint32_t row;
    uint32_t spectrum;
    float scale;
};

struct SmoothParams {  // matches kernels.metal
    uint32_t inner;
    uint32_t padded;
    uint32_t rows;
    uint32_t response_cols;
    uint32_t add;
};

// kernels.metal's NLSE_COUPLED_*: what a coupled application does.
constexpr uint32_t COUPLED_INTERACT = 1;
constexpr uint32_t COUPLED_ROTATE = 2;

struct CoupledParams {  // matches kernels.metal
    float dz[MAX_APPLICATIONS];
    uint32_t count;
    uint32_t before;
    uint32_t parts;
    uint32_t size;
    uint32_t v_stride;
    uint32_t v2_stride;
    uint32_t inner;
    uint32_t padded;
    uint32_t drive;
    uint32_t drive_stride;
    uint32_t add;
    float rate[DRIVE_FLOATS];  // packed_float2 per term, as kernels.metal
};
static_assert(NLSE_METAL_DRIVE_TERMS == 2, "kernels.metal's CoupledParams.rate");

struct ChiParams {  // matches kernels.metal
    float dz[MAX_APPLICATIONS];
    uint32_t count;
    uint32_t size;
    uint32_t potential_size;
    uint32_t total;
    int32_t potential;
    int32_t points;
    int32_t batched;
    float offset;
    float step;
    uint32_t add;
};

struct HankelParams {  // matches kernels.metal
    uint32_t nodes;
    uint32_t rows;
    uint32_t in_stride;
    uint32_t out_stride;
    float factor;
};

struct GridParams {  // matches kernels.metal
    float scale;
    uint32_t size;
};

struct Rk4Params {  // matches kernels.metal
    float h;
    uint32_t stage;
    uint32_t size;
    uint32_t v_stride;
    uint32_t v2_stride;
    uint32_t inner;
    uint32_t padded;
};

struct MediumParams {  // matches kernels.metal
    uint32_t bound;
    uint32_t stride[MEDIUM_TERMS];
};

// The device and the kernels' pipelines, built once a process and kept until
// it exits: a pipeline is safe to share between queues and threads.
struct Shared {
    MTL::Device* device = nullptr;
    MTL::Library* library = nullptr;  // kept for the GRID_MEDIUM pipelines (ensure_medium)
    MTL::ComputePipelineState* nl[NONLOCAL_KINDS][POTENTIAL_KINDS] = {};
    MTL::ComputePipelineState* rk4[NONLOCAL_KINDS][POTENTIAL_KINDS] = {};
    MTL::ComputePipelineState* coupled[NONLOCAL_KINDS][POTENTIAL_KINDS] = {};
    MTL::ComputePipelineState* rk4_coupled[NONLOCAL_KINDS][POTENTIAL_KINDS] = {};
    MTL::ComputePipelineState* load = nullptr;
    MTL::ComputePipelineState* prop = nullptr;
    MTL::ComputePipelineState* grid = nullptr;
    MTL::ComputePipelineState* grid_pair = nullptr;
    MTL::ComputePipelineState* intensity = nullptr;
    MTL::ComputePipelineState* response = nullptr;
    MTL::ComputePipelineState* chi = nullptr;
    MTL::ComputePipelineState* outer = nullptr;  // a convolution's kernel, filled
    MTL::ComputePipelineState* line_factors = nullptr;  // the fused line passes' factors, filled
    MTL::ComputePipelineState* add = nullptr;    // field += increment
    MTL::Size nl_threads[NONLOCAL_KINDS][POTENTIAL_KINDS];
    MTL::Size rk4_threads[NONLOCAL_KINDS][POTENTIAL_KINDS];
    MTL::Size coupled_threads[NONLOCAL_KINDS][POTENTIAL_KINDS];
    MTL::Size rk4_coupled_threads[NONLOCAL_KINDS][POTENTIAL_KINDS];
    MTL::Size load_threads;
    MTL::Size prop_threads;
    MTL::Size grid_threads;
    MTL::Size intensity_threads;
    MTL::Size response_threads;
    MTL::Size outer_threads;
    MTL::Size line_factors_threads;
    MTL::Size add_threads;
    NS::UInteger chi_group = 0;  // chi_step's group: a power of two, at most CHI_GROUP
};

static std::mutex shared_mutex;
static const Shared* shared = nullptr;  // set once built; a failed build leaves it null

// An interaction kernel's pipeline and its group.
struct Interaction {
    MTL::ComputePipelineState* pipe = nullptr;
    MTL::Size threads;
};

// Each interaction kernel with GRID_MEDIUM set, built by the first run that reads a grid
// medium through it (ensure_medium) and kept until the process exits, as Shared's.
static std::mutex medium_mutex;
static Interaction medium_interactions[INTERACTION_KERNELS][NONLOCAL_KINDS][POTENTIAL_KINDS];

// The passes of one axis: a linear sub-step's, RK4's, and the three of a non-local step.
enum class AxisKind { LINEAR, RK4, INTENSITY, SMOOTH, NONLOCAL };
constexpr int AXIS_KINDS = 5;

// What a fused pass' pipeline is specialised by: columns a group of columns, 0 for one of a line. A
// line_pass has the potential, grid medium, losses and count of the lengths it takes, an RK4 or
// nonlocal_pass the run's on either axis. part is the RK4 stage a pass ends, or a non-local one's PASS_END_*.
struct AxisKey {
    uint32_t points;
    uint32_t columns;
    int potential;
    bool medium;
    uint32_t lengths;
    bool lossless;
    AxisKind kind = AxisKind::LINEAR;
    uint32_t part = 0;
    auto operator<=>(const AxisKey&) const = default;
};

// Each fused pass' pipeline and each length's twiddles, exp(-2 pi i k / n) for k < n, built by the
// first run that takes them (ensure_fused, ensure_rk4_passes) and kept until the process exits, as Shared's.
static std::mutex axis_mutex;
static std::map<AxisKey, MTL::ComputePipelineState*> axis_pipelines;
static std::map<uint32_t, MTL::Buffer*> axis_twiddles;

// Each hankel_gemm pipeline, by class, real, forward and aligned, built by the first run that
// encodes it (hankel_pipeline) and kept until the process exits, as Shared's.
static std::mutex hankel_mutex;
static MTL::ComputePipelineState* hankel_pipes[HANKEL_CLASS_COUNT][HANKEL_MODES][HANKEL_MODES][HANKEL_MODES];

// A profiled run's queue and what it has timed (nlse_metal_profile).
struct Profile {
    MTL::CommandQueue* queue = nullptr;
    double* seconds = nullptr;  // the caller's, capacity long
    int32_t* kinds = nullptr;
    int32_t capacity = 0;
    int32_t count = 0;
};

struct nlse_metal_step {
    uint32_t batch = 1;
    uint32_t ny = 0;
    uint32_t nx = 0;
    uint32_t nz = 1;
    const Shared* shared = nullptr;
    MTL::CommandQueue* queue = nullptr;  // VkFFT's, for its plans' uploads: a run is the caller's
    // the caller's field, command buffer and fence, bound for one encode; nullptr between encodes
    MTL::Buffer* field = nullptr;
    MTL::CommandBuffer* command_buffer = nullptr;
    MTL::Fence* fence = nullptr;  // orders the encode's passes and the caller's
    MTL::Buffer* members = nullptr;  // batch x MEMBER_VALUES float32, made at create
    MTL::Buffer* rows[NLSE_METAL_MAX_LINEAR] = {};  // each made on first request
    MTL::Buffer* columns[NLSE_METAL_MAX_LINEAR] = {};
    MTL::Buffer* grid[NLSE_METAL_MAX_LINEAR] = {};
    MTL::Buffer* grid2[NLSE_METAL_MAX_LINEAR] = {};  // a coupled run's second component's
    MTL::Buffer* offsets[NLSE_METAL_MAX_LINEAR] = {};
    MTL::Buffer* lines[NLSE_METAL_MAX_LINEAR] = {};  // the fused line passes' factors, filled each run (line_factors)
    MTL::Buffer* increment = nullptr;  // IFFT(M FFT(A)), a field's size, made at create
    MTL::Buffer* coupling = nullptr;  // batch x COUPLING_VALUES float32, made on first request
    MTL::Buffer* rk4[RK4_BUFFERS] = {};  // made on the first RK4 run (ensure_rk4)
    pfUINT field_bytes = 0;  // VkFFT keeps a pointer to it, as to field and increment
    VkFFTApplication* vkfft = nullptr;
    int coalesced_bytes = 0;  // the field transform's, for the smoothing's
    MTL::Buffer* response = nullptr;  // float32, made on first request (response_cols)
    MTL::Buffer* smoothed = nullptr;  // made on the first non-local run (padded_row)
    pfUINT smoothed_bytes = 0;        // VkFFT keeps a pointer to it
    VkFFTApplication* smoothing = nullptr;  // in place on smoothed (ensure_smoothing)
    // Sub-step j's propagator as the full grid VkFFT's convolution multiplies by, and the
    // transform running FFT, product and inverse as one: made on the first run that takes
    // them (ensure_convolution), the transform unfit where VkFFT splits an axis.
    MTL::Buffer* kernel[NLSE_METAL_MAX_LINEAR] = {};
    pfUINT kernel_bytes = 0;  // VkFFT keeps a pointer to it
    VkFFTApplication* convolution = nullptr;
    bool convolution_unfit = false;
    uint64_t filled_serial = 0;    // the run serial kernel[] hold, 0 for none (ready_convolution)
    int32_t filled_linear = 0;     // the sub-steps of that run: the kernels filled
    uint64_t previous_serial = 0;  // the last convolving run's
    // Columns a group of a fused step's column pass, 0 where the context keeps VkFFT's step; and the
    // run's pipelines, a line pass' by its count of lengths, set by ensure_fused, an RK4 pass' by the
    // stage it ends, set by ensure_rk4_passes.
    uint32_t fused_columns = 0;
    MTL::ComputePipelineState* column_pass = nullptr;
    MTL::ComputePipelineState* line_pass[MAX_APPLICATIONS + 1] = {};
    MTL::ComputePipelineState* rk4_pass[RK4_PASSES] = {};
    // The non-local step's, by kind, axis and PASS_END_*, set by ensure_nonlocal_passes; and the transform of
    // |A|^2 along one axis they pass on, half of it, made on the first run that takes them.
    MTL::ComputePipelineState* nonlocal_pass[AXIS_KINDS][PLANE_AXES][PASS_ENDS] = {};
    MTL::Buffer* half_spectrum = nullptr;
    std::string error;
    Profile* profile = nullptr;  // set during nlse_metal_profile alone: each pass its own command buffer
    Interaction medium;  // the run's GRID_MEDIUM interaction, set by ensure_medium where it binds a medium
    // A radial line's (nlse_metal_create_hankel): its linear step is two products by the run's Hankel
    // matrix (hankel_matrix), not VkFFT's, through spectrum, a field's size, made at create.
    bool hankel = false;
    MTL::Buffer* spectrum = nullptr;
};

// Up to MAX_APPLICATIONS nonlinear lengths waiting for one pass; zeros dropped.
// Bit k of before: length k precedes its linear step (a coupled run rotates first).
struct Pending {
    float dz[MAX_APPLICATIONS] = {};
    uint32_t count = 0;
    uint32_t before = 0;
    uint32_t drive = 0;  // bit 0: the drive follows this pass's application
    bool owed = false;   // the pass adds the last linear step's increment to A first
    float rate[DRIVE_FLOATS] = {};  // as CoupledParams' rate
    void add(double length, bool precedes) {
        const float d = (float)length;
        if (d != 0.0f) {
            before |= (precedes ? 1u : 0u) << count;
            dz[count++] = d;  // never past 2: see nlse_metal_run_params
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

// kernels.metal's kernel name, specialised by POTENTIAL = potential, NONLOCAL = nonlocal and
// GRID_MEDIUM = grid when potential is >= 0.
static MTL::ComputePipelineState* make_pipeline(MTL::Device* device, MTL::Library* library, const char* name,
                                                int potential, bool nonlocal, std::string& error,
                                                bool grid = false) {
    NS::String* ns_name = NS::String::string(name, NS::UTF8StringEncoding);
    NS::Error* ns_error = nullptr;
    MTL::Function* function = nullptr;
    if (potential >= 0) {
        MTL::FunctionConstantValues* values = MTL::FunctionConstantValues::alloc()->init();
        values->setConstantValue(&potential, MTL::DataTypeInt, POTENTIAL_CONSTANT);
        values->setConstantValue(&nonlocal, MTL::DataTypeBool, NONLOCAL_CONSTANT);
        values->setConstantValue(&grid, MTL::DataTypeBool, GRID_MEDIUM_CONSTANT);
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

// hankel_gemm of class c, specialised by HANKEL_REAL, HANKEL_FORWARD and HANKEL_ALIGNED.
static MTL::ComputePipelineState* make_hankel_pipeline(MTL::Device* device, MTL::Library* library, int c, bool real,
                                                       bool forward, bool aligned, std::string& error) {
    NS::Error* ns_error = nullptr;
    MTL::FunctionConstantValues* values = MTL::FunctionConstantValues::alloc()->init();
    values->setConstantValue(&real, MTL::DataTypeBool, HANKEL_REAL_CONSTANT);
    values->setConstantValue(&forward, MTL::DataTypeBool, HANKEL_FORWARD_CONSTANT);
    values->setConstantValue(&aligned, MTL::DataTypeBool, HANKEL_ALIGNED_CONSTANT);
    MTL::Function* function =
        library->newFunction(NS::String::string(HANKEL_CLASSES[c].name, NS::UTF8StringEncoding), values, &ns_error);
    values->release();
    if (function == nullptr) {
        error = std::string(HANKEL_CLASSES[c].name) + ": " + describe(ns_error);
        return nullptr;
    } else {
        MTL::ComputePipelineState* pipe = device->newComputePipelineState(function, &ns_error);
        function->release();
        if (pipe == nullptr) {
            error = std::string(HANKEL_CLASSES[c].name) + ": " + describe(ns_error);
            return nullptr;
        } else if (pipe->maxTotalThreadsPerThreadgroup() < HANKEL_CLASSES[c].threads) {
            error = std::string(HANKEL_CLASSES[c].name) + ": a group takes " +
                    std::to_string(pipe->maxTotalThreadsPerThreadgroup()) + " threads, the class " +
                    std::to_string(HANKEL_CLASSES[c].threads);
            pipe->release();
            return nullptr;
        } else {
            return pipe;
        }
    }
}

// Threads of a group of columns, or of a line's (columns 0).
static uint32_t axis_threads(uint32_t points, uint32_t columns) {
    const uint32_t held = points * std::max(columns, 1u);
    return held / (held > AXIS_MAX_POINTS ? AXIS_SPLIT_RADIX : AXIS_RADIX);
}

// The kernel key specialises.
static const char* axis_kernel(const AxisKey& key) {
    switch (key.kind) {
        case AxisKind::RK4:
            return key.columns > 0 ? "rk4_column" : "rk4_line";
        case AxisKind::INTENSITY:
            return "intensity_pass";
        case AxisKind::SMOOTH:
            return "smooth_pass";
        case AxisKind::NONLOCAL:
            return "nonlocal_pass";
        default:  // LINEAR
            return key.columns > 0 ? "column_pass" : "line_pass";
    }
}

// axis_kernel specialised by key: nullptr with error set where Metal makes none, or one whose
// groups take fewer threads than the pass needs.
static MTL::ComputePipelineState* make_axis_pipeline(const Shared* made, const AxisKey& key, std::string& error) {
    const char* name = axis_kernel(key);
    const uint32_t threads = axis_threads(key.points, key.columns);
    const bool nonlocal = false;
    NS::Error* ns_error = nullptr;
    MTL::FunctionConstantValues* values = MTL::FunctionConstantValues::alloc()->init();
    values->setConstantValue(&key.potential, MTL::DataTypeInt, POTENTIAL_CONSTANT);
    values->setConstantValue(&nonlocal, MTL::DataTypeBool, NONLOCAL_CONSTANT);
    values->setConstantValue(&key.medium, MTL::DataTypeBool, GRID_MEDIUM_CONSTANT);
    values->setConstantValue(&key.points, MTL::DataTypeUInt, AXIS_POINTS_CONSTANT);
    values->setConstantValue(&key.columns, MTL::DataTypeUInt, AXIS_COLUMNS_CONSTANT);
    values->setConstantValue(&key.lengths, MTL::DataTypeUInt, LINE_LENGTHS_CONSTANT);
    values->setConstantValue(&key.lossless, MTL::DataTypeBool, LOSSLESS_CONSTANT);
    values->setConstantValue(&key.part, MTL::DataTypeUInt, RK4_STAGE_CONSTANT);
    values->setConstantValue(&key.part, MTL::DataTypeUInt, PASS_END_CONSTANT);
    MTL::Function* function =
        made->library->newFunction(NS::String::string(name, NS::UTF8StringEncoding), values, &ns_error);
    values->release();
    MTL::ComputePipelineState* pipe = function ? made->device->newComputePipelineState(function, &ns_error) : nullptr;
    function->release();  // a message to nil where there is none: a no-op
    if (pipe == nullptr) {
        error = std::string(name) + ": " + describe(ns_error);
        return nullptr;
    } else if (pipe->maxTotalThreadsPerThreadgroup() < threads) {
        error = std::string(name) + ": a group takes " + std::to_string(pipe->maxTotalThreadsPerThreadgroup()) +
                " threads, the pass " + std::to_string(threads);
        pipe->release();
        return nullptr;
    } else {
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
    for (int nonlocal = 0; nonlocal < NONLOCAL_KINDS; ++nonlocal) {
        for (int kind = 0; kind < POTENTIAL_KINDS; ++kind) {
            made.nl[nonlocal][kind]->release();  // a message to nil where it was never made: a no-op
            made.rk4[nonlocal][kind]->release();
            made.coupled[nonlocal][kind]->release();
            made.rk4_coupled[nonlocal][kind]->release();
        }
    }
    made.load->release();
    made.prop->release();
    made.grid->release();
    made.grid_pair->release();
    made.intensity->release();
    made.response->release();
    made.chi->release();
    made.outer->release();
    made.line_factors->release();
    made.add->release();
    made.library->release();
    made.device->release();
}

static bool build_pipelines(Shared& made, MTL::Library* library, std::string& error) {
    for (int nonlocal = 0; nonlocal < NONLOCAL_KINDS; ++nonlocal) {
        for (int kind = 0; kind < POTENTIAL_KINDS; ++kind) {
            made.nl[nonlocal][kind] = make_pipeline(made.device, library, "nl_step", kind, nonlocal == 1, error);
            made.rk4[nonlocal][kind] = made.nl[nonlocal][kind]
                                           ? make_pipeline(made.device, library, "rk4_stage", kind, nonlocal == 1, error)
                                           : nullptr;
            made.coupled[nonlocal][kind] =
                made.rk4[nonlocal][kind] ? make_pipeline(made.device, library, "coupled_step", kind, nonlocal == 1, error)
                                         : nullptr;
            made.rk4_coupled[nonlocal][kind] =
                made.coupled[nonlocal][kind]
                    ? make_pipeline(made.device, library, "rk4_stage_coupled", kind, nonlocal == 1, error)
                    : nullptr;
            if (made.rk4_coupled[nonlocal][kind] == nullptr) {
                return false;
            } else {
                made.nl_threads[nonlocal][kind] = threads_1d(made.nl[nonlocal][kind]);
                made.rk4_threads[nonlocal][kind] = threads_1d(made.rk4[nonlocal][kind]);
                made.coupled_threads[nonlocal][kind] = threads_1d(made.coupled[nonlocal][kind]);
                made.rk4_coupled_threads[nonlocal][kind] = threads_1d(made.rk4_coupled[nonlocal][kind]);
            }
        }
    }
    made.load = make_pipeline(made.device, library, "rk4_load", -1, false, error);
    if (made.load == nullptr) {
        return false;
    } else {
        made.load_threads = threads_1d(made.load);
    }
    made.prop = make_pipeline(made.device, library, "propagator_mul", -1, false, error);
    made.grid = made.prop ? make_pipeline(made.device, library, "propagator_grid_mul", -1, false, error) : nullptr;
    made.grid_pair = made.grid ? make_pipeline(made.device, library, "propagator_grid_pair_mul", -1, false, error)
                               : nullptr;
    made.intensity = made.grid_pair ? make_pipeline(made.device, library, "intensity", -1, false, error) : nullptr;
    made.response = made.intensity ? make_pipeline(made.device, library, "response_mul", -1, false, error) : nullptr;
    made.chi = made.response ? make_pipeline(made.device, library, "chi_step", -1, false, error) : nullptr;
    made.outer = made.chi ? make_pipeline(made.device, library, "propagator_outer", -1, false, error) : nullptr;
    made.line_factors = made.outer ? make_pipeline(made.device, library, "line_factors", -1, false, error) : nullptr;
    made.add = made.line_factors ? make_pipeline(made.device, library, "increment_add", -1, false, error) : nullptr;
    if (made.add == nullptr) {
        return false;
    } else {
        made.prop_threads = threads_2d(made.prop);
        made.outer_threads = threads_2d(made.outer);
        made.line_factors_threads = threads_1d(made.line_factors);
        made.add_threads = threads_1d(made.add);
        made.grid_threads = threads_1d(made.grid);
        made.intensity_threads = threads_2d(made.intensity);
        made.response_threads = threads_2d(made.response);
        made.chi_group = CHI_GROUP;
        while (made.chi_group > made.chi->maxTotalThreadsPerThreadgroup()) {
            made.chi_group /= 2;
        }
        return true;
    }
}

// SHADER_MACROS as MTLCompileOptions.preprocessorMacros takes them (Metal.framework MTLLibrary.h).
static NS::Dictionary* shader_macros() {
    const NS::Object* values[std::size(SHADER_MACROS)];
    const NS::Object* names[std::size(SHADER_MACROS)];
    for (size_t i = 0; i < std::size(SHADER_MACROS); ++i) {
        values[i] = NS::Number::number(SHADER_MACROS[i].value);
        names[i] = NS::String::string(SHADER_MACROS[i].name, NS::UTF8StringEncoding);
    }
    return NS::Dictionary::dictionary(values, names, std::size(SHADER_MACROS));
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
        options->setPreprocessorMacros(shader_macros());
        made.library = made.device->newLibrary(source, options, &ns_error);
        options->release();
        if (made.library == nullptr) {
            error = "kernels.metal: " + describe(ns_error);
            return false;
        } else {
            return build_pipelines(made, made.library, error);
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
    }
    return buffer;
}

// One member's points, ny * nx * nz.
static uint32_t member_points(const nlse_metal_step* s) { return s->ny * s->nx * s->nz; }

// One member's grid of complex64: the size of the propagator grid and the potential.
static size_t plane_bytes(const nlse_metal_step* s) { return (size_t)member_points(s) * COMPLEX64_BYTES; }

// The grid's transform over buffer: the field's, or with performR2C the smoothing's.
static VkFFTConfiguration transform_config(nlse_metal_step* s, MTL::Buffer** buffer, pfUINT* bytes) {
    VkFFTConfiguration config = {};
    // The contiguous axis first; an axis of 1 is dropped, so a line is a 1D transform.
    const uint32_t axes[3] = {s->nz, s->nx, s->ny};
    for (uint32_t n : axes) {
        if (n > 1) {
            config.size[config.FFTdim++] = (pfUINT)n;
        }
    }
    config.numberBatches = (pfUINT)s->batch;  // members, one after another
    config.device = s->shared->device;
    config.queue = s->queue;
    config.buffer = buffer;
    config.bufferSize = bytes;
    config.normalize = 0;  // the propagator and the response carry 1/N
    config.coalescedMemory = (pfUINT)s->coalesced_bytes;  // 0 keeps VkFFT's
    return config;
}

// A VkFFT application of config, or nullptr with s->error set.
static VkFFTApplication* make_transform(nlse_metal_step* s, const VkFFTConfiguration& config, const char* what) {
    VkFFTApplication* app = new VkFFTApplication();
    *app = {};
    VkFFTResult result = initializeVkFFT(app, config);
    if (result != VKFFT_SUCCESS) {
        s->error = std::string(what) + "initializeVkFFT failed with VkFFTResult " + std::to_string((int)result);
        delete app;
        return nullptr;
    } else {
        return app;
    }
}

// The field's transform out of place: forward from s->field to s->increment, inverse in
// place on s->increment (vkFFT_Structs.h, isInputFormatted), so that A outlives its step.
// The inverse's input is set at its launch (encode_linear); a convolution's is the field.
static VkFFTConfiguration increment_config(nlse_metal_step* s) {
    VkFFTConfiguration config = transform_config(s, &s->increment, &s->field_bytes);
    config.isInputFormatted = 1;
    config.inputBuffer = &s->field;
    config.inputBufferSize = &s->field_bytes;
    return config;
}

// VkFFT reads s->field when a transform is encoded, never at plan time.
static bool build_transform(nlse_metal_step* s) {
    s->vkfft = make_transform(s, increment_config(s), "");
    return s->vkfft != nullptr;
}

// Whether n points are a length the fused passes transform.
static bool axis_length(int n) {
    return n >= (int)AXIS_MIN_POINTS && n <= (int)AXIS_MAX_POINTS && std::has_single_bit((uint32_t)n);
}

extern "C" int nlse_metal_most_fused_columns(int ny, int nx, int nz) {
    return nz == 1 && axis_length(ny) && axis_length(nx) ? std::min(nx, (int)AXIS_MAX_GROUP_POINTS / ny) : 0;
}

static bool build(nlse_metal_step* s, int coalesced_bytes) {
    s->shared = acquire_shared(s->error);
    if (s->shared == nullptr) {
        return false;  // s->error says why
    } else {
        s->queue = s->shared->device->newCommandQueue();
        s->field_bytes = (pfUINT)s->batch * plane_bytes(s);
        s->members = s->queue ? new_zeroed(s, (size_t)s->batch * MEMBER_VALUES * sizeof(float)) : nullptr;
        s->increment = s->members ? new_zeroed(s, s->field_bytes) : nullptr;
        if (s->queue == nullptr) {
            s->error = "the Metal device made no command queue";
            return false;
        } else if (s->members == nullptr) {
            s->error = "buffer allocation failed for the members' parameters";
            return false;
        } else if (s->increment == nullptr) {
            s->error = "buffer allocation failed for the increment";
            return false;
        } else if (s->hankel) {
            s->spectrum = new_zeroed(s, s->field_bytes);
            if (s->spectrum == nullptr) {
                s->error = "buffer allocation failed for the Hankel spectrum";
                return false;
            } else {
                return true;
            }
        } else {
            s->coalesced_bytes = coalesced_bytes;
            return build_transform(s);
        }
    }
}

static bool valid_request(int batch, int ny, int nx, int nz, int coalesced_bytes, int fused_columns,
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
    } else if (fused_columns != 0 && nlse_metal_most_fused_columns(ny, nx, nz) == 0) {
        error = "a fused step takes a plane of powers of two from " + std::to_string(AXIS_MIN_POINTS) + " to " +
                std::to_string(AXIS_MAX_POINTS) + ", got " + std::to_string(ny) + " x " + std::to_string(nx) + " x " +
                std::to_string(nz);
        return false;
    } else if (fused_columns != 0 && !(fused_columns > 0 && std::has_single_bit((uint32_t)fused_columns) &&
                                       fused_columns <= nlse_metal_most_fused_columns(ny, nx, nz))) {
        error = "fused_columns must be 0 or a power of two up to nx and " + std::to_string(AXIS_MAX_GROUP_POINTS) +
                " / ny, got " + std::to_string(fused_columns);
        return false;
    } else {
        return true;
    }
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

extern "C" void nlse_metal_fail_next_passes(int count) {
    passes_to_fail = count > 0 ? count : 0;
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

static int create(int batch, int ny, int nx, int nz, int coalesced_bytes, int fused_columns, bool hankel,
                  nlse_metal_step** out, char* err, int errlen) {
    nlse_metal_step* s = nullptr;
    try {
        std::string error;
        if (!valid_request(batch, ny, nx, nz, coalesced_bytes, fused_columns, out, error)) {
            copy_error(error.c_str(), err, errlen);
            return 1;
        } else {
            *out = nullptr;
            s = new nlse_metal_step();
            s->batch = (uint32_t)batch;
            s->ny = (uint32_t)ny;
            s->nx = (uint32_t)nx;
            s->nz = (uint32_t)nz;
            s->hankel = hankel;
            s->fused_columns = (uint32_t)fused_columns;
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

extern "C" int nlse_metal_create(int batch, int ny, int nx, int nz, int coalesced_bytes, int fused_columns,
                                 nlse_metal_step** out, char* err, int errlen) {
    return create(batch, ny, nx, nz, coalesced_bytes, fused_columns, false, out, err, errlen);
}

extern "C" int nlse_metal_create_hankel(int batch, int nodes, nlse_metal_step** out, char* err, int errlen) {
    return create(batch, 1, nodes, 1, 0, 0, true, out, err, errlen);
}

// Frees what the context holds, nothing encoded on it in flight (the caller
// waits: nlse_metal_destroy); the shared device and pipelines stay.
static void release(nlse_metal_step* s) {
    Pool pool;
    for (VkFFTApplication* app : {s->vkfft, s->smoothing, s->convolution}) {
        if (app != nullptr) {
            deleteVkFFT(app);
            delete app;
        }
    }
    s->smoothed->release();
    s->half_spectrum->release();
    s->spectrum->release();
    s->response->release();
    s->members->release();  // a message to nil where allocation failed: a no-op
    s->increment->release();
    s->coupling->release();
    for (MTL::Buffer* b : s->rk4) {
        b->release();
    }
    for (int j = 0; j < NLSE_METAL_MAX_LINEAR; ++j) {
        s->rows[j]->release();
        s->columns[j]->release();
        s->grid[j]->release();
        s->grid2[j]->release();
        s->offsets[j]->release();
        s->lines[j]->release();
        s->kernel[j]->release();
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
    return s ? lazy(s, s->rows, j, (size_t)PAIR * s->ny * COMPLEX64_BYTES, "rows") : nullptr;
}

extern "C" void* nlse_metal_columns(nlse_metal_step* s, int j) {
    return s ? lazy(s, s->columns, j, (size_t)PAIR * s->nx * s->nz * COMPLEX64_BYTES, "columns") : nullptr;
}

extern "C" void* nlse_metal_offsets(nlse_metal_step* s, int j) {
    return s ? lazy(s, s->offsets, j, (size_t)PAIR * s->nx * s->nz * COMPLEX64_BYTES, "offsets") : nullptr;
}

extern "C" void* nlse_metal_grid(nlse_metal_step* s, int j) {
    return s ? lazy(s, s->grid, j, plane_bytes(s), "grid") : nullptr;
}

extern "C" void* nlse_metal_grid2(nlse_metal_step* s, int j) {
    return s ? lazy(s, s->grid2, j, plane_bytes(s), "grid2") : nullptr;
}

extern "C" void* nlse_metal_members(nlse_metal_step* s) { return s ? s->members->contents() : nullptr; }

extern "C" void* nlse_metal_coupling(nlse_metal_step* s) {
    return s ? lazy(s, &s->coupling, 0, (size_t)s->batch * COUPLING_VALUES * sizeof(float), "coupling") : nullptr;
}

// The axis transform_config puts first, the contiguous one: nz, else nx, else ny.
static uint32_t inner_points(const nlse_metal_step* s) { return s->nz > 1 ? s->nz : (s->nx > 1 ? s->nx : s->ny); }

// One member's lines along the inner axis.
static uint32_t inner_rows(const nlse_metal_step* s) { return member_points(s) / inner_points(s); }

// The response's layout, inner_rows x response_cols float32, is defined here
// alone; nlse_metal_response_shape reports it. A line's or a plane's is its half
// spectrum along the inner axis, inner / 2 + 1 a line. A volume's is its (y, x)
// spectrum, one value a t line: it is constant along t, which is not smoothed.
// A radial line's is its whole Hankel spectrum: the transform is real, of N values.
static uint32_t response_cols(const nlse_metal_step* s) {
    return s->hankel ? s->nx : s->nz > 1 ? 1 : inner_points(s) / SPECTRUM_HALVES + 1;
}

// The points the smoothing transforms, whose 1/N the response carries: a
// volume's (y, x) plane, else the whole grid; 1 on a radial line, whose transform has no 1/N.
static uint32_t smoothed_points(const nlse_metal_step* s) {
    return s->hankel ? 1 : s->nz > 1 ? inner_rows(s) : member_points(s);
}

extern "C" int nlse_metal_response_shape(nlse_metal_step* s, long long shape[3]) {
    if (s == nullptr) {
        return 1;
    } else if (shape == nullptr) {
        s->error = "response shape: shape is null";
        return 1;
    } else if (s->nz > 1 && s->nz % FLOATS_PER_COMPLEX != 0) {  // t pairs are read as one complex
        s->error = "a volume's non-local response needs an even nz, got " + std::to_string(s->nz);
        return 1;
    } else {
        shape[0] = inner_rows(s);
        shape[1] = response_cols(s);
        shape[2] = smoothed_points(s);
        return 0;
    }
}

extern "C" void* nlse_metal_response(nlse_metal_step* s) {
    long long shape[3];
    if (nlse_metal_response_shape(s, shape) != 0) {
        return nullptr;
    } else {
        return lazy(s, &s->response, 0, (size_t)(shape[0] * shape[1]) * FLOAT32_BYTES, "response");
    }
}

extern "C" long long nlse_metal_context_bytes(const nlse_metal_step* s) {
    if (s == nullptr) {
        return -1;
    } else {
        long long bytes = (long long)s->members->length() + (long long)s->increment->length();
        for (int j = 0; j < NLSE_METAL_MAX_LINEAR; ++j) {
            for (const MTL::Buffer* b :
                 {s->rows[j], s->columns[j], s->offsets[j], s->lines[j], s->grid[j], s->grid2[j], s->kernel[j]}) {
                bytes += b ? (long long)b->length() : 0;
            }
        }
        for (int j = 0; j < RK4_BUFFERS; ++j) {
            bytes += s->rk4[j] ? (long long)s->rk4[j]->length() : 0;
        }
        for (const MTL::Buffer* b : {s->coupling, s->response, s->smoothed, s->half_spectrum, s->spectrum}) {
            bytes += b ? (long long)b->length() : 0;
        }
        for (const VkFFTApplication* app : {s->vkfft, s->smoothing, s->convolution}) {
            const bool scratch = app != nullptr && app->configuration.allocateTempBuffer;
            bytes += scratch ? (long long)app->configuration.tempBufferSize[0] : 0;  // VkFFT's scratch
        }
        return bytes;
    }
}

// Floats a row of the smoothed buffer holds: VkFFT's in-place R2C pads a line
// to inner / 2 + 1 complex values; a volume's t line is nz floats, nz / 2 complex;
// a radial line's nx, its Hankel products out of place.
static uint32_t padded_row(const nlse_metal_step* s) {
    return s->hankel ? s->nx : s->nz > 1 ? s->nz : FLOATS_PER_COMPLEX * response_cols(s);
}

// Members a run's maps hold one grid each of, past a shared one: its pairs where coupled.
static uint32_t map_members(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    return p.coupled == 1 ? s->batch / PAIR : s->batch;
}

// Bytes one grid of map kind holds in a run of p; 0 for a kind the run does not read.
static size_t map_grid_bytes(const nlse_metal_step* s, const nlse_metal_run_params& p, int kind) {
    const size_t value = p.potential == NLSE_METAL_POTENTIAL_REAL ? FLOAT32_BYTES : COMPLEX64_BYTES;
    const bool potential = p.potential != NLSE_METAL_POTENTIAL_NONE;
    switch (kind) {
        case NLSE_METAL_MAP_POTENTIAL:
            return potential ? value * member_points(s) : 0;
        case NLSE_METAL_MAP_POTENTIAL2:
            return potential && p.coupled == 1 ? value * member_points(s) : 0;
        case NLSE_METAL_MAP_DRIVE:
            return p.drive == 1 ? NLSE_METAL_DRIVE_TERMS * COMPLEX64_BYTES * member_points(s) : 0;
        case NLSE_METAL_MAP_ALPHA:
        case NLSE_METAL_MAP_G:
        case NLSE_METAL_MAP_INV_ISAT:
            return p.chi == 1 ? 0 : FLOAT32_BYTES * member_points(s);
        case NLSE_METAL_MAP_ALPHA2:
        case NLSE_METAL_MAP_G2:
        case NLSE_METAL_MAP_INV_ISAT2:
        case NLSE_METAL_MAP_G12:
        case NLSE_METAL_MAP_G21:
            return p.coupled == 1 ? FLOAT32_BYTES * member_points(s) : 0;
        default:
            throw std::logic_error("map kind " + std::to_string(kind) + " out of range");
    }
}

// The values a member's (pair's) grid of map kind starts past the last's: 0 where one is shared.
static uint32_t map_stride(const nlse_metal_step* s, const nlse_metal_run_params& p, int kind, uint32_t values) {
    return (size_t)p.map_bytes[kind] > map_grid_bytes(s, p, kind) ? values : 0;
}

static MTL::Buffer* map_buffer(const nlse_metal_run_params& p, int kind) {
    return static_cast<MTL::Buffer*>(p.maps[kind]);
}

// Whether p binds a grid medium: any of its maps, NLSE_METAL_MAP_ALPHA on.
static bool medium_bound(const nlse_metal_run_params& p) {
    bool bound = false;
    for (int kind = NLSE_METAL_MAP_ALPHA; kind < NLSE_METAL_MAP_KINDS; ++kind) {
        bound = bound || p.maps[kind] != nullptr;
    }
    return bound;
}

// Why the maps p binds do not fit its run, or "" where they do: each kind it reads bound
// (a medium's terms may each be left to the members row), of 1 grid or one a member, and no
// other kind bound.
static std::string map_refusal(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    for (int kind = 0; kind < NLSE_METAL_MAP_KINDS; ++kind) {
        const size_t grid = map_grid_bytes(s, p, kind);
        const size_t bytes = p.map_bytes[kind] < 0 ? 0 : (size_t)p.map_bytes[kind];
        const std::string name = MAP_NAMES[kind];
        const bool optional = kind >= NLSE_METAL_MAP_ALPHA;
        if (grid == 0 && p.maps[kind] != nullptr) {
            return "the " + name + " map is bound, but the run reads none";
        } else if (grid != 0 && p.maps[kind] == nullptr && !optional) {
            return "the run reads a " + name + " map, which is not bound";
        } else if (p.maps[kind] != nullptr && bytes != grid && bytes != grid * map_members(s, p)) {
            return "the " + name + " map holds " + std::to_string(p.map_bytes[kind]) + " bytes: not 1 or " +
                   std::to_string(map_members(s, p)) + " grids of " + std::to_string(grid);
        }
    }
    return std::string();
}

// What nl_step and rk4_stage, and their coupled twins, read alike: the field, the increment,
// the members, a coupled run's coupling, the smoothing of a non-local run and the potential.
static void bind_interaction(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc,
                             const nlse_metal_run_params& p) {
    enc->setBuffer(s->field, 0, 0);
    enc->setBuffer(s->increment, 0, INCREMENT_SLOT);
    enc->setBuffer(s->members, 0, 4);
    if (p.coupled == 1) {
        enc->setBuffer(s->coupling, 0, COUPLING_SLOT);
    }
    if (p.nonlocal_response == 1) {
        enc->setBuffer(s->smoothed, 0, 5);
    }
    const bool real = p.potential == NLSE_METAL_POTENTIAL_REAL;
    if (p.potential != NLSE_METAL_POTENTIAL_NONE) {
        enc->setBuffer(map_buffer(p, NLSE_METAL_MAP_POTENTIAL), 0, real ? 1 : 3);
    }
    if (p.potential != NLSE_METAL_POTENTIAL_NONE && p.coupled == 1) {
        enc->setBuffer(map_buffer(p, NLSE_METAL_MAP_POTENTIAL2), 0, real ? REAL_V2_SLOT : COMPLEX_V2_SLOT);
    }
    if (medium_bound(p)) {
        MediumParams medium{0, {}};
        for (int t = 0; t < MEDIUM_TERMS; ++t) {
            MTL::Buffer* map = map_buffer(p, NLSE_METAL_MAP_ALPHA + t);
            medium.bound |= (map != nullptr ? 1u : 0u) << t;
            medium.stride[t] = map_stride(s, p, NLSE_METAL_MAP_ALPHA + t, member_points(s));
            // a term left to the members row binds the members, which the kernel never reads then
            enc->setBuffer(map != nullptr ? map : s->members, 0, MEDIUM_FIRST_SLOT + t);
        }
        enc->setBytes(&medium, sizeof medium, MEDIUM_SLOT);
    }
}

// The pipeline and group of a run's interaction kernel: plain's, or its GRID_MEDIUM twin where
// p binds a medium (ensure_medium set it).
static Interaction interaction(const nlse_metal_step* s, const nlse_metal_run_params& p,
                               MTL::ComputePipelineState* plain, MTL::Size threads) {
    return medium_bound(p) ? s->medium : Interaction{plain, threads};
}

// One coupled pass: every pair, its pending lengths each doing parts (COUPLED_*), A += the
// increment first where add.
static void encode_coupled_pass(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc,
                                const nlse_metal_run_params& p, const Pending& pending, uint32_t parts,
                                bool add) {
    const int nonlocal = p.nonlocal_response;
    CoupledParams params{{pending.dz[0], pending.dz[1]},
                         pending.count,
                         pending.before,
                         parts,
                         member_points(s),
                         map_stride(s, p, NLSE_METAL_MAP_POTENTIAL, member_points(s)),
                         map_stride(s, p, NLSE_METAL_MAP_POTENTIAL2, member_points(s)),
                         inner_points(s),
                         padded_row(s),
                         pending.drive,
                         map_stride(s, p, NLSE_METAL_MAP_DRIVE, NLSE_METAL_DRIVE_TERMS * member_points(s)),
                         add ? 1u : 0u,
                         {}};
    std::memcpy(params.rate, pending.rate, sizeof params.rate);
    const Interaction kernel =
        interaction(s, p, s->shared->coupled[nonlocal][p.potential], s->shared->coupled_threads[nonlocal][p.potential]);
    enc->setComputePipelineState(kernel.pipe);
    bind_interaction(s, enc, p);
    // a run without a drive binds the members, which the kernel never reads then
    enc->setBuffer(p.drive == 1 ? map_buffer(p, NLSE_METAL_MAP_DRIVE) : s->members, 0, DRIVE_SLOT);
    enc->setBytes(&params, sizeof params, 2);
    enc->dispatchThreads(MTL::Size(params.size, s->batch / PAIR, 1), kernel.threads);
}

// One chi pass: every member's points through its table, the pending lengths in turn, A +=
// the increment first where add.
static void encode_chi_pass(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc,
                            const nlse_metal_run_params& p, const Pending& pending, bool add) {
    const uint32_t size = member_points(s);
    const uint32_t total = s->batch * size;
    const ChiParams params{{pending.dz[0], pending.dz[1]},
                           pending.count,
                           size,
                           map_stride(s, p, NLSE_METAL_MAP_POTENTIAL, total) != 0 ? total : size,
                           total,
                           p.potential,
                           p.chi_points,
                           p.chi_tables > 1 ? 1 : 0,
                           (float)p.chi_offset,
                           (float)p.chi_step,
                           add ? 1u : 0u};
    const NS::UInteger group = s->shared->chi_group;
    enc->setComputePipelineState(s->shared->chi);
    enc->setBuffer(s->field, 0, 0);
    // a run without a potential binds the members, which the kernel never reads then
    enc->setBuffer(p.potential == NLSE_METAL_POTENTIAL_NONE ? s->members : map_buffer(p, NLSE_METAL_MAP_POTENTIAL), 0,
                   1);
    enc->setBytes(&params, sizeof params, 2);
    enc->setBuffer(static_cast<MTL::Buffer*>(p.chi_table), 0, CHI_TABLE_SLOT);
    enc->setBuffer(static_cast<MTL::Buffer*>(p.chi_below), 0, CHI_BELOW_SLOT);
    enc->setBuffer(static_cast<MTL::Buffer*>(p.chi_peak), 0, CHI_PEAK_SLOT);
    enc->setBuffer(s->increment, 0, INCREMENT_SLOT);
    // whole groups: a group's reduction halves its width down to one item
    enc->dispatchThreadgroups(MTL::Size((total + group - 1) / group, 1, 1), MTL::Size(group, 1, 1));
}

// The pending lengths as one pass, A += the increment first where add.
static void encode_nl_pass(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc,
                           const nlse_metal_run_params& p, const Pending& pending, bool add) {
    if (p.coupled == 1) {
        encode_coupled_pass(s, enc, p, pending, COUPLED_INTERACT | COUPLED_ROTATE, add);
        return;
    } else if (p.chi == 1) {
        encode_chi_pass(s, enc, p, pending, add);
        return;
    }
    const uint32_t size = member_points(s);
    const int nonlocal = p.nonlocal_response;
    const NlParams params{{pending.dz[0], pending.dz[1]},
                          pending.count,
                          size,
                          map_stride(s, p, NLSE_METAL_MAP_POTENTIAL, size),
                          inner_points(s),
                          padded_row(s),
                          add ? 1u : 0u};
    const Interaction kernel =
        interaction(s, p, s->shared->nl[nonlocal][p.potential], s->shared->nl_threads[nonlocal][p.potential]);
    enc->setComputePipelineState(kernel.pipe);
    bind_interaction(s, enc, p);
    enc->setBytes(&params, sizeof params, 2);
    enc->dispatchThreads(MTL::Size(params.size, s->batch, 1), kernel.threads);
}

// RK4 stage `stage`, after its linear part: the slope, its sum and the next argument.
static void encode_rk4_stage(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc,
                             const nlse_metal_run_params& p, uint32_t stage) {
    const uint32_t size = member_points(s);
    const int nonlocal = p.nonlocal_response;
    const bool coupled = p.coupled == 1;
    const Rk4Params params{(float)p.rk4_dz,
                           stage,
                           size,
                           map_stride(s, p, NLSE_METAL_MAP_POTENTIAL, size),
                           map_stride(s, p, NLSE_METAL_MAP_POTENTIAL2, size),
                           inner_points(s),
                           padded_row(s)};
    const Interaction kernel =
        coupled ? interaction(s, p, s->shared->rk4_coupled[nonlocal][p.potential],
                              s->shared->rk4_coupled_threads[nonlocal][p.potential])
                : interaction(s, p, s->shared->rk4[nonlocal][p.potential], s->shared->rk4_threads[nonlocal][p.potential]);
    enc->setComputePipelineState(kernel.pipe);
    bind_interaction(s, enc, p);
    for (int b = 0; b < RK4_BUFFERS; ++b) {
        enc->setBuffer(s->rk4[b], 0, RK4_FIRST_SLOT + b);
    }
    enc->setBytes(&params, sizeof params, 2);
    // a thread a pair point where coupled
    enc->dispatchThreads(MTL::Size(size, coupled ? s->batch / PAIR : s->batch, 1), kernel.threads);
}

// state <- field, every member's points.
static void encode_rk4_load(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc) {
    const uint32_t points = s->batch * member_points(s);
    enc->setComputePipelineState(s->shared->load);
    enc->setBuffer(s->field, 0, 0);
    enc->setBuffer(s->rk4[0], 0, RK4_FIRST_SLOT);
    enc->setBytes(&points, sizeof points, 2);
    enc->dispatchThreads(MTL::Size(points, 1, 1), s->shared->load_threads);
}

// Sub-step j's propagator of kind (NLSE_METAL_LINEAR_*): the run's binding, else the context's.
static MTL::Buffer* linear_buffer(const nlse_metal_step* s, const nlse_metal_run_params& p, int kind, int j) {
    MTL::Buffer* const own[NLSE_METAL_LINEAR_KINDS] = {s->rows[j], s->columns[j], s->grid[j], s->grid2[j],
                                                       s->offsets[j]};
    if (p.linear[kind][j] != nullptr) {
        return static_cast<MTL::Buffer*>(p.linear[kind][j]);
    } else {
        return own[kind];
    }
}

// The planes a run's row, column and offset factors hold: one for every member, or a pair's two.
static uint32_t factor_planes(const nlse_metal_run_params& p) { return p.coupled == 1 ? PAIR : 1; }

// Sub-step j's propagator on the spectrum, which the forward transform wrote to the increment.
static void encode_propagator(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc,
                              const nlse_metal_run_params& p, int j) {
    enc->setBuffer(s->increment, 0, 0);
    if (p.propagator == NLSE_METAL_PROPAGATOR_GRID) {
        const GridParams params{(float)p.grid_scale, member_points(s)};
        enc->setComputePipelineState(p.coupled == 1 ? s->shared->grid_pair : s->shared->grid);
        enc->setBuffer(linear_buffer(s, p, NLSE_METAL_LINEAR_GRID, j), 0, 1);
        if (p.coupled == 1) {
            enc->setBuffer(linear_buffer(s, p, NLSE_METAL_LINEAR_GRID2, j), 0, GRID2_SLOT);
        }
        enc->setBytes(&params, sizeof params, 2);
        enc->dispatchThreads(MTL::Size(params.size, s->batch, 1), s->shared->grid_threads);
    } else {
        const uint32_t shape[2] = {s->nx * s->nz, s->ny};  // a column is an (x, z) plane
        enc->setComputePipelineState(s->shared->prop);
        enc->setBuffer(linear_buffer(s, p, NLSE_METAL_LINEAR_ROWS, j), 0, 1);
        enc->setBuffer(linear_buffer(s, p, NLSE_METAL_LINEAR_COLUMNS, j), 0, 2);
        enc->setBytes(shape, sizeof shape, 3);
        enc->setBuffer(linear_buffer(s, p, NLSE_METAL_LINEAR_OFFSETS, j), 0, OFFSETS_SLOT);
        const uint32_t factors = factor_planes(p);
        enc->setBytes(&factors, sizeof factors, FACTORS_SLOT);
        enc->dispatchThreads(MTL::Size(shape[0], s->ny, s->batch), s->shared->prop_threads);
    }
}

// input, where given, replaces the app's input buffer for this launch and the next; offset,
// in bytes, binds its buffers past it (vkfft_metal_launch_offset.patch): a member's plane.
static int append_transform(nlse_metal_step* s, VkFFTApplication* app, MTL::ComputeCommandEncoder* enc,
                            int direction, MTL::Buffer** kernel = nullptr, MTL::Buffer** input = nullptr,
                            pfUINT offset = 0) {
    VkFFTLaunchParams launch = {};
    launch.bufferOffset = offset;
    launch.commandBuffer = s->command_buffer;  // the bound one: a profiled pass swaps it
    launch.commandEncoder = enc;
    launch.kernel = kernel;  // a convolution's sub-step's; nullptr for a transform
    launch.inputBuffer = input;
    VkFFTResult result = VkFFTAppend(app, direction, &launch);
    if (result != VKFFT_SUCCESS) {
        s->error = "VkFFTAppend failed with VkFFTResult " + std::to_string((int)result);
        return 1;
    } else {
        return 0;
    }
}

// The tile class serving products of columns real columns over nodes.
static int hankel_class(uint32_t columns, uint32_t nodes) {
    if (columns <= HANKEL_NARROW_COLUMNS) {
        return 0;
    } else if (columns <= HANKEL_MID_COLUMNS) {
        return nodes <= HANKEL_DIRECT_NODES ? 1 : 2;
    } else {
        return 3;
    }
}

// The pipeline of a product of rows over s's nodes, built on first use: nullptr with s->error set.
static MTL::ComputePipelineState* hankel_pipeline(nlse_metal_step* s, int c, bool real, bool forward) {
    std::lock_guard<std::mutex> guard(hankel_mutex);
    const bool aligned = s->nx % HANKEL_CLASSES[c].align == 0;
    MTL::ComputePipelineState*& pipe = hankel_pipes[c][real][forward][aligned];
    if (pipe == nullptr) {
        pipe = make_hankel_pipeline(s->shared->device, s->shared->library, c, real, forward, aligned, s->error);
    }
    return pipe;
}

// out <- T in, row by row: forward, in scaled by s on its load and the product by multiplier (times
// factor, complex rows); back, the product divided by s. rows of complex64, or of floats where real.
static int encode_hankel_product(nlse_metal_step* s, MTL::ComputeCommandEncoder* enc,
                                 const nlse_metal_run_params& p, MTL::Buffer* in, MTL::Buffer* out,
                                 MTL::Buffer* multiplier, bool real, bool forward, float factor) {
    const uint32_t rows = real ? s->batch * inner_rows(s) : s->batch;
    const uint32_t stride = real ? padded_row(s) : FLOATS_PER_COMPLEX * s->nx;
    const int c = hankel_class(real ? rows : FLOATS_PER_COMPLEX * rows, s->nx);
    MTL::ComputePipelineState* pipe = hankel_pipeline(s, c, real, forward);
    if (pipe == nullptr) {
        return 1;  // s->error says why
    } else {
        const HankelParams params{s->nx, rows, stride, stride, factor};
        const uint32_t columns = real ? rows : FLOATS_PER_COMPLEX * rows;
        const HankelClass& tile = HANKEL_CLASSES[c];
        enc->setComputePipelineState(pipe);
        enc->setBuffer(in, 0, 0);
        enc->setBuffer(static_cast<MTL::Buffer*>(p.hankel_matrix), 0, 1);
        enc->setBuffer(static_cast<MTL::Buffer*>(p.hankel_scale), 0, 2);
        enc->setBuffer(multiplier, 0, 3);  // read by a forward product alone
        enc->setBuffer(out, 0, 4);
        enc->setBytes(&params, sizeof params, 5);
        enc->dispatchThreadgroups(MTL::Size((s->nx + tile.nodes - 1) / tile.nodes,
                                            (columns + tile.columns - 1) / tile.columns, 1),
                                  MTL::Size(tile.threads, 1, 1));
        return 0;
    }
}

// smoothed <- |field|^2 convolved with the response: the intensity, its
// transform, the response multiply and the inverse; field += the increment first where add.
static int encode_smoothing(nlse_metal_step* s, MTL::ComputeCommandEncoder* enc, const nlse_metal_run_params& p,
                            bool add) {
    const SmoothParams params{inner_points(s), padded_row(s), inner_rows(s), response_cols(s), add ? 1u : 0u};
    const NS::UInteger rows = (NS::UInteger)s->batch * params.rows;
    enc->setComputePipelineState(s->shared->intensity);
    enc->setBuffer(s->field, 0, 0);
    enc->setBuffer(s->increment, 0, INCREMENT_SLOT);
    enc->setBuffer(s->smoothed, 0, 1);
    enc->setBytes(&params, sizeof params, 2);
    enc->dispatchThreads(MTL::Size(params.inner, rows, 1), s->shared->intensity_threads);
    if (s->hankel) {  // the response multiplies the Hankel spectrum, real, with no 1/N
        int status = encode_hankel_product(s, enc, p, s->smoothed, s->spectrum, s->response, true, true, 1.0f);
        status |= encode_hankel_product(s, enc, p, s->spectrum, s->smoothed, nullptr, true, false, 1.0f);
        return status;
    }
    int status = append_transform(s, s->smoothing, enc, VKFFT_FORWARD);
    enc->setComputePipelineState(s->shared->response);
    enc->setBuffer(s->smoothed, 0, 0);
    enc->setBuffer(s->response, 0, 1);
    enc->setBytes(&params, sizeof params, 2);
    enc->dispatchThreads(MTL::Size(params.padded / FLOATS_PER_COMPLEX, rows, 1), s->shared->response_threads);
    status |= append_transform(s, s->smoothing, enc, VKFFT_INVERSE);
    return status;
}

// The pending lengths: one pass, or for a non-local run one smoothing and one
// pass each, since every application changes the intensity the next reads (a
// coupled one rotating first: its rotation, the smoothing, its interaction). The
// first pass adds the owed increment to A. A drive follows an after[] application
// (take_drive), never a rotating-first one, so the rotation pass never adds it.
static int encode_nonlinear(nlse_metal_step* s, MTL::ComputeCommandEncoder* enc, const nlse_metal_run_params& p,
                            const Pending& pending) {
    if (p.nonlocal_response == 0) {
        encode_nl_pass(s, enc, p, pending, pending.owed);
        return 0;
    } else {
        int status = 0;
        for (uint32_t k = 0; k < pending.count; ++k) {
            const bool add = pending.owed && k == 0;
            Pending one;
            one.add(pending.dz[k], ((pending.before >> k) & 1u) != 0u);
            one.drive = (pending.drive >> k) & 1u;
            std::memcpy(one.rate, pending.rate, sizeof one.rate);
            if (p.coupled == 1 && one.before != 0) {  // the interaction reads the rotated field
                encode_coupled_pass(s, enc, p, one, COUPLED_ROTATE, add);
                status |= encode_smoothing(s, enc, p, false);
                encode_coupled_pass(s, enc, p, one, COUPLED_INTERACT, false);
            } else {
                status |= encode_smoothing(s, enc, p, add);
                encode_nl_pass(s, enc, p, one, false);
            }
        }
        return status;
    }
}

// field += increment, every member's points: an increment no nonlinear pass adds.
static void encode_add(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc) {
    const uint32_t points = s->batch * member_points(s);
    enc->setComputePipelineState(s->shared->add);
    enc->setBuffer(s->field, 0, 0);
    enc->setBytes(&points, sizeof points, 2);
    enc->setBuffer(s->increment, 0, INCREMENT_SLOT);
    enc->dispatchThreads(MTL::Size(points, 1, 1), s->shared->add_threads);
}

// The pending lengths and the owed increment, as encode_nonlinear's passes or encode_add's;
// pending is emptied.
static int encode_pending(nlse_metal_step* s, MTL::ComputeCommandEncoder* enc, const nlse_metal_run_params& p,
                          Pending& pending) {
    int status = 0;
    if (pending.count > 0) {
        status = encode_nonlinear(s, enc, p, pending);
    } else if (pending.owed) {
        encode_add(s, enc);
    }
    pending = Pending();
    return status;
}

// The bound command buffer's next serial encoder, which waits for the bound
// fence: nullptr with s->error set where Metal makes none. Call in a Pool.
static MTL::ComputeCommandEncoder* open_pass(nlse_metal_step* s) {
    MTL::ComputeCommandEncoder* enc = s->command_buffer->computeCommandEncoder();
    if (enc == nullptr) {
        s->error = "the command buffer made no compute encoder";
        return nullptr;
    } else {
        enc->waitForFence(s->fence);  // the caller's passes, or our previous one
        return enc;
    }
}

// Signals the bound fence and ends the encoder; the caller commits its buffer.
static void close_pass(nlse_metal_step* s, MTL::ComputeCommandEncoder* enc) {
    enc->updateFence(s->fence);
    enc->endEncoding();
}

// Whether the pass this thread commits now is one nlse_metal_fail_next_passes marked,
// counted down if so.
static bool take_injected() {
    const bool injected = passes_to_fail > 0;
    passes_to_fail -= injected ? 1 : 0;
    return injected;
}

// Why cb, of status Error, failed, in Metal's words (injected: a test marked it).
static std::string buffer_failure(MTL::CommandBuffer* cb, bool injected) {
    NS::Error* error = cb->error();
    return std::string("a profiled pass's command buffer failed: ") +
           (error != nullptr ? error->localizedDescription()->utf8String()
            : injected       ? INJECTED_FAILURE
                             : NO_METAL_ERROR);
}

// Commits the bound command buffer, waits and keeps its GPU time as kind;
// binds a new one. A failed one raises BufferFailed, still bound: nlse_metal_profile
// releases it. One a test marked reads as failed once it completed.
static void record_pass(nlse_metal_step* s, int kind) {
    Profile* f = s->profile;
    MTL::CommandBuffer* cb = s->command_buffer;
    const bool injected = take_injected();
    cb->commit();
    cb->waitUntilCompleted();
    const MTL::CommandBufferStatus status = cb->status();
    if (status == MTL::CommandBufferStatusError || (injected && status == MTL::CommandBufferStatusCompleted)) {
        throw BufferFailed(buffer_failure(cb, injected));
    } else if (f->count < f->capacity) {
        f->seconds[f->count] = cb->GPUEndTime() - cb->GPUStartTime();
        f->kinds[f->count] = kind;
        f->count++;
    } else {
        f->count++;  // past the caller's capacity: counted, not kept
    }
    cb->release();
    s->command_buffer = f->queue->commandBuffer()->retain();
}

// Ends a pass of kind (-1: none was encoded) where the run is profiled: enc closes, its
// command buffer runs alone, enc is the next one's. Elsewhere passes share one encoder.
static void pass_end(nlse_metal_step* s, MTL::ComputeCommandEncoder*& enc, int kind) {
    if (s->profile == nullptr || kind < 0) {
        return;
    } else {
        close_pass(s, enc);
        record_pass(s, kind);
        enc = open_pass(s);
        if (enc == nullptr) {
            throw std::runtime_error(s->error);
        }
    }
}

// The kind of pass the pending lengths make, -1 for none.
static int pending_kind(const Pending& pending) {
    return pending.count > 0 ? NLSE_METAL_PASS_NONLINEAR : pending.owed ? NLSE_METAL_PASS_ADD : -1;
}

// Whether p's split steps may run each linear sub-step as VkFFT convolutions, one a plane: a
// lone plane or uncoupled planes of MEMBER_CONVOLUTION_BYTES, on the separable propagator its
// serial names, where VkFFT keeps every axis one upload.
static bool convolves(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    const bool planes = s->batch == 1 || (p.coupled == 0 && plane_bytes(s) >= MEMBER_CONVOLUTION_BYTES);
    return planes && s->nz == 1 && s->ny > 1 && s->nx > 1 && !s->convolution_unfit &&
           p.method == NLSE_METAL_METHOD_SPLIT && p.propagator == NLSE_METAL_PROPAGATOR_SEPARABLE && p.serial != 0;
}

// Whether kernel[] hold p's propagators: its serial's, as ready_convolution filled them.
static bool kernels_hold(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    return s->convolution != nullptr && convolves(s, p) && p.serial == s->filled_serial &&
           p.n_linear == s->filled_linear;
}

// Whether p's steps repay a fill of kernel[]: a run of more than one step, or one repeating
// the last run's serial, as a callback's runs on one propagator do. A lone step of a new
// serial, as a run alternating propagators takes, keeps the separable step and fills nothing.
static bool refills(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    return p.serial != s->filled_serial && (p.n_steps > 1 || p.serial == s->previous_serial);
}

// Whether p's split steps run each linear sub-step as the two fused passes, in place on the field.
static bool fuses(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    return s->fused_columns > 0 && p.method == NLSE_METAL_METHOD_SPLIT &&
           p.propagator == NLSE_METAL_PROPAGATOR_SEPARABLE;
}

// Whether p's line passes take the nonlinear lengths that follow them: Kerr's, on the intensity of
// each point, and not a chi table's, a non-local response's or a pair's, which keep their own passes.
static bool lines_interact(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    return fuses(s, p) && p.coupled == 0 && p.chi == 0 && p.nonlocal_response == 0;
}

// Whether p's steps run as the non-local passes, on |A|^2 transformed along one axis.
static bool smooths_in_passes(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    return p.n_steps > 0 && fuses(s, p) && p.coupled == 0 && p.nonlocal_response == 1;
}

static MTL::Buffer* axis_table(uint32_t points) {
    std::lock_guard<std::mutex> guard(axis_mutex);
    return axis_twiddles.at(points);  // ensure_fused or ensure_rk4_passes made it
}

// Dispatches the encoder's pass of one axis on groups of lines, or of fused_columns columns, of every member.
static void dispatch_axis(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc, bool on_columns,
                          uint32_t groups) {
    const uint32_t points = on_columns ? s->ny : s->nx;
    const uint32_t width = on_columns ? s->fused_columns : 1;
    enc->setBuffer(axis_table(points), 0, AXIS_TWIDDLE_SLOT);
    enc->setThreadgroupMemoryLength(std::min(points * width, AXIS_MAX_POINTS) * COMPLEX64_BYTES, 0);
    enc->dispatchThreadgroups(MTL::Size(groups, s->batch, 1), MTL::Size(axis_threads(points, width), 1, 1));
}

// The groups of a pass that transforms every column, or every line, of a field.
static uint32_t field_groups(const nlse_metal_step* s, bool on_columns) {
    return on_columns ? s->nx / s->fused_columns : s->ny;
}

// The profile's kind of a pass of one axis.
static int axis_pass_kind(bool on_columns) { return on_columns ? NLSE_METAL_PASS_COLUMNS : NLSE_METAL_PASS_LINES; }

// Whether the RK4 pass that ends stage transforms columns: stages 1 and 3 end on them, 0, 2, 4 and
// RK4_LAST on lines.
static bool rk4_on_columns(uint32_t stage) { return stage == 1 || stage == 3; }

// The RK4 pass that ends stage and opens the next, every member's.
static void encode_rk4_pass(nlse_metal_step* s, MTL::ComputeCommandEncoder*& enc, const nlse_metal_run_params& p,
                            uint32_t stage) {
    const bool on_columns = rk4_on_columns(stage);
    const int factors = on_columns ? NLSE_METAL_LINEAR_ROWS : NLSE_METAL_LINEAR_COLUMNS;
    const uint32_t size = member_points(s);
    const AxisParams params{s->ny, s->nx, 1u, 1.0f};  // the factors carry 1 / points
    const NlParams step{{(float)p.rk4_dz, 0.0f},
                        1u,
                        size,
                        map_stride(s, p, NLSE_METAL_MAP_POTENTIAL, size),
                        inner_points(s),
                        padded_row(s),
                        0u};
    enc->setComputePipelineState(s->rk4_pass[stage]);
    bind_interaction(s, enc, p);
    enc->setBytes(&step, sizeof step, 2);
    for (int b = 0; b < RK4_BUFFERS; ++b) {
        enc->setBuffer(s->rk4[b], 0, RK4_PASS_SLOT + b);
    }
    enc->setBuffer(linear_buffer(s, p, factors, 0), 0, AXIS_FACTOR_SLOT);
    enc->setBytes(&params, sizeof params, AXIS_PARAMS_SLOT);
    dispatch_axis(s, enc, on_columns, field_groups(s, on_columns));
    pass_end(s, enc, axis_pass_kind(on_columns));
}

// Sub-step j's column pass, every member's: A += IFFTy((R - 1) FFTy A).
static void encode_columns(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc, const nlse_metal_run_params& p,
                           int j) {
    const AxisParams params{s->ny, s->nx, factor_planes(p), (float)s->nx};  // the rows carry 1 / (ny nx)
    enc->setComputePipelineState(s->column_pass);
    enc->setBuffer(s->field, 0, 0);
    enc->setBuffer(linear_buffer(s, p, NLSE_METAL_LINEAR_ROWS, j), 0, AXIS_FACTOR_SLOT);
    enc->setBytes(&params, sizeof params, AXIS_PARAMS_SLOT);
    dispatch_axis(s, enc, true, field_groups(s, true));
}

// Sub-step j's line pass, every member's: A += IFFTx((C - 1) FFTx A), then the pending lengths,
// none where p's lines do not interact.
static void encode_lines(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc, const nlse_metal_run_params& p,
                         const Pending& pending, int j) {
    const uint32_t size = member_points(s);
    const AxisParams params{s->ny, s->nx, factor_planes(p), 1.0f};
    const NlParams lengths{{pending.dz[0], pending.dz[1]},
                           pending.count,
                           size,
                           map_stride(s, p, NLSE_METAL_MAP_POTENTIAL, size),
                           inner_points(s),
                           padded_row(s),
                           0u};
    enc->setComputePipelineState(s->line_pass[pending.count]);
    if (lines_interact(s, p)) {
        bind_interaction(s, enc, p);
    } else {
        enc->setBuffer(s->field, 0, 0);
        enc->setBuffer(s->members, 0, 4);
    }
    enc->setBytes(&lengths, sizeof lengths, 2);
    enc->setBuffer(s->lines[j], 0, AXIS_FACTOR_SLOT);
    enc->setBytes(&params, sizeof params, AXIS_PARAMS_SLOT);
    dispatch_axis(s, enc, false, field_groups(s, false));
}

// Every sub-step's line factors, ahead of p's steps.
static void encode_line_factors(nlse_metal_step* s, MTL::ComputeCommandEncoder*& enc, const nlse_metal_run_params& p) {
    const AxisParams params{s->ny, s->nx, factor_planes(p), (float)s->ny};  // the offsets carry 1 / (ny nx)
    enc->setComputePipelineState(s->shared->line_factors);
    enc->setBytes(&params, sizeof params, AXIS_PARAMS_SLOT);
    for (int j = 0; j < p.n_linear; ++j) {
        enc->setBuffer(s->lines[j], 0, 0);
        enc->setBuffer(linear_buffer(s, p, NLSE_METAL_LINEAR_COLUMNS, j), 0, AXIS_FACTOR_SLOT);
        enc->setBuffer(linear_buffer(s, p, NLSE_METAL_LINEAR_OFFSETS, j), 0, AXIS_OFFSETS_SLOT);
        enc->dispatchThreads(MTL::Size((NS::UInteger)params.factors * s->nx, 1, 1), s->shared->line_factors_threads);
    }
    pass_end(s, enc, NLSE_METAL_PASS_REST);
}

// Linear sub-step j on the field, as the fused passes, the pending lengths in the second.
static void encode_fused(nlse_metal_step* s, MTL::ComputeCommandEncoder*& enc, const nlse_metal_run_params& p,
                         const Pending& pending, int j) {
    encode_columns(s, enc, p, j);
    pass_end(s, enc, NLSE_METAL_PASS_COLUMNS);
    encode_lines(s, enc, p, pending, j);
    pass_end(s, enc, NLSE_METAL_PASS_LINES);
}

// Linear sub-step j into the increment: FFT, propagator, inverse FFT, as one convolution where it runs.
static int encode_linear(nlse_metal_step* s, MTL::ComputeCommandEncoder*& enc, const nlse_metal_run_params& p,
                         int j) {
    if (s->hankel) {  // the spectrum times sub-step j's GRID propagator, then back: s^-1 T m T s A
        MTL::Buffer* propagator = linear_buffer(s, p, NLSE_METAL_LINEAR_GRID, j);
        int status = encode_hankel_product(s, enc, p, s->field, s->spectrum, propagator, false, true,
                                           (float)p.grid_scale);
        pass_end(s, enc, NLSE_METAL_PASS_FORWARD);
        status |= encode_hankel_product(s, enc, p, s->spectrum, s->increment, nullptr, false, false, 1.0f);
        pass_end(s, enc, NLSE_METAL_PASS_INVERSE);
        return status;
    } else if (kernels_hold(s, p)) {
        int status = 0;
        for (uint32_t m = 0; m < s->batch && status == 0; ++m) {
            status = append_transform(s, s->convolution, enc, VKFFT_FORWARD, &s->kernel[j],
                                      nullptr, (pfUINT)m * plane_bytes(s));
        }
        pass_end(s, enc, NLSE_METAL_PASS_CONVOLUTION);
        return status;
    } else {
        // An out-of-place inverse reads the input buffer too (vkFFT_UpdateBuffers.h,
        // VkFFTConfigureDescriptors): the increment is its input, the field the forward's.
        int status = append_transform(s, s->vkfft, enc, VKFFT_FORWARD, nullptr, &s->field);
        pass_end(s, enc, NLSE_METAL_PASS_FORWARD);
        encode_propagator(s, enc, p, j);
        pass_end(s, enc, NLSE_METAL_PASS_PROPAGATOR);
        status |= append_transform(s, s->vkfft, enc, VKFFT_INVERSE, nullptr, &s->increment);
        pass_end(s, enc, NLSE_METAL_PASS_INVERSE);
        return status;
    }
}

// Sub-step j's kernel filled from the run's rows, columns and offsets.
static void encode_kernel_fill(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc,
                               const nlse_metal_run_params& p, int j) {
    const uint32_t shape[2] = {s->nx, s->ny};
    enc->setComputePipelineState(s->shared->outer);
    enc->setBuffer(s->kernel[j], 0, 0);
    enc->setBuffer(linear_buffer(s, p, NLSE_METAL_LINEAR_ROWS, j), 0, 1);
    enc->setBuffer(linear_buffer(s, p, NLSE_METAL_LINEAR_COLUMNS, j), 0, 2);
    enc->setBytes(shape, sizeof shape, 3);
    enc->setBuffer(linear_buffer(s, p, NLSE_METAL_LINEAR_OFFSETS, j), 0, OFFSETS_SLOT);
    enc->dispatchThreads(MTL::Size(s->nx, s->ny, 1), s->shared->outer_threads);
}

// Every sub-step's kernel filled from the run's propagators, one serial pass ahead of its steps.
static int fill_kernels(nlse_metal_step* s, const nlse_metal_run_params& p) {
    Pool pool;
    MTL::ComputeCommandEncoder* enc = open_pass(s);
    if (enc == nullptr) {
        return 1;
    } else {
        for (int j = 0; j < p.n_linear; ++j) {
            encode_kernel_fill(s, enc, p, j);
        }
        pass_end(s, enc, NLSE_METAL_PASS_REST);
        close_pass(s, enc);
        return 0;
    }
}

// The drive a step's last after[] pass takes: its row of drive_rates, step-major.
static void take_drive(const nlse_metal_run_params& p, int step, Pending& pending) {
    pending.drive = 1u;  // the pending is one application here
    const float* row = p.drive_rates + (size_t)step * sizeof pending.rate / sizeof(float);
    std::memcpy(pending.rate, row, sizeof pending.rate);
}

// The length that follows sub-step j's after[j] in step i of p: the next before[], or close.
static double next_length(const nlse_metal_run_params& p, int step, int j) {
    if (j + 1 < p.n_linear) {
        return p.before[j + 1];
    } else {
        return step + 1 < p.n_steps ? p.before[0] : p.close;
    }
}

// The lengths sub-step j's line pass takes in step i of p, where p's lines interact.
static Pending line_lengths(const nlse_metal_run_params& p, int step, int j) {
    Pending lengths;
    lengths.add(p.after[j], false);
    lengths.add(next_length(p, step, j), true);
    return lengths;
}

// Whether p's loss scales a member's |A|^2 as a whole, so that N(a) then N(b) is N(a + b) on one smoothing: no
// Im V, and alpha 0 or without saturation. Exact while |2 alpha dz| of the summed length is under
// NLSE_LOSS_SOLVED_LIMIT, as a solver's is (LOSS_PER_STEP_LIMIT).
static bool uniform_decay(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    const float* values = (const float*)s->members->contents();
    const bool saturates = p.maps[NLSE_METAL_MAP_INV_ISAT] != nullptr;
    bool uniform = p.potential != NLSE_METAL_POTENTIAL_COMPLEX && p.maps[NLSE_METAL_MAP_ALPHA] == nullptr;
    for (size_t m = 0; m < s->batch; ++m) {
        const float* row = values + m * MEMBER_VALUES;  // alpha, g, inv_isat
        uniform = uniform && (row[0] == 0.0f || (!saturates && row[2] == 0.0f));
    }
    return uniform;
}

// A pass of the non-local step: its axis, sub-step j of the factors it reads and the length it takes.
struct NonlocalPass {
    AxisKind kind;
    bool on_columns;
    uint32_t part;  // PASS_END_*
    int j;
    float dz;
};

// The passes of an interval, at most one intensity_pass and a smooth_pass and nonlocal_pass a length.
struct Interval {
    NonlocalPass passes[1 + 2 * MAX_APPLICATIONS];
    int count = 0;
    void add(const NonlocalPass& pass) { passes[count++] = pass; }
};

// The last interval of p, one more than its linear sub-steps.
static int last_interval(const nlse_metal_run_params& p) { return p.n_steps * p.n_linear; }

// The lengths of interval k of p, those between linear sub-steps k - 1 and k: in one where merges.
static Pending interval_lengths(const nlse_metal_run_params& p, int k, bool merges) {
    Pending lengths;
    if (k == 0) {
        lengths.add(p.open, true);
        lengths.add(p.before[0], true);
    } else {
        lengths = line_lengths(p, (k - 1) / p.n_linear, (k - 1) % p.n_linear);
    }
    if (merges && lengths.count > 1) {
        const double sum = (double)lengths.dz[0] + (double)lengths.dz[1];
        lengths = Pending();
        lengths.add(sum, true);
    }
    return lengths;
}

// Interval k of p on lines (k even) or columns: it ends sub-step k - 1 on that axis, takes its lengths and
// begins sub-step k, whose other axis interval k + 1 takes: a sub-step's two increments commute.
static Interval interval(const nlse_metal_run_params& p, int k, bool merges) {
    const bool on_columns = k % PLANE_AXES == 1;
    const bool ends = k > 0, begins = k < last_interval(p);
    const int before = ends ? (k - 1) % p.n_linear : 0, after = k % p.n_linear;
    const Pending lengths = interval_lengths(p, k, merges);
    Interval made;
    if (lengths.count > 0) {
        made.add({AxisKind::INTENSITY, on_columns, ends ? PASS_END_LINEAR : PASS_END_NONE, before, 0.0f});
    } else if (ends) {
        made.add({AxisKind::LINEAR, on_columns, PASS_END_NONE, before, 0.0f});
    }
    for (uint32_t n = 0; n < lengths.count; ++n) {
        const uint32_t last = begins ? PASS_END_LINEAR : PASS_END_NONE;
        const uint32_t part = n + 1 < lengths.count ? PASS_END_INTENSITY : last;
        made.add({AxisKind::SMOOTH, !on_columns, PASS_END_NONE, 0, 0.0f});
        made.add({AxisKind::NONLOCAL, on_columns, part, after, lengths.dz[n]});
    }
    if (lengths.count == 0 && begins) {
        made.add({AxisKind::LINEAR, on_columns, PASS_END_NONE, after, 0.0f});
    }
    return made;
}

// The half spectrum of an interval on columns, or on lines: ny / 2 + 1 rows of nx, or ny rows of nx / 2 + 1
// points filled up to a whole group of columns.
static NonlocalParams nonlocal_params(const nlse_metal_step* s, bool on_columns) {
    const uint32_t row = on_columns ? s->nx : s->nx / SPECTRUM_HALVES + s->fused_columns;
    const uint32_t rows = on_columns ? s->ny / SPECTRUM_HALVES + 1 : s->ny;
    // the rows carry 1 / (ny nx), the lines 1 / nx
    return NonlocalParams{s->ny, s->nx, row, rows * row, on_columns ? (float)s->nx : 1.0f};
}

// S smoothed along the axis its transform is not of: that of the lines, or of the columns.
static void encode_smooth_pass(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc, bool on_columns) {
    const NonlocalParams params = nonlocal_params(s, !on_columns);
    enc->setBuffer(s->half_spectrum, 0, SPECTRUM_SLOT);
    enc->setBuffer(s->response, 0, RESPONSE_SLOT);
    enc->setBytes(&params, sizeof params, AXIS_PARAMS_SLOT);
    dispatch_axis(s, enc, on_columns, on_columns ? params.row / s->fused_columns : s->ny / SPECTRUM_HALVES + 1);
}

// The interval's first pass, or one of its lengths: the field with |A|^2's half spectrum.
static void encode_field_pass(const nlse_metal_step* s, MTL::ComputeCommandEncoder* enc,
                              const nlse_metal_run_params& p, const NonlocalPass& pass) {
    const uint32_t size = member_points(s);
    const NonlocalParams params = nonlocal_params(s, pass.on_columns);
    const NlParams length{{pass.dz, 0.0f},
                          1u,
                          size,
                          map_stride(s, p, NLSE_METAL_MAP_POTENTIAL, size),
                          inner_points(s),
                          padded_row(s),
                          0u};
    bind_interaction(s, enc, p);
    enc->setBytes(&length, sizeof length, 2);
    enc->setBuffer(pass.on_columns ? linear_buffer(s, p, NLSE_METAL_LINEAR_ROWS, pass.j) : s->lines[pass.j], 0,
                   AXIS_FACTOR_SLOT);
    enc->setBytes(&params, sizeof params, AXIS_PARAMS_SLOT);
    enc->setBuffer(s->half_spectrum, 0, SPECTRUM_SLOT);
    dispatch_axis(s, enc, pass.on_columns, field_groups(s, pass.on_columns));
}

static void encode_nonlocal_pass(nlse_metal_step* s, MTL::ComputeCommandEncoder*& enc,
                                 const nlse_metal_run_params& p, const NonlocalPass& pass) {
    if (pass.kind == AxisKind::LINEAR && pass.on_columns) {
        encode_columns(s, enc, p, pass.j);
    } else if (pass.kind == AxisKind::LINEAR) {
        encode_lines(s, enc, p, Pending(), pass.j);
    } else {
        enc->setComputePipelineState(s->nonlocal_pass[(int)pass.kind][pass.on_columns][pass.part]);
        if (pass.kind == AxisKind::SMOOTH) {
            encode_smooth_pass(s, enc, pass.on_columns);
        } else {
            encode_field_pass(s, enc, p, pass);
        }
    }
    pass_end(s, enc, axis_pass_kind(pass.on_columns));
}

// p's steps as the non-local passes.
static void encode_nonlocal_steps(nlse_metal_step* s, MTL::ComputeCommandEncoder*& enc,
                                  const nlse_metal_run_params& p) {
    const bool merges = uniform_decay(s, p);
    for (int k = 0; k <= last_interval(p); ++k) {
        const Interval made = interval(p, k, merges);
        for (int n = 0; n < made.count; ++n) {
            encode_nonlocal_pass(s, enc, p, made.passes[n]);
        }
    }
}

// A whole step whose line passes take every length after them (lines_interact);
// pending, the run's opening ones, is emptied by the first.
static int encode_fused_step(nlse_metal_step* s, MTL::ComputeCommandEncoder*& enc, const nlse_metal_run_params& p,
                             Pending& pending, int step) {
    const int kind = pending_kind(pending);
    const int status = encode_pending(s, enc, p, pending);
    pass_end(s, enc, kind);
    for (int j = 0; j < p.n_linear; ++j) {
        encode_fused(s, enc, p, line_lengths(p, step, j), j);
    }
    return status;
}

// A whole step; pending is what is left for the next one.
static int encode_step(nlse_metal_step* s, MTL::ComputeCommandEncoder*& enc, const nlse_metal_run_params& p,
                       Pending& pending, int step) {
    int status = 0;
    for (int j = 0; j < p.n_linear; ++j) {
        pending.add(p.before[j], true);
        const int kind = pending_kind(pending);
        status |= encode_pending(s, enc, p, pending);
        pass_end(s, enc, kind);
        if (fuses(s, p)) {  // on the field: no increment to add
            encode_fused(s, enc, p, Pending(), j);
        } else {
            status |= encode_linear(s, enc, p, j);
            pending.owed = true;
        }
        pending.add(p.after[j], false);
    }
    if (p.drive == 1) {
        take_drive(p, step, pending);
    }
    return status;
}

// One RK4 step, the state loaded from the field first where load: each stage smooths its
// argument's intensity (non-local), takes its linear part of field into the increment, then
// the stage kernel.
static int encode_rk4_step(nlse_metal_step* s, MTL::ComputeCommandEncoder*& enc, const nlse_metal_run_params& p,
                           bool load) {
    int status = 0;
    if (load) {
        encode_rk4_load(s, enc);
        pass_end(s, enc, NLSE_METAL_PASS_REST);
    }
    for (uint32_t stage = 1; stage <= RK4_STAGES; ++stage) {
        if (p.nonlocal_response == 1) {
            status |= encode_smoothing(s, enc, p, false);  // field is the stage's argument
            pass_end(s, enc, NLSE_METAL_PASS_NONLINEAR);
        }
        status |= encode_linear(s, enc, p, 0);
        encode_rk4_stage(s, enc, p, stage);
        pass_end(s, enc, NLSE_METAL_PASS_NONLINEAR);
    }
    return status;
}

// Why a member's parameter cannot run, or "" where they are all finite.
static std::string member_refusal(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    const float* values = (const float*)s->members->contents();
    for (size_t k = 0; k < (size_t)s->batch * MEMBER_VALUES; ++k) {
        if (!std::isfinite(values[k])) {
            return "a member's parameter is not finite";
        }
    }
    const float* coupling = p.coupled == 1 && s->coupling ? (const float*)s->coupling->contents() : nullptr;
    // a pair's omega_half is its even member's: the odd member's, a pair's last value, is not read
    const size_t pair_values = PAIR * COUPLING_VALUES;
    for (size_t k = 0; coupling != nullptr && k < (size_t)s->batch * COUPLING_VALUES; ++k) {
        if (k % pair_values != pair_values - 1 && !std::isfinite(coupling[k])) {
            return "a member's coupling is not finite";
        }
    }
    return std::string();
}

// Whether every drive rate of the run's steps is finite: the drive's rows, n_steps of them.
static bool rates_finite(const nlse_metal_run_params& p) {
    const size_t count = (size_t)p.n_steps * DRIVE_FLOATS;
    bool finite = true;
    for (size_t k = 0; k < count; ++k) {
        finite = finite && std::isfinite(p.drive_rates[k]);
    }
    return finite;
}

// Why params cannot run on s->field, or "" where they can.
static std::string params_refusal(const nlse_metal_step* s, const nlse_metal_run_params& p);

static std::string refusal(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    if (s->command_buffer == nullptr || s->fence == nullptr) {
        return "the command buffer or the fence is null";
    } else if (s->field == nullptr) {
        return "the field is null";
    } else if (s->field->length() < s->field_bytes) {
        return "the field buffer holds " + std::to_string(s->field->length()) + " bytes, the context " +
               std::to_string(s->field_bytes);
    } else if (s->field->device() != s->shared->device) {
        return "the field buffer is on another device";
    } else {
        return params_refusal(s, p);
    }
}

// Why p cannot take the AXES propagator it names, or "" where it can or names another.
static std::string axes_refusal(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    if (p.propagator != NLSE_METAL_PROPAGATOR_AXES) {
        return std::string();
    } else if (p.method != NLSE_METAL_METHOD_RK4) {
        return "the AXES propagator is RK4's alone";
    } else if (s->fused_columns == 0) {
        return "the AXES propagator takes a context of fused columns";
    } else if (p.coupled == 1 || p.nonlocal_response == 1) {
        return "the AXES propagator takes a local run of members alone";
    } else {
        return std::string();
    }
}

// Whether p binds no buffer, and s has none, for a part of sub-step j's propagator.
static bool propagator_missing(const nlse_metal_step* s, const nlse_metal_run_params& p, int j) {
    const bool no_rows = linear_buffer(s, p, NLSE_METAL_LINEAR_ROWS, j) == nullptr;
    const bool no_columns = linear_buffer(s, p, NLSE_METAL_LINEAR_COLUMNS, j) == nullptr;
    switch (p.propagator) {
        case NLSE_METAL_PROPAGATOR_GRID:
            return linear_buffer(s, p, NLSE_METAL_LINEAR_GRID, j) == nullptr ||
                   (p.coupled == 1 && linear_buffer(s, p, NLSE_METAL_LINEAR_GRID2, j) == nullptr);
        case NLSE_METAL_PROPAGATOR_AXES:
            return no_rows || no_columns;
        default:  // SEPARABLE: params_refusal has refused any other kind
            return no_rows || no_columns || linear_buffer(s, p, NLSE_METAL_LINEAR_OFFSETS, j) == nullptr;
    }
}

// Why params cannot run on any field of s, or "" where they can.
static std::string params_refusal(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    if (p.n_steps < 0) {
        return "n_steps must be >= 0, got " + std::to_string(p.n_steps);
    } else if (p.n_linear < 1 || p.n_linear > NLSE_METAL_MAX_LINEAR) {
        return "n_linear must be 1 to " + std::to_string(NLSE_METAL_MAX_LINEAR) + ", got " +
               std::to_string(p.n_linear);
    } else if (p.potential < 0 || p.potential >= POTENTIAL_KINDS) {
        return "potential kind must be 0 to 2, got " + std::to_string(p.potential);
    } else if (p.propagator < NLSE_METAL_PROPAGATOR_SEPARABLE || p.propagator > NLSE_METAL_PROPAGATOR_AXES) {
        return "propagator kind must be 0 to 2, got " + std::to_string(p.propagator);
    } else if (p.nonlocal_response != 0 && p.nonlocal_response != 1) {
        return "nonlocal_response must be 0 or 1, got " + std::to_string(p.nonlocal_response);
    } else if (p.nonlocal_response == 1 && s->response == nullptr) {
        return "the non-local response was never requested (nlse_metal_response)";
    } else if (p.method != NLSE_METAL_METHOD_SPLIT && p.method != NLSE_METAL_METHOD_RK4) {
        return "method must be 0 or 1, got " + std::to_string(p.method);
    } else if (p.method == NLSE_METAL_METHOD_RK4 && p.propagator == NLSE_METAL_PROPAGATOR_SEPARABLE) {
        return "RK4 takes the GRID or the AXES propagator";
    } else if (p.coupled != 0 && p.coupled != 1) {
        return "coupled must be 0 or 1, got " + std::to_string(p.coupled);
    } else if (p.coupled == 1 && s->batch % PAIR != 0) {
        return "a coupled run needs an even batch, got " + std::to_string(s->batch);
    } else if (p.coupled == 1 && s->coupling == nullptr) {
        return "the coupling was never requested (nlse_metal_coupling)";
    } else if (p.drive != 0 && p.drive != 1) {
        return "drive must be 0 or 1, got " + std::to_string(p.drive);
    } else if (p.drive == 1 && !(p.coupled == 1 && p.method == NLSE_METAL_METHOD_SPLIT)) {
        return "a drive takes a coupled split run";
    } else if (p.drive == 1 && p.n_steps > 0 && p.drive_rates == nullptr) {
        return "the drive's rates are null";
    } else if (p.drive == 1 && (float)p.after[p.n_linear - 1] == 0.0f) {
        return "a drive follows a step's last after length, which is 0";
    } else if (p.chi != 0 && p.chi != 1) {
        return "chi must be 0 or 1, got " + std::to_string(p.chi);
    } else if (p.chi == 1 && (p.method != NLSE_METAL_METHOD_SPLIT || p.coupled == 1 || p.nonlocal_response == 1)) {
        return "a chi run takes a local split run of members alone";
    } else if (p.chi == 1 && (p.chi_points < 1 || (p.chi_tables != 1 && p.chi_tables != (int32_t)s->batch))) {
        return "a chi run takes tables of >= 1 nodes, 1 or the batch of them; got " +
               std::to_string(p.chi_tables) + " of " + std::to_string(p.chi_points);
    } else if (p.chi == 1 && (p.chi_table == nullptr || p.chi_below == nullptr || p.chi_peak == nullptr)) {
        return "the chi table, its below or its peak is null";
    } else if (p.chi == 1 && !(std::isfinite(p.chi_offset) && std::isfinite(p.chi_step) && p.chi_step > 0)) {
        return "the chi offset and step must be finite, the step > 0";
    } else if (s->hankel && (p.hankel_matrix == nullptr || p.hankel_scale == nullptr)) {
        return "a radial line's run binds its Hankel matrix and scale";
    } else if (s->hankel && (p.propagator != NLSE_METAL_PROPAGATOR_GRID || p.coupled == 1)) {
        return "a radial line's run takes the GRID propagator, uncoupled";
    } else if (!s->hankel && (p.hankel_matrix != nullptr || p.hankel_scale != nullptr)) {
        return "a Hankel matrix binds to a radial line's context alone (nlse_metal_create_hankel)";
    } else if (const std::string axes = axes_refusal(s, p); !axes.empty()) {
        return axes;
    } else if (const std::string maps = map_refusal(s, p); !maps.empty()) {
        return maps;
    } else {
        // rk4_dz is read by RK4 alone (nlse_metal.h)
        bool finite = std::isfinite(p.open) && std::isfinite(p.close) && std::isfinite(p.grid_scale) &&
                      (p.method != NLSE_METAL_METHOD_RK4 || std::isfinite(p.rk4_dz));
        for (int j = 0; j < p.n_linear; ++j) {
            if (p.n_steps > 0 && propagator_missing(s, p, j)) {
                return "sub-step " + std::to_string(j) + "'s propagator was never requested";
            } else {
                finite = finite && std::isfinite(p.before[j]) && std::isfinite(p.after[j]);
            }
        }
        finite = finite && (p.drive != 1 || rates_finite(p));
        if (!finite) {
            return "a length or a parameter is not finite";
        } else {
            return member_refusal(s, p);
        }
    }
}

// The smoothing's buffer and transform, made on the first non-local run and
// kept: 0, or 1 with s->error set. A line or a plane is an in-place R2C. A
// volume's response is constant along t, so its transform is a C2C over (y, x)
// alone, t omitted, of the floats read as nz / 2 complex: two t planes a
// transform, real in and real out, as the response is real and even.
static int ensure_smoothing(nlse_metal_step* s) {
    if (s->smoothing != nullptr || (s->hankel && s->smoothed != nullptr)) {
        return 0;  // made by an earlier run
    } else if (s->hankel) {  // the Hankel products need no plan: smoothed alone
        s->smoothed_bytes = (pfUINT)s->batch * inner_rows(s) * padded_row(s) * FLOAT32_BYTES;
        s->smoothed = new_zeroed(s, s->smoothed_bytes);
        if (s->smoothed == nullptr) {
            s->error = "non-local: buffer allocation failed";
            return 1;
        } else {
            return 0;
        }
    } else {
        s->smoothed_bytes = (pfUINT)s->batch * inner_rows(s) * padded_row(s) * FLOAT32_BYTES;
        s->smoothed = s->smoothed ? s->smoothed : new_zeroed(s, s->smoothed_bytes);
        if (s->smoothed == nullptr) {
            s->error = "non-local: buffer allocation failed";
            return 1;
        } else {
            VkFFTConfiguration config = transform_config(s, &s->smoothed, &s->smoothed_bytes);
            if (s->nz > 1) {
                config.size[0] = s->nz / FLOATS_PER_COMPLEX;  // t pairs, never transformed
                config.omitDimension[0] = 1;
            } else {
                config.performR2C = 1;  // in place: lines padded to inner / 2 + 1 complex
            }
            s->smoothing = make_transform(s, config, "non-local: ");
            return s->smoothing == nullptr ? 1 : 0;
        }
    }
}

// RK4's buffers, made on the first RK4 run and kept: 0, or 1 with s->error set.
static int ensure_rk4(nlse_metal_step* s) {
    for (MTL::Buffer*& b : s->rk4) {
        b = b ? b : new_zeroed(s, s->field_bytes);
        if (b == nullptr) {
            s->error = "RK4: buffer allocation failed";
            return 1;
        }
    }
    return 0;
}

// Whether every axis of app's transform is one upload: its convolution kernel is then
// the propagator in natural order, as propagator_outer writes it.
static bool single_upload(const VkFFTApplication* app) {
    bool single = true;
    for (pfUINT i = 0; i < app->configuration.FFTdim; ++i) {
        single = single && app->localFFTPlan->numAxisUploads[i] == 1;
    }
    return single;
}

// Whether n is a product of VkFFT's radices alone.
static bool radix_length(uint32_t n) {
    for (uint32_t radix : VKFFT_RADICES) {
        while (n > 1 && n % radix == 0) {
            n /= radix;
        }
    }
    return n == 1;
}

// The convolution over the field, or the context marked unfit, which keeps the separable
// step: off VkFFT's radices its convolution is wrong (47 x 64: 89 times the field), off a
// power of two along y, the fused axis, its shader may not compile (26, 486, 3125: the
// optimization log), and where it splits an axis its kernel's order is its own.
static void make_convolution(nlse_metal_step* s) {
    if (!std::has_single_bit((uint32_t)s->ny) || !radix_length(s->nx)) {
        s->convolution_unfit = true;
        return;
    }
    s->kernel_bytes = plane_bytes(s);
    VkFFTConfiguration config = increment_config(s);
    config.performConvolution = 1;
    config.numberBatches = 1;  // one plane, launched on each member's (encode_linear)
    config.kernel = &s->kernel[0];  // each launch passes its sub-step's (encode_linear)
    config.kernelSize = &s->kernel_bytes;
    s->convolution = make_transform(s, config, "convolution: ");
    if (s->convolution == nullptr || !single_upload(s->convolution)) {
        if (s->convolution != nullptr) {
            deleteVkFFT(s->convolution);
            delete s->convolution;
        } else {
            s->error.clear();  // the separable step runs: no failure to report
        }
        s->convolution = nullptr;
        s->convolution_unfit = true;
    }
}

// Sub-step j's kernel, unfilled until a run fills it: 0, or 1 with s->error set.
static int ensure_kernel(nlse_metal_step* s, int j) {
    if (s->kernel[j] != nullptr) {
        return 0;  // made by an earlier run
    } else {
        s->kernel[j] = new_zeroed(s, s->kernel_bytes);
        if (s->kernel[j] == nullptr) {
            s->error = "convolution: buffer allocation failed";
            return 1;
        } else {
            return 0;
        }
    }
}

// The convolution and p's sub-steps' kernels, made on the first run that takes them and
// kept: 0, or 1 with s->error set.
static int ensure_convolution(nlse_metal_step* s, const nlse_metal_run_params& p) {
    if (s->convolution == nullptr) {
        make_convolution(s);
    }
    int status = 0;
    for (int j = 0; j < p.n_linear && status == 0 && s->convolution != nullptr; ++j) {
        status = ensure_kernel(s, j);
    }
    return status;
}

// kernel[] filled for p's steps where refills says they repay it, the serials noted:
// 0, or 1 with s->error set. Runs execute in the order they encode (one queue, one
// fence), so the serials are the GPU's; a failed encode clears filled_serial.
static int ready_convolution(nlse_metal_step* s, const nlse_metal_run_params& p) {
    if (!convolves(s, p)) {
        return 0;  // the separable step runs
    } else {
        const bool fill = refills(s, p);
        s->previous_serial = p.serial;
        if (!fill) {
            return 0;  // kernel[] hold p's, or the separable step runs
        } else if (ensure_convolution(s, p) != 0) {
            return 1;
        } else if (s->convolution == nullptr) {
            return 0;  // unfit: the separable step
        } else if (fill_kernels(s, p) != 0) {
            return 1;
        } else {
            s->filled_serial = p.serial;
            s->filled_linear = p.n_linear;
            return 0;
        }
    }
}

// p's RK4 steps on the AXES propagator: 4 n_steps + 1 passes of one axis, a stage's end and the next
// one's opening in each.
static void encode_rk4_passes(nlse_metal_step* s, MTL::ComputeCommandEncoder*& enc, const nlse_metal_run_params& p) {
    encode_rk4_pass(s, enc, p, 0);
    for (int i = 0; i < p.n_steps; ++i) {
        for (uint32_t stage = 1; stage < RK4_STAGES; ++stage) {
            encode_rk4_pass(s, enc, p, stage);
        }
        encode_rk4_pass(s, enc, p, i + 1 < p.n_steps ? RK4_STAGES : RK4_LAST);
    }
}

static int encode_rk4(nlse_metal_step* s, MTL::ComputeCommandEncoder*& enc, const nlse_metal_run_params& p) {
    int status = 0;
    if (p.propagator == NLSE_METAL_PROPAGATOR_AXES && p.n_steps > 0) {
        encode_rk4_passes(s, enc, p);
    } else {
        for (int i = 0; i < p.n_steps && status == 0; ++i) {
            status = encode_rk4_step(s, enc, p, i == 0);
        }
    }
    return status;
}

// Index of p's interaction kernel into INTERACTION_NAMES.
static int interaction_kernel(const nlse_metal_run_params& p) {
    return (p.coupled == 1 ? 2 : 0) + (p.method == NLSE_METAL_METHOD_RK4 ? 1 : 0);
}

// Sets s->medium to p's GRID_MEDIUM interaction, built on its first run: 0, or 1 with s->error set.
static int ensure_medium(nlse_metal_step* s, const nlse_metal_run_params& p) {
    std::lock_guard<std::mutex> guard(medium_mutex);
    const int kernel = interaction_kernel(p);
    Interaction& made = medium_interactions[kernel][p.nonlocal_response][p.potential];
    if (made.pipe == nullptr) {
        std::string error;
        made.pipe = make_pipeline(s->shared->device, s->shared->library, INTERACTION_NAMES[kernel], p.potential,
                                  p.nonlocal_response == 1, error, true);
        if (made.pipe == nullptr) {
            s->error = error;
            return 1;
        } else {
            made.threads = threads_1d(made.pipe);
        }
    }
    s->medium = made;
    return 0;
}

// The twiddles of a line of points, made on its first run: false where allocation fails. axis_mutex held.
static bool ensure_twiddles(const nlse_metal_step* s, uint32_t points) {
    MTL::Buffer*& table = axis_twiddles[points];
    if (table != nullptr) {
        return true;
    }
    table = new_zeroed(s, points * COMPLEX64_BYTES);
    if (table == nullptr) {
        return false;
    } else {
        float* values = (float*)table->contents();
        for (uint32_t k = 0; k < points; ++k) {
            const double angle = -2.0 * std::numbers::pi * k / points;
            values[2 * k] = (float)std::cos(angle);
            values[2 * k + 1] = (float)std::sin(angle);
        }
        return true;
    }
}

// key's pipeline, built on its first run: nullptr with s->error set. axis_mutex held.
static MTL::ComputePipelineState* axis_pipeline(nlse_metal_step* s, const AxisKey& key) {
    MTL::ComputePipelineState*& pipe = axis_pipelines[key];
    if (pipe == nullptr) {
        pipe = make_axis_pipeline(s->shared, key, s->error);
    }
    return pipe;
}

// Whether no member of p loses: every alpha 0, and none from a map.
static bool lossless(const nlse_metal_step* s, const nlse_metal_run_params& p) {
    const float* values = (const float*)s->members->contents();
    bool none = p.maps[NLSE_METAL_MAP_ALPHA] == nullptr;
    for (size_t m = 0; m < s->batch; ++m) {
        none = none && values[m * MEMBER_VALUES] == 0.0f;
    }
    return none;
}

// Sets s->line_pass to the pipelines of sub-step j's line passes in p: 0, or 1 with s->error set.
// Every step but the last, whose lengths end with p.close, takes the first's. axis_mutex held.
static int ensure_line_passes(nlse_metal_step* s, const nlse_metal_run_params& p, int j) {
    const bool interact = lines_interact(s, p);
    AxisKey key{s->nx, 0, NLSE_METAL_POTENTIAL_NONE, false, 0, true};
    if (interact) {
        key = AxisKey{s->nx, 0, p.potential, medium_bound(p), 0, lossless(s, p)};
    }
    for (int step : {0, p.n_steps - 1}) {
        key.lengths = interact ? line_lengths(p, step, j).count : 0;
        s->line_pass[key.lengths] = axis_pipeline(s, key);
        if (s->line_pass[key.lengths] == nullptr) {
            return 1;
        }
    }
    return 0;
}

// Sets s->column_pass and s->line_pass to p's pipelines, and makes the line factors' buffers and both
// axes' twiddles: 0, or 1 with s->error set.
static int ensure_fused(nlse_metal_step* s, const nlse_metal_run_params& p) {
    std::lock_guard<std::mutex> guard(axis_mutex);
    const size_t line_bytes = (size_t)PAIR * s->nx * COMPLEX64_BYTES;
    if (!ensure_twiddles(s, s->ny) || !ensure_twiddles(s, s->nx)) {
        s->error = "fused step: buffer allocation failed for the twiddles";
        return 1;
    } else {
        s->column_pass = axis_pipeline(s, AxisKey{s->ny, s->fused_columns, NLSE_METAL_POTENTIAL_NONE, false, 0, true});
        int status = s->column_pass == nullptr ? 1 : 0;
        for (int j = 0; j < p.n_linear && status == 0; ++j) {
            status = lazy(s, s->lines, j, line_bytes, "lines") == nullptr ? 1 : ensure_line_passes(s, p, j);
        }
        return status;
    }
}

// Sets s->rk4_pass to the pipelines of p's passes, and makes both axes' twiddles: 0, or 1 with
// s->error set.
static int ensure_rk4_passes(nlse_metal_step* s, const nlse_metal_run_params& p) {
    std::lock_guard<std::mutex> guard(axis_mutex);
    if (!ensure_twiddles(s, s->ny) || !ensure_twiddles(s, s->nx)) {
        s->error = "RK4: buffer allocation failed for the twiddles";
        return 1;
    } else {
        for (uint32_t stage = 0; stage < RK4_PASSES; ++stage) {
            const bool on_columns = rk4_on_columns(stage);
            s->rk4_pass[stage] = axis_pipeline(s, AxisKey{on_columns ? s->ny : s->nx, on_columns ? s->fused_columns : 0,
                                                          p.potential, medium_bound(p), 0, true, AxisKind::RK4, stage});
            if (s->rk4_pass[stage] == nullptr) {
                return 1;
            }
        }
        return 0;
    }
}

// Sets s->nonlocal_pass to the pipelines interval k of p takes: 0, or 1 with s->error set. axis_mutex held.
static int ensure_interval(nlse_metal_step* s, const nlse_metal_run_params& p, int k) {
    const Interval made = interval(p, k, uniform_decay(s, p));
    for (int n = 0; n < made.count; ++n) {
        const NonlocalPass& pass = made.passes[n];
        if (pass.kind == AxisKind::LINEAR) {
            continue;  // ensure_fused made it
        }
        AxisKey key{pass.on_columns ? s->ny : s->nx, pass.on_columns ? s->fused_columns : 0,
                    NLSE_METAL_POTENTIAL_NONE, false, 0, true, pass.kind, pass.part};
        if (pass.kind == AxisKind::NONLOCAL) {
            key.potential = p.potential;
            key.medium = medium_bound(p);
            key.lossless = lossless(s, p);
        }
        MTL::ComputePipelineState*& pipe = s->nonlocal_pass[(int)pass.kind][pass.on_columns][pass.part];
        pipe = axis_pipeline(s, key);
        if (pipe == nullptr) {
            return 1;
        }
    }
    return 0;
}

// The non-local passes' buffer and pipelines, past ensure_fused's: 0, or 1 with s->error set. Past its first
// interval p repeats every two of its steps' sub-steps, until its last.
static int ensure_nonlocal_passes(nlse_metal_step* s, const nlse_metal_run_params& p) {
    const size_t points = std::max(nonlocal_params(s, false).spectrum, nonlocal_params(s, true).spectrum);
    s->half_spectrum = s->half_spectrum ? s->half_spectrum : new_zeroed(s, s->batch * points * COMPLEX64_BYTES);
    if (s->half_spectrum == nullptr) {
        s->error = "non-local: buffer allocation failed";
        return 1;
    } else {
        std::lock_guard<std::mutex> guard(axis_mutex);
        const int last = last_interval(p);
        int status = ensure_interval(s, p, last);
        for (int k = 0; k < std::min(last, PLANE_AXES * p.n_linear + 1) && status == 0; ++k) {
            status = ensure_interval(s, p, k);
        }
        return status;
    }
}

// What p's RK4 steps read beyond their propagator: 0, or 1 with s->error set.
static int ensure_rk4_program(nlse_metal_step* s, const nlse_metal_run_params& p) {
    if (ensure_rk4(s) != 0) {
        return 1;
    } else {
        return p.propagator == NLSE_METAL_PROPAGATOR_AXES ? ensure_rk4_passes(s, p) : 0;
    }
}

// p's steps where its line passes interact: every length but the run's opening ones in a line pass.
static int encode_fused_steps(nlse_metal_step* s, MTL::ComputeCommandEncoder*& enc, const nlse_metal_run_params& p) {
    Pending pending;
    pending.add(p.open, true);
    pending.add(p.before[0], true);
    int status = 0;
    for (int i = 0; i < p.n_steps && status == 0; ++i) {
        status = encode_fused_step(s, enc, p, pending, i);
    }
    return status;
}

// p's steps where the lengths take a pass of their own, then the pending ones and the closing.
static int encode_steps(nlse_metal_step* s, MTL::ComputeCommandEncoder*& enc, const nlse_metal_run_params& p) {
    Pending pending;
    pending.add(p.open, true);
    int status = 0;
    for (int i = 0; i < p.n_steps && status == 0; ++i) {
        status = encode_step(s, enc, p, pending, i);
    }
    pending.add(p.close, false);
    if (status == 0) {
        const int kind = pending_kind(pending);
        status = encode_pending(s, enc, p, pending);
        pass_end(s, enc, kind);
    }
    return status;
}

// What p's steps read beyond their propagators, built on their first run: 0, or 1 with s->error set.
static int ensure_program(nlse_metal_step* s, const nlse_metal_run_params& p) {
    if (smooths_in_passes(s, p)) {
        return ensure_fused(s, p) != 0 ? 1 : ensure_nonlocal_passes(s, p);
    } else if (p.nonlocal_response == 1 && ensure_smoothing(s) != 0) {
        return 1;
    } else if (medium_bound(p) && ensure_medium(s, p) != 0) {
        return 1;
    } else if (p.n_steps == 0) {
        return 0;
    } else if (p.method == NLSE_METAL_METHOD_RK4) {
        return ensure_rk4_program(s, p);
    } else {
        return fuses(s, p) ? ensure_fused(s, p) : ready_convolution(s, p);
    }
}

// The run in one serial encoder: one a step, fenced, costs 10 us more a step at 1024x1024 (M3 Max).
static int run_program(nlse_metal_step* s, const nlse_metal_run_params& p) {
    Pool pool;
    MTL::ComputeCommandEncoder* enc = ensure_program(s, p) == 0 ? open_pass(s) : nullptr;
    if (enc == nullptr) {
        return 1;
    } else {
        if (p.n_steps > 0 && fuses(s, p)) {
            encode_line_factors(s, enc, p);
        }
        int status = 0;
        if (p.method == NLSE_METAL_METHOD_RK4) {
            status = encode_rk4(s, enc, p);
        } else if (smooths_in_passes(s, p)) {
            encode_nonlocal_steps(s, enc, p);
        } else if (p.n_steps > 0 && lines_interact(s, p)) {
            status = encode_fused_steps(s, enc, p);
        } else {
            status = encode_steps(s, enc, p);
        }
        close_pass(s, enc);
        return status;
    }
}

extern "C" int nlse_metal_prepare(nlse_metal_step* s, const nlse_metal_run_params* p, long long field_bytes) {
    if (s == nullptr) {
        return 1;
    } else {
        try {
            Pool pool;
            const std::string why =
                p == nullptr                            ? std::string("params is null")
                : field_bytes < (long long)s->field_bytes ? "the field holds " + std::to_string(field_bytes) +
                                                              " bytes, the context " + std::to_string(s->field_bytes)
                                                        : params_refusal(s, *p);
            if (!why.empty()) {
                s->error = why;
                return 1;
            } else if (smooths_in_passes(s, *p)) {
                return ensure_program(s, *p);
            } else if (p->nonlocal_response == 1 && ensure_smoothing(s) != 0) {
                return 1;
            } else if (medium_bound(*p) && ensure_medium(s, *p) != 0) {
                return 1;  // built here, not in the caller's encode
            } else if (p->method == NLSE_METAL_METHOD_RK4 && p->n_steps > 0) {
                return ensure_rk4_program(s, *p);
            } else if (p->n_steps > 0 && fuses(s, *p)) {
                return ensure_fused(s, *p);
            } else if (p->n_steps > 0 && convolves(s, *p) && refills(s, *p)) {
                return ensure_convolution(s, *p);  // else at encode, where a lazy chain repeats a serial
            } else {
                return 0;
            }
        } catch (...) {
            note_exception(s, caught());
            return 1;
        }
    }
}

// Binds the caller's field, command buffer and fence for one encode: VkFFT reads
// s->field when it encodes.
struct EncodeBinding {
    nlse_metal_step* s;
    EncodeBinding(nlse_metal_step* step, MTL::Buffer* field, MTL::CommandBuffer* cb, MTL::Fence* fence) : s(step) {
        s->field = field;
        s->command_buffer = cb;
        s->fence = fence;
    }
    ~EncodeBinding() {
        s->field = nullptr;
        s->command_buffer = nullptr;
        s->fence = nullptr;
    }
};

// The profiled run on field: s->profile and s->command_buffer bound by the caller.
static int profile_run(nlse_metal_step* s, const nlse_metal_run_params& p) {
    const std::string why = refusal(s, p);
    if (!why.empty()) {
        s->error = why;
        return 1;
    } else if (run_program(s, p) != 0) {
        s->filled_serial = 0;
        return 1;
    } else {
        record_pass(s, NLSE_METAL_PASS_REST);  // the last encoder, closed by run_program
        return 0;
    }
}

extern "C" int nlse_metal_profile(nlse_metal_step* s, const nlse_metal_run_params* p, float* values,
                                  long long values_bytes, double* seconds, int32_t* kinds, int32_t capacity,
                                  int32_t* count) {
    if (s == nullptr || p == nullptr || values == nullptr || count == nullptr) {
        return 1;
    } else if (values_bytes < (long long)s->field_bytes) {
        s->error = "the values hold " + std::to_string(values_bytes) + " bytes, the context " +
                   std::to_string(s->field_bytes);
        return 1;
    } else {
        Pool pool;
        MTL::Device* device = s->queue->device();
        Profile profile{device->newCommandQueue(), seconds, kinds, capacity, 0};
        if (profile.queue == nullptr || field == nullptr || fence == nullptr) {
            s->error = "Metal gave no queue, field buffer or fence to profile with";
            fence->release();  // metal-cpp takes a message to nullptr, as Objective-C does
            field->release();
            profile.queue->release();
            return 1;
        }
        MTL::Buffer* field = device->newBuffer(s->field_bytes, MTL::ResourceStorageModeShared);
        MTL::Fence* fence = device->newFence();
        std::memcpy(field->contents(), values, s->field_bytes);
        int status = 1;
        {
            EncodeBinding binding(s, field, profile.queue->commandBuffer()->retain(), fence);
            s->profile = &profile;
            try {
                status = profile_run(s, *p);
            } catch (const BufferFailed&) {
                s->filled_serial = 0;
                note_exception(s, caught());
                status = NLSE_METAL_DEVICE_FAILED;
            } catch (...) {
                s->filled_serial = 0;
                note_exception(s, caught());
            }
            s->profile = nullptr;
            s->command_buffer->release();  // record_pass's next, unused, or the failed run's
        }
        if (status == 0) {
            std::memcpy(values, field->contents(), s->field_bytes);  // every pass waited on
        }
        *count = profile.count;
        fence->release();
        field->release();
        profile.queue->release();
        return status;
    }
}

// app's dispatches per axis into uploads[0..NLSE_METAL_TRANSFORM_AXES), -1 past its axes or without app.
static void axis_uploads(const VkFFTApplication* app, int32_t* uploads) {
    for (pfUINT axis = 0; axis < NLSE_METAL_TRANSFORM_AXES; ++axis) {
        const bool has = app != nullptr && axis < app->configuration.FFTdim;
        uploads[axis] = has ? (int32_t)app->localFFTPlan->numAxisUploads[axis] : -1;
    }
}

extern "C" void nlse_metal_transform_uploads(const nlse_metal_step* s, int32_t* uploads) {
    axis_uploads(s->vkfft, uploads);
    axis_uploads(s->convolution, uploads + NLSE_METAL_TRANSFORM_AXES);
}

extern "C" int nlse_metal_encode(nlse_metal_step* s, const nlse_metal_run_params* p, void* field,
                                 void* command_buffer, void* fence) {
    if (s == nullptr) {
        return 1;
    } else {
        EncodeBinding binding(s, (MTL::Buffer*)field, (MTL::CommandBuffer*)command_buffer, (MTL::Fence*)fence);
        try {
            const std::string why = p ? refusal(s, *p) : std::string("params is null");
            if (!why.empty()) {
                s->error = why;
                return 1;
            } else if (run_program(s, *p) != 0) {
                s->filled_serial = 0;  // a fill may be half encoded
                return 1;
            } else {
                return 0;
            }
        } catch (...) {
            s->filled_serial = 0;
            note_exception(s, caught());
            return 1;
        }
    }
}
