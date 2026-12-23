// Public C ABI of libnlse_metal, loaded with ctypes (NLSE/_native.py).
// The Metal step: 1D, 2D and 3D split steps on VkFFT's Metal backend, and a radial
// line's on its Hankel matrix (nlse_metal_create_hankel).
#pragma once

#include <stdint.h>

#ifdef __cplusplus
#define NLSE_METAL_API extern "C" __attribute__((visibility("default")))
#else
#define NLSE_METAL_API __attribute__((visibility("default")))
#endif

// Bumped whenever a declaration here changes; NLSE/_native.py checks it.
#define NLSE_METAL_ABI_VERSION 25

// Linear sub-steps a step may have: 3, Yoshida's.
#define NLSE_METAL_MAX_LINEAR 3
// Drive terms a coupled run may add per step: one field per term (NLSE_METAL_MAP_DRIVE).
#define NLSE_METAL_DRIVE_TERMS 2
// The linear buffers a run may bind in place of the context's (nlse_metal_run_params.linear).
#define NLSE_METAL_LINEAR_ROWS 0
#define NLSE_METAL_LINEAR_COLUMNS 1
#define NLSE_METAL_LINEAR_GRID 2
#define NLSE_METAL_LINEAR_GRID2 3
#define NLSE_METAL_LINEAR_OFFSETS 4
#define NLSE_METAL_LINEAR_KINDS 5
// What the nonlinear step reads as a potential, already V * k / 2.
#define NLSE_METAL_POTENTIAL_NONE 0
#define NLSE_METAL_POTENTIAL_REAL 1     // float32 maps (NLSE_METAL_MAP_POTENTIAL)
#define NLSE_METAL_POTENTIAL_COMPLEX 2  // complex64 maps, Im V absorbing
// The maps a run binds (nlse_metal_run_params.maps): a value per grid point, ny * nx * nz,
// one grid read by every member (every pair, for a coupled run) or one a member (pair).
#define NLSE_METAL_MAP_POTENTIAL 0   // the potential: a member's, or a coupled pair's first component's
#define NLSE_METAL_MAP_POTENTIAL2 1  // a coupled pair's second component's potential
#define NLSE_METAL_MAP_DRIVE 2       // a pair's drive: NLSE_METAL_DRIVE_TERMS grids, complex64
// A grid medium, float32, each optional: a term bound is read per point in place of the
// members (coupling) row's. A member's, or a coupled pair's first component's, then its second's.
#define NLSE_METAL_MAP_ALPHA 3
#define NLSE_METAL_MAP_G 4
#define NLSE_METAL_MAP_INV_ISAT 5
#define NLSE_METAL_MAP_ALPHA2 6
#define NLSE_METAL_MAP_G2 7
#define NLSE_METAL_MAP_INV_ISAT2 8
#define NLSE_METAL_MAP_G12 9  // a coupled pair's g_x, its first component's, then its second's
#define NLSE_METAL_MAP_G21 10
#define NLSE_METAL_MAP_KINDS 11
// How the linear step multiplies the spectrum.
#define NLSE_METAL_PROPAGATOR_SEPARABLE 0  // (rows[y] + offsets[x, z]) * columns[x, z]
#define NLSE_METAL_PROPAGATOR_GRID 1       // grid[y, x, z] * grid_scale
#define NLSE_METAL_PROPAGATOR_AXES 2       // rows[y] + columns[x], RK4's alone, 1 / ny and 1 / nx in them
// How a step integrates: the split step below, or classic RK4.
#define NLSE_METAL_METHOD_SPLIT 0
#define NLSE_METAL_METHOD_RK4 1  // dA/dz = L(A) + N(A), L(A) = ifft(grid * fft(A)) * grid_scale, or, on
                                 // the AXES propagator, ifft_y(rows * fft_y(A)) + ifft_x(columns * fft_x(A))

// One grid and batch size's context: its transform and buffers; the field it
// steps and the command buffer it encodes into are the caller's, bound for one
// nlse_metal_encode.
typedef struct nlse_metal_step nlse_metal_step;

// What a run (nlse_metal_encode) does. With pending = [open], for each step and each
// sub-step j < n_linear: append before[j], apply pending as one pass, the
// linear step j, pending = [after[j]]. At the end append close and apply it.
// A split run's linear step is A + IFFT(M FFT(A)): its propagator M is P - 1.
// A length of 0 is no application; before[j] and after[j] past n_linear are
// not read. nl(d): A *= exp(i d (g|A|^2 P + Re V)) * decay, P and the decay
// those of the loss model (kernels.metal) with alpha, then Im V's exp(-d Im V).
// alpha, g and inv_isat are each member's, from nlse_metal_members, or each point's where a
// medium map (NLSE_METAL_MAP_ALPHA to _G21) binds them; a chi run binds none.
// RK4 steps n_steps times by rk4_dz with sub-step 0's GRID or AXES propagator as L and
// N(A) = (i g I sat - alpha sat + i V) A, I = |A|^2 or its smoothing, sat =
// 1 / (1 + I inv_isat); n_linear, before, after, open and close are checked but not read. The AXES
// propagator takes a context of fused_columns > 0 and a local run of members alone.
// A coupled run steps each pair of members (2q, 2q + 1), the two components c
// of field q, x the other: nl(d) is A_c *= exp(d (i (g_c I_c + g_x I_x) sat -
// alpha_c sat + i V_c)), sat = 1 / (1 + I_1 inv_isat_1 + I_2 inv_isat_2), the loss
// frozen, then a Rabi rotation by theta = omega_half d: A_c <- cos A_c - i sin A_x.
// A before[j] or open length rotates first, an after[j] or close one last. RK4's
// slope adds -i omega_half A_x. g_x and omega_half are nlse_metal_coupling's, g_x each
// point's where NLSE_METAL_MAP_G12 and _G21 bind it.
// A drive adds sum_t drive_rates[i][t] * drive[t] to each pair's odd member after step i's
// last after[] application, before the next before[] or close; drive is the pair's
// NLSE_METAL_MAP_DRIVE grids, or the one every pair reads.
// A chi run (chi = 1, a local split run of members alone) has nl(d) step through a chi(I)
// table, NLSE/kernels/shared_source/chi_medium.h's chi_element, in place of g, alpha and inv_isat:
// u = ln|A|^2 / chi_step + chi_offset its node coordinate, V as above, and every |A|^2 read
// raises *chi_peak, one float32, by an atomic max on its bits (NaN above every number).
typedef struct nlse_metal_run_params {
    int32_t n_steps;   // whole steps, >= 0
    int32_t n_linear;  // linear sub-steps a step, 1 to NLSE_METAL_MAX_LINEAR
    double before[NLSE_METAL_MAX_LINEAR];
    double after[NLSE_METAL_MAX_LINEAR];
    double open;
    double close;
    double grid_scale;  // the GRID propagator's factor: 1 / (ny * nx * nz), or 1
    int32_t potential;  // NLSE_METAL_POTENTIAL_*
    int32_t propagator; // NLSE_METAL_PROPAGATOR_*
    // 1: every nonlinear application reads |A|^2 smoothed by nlse_metal_response
    // (circular convolution over the grid's axes) in place of |A|^2; 0: local.
    int32_t nonlocal_response;
    int32_t method;  // NLSE_METAL_METHOD_*; RK4 takes the GRID or the AXES propagator
    double rk4_dz;   // RK4's step, signed; not read by SPLIT
    // 1: a coupled run, on an even batch: nlse_metal_grid2 the second component's GRID propagator,
    // each SEPARABLE factor the first component's then the second's; 0: every member alone.
    int32_t coupled;
    int32_t drive;             // 1: add the drive after each step's last after[]; 0: none
    const float* drive_rates;  // n_steps x NLSE_METAL_DRIVE_TERMS complex64, step-major, read during the call only
    // Sub-step j's propagator of each NLSE_METAL_LINEAR_* kind: an id<MTLBuffer> laid out as the
    // context's nlse_metal_rows / columns / grid / grid2 / offsets of j, or NULL for the context's own.
    void* linear[NLSE_METAL_LINEAR_KINDS][NLSE_METAL_MAX_LINEAR];
    // The caller's promise that every run of this nonzero serial binds the same propagators,
    // unchanged: the convolution kernels (step.cpp's convolves) are then filled once per serial.
    // 0: no promise, the separable step.
    uint64_t serial;
    int32_t chi;        // 1: a chi run; 0: Kerr, the chi_ values not read
    int32_t chi_points; // nodes of a table, >= 1
    int32_t chi_tables; // 1, read by every member, or batch, member m reading table m
    double chi_offset;  // the node coordinate of |A|^2 = 1
    double chi_step;    // ln |A|^2 between nodes, > 0
    // id<MTLBuffer>s: chi_tables x chi_points complex64 k/2 chi at the nodes, chi_tables complex64
    // k/2 (chi(0) - chi at the first node), and the peak, raised in place.
    void* chi_table;
    void* chi_below;
    void* chi_peak;
    // Each NLSE_METAL_MAP_* kind the run reads: an id<MTLBuffer> whose first map_bytes bytes hold
    // its grids, of the type its kind says; NULL and 0 for a kind the run does not read.
    void* maps[NLSE_METAL_MAP_KINDS];
    int64_t map_bytes[NLSE_METAL_MAP_KINDS];
    // A radial line's (nlse_metal_create_hankel), NULL on any other context: id<MTLBuffer>s of the
    // nodes x nodes float32 symmetric Hankel matrix T and the nodes float32 scale s, read by each
    // linear step as s^-1 T (m (T (s A))), m the GRID propagator times grid_scale, and by a
    // non-local run's smoothing as s^-1 T (R (T (s I))), R the response (no 1/N: T T = 1).
    void* hankel_matrix;
    void* hankel_scale;
} nlse_metal_run_params;

NLSE_METAL_API int nlse_metal_abi_version(void);

// VkFFT's version as VkFFTGetVersion() gives it: 10304 for 1.3.4.
NLSE_METAL_API int nlse_metal_vkfft_version(void);

// The default Metal device's name into out; 0, or 1 where there is none.
NLSE_METAL_API int nlse_metal_device_name(char* out, int outlen);

// A context for batch fields of ny x nx x nz complex64, z contiguous, propagated
// together; a plane has nz = 1. The transform runs over the axes longer than 1,
// so 1 x nx x 1 is a line. coalesced_bytes is VkFFT's coalescedMemory, 0 keeps
// its own. fused_columns > 0 runs the SEPARABLE split steps of a plane as two passes in
// place of VkFFT's (fused_axis.metal) and RK4's on the AXES propagator as four, their columns
// fused_columns a group: a power of two up to nx,
// ny and nx powers of two from 32 to 4096, a group's points at most 8192; 0 keeps VkFFT's. 0 and *out set, or 1 and err filled.
NLSE_METAL_API int nlse_metal_create(int batch, int ny, int nx, int nz, int coalesced_bytes, int fused_columns,
                                     nlse_metal_step** out, char* err, int errlen);

// The most fused_columns nlse_metal_create takes on the grid, 0 where the fused passes do not take it.
NLSE_METAL_API int nlse_metal_most_fused_columns(int ny, int nx, int nz);

// A context for batch radial lines of nodes complex64, propagated together on the run's Hankel
// matrix (nlse_metal_run_params.hankel_matrix) in place of VkFFT: a 1 x nodes x 1 grid whose runs
// take the GRID propagator, uncoupled. Its response is 1 x nodes, the Hankel spectrum's, with no
// 1/N (nlse_metal_response_shape). 0 and *out set, or 1 and err filled.
NLSE_METAL_API int nlse_metal_create_hankel(int batch, int nodes, nlse_metal_step** out, char* err, int errlen);

// Frees; no run encoded on the context may still be in flight (the caller waits
// for its command buffers). nullptr is a no-op.
NLSE_METAL_API void nlse_metal_destroy(nlse_metal_step* step);

// Why the last call failed; "null step" for nullptr.
NLSE_METAL_API const char* nlse_metal_last_error(const nlse_metal_step* step);

// Shared buffers, valid until destroy, or nullptr with last_error set:
// sub-step j's propagator factors, ny complex64 carrying 1/(ny * nx * nz), and nx * nz
// each of columns and offsets, which carries the 1/N as the rows do (the AXES propagator's
// carry 1 / ny in the rows and 1 / nx in the columns, and it reads no offsets); each buffer
// holds two of its factor, a coupled run's second component's the second;
NLSE_METAL_API void* nlse_metal_rows(nlse_metal_step* step, int j);
NLSE_METAL_API void* nlse_metal_columns(nlse_metal_step* step, int j);
NLSE_METAL_API void* nlse_metal_offsets(nlse_metal_step* step, int j);
// sub-step j's full propagator, ny * nx * nz complex64 shared by every member,
// allocated on the first call;
NLSE_METAL_API void* nlse_metal_grid(nlse_metal_step* step, int j);
// the same for a coupled run's second component, each pair's odd member;
NLSE_METAL_API void* nlse_metal_grid2(nlse_metal_step* step, int j);
// each member's alpha (the solver's _alpha_half), g (its _g) and inv_isat
// (1 / its _Isat_conv, 0 for no saturation): batch x 3 float32, member after
// member, zeros at create.
NLSE_METAL_API void* nlse_metal_members(nlse_metal_step* step);
// each member's g_x (the cross term: the solver's _g12 for a pair's even member,
// _g21 for its odd one) and omega_half (omega / 2, the pair's, read from its
// even member alone): batch x 2 float32, zeros at create, read by coupled runs
// alone.
NLSE_METAL_API void* nlse_metal_coupling(nlse_metal_step* step);

// the non-local response, float32 shared by every member, carrying 1/N: made
// zeroed on the first call, NULL for an odd nz. shape gets {rows, cols, N}, its
// layout (step.cpp's response_cols); 0, or 1 with last_error set.
NLSE_METAL_API void* nlse_metal_response(nlse_metal_step* step);
NLSE_METAL_API int nlse_metal_response_shape(nlse_metal_step* step, long long shape[3]);

// Bytes the context's buffers and VkFFT's scratch hold now; -1 for nullptr.
NLSE_METAL_API long long nlse_metal_context_bytes(const nlse_metal_step* step);

// What each pass nlse_metal_profile timed was.
#define NLSE_METAL_PASS_FORWARD 0      // the field's forward transform
#define NLSE_METAL_PASS_PROPAGATOR 1   // the separable or full-grid multiply
#define NLSE_METAL_PASS_INVERSE 2      // its inverse transform
#define NLSE_METAL_PASS_CONVOLUTION 3  // each plane's transform, multiply and inverse as one
#define NLSE_METAL_PASS_NONLINEAR 4    // the pending lengths, adding an owed increment; an RK4
                                      // stage's kernel or its smoothing
#define NLSE_METAL_PASS_ADD 5          // an owed increment alone (increment_add)
#define NLSE_METAL_PASS_REST 6         // the rest: a kernel fill, RK4's load, the last encoder
#define NLSE_METAL_PASS_COLUMNS 7      // a fused step's columns: transform, multiply, inverse, add;
                                      // or an AXES RK4 stage's end and the next one's opening on
                                      // them; or a non-local length's intensity, smoothing or step
#define NLSE_METAL_PASS_LINES 8        // its lines, the same, with the pending lengths it takes;
                                      // or either of the others above, on them
// Runs params as nlse_metal_encode does on values (values_bytes, at least the context's field),
// copied to a buffer and a queue of its own, each pass in its own command buffer, waited on:
// seconds[k] is pass k's GPUEndTime - GPUStartTime, kinds[k] its NLSE_METAL_PASS_*. Profiling
// only. 0, values stepped, *count the passes (kept up to capacity); 1, refused, or
// NLSE_METAL_DEVICE_FAILED, a pass's command buffer failed on the GPU: last_error set.
#define NLSE_METAL_DEVICE_FAILED 2
NLSE_METAL_API int nlse_metal_profile(nlse_metal_step* step, const nlse_metal_run_params* params,
                                      float* values, long long values_bytes, double* seconds,
                                      int32_t* kinds, int32_t capacity, int32_t* count);
// Tests only: the next count passes nlse_metal_profile commits on this thread read as failed
// once they complete, as a GPU failure would; 0 disarms it.
NLSE_METAL_API void nlse_metal_fail_next_passes(int count);
// VkFFT's dispatches per axis, -1 past its axes: the field's transform's
// NLSE_METAL_TRANSFORM_AXES, then the convolution's, -1 where none is made yet.
#define NLSE_METAL_TRANSFORM_AXES 3  // axes a transform has at most (z, x, y)
NLSE_METAL_API void nlse_metal_transform_uploads(const nlse_metal_step* step, int32_t* uploads);

// The device's recommendedMaxWorkingSetSize, or -1 without a device.
NLSE_METAL_API long long nlse_metal_working_set_bytes(void);

// What a run of params on a field of field_bytes would refuse, and the buffers and
// transforms its run makes on first use, made now: 0, or 1 with nlse_metal_last_error
// set. nlse_metal_encode then fails only where Metal does, or making the
// convolution where runs issued before any is encoded repeat a serial. Refused: a field shorter
// than batch x ny x nx x nz complex64, a kind, method or count out of range, RK4 on a
// SEPARABLE propagator, the AXES one but for a local RK4 run of members alone on fused columns,
// a length or a (member's) parameter not finite, a map the run reads not bound, one it does not read bound, or one of other than 1 grid or one a
// member (a pair, coupled), a coupled run on an odd batch, and with
// n_steps > 0 a sub-step's propagator never requested. A drive (drive == 1) also
// refuses: a run not coupled and SPLIT; null drive_rates with n_steps > 0; a last after[]
// of 0; a rate not finite.
NLSE_METAL_API int nlse_metal_prepare(nlse_metal_step* step, const nlse_metal_run_params* params, long long field_bytes);

// Encodes params' run on field, an MTL::Buffer of batch x ny x nx x nz complex64 row-major
// from byte 0, not kept, into command_buffer (an MTL::CommandBuffer the caller commits):
// each pass waits for fence (an MTL::Fence an earlier pass has updated) and updates it.
// No wait: params, its drive_rates and its linear buffers are read while encoding only.
// 0, or 1 with last_error set: what nlse_metal_prepare refuses, a null command buffer,
// fence or field, a field short or on another device, or a Metal failure.
NLSE_METAL_API int nlse_metal_encode(nlse_metal_step* step, const nlse_metal_run_params* params, void* field,
                                     void* command_buffer, void* fence);
