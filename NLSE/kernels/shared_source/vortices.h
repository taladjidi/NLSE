// plaquette_vortices (NLSE/vortices.py) for OpenCL C, CUDA and Metal:
// templating.vortices_source defines each dialect's words, and the list's
// columns (VORTEX_PLANE ...) and width from kernels/vortices.py. The C++ of
// native/cpu/vortices.cpp computes the same windings and mask.

// The winding the edge a -> b adds about 0: +1 up across the positive real
// axis, -1 down, from two products compared, never subtracted (no fused
// multiply-add changes it); over a closed path, the sum of arg(b / a) over 2 pi.
// shortcut: products underflow below |A| ~ 1e-19 at complex64 (no winding found); rescale the field if it is that small
DEVICE int vortex_crossing({{FP2_TYPE}} a, {{FP2_TYPE}} b) {
    if (a.y <= 0 && b.y > 0 && a.x * b.y > a.y * b.x) {
        return 1;
    } else if (b.y <= 0 && a.y > 0 && a.x * b.y < a.y * b.x) {
        return -1;
    } else {
        return 0;
    }
}

// Plaquette `id` of a stack of rows x cols planes: its plane, its first
// corner (r, c), and the winding of (r, c) -> (r, c + 1) -> (r + 1, c + 1) ->
// (r + 1, c) -> (r, c), periodic; counter-clockwise in (x, y), the row
// being y. A winding is kept where |A|^2 summed over the 2 half_rows x 2
// half_cols box centred on the plaquette (rows r - half_rows + 1 ... r +
// half_rows, periodic) reaches its plane's threshold; a threshold <= 0 keeps
// every one unread. Each kept winding takes the next slot of count and, if
// the slot is under capacity, is written there, its four corners in path
// order at corners[VORTEX_CORNER_VALUES slot ...]: count ends at the true number.
DEVICE void vortex_plaquette(
    GLOBAL const {{FP2_TYPE}} *A,
    GLOBAL const {{FP_TYPE}} *threshold,
    VORTEX_COUNT count,
    VORTEX_FOUND found,
    VORTEX_CORNERS corners,
    int rows, int cols, int half_rows, int half_cols, int capacity, INDEX id
) {
    INDEX plane_size = (INDEX)rows * cols;
    int plane = (int)(id / plane_size);
    int plaquette = (int)(id - (INDEX)plane * plane_size);
    int r = plaquette / cols, c = plaquette - r * cols;
    int below = r + 1 == rows ? 0 : r + 1, right = c + 1 == cols ? 0 : c + 1;
    GLOBAL const {{FP2_TYPE}} *P = A + (INDEX)plane * plane_size;
    {{FP2_TYPE}} a = P[r * cols + c], b = P[r * cols + right];
    {{FP2_TYPE}} d = P[below * cols + right], e = P[below * cols + c];
    int winding = vortex_crossing(a, b) + vortex_crossing(b, d) +
                  vortex_crossing(d, e) + vortex_crossing(e, a);
    if (winding == 0) {
        return;
    }
    {{FP_TYPE}} least = threshold[plane];
    if (!(least <= 0)) {  // NaN masks all
        {{FP_TYPE}} sum = 0;
        int row = r + 1 - half_rows, first = c + 1 - half_cols;
        row += row < 0 ? rows : 0;
        first += first < 0 ? cols : 0;
        for (int i = 0; i < 2 * half_rows && !(sum >= least); ++i) {
            for (int j = 0, col = first; j < 2 * half_cols; ++j) {
                {{FP2_TYPE}} v = P[row * cols + col];
                sum += v.x * v.x + v.y * v.y;
                col = col + 1 == cols ? 0 : col + 1;
            }
            row = row + 1 == rows ? 0 : row + 1;
        }
        if (!(sum >= least)) {
            return;  // NaN too
        }
    }
    unsigned int slot = VORTEX_RESERVE(count);
    if (slot < (unsigned int)capacity) {
        VORTEX_STORE(found, VORTEX_COLUMNS * (INDEX)slot + VORTEX_PLANE, plane);
        VORTEX_STORE(found, VORTEX_COLUMNS * (INDEX)slot + VORTEX_PLAQUETTE, plaquette);
        VORTEX_STORE(found, VORTEX_COLUMNS * (INDEX)slot + VORTEX_CHARGE, winding);
        VORTEX_CORNER(corners, VORTEX_CORNER_VALUES * (INDEX)slot, a);
        VORTEX_CORNER(corners, VORTEX_CORNER_VALUES * (INDEX)slot + 1, b);
        VORTEX_CORNER(corners, VORTEX_CORNER_VALUES * (INDEX)slot + 2, d);
        VORTEX_CORNER(corners, VORTEX_CORNER_VALUES * (INDEX)slot + 3, e);
    }
}

// The kernel, one item per plaquette of the stack (plaquettes of them):
// Metal's signature is MLX's (mlx_kernels.VORTICES_BODY).
#ifdef KERNEL
KERNEL plaquette_vortices(
    GLOBAL const {{FP2_TYPE}} *A,
    GLOBAL const {{FP_TYPE}} *threshold,
    VORTEX_COUNT count,
    VORTEX_FOUND found,
    VORTEX_CORNERS corners,
    const int rows,
    const int cols,
    const int half_rows,
    const int half_cols,
    const int capacity,
    const INDEX plaquettes
) {
    INDEX id = GLOBAL_ID;
    if (id < plaquettes) {
        vortex_plaquette(A, threshold, count, found, corners, rows, cols, half_rows,
                         half_cols, capacity, id);
    }
}
#endif
