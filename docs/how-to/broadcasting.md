# How to scan a parameter with broadcasting

You can run multiple simulations in parallel using NumPy broadcasting, on every
backend; see [Backend Capabilities](../backends.md#backend-capabilities) for how
each runs a batch.

```python
# Propagate 10 different initial states
E_in = np.random.randn(10, NY, NX) + 1j * np.random.randn(10, NY, NX)
E_in = E_in.astype(np.complex64)  # randn draws float64
E_out = simu.out_field(E_in, L)
# E_out.shape == (10, NY, NX)

# Scan over n2 values, same initial state for each
field = np.exp(-(simu.XX**2 + simu.YY**2) / waist**2).astype(np.complex64)
simu.n2 = np.linspace(-2e-9, -1e-9, 5).reshape(5, 1, 1)
E_in = np.broadcast_to(field, (5, NY, NX)).copy()
E_out = simu.out_field(E_in, L)

# Grid search over two parameters
N_n2, N_alpha = 5, 3
simu.n2 = np.linspace(-2e-9, -1e-9, N_n2).reshape(N_n2, 1, 1, 1)
simu.alpha = np.linspace(0, 20, N_alpha).reshape(1, N_alpha, 1, 1)
E_in = np.broadcast_to(field, (N_n2, N_alpha, NY, NX)).copy()
E_out = simu.out_field(E_in, L)
```

Array shapes must follow NumPy [broadcasting rules](https://numpy.org/doc/stable/user/basics.broadcasting.html).

:::{note}
The batch axes come first and the grid axes last, so a scan over two
parameters on a 2D grid is a four-dimensional array. Memory is the limit:
every simulation in the batch holds its own field.
:::

## A worked example: noisy realizations and a power scan

Now let's say you would want to simulate several realizations of this turbulent regime, or explore it for different initial velocities. 

You could use a `for` loop of course, but this would not optimally use the GPU since a single realization does not saturate the compute bandwidth.

The solution is to propagate a *tensor* of size $N_{real} \times N_y \times N_x$.

```python
# Create the noise for the inital state
N_real = 4
noise = np.random.normal(size=(N_real, N, N), scale=1e-3)
```

In order for the computation to "work", the dimensions must be compatible i.e **broadcastable**.

This means that the last dimensions must match. This is intricately linked to the fact that arrays are stored in **row-major** (C) order, i.e. the fast axis is the last one.

```python
# use broadcasting to add the noise to the field
# noise is float64: cast back, or the sum is complex128
E_noisy = (E + noise).astype(np.complex64)
```

```python
E_out = simu.out_field(E_noisy, L, plot=False, verbose=False)
fig, ax = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
for j in range(N_real):
    ax[0, j].imshow(np.abs(E_out[j]) ** 2)
    ax[1, j].imshow(np.angle(E_out[j]), cmap="twilight_shifted")
    ax[0, j].set_title(f"Intensity of realization {j + 1}")
    ax[1, j].set_title(f"Phase of realization {j + 1}")
plt.show()
```

This broadcasting mechanism holds for all the physical parameters of the simulation except for the parameters involved in the spatial grid (`window`,`NX`, `NY`).

For instance if you want to simulate for different powers, you can set the `power` attribute to a $N_{powers}$ array as follows:

```python
# powers from 100mW to 1W
powers = np.linspace(100e-3, 1, 4)
simu.power = powers
E_out = simu.out_field(E_noisy, L, plot=False, verbose=False)
fig, ax = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
for j in range(N_real):
    ax[0, j].imshow(np.abs(E_out[j]) ** 2)
    ax[1, j].imshow(np.angle(E_out[j]), cmap="twilight_shifted")
    ax[0, j].set_title(f"Intensity of realization {j + 1}")
    ax[1, j].set_title(f"Phase of realization {j + 1}")
plt.show()
```

This continues the [tutorial](../nlse_tutorial.ipynb): `simu`, `E`, `N` and
`L` are its objects.
