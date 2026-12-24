# MOSAIC harmonic IFC contract · version 1

The unit of exchange is a force-constant block for **one ordered pair of sites and one relative lattice translation**. A model adapter owns differentiation. The common solver owns phases, masses, units and diagonalization. Consumers can use the stored table without the model.

## Coordinates and derivative

Rows of $A$ are direct lattice vectors in Å. Atom $i$ in integer cell $T$ has Cartesian position $x_i+TA$. The atomic basis and origin are exactly those in the supplied cell. With displacements $u$ at fixed lattice,

$$
 \Phi_{i\alpha,j\beta}(R) =
 \frac{\partial^2 E}{\partial u_{i\alpha}(0)\,\partial u_{j\beta}(R)}
 = -\frac{\partial F_{i\alpha}(0)}{\partial u_{j\beta}(R)} .
$$

The infinite-crystal derivative includes every translated site energy whose support contains the pair. No energy-per-atom or supercell-size divisor enters. For a local contribution with inputs $(i,T_i),(j,T_j)$, accumulate at $R=T_j-T_i$. A single-cell periodic Hessian already summed over images generally cannot be converted back.

## Python interface

Every adapter implements `build(crystal: mosaic.Crystal) -> mosaic.IFCs`. Use `mosaic.calculate(atoms, backend)` to check the returned cell, positions, numbers and masses against the input. A dense backend can call `IFCs(crystal, R, B, metadata, forces)`. For example, this NumPy-only round trip reconstructs a table from its individual blocks.

```python
from mosaic import IFCs

original = IFCs.load("examples/la.mace.ifc.npz")
fc = IFCs.from_blocks(
    original.crystal, original.iter_blocks(), metadata=original.metadata, forces=original.forces
)
```

Each record is `(i, j, (Rx, Ry, Rz), block)` with zero-based atom indices and a 3 × 3 real matrix. Supply each accumulated block once, including reciprocal partners. Absent entries mean zero. `fc.iter_blocks()` skips literal zeros without a magnitude cutoff. Internally version 1 materializes a dense array per translation. This limits the size of sparse systems it can serve.

Metadata is a JSON object. For research comparisons include the potential identifier and weight digest, precision, implementation revision, derivative convention, cutoff and any approximation. Provide `forces` in the same ordering whenever available. The format validates shapes, finiteness and reciprocity. It cannot certify that a producer included all physical terms.

## On disk

Use `fc.save(filename)` and `IFCs.load(filename)`. The compressed NPZ contains only numerical arrays and Unicode strings. Consumers can also use `numpy.load(..., allow_pickle=False)`. Let $n$ be the input atom count, $d=3n$ and $T$ the number of stored lattice translations.

| Key | Type and shape | Meaning |
|---|---|---|
| `format` | scalar string | `mosaic.ifc/1` |
| `cell` | float64 (3,3) | Direct lattice rows in Å |
| `positions` | float64 (n,3) | Unwrapped input Cartesian positions in Å |
| `numbers` | int64 (n,) | Atomic numbers |
| `masses` | float64 (n,) | Positive masses in amu, including isotope choices |
| `R` | int64 (T,3) | Unique integer translations, sorted lexicographically |
| `B` | float64 (T,d,d) | Cartesian IFCs in eV/Å², with row 3i+α and column 3j+β |
| `metadata` | scalar string | JSON object for provenance |
| `forces` | optional float64 (n,3) | Cartesian forces in eV/Å |

Every shift has its inverse. The reader rejects a maximum component discrepancy above $10^{-8}$ eV/Å² in $B(R)-B(-R)^T$. It reports the maximum absolute component of $\sum_{R,j}\Phi_{i\alpha,j\beta}(R)$ as `asr_eV_A2`. It never redistributes this error into onsite terms.

## Fourier conventions

For fractional reciprocal coordinates $q$ relative to the input lattice,

$$
 H(q) = \sum_R B(R)\exp(+2\pi i q\cdot R), \qquad
 D(q) = c^2 M^{-1/2}H(q)M^{-1/2}, \qquad c=15.633302.
$$

Each atomic mass repeats three times in $M$. The conversion factor is fixed by the original MOSAIC data convention. `hessian` returns eV/Å² and `dynamical_matrix` returns THz². The sorted signed frequencies are $\mathrm{sign}(\lambda)\sqrt{|\lambda|}$ in THz. The columns of the mode matrix are orthonormal in mass-weighted coordinates. Multiply by $M^{-1/2}$ for relative Cartesian displacements.

The default cell gauge phases only $R$. In the position gauge, the phase includes $R+s_j-s_i$, with $s_i=x_iA^{-1}$. Thus $H_{\rm pos}=P^\dagger H_{\rm cell}P$, with $P_i=\exp(2\pi i q\cdot s_i)I_3$. Moving basis atom $i$ by $L_iA$ relabels the same physical pair to $R'=R+L_i-L_j$. This preserves the position-gauge matrix. A wrong phase sign can preserve every sorted eigenvalue, so compare complex matrices too.

$q$ may have shape `(3,)` or `(...,3)`. Corresponding leading dimensions are preserved. Mesh points use $(a/N_x,b/N_y,c/N_z)$ with nonnegative indices and z varying fastest. `mesh_frequencies` returns a flat $(N_xN_yN_z,3n)$ table.

## Adding a model

For [LocalModel](mosaic/local.py), expose geometry-independent embeddings and deterministic, twice differentiable PyTorch steps. Each step receives the center state, all incoming neighbor states and Cartesian bond vectors pointing **from center to neighbor**. Return a new feature vector, ending in one site energy in eV. Use a common finite cutoff and FP64 on CPU. Keep species information in the features if later layers need it.

The generic and specialized implementations use the same chain rule. For local update $y=f(z)$, periodic energy adjoint $\bar y$, and image-resolved input Jacobian $U=\partial z/\partial u$, add $U^T \nabla_z^2(\bar y^T f) U$ with the adjoint held fixed. Propagate $f'(z)U$ to the next layer. Merge repeated paths to the same input image before pairing. TACE uses its own edge-vector orientation and maps an incoming shift $S$ to the sender in cell $-S$.

Before accepting an adapter, compare forces and all labelled blocks to independent full-energy derivatives in a small cell with a verified one-to-one image map. Check generic waves, near Γ, reciprocal translations, wrapping and a deliberate phase reversal. Repeat on a three-dimensional graph. Distinguish a model with unrepresented global or long-range terms from one fully supported by these local operations.

## Shared construction in 0.4

The solver and version 1 file layout remain unchanged. To select a trained adapter, call `load_backend(name, checkpoint, **options)` and pass the result to `calculate`. For a single build, `calculate(atoms, name, checkpoint=..., **options)` does both. `plan` accepts a trained backend or name. Third-party objects still only need `build`.

1. [Support](mosaic/_support.py) takes arrays of senders, receivers and shifts plus the actual network depth. A shift S places the receiver relative to the sender. Its sender input at the receiver therefore has label −S. `gather` maps each incoming feature's old labels to the merged receiver support. The center keeps its previous prefix. `pairs` supplies additive indices into the translation-difference table.
2. [Projected derivatives](mosaic/_response.py) implement the local second variation for PyTorch receiver functions. `LocalModel`, MACE, NequIP and SevenNet share this code. At each layer the routine holds lower-layer tangents fixed, differentiates with respect to image displacements and an independent adjoint, and streams Cartesian rows into the accumulator. The public `LocalModel` callback receives sender-minus-center vectors. MACE passes their negatives to its spherical harmonics. [NequIP](mosaic/nequip.py) and [SevenNet](mosaic/sevennet.py) use the vectors directly. Their native edge lists place the center first and apply a shift to the neighbor. The adapters negate that shift once when constructing `Support`.
3. [ImageAccumulator](mosaic/_images.py) scatters ordered rows into a common FP64 grid. The default retains unsymmetrized derivatives. The specialized TACE implementation encodes some cross terms once with doubled coefficients. It explicitly requests polarization of this quadratic form when finishing the grid. This is specific to the representation of those terms. Neither path enforces the acoustic sum rule.
4. `IFCs` validates the completed result, supplies all phases and mass factors, and writes the same archive for every backend. Keep model identifiers, hashes and precision settings with the table. [The independent validation protocol](validation/README.md) applies equally to new adapters.

### Contract for trained local energy networks

[TrainedBackend](mosaic/_trained.py) owns model preparation, element coverage, graph construction, provenance and the call into the shared derivative engine. A subclass validates the entire energy path, sets the map from atomic numbers to model indices, the cutoff and the number of one-hop interactions. An optional ordered cutoff table is indexed by central and neighboring atomic numbers. The cutoff check is per edge, before converting the native edge orientation.

`_inputs(types)` returns constant initial features and a callable `step(k, sites, state, vectors)`. Layer numbers start at 1. Row 0 of `sites` and `state` is the receiver. Each following row represents one incoming sender image, including repeated basis indices. Bond row e connects the receiver to feature row e + 1. For zero incoming edges, the native step receives one site and a (0, 3) bond array. The state of such a site can still supply messages to other receivers. Only the receiver state is advanced. Intermediate widths can change, and the final output must contain one scalar in eV. Every bond-dependent term enters at the layer where the native model uses it. An adapter must account for any residual path, normalization, energy offsets, pair terms and selection of a head or modality.

`describe()` records the selected architecture, SHA-256 and its kind, number of interactions, supported elements, model type indices, cutoff in Å and model-specific selections. Builds also record package versions, precision, device, support counts, primitive energy and forces. The solver never imports a trained model. [Validation](mosaic/validation.py) builds the native reference with a separate neighbor enumeration and requires unique residues for all possible image labels.

For a model file, the digest is the SHA-256 of the original bytes (`sha256_kind="file"`, also the interpretation of older archives without this field). For `model=` the digest identifies the unpromoted named tensor state (`sha256_kind="state_dict"`). In sorted key order, each entry contributes compact JSON `[key, torch_dtype_string, dimensions]`, a zero byte and the contiguous tensor bytes in machine order. This identifies the weights and buffers. Keep non-tensor model configuration separately. The independent comparison also checks the original energy and image labels.

## Exact operations in v0.5.0

### Batched Cartesian rows

Let a receiver have s reachable images and projected output y(u), where the 3s entries of u are independent image coordinates. For the fixed downstream adjoint a, define g = ∂(aᵀy)/∂u. Hold the numerical value of a fixed while differentiating in u. For a nonterminal step give a a separate gradient input so the same backward operation also returns the propagated first derivative.

For each Cartesian unit vector eᵢ, a vector-Jacobian product gives

```text
eᵢᵀ ∂g/∂u = row i of the contracted second variation
eᵢᵀ ∂g/∂a = (∂y/∂uᵢ)ᵀ
```

[`_batched_contract`](mosaic/_response.py) applies the same calculation to a slab of unit vectors using PyTorch vmap. The final step omits the unused derivative in a. A zero-valued differentiable term handles constant and affine maps. The row offsets span every left coordinate once. Every slab retains all right coordinates. The original ordered scatter still uses the column translation minus the row translation. No pair or mixed term is pruned.

For b image sites in one slab the FP64 seeds alone occupy 72bs bytes. The returned curvature rows have the same logical size. Memory also includes propagated tangents, saved backward state and accumulator storage. The `row_batch` metadata records the requested count. `row_engine` is `vmap` only on the opt-in path. Both fields are optional under `mosaic.ifc/1`.

### Fourier storage and mass weighting

For Q wave vectors, T lattice translations and d = 3n, let P be the Q by T complex positive-phase matrix and B the real T by d² table. The implementation evaluates

```text
H.real = contiguous(P.real) @ B
H.imag = contiguous(P.imag) @ B
```

The real products use all columns of B, including unequal reciprocal partners. No Hermitian replacement is made. The complex argument buffer can hold its own elementwise exponential because every output uses just that element. One packed operand at a time needs 8QT bytes, plus temporary results and any BLAS workspace. The output remains complex128. The position gauge still uses the original unreduced wave vector. Row and column mass factors scale a fresh Hessian in the same order as before. The stored IFC arrays remain read-only. Summation order can change floating-point rounding.

## Bond derivatives for MACE-OMAT

The optional [implementation](mosaic/_omat.py) applies to the pinned two-layer MACE-OMAT-0-medium default head. It reuses the generic ordered support and image addresses. The graph must be differentiable and each receiver must have an incoming bond. The ordinary MACE implementation handles other supported configurations. The file digest, model layouts and pinned dependencies fix the operator being differentiated. Keep the loaded model in its original evaluation state. The guard checks module identity, hooks and ordinary parameter or buffer mutations via tensor version counters. It cannot certify arbitrary Python monkey patches or writes through raw storage.

**Edge and site derivatives.** For a directed bond from $j$ to $i$, use the original radial embedding, cutoff and spherical harmonics. The message at fixed geometry is linear in the transformed sender state, $m_e=M_e(r_e)h_j$. For an arbitrary displacement direction, its tangent is $M_e\dot h_j+J_e\dot r_e$. Holding the output adjoint fixed gives the local second variation

$$
\dot r_e^T K_e \dot r_e + 2\dot r_e^T B_e \dot h_j.
$$

Here $K_e$ includes the pure geometry curvature from the message, density and applicable pair repulsion. $B_e$ couples bond coordinates to the sender state. The first layer has constant elemental inputs. At the second layer scatter the mixed term into both endpoints with opposite signs. Keep a separate position for every reachable image of the sender. No sender–sender curvature occurs within the linear message. Cross terms through the receiver's nonlinear operations remain essential.

**Normalization.** Let $m$ be the linearly projected sum and $d=1+\sum_e\rho_e$ the density denominator. Twice differentiating $dz=m$ for $z=m/d$ gives

$$
\dot z=(\dot m-z\dot d)/d,\qquad
\ddot z=(\ddot m-z\ddot d)/d-2\dot d\dot z/d.
$$

The independent edge derivatives supply the first two second derivatives. The final mixed term enters the site quadratic form. Both readouts, species-dependent linear maps, residuals, scale, shift and reference energies retain the native conventions.

**Polynomial terms.** Contracting a fixed one-hot species input selects an exact linear map. Symmetrizing only the repeated feature slots leaves the polynomial unchanged. For each output write $P(x)=Lx+Q[x,x]+C[x,x,x]$. Its Jacobian is $L+2Q[x,\cdot]+3C[x,x,\cdot]$ and half its Hessian is $Q+3C[x,\cdot,\cdot]$. The implementation contracts one cubic argument before expanding the remaining pair, restores both orientations and uses the complete contracted Hessian. All weights and buffers retain their stored values promoted to FP64.

**Assembly and execution.** Primitive forward and reverse passes give the energy, forces and adjoints. CPU batches the independent Cartesian bond directions and evaluates the full last readout Hessian. CUDA uses serial directions, grouped angular maps and the diagonal activation curvature between the readout's linear maps. Its first derivative and an independent nonconstant Hessian action are checked at each build. Sender transport batches 128 image slots on CPU and 64 on CUDA. The separate `tile` setting bounds the pair products. The mixed density column retains both orientations in cross tiles. The reciprocal transpose average converts a quadratic form to its bilinear Hessian, with doubled off-diagonal contributions. No acoustic projection, magnitude cutoff or finite displacement is used.

The output uses the existing archive convention. A requested specialization records `mace_engine` and, on fallback, `mace_fallback`. Changed FP64 summation order can change the last digits. Numerical agreement with the designated energy model does not establish agreement with experiment.
