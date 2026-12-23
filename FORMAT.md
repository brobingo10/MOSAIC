# MOSAIC harmonic IFC contract · version 1

The unit of exchange is a force-constant block for **one ordered pair of sites and one relative lattice translation**. A model adapter owns differentiation. The common solver owns phases, masses, units and diagonalization. Consumers can use the stored table without the model.

## Coordinates and derivative

Rows of \(A\) are direct lattice vectors in Å. Atom \(i\) in integer cell \(T\) has Cartesian position \(x_i+TA\). The atomic basis and origin are exactly those in the supplied cell. With displacements \(u\) at fixed lattice,

\[
 \Phi_{i\alpha,j\beta}(R) =
 \frac{\partial^2 E}{\partial u_{i\alpha}(0)\,\partial u_{j\beta}(R)}
 = -\frac{\partial F_{i\alpha}(0)}{\partial u_{j\beta}(R)} .
\]

The infinite-crystal derivative includes every translated site energy whose support contains the pair. No energy-per-atom or supercell-size divisor enters. For a local contribution with inputs \((i,T_i),(j,T_j)\), accumulate at \(R=T_j-T_i\). A single-cell periodic Hessian already summed over images generally cannot be converted back.

## Python interface

Every adapter implements `build(crystal: mosaic.Crystal) -> mosaic.IFCs`. Use `mosaic.calculate(atoms, backend)` to check the returned cell, positions, numbers and masses against the input. A dense backend can call `IFCs(crystal, R, B, metadata, forces)`. A block-based backend can instead call

```python
fc = IFCs.from_blocks(crystal, records, metadata=provenance, forces=forces)
```

Each record is `(i, j, (Rx, Ry, Rz), block)` with zero-based atom indices and a 3 × 3 real matrix. Supply each accumulated block once, including reciprocal partners. Absent entries mean zero. `fc.iter_blocks()` skips literal zeros without a magnitude cutoff. Internally version 1 materializes a dense array per translation. This limits the size of sparse systems it can serve.

Metadata is a JSON object. For research comparisons include the potential identifier and weight digest, precision, implementation revision, derivative convention, cutoff and any approximation. Provide `forces` in the same ordering whenever available. The format validates shapes, finiteness and reciprocity. It cannot certify that a producer included all physical terms.

## On disk

Use `fc.save(filename)` and `IFCs.load(filename)`. The compressed NPZ contains only numerical arrays and Unicode strings. Consumers can also use `numpy.load(..., allow_pickle=False)`. Let \(n\) be the input atom count, \(d=3n\) and \(T\) the number of stored lattice translations.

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

Every shift has its inverse. The reader rejects a maximum component discrepancy above \(10^{-8}\) eV/Å² in \(B(R)-B(-R)^T\). It reports the maximum absolute component of \(\sum_{R,j}\Phi_{i\alpha,j\beta}(R)\) as `asr_eV_A2`. It never redistributes this error into onsite terms.

## Fourier conventions

For fractional reciprocal coordinates \(q\) relative to the input lattice,

\[
 H(q) = \sum_R B(R)\exp(+2\pi i q\cdot R), \qquad
 D(q) = c^2 M^{-1/2}H(q)M^{-1/2}, \qquad c=15.633302.
\]

Each atomic mass repeats three times in \(M\). The factor matches Worker 20. `hessian` returns eV/Å² and `dynamical_matrix` returns THz². The sorted signed frequencies are \(\mathrm{sign}(\lambda)\sqrt{|\lambda|}\) in THz. The columns of the mode matrix are orthonormal in mass-weighted coordinates. Multiply by \(M^{-1/2}\) for relative Cartesian displacements.

The default cell gauge phases only \(R\). In the position gauge, the phase includes \(R+s_j-s_i\), with \(s_i=x_iA^{-1}\). Thus \(H_{\rm pos}=P^\dagger H_{\rm cell}P\), with \(P_i=\exp(2\pi i q\cdot s_i)I_3\). Moving basis atom \(i\) by \(L_iA\) relabels the same physical pair to \(R'=R+L_i-L_j\). This preserves the position-gauge matrix. A wrong phase sign can preserve every sorted eigenvalue, so compare complex matrices too.

\(q\) may have shape `(3,)` or `(...,3)`. Corresponding leading dimensions are preserved. Mesh points use \((a/N_x,b/N_y,c/N_z)\) with nonnegative indices and z varying fastest. `mesh_frequencies` returns a flat \((N_xN_yN_z,3n)\) table.

## Adding a model

For [LocalModel](mosaic/local.py), expose geometry-independent embeddings and deterministic, twice differentiable PyTorch steps. Each step receives the center state, all incoming neighbor states and Cartesian bond vectors pointing **from center to neighbor**. Return a new feature vector, ending in one site energy in eV. Use a common finite cutoff and FP64 on CPU. Keep species information in the features if later layers need it.

The generic and specialized implementations use the same chain rule. For local update \(y=f(z)\), periodic energy adjoint \(\bar y\), and image-resolved input Jacobian \(U=\partial z/\partial u\), add \(U^T \nabla_z^2(\bar y^T f) U\) with the adjoint held fixed. Propagate \(f'(z)U\) to the next layer. Merge repeated paths to the same input image before pairing. TACE uses its own edge-vector orientation and maps an incoming shift \(S\) to the sender in cell \(-S\).

Before accepting an adapter, compare forces and all labelled blocks to independent full-energy derivatives in a small cell with a verified one-to-one image map. Check generic waves, near Γ, reciprocal translations, wrapping and a deliberate phase reversal. Repeat on a three-dimensional graph. Distinguish a model with unrepresented global or long-range terms from one fully supported by these local operations.
