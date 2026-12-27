# Exact response and reuse in MOSAIC 0.7

All differentiations refer to the native **fixed** periodic graph in FP64.
Changing the neighbor list between structures requires rebuilding both its
signed labels and its dependence relation. A cutoff crossing has no implied
smooth derivative. The energy is a sum of site energies per supplied cell.

## Signs, images and incidence

With row cell $A$, write $B_{ij}(R)$ for the second derivative with respect to
atom $i$ in cell zero and $j$ in cell $R$. A translated local occurrence is a
pair $(i,a)$. A Hessian block between occurrences $(i,a)$ and $(j,b)$ goes
to $R=b-a$. Both signs are retained. Reciprocity is
$B_{ij}(R)=B_{ji}(-R)^T$. An edge vector is the sender at its labeled
image minus the receiver. Its displacement Jacobian has one positive and
one negative identity. For two bonds, pulling back their curvature deposits
the four endpoint blocks with signs $+,+,-,-$. Repeated atoms at distinct
images stay separate through this operation. Direct and translated derivatives
use the same incidence and ordering contract.

The cell-gauge Fourier factor is $\exp(2\pi i q\cdot R)$. The position
gauge includes the additional fractional basis displacement $f_j-f_i$.
With masses in amu the two dynamical matrices are unitarily similar.
The signed frequency is $\operatorname{sign}(\lambda)\sqrt{|\lambda|}$
for an eigenvalue in THz². Near zero compare squared values first. The
raw table is neither symmetrized nor projected onto an acoustic sum rule.
No image threshold, phase rounding or frequency clipping is introduced.

## Translation quotient and point action

Binary input coordinates are scaled to a common integer denominator.
A species-preserving period must permute every site exactly modulo the
lattice. Integer lattice arithmetic determines the quotient. The original
and primitive cells satisfy $A=W A_p$, with index $m=|\det W|$.
Write $x_i=x^p_{a_i}+b_i A_p$ with integer row $b_i$. Check every
receiver's edge **multiset** including image labels, and check equal depth.
The primitive block for $a_i,a_j$ at $r$ is lifted to the unique copy $j$
and integer $R$ solving

$$R W + b_j = r+b_i.$$

The lift checks this identity, bounds, and collisions for every nonzero
block. Energy scales by $m$, forces copy by atom, and the Hessian has
no extra factor. Masses stay on the original copies. Only mass-independent
site energies are eligible. A symmetry of the small cell is used only after
its own preflight.

For integer $W$ with $W(AA^T)W^T=AA^T$, let the Cartesian column
rotation be $Q$ with $AQ^T=WA$. A common translation may accompany the
rotation. If it maps $(i,0)$ to $(p(i),b_i)$, the action on the pair label
is $(p(i),p(j),RW+b_j-b_i)$. The block becomes $Q B_{ij}(R)Q^T$.
The code verifies graph permutations before restricting the derivative to
representatives. A root stabilizer acts on translated slots and Cartesian
directions together. The fixed space determines scalar responses. For
equivariant channels the corresponding representation acts on the other
leg. Each orbit is reconstructed exactly once with its actual multiplicity.

Metric-only programs admit metric isometries. The angular routes also
require the reviewed representation law and exact tests on the **stored**
couplings, including compiled tensors. Only certified proper sign changes
and, when allowed, a quarter turn are used. A near symmetry or a nominal
rotation property of a model family does not supply this certificate.

## Shared local derivatives

For bond $e$ and independent copies of the sender states $h_{ke}$, form

$$L_e=\sum_k a_{ke}^T m_k(r_e,h_{ke})+L_e^{\rm pair}.$$

The $a_{ke}$ are independent leaves initialized at the reverse cotangents.
One reverse derivative gives $g_e=\partial_{r_e}L_e$. Differentiating
its three Cartesian components gives the contracted geometry curvature,
message Jacobians through the duals, and contracted mixed derivatives
through the sender leaves. Summing components over bonds before each
reverse pass is valid because the private copies are independent.
Shared sender occurrences are reconnected only during transport.
For a message affine in $h$, the pure sender curvature vanishes and its
linear map is reusable. For nonlinear local updates the ordinary
second-order chain rule retains both the pulled-back local Hessian and the
cotangent-weighted curvature of every input. Mixed terms enter in both
orders. The same-site and self-image terms remain in the sum.

Packed paths group equal angular input, harmonic and output orders and
preserve coefficient offsets, parities, path normalization and multiplicity.
They contract using the operator's own angular coefficients. For scalar
field programs, distance and angle derivatives use the fixed edge and
ordered pair maps. Clamp boundaries and graph changes are preflight
conditions. The experimental two-sided contraction groups relative orbit
actions on both factors before the Cartesian scatter. Unsupported layouts
retain the full right factor. It has no automatic timing guarantee.

## Device transport and spectra

The CUDA kernels tile the same signed image sum on the **complete** support.
They fuse label lookup, component contraction and accumulation where
eligible. A quotient would change the meaning of local indices. Masking
would change the reverse objective. These transformations are kept separate.
FP64 atomic sums may change their last bits with scheduling. Geometry,
transport and host return have distinct peak allocations. The planner takes
the maximum phase estimate, adds headroom, then shrinks tiles, angular rows,
edge slabs or return chunks. Model allocations already live, the host graph,
library contexts and opaque autograd workspaces require separate headroom.

The optional spectral consumer forms the ordinary complex Fourier Hessian
on the host, checks Hermiticity, applies mass and unit factors, and obtains
ordered real eigenvalues with a small complex Hermitian warp solver or
batched cuSOLVER. It checks status and finite output. It never changes the
NumPy eigenvector route or the archive.

## Incremental objective

Stable integer identities distinguish insertion, deletion, reorder and
substitution. A complete new graph is compared to the previous one.
For each layer mark receivers of changed signed bonds or changed values,
including the residual path. Propagate over the union of old and new
dependencies. Lost and gained occurrences both matter. The affected set
$D$ contains every readout whose local energy or displacement derivatives
can change. An unchanged site outside $D$ has the same labeled computation
tree by induction from its initial attributes and incoming bonds. Isotope
edits alone affect mass weighting.

Let $T_s(D)$ denote the energy, forces and signed block sum of those roots
present in structure $s$, including all their translated input slots. After
reindexing by stable identity the new table is

$$T_{new}=T_{old}-T_{old}(D)+T_{new}(D).$$

An attached anchor remains fixed. An aggregate patch uses a scalar masked
readout with **all** incoming variables in its receptive field. A stored
root partition can instead replace individual terms and reuse unaffected
first-layer MACE derivatives. A rolling cache commits only after successful
export. A changed lattice, excessive dirty fraction or exceeded storage
bound rejects reuse before differentiation. A fallback leaves the prior
anchor intact. Numerical errors propagate. No failed partial result becomes
the next anchor.
