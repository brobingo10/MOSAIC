# Image-resolved force constants from fitted MACE, NequIP, SevenNet and TACE models

**MOSAIC v0.4.0 · Numerical study · 23 December 2026**

This report records the original v0.4.0 study. See the [v0.5.0 comparison](PERFORMANCE.md) and [release notes](RELEASE.md) for subsequent implementation and timing changes.

## Abstract

MOSAIC builds image-resolved harmonic interatomic force constants (IFCs) for user-trained MACE, NequIP and SevenNet models. Each adapter obtains its local interaction sequence and type mapping from the model. A common second-derivative calculation preserves lattice translations through nonlinear message passing. TACE retains its specialized, pinned OAM-L path. All four produce the same phonon-solver input.

We resolved **13,486 ordered 3 × 3 blocks** in 31 combinations of model, energy selection and structure by differentiating the complete native energies in independent periodic repeats. The three general adapters account for 13,281 blocks. The largest absolute error in any resolved component was **4.99e−13 eV/Å²**, below the 1e−8 target. Three new Si–C fits test unseen weights, including derivatives measured before export. The [reproduction guide](validation/README.md) and [saved native rows](validation/results/) allow independent checking.

| Backend | Resolved cases | Ordered blocks | Max component error (eV/Å²) |
|---|---:|---:|---:|
| MACE | 9 | 4,619 | 1.99e−13 |
| NequIP | 10 | 5,121 | 2.00e−13 |
| SevenNet | 10 | 3,541 | 4.99e−13 |
| TACE-OAM-L | 2 | 205 | 2.00e−13 |

These comparisons concern differentiation of the specified potentials at fixed geometry. The test cells include deliberately distorted structures. The results do not establish predictive accuracy for materials, phonon stability or a speed advantage.

## 1. What must survive differentiation

With lattice rows $A$, the unwrapped site $i$ in cell $T$ lies at $x_i+TA$. The desired block and Cartesian Fourier matrix are

$$
\Phi_{i\alpha,j\beta}(R)=
\frac{\partial^2 E}{\partial u_{i\alpha}(0)\,\partial u_{j\beta}(R)},
\qquad
H(q)=\sum_R \Phi(R)e^{2\pi\mathrm{i} q\cdot R}.
$$

Here $E$ denotes the sum of translated site energies. Only finitely many terms involve a given pair. Waves $q$ are fractional reciprocal coordinates. A calculation that identifies all copies of each basis atom before taking second derivatives gives $H(0)$. A periodic repeat gives sums over congruent translations. In either case, arbitrary phases generally cannot be reconstructed from the sums.

The one-site Cu chain provides a direct test. Every neighbor is a periodic copy of Cu, so a primitive displacement translates the entire system and $H(0)$ vanishes. MACE-OMAT, TACE-OAM-L, NequIP-OAM-L and SevenNet-0 give 17, 41, 49 and 41 nonzero ordered image blocks, respectively. Replacing their responses by the Γ matrix produces maximum errors of 2.56, 2.67, 3.26 and 3.35 eV/Å² over the five test waves. In NequIP-OAM-L, six layers and second-neighbor self-images give a maximum input separation of 24 chain cells.

![Cu chain force constants by image separation and Cartesian response against direct energy derivatives](validation/results/chain.png)

**Figure 1.** Panel A shows positive separations and the onsite block. Reciprocal partners have the same maximum magnitude. Panel B compares MOSAIC Fourier sums (lines) with discrete transforms of native total-energy Hessian rows (open symbols) at the repeat's commensurate waves. Both axes in panel B refer to the original one-atom basis. The chain is slightly tilted, so the plotted component is Cartesian $xx$. The tiny farthest blocks show the extent of the graph calculation. The absolute tolerance does not establish relative accuracy in that tail.

## 2. Shared mathematical operations

### Image support

An edge $j\to i$ has vector $x_i-x_j+S_e A$. In the receiver frame its sender lives at $-S_e$. Starting with $I_i^0=\{(i,0)\}$, form

$$
I_i^k=I_i^{k-1}\cup
\bigcup_{e:j\to i}\{(a,T-S_e):(a,T)\in I_j^{k-1}\}.
$$

The union merges paths that refer to the same displaced input. Different images of one atom stay distinct. The old receiver support remains a prefix for residual connections. A site energy after $L$ layers depends on at most $L$-hop inputs. Two such inputs may be $2L$ hops apart. A one-edge cutoff on the final IFCs would discard allowed contributions.

### Local second variation

For a receiver operation $y=f(z)$, let $U$ be the Jacobian of its input slots with respect to independent Cartesian image displacements. At the periodic base structure the downstream energy adjoint $a=\partial E/\partial y$ is identical for every translated copy. One periodic reverse pass gives these coefficients and the forces.

Applying the chain rule twice yields a term linear in the second variation of the inputs, plus a term quadratic in their first variations. Passing the linear term backward produces the adjoint of the preceding operation. Summing the remaining local contributions gives the complete energy curvature because the initial Cartesian coordinates are affine and the initial embeddings are fixed. Each receiver contributes

$$
K=U^\mathsf{T}\nabla_z^2(a^\mathsf{T}f)U,
\qquad J_{\mathrm{next}}=f'(z)U.
$$

The [generic PyTorch implementation](mosaic/_response.py) constructs $z+Uu$ at $u=0$. Earlier tangents are detached. Differentiating $g=\nabla_u[a^\mathsf{T}f(z+Uu)]$ with respect to $u$ gives $K$. Differentiating the same $g$ with respect to an independent copy of $a$ gives $J_{\mathrm{next}}^\mathsf{T}$. This computes curvature in Cartesian image coordinates without a dense Hessian over all neural feature slots. The local adjoint stays fixed during the $u$ derivative, preventing double counting.

### Translation and accumulation

A Cartesian subblock connecting $(a,T_a)$ and $(b,T_b)$ contributes to $\Phi_{ab}(T_b-T_a)$. Translating its center by $-T_a$ places the first input at the origin. This accounts for every translated energy center once, with no repeat-size factor. [Support](mosaic/_support.py) and [ImageAccumulator](mosaic/_images.py) implement the same operation for all four trained backends. No magnitude threshold, minimum-image selection or onsite sum-rule repair is applied.

## 3. How the architectures differ

### Which weights are compatible?

For the three general adapters the invariant is a differentiable, finite-range sum of scalar site energies whose inputs are fixed atom types and relative Cartesian vectors. The checkpoint supplies its type order, cutoff, number and width of layers, normalization, readout and energy selection. A file digest identifies the data and controls whether the file may be deserialized. It plays no role in calculating a tensor product, selecting an image range or evaluating energy.

[TrainedBackend](mosaic/_trained.py) prepares the promoted network and graph, passes a receiver function to the [common second-variation code](mosaic/_response.py) and records the selections with each archive. The adapters compute their own native embeddings and energy updates. The repeated-cell oracles have no dependency on these updates. TACE-OAM-L keeps its existing fixed model and specialized kernels.

* **MACE.** Local `MACE` and `ScaleShiftMACE` use the stored interaction, product and readout modules. A scalar state component accumulates any early readouts. The final layer applies the selected energy head. This covers models with one readout and models with one per interaction. The implementation checks the number of reference-energy rows against the head names. For older single-head exports it can infer a single default head.
* **NequIP.** A checkpoint can reconstruct a Lightning evaluation model or provide an eager package. The model key identifies the network. A chemical-symbol map fixes the type indices. The adapter inspects the embedding, edge basis, contiguous convolution sequence and atomic energy reduction. A type-dependent cutoff matrix is ordered by receiver and sender. A smaller cutoff on one direction can remove an edge without removing the reverse edge. The scalar readout can include per-type scaling, shifts and ZBL.
* **SevenNet.** The [adapter](mosaic/sevennet.py) applies one native self-connection, two self-interaction maps, a tensor-product convolution and an equivariant gate at each layer in the original order. It handles linear and fully connected readouts with global, per-element or per-modality rescaling. Modality is fixed in every layer that consumes it. The checkpoint builder applies any version conversion once. For accelerated training formats, SevenNet's conversion supplies a native e3nn network. Every nonempty fitted parameter must be present and match its source values after reshaping. We tested this path on [SevenNet-Omni](https://github.com/MDIL-SNU/SevenNet/releases/tag/v0.12.0.cp) and [Omni-i12](https://github.com/MDIL-SNU/SevenNet/releases/tag/v0.12.1.cp), both trained with FlashTP.
* **Live models.** A caller can give MOSAIC the already constructed native network. A private copy allows continued training of the original object. An archive records a digest of named tensors for this input and a file digest for file inputs. The two identifiers have different meanings. Neither suffices to establish correctness of a model without its configuration and derivative tests.

Supported model files must be loadable by the tested upstream runtime. Unknown energy terms, global responses, fused kernels without a validated native representation, inference-only compiled files and extra conditioning fields fall outside the implemented local decompositions. The API requires eV and Å. Within these architectures the code makes no assumption about fitted parameter values or training chemistry. Other model families in the same packages can use different energy functions and need separate checks.

### Reference model implementations

| Operation | MACE-OMAT-0-medium | TACE-OAM-L | NequIP-OAM-S, M, L | SevenNet-0 (July) |
|---|---|---|---| --- |
| Graph | 6 Å, two interactions | 6 Å, five interactions | 4.5 Å and two layers for S, 6 Å and four or six layers for M or L | 5 Å, five interactions |
| Receiver evaluation | Original MACE modules on a receiver and distinct sender slots | Existing factorization of the pinned TACE modules | Native gated equivariant convolutions on the incoming edges | E(3) tensor products and gated self-connections on incoming edges |
| Hidden derivatives | Projected reverse-over-reverse autograd | Explicit angular, density, gate, ACE and mixed feature/geometry derivatives | Same projected autograd as MACE | Same projected autograd as MACE |
| Curvature storage | All ordered rows, raw reciprocity checked | Triangular tiles and doubled mixed terms, polarized at assembly | All ordered rows, raw reciprocity checked | All ordered rows, raw reciprocity checked |
| Common output | `mosaic.ifc/1` in eV/Å² | `mosaic.ifc/1` in eV/Å² | `mosaic.ifc/1` in eV/Å² | `mosaic.ifc/1` in eV/Å² |

[The MACE adapter](mosaic/mace.py) supplies one feature slot for every incoming edge and keeps only the central receiver output. It evaluates the trained radial transform and cutoff, spherical harmonics, density-normalized interactions, residual path and equivariant products. Its state has an additional scalar channel for earlier site readouts. The ZBL pair contribution enters once. The chosen head's scale and shift apply to the accumulated interaction energy, followed by the elemental offset. The original modules preserve the learned coefficients and angular conventions.

[The TACE adapter](mosaic/tace.py) retains its specialized derivative kernels. Its final reciprocal average converts the stored quadratic form to an ordered bilinear form because some cross terms were included once with twice their coefficient. An exact zero reciprocity residual is therefore structural for TACE. The independent row comparison is essential.

[The NequIP adapter](mosaic/nequip.py) uses the native eager energy network. NequIP lists the receiver first and stores the shift on the neighbor. Its edge vector is the sender image minus the receiver, so MOSAIC reverses the shift when constructing its support. Each convolution gets separate feature slots for all incoming images, even when several edges share one primitive sender. Node type attributes stay fixed while the features evolve. Spherical harmonics, length normalization, Bessel functions and cutoff are evaluated on the displaced bonds at every layer. This retains the mixed derivatives between geometry and incoming features.

In the NequIP-OAM series, the trained convolution includes its tensor products, gating and residual connections. Only the central output advances to the next layer. At the last layer the scalar readout, per-type scale and shift, and native cut-off ZBL repulsion produce one energy per receiver. The ZBL module already assigns half a pair to each direction. MOSAIC sums the site energies once and accumulates the raw ordered derivatives. The primitive build uses no repeat or finite displacement.

The solver keeps the original positive Fourier sign, input basis, masses, signed square roots and factor 15.633302. A basis change $x_i\mapsto x_i+L_iA$ relabels blocks by $R'=R+L_i-L_j$. The position-gauge matrix must remain invariant.

## 4. Independent experiment

[The control](validation/reference.py) reopens the trusted checkpoint and evaluates the upstream model on an ordinary periodic repeat. It uses the model package's own graph builder and total-energy forward call, independently of MOSAIC receiver decomposition, layer derivatives and image indexing. Autograd differentiates the scalar energy with respect to all unwrapped positions, then differentiates each origin-cell gradient component against every position. Only the energy is divided by the number of repeats for comparison per input cell. The forces and Hessian rows carry no such factor.

For a resolved case, separate ASE neighbor tuples locate the possible energy centers up to $L$ steps from the first displaced atom by reversing the dependency edges. A second walk follows the inputs of each such center for up to $L$ steps. On an undirected graph this gives the usual $2L$-hop bound. The two legs preserve direction when the cutoff depends on the ordered pair. For each ordered pair the test requires that distinct candidate translations have distinct residues modulo the repeat. This is a sufficient injectivity check even when the original basis lies outside the cell. Unused residue slots are checked against zero. The block test compares the union of native and MOSAIC keys. A shorter repeat can verify folded sums only.

### Independent fits and serialization controls

The [fit experiment](validation/fit_custom.py) creates three new FP64 models without using foundation weights. Each sees the same three distorted Si–C cells, with synthetic target energies of 0.25, 0.15 and 0.10 eV. With seed 314159, ten full-batch Adam updates at learning rate 0.005 reduce the training mean squared error in each architecture. The test crystal has row vectors (0, 2.30, 2.30), (2.30, 0, 2.30) and (2.30, 2.30, 0) Å. Si sits at the origin and C at (1.00, 1.05, 1.11) Å. It never enters the fit.

The native model supplies derivatives **before serialization**. We build IFCs from newly exported files and compare against those earlier derivatives. This checks the preservation of the weights and model semantics as well as the chain rule. The same comparison runs for the in-memory module. The NequIP test additionally constructs a portable eager package using the upstream packaging command. A second check differentiates the complete reloaded network. Only the first set of blocks enters the counts.

| Fit | Parameters | Training MSE, initial → final (eV²) | Native atoms | Blocks | Max block error | Max arbitrary H(q) error |
|---|---:|---:|---:|---:|---:|---:|
| [MACE](validation/results/custom-mace.json) | 169,039 | 0.08006 → 0.03181 | 250 | 166 | 4.58e−16 | 6.75e−16 |
| [NequIP](validation/results/custom-nequip.json) | 1,291 | 0.05095 → 0.04543 | 686 | 124 | 4.77e−15 | 4.86e−15 |
| [SevenNet](validation/results/custom-sevennet.json) | 556 | 0.07829 → 0.00676 | 250 | 166 | 8.55e−15 | 1.16e−14 |

The last two columns are in eV/Å². The MACE fit exercises attention and nonlinear residual interactions, the Agnesi transform, a biased nonlinear readout and pair repulsion. The NequIP fit has three layers, custom type names, unequal scalar and vector channels, and distinct ordered Si→C and C→Si cutoffs of 1.96 and 2.45 Å. There are five directed edges in the primitive graph. An assumed reciprocal graph would give the wrong support. The SevenNet fit reverses the species index order relative to the MACE and NequIP fits, uses a fully connected readout and learns per-type energy scales and shifts. MACE and SevenNet have two layers and eight directed edges. All three global cutoff limits are 2.65 Å.

The largest absolute difference from retaining only Γ is 0.0502, 0.236 and 1.34 eV/Å² for MACE, NequIP and SevenNet respectively. A deliberate reversal of every translation preserves the acoustic sum and Γ Hessian. The validation tests reject the reversed archives. The experiment tests the software's ability to differentiate a changed model. The small fit and synthetic labels provide no evidence about the accuracy of SiC material predictions.

The [regression tests](tests/test_custom.py) also use a three-site cell with an isolated carbon and a Si–C chain. The two Si–C distances are 2.1 and 2.3 Å. The fitted NequIP model lets carbon receive from both silicon images. Neither edge survives in the opposite direction. Silicon receives no messages, but its largest IFC component is 0.2745 eV/Å². Removing this site would lose a physical derivative of the model. The maximum image errors for this control were 2.54e−15, 2.97e−15 and 8.55e−15 eV/Å² for MACE, NequIP and SevenNet respectively. In a second cell with no edges, all three preserved the native atomic energies and returned exactly zero forces and curvature. These supplementary tests are excluded from the archived case counts.

### Directly resolved published models

All numerical errors below are maximum absolute components. The last two columns are in eV/Å². The five comparison waves include Γ, near Γ, an irrational point, a point outside the centered reciprocal cell and a rational off-mesh point. Exact coordinates are in each linked record.

| Model and structure | Repeat | Native atoms | Blocks / slots | Force error (eV/Å) | Block error | Complex H(q) error |
|---|---|---:|---:|---:|---:|---:|
| [MACE · La₂IrPt](validation/results/mace-la.json) | 1 × 1 × 11 | 44 | 68 / 176 | 5.21e−14 | 1.79e−13 | 1.81e−13 |
| [MACE · expanded Si](validation/results/mace-si.json) | 5 × 5 × 5 | 250 | 166 / 500 | 2.66e−15 | 3.39e−15 | 6.15e−15 |
| [MACE · Cu chain](validation/results/mace-chain.json) | 17 × 1 × 1 | 17 | 17 / 17 | 4.00e−15 | 1.73e−14 | 2.17e−14 |
| [TACE · La₂IrPt](validation/results/tace-la.json) | 1 × 1 × 11 | 44 | 164 / 176 | 5.84e−14 | 2.00e−13 | 2.01e−13 |
| [TACE · Cu chain](validation/results/tace-chain.json) | 41 × 1 × 1 | 41 | 41 / 41 | 7.30e−16 | 1.24e−14 | 1.48e−14 |
| [NequIP-S · La₂IrPt](validation/results/nequip-s-la.json) | 1 × 1 × 5 | 20 | 68 / 80 | 6.74e−14 | 1.29e−13 | 1.32e−13 |
| [NequIP-S · Cu chain](validation/results/nequip-s-chain.json) | 17 × 1 × 1 | 17 | 9 / 17 | 2.22e−16 | 6.08e−14 | 6.37e−14 |
| [NequIP-S · expanded Si](validation/results/nequip-s-si.json) | 5 × 5 × 5 | 250 | 166 / 500 | 1.12e−14 | 4.12e−14 | 4.35e−14 |
| [NequIP-M · La₂IrPt](validation/results/nequip-m-la.json) | 1 × 1 × 9 | 36 | 132 / 144 | 7.55e−15 | 6.93e−14 | 7.11e−14 |
| [NequIP-M · Cu chain](validation/results/nequip-m-chain.json) | 33 × 1 × 1 | 33 | 33 / 33 | 2.11e−15 | 1.69e−14 | 2.31e−14 |
| [NequIP-L · La₂IrPt](validation/results/nequip-la.json) | 1 × 1 × 13 | 52 | 196 / 208 | 5.68e−14 | 2.00e−13 | 2.01e−13 |
| [NequIP-L · Cu chain](validation/results/nequip-chain.json) | 49 × 1 × 1 | 49 | 49 / 49 | 2.56e−14 | 1.74e−13 | 2.02e−13 |
| [MACE-MP-0 small · La₂IrPt](validation/results/mace-mp-0-small-la.json) | 1 × 1 × 11 | 44 | 68 / 176 | 4.74e−14 | 1.13e−13 | 1.14e−13 |
| [MACE-MH-0 · omat_pbe · La₂IrPt](validation/results/mace-mh-0-omat-pbe-la.json) | 1 × 1 × 11 | 44 | 68 / 176 | 5.32e−14 | 1.84e−13 | 1.84e−13 |
| [MACE-MH-1 · omat_pbe · La₂IrPt](validation/results/mace-mh-1-omat-pbe-la.json) | 1 × 1 × 11 | 44 | 68 / 176 | 5.05e−14 | 1.03e−13 | 1.04e−13 |
| [MACE-MH-1 · matpes_r2scan · La₂IrPt](validation/results/mace-mh-1-matpes-r2scan-la.json) | 1 × 1 × 11 | 44 | 68 / 176 | 4.35e−14 | 1.17e−13 | 1.17e−13 |
| [SevenNet-0 July · La₂IrPt](validation/results/sevennet-la.json) | 1 × 1 × 11 | 44 | 164 / 176 | 5.05e−14 | 1.97e−13 | 1.98e−13 |
| [SevenNet-0 July · Cu chain](validation/results/sevennet-chain.json) | 41 × 1 × 1 | 41 | 41 / 41 | 1.77e−15 | 3.02e−14 | 3.93e−14 |
| [SevenNet-0 May · La₂IrPt](validation/results/sevennet-may-la.json) | 1 × 1 × 11 | 44 | 164 / 176 | 4.59e−14 | 4.99e−13 | 5.00e−13 |
| [SevenNet-l3i5 · La₂IrPt](validation/results/sevennet-l3i5-la.json) | 1 × 1 × 11 | 44 | 164 / 176 | 7.21e−14 | 1.71e−13 | 1.72e−13 |
| [SevenNet-MF-0 · PBE · La₂IrPt](validation/results/sevennet-mf-pbe-la.json) | 1 × 1 × 11 | 44 | 164 / 176 | 4.86e−14 | 2.80e−13 | 2.80e−13 |
| [SevenNet-MF-0 · R2SCAN · La₂IrPt](validation/results/sevennet-mf-r2scan-la.json) | 1 × 1 × 11 | 44 | 164 / 176 | 2.47e−14 | 9.33e−14 | 9.39e−14 |
| [SevenNet-Omni · omat24 · La₂IrPt](validation/results/sevennet-omni-omat24-la.json) | 1 × 1 × 11 | 44 | 164 / 176 | 5.74e−14 | 1.97e−13 | 1.98e−13 |
| [SevenNet-Omni-i12 · mpa · La₂IrPt](validation/results/sevennet-omni-i12-mpa-la.json) | 1 × 1 × 25 | 100 | 388 / 400 | 1.10e−14 | 1.10e−13 | 1.13e−13 |

All unused slots in these direct checks were zero. No candidate with a nonzero derivative was lost, and no additional nonzero key appeared. Expanded Si has four periodic images of the same sender in each first shell, with inputs spanning three lattice directions. In La₂IrPt, reversing the Fourier sign gave errors of 12.03 eV/Å² for MACE, 13.10 for TACE 12.71 for NequIP-OAM-L and 10.74 for SevenNet-0 (July). Sorted frequencies alone can miss this sign error.

### Image-resolved 3D validation from skew supercells

For the expanded Si primitive cell, the six-layer NequIP-OAM-L model produces 3,294 ordered blocks across 923 translations. A direct $13^3$ repeat would require 4,394 atoms. We obtained its central rows by differentiating smaller periodic total energies. This construction serves only as a validation control. It does not use any layer adjoints, image gathers or IFC values from MOSAIC.

Fix a prime $p$ and let $F(r)$ be the sum of all true image blocks with $R \equiv r \pmod p$, for a fixed ordered atom pair. Choose one direction $d$ for each line through the origin over the integers modulo $p$, normalized so its first nonzero coordinate is one. There are $p^2+p+1$ directions. For each direction, construct a periodic supercell with translation lattice $\{R: d\cdot R = 0 \bmod p\}$. If the first nonzero coordinate is $k$, the lattice has basis $p e_k$ and $e_j-d_j e_k$ for the other two coordinates. Its $p$ primitive copies have representatives $t e_k$. A unimodular basis reduction leaves this lattice unchanged. Differentiation with respect to those atoms measures

$$
C_d(t) = \sum_{r:\,d\cdot r=t\bmod p} F(r).
$$

Two different residues share a plane precisely when $d$ is orthogonal to their nonzero difference. The perpendicular space has $p+1$ directions. A residue coincides with itself in all directions. Thus with $G=\sum_t C_d(t)$, independent of $d$,

$$
F(r)= \frac{\sum_d C_d(d\cdot r \bmod p) - (p+1)G}{p^2}.
$$

[The reconstruction](mosaic/_comparison.py) uses the mean of the measured $G$ values. It imposes no symmetry and does not assume $G=0$. Independent ASE walks certify that each candidate for the same atom pair has a distinct residue in the cubic repeat. This converts each recovered sum into an individual block. [The test](validation/check_projections.py) also compares every original plane sum, all forces and energies, unused residues, all $p^3$ commensurate waves and the five arbitrary waves.

| Model and Si cell | p | Native cells × atoms per cell | Blocks / slots | Max plane sum error | Max block error | Max arbitrary H(q) error |
|---|---:|---:|---:|---:|---:|---:|
| [NequIP-OAM-S](validation/results/nequip-s-si.projections.json) | 5 | 31 × 10 | 166 / 500 | 7.45e−14 | 2.39e−14 | 4.22e−14 |
| [NequIP-OAM-M](validation/results/nequip-m-si.projections.json) | 11 | 133 × 22 | 1,050 / 5,324 | 4.35e−14 | 5.27e−15 | 2.24e−14 |
| [NequIP-OAM-L](validation/results/nequip-si.projections.json) | 13 | 183 × 26 | 3,294 / 8,788 | 4.44e−14 | 3.66e−15 | 8.27e−14 |
| [SevenNet-0 July · expanded](validation/results/sevennet-si.projections.json) | 11 | 133 × 22 | 1,962 / 5,324 | 6.05e−14 | 7.12e−15 | 1.01e−13 |
| [MACE-OMAT · dense](validation/results/mace-dense.projections.json) | 13 | 183 × 26 | 3,930 / 8,788 | 7.12e−13 | 1.99e−13 | 8.46e−13 |

All three error columns use eV/Å². No spurious or missing nonzero keys were found. The maximum magnitude on unused residues was 1.20e−14 eV/Å² or less. For OAM-S, comparing every reconstructed row directly to the independent 250-atom calculation gave 2.67 × 10⁻¹⁴ eV/Å². We count the 166 OAM-S Si blocks once. The OAM-M and OAM-L checks add 4,344 distinct blocks. SevenNet-0 adds 1,962 across 561 lattice translations. For dense Si, the 183 independent MACE measurements resolve 3,930 blocks spanning 1,139 translations. All 2,197 commensurate matrices agree within 2.01e−12 eV/Å².

### Folded controls

| Model and structure | Output blocks | Translations | Max folded row error | Max H(q) error |
|---|---:|---:|---:|---:|
| [MACE · dense Si](validation/results/mace-dense.json) | 3,930 | 1,139 | 2.66e−14 | 5.33e−14 |
| [TACE · expanded Si](validation/results/tace-si.json) | 1,962 | 561 | 1.67e−15 | 3.55e−15 |
| [NequIP-OAM-M · expanded Si](validation/results/nequip-m-si.json) | 1,050 | 309 | 8.60e−16 | 2.00e−15 |
| [NequIP-OAM-L · expanded Si](validation/results/nequip-si.json) | 3,294 | 923 | 2.01e−15 | 2.92e−15 |
| [SevenNet-0 July · expanded Si](validation/results/sevennet-si.json) | 1,962 | 561 | 3.55e−15 | 4.44e−15 |

These five controls use a 3 × 2 × 1 repeat with 12 atoms. Errors are in eV/Å². The six commensurate waves check the finite-cell sums. The six waves alone cannot identify individual blocks. The separate skew-cell controls above resolve the same tables for MACE, NequIP and SevenNet. The TACE Si result remains a check of folded sums only. Dense Si has 46 neighbors per receiver and 281 distinct second-layer input images. This case exercises substantially more merging than the small examples.

### Invariants and solver checks

Across all reference sets the maximum energy and force component errors were 2.84e−14 eV and 2.76e−13 eV/Å. The largest acoustic sum-rule residual was 2.66e−14 eV/Å². The largest raw reciprocity residual was 4.57e−14 eV/Å². Moving basis site 1 by lattice vector (1, −1, 1) in the wrapping tests and rebuilding changed the position-gauge matrices by at most 1.99e−13 eV/Å². The largest residual of the mass-weighted mode equation against an independent matrix was 7.36e−12 THz². The original 0.1 solver also read all 32 archives and solved a generic complex wave with NumPy alone.

## Precision conventions

The TACE checkpoint contains FP32 parameters. The native calculation promotes the stored values to FP64. MOSAIC 0.1 additionally regenerated 124 interaction Wigner-3j buffers. The [legacy archive](examples/la.ifc.npz) and the [new native result](examples/la.tace.ifc.npz) differ by 2.12 × 10⁻⁸ eV/Å² on La₂IrPt. This exceeds the target if the two conventions are compared as one potential. The default now targets the unmodified checkpoint, and `--convention legacy` preserves the earlier result.

MACE and TACE multiply a floating scalar by integer atomic numbers inside pair repulsion. The PyTorch default dtype affects intermediate precision even with double model parameters. Holding the default at FP64 during evaluation removed a roughly 7.6 × 10⁻¹¹ eV/Å² discrepancy in the initial MACE La₂IrPt comparison. The caller's dtype is restored after evaluation.

The NequIP packages store a mixture of FP32 and FP64 tensors. Converting parameters and buffers alone leaves explicit FP32 casts in the spherical harmonics, radial basis and tensor-product code. MOSAIC sets those dtype attributes to FP64 while retaining all stored coefficients. The reference independently promotes the dtype attributes of the complete package. It creates the ASE inputs in FP64, checks the exact positions, uses NequIP's own ASE neighbor transform and rejects any floating output field below FP64. The packaged force and stress wrapper normally releases the derivative graph during evaluation. Enabling graph retention on that wrapper alone keeps the energy network in evaluation mode. The reference takes both derivatives directly from the scalar total energy.

SevenNet's usual graph carries fixed edge vectors. For native energy differentiation we retain the upstream periodic shifts and use its own edge preprocessing module to rebuild the vectors from differentiable FP64 positions. The original one-hot encoding ends with a float cast. We promote the exact zeros and ones for the following FP64 linear map. Loading FP64 training weights into an FP32 skeleton would round them prematurely. The adapter instead promotes the native modules before strict state loading, retaining the original angular constants.

These errors describe the promoted model. Promotion preserves prior rounding of every stored constant. It cannot recover lost training precision, and ordinary FP32 inference can differ from the reported values.

## 5. Reproducibility and limits

The [reproduction guide](validation/README.md) lists the environments, commands and raw arrays. The [public API](README.md) supports model reuse, planning, construction, archive inspection and phonon queries. Two additional seeded MACE fixtures test one and three layers, two output heads, ordinary and scale-shift energy models, and final-only readout. The numerical scope is the set of configurations and geometries tested above. The following identifiers allow the published runs to be reproduced. The three independent fits are identified in their JSON records. The three [NequIP-OAM packages](https://doi.org/10.5281/zenodo.18775904) are from Seán R. Kavanagh and the MIR Group at Harvard (Zenodo deposit 0.1a, model version 0.1, CC BY 4.0). The [OAM-L model card](https://www.nequip.net/models/mir-group/NequIP-OAM-L%3A0.1) provides additional training and citation details.

| Checkpoint | SHA-256 |
|---|---|
| MACE-OMAT-0-medium | `d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a` |
| TACE-OAM-L | `448ff14c92d0fe29b8f038e98ffad02bccfc77012d85cc29cc2e7a7a8b1e4a5a` |
| NequIP-OAM-S 0.1 | `63d4bafd872850a014fd21dedeea416b61173a17750dee0b2b8dd2b126f407aa` |
| NequIP-OAM-M 0.1 | `3b528d235a98d6daa582ab17d4bac44aa108659b8a69046ba8f4f51c257fb328` |
| NequIP-OAM-L 0.1 | `5d01a4fab228abb3cdb6ace0033f93993729956bca6a42234a2a8816825b9a0f` |
| MACE-MP-0 small | `2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736` |
| MACE-MH-0 | `d62ff8f293664e6556cfa49364b28ee72a70cf1e6150f3c111a578397fed609d` |
| MACE-MH-1 | `a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47` |
| SevenNet-0 (July) | `7052cb42b7b3be42b40b97fa0d21077a48c54b5548948fc4dcf346629f813c36` |
| SevenNet-0 (May) | `5d389fafd512e6ae2830d74d0b66ffc49a55d3832653ff8e7bf7f1343013c1d1` |
| SevenNet-MF-0 | `81791329b37d445f46b531578c182c41792d98c7814222c9e5dde276402225fd` |
| SevenNet-l3i5 | `a7ff190d41efe5b8317a03d20a468e4036a1a3e64e0b14fdbab64ac3f4bfc09d` |
| SevenNet-Omni | `ca81bd3aac9fc2696c93dd386615f5a0fe41b92ab9ed7f69fa9526baaa9bab64` |
| SevenNet-Omni-i12 | `771543388f360d2762e09f62de685bfb85e9f637a06575f2545f03974d6f0522` |

The reported native comparisons used one CPU core per job and no GPU. Peak memory in the largest of these jobs was approximately 2.9 GiB. This observation depends on the structure, package versions and model. It is not a memory bound for new calculations. This study did not benchmark CUDA or throughput.

The local chain rule assumes smooth, deterministic, finite-range updates on a fixed graph. Global electrostatics, self-consistent electronic variables, magnetic inputs and nonanalytic field corrections need additional derivatives. The pinned TACE path and the generic `LocalModel` require a neighbor at each site. Its padded output grid and dense translation slabs limit large or badly wrapped bases. Run `mosaic plan` for the padded output size and `mosaic validate --plan-only` for the size of the independent reference problem. Neither estimates the full memory cost of automatic differentiation.
