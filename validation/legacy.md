# Validation of MOSAIC 0.1

**Scope.** These historical results use the MOSAIC 0.1 TACE convention. See the [current validation guide](README.md) for the native convention and all four backends. They use the same frozen MLIP parameters on each side of a derivative comparison. They do not establish predictive accuracy for real materials, speed relative to other methods or all-zone stability.

## What ran

| Test | Independent check | Observed maximum absolute error |
|---|---|---|
| [La₂IrPt image blocks](la-autograd.json) | All central rows of the ordinary 44-atom energy Hessian, unfolded by an independent image map | 1.95 × 10⁻¹³ eV/Å² |
| La₂IrPt complex Hessians | Direct sums of the independent rows at Γ, near Γ and three other q | 1.97 × 10⁻¹³ eV/Å² or less |
| [Distorted Si](si-3d.json) | 12-atom energy Hessian at six commensurate waves | 2.78 × 10⁻¹⁵ eV/Å² |
| Distorted Si basis change | Repeat build after moving one site by a lattice translation, compare position-gauge matrices | 1.12 × 10⁻¹⁵ eV/Å² or less |
| [Six archived direct responses](replay.json) | Full complex matrix at the saved q and a separate generic complex action | 1.14 × 10⁻¹³ eV/Å² for the matrices |
| La₂IrPt 32³ mesh | Plane FFT versus direct sums, all 393,216 eigenvalues including Γ | 1.07 × 10⁻¹³ THz² |
| La₂IrPt Phonopy bridge | All eight commensurate q of a 2 × 1 × 4 export, same conversion factor | 1.07 × 10⁻¹⁴ THz² |

**La₂IrPt.** The supplied four-site structure is small enough to resolve every ten-hop candidate with a 1 × 1 × 11 repeat. [check_la.py](check_la.py) enumerates ASE neighbor images with literal tuples and verifies uniqueness modulo that repeat **per ordered atom pair**. It differentiates the sum of all ordinary TACE site energies in the 44-atom cell using PyTorch and reads 12 central rows against 132 inputs. It compares every Cartesian component before mass weighting, projection or sum-rule repair, including missing keys in either direction. All 164 candidate blocks were covered. The other 12 of the 176 possible slots were zero. The tolerance was 10⁻⁸ eV/Å². The example uses tiles of eight images to exercise the triangular contraction. The default tile size is also tested.

**Si.** [check_3d.py](check_3d.py) uses an intentionally expanded and distorted two-site diamond lattice. Four periodic copies of one sender enter each neighborhood. The forces are nonzero, so this is a derivative test only. The 3 × 2 × 1 repeat checks finite-cell sums at its commensurate q. It does not resolve all 561 translations. Reversing the phase on one side gave a 0.759 eV/Å² error, confirming sensitivity to the Fourier sign.

**Archived cases.** [replay.py](replay.py) compares with saved Bloch calculations for Ta₂O₅ 002 and 003, Rb₃Mo, CdSb, WNO and La₂IrPt. Only the La₂IrPt IFCs in this comparison are a fresh TACE build. The two Ta inputs are compact stencils. The remaining three are archived full FP64 runs. The same script checks the signed mesh minimum of −0.1043795642 THz and demonstrates the loss from folding at an off-grid q. At (0.11, 0.13, 0.37) the folded Phonopy matrix differed by 0.02038 THz².

**Second adapter.** [The local reference](../mosaic/local.py) ran with fixed illustrative nonlinear functions on a two-site periodic chain. [The test](../tests/test_backends.py) differentiates a seven-cell ring directly and compares forces, energies and all central blocks. This demonstrates an independent implementation of the image chain rule. The [v0.4.0 study](../REPORT.md) extends the approach to MACE, NequIP and SevenNet.

## Reproduce with the current source

From the repository root, install the Phonopy extra and run the legacy mesh and export checks using the supplied La₂IrPt archive.

```bash
python -m pip install '.[phonopy]'
python -m validation.replay
```

The [historical record](replay.json) includes six additional Bloch comparisons from a separate research data set. The optional `--archive` argument of [replay.py](replay.py) accepts that data set in its original layout. The public v0.4.0 comparisons in [results](results/) are self-contained.

To compare the two TACE conventions, use the [TACE environment and pinned checkpoint](README.md#mace-and-tace). The legacy checks use the same angular constants on both sides of each comparison.

```bash
export TACE_CHECKPOINT=weights/TACE-OAM-L.pt
mosaic build examples/la.extxyz legacy.ifc.npz --backend tace --convention legacy
python -m validation.check_la legacy.ifc.npz
python -m validation.check_3d
```

## Numerical target and provenance

The model is TACE-OAM-L, SHA-256 `448ff14c92d0fe29b8f038e98ffad02bccfc77012d85cc29cc2e7a7a8b1e4a5a`. The checkpoint's stored weights are promoted from FP32. The 0.1 convention regenerates 124 interaction Wigner-3j buffers in FP64 on the in-memory model, changing constants by at most 7.44 × 10⁻⁹. Both direct controls use this same model and graph preparation. Their differentiation bypasses the new derivative kernels. The checkpoint stays unchanged.

Tests used Python 3.12.16, NumPy 1.26.4, PyTorch 2.10.0, ASE 3.29.0, e3nn 0.6.0, matscipy 1.1.1, torch-geometric 2.8.1, TACE 0.2.0 and Phonopy 4.11.0. One logical CPU was available to each supervised job. GPU visibility was disabled. Peak service memory for the 44-atom control was about 2.3 GiB.

The [specialized kernels](../mosaic/_tace/) adapt the original image-resolved prototype and periodic adjoints in TaceLayers. The [example structure](../examples/la.extxyz) retains the original Cartesian coordinates. Changes include a checkpoint loader, full graph comparison, per-layer angular tables, nonfinite checks before zero filtering and an FP64-only tiled contraction.
