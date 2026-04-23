# sharp-hosc-beta

**High-Frequency Detail Preservation in Single-Image 3D Gaussian Splatting via HOSC Activation Functions and Beta Kernel Primitives**

> Miguel Garcia · Computer Engineering & Computational Math Minor · NJIT  
> Department of Electrical and Computer Engineering · Department of Mathematical Sciences

---

## Abstract

Single-image 3D scene reconstruction has advanced significantly with feedforward neural pipelines like Apple's SHARP, which predicts 3D Gaussian Splatting (3DGS) parameters from a single photograph in under one second. However, two distinct ceilings limit reconstruction quality.

The **fidelity ceiling**: standard ReLU activations throughout SHARP's internal layers suppress high-frequency signals — sharp edges, fine textures, surface transitions — a phenomenon known as spectral bias, before they are ever written into the Gaussian representation. Once lost at this stage, this detail cannot be recovered during rendering.

The **geometric ceiling**: the standard Gaussian primitive is inherently smooth, requiring enormous numbers of overlapping blobs to approximate sharp depth boundaries, with remaining failures documented in D.6 and D.7 of the SHARP paper.

This research investigates two stackable interventions. The first replaces the default ReLU in SHARP's shared residual layers with **HOSC** (Hyperbolic Oscillator with Saturation Control), defined as `HOSC(x) = tanh(β · sin(ω₀x))`, which preserves high-frequency signal while keeping gradients bounded and stable via the β parameter. The second replaces the standard Gaussian primitive in the composer with a **deformable Beta kernel** — a bounded, frequency-adaptive alternative with a learnable sharpness parameter that adapts between smooth and hard-edged behaviour, addressing how depth boundaries are expressed in the final render rather than how they are estimated.

Reconstruction quality will be evaluated on ScanNet++, Tanks and Temples, and related benchmarks using LPIPS, DISTS, and PSNR.

---

## Introduction

### Background

Real-time 3D scene reconstruction from minimal input has become a central challenge in computer vision and graphics. 3D Gaussian Splatting (3DGS) has emerged as a powerful scene representation, enabling high-quality novel view synthesis at real-time speeds. Apple's SHARP model has pushed this further by enabling single-image reconstruction through a fast feedforward neural network, eliminating the need for multi-view capture or lengthy per-scene optimization.

However, two limitations constrain its output quality. First, conventional activation functions exhibit spectral bias, acting as low-pass filters that attenuate high-frequency content before it reaches the scene representation — a well-documented problem across NeRFs and SDFs. Second, the Gaussian primitive itself is inherently smooth, meaning sharp geometric boundaries require large numbers of small overlapping primitives to approximate, with failures at extreme perspectives documented explicitly in the SHARP paper.

**HOSC**, developed by Serrano, Wlodarczyk, and Musialski, addresses the first limitation by combining sinusoidal periodicity with bounded tanh saturation, achieving stable high-frequency-sensitive learning without the gradient instability of SIREN. **Deformable Beta Splatting (DBS)**, published at SIGGRAPH 2025, addresses the second by replacing Gaussian kernels with deformable Beta kernels that offer bounded support and adaptive frequency control through a learnable sharpness parameter.

### Problem Statement

In SHARP's pipeline, the neural backbone encodes a single input image into a full 3DGS scene representation in one pass. The quality of that representation is constrained at two independent levels.

**At the activation level**, the entire internal pipeline defaults to ReLU — confirmed in `blocks.py` where `residual_block_2d` defaults to `nn.ReLU()`, a choice never ablated or justified in the paper. This spectral bias means high-frequency detail present in the input is smoothed away before it ever reaches the Gaussian parameters, and detail lost at this stage cannot be recovered during rendering.

**At the primitive level**, the standard Gaussian blob fades gradually in all directions by design, so even when depth boundaries are correctly estimated, the primitive cannot express a hard edge. Representing sharp transitions requires enormous numbers of tiny overlapping Gaussians, and at extreme camera perspectives the system fails entirely, producing gaps and missing geometry as documented in D.6 and D.7.

These are two separate and independently addressable ceilings sitting on the same pipeline.

---

## The Two Ceilings

### Ceiling 1 — Fidelity (Activation Level)

SHARP's entire internal pipeline defaults to `nn.ReLU()` throughout, confirmed in `blocks.py` where `residual_block_2d` uses ReLU as its default. ReLU is a low-pass filter: it attenuates high-frequency content before it ever reaches the Gaussian parameters. This is the classic **spectral bias** problem. Colour and opacity are the most affected attributes because they carry the high-frequency appearance signal that makes a reconstruction look sharp rather than waxy. Once smoothed away at this stage, that detail cannot be recovered during rendering.

The SHARP authors never address or justify the internal activation choice. No frequency encoding exists anywhere in the pipeline to compensate.

### Ceiling 2 — Geometric (Primitive Level)

The standard Gaussian primitive fades gradually in all directions by design — it cannot express a hard edge. Representing sharp depth transitions requires enormous numbers of tiny overlapping Gaussians, and at extreme camera perspectives the system fails entirely, producing gaps and missing geometry. This is documented explicitly in the SHARP paper (Appendix D.6 and D.7).

These are **two separate, independently addressable ceilings** on the same pipeline.

---

## Proposed Interventions

### Intervention 1 — HOSC Activations (Fidelity Ceiling)

Replace the default `nn.ReLU()` in SHARP's shared residual foundation with **HOSC (Hyperbolic Oscillator with Saturation Control)**:

```
HOSC(x) = tanh(β · sin(ω₀x))
```

HOSC preserves high-frequency signal through its sinusoidal periodic carrier while keeping gradients bounded and stable via the β parameter (Lipschitz bound = β · ω₀). Unlike SIREN, which can suffer gradient instability at higher frequencies, HOSC decouples gradient magnitude from the periodic structure — β is a single interpretable parameter that scales gradients without collapsing training.

**Target modules, in order of edit priority:**

| Module | File | Reason |
|---|---|---|
| Shared residual foundation | `blocks.py` | `residual_block_2d` defaults to `nn.ReLU()`. One edit propagates through all major stages simultaneously. Highest leverage starting point. |
| Gaussian decoder | `gaussian_decoder.py` | Writes appearance detail into Gaussian parameters via ReLU-based residual and fusion layers. Colour and opacity are most sensitive. This is where the fidelity ceiling lives. |
| Depth adjustment module | `alignment.py` | Corrects depth ambiguity at object boundaries using `UNetEncoder`/`UNetDecoder`, both ReLU throughout. ReLU is least equipped to represent rapid depth transitions. |
| Monodepth decoder | `monodepth.py` | Produces the depth map all downstream stages depend on. Explicit ReLU calls in its final convolution sequence. Errors here propagate permanently. |

### Intervention 2 — Beta Kernel Primitives (Geometric Ceiling)

Replace the standard Gaussian primitive in SHARP's **composer** with a **deformable Beta kernel** from [Deformable Beta Splatting (DBS)](https://arxiv.org/abs/2501.18630).

The Beta kernel is a bounded, frequency-adaptive alternative with a learnable sharpness parameter `b`:
- `b < 0` → harder, more defined edges for solid geometry
- `b > 0` → sharper peaks for high-frequency texture detail
- `b = 0` → near-identical to a standard Gaussian

A single primitive adapts to what the scene needs rather than always being a soft blob. This directly addresses how depth boundaries are **expressed in the final render**, rather than how they are estimated — no changes to the depth pipeline are required. DBS achieves state-of-the-art quality using 45% fewer parameters and renders 1.5× faster than 3DGS-MCMC.

---

## Research Questions

1. Does substituting HOSC into SHARP's internal residual and fusion layers produce 3DGS representations with measurably better high-frequency fidelity compared to a ReLU baseline?
2. How does HOSC's β parameter influence the trade-off between high-frequency sensitivity and training stability across different scene types?
3. Does replacing the standard Gaussian primitive in the composer with a deformable Beta kernel improve boundary rendering quality at depth transitions within SHARP's normal operating range?
4. Can perceptual quality improvements (LPIPS, DISTS) be achieved without sacrificing geometric accuracy (PSNR)?

---

## Hypotheses

- Replacing ReLU with HOSC in `blocks.py` will produce lower LPIPS and DISTS scores on standard benchmarks, with gains most pronounced in colour and opacity where spectral bias has the greatest effect.
- HOSC's tanh saturation will maintain training stability comparable to ReLU while outperforming it on high-frequency reconstruction tasks.
- Replacing the Gaussian primitive in the composer with a Beta kernel will improve boundary rendering quality at depth transitions without requiring changes to the depth estimation pipeline.
- Together, the two interventions represent stackable, independently testable improvements to SHARP's reconstruction fidelity.

---

## Experimental Plan

### Experiment 1 — Activation Baseline (Controlled)

Replace `nn.ReLU()` in `blocks.py` with HOSC at a **fixed β** and measure whether colour and opacity fidelity improves within SHARP's normal operating range on ScanNet++. Isolates the activation-level hypothesis cleanly before touching any other module.

### Experiment 2 — Beta Primitives (Novel Direction)

Replace the standard Gaussian primitive in SHARP's composer with a deformable Beta kernel. No changes to the depth estimation pipeline. Evaluates whether improved primitive expressiveness resolves the boundary rendering failures documented in D.6 and D.7, independent of the activation-level intervention.

### Experiment 3 — Stacked

Both interventions applied together. Measures whether the two improvements are complementary or interact.

---

## Evaluation

Benchmarks: **ScanNet++**, **Tanks and Temples**, and related novel view synthesis datasets.

| Metric | What it measures |
|---|---|
| LPIPS | Perceptual similarity — sensitive to high-frequency appearance detail |
| DISTS | Texture and structure similarity |
| PSNR | Overall geometric fidelity |

---

## Related Work

This project sits at the intersection of three recent lines of work:

**SHARP** pushes single-image 3DGS reconstruction to near-real-time speeds but ships with untested activation defaults in its internal layers and inherits the standard Gaussian's smoothness limitations.

**HOSC** was developed specifically to address the failure of standard activations to preserve high-frequency signal in implicit neural representations. Its periodic-plus-saturation design is built for exactly the kind of multi-layer feature propagation SHARP requires.

**Deformable Beta Splatting** introduces a drop-in replacement for the Gaussian primitive that is bounded, frequency-adaptive, and more memory-efficient — directly complementing the activation-level intervention by hardening the representation at the output stage.

**3D Superquadric Splatting** (WACV 2026) provides additional context on alternative primitive designs and their geometric expressiveness trade-offs.

---

## Applications

Improvements in high-frequency preservation for single-image 3DGS reconstruction have direct implications for:

- AR/VR scene capture from a single frame
- Autonomous navigation (real-time scene understanding)
- Real-time rendering and telepresence
- Any feedforward neural reconstruction pipeline where fidelity within the operating range matters

---

## References

| Paper | Authors | Venue |
|---|---|---|
| [SHARP: Sharp Monocular View Synthesis in Less Than a Second](https://arxiv.org/abs/2512.10685) | Apple | arXiv 2024 |
| [HOSC: A Periodic Activation with Saturation Control for High-Fidelity Implicit Neural Representations](https://arxiv.org/abs/2601.07870) | Wlodarczyk, Serrano, Musialski | arXiv 2026 |
| [HOSC: A Periodic Activation Function for Preserving Sharp Features in Implicit Neural Representations](https://arxiv.org/abs/2401.10967) | Serrano, Szymkowiak, Musialski | arXiv 2024 |
| [Deformable Beta Splatting](https://arxiv.org/abs/2501.18630) | Liu, Sun, Chen, Wang, Feng | SIGGRAPH 2025 |
| [3D Superquadric Splatting](https://openaccess.thecvf.com/content/WACV2026/papers/MacSwayne_3D_Superquadric_Splatting_WACV_2026_paper.pdf) | MacSwayne et al. | WACV 2026 |

---

*Research conducted at the Department of Electrical and Computer Engineering and Department of Mathematical Sciences, NJIT.*
