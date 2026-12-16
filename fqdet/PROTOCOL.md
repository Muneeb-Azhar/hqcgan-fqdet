# FQ-Det study protocol (fixed before any experiment)

Written: 2026-11-17, before any feature was extracted or any model trained.
Its SHA-256 hash is recorded in `PROTOCOL.sha256` at the time of writing. Any later change goes in the
**Deviations log** at the end, with date and reason; nothing above that log is edited after experiments start.

## 1. Question
Does a 4-qubit variational quantum head on frozen foundation-model features detect AI-generated faces from
generators it has never seen better than, equal to, or worse than a classical head of identical size?

## 2. Data
| Role | Real images | Fake images |
|---|---|---|
| Training pool | CelebA-HQ train split, 24,000 (seed-42 split from the HQCGAN study) | DCGAN fakes, 24,000 per generator family (2,400 from each of the 10 trained generators, fixed noise seeds) |
| Unseen-family test | CelebA-HQ test split, 6,000 | 6,000 fresh fakes of the held-out family (600 per generator, noise seeds different from training) |
| External test | FFHQ, 10,000 (140k Real and Fake Faces, test split) | StyleGAN, 10,000 (same source) |

Generator families = the four discriminator arms of the HQCGAN study (classical, bottleneck, matched, hqcgan),
10 trained generators each.

**Leave-one-family-out (LOFO):** for each held-out family H, a detector is trained on real images vs fakes from the
other three families (24,000 fakes, drawn equally from the three, without replacement, fixed per seed). It is then
tested on family H (never seen) and on the external set. Four held-out families × every configuration.

**Validation:** 10% of the training real and fake images (fixed by seed) are held out as a validation split. It is
used only to monitor training and catch failures. Test sets are never used for any decision.

## 3. Image pipeline (identical for every image, real and fake)
1. Bring to 128×128: CelebA-HQ and DCGAN images are already 128×128; FFHQ/StyleGAN (256×256 JPEG) are resized to
   128×128 with bicubic filtering.
2. Resize 128×128 → 224×224, bicubic.
3. Normalise with each backbone's own mean/std.

No image is ever resized differently from another, so resizing cannot separate real from fake.

## 4. Features (frozen, never trained)
- CLIP ViT-L/14 (`openai/clip-vit-large-patch14`), image embedding after projection, 768-d.
- DINOv2 ViT-L/14 (`facebook/dinov2-large`), CLS token, 1024-d.
- Concatenated → 1,792-d, standardised with mean/std computed on the training pool only.
- Extracted once in fp16 and cached.

## 5. Detector heads (the only trainable parts)
Shared front end for Q, Q-noent and C: `Linear(1792→n) → LayerNorm(n) → π·tanh`, with n = number of qubits.

| Head | After the shared front end | Trainable params (n = 4) |
|---|---|---|
| **Q** (quantum) | 4-qubit circuit, 3 re-uploading layers. Each layer: RY(xᵢ) on every qubit, trainable RZ(θ)·RY(φ) on every qubit, CNOT ring (0→1→2→3→0). Readout ⟨Zᵢ⟩ on every qubit → Linear(4→1) | 7,172 + 8 + 24 + 5 = **7,209** |
| **C** (matched classical) | h⁰ = 0; 3 layers, each: hᵢ ← tanh(uᵢ·xᵢ + vᵢ·h₍ᵢ₋₁ mod n₎) for every unit i (re-uploads x like Q; ring coupling like the CNOT ring; 2 params per unit per layer = 24) → Linear(4→1) | **7,209** |
| **Q-noent** | Q without the CNOT gates (same parameters) | 7,209 |
| **LP** (reference) | Linear(1792→1) on standardised features | 1,793 |

The circuit is simulated exactly (state vector) in PyTorch and checked against PennyLane before use.
The matched classical block (C) has exactly the same number of trainable parameters as the circuit (24) and the
same input/output shape, so Q and C differ only in the quantum circuit.

## 6. Training (fixed in advance, identical for all heads)
Adam, learning rate 1e-3, batch size 256 (128 real + 128 fake), 20 epochs, binary cross-entropy.
The final-epoch model is always used: no early stopping, no checkpoint selection.
Seeds 0–9; the seed sets initialisation, data order, fake sampling and the validation split.
Q and C with the same seed see identical data in identical order.

## 7. Endpoints and statistics
**Primary endpoint:** ROC-AUC on the unseen family, averaged over the four held-out families, per seed;
Q vs C, 4 qubits, 128 px, full training data, paired over 10 seeds.
- Two-sided Wilcoxon signed-rank test (α = 0.05).
- Equivalence: paired TOST with margin ±0.01 AUC (α = 0.05).
- Bootstrap 95% CI of the mean paired difference; wins out of 10.

**Secondary endpoints** (Holm correction within each family of comparisons):
external AUC (Q vs C); Q vs Q-noent; Q vs LP; TPR at 1% FPR; accuracy at threshold 0.5; expected calibration error.

## 8. Planned studies (all reported, whatever they show)
- **Qubits:** n = 2, 4, 6, 8 (C matched at each n).
- **Image size:** 64 px (64 → 224) vs 128 px (main).
- **Training-set size:** 16, 64, 256, 1,024 images per class, and full data.
- **Entanglement:** Q vs Q-noent.
The main result is always 4 qubits, 128 px, full data, regardless of which setting scores best.

## 9. Validity checks
- Label swap on the external set must give exactly 1 − AUC.
- Real and fake images pass through the identical code path (Section 3).
- Quantum simulator equals PennyLane to numerical precision.
- Every run logs training and validation loss and output spread per epoch; a run with constant output is
  reported, not removed.

## 10. Reporting
All configurations, seeds and failures are reported. No run is excluded.

## Deviations log
(empty at time of writing)

- **2026-11-17, before any training or result (clarification).** Gate order within a layer is RY(xᵢ), then RZ(θ), then RY(φ).
  For n = 2 the "ring" is a single CNOT(0→1), since CNOT(0→1) and CNOT(1→0) would form a SWAP-like pair.
  Verified against PennyLane (`check_heads.py`, max difference < 1e-6 for n = 2, 4, 6, 8).
- **2026-11-17, before any training or result (clarification for the training-set-size study).** With k ≤ 1,024 images per
  class, "20 epochs" would mean as few as 20 gradient steps. For the training-set-size study only, every run therefore uses
  the same number of gradient steps as a full-data run (20 epochs × number of full-data steps), with batches of
  min(128, k) per class drawn from the k images. Full-data runs are unchanged.
- **2026-11-17 (clarification).** Standardisation statistics are computed per run, on that run's own training images
  (after removing the validation split), so no held-out family or test image contributes.
