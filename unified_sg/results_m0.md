# M0 results: shared encoder on house_s7003_ep000

Ground-truth masks, depth and poses; every 5th frame (317 frames, 3,288 object views, 216 objects).
Backbone: RelateAnything's DINOv3 ViT-S+/16 (fine-tuned by RelateAnything), frozen.
Full reports: `outputs/unified_sg/m0/m0_report.md` (448 px) and `outputs/unified_sg/m0_672/m0_report.md` (672 px).

## Correctness

- Our `appearance` token equals the object feature inside RelateAnything's own forward pass: max |difference| 0.0.
- Our GPU mask raster equals RelateAnything's `mask_raster`: max |difference| 0.0.

## Re-identification, first walk -> second walk (188 remembered objects, chance 0.005)

1,506 queries; only 54 of them are views of moved/carried objects, so that column is noisy.

| Token | 448: static | 448: moved | 448: same class | 672: static | 672: moved | 672: same class |
|---|---|---|---|---|---|---|
| appearance (RA pooling) | 0.276 | 0.093 | 0.351 | 0.284 | 0.130 | 0.362 |
| text (name-aligned) | 0.333 | 0.426 | 0.399 | 0.398 | 0.296 | 0.448 |
| mask_mean | 0.326 | 0.167 | 0.441 | 0.366 | 0.148 | 0.461 |
| grid 4x4 | 0.399 | 0.185 | 0.490 | **0.432** | 0.222 | 0.505 |
| surround | 0.321 | 0.222 | 0.461 | 0.386 | 0.278 | **0.522** |
| size (3D) | 0.337 | 0.241 | 0.445 | 0.337 | 0.241 | 0.445 |
| appearance + size | 0.425 | 0.167 | 0.486 | 0.436 | 0.185 | 0.482 |
| position (reference) | 0.907 | 0.889 | 0.998 | 0.907 | 0.889 | 0.998 |

- No single token re-identifies well across the whole house (best 0.43 of 188 objects). Position does (0.91), but
  only for objects that did not move. This is what the track head has to combine.
- RelateAnything's own pooled token is the weakest, and the worst on moved objects (0.09-0.13): its query attends over
  the whole image, so it carries the object's surroundings. Good for relations, bad for re-identification.
- The local tokens (`grid`, `mask_mean`) and the name-aligned `text` token are better for re-identification.

## Does the token carry the name? (zero-shot, `text` vs 30 class names)

| | 448 | 672 |
|---|---|---|
| top-1 | 0.403 | **0.472** |
| top-5 | 0.756 | 0.787 |
| top-1 without "decoration" | 0.443 | 0.519 |

Chance 0.033, most common class 0.227. Strong on large objects (chair 0.94, desk 0.98, picture 0.90, lamp 0.83).
Near zero on small objects (cup 0.11-0.16, jar 0.02, bowl, wine glass 0) and on compound names (side table,
dining table, kitchen counter, tv stand: 0). At 448 px the feature map is 28x28 cells, so a cup covers one or two.

## Time per frame (Quadro RTX 5000, fp16, median 9 objects)

| | 448 | 672 |
|---|---|---|
| backbone | 25.8 ms | 30.8 ms |
| all tokens | 10.2 ms | 10.1 ms |

Tokens were 65 ms before computing the mask rasters and boxes on the GPU (same values).

## Conclusions for M1-M3

1. Use 672 px: +7 points on names and +3-6 on re-identification, for +5 ms.
2. The track head should read the local tokens (`grid`, `mask_mean`, `text`) plus geometry, not RelateAnything's
   pooled token. The relation head keeps the pooled token.
3. Small objects are the weak spot of a 16-pixel-patch backbone. Options: higher resolution, or a crop pass for small
   objects in the background naming worker.
4. Task conflict is visible already (pooled token: relations; local tokens: identity). Per-task adapters on the last
   blocks of a shared trunk are the next step if the heads need more than token choice.
