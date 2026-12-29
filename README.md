# Lesion–rim token contrasts for jaw CBCT classification

Code accompanying *Reading Lesions in Context: Lesion–Rim Token Contrasts for Jaw CBCT Classification*.

Delta measures how a lesion differs from its immediate surroundings on the same slice. With a token vector for each image patch, the readout subtracts the mean vector in the adjacent rim from the mean vector in the lesion. A patch on a boundary contributes in proportion to its overlap with each region.

## Run a small example on a CPU

From this directory, in a Python environment with NumPy and PyTorch installed, run

```bash
python check_delta.py
```

The example uses a synthetic 8 × 8 mask and 16 three-dimensional patch tokens. It runs without patient images, network access, pretrained weights or a GPU. It checks fractional overlap, rim construction, lesion pooling, subtraction and the cancellation of a uniform shift in all tokens. A successful run prints `PASS` and a vector close to `[0, -0.079688, 0.3]`.

For setup and the exact arithmetic, see [SETUP.md](SETUP.md).

## Use the readout on one slice

```python
from evidence_readout import compute_patch_mask_weights, maskpool_embeddings

def lesion_rim_delta(tokens, lesion_mask, input_size, patch_size, resize_info, radius_px):
    '''Return a D-vector for a slice with a nonempty lesion and rim.'''
    lesion, rim = compute_patch_mask_weights(
        lesion_mask, input_size, patch_size, resize_info,
        ring_dilate_pixels=radius_px,
    )
    if not lesion.any() or not rim.any():
        raise ValueError("This example requires a nonempty lesion and rim.")
    if tokens.ndim != 2 or len(tokens) != len(lesion):
        raise ValueError("Supply one row of patch tokens per patch, without special tokens.")
    return maskpool_embeddings(tokens, lesion, rim, variant="delta")
```

Use a binary lesion mask and a token grid from the same slice. If the source annotation contains multiple classes, select the lesion label first. The function treats every positive mask value as foreground. See [input conventions](SUMMARY.md) for grid alignment, radius units and empty regions.

## What is available

This release provides the readout and example configurations. The synthetic test exercises the pooling operation. It cannot reproduce patient-level AUCs or evaluate a segmentation or classification model.

The earlier training example in `example.py` imports `oracle_upper_bound_v2.py`, which depends on the project-specific `oracle_upper_bound.py`. That dependency, clinical training data, fitted models, split records and patient predictions are outside this release. For a runnable starting point use `check_delta.py`.

The external [DOLCHID v1 dataset](https://doi.org/10.6084/m9.figshare.30156622.v1) is distributed separately. Its license applies to that dataset.
