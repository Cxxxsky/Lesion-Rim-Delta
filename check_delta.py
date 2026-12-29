"""Self-contained check of the public lesion/rim pooling functions.

Save beside evidence_readout.py. Python 3 with numpy and torch is sufficient.
Run: python check_delta.py
The synthetic test checks spatial weighting and subtraction, not clinical performance.
No model, images, project-specific modules, downloads, identifiers or real patients are used.
"""
from __future__ import annotations
import numpy as np
import torch
from evidence_readout import compute_patch_mask_weights, maskpool_embeddings

def demo():
    # An 8 x 8 image, a centered 4 x 4 mask and four rows of four tokens.
    # A one-pixel exterior rim occupies 36 - 16 = 20 pixels.
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 1
    lesion, rim = compute_patch_mask_weights(
        mask, input_size=8, patch_size=2,
        resize_info=(1.0, 0, 0, 8, 8), ring_dilate_pixels=1,
    )
    expected_l = np.array([[0,0,0,0], [0,4,4,0], [0,4,4,0], [0,0,0,0]]) / 16
    expected_r = np.array([[1,2,2,1], [2,0,0,2], [2,0,0,2], [1,2,2,1]]) / 20
    np.testing.assert_allclose(lesion.reshape(4,4), expected_l)
    np.testing.assert_allclose(rim.reshape(4,4), expected_r)
    # Nonlinear toy features make it possible to see a nonzero contrast.
    k = np.arange(16, dtype=np.float32)
    tokens = np.column_stack((k / 16, (k / 16) ** 2, (k % 3 == 0).astype(np.float32)))
    result = maskpool_embeddings(tokens, lesion, rim, variant="delta")
    expected = (expected_l - expected_r).ravel() @ tokens
    np.testing.assert_allclose(result, expected, atol=1e-6)
    np.testing.assert_allclose(maskpool_embeddings(tokens, lesion, rim, variant="lesion"),
                               expected_l.ravel() @ tokens, atol=1e-6)
    assert result.shape == (3,) and not np.allclose(result, 0)
    # Adding the same offset to every token must cancel in the contrast.
    offset = np.array([0.3, -1.0, 2.0], dtype=np.float32)
    np.testing.assert_allclose(maskpool_embeddings(tokens + offset, lesion, rim, variant="delta"),
                               result, atol=1e-6)
    # A patch with only one lesion pixel contributes one third of the weight
    # when the adjacent patch contains two. This tests fractional coverage.
    small = np.zeros_like(mask)
    small[2, 1:4] = 1
    fractional, _ = compute_patch_mask_weights(small, 8, 2, (1., 0, 0, 8, 8), 1)
    np.testing.assert_allclose(fractional[[4, 5]], [1/3, 2/3], atol=1e-6)
    print("PASS: fractional occupancy, rim, lesion-only pooling, Delta and shared offset.")
    print("Synthetic Delta:", np.round(result, 6))
    print("NumPy", np.__version__, "PyTorch", torch.__version__)

if __name__ == "__main__":
    demo()

