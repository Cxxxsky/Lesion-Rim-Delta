# Run the synthetic Delta check

Use a fresh Python environment or an existing environment with NumPy and PyTorch. The check has been tested on CPU with Python 3.12. From the repository root, run

```bash
python -m pip install numpy torch
python check_delta.py
```

Skip installation if both packages are already available. The check needs only `check_delta.py` and `evidence_readout.py`. The broader package list in `requirements.txt` belongs to the experimental workflow.

## What the check computes

In an 8 × 8 image the central 4 × 4 square is the lesion. A one-pixel dilation expands it to 6 × 6 pixels. Removing the lesion leaves 20 rim pixels. With 2 × 2 patches, the per-patch pixel counts are

```text
Lesion (sum 16)       Rim (sum 20)
 0  0  0  0            1  2  2  1
 0  4  4  0            2  0  0  2
 0  4  4  0            2  0  0  2
 0  0  0  0            1  2  2  1
```

After normalization, each matrix sums to one. The script uses these hand-calculated matrices to check the implementation independently. It then computes the difference of two weighted feature means and repeats the operation after adding the same three-dimensional offset to all tokens. The offset cancels because both weight vectors sum to one.

A second mask covers one pixel in one patch and two in its neighbor. Their normalized weights must equal 1/3 and 2/3.

## Interpreting the result

`PASS` confirms the stated synthetic cases. If Python reports a missing `oracle_upper_bound` module, check which file you ran. The historical training example depends on additional research files. The pooling check imports `evidence_readout` directly.
