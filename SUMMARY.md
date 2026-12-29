# Inputs to the public pooling functions

## Matching a mask to the token grid

- `mask_yx` is a 2D binary lesion mask in the coordinate system of the original slice.
- `resize_info` is the tuple `(scale, pad_top, pad_left, resized_height, resized_width)` for that slice. The mask follows the resize and padding used for the image.
- `input_size` is the side length of the square encoder canvas. Choose a size divisible by `patch_size`.
- `feats_np` has shape `(N, D)`. Use row-major patch tokens without class or register tokens. Here `N = (input_size // patch_size) ** 2`.

## Radius and weights

The public helper resizes the binary mask by nearest neighbor and pads it to the canvas. It scales the pixel radius supplied by the caller and caps the resulting integer at 30 canvas pixels. It dilates the mask on the canvas and removes the lesion to form the exterior rim. Average pooling gives fractional occupancy within each patch. Each region is then normalized separately.

The helper accepts a radius in original-image pixels. A value of 20 in an example configuration is a pixel count. Physical widths in millimetres require the image spacing and any preprocessing transforms. The synthetic example uses unit scale and a one-pixel radius.

## Selecting the output

Select `variant="delta"` to get a single D-dimensional difference vector. Use `variant="lesion"` to recover the lesion mean. With an empty region the low-level pooling helper falls back to the mean of all patch tokens for that region. The example in the README rejects empty regions explicitly. The helper's whole-grid mean includes padding and should not be interpreted as valid-region global pooling.

For a worked example, see [SETUP.md](SETUP.md).
