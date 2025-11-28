from huggingface_hub import snapshot_download
from PIL import Image
import argparse

import tensorflow as tf
import numpy as np


def _pick_best_output(tensors_dict):
    best_key, best_val, best_area = None, None, -1
    for k, v in tensors_dict.items():
        shape = v.shape
        if len(shape) == 4 and shape[-1] == 3:
            h, w = int(shape[1]), int(shape[2])
            area = h * w
            if area > best_area:
                best_key, best_val, best_area = k, v, area
    if best_val is None:
        # Fallback: take the first tensor
        best_key, best_val = next(iter(tensors_dict.items()))
    return best_key, best_val


def _window_positions(length, tile, stride):
    starts = list(range(0, max(length - tile, 0) + 1, stride))
    if not starts or starts[-1] + tile < length:
        starts.append(max(length - tile, 0))
    return sorted(set(starts))


def deblur_fullres_np(image_np, infer_fn, tile=256, overlap=64):
    h, w, _ = image_np.shape
    stride = max(tile - overlap, 1)

    # If smaller than tile, pad reflectively to tile size
    pad_h = max(tile - h, 0)
    pad_w = max(tile - w, 0)
    if pad_h > 0 or pad_w > 0:
        image_np = np.pad(
            image_np,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode="reflect",
        )
    H, W, _ = image_np.shape

    out_acc = np.zeros((H, W, 3), dtype=np.float32)
    wt_acc = np.zeros((H, W, 1), dtype=np.float32)

    y_starts = _window_positions(H, tile, stride)
    x_starts = _window_positions(W, tile, stride)

    for y0 in y_starts:
        for x0 in x_starts:
            tile_np = image_np[y0 : y0 + tile, x0 : x0 + tile, :]
            t = tf.convert_to_tensor(tile_np, dtype=tf.float32) / 255.0
            outputs = infer_fn(input_1=tf.expand_dims(t, 0))
            _, t_out = _pick_best_output(outputs)
            t_out = t_out[0].numpy()  # (tile, tile, 3), float32, [0,1]

            out_acc[y0 : y0 + tile, x0 : x0 + tile, :] += t_out
            wt_acc[y0 : y0 + tile, x0 : x0 + tile, 0] += 1.0

    out = out_acc / np.maximum(wt_acc, 1e-8)
    out = out[:h, :w, :]  # crop back to original size
    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="/root/csz/public-data/CA-1M/by_obj_id/train_scenes/49739628/f625226c-706b-4b24-8ca2-7e0f45525038/raw_jpg/1870864682708.jpg",
        help="Input image path",
    )
    parser.add_argument("--tile", type=int, default=256, help="Tile size (model input)")
    parser.add_argument("--overlap", type=int, default=64, help="Tile overlap in pixels")
    parser.add_argument("--passes", type=int, default=1, help="Number of deblurring passes")
    parser.add_argument("--blend", type=float, default=1.0, help="Blend ratio with original [0-1]")
    parser.add_argument(
        "--model",
        default="google/maxim-s3-deblurring-reds",
        help="Hugging Face model repo id",
    )
    parser.add_argument(
        "--out",
        default="/root/csz/code/Lasa1M/Debug/deblur.png",
        help="Output image path",
    )
    args = parser.parse_args()

    # Load image
    image = Image.open(args.input).convert("RGB")
    image_np = np.array(image)

    # Load TF SavedModel from the Hub (compatible with Keras 3)
    model_dir = snapshot_download(args.model)
    saved = tf.saved_model.load(model_dir)
    infer = saved.signatures["serving_default"]

    # Full-resolution deblurring by tiled inference (multi-pass)
    orig = image_np.copy()
    cur = image_np
    for p in range(max(args.passes, 1)):
        pred = deblur_fullres_np(cur, infer_fn=infer, tile=args.tile, overlap=args.overlap)
        cur = pred

    # Optional blending with original to control strength
    alpha = float(np.clip(args.blend, 0.0, 1.0))
    if alpha < 1.0:
        pred = (alpha * pred.astype(np.float32) + (1 - alpha) * orig.astype(np.float32)).round().clip(0, 255).astype(np.uint8)

    # Save
    Image.fromarray(pred).save(args.out)
    print(
        f"Saved deblurred image to: {args.out} (size: {pred.shape[1]}x{pred.shape[0]}), "
        f"passes={args.passes}, overlap={args.overlap}, blend={alpha}, model={args.model}"
    )


if __name__ == "__main__":
    main()
