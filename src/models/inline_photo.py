"""Private, inline ranking images. No paths, URLs or original bytes are cached."""
from __future__ import annotations

import base64
import io
import warnings

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

CARD_BYTES = 10 * 1024**2
FOUND_BYTES = 256 * 1024
PIXEL_LIMIT = 20_000_000


def decode_photo(encoded: str, *, found: bool) -> bytes:
    limit = FOUND_BYTES if found else CARD_BYTES
    if not encoded or len(encoded) > 4 * ((limit + 2) // 3):
        raise ValueError("Image outside size limits")
    raw = base64.b64decode(encoded, validate=True)
    if not 0 < len(raw) <= limit:
        raise ValueError("Image outside size limits")
    return raw


def read_photo(raw: bytes, *, found: bool) -> Image.Image:
    formats = ["JPEG"] if found else ["JPEG", "PNG", "WEBP"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(raw), formats=formats) as source:
            if (source.width * source.height > PIXEL_LIMIT or getattr(source, "is_animated", False)
                    or (found and max(source.size) > 768)):
                raise ValueError("Unsupported dimensions or animation")
            source.thumbnail((768, 768))
            oriented = ImageOps.exif_transpose(source).convert("RGBA")
            image = Image.new("RGB", oriented.size, (127, 127, 127))
            image.paste(oriented, mask=oriented.getchannel("A"))
    return isolate_item(image)


def isolate_item(image: Image.Image) -> Image.Image:
    """Only mask a single distinct object on a reasonably uniform background."""
    w, h = image.size
    if min(w, h) < 48:
        return image
    rgb = np.asarray(image, dtype=np.float32)
    band = max(2, min(w, h) // 35)
    edge = np.vstack([part.reshape(-1, 3) for part in (
        rgb[:band], rgb[-band:], rgb[:, :band], rgb[:, -band:],
    )])
    background = np.median(edge, axis=0)
    spread = float(np.percentile(np.linalg.norm(edge - background, axis=1), 90))
    if spread > 65:
        return image
    contrast = np.linalg.norm(rgb - background, axis=2)
    foreground = contrast > max(40, spread * 1.7)
    # Avoid cutting through an object at the frame edge.
    if np.mean(np.concatenate((foreground[0], foreground[-1], foreground[:, 0], foreground[:, -1]))) > 0.035:
        return image
    mask = ndimage.binary_closing(foreground, iterations=2)
    mask = ndimage.binary_opening(mask)
    groups, count = ndimage.label(mask)
    if not count:
        return image
    areas = np.bincount(groups.ravel())[1:]
    label = int(np.argmax(areas)) + 1
    area = int(areas[label - 1])
    if not 0.04 * w * h <= area <= 0.82 * w * h or area < 0.8 * areas.sum():
        return image
    region = ndimage.binary_fill_holes(groups == label)
    ys, xs = np.nonzero(region)
    left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    if min(left, top, w-right, h-bottom) <= 2:
        return image
    margin = max(3, round(0.09 * max(right-left, bottom-top)))
    matte = Image.fromarray(region.astype(np.uint8) * 255)
    result = Image.new("RGB", image.size, (127, 127, 127))
    result.paste(image, mask=matte)
    return result.crop((max(0, left-margin), max(0, top-margin), min(w, right+margin), min(h, bottom+margin)))
