"""
Removes frame content that reveals the class or the hospital instead of the tissue.

In HyperKvasir the green endoscope-position box is in almost every cecum, BBPS 2-3 and
impacted-stool image but in only 2% of polyp images. LIMUC frames have fixed black masks. Here the box
is painted black, the empty border is cropped, and training adds random black corners so
that a black corner carries little information about the source.
"""
import numpy as np
from PIL import Image
from scipy import ndimage

SCAN = 160  # detection runs on a small copy


def _small(im):
    s = SCAN / max(im.size)
    size = (max(1, round(im.width * s)), max(1, round(im.height * s)))
    return np.asarray(im.resize(size, Image.NEAREST)).astype(int)


def find_box(im):
    """(left, top, right, bottom) of the green box in pixels, or None."""
    a = _small(im)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    green = (g - r > 70) & (g - b > 10) & (b - r > 40)
    parts, n = ndimage.label(green)
    if not n:
        return None
    k = np.bincount(parts.ravel())[1:].argmax() + 1
    ys, xs = np.where(parts == k)
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    # large, uniform and rectangular: dyed tissue is none of these
    if len(ys) < 0.02 * green.size or len(ys) < 0.7 * (bottom - top) * (right - left):
        return None
    fx, fy, m = im.width / a.shape[1], im.height / a.shape[0], 2
    return (max(0, int((left - m) * fx)), max(0, int((top - m) * fy)),
            min(im.width, int((right + m) * fx)), min(im.height, int((bottom + m) * fy)))


def content_box(im, dark=30, share=0.1):
    """Bounding box of rows and columns with enough bright pixels; the whole image if unclear."""
    a = _small(im).max(axis=2) > dark
    ys, xs = np.where(a.mean(1) > share)[0], np.where(a.mean(0) > share)[0]
    if len(ys) < 0.4 * a.shape[0] or len(xs) < 0.4 * a.shape[1]:
        return (0, 0, im.width, im.height)  # a genuinely dark image: do not crop
    fx, fy = im.width / a.shape[1], im.height / a.shape[0]
    return (int(xs[0] * fx), int(ys[0] * fy), min(im.width, int(np.ceil((xs[-1] + 1) * fx))),
            min(im.height, int(np.ceil((ys[-1] + 1) * fy))))


def clean_frame(im):
    im = im.convert("RGB")
    box = find_box(im)
    if box:
        im = im.copy()
        im.paste((0, 0, 0), box)
    return im.crop(content_box(im))


class RandomCorners:
    """Paints each corner black with probability p, up to max_size of each side. Uses torch's RNG."""

    def __init__(self, p=0.3, max_size=0.35):
        self.p, self.max_size = p, max_size

    def __call__(self, im):
        import torch
        im = im.copy()
        w, h = im.size
        for right in (0, 1):
            for bottom in (0, 1):
                u, a, b = torch.rand(3).tolist()
                if u < self.p:
                    cw, ch = int(w * self.max_size * a), int(h * self.max_size * b)
                    x, y = right * (w - cw), bottom * (h - ch)
                    im.paste((0, 0, 0), (x, y, x + cw, y + ch))
        return im
