"""Image compression with k-means: keep only the k most useful colours.

A colour picture stores 3 numbers for every pixel, red, green and blue, each
from 0 to 255: 24 bits per pixel. If we pick a palette of k colours instead,
each pixel only needs the number of its palette colour, which takes log2(k)
bits. With 16 colours that is 4 bits instead of 24.

Which k colours? Treat every pixel as a point in 3D colour space and run
k-means on those points. Each group's centre is the mean colour of its pixels,
and k-means places the centres so that the pixels are as close to them as
possible. That is exactly what a good palette needs.

The picture is a sunset drawn with NumPy below, with a little random noise so
that it has thousands of slightly different colours, as a photo would.

Run from the main folder: python -m projects.image_colours
"""

import numpy as np

from mlscratch.kmeans import KMeans

HEIGHT, WIDTH = 48, 64


def draw_sunset(seed=0):
    """A made-up picture: sky, sun, sea and the sun's reflection on the water."""
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH]
    horizon = 30
    picture = np.zeros((HEIGHT, WIDTH, 3))
    # Sky: deep blue at the top, fading to orange at the horizon.
    t = (rows / horizon)[..., None]
    picture[:] = (1 - t) * [30, 40, 110] + t * [250, 150, 60]
    # Sun: a yellow disc.
    sun = (rows - 22) ** 2 + (cols - 44) ** 2 < 7**2
    picture[sun] = [255, 230, 120]
    # Sea: dark blue below the horizon, a little lighter further away.
    sea = rows >= horizon
    depth = ((rows - horizon) / (HEIGHT - horizon))[..., None]
    picture[sea] = ((1 - depth) * [40, 70, 120] + depth * [10, 25, 60])[sea]
    # Reflection: broken stripes of sunlight under the sun.
    reflection = sea & (np.abs(cols - 44) < 6 - (rows - horizon) / 4) & (rows % 3 != 0)
    picture[reflection] = [240, 170, 80]
    noise = np.random.default_rng(seed).normal(0, 4, picture.shape)
    return np.clip(np.round(picture + noise), 0, 255)


def error(picture, compressed):
    """Root mean squared error, in steps of the 0 to 255 scale."""
    return np.sqrt(np.mean((picture - compressed) ** 2))


def show(labels, centres):
    """Draw the picture in text: darker palette colours get lighter characters."""
    brightness = centres.mean(axis=1)
    rank = np.argsort(np.argsort(brightness))  # 0 for the darkest colour
    chars = np.array(list(" .:-=+*#%@"))[np.round(rank * 9 / max(len(centres) - 1, 1)).astype(int)]
    image = chars[labels.reshape(HEIGHT, WIDTH)]
    for row in image[::2]:  # every second row, because characters are tall
        print("  " + "".join(row))


def main():
    picture = draw_sunset()
    pixels = picture.reshape(-1, 3)
    colours = len(np.unique(pixels, axis=0))
    print(f"A made-up {WIDTH} x {HEIGHT} sunset with {colours} different colours\n")

    print(" colours   bits per pixel   size of the original   error (0 to 255)")
    for k in (2, 4, 8, 16, 32):
        model = KMeans(k=k, restarts=3).fit(pixels)
        compressed = model.centers_[model.labels_]
        bits = np.log2(k) * len(pixels) + 24 * k  # the labels, and the palette itself
        print(f"{k:8} {np.log2(k):12.0f} {bits / (24 * len(pixels)):18.1%} "
              f"{error(pixels, compressed):17.1f}")
        if k == 8:
            eight = model

    # The 8 corners of the colour cube are a fixed palette of 8 colours: every
    # channel is either 0 or 255. k-means instead puts its 8 colours where the
    # pixels actually are.
    corners = np.where(pixels >= 128, 255.0, 0.0)
    print(f"\n8 colours that k-means chose: error {error(pixels, eight.centers_[eight.labels_]):.1f}")
    print(f"8 fixed colours (each channel 0 or 255): error {error(pixels, corners):.1f}")

    print("\nThe palette that k-means chose (red, green, blue):")
    for colour, share in zip(eight.centers_.round(), np.bincount(eight.labels_) / len(pixels)):
        print(f"  {colour.astype(int)}  {share:5.1%} of the pixels")
    print("\nThe picture with 8 colours, darkest as a space, brightest as @:")
    show(eight.labels_, eight.centers_)


if __name__ == "__main__":
    main()
