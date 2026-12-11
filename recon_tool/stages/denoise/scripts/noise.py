"""Step 1 — adding noise.

To judge a denoiser we need to know what the image SHOULD look like.
So we start from a clean image and add noise ourselves.

Model: noisy = clean + n, where every pixel gets its own random number n
drawn from a Gaussian (bell curve) with mean 0 and standard deviation sigma.
"""
import numpy as np


def add_gaussian_noise(clean, sigma, seed=0):
    """clean: image with values 0-255. sigma: noise strength, also in 0-255 units."""
    rng = np.random.default_rng(seed)               # fixed seed -> same noise every run
    noise = rng.normal(0.0, sigma, size=clean.shape)  # one random number per pixel
    return clean + noise


# Step 9d — brightness-dependent noise (closer to a real sensor).
# A camera pixel counts photons. Photon arrival is random (Poisson), so the
# noise variance grows with the signal: variance = a * brightness + b^2.
# b is the "read noise" floor in the dark, a sets how fast noise grows with light.
# (After a phone's tone curve the picture changes again, but the point stands:
# the noise level is NOT the same everywhere in the image.)
def add_poisson_gaussian(clean, a, b, seed=0):
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(a * np.clip(clean, 0, 255) + b**2)       # a different sigma at every pixel
    return clean + rng.normal(0.0, 1.0, size=clean.shape) * sigma
