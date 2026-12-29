"""Basic checks that run before a prediction is shown.

These are hand-set rules, not a trained model. A cataract blurs the retina for
real, so blur gives a note and never blocks an image.
"""
import cv2
import numpy as np

from .preprocess import crop_to_retina

MIN_SIDE = 200


def check_quality(img):
    """Return (usable, notes) for an RGB uint8 image."""
    notes, usable = [], True
    if min(img.shape[:2]) < MIN_SIDE:
        notes.append(f"Low resolution ({img.shape[1]}x{img.shape[0]}). "
                     f"Use at least {MIN_SIDE}px per side.")
        usable = False

    retina = cv2.resize(crop_to_retina(img), (256, 256), interpolation=cv2.INTER_AREA)
    inside = retina.max(axis=2) > 12
    if inside.mean() < 0.2:
        return False, notes + ["Almost the whole image is black."]
    pixels = retina[inside].astype(np.float32)
    red, green, blue = pixels.mean(axis=0)
    brightness = pixels.mean()

    # Fundus photos are red to yellow. Greyscale scans and most ordinary photos are not.
    if red - blue < 5 and abs(red - green) < 8:
        notes.append("The colours do not look like a fundus photograph.")
        usable = False
    if brightness < 25:
        notes.append("Very dark image.")
    elif brightness > 225:
        notes.append("Overexposed image.")
    grey = cv2.cvtColor(retina, cv2.COLOR_RGB2GRAY)
    centre = grey[64:192, 64:192]
    if cv2.Laplacian(centre, cv2.CV_64F).var() < 6:
        notes.append("Little visible detail: out of focus, or a cloudy lens.")
    return usable, notes
