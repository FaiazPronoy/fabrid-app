import numpy as np

GABOR_ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)


def clahe(pixels: np.ndarray, clip: float, tile: int) -> np.ndarray:
    import cv2

    lab = cv2.cvtColor(np.ascontiguousarray(pixels, dtype=np.uint8), cv2.COLOR_RGB2LAB)
    light, a, b = cv2.split(lab)
    equaliser = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile)))
    return cv2.cvtColor(cv2.merge([equaliser.apply(light), a, b]), cv2.COLOR_LAB2RGB)


def gabor(
    pixels: np.ndarray, frequency: float, sigma: float, gamma: float, strength: float
) -> np.ndarray:
    import cv2

    rgb = np.ascontiguousarray(pixels, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    size = max(7, int(round(sigma * 6)) | 1)
    wavelength = 1.0 / max(frequency, 1e-3)
    responses = []
    for theta in GABOR_ANGLES:
        kernel = cv2.getGaborKernel(
            (size, size), sigma, theta, wavelength, gamma, 0, ktype=cv2.CV_32F
        )
        responses.append(np.abs(cv2.filter2D(gray, cv2.CV_32F, kernel)))
    response = np.max(np.stack(responses, axis=0), axis=0)
    response = (response - response.min()) / (response.max() - response.min() + 1e-8)
    mixed = rgb.astype(np.float32) * (1.0 - strength) + 255.0 * response[..., None] * strength
    return np.clip(mixed, 0, 255).astype(np.uint8)


def clahe_gabor(pixels: np.ndarray, settings: dict) -> np.ndarray:
    equalised = clahe(pixels, settings["clahe_clip"], settings["clahe_tile"])
    return gabor(
        equalised,
        settings["gabor_frequency"],
        settings["gabor_sigma"],
        settings["gabor_gamma"],
        settings["gabor_strength"],
    )
