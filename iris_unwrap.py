import sys
import os
import cv2
import numpy as np


X_P = 3.0   # dzielnik progu zrenicy  (prog = srednia / X_P)
X_I = 1.9   # dzielnik progu teczowki (prog = srednia / X_I)

OUT_COLS = 512
OUT_ROWS = 64


def to_grayscale(bgr: np.ndarray) -> np.ndarray:
    # konwersja do skali szarosci wspolczynnikami ITU-R 601
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    return 0.299 * r + 0.587 * g + 0.114 * b


def mean_intensity(gray: np.ndarray) -> float:
    h, w = gray.shape
    return float(np.sum(gray)) / (h * w)


def binarize(gray: np.ndarray, threshold: float) -> np.ndarray:
    # binaryzacja: piksele ciemniejsze niz prog -> 255, reszta -> 0
    return np.where(gray < threshold, np.uint8(255), np.uint8(0))


def largest_component(binary: np.ndarray) -> np.ndarray:
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_labels < 2:
        return binary
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest, np.uint8(255), np.uint8(0))


def detect_pupil(gray: np.ndarray) -> tuple:
    h, w = gray.shape
    blurred = cv2.GaussianBlur(gray.astype(np.uint8), (7, 7), 0).astype(np.float32)

    P  = mean_intensity(blurred)
    binary = binarize(blurred, P / X_P)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask,   cv2.MORPH_OPEN,  k_open)
    mask = largest_component(mask)

    h_proj = mask.sum(axis=1).astype(float)
    v_proj = mask.sum(axis=0).astype(float)

    rows = np.where(h_proj > 0)[0]
    cols = np.where(v_proj > 0)[0]
    if rows.size == 0 or cols.size == 0:
        return w // 2, h // 2, min(h, w) // 8

    cy = int((rows[0] + rows[-1]) / 2)
    cx = int((cols[0] + cols[-1]) / 2)

    def fwhm_half(proj):
        peak = proj.max()
        if peak == 0:
            return 4
        above = np.where(proj > peak / 2)[0]
        return float(above[-1] - above[0]) / 2 if len(above) > 1 else 4

    rp = max(4, int((fwhm_half(h_proj) + fwhm_half(v_proj)) / 2))
    return cx, cy, rp


def detect_iris_radius(gray: np.ndarray, cx: int, cy: int, rp: int) -> int:
    h, w = gray.shape
    blurred = cv2.GaussianBlur(gray.astype(np.uint8), (7, 7), 0).astype(np.float32)

    P  = mean_intensity(blurred)
    binary = binarize(blurred, P / X_I)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask,   cv2.MORPH_OPEN,  k_open)
    mask = largest_component(mask)

    # projekcja radialna: mediana odleglosci granicy teczowki od srodka
    r_max_possible = int(min(cx, cy, w - cx, h - cy) * 0.95)
    thetas = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    radii_found = []
    for th in thetas:
        cos_t, sin_t = np.cos(th), np.sin(th)
        last_r = rp
        for r in range(int(rp * 1.1), r_max_possible):
            x = int(round(cx + r * cos_t))
            y = int(round(cy + r * sin_t))
            if 0 <= x < w and 0 <= y < h and mask[y, x] > 0:
                last_r = r
        radii_found.append(last_r)

    ri = int(np.median(radii_found))
    return max(ri, int(rp * 1.35) + 1)


def unroll_iris(gray: np.ndarray, cx: int, cy: int, r_pupil: int, r_iris: int) -> np.ndarray:
    # rozwinięcie teczowki do prostokata: model gumoweej plachty Daugmana
    h, w = gray.shape
    thetas  = np.linspace(0.0, 2.0 * np.pi, OUT_COLS, endpoint=False, dtype=np.float32)
    r_norms = np.linspace(0.0, 1.0, OUT_ROWS, dtype=np.float32)

    r_grid = r_pupil + np.tile(r_norms[:, np.newaxis], (1, OUT_COLS)) * (r_iris - r_pupil)
    theta_grid = np.tile(thetas, (OUT_ROWS, 1))

    map_x = (cx + r_grid * np.cos(theta_grid)).astype(np.float32)
    map_y = (cy + r_grid * np.sin(theta_grid)).astype(np.float32)

    return cv2.remap(gray.astype(np.uint8), map_x, map_y,
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ---- SEKCJA 2 ----

GABOR_F           = 10.0   # czestotliwosc falki Gabora; sigma = 1/2*pi*f
N_BANDS           = 8      # liczba pasow radialnych
N_ANGULAR         = 128    # probek katowych na pas (= liczba falek)
HAMMING_THRESHOLD = 0.2467   # HD < prog -> ta sama osoba


def extract_band_signals(unwrapped: np.ndarray) -> list:
    n_radial, n_angular = unwrapped.shape
    band_h = n_radial // N_BANDS

    thetas_deg = np.linspace(0, 360, n_angular, endpoint=False)
    eyelid = ((thetas_deg >= 250) & (thetas_deg <= 290)) | \
             ((thetas_deg >= 70)  & (thetas_deg <= 110))

    signals = []
    for b in range(N_BANDS):
        band  = unwrapped[b * band_h:(b + 1) * band_h, :]
        rows  = np.arange(band_h, dtype=float)
        w_rad = np.exp(-(rows - (band_h - 1) / 2.0) ** 2 / (band_h / 4.0) ** 2)
        w_rad /= w_rad.sum()

        # usrednianie radialne oknem Gaussa -> sygnal 1D
        signal = (band * w_rad[:, None]).sum(axis=0)

        valid = signal[~eyelid]
        mu  = valid.mean() if valid.size else signal.mean()
        std = valid.std()  if valid.size else 1.0
        signal = (signal - mu) / (std if std > 1e-6 else 1.0)
        signal[eyelid] = 0.0
        signals.append(signal)

    return signals


def encode_gabor_band(signal: np.ndarray, f: float = GABOR_F) -> np.ndarray:
    if len(signal) != N_ANGULAR:
        signal = np.interp(np.linspace(0, len(signal) - 1, N_ANGULAR),
                           np.arange(len(signal)), signal)
    xi    = np.arange(N_ANGULAR, dtype=float)
    sigma = 0.5 * np.pi * f          # sigma = 1/2*pi*f (uwaga 1 w specyfikacji)

    xk  = xi[:, None]
    xi_ = xi[None, :]
    coeffs = (signal[None, :] *
              np.exp(-(xi_ - xk) ** 2 / sigma ** 2) *
              np.exp(-1j * 2 * np.pi * f * xi_)).sum(axis=1)

    bits = np.empty(2 * N_ANGULAR, dtype=np.uint8)
    bits[0::2] = (np.imag(coeffs) < 0).astype(np.uint8)
    bits[1::2] = (np.real(coeffs) < 0).astype(np.uint8)
    return bits


def compute_iris_code(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray.astype(np.uint8), (5, 5), 0).astype(np.float32)
    cx, cy, rp = detect_pupil(blurred)
    ri = detect_iris_radius(blurred, cx, cy, rp)
    if ri <= rp:
        ri = int(rp * 2.2)
    unwrapped = unroll_iris(blurred, cx, cy, rp, ri)
    signals   = extract_band_signals(unwrapped)
    return np.concatenate([encode_gabor_band(s) for s in signals])


def hamming_distance(code1: np.ndarray, code2: np.ndarray, n_rotations: int = 15) -> float:
    c1 = code1.reshape(N_BANDS, -1)
    c2 = code2.reshape(N_BANDS, -1)
    min_hd = 1.0
    for shift in range(-n_rotations, n_rotations + 1):
        hd = float(np.mean(c1 != np.roll(c2, shift * 2, axis=1)))
        if hd < min_hd:
            min_hd = hd
    return min_hd


def process_image(image_path: str) -> tuple:
    bgr = cv2.imread(image_path)
    if bgr is None:
        print(f"Cannot read image: {image_path}")
        sys.exit(1)

    os.makedirs("output", exist_ok=True)
    stem = os.path.splitext(os.path.basename(image_path))[0]

    gray = to_grayscale(bgr)

    cx, cy, r_pupil = detect_pupil(gray)
    r_iris = detect_iris_radius(gray, cx, cy, r_pupil)
    if r_iris <= r_pupil:
        r_iris = int(r_pupil * 2.5)

    print(f"  Pupil  — center: ({cx}, {cy}), radius: {r_pupil}px")
    print(f"  Iris   — center: ({cx}, {cy}), radius: {r_iris}px")

    debug = bgr.copy()
    cv2.circle(debug, (cx, cy), r_pupil, (0, 0, 255), 2)
    cv2.circle(debug, (cx, cy), r_iris,  (0, 0, 255), 2)
    cv2.imwrite(os.path.join("output", f"{stem}_circles.png"), debug)

    unrolled = unroll_iris(gray, cx, cy, r_pupil, r_iris)
    cv2.imwrite(os.path.join("output", f"{stem}_unrolled.png"), unrolled)

    signals  = extract_band_signals(unrolled)
    code     = np.concatenate([encode_gabor_band(s) for s in signals])
    code_img = (code.reshape(32, 64) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join("output", f"{stem}_iriscode.png"), code_img)
    print(f"  Saved: output/{stem}_circles.png, _unrolled.png, _iriscode.png")

    return code


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python iris_unwrap.py <image>            # przetworz jeden obraz")
        print("  python iris_unwrap.py <image1> <image2>  # porownaj dwie teczowki")
        sys.exit(1)

    for path in sys.argv[1:]:
        if not os.path.isfile(path):
            print(f"File not found: {path}")
            sys.exit(1)

    if len(sys.argv) == 2:
        print(f"[1] {sys.argv[1]}")
        process_image(sys.argv[1])

    else:
        print(f"[1] {sys.argv[1]}")
        code1 = process_image(sys.argv[1])
        print(f"[2] {sys.argv[2]}")
        code2 = process_image(sys.argv[2])

        # ---- SEKCJA 2 ----
        hd   = hamming_distance(code1, code2)
        same = hd < HAMMING_THRESHOLD
        print()
        print(f"  Odleglosc Hamminga : {hd:.4f}")
        print(f"  Prog decyzyjny     : {HAMMING_THRESHOLD}")
        print(f"  Wynik              : {'TA SAMA OSOBA' if same else 'INNA OSOBA'}")


if __name__ == "__main__":
    main()
