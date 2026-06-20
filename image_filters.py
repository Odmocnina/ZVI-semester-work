import numpy as np
import cv2

def apply_frequency_filter_lib_color(image_array, cutoff, filter_type='low'):
    if len(image_array.shape) != 3 or image_array.shape[2] != 3:
        raise ValueError("Obrázek musí být RGB.")

    filtered_image = np.zeros_like(image_array, dtype=np.uint8)

    for c in range(3):
        channel = image_array[:, :, c].astype(np.float32)

        # Aplikuj DFT pomocí OpenCV
        dft = cv2.dft(channel, flags=cv2.DFT_COMPLEX_OUTPUT)
        dft_shifted = np.fft.fftshift(dft, axes=[0, 1])

        # Vytvoř masku
        rows, cols = channel.shape
        crow, ccol = rows // 2, cols // 2
        mask = np.zeros((rows, cols, 2), np.float32)

        for i in range(rows):
            for j in range(cols):
                distance = np.sqrt((i - crow) ** 2 + (j - ccol) ** 2)
                if (filter_type == 'low' and distance <= cutoff) or (filter_type == 'high' and distance > cutoff):
                    mask[i, j] = [1, 1]

        # Aplikuj masku
        fshift = dft_shifted * mask

        # Inverzní DFT
        f_ishift = np.fft.ifftshift(fshift, axes=[0, 1])
        img_back = cv2.idft(f_ishift)
        img_back = cv2.magnitude(img_back[:, :, 0], img_back[:, :, 1])

        # Normalizuj a ulož
        filtered_image[:, :, c] = np.clip(img_back, 0, 255)

    return filtered_image.astype(np.uint8)

def apply_frequency_filter_manual_color(image_array, cutoff, filter_type='low'):
    if len(image_array.shape) != 3 or image_array.shape[2] != 3:
        raise ValueError("Obrázek musí být RGB.")
    
    filtered_image = np.zeros_like(image_array, dtype=np.uint8)

    for c in range(3):
        channel = image_array[:, :, c]
        filtered_channel = apply_frequency_filter_manual(channel, cutoff, filter_type)
        filtered_image[:, :, c] = filtered_channel

    return filtered_image

def apply_frequency_filter_lib(image_array, cutoff, filter_type='low'):
    # Pokud je obrázek černobílý (2D), převeď ho na 3D se 1 kanálem
    if len(image_array.shape) == 2:
        image_array = image_array[:, :, np.newaxis]

    if len(image_array.shape) != 3 or image_array.shape[2] not in [1, 3]:
        raise ValueError("Obrázek musí být černobílý (2D) nebo barevný (3-kanálový).")

    rows, cols = image_array.shape[:2]
    crow, ccol = rows // 2, cols // 2

    # Předpřiprav masku pro daný rozměr
    Y, X = np.ogrid[:rows, :cols]
    dist_from_center = np.sqrt((Y - crow) ** 2 + (X - ccol) ** 2)
    if filter_type == 'low':
        mask_vals = (dist_from_center <= cutoff).astype(np.float32)
    elif filter_type == 'high':
        mask_vals = (dist_from_center > cutoff).astype(np.float32)
    else:
        raise ValueError("Neplatný typ filtru: musí být 'low' nebo 'high'.")

    mask = np.zeros((rows, cols, 2), dtype=np.float32)
    mask[:, :, 0] = mask_vals
    mask[:, :, 1] = mask_vals

    # Inicializuj výstupní obrázek
    filtered_image = np.zeros_like(image_array, dtype=np.uint8)

    # Pro každý kanál (R, G, B)
    for i in range(image_array.shape[2]):
        channel = image_array[:, :, i].astype(np.float32)

        # DFT
        dft = cv2.dft(channel, flags=cv2.DFT_COMPLEX_OUTPUT)
        dft_shifted = np.fft.fftshift(dft, axes=[0, 1])

        # Aplikuj masku
        filtered_dft = dft_shifted * mask

        # Inverzní DFT
        f_ishift = np.fft.ifftshift(filtered_dft, axes=[0, 1])
        img_back = cv2.idft(f_ishift)
        magnitude = cv2.magnitude(img_back[:, :, 0], img_back[:, :, 1])

        # Normalizuj zpět do rozsahu 0–255
        normalized = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        filtered_image[:, :, i] = normalized.astype(np.uint8)

    # Pokud byl původně obrázek černobílý, vrať jen jednu složku
    if filtered_image.shape[2] == 1:
        return filtered_image[:, :, 0]
    return filtered_image

def apply_frequency_filter_lib_fft_new(image_array: np.ndarray,
                               cutoff: float,
                               filter_type: str = 'low') -> np.ndarray:
    """
    Aplikuje ideální low-/high-pass filtr v kmitočtové oblasti
    s použitím rychlé Fourierovy transformace (FFT).

    Parameters
    ----------
    image_array : np.ndarray
        Vstupní obrázek (2D – šedotónový nebo 3D – RGB/BGR).
    cutoff : float
        Poloměr prahové kruhové masky v pixelech.
    filter_type : {'low', 'high'}
        Typ filtru: 'low' (propustí nízké kmitočty) nebo 'high'.
    """
    # převod na tříkanálový / jedno-kanálový formát
    if image_array.ndim == 2:                 # (H, W) → (H, W, 1)
        image_array = image_array[..., None]
    if image_array.ndim != 3 or image_array.shape[2] not in (1, 3):
        raise ValueError("Obrázek musí být 2D (šedotónový) nebo 3-kanálový RGB/BGR.")

    rows, cols = image_array.shape[:2]
    crow, ccol = rows // 2, cols // 2

    # --- vytvoření kruhové masky ------------------------------------------------
    Y, X = np.ogrid[:rows, :cols]
    dist_from_center = np.sqrt((Y - crow)**2 + (X - ccol)**2)

    if filter_type == 'low':
        mask_vals = dist_from_center <= cutoff
    elif filter_type == 'high':
        mask_vals = dist_from_center > cutoff
    else:
        raise ValueError("filter_type musí být 'low' nebo 'high'.")

    # maska je reálná → stačí 2D pole 0/1
    mask_vals = mask_vals.astype(np.float32)

    # výstupní buffer
    filtered_image = np.empty_like(image_array, dtype=np.uint8)

    # --- zpracování po kanálech --------------------------------------------------
    for ch in range(image_array.shape[2]):
        channel = image_array[..., ch].astype(np.float32)

        # FFT (posun na střed rovnou pomocí fftshift)
        F = np.fft.fftshift(np.fft.fft2(channel))

        # aplikace masky
        F_filtered = F * mask_vals

        # inverzní FFT + opačný posun
        img_back = np.fft.ifft2(np.fft.ifftshift(F_filtered))

        # vezmeme jen reálnou část (imag. složka ~0 pro reálné vstupy)
        magnitude = np.abs(img_back)

        # normalizace na 0-255
        filtered_image[..., ch] = cv2.normalize(magnitude, None,
                                                alpha=0, beta=255,
                                                norm_type=cv2.NORM_MINMAX).astype(np.uint8)

    # pokud byl vstup šedotónový → odstraň poslední dimenzi
    return filtered_image[..., 0] if filtered_image.shape[2] == 1 else filtered_image

def apply_frequency_filter_lib_fft(image_array, cutoff, filter_type='low'):
    if len(image_array.shape) != 2:
        raise ValueError("Obrázek musí být černobílý (2D pole).")

    image_array = image_array.astype(np.float32)

    # 1. FFT
    fft = np.fft.fft2(image_array)
    fft_shifted = np.fft.fftshift(fft)

    # 2. Vytvoření masky
    rows, cols = image_array.shape
    crow, ccol = rows // 2, cols // 2

    Y, X = np.ogrid[:rows, :cols]
    dist_from_center = np.sqrt((Y - crow) ** 2 + (X - ccol) ** 2)

    if filter_type == 'low':
        mask = dist_from_center <= cutoff
    elif filter_type == 'high':
        mask = dist_from_center > cutoff
    else:
        raise ValueError("Neplatný typ filtru: musí být 'low' nebo 'high'.")

    # 3. Aplikuj masku
    filtered_fft = fft_shifted * mask

    # 4. Inverzní FFT
    fft_inverse_shift = np.fft.ifftshift(filtered_fft)
    img_back = np.fft.ifft2(fft_inverse_shift)
    img_back = np.abs(img_back)

    # 5. Normalizace výsledku
    normalized = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)

    return normalized.astype(np.uint8)

def apply_frequency_filter_lib_fft(image_array, cutoff, filter_type='low'):
    if len(image_array.shape) != 2:
        raise ValueError("Obrázek musí být černobílý (2D pole).")

    image_array = image_array.astype(np.float32)

    # 1. FFT
    fft = np.fft.fft2(image_array)
    fft_shifted = np.fft.fftshift(fft)

    # 2. Vytvoření masky
    rows, cols = image_array.shape
    crow, ccol = rows // 2, cols // 2

    Y, X = np.ogrid[:rows, :cols]
    dist_from_center = np.sqrt((Y - crow) ** 2 + (X - ccol) ** 2)

    if filter_type == 'low':
        mask = dist_from_center <= cutoff
    elif filter_type == 'high':
        mask = dist_from_center > cutoff
    else:
        raise ValueError("Neplatný typ filtru: musí být 'low' nebo 'high'.")

    # 3. Aplikuj masku
    filtered_fft = fft_shifted * mask

    # 4. Inverzní FFT
    fft_inverse_shift = np.fft.ifftshift(filtered_fft)
    img_back = np.fft.ifft2(fft_inverse_shift)
    img_back = np.abs(img_back)

    # 5. Normalizace výsledku
    normalized = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)

    return normalized.astype(np.uint8)

def manual_dft2d(image_array):
    M, N = image_array.shape
    dft_2d = np.zeros((M, N), dtype=complex)

    for k in range(M): # Index pro výstupní frekvenci (řádek)
        for l in range(N): # Index pro výstupní frekvenci (sloupec)
            sum_val = 0.0 + 0.0j # Inicializace sumy pro danou frekvenci
            for m in range(M): # Index pro vstupní pixel (řádek)
                for n in range(N): # Index pro vstupní pixel (sloupec)
                    # Exponent pro 2D DFT
                    exponent = -2j * np.pi * ((k * m / M) + (l * n / N))
                    sum_val += image_array[m, n] * np.exp(exponent)
            dft_2d[k, l] = sum_val
    return dft_2d

def manual_idft2d(dft_2d):
    M, N = dft_2d.shape
    image_back = np.zeros((M, N), dtype=complex)

    for m in range(M): # Index pro výstupní pixel (řádek)
        for n in range(N): # Index pro výstupní pixel (sloupec)
            sum_val = 0.0 + 0.0j # Inicializace sumy pro daný pixel
            for k in range(M): # Index pro vstupní frekvenci (řádek)
                for l in range(N): # Index pro vstupní frekvenci (sloupec)
                    # Exponent pro 2D IDFT
                    exponent = 2j * np.pi * ((k * m / M) + (l * n / N))
                    sum_val += dft_2d[k, l] * np.exp(exponent)
            image_back[m, n] = (1 / (M * N)) * sum_val # Normalizační faktor
    return np.abs(image_back) # Vracíme absolutní hodnotu pro zobrazení intenzity

# Pro shiftování frekvenčního spektra (centrování nízkých frekvencí)
def manual_fftshift(dft_array):
    rows, cols = dft_array.shape
    r_half, c_half = rows // 2, cols // 2
    # Přehodíme kvadranty
    shifted = np.zeros_like(dft_array)
    shifted[:r_half, :c_half] = dft_array[r_half:, c_half:]
    shifted[:r_half, c_half:] = dft_array[r_half:, :c_half]
    shifted[r_half:, :c_half] = dft_array[:r_half, c_half:]
    shifted[r_half:, c_half:] = dft_array[:r_half, :c_half]
    return shifted

def manual_ifftshift(shifted_dft_array):
    rows, cols = shifted_dft_array.shape
    r_half, c_half = rows // 2, cols // 2
    # Přehodíme kvadranty zpět
    unshifted = np.zeros_like(shifted_dft_array)
    unshifted[r_half:, c_half:] = shifted_dft_array[:r_half, :c_half]
    unshifted[r_half:, :c_half] = shifted_dft_array[:r_half, c_half:]
    unshifted[:r_half, c_half:] = shifted_dft_array[r_half:, :c_half]
    unshifted[:r_half, :c_half] = shifted_dft_array[r_half:, c_half:]
    return unshifted

def _apply_frequency_filter_single_channel(image_channel, cutoff, filter_type='low'):
    dft = manual_dft2d(image_channel)
    dft_shifted = manual_fftshift(dft)

    rows, cols = image_channel.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols), dtype=float)
    for i in range(rows):
        for j in range(cols):
            distance = np.sqrt((i - crow) ** 2 + (j - ccol) ** 2)
            if (filter_type == 'low' and distance <= cutoff) or \
               (filter_type == 'high' and distance > cutoff):
                mask[i, j] = 1

    filtered_dft = dft_shifted * mask
    inverse_shifted = manual_ifftshift(filtered_dft)
    img_back = manual_idft2d(inverse_shifted)
    return np.clip(img_back, 0, 255).astype(np.uint8)

def apply_frequency_filter_manual(image_array, cutoff, filter_type='low'):
    # Pokud je obrázek barevný, zpracuj každý kanál zvlášť
    if image_array.ndim == 3 and image_array.shape[2] == 3:
        filtered_channels = []
        for channel in range(3):
            filtered = _apply_frequency_filter_single_channel(image_array[:, :, channel], cutoff, filter_type)
            filtered_channels.append(filtered)
        return np.stack(filtered_channels, axis=-1)
    else:
        return _apply_frequency_filter_single_channel(image_array, cutoff, filter_type)

def dft2d(img):
    return np.fft.fftshift(np.fft.fft2(img))

def idft2d(f_img):
    return np.abs(np.fft.ifft2(np.fft.ifftshift(f_img)))

def create_frequency_mask(shape, cutoff, filter_type='low'):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols), dtype=float)
    for i in range(rows):
        for j in range(cols):
            distance = np.sqrt((i - crow)**2 + (j - ccol)**2)
            if (filter_type == 'low' and distance <= cutoff) or (filter_type == 'high' and distance > cutoff):
                mask[i, j] = 1
    return mask

# 1D FFT (Cooley-Tukey)
def manual_fft1d(x):
    N = len(x)
    if N <= 1:
        return x
    even = manual_fft1d(x[0::2])
    odd = manual_fft1d(x[1::2])
    T = [np.exp(-2j * np.pi * k / N) * odd[k] for k in range(N // 2)]
    return [even[k] + T[k] for k in range(N // 2)] + \
           [even[k] - T[k] for k in range(N // 2)]

def pad_to_power_of_two(arr):
    N = len(arr)
    target = 1 << (N - 1).bit_length()  # nejbližší mocnina 2 >= N
    if N < target:
        arr = np.pad(arr, (0, target - N), mode='constant')
    return arr

# 1D IFFT
def manual_ifft1d(x):
    N = len(x)
    x_conj = [np.conj(xi) for xi in x]
    y = manual_fft1d(x_conj)
    return [np.conj(yi) / N for yi in y]

# 2D FFT: aplikuj 1D FFT na řádky a sloupce
def manual_fft2d(img):
    padded_rows = [pad_to_power_of_two(row) for row in img]
    temp = np.array([manual_fft1d(row) for row in padded_rows])
    padded_cols = [pad_to_power_of_two(col) for col in temp.T]
    result = np.array([manual_fft1d(col) for col in padded_cols]).T
    return result

# 2D IFFT: aplikuj 1D IFFT na řádky a sloupce
def manual_ifft2d(freq_array):
    temp = np.array([manual_ifft1d(row) for row in freq_array])
    result = np.array([manual_ifft1d(col) for col in temp.T]).T
    return np.abs(result)

# Ruční verze FFT shiftu
def manual_fftshift(dft_array):
    rows, cols = dft_array.shape
    r_half, c_half = rows // 2, cols // 2
    shifted = np.zeros_like(dft_array)
    shifted[:r_half, :c_half] = dft_array[r_half:, c_half:]
    shifted[:r_half, c_half:] = dft_array[r_half:, :c_half]
    shifted[r_half:, :c_half] = dft_array[:r_half, c_half:]
    shifted[r_half:, c_half:] = dft_array[:r_half, :c_half]
    return shifted

# Ruční verze inverzního FFT shiftu
def manual_ifftshift(shifted_dft_array):
    rows, cols = shifted_dft_array.shape
    r_half, c_half = rows // 2, cols // 2
    unshifted = np.zeros_like(shifted_dft_array)
    unshifted[r_half:, c_half:] = shifted_dft_array[:r_half, :c_half]
    unshifted[r_half:, :c_half] = shifted_dft_array[:r_half, c_half:]
    unshifted[:r_half, c_half:] = shifted_dft_array[r_half:, :c_half]
    unshifted[:r_half, :c_half] = shifted_dft_array[r_half:, c_half:]
    return unshifted

def apply_frequency_filter_manual_fft(image_array, cutoff, filter_type='low'):
    print("tu jsem")
    
    # Pokud je barevný (3D pole), zpracuj každý kanál zvlášť
    if image_array.ndim == 3:
        channels = []
        for c in range(image_array.shape[2]):
            channel = image_array[:, :, c]
            filtered_channel = _apply_filter_to_channel(channel, cutoff, filter_type)
            channels.append(filtered_channel)
        # Spoj zpět do barevného obrázku
        return np.stack(channels, axis=-1)
    else:
        # Černobílý obrázek (2D)
        return _apply_filter_to_channel(image_array, cutoff, filter_type)

# Pomocná funkce aplikující filtraci na jeden kanál
def _apply_filter_to_channel(image_array, cutoff, filter_type='low'):
    # 1. Spočítej ručně FFT (2D)
    dft = manual_fft2d(image_array)

    # 2. Shiftuj pro centrování nízkých frekvencí
    dft_shifted = manual_fftshift(dft)

    # 3. Vytvoř masku
    rows, cols = dft_shifted.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols), dtype=float)
    for i in range(rows):
        for j in range(cols):
            dist = np.sqrt((i - crow)**2 + (j - ccol)**2)
            if (filter_type == 'low' and dist <= cutoff) or (filter_type == 'high' and dist > cutoff):
                mask[i, j] = 1

    # 4. Aplikuj masku
    filtered_dft = dft_shifted * mask

    # 5. Zpět shiftuj
    inverse_shifted = manual_ifftshift(filtered_dft)

    # 6. Inverzní FFT (2D)
    img_back = manual_ifft2d(inverse_shifted)

    # 7. Ořízni zpět na původní velikost
    original_rows, original_cols = image_array.shape
    img_back_cropped = img_back[:original_rows, :original_cols]

    # 8. Ořízni na rozsah 0–255 a vrať jako uint8
    return np.clip(img_back_cropped, 0, 255).astype(np.uint8)

def apply_frequency_filter_manual_2(image_array, cutoff, filter_type='low'):
    dft = dft2d(image_array)
    mask = create_frequency_mask(dft.shape, cutoff, filter_type)
    filtered = dft * mask
    result = idft2d(filtered)
    return np.clip(result, 0, 255)

"""def matrix_filter_linear(image_array, filter_matrix, divisor):
    fh, fw = filter_matrix.shape
    pad_h, pad_w = fh // 2, fw // 2
    padded = np.pad(image_array, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    output = np.zeros_like(image_array)
    for i in range(pad_h, padded.shape[0] - pad_h):
        for j in range(pad_w, padded.shape[1] - pad_w):
            region = padded[i - pad_h:i + pad_h + 1, j - pad_w:j + pad_w + 1]
            output[i - pad_h, j - pad_w] = np.sum(region * filter_matrix) // divisor
    return output"""

def matrix_filter_linear(image_array, filter_matrix, divisor):
    fh, fw = filter_matrix.shape
    pad_h, pad_w = fh // 2, fw // 2

    if image_array.ndim == 3:  # Barevný obrázek
        output = np.zeros_like(image_array)
        for c in range(3):  # RGB kanály
            padded = np.pad(image_array[:, :, c], ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
            for i in range(pad_h, padded.shape[0] - pad_h):
                for j in range(pad_w, padded.shape[1] - pad_w):
                    region = padded[i - pad_h:i + pad_h + 1, j - pad_w:j + pad_w + 1]
                    output[i - pad_h, j - pad_w, c] = np.sum(region * filter_matrix) // divisor
    else:  # Šedotónový obrázek
        padded = np.pad(image_array, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
        output = np.zeros_like(image_array)
        for i in range(pad_h, padded.shape[0] - pad_h):
            for j in range(pad_w, padded.shape[1] - pad_w):
                region = padded[i - pad_h:i + pad_h + 1, j - pad_w:j + pad_w + 1]
                output[i - pad_h, j - pad_w] = np.sum(region * filter_matrix) // divisor

    return output

"""def matrix_filter_nonlinear(image_array, filter_size, func):
    fh, fw = filter_size
    pad_h, pad_w = fh // 2, fw // 2
    padded = np.pad(image_array, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    output = np.zeros_like(image_array)
    for i in range(pad_h, padded.shape[0] - pad_h):
        for j in range(pad_w, padded.shape[1] - pad_w):
            region = padded[i - pad_h:i + pad_h + 1, j - pad_w:j + pad_w + 1]
            output[i - pad_h, j - pad_w] = func(region)
    return output"""

def matrix_filter_nonlinear(image_array, filter_size, func):
    fh, fw = filter_size.shape
    pad_h, pad_w = fh // 2, fw // 2

    if image_array.ndim == 3:  # Barevný obrázek
        output = np.zeros_like(image_array)
        for c in range(3):  # RGB kanály
            padded = np.pad(image_array[:, :, c], ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
            for i in range(pad_h, padded.shape[0] - pad_h):
                for j in range(pad_w, padded.shape[1] - pad_w):
                    region = padded[i - pad_h:i + pad_h + 1, j - pad_w:j + pad_w + 1]
                    output[i - pad_h, j - pad_w, c] = func(region)
    else:  # Šedotónový obrázek
        padded = np.pad(image_array, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
        output = np.zeros_like(image_array)
        for i in range(pad_h, padded.shape[0] - pad_h):
            for j in range(pad_w, padded.shape[1] - pad_w):
                region = padded[i - pad_h:i + pad_h + 1, j - pad_w:j + pad_w + 1]
                output[i - pad_h, j - pad_w] = func(region * filter_size)

    return output

def combine_picures(img1, img2):
    filtered_array = ((img1.astype(np.float32) + img2.astype(np.float32)) / 2).astype(np.uint8)
    return filtered_array