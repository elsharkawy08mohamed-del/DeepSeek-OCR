#!/usr/bin/env python3
"""
Script per trasformare una foto in un'immagine dall'aspetto professionale.
Applica miglioramenti di esposizione, contrasto, nitidezza e effetti cinematografici.
"""

from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import os


def apply_clahe(image, clip_limit=2.0):
    """Applica Contrast Limited Adaptive Histogram Equalization manualmente."""
    img_array = np.array(image)
    
    # Converti in LAB per lavorare solo sulla luminosità
    if len(img_array.shape) == 3:
        # Converti RGB in YCbCr per separare luminanza
        from PIL import Image
        img_ycbcr = image.convert('YCbCr')
        y, cb, cr = img_ycbcr.split()
        
        # Equalizza solo il canale Y (luminanza)
        y_array = np.array(y)
        y_eq = equalize_histogram(y_array)
        
        # Ricombina
        y_enhanced = Image.fromarray(y_eq.astype('uint8'))
        img_enhanced = Image.merge('YCbCr', (y_enhanced, cb, cr))
        return img_enhanced.convert('RGB')
    
    return image


def equalize_histogram(img_array):
    """Equalizzazione istogramma."""
    hist, bins = np.histogram(img_array.flatten(), 256, [0, 256])
    cdf = hist.cumsum()
    cdf_normalized = cdf * hist.max() / cdf.max()
    
    cdf_m = np.ma.masked_equal(cdf, 0)
    cdf_m = (cdf_m - cdf_m.min()) * 255 / (cdf_m.max() - cdf_m.min())
    cdf = np.ma.filled(cdf_m, 0).astype('uint8')
    
    img_equalized = cdf[img_array]
    return img_equalized


def adjust_exposure(image, factor=1.3):
    """Migliora l'esposizione dell'immagine."""
    enhancer = ImageEnhance.Brightness(image)
    return enhancer.enhance(factor)


def adjust_contrast(image, factor=1.2):
    """Migliora il contrasto."""
    enhancer = ImageEnhance.Contrast(image)
    return enhancer.enhance(factor)


def adjust_color(image, factor=1.15):
    """Migliora la saturazione dei colori."""
    enhancer = ImageEnhance.Color(image)
    return enhancer.enhance(factor)


def sharpen_image(image, factor=1.5):
    """Aumenta la nitidezza dell'immagine."""
    enhancer = ImageEnhance.Sharpness(image)
    return enhancer.enhance(factor)


def apply_unsharp_mask(image, radius=2, percent=150, threshold=3):
    """Applica unsharp masking per nitidezza professionale."""
    return image.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))


def reduce_noise(image):
    """Riduce il rumore con filtro mediano."""
    return image.filter(ImageFilter.MedianFilter(size=3))


def apply_vignette(image, strength=0.3):
    """Applica effetto vignettatura per look cinematografico."""
    width, height = image.size
    img_array = np.array(image, dtype=np.float32)
    
    # Crea maschera radiale
    center_x, center_y = width / 2, height / 2
    max_dist = np.sqrt(center_x**2 + center_y**2)
    
    y, x = np.ogrid[:height, :width]
    dist_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    
    # Normalizza e applica vignettatura
    vignette_mask = 1 - (dist_from_center / max_dist) * strength
    vignette_mask = np.clip(vignette_mask, 0, 1)
    
    # Applica la maschera a tutti i canali
    if len(img_array.shape) == 3:
        vignette_mask = vignette_mask[:, :, np.newaxis]
    
    img_array = img_array * vignette_mask
    img_array = np.clip(img_array, 0, 255).astype(np.uint8)
    
    return Image.fromarray(img_array)


def warm_temperature(image, factor=1.1):
    """Aggiunge un leggero tono caldo all'immagine."""
    img_array = np.array(image, dtype=np.float32)
    
    if len(img_array.shape) == 3:
        # Aumenta leggermente il rosso e diminuisce il blu
        img_array[:, :, 0] = np.clip(img_array[:, :, 0] * factor, 0, 255)  # Rosso
        img_array[:, :, 2] = np.clip(img_array[:, :, 2] * 0.95, 0, 255)    # Blu
    
    return Image.fromarray(img_array.astype(np.uint8))


def enhance_photo_professional(input_path, output_path=None):
    """
    Trasforma una foto in un'immagine dall'aspetto professionale.
    
    Args:
        input_path: Percorso dell'immagine di input
        output_path: Percorso dell'immagine di output (opzionale)
    
    Returns:
        Percorso dell'immagine salvata
    """
    # Carica immagine
    print(f"📸 Caricamento immagine: {input_path}")
    image = Image.open(input_path).convert('RGB')
    
    # Determina output path
    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_professional{ext}"
    
    print("🎨 Applicazione miglioramenti professionali...")
    
    # 1. Riduzione rumore (importante per foto notturne)
    print("  ✓ Riduzione rumore")
    image = reduce_noise(image)
    
    # 2. Miglioramento esposizione e contrasto
    print("  ✓ Correzione esposizione")
    image = adjust_exposure(image, factor=1.25)
    
    print("  ✓ Miglioramento contrasto")
    image = adjust_contrast(image, factor=1.3)
    
    # 3. Equalizzazione adattiva
    print("  ✓ Equalizzazione istogramma")
    image = apply_clahe(image)
    
    # 4. Bilanciamento colori
    print("  ✓ Bilanciamento colori")
    image = adjust_color(image, factor=1.2)
    image = warm_temperature(image, factor=1.08)
    
    # 5. Nitidezza
    print("  ✓ Aumento nitidezza")
    image = sharpen_image(image, factor=1.4)
    image = apply_unsharp_mask(image, radius=2, percent=120, threshold=3)
    
    # 6. Vignettatura cinematografica
    print("  ✓ Effetto vignettatura")
    image = apply_vignette(image, strength=0.25)
    
    # Salva immagine
    print(f"💾 Salvataggio immagine migliorata: {output_path}")
    image.save(output_path, quality=95, optimize=True)
    
    print(f"✅ Completato! Immagine professionale salvata in: {output_path}")
    return output_path


if __name__ == "__main__":
    # Percorso immagine di input
    input_image = "/vercel/sandbox/uploads/IMG_20251108_233415_346.jpg"
    
    # Verifica che il file esista
    if not os.path.exists(input_image):
        print(f"❌ Errore: File non trovato: {input_image}")
        exit(1)
    
    # Applica miglioramenti
    output_image = enhance_photo_professional(input_image)
    
    print(f"\n🎉 Trasformazione completata!")
    print(f"📁 Input:  {input_image}")
    print(f"📁 Output: {output_image}")
