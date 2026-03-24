"""
Image Processing Pipeline for Capstone Project
Applies various preprocessing techniques to drone traffic images
and saves PNG outputs for each step.
"""

import sys
sys.path.insert(0, r"C:\pylibs")

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from skimage import restoration, filters, exposure
import os


BASE_DIR = Path(__file__).parent
INPUT_DIR = BASE_DIR
RESULTS_DIR = BASE_DIR / "results" / "image_processing"

PROCESSING_STEPS = [
    "original",
    "grayscale",
    "gaussian_blur",
    "median_filter",
    "bilateral_filter",
    "non_local_means",
    "histogram_equalization",
    "clahe",
    "gamma_correction",
    "canny_edge",
    "sobel_edge",
    "laplacian_edge",
    "sharpened",
    "morphological_opening",
    "morphological_closing",
    "adaptive_threshold",
]


def setup_directories():
    for step in PROCESSING_STEPS:
        (RESULTS_DIR / step).mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "comparison_grids").mkdir(parents=True, exist_ok=True)


def apply_grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def apply_gaussian_blur(img, ksize=5):
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def apply_median_filter(img, ksize=5):
    return cv2.medianBlur(img, ksize)


def apply_bilateral_filter(img, d=9, sigma_color=75, sigma_space=75):
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def apply_non_local_means(img, h=10, template_size=7, search_size=21):
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, template_size, search_size)


def apply_histogram_equalization(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.equalizeHist(gray)


def apply_clahe(img, clip_limit=2.0, tile_size=8):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def apply_gamma_correction(img, gamma=1.5):
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255
                      for i in np.arange(256)]).astype("uint8")
    return cv2.LUT(img, table)


def apply_canny_edge(img, low=50, high=150):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray, low, high)


def apply_sobel_edge(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobelx**2 + sobely**2)
    return np.uint8(np.clip(magnitude, 0, 255))


def apply_laplacian_edge(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return np.uint8(np.clip(np.abs(laplacian), 0, 255))


def apply_sharpening(img):
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    return cv2.filter2D(img, -1, kernel)


def apply_morphological_opening(img, ksize=5):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    return cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)


def apply_morphological_closing(img, ksize=5):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)


def apply_adaptive_threshold(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 11, 2)


def process_single_image(img_path):
    """Apply all processing steps to a single image and save PNGs."""
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"  [SKIP] Could not read: {img_path.name}")
        return None

    stem = img_path.stem
    results = {}

    steps = {
        "original": img,
        "grayscale": apply_grayscale(img),
        "gaussian_blur": apply_gaussian_blur(img),
        "median_filter": apply_median_filter(img),
        "bilateral_filter": apply_bilateral_filter(img),
        "non_local_means": apply_non_local_means(img),
        "histogram_equalization": apply_histogram_equalization(img),
        "clahe": apply_clahe(img),
        "gamma_correction": apply_gamma_correction(img),
        "canny_edge": apply_canny_edge(img),
        "sobel_edge": apply_sobel_edge(img),
        "laplacian_edge": apply_laplacian_edge(img),
        "sharpened": apply_sharpening(img),
        "morphological_opening": apply_morphological_opening(img),
        "morphological_closing": apply_morphological_closing(img),
        "adaptive_threshold": apply_adaptive_threshold(img),
    }

    for step_name, result in steps.items():
        out_path = RESULTS_DIR / step_name / f"{stem}.png"
        cv2.imwrite(str(out_path), result)
        results[step_name] = result

    return results


def create_comparison_grid(img_path, results):
    """Create a comparison grid showing all processing steps for one image."""
    stem = img_path.stem
    fig, axes = plt.subplots(4, 4, figsize=(24, 20))
    fig.suptitle(f"Image Processing Pipeline - {stem}", fontsize=18, fontweight='bold')

    step_names = list(results.keys())
    display_names = [s.replace("_", " ").title() for s in step_names]

    for idx, (ax, step_name, display) in enumerate(zip(axes.flat, step_names, display_names)):
        result = results[step_name]
        if len(result.shape) == 2:
            ax.imshow(result, cmap='gray')
        else:
            ax.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        ax.set_title(display, fontsize=11, fontweight='bold')
        ax.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    grid_path = RESULTS_DIR / "comparison_grids" / f"{stem}_grid.png"
    plt.savefig(str(grid_path), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [GRID] Saved: {grid_path.name}")


def create_noise_analysis(img_path):
    """Create noise analysis visualization: original vs denoised with difference maps."""
    img = cv2.imread(str(img_path))
    if img is None:
        return
    stem = img_path.stem
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)

    denoised_gauss = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float64)
    denoised_median = cv2.medianBlur(gray.astype(np.uint8), 5).astype(np.float64)
    denoised_bilateral = cv2.bilateralFilter(
        gray.astype(np.uint8), 9, 75, 75
    ).astype(np.float64)

    noise_gauss = np.abs(gray - denoised_gauss)
    noise_median = np.abs(gray - denoised_median)
    noise_bilateral = np.abs(gray - denoised_bilateral)

    fig, axes = plt.subplots(2, 4, figsize=(22, 10))
    fig.suptitle(f"Noise Analysis - {stem}", fontsize=16, fontweight='bold')

    axes[0, 0].imshow(gray, cmap='gray')
    axes[0, 0].set_title("Original (Gray)", fontweight='bold')
    axes[0, 1].imshow(denoised_gauss, cmap='gray')
    axes[0, 1].set_title("Gaussian Denoised", fontweight='bold')
    axes[0, 2].imshow(denoised_median, cmap='gray')
    axes[0, 2].set_title("Median Denoised", fontweight='bold')
    axes[0, 3].imshow(denoised_bilateral, cmap='gray')
    axes[0, 3].set_title("Bilateral Denoised", fontweight='bold')

    axes[1, 0].set_visible(False)
    axes[1, 1].imshow(noise_gauss, cmap='hot')
    axes[1, 1].set_title(f"Gaussian Noise (σ={noise_gauss.std():.2f})", fontweight='bold')
    axes[1, 2].imshow(noise_median, cmap='hot')
    axes[1, 2].set_title(f"Median Noise (σ={noise_median.std():.2f})", fontweight='bold')
    axes[1, 3].imshow(noise_bilateral, cmap='hot')
    axes[1, 3].set_title(f"Bilateral Noise (σ={noise_bilateral.std():.2f})", fontweight='bold')

    for ax in axes.flat:
        ax.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = RESULTS_DIR / "comparison_grids" / f"{stem}_noise_analysis.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches='tight')
    plt.close()


def create_histogram_comparison(img_path):
    """Create histogram comparison before/after enhancement."""
    img = cv2.imread(str(img_path))
    if img is None:
        return
    stem = img_path.stem
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    eq = cv2.equalizeHist(gray)

    clahe_obj = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_result = clahe_obj.apply(gray)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Histogram Analysis - {stem}", fontsize=16, fontweight='bold')

    axes[0, 0].imshow(gray, cmap='gray')
    axes[0, 0].set_title("Original", fontweight='bold')
    axes[0, 1].imshow(eq, cmap='gray')
    axes[0, 1].set_title("Histogram Equalized", fontweight='bold')
    axes[0, 2].imshow(clahe_result, cmap='gray')
    axes[0, 2].set_title("CLAHE Enhanced", fontweight='bold')

    axes[1, 0].hist(gray.ravel(), 256, [0, 256], color='steelblue', alpha=0.8)
    axes[1, 0].set_title("Original Histogram", fontweight='bold')
    axes[1, 1].hist(eq.ravel(), 256, [0, 256], color='coral', alpha=0.8)
    axes[1, 1].set_title("Equalized Histogram", fontweight='bold')
    axes[1, 2].hist(clahe_result.ravel(), 256, [0, 256], color='seagreen', alpha=0.8)
    axes[1, 2].set_title("CLAHE Histogram", fontweight='bold')

    for ax in axes[0]:
        ax.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = RESULTS_DIR / "comparison_grids" / f"{stem}_histogram.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches='tight')
    plt.close()


def main():
    print("=" * 60)
    print("IMAGE PROCESSING PIPELINE")
    print("=" * 60)

    setup_directories()

    images = sorted(INPUT_DIR.glob("*.jpg"))
    print(f"\nFound {len(images)} images to process.\n")

    sample_images = images[:5]

    for i, img_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] Processing: {img_path.name}")
        results = process_single_image(img_path)
        if results is None:
            continue

        if img_path in sample_images:
            create_comparison_grid(img_path, results)
            create_noise_analysis(img_path)
            create_histogram_comparison(img_path)

    print("\n" + "=" * 60)
    print("IMAGE PROCESSING COMPLETE")
    print(f"Results saved to: {RESULTS_DIR}")
    print("=" * 60)

    print("\nOutput structure:")
    for step in PROCESSING_STEPS:
        step_dir = RESULTS_DIR / step
        count = len(list(step_dir.glob("*.png")))
        print(f"  {step}/  ->  {count} PNGs")
    grid_dir = RESULTS_DIR / "comparison_grids"
    count = len(list(grid_dir.glob("*.png")))
    print(f"  comparison_grids/  ->  {count} PNGs")


if __name__ == "__main__":
    main()
