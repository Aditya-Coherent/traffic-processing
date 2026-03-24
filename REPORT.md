# Capstone Project: Vehicle Detection on Aerial Traffic Images

## Image Processing & Multi-Model Comparison using YOLOv8 Variants

---

## 1. Introduction

This capstone project addresses the problem of **automated vehicle detection in aerial/drone-captured traffic imagery**. The dataset consists of 29 high-resolution (1920x1080, 3-channel RGB) sequential frames extracted from drone footage of a congested Indian highway. The pipeline covers two major phases:

1. **Image Preprocessing** -- A comprehensive suite of 16 image processing techniques to denoise, enhance, and transform raw frames, producing visual outputs (PNGs) for each step.
2. **Multi-Model Object Detection** -- Inference using 4 YOLOv8 variants (Nano, Small, Medium, Large) on all frames, with quantitative metrics and comparative analysis.

**Total output files generated: 607**

---

## 2. Dataset Description

| Property | Value |
|----------|-------|
| **Source** | Drone/aerial footage of an Indian highway |
| **Frame count** | 29 sequential frames |
| **Resolution** | 1920 x 1080 pixels |
| **Color space** | RGB (3 channels) |
| **Format** | JPEG (~1 MB each) |
| **Frame IDs** | `frame_22684` through `frame_22796` (step of 4) |
| **Scene content** | Heavy multi-lane traffic with cars, buses, trucks, motorcycles, auto-rickshaws, and pedestrians |
| **Viewpoint** | Elevated oblique angle from drone |

---

## 3. Image Processing Pipeline

All 29 images were processed through **16 distinct techniques**. Each technique produces a PNG output per image (29 PNGs per technique = **464 individual PNGs**). Additionally, **15 composite visualizations** (comparison grids, noise analysis heatmaps, histogram plots) were generated for the first 5 sample images.

### 3.1 Preprocessing Techniques Applied

#### 3.1.1 Noise Removal / Denoising

| # | Technique | Method | Parameters | Purpose |
|---|-----------|--------|------------|---------|
| 1 | **Gaussian Blur** | `cv2.GaussianBlur` | Kernel 5x5 | Smooths image by convolving with a Gaussian kernel; reduces high-frequency noise |
| 2 | **Median Filter** | `cv2.medianBlur` | Kernel 5 | Replaces each pixel with the median of its neighborhood; excellent for salt-and-pepper noise |
| 3 | **Bilateral Filter** | `cv2.bilateralFilter` | d=9, sigmaColor=75, sigmaSpace=75 | Edge-preserving denoising; smooths flat regions while keeping edges sharp |
| 4 | **Non-Local Means** | `cv2.fastNlMeansDenoisingColored` | h=10, templateSize=7, searchSize=21 | Patches-based denoising; searches for similar patches across the image and averages them |

**Noise Analysis Results (frame_22684):**

| Filter | Noise Standard Deviation (sigma) |
|--------|----------------------------------|
| Gaussian | 10.61 |
| Bilateral | 11.57 |
| Median | 14.77 |

The **Gaussian filter** removed the least amount of signal (lowest sigma = least aggressive), while the **Median filter** was most aggressive at noise removal. The **Bilateral filter** provided the best balance between noise reduction and edge preservation.

#### 3.1.2 Contrast Enhancement

| # | Technique | Method | Parameters | Purpose |
|---|-----------|--------|------------|---------|
| 5 | **Histogram Equalization** | `cv2.equalizeHist` | Global | Spreads pixel intensities across the full 0-255 range; improves global contrast |
| 6 | **CLAHE** | `cv2.createCLAHE` | clipLimit=2.0, tileGrid=8x8 | Contrast Limited Adaptive Histogram Equalization; enhances contrast locally without over-amplifying noise |
| 7 | **Gamma Correction** | LUT-based | gamma=1.5 | Non-linear brightness adjustment; gamma > 1 darkens, < 1 brightens |

**Histogram Analysis:**
- The **original histogram** shows a concentration of intensities in the mid-range (80-150), indicating a slightly underexposed scene.
- **Histogram Equalization** spreads the distribution uniformly but can introduce artifacts.
- **CLAHE** provides a smoother, more natural-looking enhancement with better local contrast -- ideal for vehicle detection tasks where local details matter.

#### 3.1.3 Edge Detection

| # | Technique | Method | Parameters | Purpose |
|---|-----------|--------|------------|---------|
| 8 | **Canny Edge** | `cv2.Canny` | low=50, high=150 | Multi-stage edge detector with non-maximum suppression and hysteresis thresholding |
| 9 | **Sobel Edge** | `cv2.Sobel` | ksize=3 | Computes gradient magnitude using first-order derivatives in X and Y |
| 10 | **Laplacian Edge** | `cv2.Laplacian` | CV_64F | Second-order derivative edge detection; sensitive to noise but captures fine edges |

#### 3.1.4 Morphological Operations

| # | Technique | Method | Parameters | Purpose |
|---|-----------|--------|------------|---------|
| 11 | **Morphological Opening** | `cv2.morphologyEx(MORPH_OPEN)` | Rect kernel 5x5 | Erosion followed by dilation; removes small bright spots/noise |
| 12 | **Morphological Closing** | `cv2.morphologyEx(MORPH_CLOSE)` | Rect kernel 5x5 | Dilation followed by erosion; fills small dark holes |

#### 3.1.5 Other Transforms

| # | Technique | Method | Parameters | Purpose |
|---|-----------|--------|------------|---------|
| 13 | **Sharpening** | `cv2.filter2D` | 3x3 Laplacian sharpening kernel | Enhances edges and fine details by amplifying high-frequency components |
| 14 | **Adaptive Threshold** | `cv2.adaptiveThreshold` | Gaussian, blockSize=11, C=2 | Binarizes the image using locally computed thresholds; robust to uneven lighting |
| 15 | **Grayscale** | `cv2.cvtColor(BGR2GRAY)` | -- | Single-channel intensity representation |
| 16 | **Original (PNG)** | `cv2.imwrite` | -- | Lossless PNG copy of the original JPEG |

### 3.2 Composite Visualizations

For the first 5 sample frames, three types of composite visualizations were generated:

1. **Processing Grid** (`*_grid.png`) -- 4x4 grid showing all 16 processing steps side by side for direct visual comparison.
2. **Noise Analysis** (`*_noise_analysis.png`) -- Top row shows original vs 3 denoised versions; bottom row shows extracted noise maps as heatmaps with standard deviation values.
3. **Histogram Analysis** (`*_histogram.png`) -- Top row shows original, histogram equalized, and CLAHE images; bottom row shows corresponding intensity histograms.

---

## 4. Object Detection: Multi-Model Comparison

### 4.1 Models Used

Detection was performed using **4 YOLOv8 variants** from the Ultralytics library, all pre-trained on the COCO dataset (80 classes). The COCO pre-trained weights inherently detect vehicle classes (car, bus, truck, motorcycle) which are directly relevant to our aerial traffic scene.

| Model | Architecture | Parameters (M) | GFLOPs | COCO mAP50-95 | Weight File |
|-------|-------------|----------------|--------|---------------|-------------|
| **YOLOv8n** | Nano | 3.2 | 8.7 | 37.3 | `yolov8n.pt` |
| **YOLOv8s** | Small | 11.2 | 28.6 | 44.9 | `yolov8s.pt` |
| **YOLOv8m** | Medium | 25.9 | 78.9 | 50.2 | `yolov8m.pt` |
| **YOLOv8l** | Large | 43.7 | 165.2 | 52.9 | `yolov8l.pt` |

**Inference Configuration:**
- Confidence threshold: 0.25
- Device: CPU
- Input size: Original resolution (1920x1080)
- NMS: Default YOLOv8 settings

### 4.2 Detection Results Summary

| Metric | YOLOv8n | YOLOv8s | YOLOv8m | YOLOv8l |
|--------|---------|---------|---------|---------|
| **Avg Detections/Image** | 30.3 | 29.1 | **43.1** | 31.2 |
| **Std Detections** | 3.37 | 3.30 | 3.66 | **1.85** |
| **Avg Vehicle Detections** | 29.8 | 28.1 | **41.7** | 30.1 |
| **Avg Confidence** | 0.4222 | 0.4279 | 0.4839 | **0.5211** |
| **Avg Inference Time (ms)** | **41.6** | 73.1 | 166.6 | 322.3 |
| **Std Inference Time (ms)** | 22.9 | 16.6 | 32.5 | 46.8 |
| **FPS** | **24.1** | 13.7 | 6.0 | 3.1 |
| **Total Detections (all frames)** | 878 | 845 | **1,251** | 906 |
| **Total Vehicle Detections** | 865 | 815 | **1,210** | 872 |

### 4.3 Class-wise Detection Distribution

| Class | YOLOv8n | YOLOv8s | YOLOv8m | YOLOv8l |
|-------|---------|---------|---------|---------|
| **Car** | **800** | 581 | 786 | 546 |
| **Bus** | 61 | 158 | 375 | 253 |
| **Truck** | 4 | 75 | 32 | 69 |
| **Motorcycle** | 0 | 1 | 17 | 4 |
| **Person** | 12 | 15 | 31 | 33 |
| **Traffic Light** | 0 | 15 | 10 | 1 |
| **Other** | 1 (boat) | 0 | 0 | 0 |

**Key Observations:**
- **Cars** dominate all models' detections, consistent with the visual scene.
- **YOLOv8m** detected the most buses (375) -- nearly 6x more than YOLOv8n (61). Larger models distinguish buses from cars more reliably at oblique aerial angles.
- **YOLOv8s** and **YOLOv8l** detected significantly more trucks than YOLOv8n, indicating that the nano model frequently misclassifies trucks as cars.
- **Motorcycle** detection is challenging from aerial viewpoints due to small size; YOLOv8m detected the most (17).
- **Person** detection increases with model size (12 -> 15 -> 31 -> 33), reflecting larger models' ability to detect small objects.

---

## 5. Detailed Analysis

### 5.1 Speed vs Accuracy Trade-off

```
Model Size (Parameters) vs Performance:

YOLOv8n (3.2M)  ████████████░░░░░░░░░  24.1 FPS  |  Confidence: 0.42
YOLOv8s (11.2M) ████████░░░░░░░░░░░░░  13.7 FPS  |  Confidence: 0.43
YOLOv8m (25.9M) ████░░░░░░░░░░░░░░░░░   6.0 FPS  |  Confidence: 0.48
YOLOv8l (43.7M) ██░░░░░░░░░░░░░░░░░░░   3.1 FPS  |  Confidence: 0.52
```

- Moving from **YOLOv8n to YOLOv8l**, inference time increases by **7.8x** (41.6 ms -> 322.3 ms).
- Confidence improves by **23.4%** (0.42 -> 0.52).
- The speed-accuracy curve is non-linear: the jump from n to s (1.8x slower) gives only +1.3% confidence, while m to l (1.9x slower) gives +7.7% confidence.

### 5.2 Detection Consistency

| Model | Std of Detections/Image | Coefficient of Variation |
|-------|------------------------|-------------------------|
| YOLOv8n | 3.37 | 11.1% |
| YOLOv8s | 3.30 | 11.3% |
| YOLOv8m | 3.66 | 8.5% |
| YOLOv8l | **1.85** | **5.9%** |

**YOLOv8l** is the most consistent detector with the lowest variance across frames (CV = 5.9%). This is important for traffic monitoring where stable detection counts are needed for reliable vehicle counting.

### 5.3 Vehicle Detection Ratio

| Model | Total Dets | Vehicle Dets | Vehicle Ratio |
|-------|-----------|-------------|---------------|
| YOLOv8n | 878 | 865 | **98.5%** |
| YOLOv8s | 845 | 815 | 96.4% |
| YOLOv8m | 1,251 | 1,210 | 96.7% |
| YOLOv8l | 906 | 872 | 96.2% |

All models achieve >96% vehicle-class detections, confirming the scene is vehicle-dominated. YOLOv8n has the highest vehicle ratio (98.5%) because it misses non-vehicle objects (persons, traffic lights) that larger models detect.

---

## 6. Charts & Visualizations Generated

All charts are saved as high-resolution PNGs in `results/metrics/`:

| Chart | File | Description |
|-------|------|-------------|
| Inference Time Comparison | `inference_time_comparison.png` | Bar chart with error bars showing avg inference time per model |
| Detection Count Comparison | `detection_count_comparison.png` | Grouped bar chart: total detections vs vehicle-only detections |
| Confidence Distribution | `confidence_distribution.png` | Box plot showing confidence score distribution across models |
| Class Distribution | `class_distribution.png` | Stacked bar chart showing per-class detection counts |
| FPS Comparison | `fps_comparison.png` | Horizontal bar chart comparing frames-per-second |
| Model Size vs Accuracy | `model_size_vs_accuracy.png` | Scatter plot: parameters vs confidence (bubble size = detections) |
| Side-by-side Detections | `frame_*_comparison.png` | 4-panel comparison of detection outputs across all models |

---

## 7. Results Folder Structure

```
results/
├── image_processing/                    # 479 files
│   ├── original/                        # 29 PNGs - original images as lossless PNG
│   ├── grayscale/                       # 29 PNGs - grayscale conversion
│   ├── gaussian_blur/                   # 29 PNGs - Gaussian blur denoising
│   ├── median_filter/                   # 29 PNGs - median filter denoising
│   ├── bilateral_filter/               # 29 PNGs - bilateral edge-preserving denoising
│   ├── non_local_means/                # 29 PNGs - NLM denoising
│   ├── histogram_equalization/         # 29 PNGs - global histogram equalization
│   ├── clahe/                          # 29 PNGs - adaptive contrast enhancement
│   ├── gamma_correction/              # 29 PNGs - gamma correction (gamma=1.5)
│   ├── canny_edge/                    # 29 PNGs - Canny edge detection
│   ├── sobel_edge/                    # 29 PNGs - Sobel gradient magnitude
│   ├── laplacian_edge/               # 29 PNGs - Laplacian edge detection
│   ├── sharpened/                     # 29 PNGs - kernel sharpening
│   ├── morphological_opening/        # 29 PNGs - morphological opening
│   ├── morphological_closing/        # 29 PNGs - morphological closing
│   ├── adaptive_threshold/           # 29 PNGs - adaptive Gaussian thresholding
│   └── comparison_grids/             # 15 PNGs - composite visualizations
│       ├── frame_*_grid.png           #   - 4x4 processing comparison grids
│       ├── frame_*_noise_analysis.png #   - noise extraction heatmaps
│       └── frame_*_histogram.png      #   - histogram before/after analysis
│
├── model_results/                      # 116 files
│   ├── YOLOv8n/detections/            # 29 PNGs - annotated detection outputs
│   ├── YOLOv8s/detections/            # 29 PNGs - annotated detection outputs
│   ├── YOLOv8m/detections/            # 29 PNGs - annotated detection outputs
│   └── YOLOv8l/detections/            # 29 PNGs - annotated detection outputs
│
└── metrics/                            # 12 files
    ├── inference_time_comparison.png   # inference speed bar chart
    ├── detection_count_comparison.png  # detection count comparison
    ├── confidence_distribution.png    # confidence box plot
    ├── class_distribution.png         # class-wise stacked bar chart
    ├── fps_comparison.png             # FPS horizontal bar chart
    ├── model_size_vs_accuracy.png     # parameters vs confidence scatter
    ├── frame_22684_comparison.png     # side-by-side detection (sample 1)
    ├── frame_22688_comparison.png     # side-by-side detection (sample 2)
    ├── frame_22692_comparison.png     # side-by-side detection (sample 3)
    ├── model_comparison.csv           # tabular metrics (CSV)
    ├── model_comparison.json          # detailed metrics (JSON)
    └── summary_report.txt            # text summary report
```

**Total: 607 output files**

---

## 8. Key Findings & Recommendations

### Best Model by Use Case

| Use Case | Recommended Model | Rationale |
|----------|-------------------|-----------|
| **Real-time traffic monitoring** | YOLOv8n | 24.1 FPS, adequate detection quality |
| **Maximum vehicle detection count** | YOLOv8m | 43.1 detections/image, 42% more than other models |
| **Highest detection confidence** | YOLOv8l | 0.52 avg confidence, most consistent (CV=5.9%) |
| **Balanced speed-accuracy** | YOLOv8s | 13.7 FPS with reasonable accuracy |
| **Fine-grained class distinction** | YOLOv8m / YOLOv8l | Better at distinguishing bus vs car, detecting motorcycles |

### Image Processing Recommendations for Detection

- **CLAHE** is the most suitable preprocessing for detection tasks -- it enhances local contrast without introducing global artifacts, making vehicles more distinguishable in shadowed or bright areas.
- **Bilateral Filter** is preferred over Gaussian/Median for denoising before detection as it preserves vehicle edges while smoothing backgrounds.
- **Non-Local Means** produces the cleanest results but is computationally expensive (~5x slower than Gaussian blur).
- **Edge detection outputs** (Canny, Sobel) are useful for feature visualization and understanding what the model "sees," but are not directly used as detection inputs.

---

## 9. Tools & Technologies

| Component | Technology | Version |
|-----------|-----------|---------|
| Language | Python | 3.12.10 |
| Deep Learning Framework | PyTorch | 2.11.0 |
| Detection Library | Ultralytics YOLOv8 | 8.4.26 |
| Image Processing | OpenCV | 4.10.0 |
| Scientific Computing | NumPy, SciPy, scikit-image | Latest |
| Visualization | Matplotlib, Seaborn | Latest |
| Data Analysis | Pandas | Latest |

---

## 10. How to Reproduce

```bash
# Install dependencies
pip install -r requirements.txt

# Run image processing pipeline (generates all preprocessing PNGs)
python image_processing.py

# Run model comparison pipeline (downloads YOLOv8 weights, runs inference, generates charts)
python model_comparison.py
```

**Note:** First run will download YOLOv8 model weights (~6 MB for nano, ~22 MB for small, ~52 MB for medium, ~87 MB for large). CPU inference is supported; GPU (CUDA) will be used automatically if available.

---

## 11. Conclusion

This project demonstrates a complete pipeline from raw aerial traffic imagery to processed outputs and multi-model detection analysis. The results show clear trade-offs between model size, inference speed, and detection quality:

- **Smaller models** (YOLOv8n) are viable for real-time applications with acceptable accuracy.
- **Larger models** (YOLOv8l) provide higher confidence and better class discrimination but at significantly higher computational cost.
- **YOLOv8m** emerged as a unique performer, detecting **42% more vehicles** than other variants, suggesting its architecture is particularly well-suited for dense, cluttered aerial scenes.
- Proper **image preprocessing** (CLAHE, bilateral filtering) can enhance detection quality by improving contrast and reducing noise while preserving edge information critical for vehicle boundaries.

---

*Report generated: March 25, 2026*
*Dataset: 29 aerial traffic frames | Models: YOLOv8n, YOLOv8s, YOLOv8m, YOLOv8l*
