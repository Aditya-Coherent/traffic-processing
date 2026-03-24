"""
Model Comparison Pipeline for Capstone Project
Runs vehicle detection using 4 different models on preprocessed traffic images,
collects metrics, generates comparison charts.

Models compared:
  1. YOLOv8n (Nano)
  2. YOLOv8s (Small)
  3. YOLOv8m (Medium)
  4. YOLOv8l (Large)
"""

import sys
sys.path.insert(0, r"C:\pylibs")

import time
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).parent
INPUT_DIR = BASE_DIR
RESULTS_DIR = BASE_DIR / "results"

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
ALL_COCO_VEHICLE_IDS = set(VEHICLE_CLASSES.keys())

MODELS = {
    "YOLOv8n": "yolov8n.pt",
    "YOLOv8s": "yolov8s.pt",
    "YOLOv8m": "yolov8m.pt",
    "YOLOv8l": "yolov8l.pt",
}


def setup_dirs():
    for model_name in MODELS:
        (RESULTS_DIR / "model_results" / model_name / "detections").mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "metrics").mkdir(parents=True, exist_ok=True)


def run_inference(model_name, model_path, images):
    """Run inference on all images with a given model, return per-image results."""
    print(f"\n{'─'*50}")
    print(f"  Loading {model_name} ({model_path})")
    model = YOLO(model_path)

    all_results = []
    total_time = 0

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        start = time.time()
        preds = model(img, verbose=False, conf=0.25)
        elapsed = time.time() - start
        total_time += elapsed

        boxes = preds[0].boxes
        det_count = 0
        vehicle_count = 0
        confidences = []
        class_counts = {}

        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            det_count += 1
            confidences.append(conf)

            cls_name = model.names[cls_id]
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

            if cls_id in ALL_COCO_VEHICLE_IDS:
                vehicle_count += 1

        all_results.append({
            "image": img_path.name,
            "total_detections": det_count,
            "vehicle_detections": vehicle_count,
            "avg_confidence": float(np.mean(confidences)) if confidences else 0,
            "max_confidence": float(np.max(confidences)) if confidences else 0,
            "min_confidence": float(np.min(confidences)) if confidences else 0,
            "inference_time_ms": elapsed * 1000,
            "class_counts": class_counts,
        })

        annotated = preds[0].plot()
        out_path = RESULTS_DIR / "model_results" / model_name / "detections" / f"{img_path.stem}_det.png"
        cv2.imwrite(str(out_path), annotated)

    avg_time = (total_time / len(images)) * 1000 if images else 0
    print(f"  {model_name}: avg inference = {avg_time:.1f} ms/image, "
          f"avg detections = {np.mean([r['total_detections'] for r in all_results]):.1f}")

    return all_results, avg_time


def aggregate_metrics(model_name, results, avg_time):
    """Compute summary metrics for a model."""
    total_dets = [r["total_detections"] for r in results]
    vehicle_dets = [r["vehicle_detections"] for r in results]
    avg_confs = [r["avg_confidence"] for r in results if r["avg_confidence"] > 0]
    times = [r["inference_time_ms"] for r in results]

    merged_classes = {}
    for r in results:
        for cls, cnt in r["class_counts"].items():
            merged_classes[cls] = merged_classes.get(cls, 0) + cnt

    return {
        "model": model_name,
        "total_images": len(results),
        "avg_detections_per_image": float(np.mean(total_dets)),
        "std_detections": float(np.std(total_dets)),
        "avg_vehicle_detections": float(np.mean(vehicle_dets)),
        "avg_confidence": float(np.mean(avg_confs)) if avg_confs else 0,
        "avg_inference_ms": float(np.mean(times)),
        "std_inference_ms": float(np.std(times)),
        "fps": 1000.0 / float(np.mean(times)) if np.mean(times) > 0 else 0,
        "total_detections_all_images": int(np.sum(total_dets)),
        "total_vehicle_detections": int(np.sum(vehicle_dets)),
        "class_distribution": merged_classes,
    }


def plot_inference_time_comparison(metrics_list):
    """Bar chart comparing inference time across models."""
    models = [m["model"] for m in metrics_list]
    times = [m["avg_inference_ms"] for m in metrics_list]
    stds = [m["std_inference_ms"] for m in metrics_list]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("viridis", len(models))
    bars = ax.bar(models, times, yerr=stds, color=colors, capsize=5, edgecolor='black', linewidth=0.8)

    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{t:.1f} ms', ha='center', va='bottom', fontweight='bold', fontsize=11)

    ax.set_ylabel("Inference Time (ms)", fontsize=13)
    ax.set_title("Average Inference Time per Image", fontsize=15, fontweight='bold')
    ax.set_xlabel("Model", fontsize=13)
    plt.tight_layout()
    plt.savefig(str(RESULTS_DIR / "metrics" / "inference_time_comparison.png"), dpi=150)
    plt.close()


def plot_detection_count_comparison(metrics_list):
    """Bar chart comparing detection counts across models."""
    models = [m["model"] for m in metrics_list]
    total = [m["avg_detections_per_image"] for m in metrics_list]
    vehicles = [m["avg_vehicle_detections"] for m in metrics_list]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, total, width, label='All Detections', color='#3498db', edgecolor='black', linewidth=0.8)
    bars2 = ax.bar(x + width/2, vehicles, width, label='Vehicle Detections', color='#e74c3c', edgecolor='black', linewidth=0.8)

    for bar, val in zip(bars1, total):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    for bar, val in zip(bars2, vehicles):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

    ax.set_ylabel("Avg Detections per Image", fontsize=13)
    ax.set_title("Detection Count Comparison", fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(str(RESULTS_DIR / "metrics" / "detection_count_comparison.png"), dpi=150)
    plt.close()


def plot_confidence_distribution(all_model_results):
    """Box plot of confidence distributions across models."""
    data = []
    for model_name, results in all_model_results.items():
        for r in results:
            if r["avg_confidence"] > 0:
                data.append({"Model": model_name, "Avg Confidence": r["avg_confidence"]})

    df = pd.DataFrame(data)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x="Model", y="Avg Confidence", palette="Set2", ax=ax)
    ax.set_title("Confidence Score Distribution", fontsize=15, fontweight='bold')
    ax.set_ylabel("Average Confidence per Image", fontsize=13)
    ax.set_xlabel("Model", fontsize=13)
    plt.tight_layout()
    plt.savefig(str(RESULTS_DIR / "metrics" / "confidence_distribution.png"), dpi=150)
    plt.close()


def plot_class_distribution(metrics_list):
    """Stacked bar chart of class-wise detections for each model."""
    all_classes = set()
    for m in metrics_list:
        all_classes.update(m["class_distribution"].keys())

    vehicle_related = {"car", "motorcycle", "bus", "truck", "bicycle", "person"}
    top_classes = sorted(all_classes & vehicle_related)
    if not top_classes:
        top_classes = sorted(all_classes)[:8]

    models = [m["model"] for m in metrics_list]
    data = {cls: [] for cls in top_classes}
    for m in metrics_list:
        for cls in top_classes:
            data[cls].append(m["class_distribution"].get(cls, 0))

    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(models))
    bottom = np.zeros(len(models))
    colors = sns.color_palette("tab10", len(top_classes))

    for cls, color in zip(top_classes, colors):
        vals = np.array(data[cls])
        ax.bar(x, vals, bottom=bottom, label=cls, color=color, edgecolor='black', linewidth=0.5)
        bottom += vals

    ax.set_ylabel("Total Detections", fontsize=13)
    ax.set_title("Class-wise Detection Distribution", fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(loc='upper left', fontsize=10)
    plt.tight_layout()
    plt.savefig(str(RESULTS_DIR / "metrics" / "class_distribution.png"), dpi=150)
    plt.close()


def plot_fps_comparison(metrics_list):
    """FPS comparison across models."""
    models = [m["model"] for m in metrics_list]
    fps_vals = [m["fps"] for m in metrics_list]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("coolwarm", len(models))
    bars = ax.barh(models, fps_vals, color=colors, edgecolor='black', linewidth=0.8)

    for bar, fps in zip(bars, fps_vals):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{fps:.1f} FPS', ha='left', va='center', fontweight='bold', fontsize=11)

    ax.set_xlabel("Frames per Second (FPS)", fontsize=13)
    ax.set_title("FPS Comparison", fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(str(RESULTS_DIR / "metrics" / "fps_comparison.png"), dpi=150)
    plt.close()


def plot_model_size_vs_accuracy(metrics_list):
    """Scatter plot: model complexity vs detection quality."""
    model_params = {
        "YOLOv8n": 3.2,
        "YOLOv8s": 11.2,
        "YOLOv8m": 25.9,
        "YOLOv8l": 43.7,
    }

    fig, ax = plt.subplots(figsize=(10, 6))
    for m in metrics_list:
        params = model_params.get(m["model"], 10)
        ax.scatter(params, m["avg_confidence"], s=m["avg_detections_per_image"] * 5,
                   alpha=0.7, edgecolor='black', linewidth=1)
        ax.annotate(m["model"],
                    (params, m["avg_confidence"]),
                    textcoords="offset points", xytext=(10, 10),
                    fontsize=11, fontweight='bold')

    ax.set_xlabel("Model Parameters (Millions)", fontsize=13)
    ax.set_ylabel("Average Confidence", fontsize=13)
    ax.set_title("Model Size vs Detection Confidence\n(bubble size = avg detections)",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(str(RESULTS_DIR / "metrics" / "model_size_vs_accuracy.png"), dpi=150)
    plt.close()


def create_side_by_side_detection(images, all_model_results_raw):
    """Side-by-side detection comparison for sample images."""
    sample = images[:3]
    model_names = list(MODELS.keys())

    for img_path in sample:
        fig, axes = plt.subplots(1, len(model_names), figsize=(7 * len(model_names), 7))
        fig.suptitle(f"Detection Comparison - {img_path.stem}", fontsize=16, fontweight='bold')

        for ax, model_name in zip(axes, model_names):
            det_path = RESULTS_DIR / "model_results" / model_name / "detections" / f"{img_path.stem}_det.png"
            if det_path.exists():
                det_img = cv2.imread(str(det_path))
                ax.imshow(cv2.cvtColor(det_img, cv2.COLOR_BGR2RGB))
            ax.set_title(model_name, fontsize=13, fontweight='bold')
            ax.axis('off')

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        out_path = RESULTS_DIR / "metrics" / f"{img_path.stem}_comparison.png"
        plt.savefig(str(out_path), dpi=120, bbox_inches='tight')
        plt.close()


def generate_summary_report(metrics_list):
    """Generate a text summary report."""
    report_lines = [
        "=" * 70,
        "  CAPSTONE PROJECT - MODEL COMPARISON SUMMARY REPORT",
        "=" * 70,
        "",
        f"  Total images analyzed: {metrics_list[0]['total_images']}",
        f"  Models compared: {len(metrics_list)}",
        "",
        "─" * 70,
        "  PER-MODEL SUMMARY",
        "─" * 70,
    ]

    for m in metrics_list:
        report_lines.extend([
            "",
            f"  Model: {m['model']}",
            f"    Avg Detections/Image : {m['avg_detections_per_image']:.1f} ± {m['std_detections']:.1f}",
            f"    Avg Vehicle Dets     : {m['avg_vehicle_detections']:.1f}",
            f"    Avg Confidence       : {m['avg_confidence']:.4f}",
            f"    Avg Inference Time   : {m['avg_inference_ms']:.1f} ms",
            f"    FPS                  : {m['fps']:.1f}",
            f"    Total Detections     : {m['total_detections_all_images']}",
            f"    Top Classes          : {dict(sorted(m['class_distribution'].items(), key=lambda x: -x[1])[:5])}",
        ])

    best_speed = min(metrics_list, key=lambda x: x["avg_inference_ms"])
    best_dets = max(metrics_list, key=lambda x: x["avg_detections_per_image"])
    best_conf = max(metrics_list, key=lambda x: x["avg_confidence"])

    report_lines.extend([
        "",
        "─" * 70,
        "  KEY FINDINGS",
        "─" * 70,
        f"  Fastest Model          : {best_speed['model']} ({best_speed['avg_inference_ms']:.1f} ms)",
        f"  Most Detections        : {best_dets['model']} ({best_dets['avg_detections_per_image']:.1f}/image)",
        f"  Highest Confidence     : {best_conf['model']} ({best_conf['avg_confidence']:.4f})",
        "",
        "─" * 70,
        "  RECOMMENDATION",
        "─" * 70,
        f"  For real-time traffic monitoring: {best_speed['model']} (fastest inference)",
        f"  For maximum detection accuracy:   {best_conf['model']} (highest confidence)",
        "",
        "=" * 70,
    ])

    report_text = "\n".join(report_lines)

    with open(RESULTS_DIR / "metrics" / "summary_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)


def save_metrics_csv(metrics_list):
    """Save comparison metrics as CSV."""
    rows = []
    for m in metrics_list:
        rows.append({
            "Model": m["model"],
            "Avg Detections/Image": round(m["avg_detections_per_image"], 2),
            "Std Detections": round(m["std_detections"], 2),
            "Avg Vehicle Detections": round(m["avg_vehicle_detections"], 2),
            "Avg Confidence": round(m["avg_confidence"], 4),
            "Avg Inference (ms)": round(m["avg_inference_ms"], 2),
            "Std Inference (ms)": round(m["std_inference_ms"], 2),
            "FPS": round(m["fps"], 2),
            "Total Detections": m["total_detections_all_images"],
            "Total Vehicle Detections": m["total_vehicle_detections"],
        })

    df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / "metrics" / "model_comparison.csv"
    df.to_csv(str(csv_path), index=False)
    print(f"\nMetrics saved to: {csv_path}")

    json_path = RESULTS_DIR / "metrics" / "model_comparison.json"
    with open(json_path, "w") as f:
        json.dump(metrics_list, f, indent=2)


def main():
    print("=" * 60)
    print("  MODEL COMPARISON PIPELINE")
    print("  Vehicle Detection on Aerial Traffic Images")
    print("=" * 60)

    setup_dirs()

    images = sorted(INPUT_DIR.glob("*.jpg"))
    print(f"\nFound {len(images)} images for inference.\n")

    all_model_results = {}
    metrics_list = []

    for model_name, model_path in MODELS.items():
        print(f"\n[MODEL] Running {model_name}...")
        results, avg_time = run_inference(model_name, model_path, images)
        all_model_results[model_name] = results
        metrics = aggregate_metrics(model_name, results, avg_time)
        metrics_list.append(metrics)

    print("\n\n" + "=" * 60)
    print("  GENERATING COMPARISON CHARTS")
    print("=" * 60)

    plot_inference_time_comparison(metrics_list)
    print("  [DONE] Inference time comparison chart")

    plot_detection_count_comparison(metrics_list)
    print("  [DONE] Detection count comparison chart")

    plot_confidence_distribution(all_model_results)
    print("  [DONE] Confidence distribution chart")

    plot_class_distribution(metrics_list)
    print("  [DONE] Class distribution chart")

    plot_fps_comparison(metrics_list)
    print("  [DONE] FPS comparison chart")

    plot_model_size_vs_accuracy(metrics_list)
    print("  [DONE] Model size vs accuracy chart")

    create_side_by_side_detection(images, all_model_results)
    print("  [DONE] Side-by-side detection comparisons")

    save_metrics_csv(metrics_list)

    print("\n")
    generate_summary_report(metrics_list)

    print(f"\nAll results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
