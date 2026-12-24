# NeuroAssist AI — Brain MRI Analysis & Big Data Research Prototype

An assistive medical imaging research workstation that analyzes uploaded 2D brain MRI slices, segments major anatomical structures using a PyTorch **U-Net**, highlights potential regions of interest for review, and generates a structured report for qualified medical professionals.

> **Important Clinical Disclaimer:**  
> This system is an **assistive research prototype, not a diagnostic tool**. It must **not** be used independently to diagnose a tumor, rule out neurological disease, or replace qualified radiological interpretation.

---

## 1. End-to-End Workflow

1. **Upload:** Doctor uploads a 2D brain MRI scan (PNG/JPG/BMP/TIFF) or selects a demo case. Raw scan data is stored in **Hadoop HDFS** (with automatic local HDFS mirror fallback).
2. **Preprocessing:** Standardizes to `256×256`, reduces noise, extracts the intracranial brain mask, and applies CLAHE contrast enhancement.
3. **Brain Segmentation:** PyTorch `UNet2D` segments **CSF & Ventricles**, **Gray Matter**, and **White Matter**.
4. **Tumor-Category Classification:** Optional ResNet-50 classifies uploaded 2D MRI images into the Kaggle notebook's four image-folder labels (`glioma`, `meningioma`, `notumor`, `pituitary`) after training and loading its checkpoint.
5. **Abnormality Analysis:** Combines bilateral midsagittal symmetry comparison, parenchymal Z-score intensity deviation, and U-Net ROI probability to flag focal regions of interest.
6. **Visualization:** Displays Original Scan, Preprocessed Slice, Anatomical Segmentation Overlay, Abnormality Attention Heatmap, Side-by-Side Comparison, and Interactive Opacity Blend.
7. **Structured Report & Cohort Analytics:** Generates a patient-independent medical review report stored in **MongoDB** (with JSON fallback), streams lifecycle events via **Apache Kafka**, and aggregates aging-related CSF/brain trends via **Apache Spark**.

---



## 2. Technology Stack

| Technology | Responsibility |
| --- | --- |
| **Python 3.13** | Main backend & AI pipeline language |
| **PyTorch (`UNet2D` / `UNet3D`)** | Brain anatomical & ROI segmentation |
| **Torchvision ResNet-50** | Optional four-class MRI image classification |
| **OpenCV / NumPy / scikit-learn** | MRI preprocessing, symmetry & heatmap analysis |
| **Apache Spark (PySpark)** | Batch cohort analytics across MRI datasets |
| **Apache Kafka** | Real-time scan-processing lifecycle events |
| **Hadoop HDFS (WebHDFS)** | Distributed storage for MRI scan datasets |
| **MongoDB** | Patient-independent scan metadata & reports |
| **Flask** | Backend REST APIs (`/api/scans/analyze`, `/api/health`, etc.) |
| **React.js + Vite** | Interactive radiology workstation dashboard |

---

## 3. Running Locally (Recommended Quickstart)

### Prerequisites
- Python virtual environment already configured at `backend\.venv`
- Node.js + npm dependencies installed in `frontend\node_modules`

### One-Command Start

From the project root (`d:\BDA`):

```powershell
npm start
```

This opens the **Flask API** (`http://127.0.0.1:5000`) and **React Dashboard** (`http://localhost:5173`).

### Option B: Manual Start (Two Terminals)

**Terminal 1 — Flask Backend:**
```powershell
cd d:\BDA\backend
.\.venv\Scripts\python.exe app.py
```

**Terminal 2 — React Frontend:**
```powershell
cd d:\BDA\frontend
npm run dev
```



Open **http://localhost:5173** in your browser.



---

## 4. Connecting Full Big Data Services (Docker Compose)

When you want live **MongoDB**, **Apache Kafka**, **Hadoop HDFS**, and **Apache Spark** containers instead of local fallbacks:

```powershell
cd d:\BDA
docker compose up -d
```

The Flask backend automatically detects live containers on `localhost` (`27017`, `9092`, `9870`, `7077`) and switches status pills in the dashboard header from amber fallback mode to green live mode.

---

## 5. Training the MRI Tumor-Category Classifier

The classifier follows the ResNet-50 approach and class folders in [the Kaggle notebook](https://www.kaggle.com/code/yousefmohamed20/brain-tumor-mri-accuracy-99). Pull the notebook source with Kaggle CLI if you want to inspect it:

```powershell
kaggle kernels pull yousefmohamed20/brain-tumor-mri-accuracy-99 -p "D:\path\to\notebook"
```

The notebook source is not a trained model checkpoint. Download its dataset (`masoudnickparvar/brain-tumor-mri-dataset`) through Kaggle or prepare it locally with either `Training/` & `Testing/` or `train/` & `test/` layout:

```text
dataset/
  Training/   (or train/)
    glioma/
    meningioma/
    notumor/
    pituitary/
  Testing/    (or test/)
    glioma/
    meningioma/
    notumor/
    pituitary/
```

Then train and evaluate using the held-out `Testing/` (or `test/`) folder:

```powershell
cd d:\BDA\backend
.\.venv\Scripts\python.exe scripts\train_tumor_classifier.py --data-dir "D:\BDA\datasets\brain-tumor-mri-dataset" --epochs 12
```

The best checkpoint is written to `backend/models/brain_tumor_resnet50.pt`, with held-out metrics in `backend/models/tumor_classifier_metrics.json`. The API loads the classifier on startup; restart Flask after training. The notebook's title is not a performance guarantee: use the metrics generated by your training run, and do not treat them as clinical performance or a diagnosis. If ImageNet weights cannot be downloaded, pass `--no-pretrained`.

The classifier section in the report remains unavailable until this checkpoint exists. Keep the existing U-Net segmentation path for anatomical overlays; the ResNet-50 model predicts only the four folder labels and does not create tumor masks.

## 6. Training U-Net on Real MRI Datasets

The prototype ships with demo weights (`backend/models/unet_brain.pt`) trained on synthetic slices. To train on a **real labeled brain MRI segmentation dataset** (such as BraTS 2D slices, OASIS, or Kaggle Brain MRI Segmentation), organize your dataset in any of these layouts:

- **Flat folders:** `dataset/images/` + `dataset/masks/`
- **Pre-split folders:** `dataset/train/images/`, `dataset/train/masks/`, `dataset/val/images/`, `dataset/val/masks/`
- **Paired suffix style:** `*_mask.png` / `*_mask.tif` alongside each slice image

Then run:

```powershell
cd d:\BDA\backend
.\.venv\Scripts\python.exe scripts\train_unet_dataset.py --data-dir "D:\path\to\your\mri_dataset" --epochs 25 --batch-size 8
```

Key capabilities of `train_unet_dataset.py`:
- Uses the exact same `preprocess_mri_image` pipeline as inference (`256×256` padding, CLAHE, brain masking).
- Supports both **5-class masks** (`0=Bg, 1=CSF, 2=GM, 3=WM, 4=ROI`) and **binary tumor/lesion masks** (`0` / `255`) automatically via `--mask-mode auto`.
- Applies spatial & intensity augmentations, trains with combined **Weighted Cross-Entropy + Soft Dice Loss**, tracks **Validation Dice & IoU**, and saves the best checkpoint to `backend/models/unet_brain.pt` plus `backend/models/training_history.json`.

To re-run the quick synthetic demo training instead:

```powershell
cd d:\BDA\backend
.\.venv\Scripts\python.exe scripts\generate_sample_mris.py
.\.venv\Scripts\python.exe scripts\train_unet_demo.py
```


___########___
RUN THE CODE
cd d:\BDA; npm start