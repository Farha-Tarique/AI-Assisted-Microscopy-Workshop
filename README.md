# Malaria thin-smear AI: YOLO11 cell detection + ResNet18 infection classifier (workshop)

![status](https://img.shields.io/badge/status-teaching%20material-lightgrey)
![python](https://img.shields.io/badge/Python-Colab-3776AB?logo=python&logoColor=white)
![pytorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?logo=pytorch&logoColor=white)
![yolo](https://img.shields.io/badge/Ultralytics-YOLO11n-111F68)
![data](https://img.shields.io/badge/data-PlasmoCount%20subset%20(CC%20BY%204.0)-green)

These are the notebook, data subset and trained models from a hands-on session on AI-assisted microscopy: the ICCAR 2026 pre-conference workshop "AI for Microbiology & AMR", IIT Delhi, 10 December 2026. A YOLO11n detector finds red blood cells in Giemsa-stained thin smears, a ResNet18 classifier labels each cell as *P. falciparum*-infected or uninfected, and together they report parasitaemia.

> ⚠️ **Teaching material only.** The models are an educational prototype trained on 34 images for a few minutes. They are **not** a diagnostic tool and have not been validated.

| | |
|---|---|
| **Session** | Hands-on: AI-assisted microscopy (11:35 AM–1:35 PM), after the lecture *Introduction to AI-assisted microscopy* by Prof. Ravikrishnan Elangovan (DBEB, IIT Delhi) |
| **Instructors** | Mohammed Sinad (Lead Product Engineer, AI) and Naman Gautam (Edge AI Engineer), MiMD, DBEB, IIT Delhi |
| **Platform** | Google Colab, free T4 GPU |
| **Notebook** | [`ICCAR-AI-Workshop.ipynb`](ICCAR-AI-Workshop.ipynb) |
| **Workshop files** | https://tinyurl.com/iccar-ai-workshop |

---

## 1. Workflow

```
Full smear field ──► YOLO11n (WHERE?) ──► crop every cell ──► ResNet18 (WHAT?) ──► boxes + labels + parasitaemia
                     detects every RBC                         infected / uninfected
```

**Parasitaemia = infected red cells ÷ all red cells × 100**

| | Detector: YOLO11n | Classifier: ResNet18 |
|---|---|---|
| Question | Where is every cell? | Is this cell infected? |
| Pretrained on | COCO (`yolo11n.pt`) | ImageNet (`ResNet18_Weights.DEFAULT`), last layer replaced with 2 outputs |
| Training input | whole fields + boxes, one class `cell` (YOLO format) | single-cell crops from expert boxes |
| Settings | 30 epochs, image size 640, batch 16 (8 if GPU memory runs out) | 3 epochs, 224 × 224, batch 32, Adam lr 1e-4, cross-entropy, random horizontal flip |
| Imbalance handling | n/a | at most 3 uninfected crops per infected crop; `not_sure` cells left out |
| Crops used (default split) | n/a | train 293 infected + 879 uninfected; val 107 + 321 |
| Output | box, class ID, detection confidence (**D**) | class + classification confidence (**C**) |
| Saved file | `models/best.pt` (5.5 MB) | `models/resnet18_cell_classifier.pth` (44.8 MB) |

Cellpose (`cpsam` pretrained model) was also used to show segmentation without training. It outlines cells but cannot tell infected from uninfected.

---

## 2. Key features

- Image-level train/validation/test split (seed 42), so cells from one field never cross splits. The test set keeps its natural class imbalance.
- The session shows the "accuracy trap" with numbers: on the test split, a model that always answers *uninfected* is 92 % accurate but has 0 % sensitivity.
- Evaluation is taught with IoU (≥ 0.5 = hit), mAP, sensitivity/recall, precision/PPV and F1, plus Grad-CAM heat maps.
- No-code notebook: Colab forms with ▶ buttons, and the helper code sits in one hidden "toolbox" cell.

---

## 3. Repository structure

```
AI-Assisted-Microscopy-Workshop/
├── ICCAR-AI-Workshop.ipynb          # Colab notebook used in the session (forms + ▶)
├── data/
│   ├── README.md                    # dataset description (format, counts, splits, licence)
│   ├── colony.jpg                   # agar plate photo for the classic colony-counting activity
│   └── plasmocount_subset50/
│       ├── annotations.json         # expert boxes + labels for every cell
│       └── images/                  # 50 Giemsa thin-smear fields (JPEG)
└── models/
    ├── best.pt                      # trained YOLO11n cell detector
    └── resnet18_cell_classifier.pth # trained ResNet18 infected/uninfected classifier
```

---

## 4. Data

A **50-image subset of PlasmoCount** (Davidson et al. 2021; Mendeley Data v2; CC BY 4.0). Full description: [`data/README.md`](data/README.md).

| Property | Value |
|---|---|
| Organism / stain | *P. falciparum*, Giemsa-stained **thin** blood smears, 100x objective |
| Images (fields of view) | **50** JPEGs (40 from PlasmoCount `training.json`, 10 from `test.json`) |
| Annotated cells | **4,544** red blood cells with bounding boxes |
| Labels | uninfected **3,934** (86.6 %) · infected **450** (9.9 %) · not_sure **160** (3.5 %) |
| Cells per image | 12 to 234 (mean 91) |
| Image sizes | 6 cameras/resolutions, 1600 × 1200 to 4080 × 3072 px |
| Full PlasmoCount dataset | ~38,000 labelled red cells from 6 research centres, ~6 % infected |

**Default split** (whole images, never single cells; seed 42):

| Split | Images | Cells | Infected | Uninfected | Not sure |
|---|---|---|---|---|---|
| Training (~70 %) | 34 | 3,274 | 293 | 2,855 | 126 |
| Validation (~15 %) | 8 | 653 | 107 | 514 | 32 |
| Test (~15 %, opened once) | 8 | 617 | 50 | 565 | 2 |

---

## 5. Requirements and how to reproduce

Requirements: a Google account and Colab with a T4 GPU. Step 0.1 installs `ultralytics`, `cellpose` and `gdown`. `[TODO: pin the ultralytics / torch / cellpose versions used in the session, e.g. from pip freeze]`

1. Open `ICCAR-AI-Workshop.ipynb` in [Google Colab](https://colab.research.google.com/) → *File › Save a copy in Drive*.
2. *Runtime › Change runtime type › T4 GPU*.
3. Zip the `data/` folder as `data.zip` (or download it from the workshop link) and upload it at step 0.2.
4. Run the cells top to bottom (▶). YOLO training takes 3–4 min, ResNet 1–2 min on a T4.

To reuse the trained models without retraining:

```python
from ultralytics import YOLO
import torch, torch.nn as nn
from torchvision import models

detector = YOLO("models/best.pt")                          # one class: "cell"

classifier = models.resnet18()
classifier.fc = nn.Linear(classifier.fc.in_features, 2)   # infected / uninfected
ckpt = torch.load("models/resnet18_cell_classifier.pth", map_location="cpu")
classifier.load_state_dict(ckpt["state_dict"])
idx_to_class = {v: k for k, v in ckpt["class_to_idx"].items()}   # {0: "infected", 1: "uninfected"}
classifier.eval()
# crops: resize to 224 x 224, ImageNet normalisation mean [.485, .456, .406], std [.229, .224, .225]
```

---

## 6. Session outline (notebook sections)

| # | Section | What we did |
|---|---|---|
| 0 | Setup | Copy notebook to Drive, switch on T4 GPU, install `ultralytics`, `cellpose`, `gdown`, upload `data.zip` |
| 1 | How computers see | Classify 6 cells by eye, compute parasitaemia, zoom until the image becomes pixel values (0–255) |
| 2 | Colab, filters, Cellpose | 3 × 3 kernels (blur, sharpen, edges); classic colony counting (threshold + watershed, ~88 colonies); Cellpose segmentation; area/shape measurements (≈0.046 µm/pixel, assuming a 7.5 µm RBC) |
| 3 | Dataset | Explore PlasmoCount, label counts, the accuracy trap, train/val/test split by image, build YOLO and crop datasets |
| 4 | Labelling | View expert labels (incl. `not_sure`), label 5 cells yourself; X-AnyLabeling demo; choosing models from the BioImage.IO model zoo |
| 5 | Training | Transfer learning; train YOLO11n and ResNet18; "you vs the AI" rematch; overfitting |
| 6 | Reading new smears | Save models (`my_malaria_models.zip`), run the full YOLO → crop → ResNet pipeline on unseen test fields |
| 7 | Is it any good? | IoU (≥ 0.5 = hit), mAP, sensitivity/recall, precision/PPV, F1; Grad-CAM heat maps (explainable AI) |
| 8 | Claude in daily work | Using Claude to write analysis code; Hugging Face MCP and Skills to find models, datasets and papers |

**Key concepts covered:** AI ⊃ ML ⊃ deep learning ⊃ CNNs, and CNN history (AlexNet 2012, ResNet 2015, Transformer 2017, ViT 2020) up to newer transformer models (RF-DETR, DINOv2, SAM). Malaria background: 282 million cases and 610,000 deaths in 2024 (WHO), five human *Plasmodium* species, ring/trophozoite/schizont/gametocyte stages, thick vs thin smears, and microscopy vs RDT vs PCR. Data hygiene: QC of fields, splitting by slide/image, test set kept at real-life prevalence, augmenting training data only. Imbalanced data: augmentation, weighted loss, resampling, and judging by recall/precision/F1 rather than accuracy. Human in the loop: biologists define the question, make the labels, review flags and sign off, and their corrections become new training data.

---

## 7. Outputs and validation status

- Outputs: annotated fields (boxes with **D** and **C** scores), per-image parasitaemia, and the two model files in `models/`.
- Metrics of the saved models on the 8-image test split: `[TODO: add detector mAP50 and classifier sensitivity / precision / F1 from notebook section 7, or state "not recorded"]`
- Not validated on independent slides, other microscopes or other *Plasmodium* species.

## 8. Known limitations

- Small training set (34 images) with very short training (3 ResNet epochs), and results vary from run to run.
- `not_sure` cells are excluded from classifier training and evaluation.
- Some images are not fully annotated (a few cells have no box), which counts real detections as false positives.
- The pixel size (0.046 µm/px) is estimated from an assumed 7.5 µm RBC diameter, not calibrated.

---

## 9. Credits, citation and license

- Workshop designed and taught by **Mohammed Sinad** and **Naman Gautam**, MiMD, DBEB, IIT Delhi, as part of the ICCAR 2026 pre-conference workshop (IIT Delhi). The slides and notebook are their teaching material. `[TODO: confirm with the instructors that the notebook may be redistributed, and under which licence]`
- Dataset: Davidson, M. S., *et al.* (2021). Automated detection and staging of malaria parasites from cytological smears using convolutional neural networks. *Biological Imaging* 1, e2. [doi:10.1017/S2633903X21000015](https://doi.org/10.1017/S2633903X21000015). Data: PlasmoCount, Mendeley Data, v2, licence **CC BY 4.0**.
- Tools: [Ultralytics YOLO11](https://docs.ultralytics.com/) (AGPL-3.0, which also applies to the trained `best.pt` weights `[Verify]`), [PyTorch / torchvision](https://pytorch.org/), [Cellpose](https://www.cellpose.org/), [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling), [BioImage.IO](https://bioimage.io/).
- License for this repository: `[TODO: add a LICENSE file; the data subset stays CC BY 4.0]`

**[Verify]:** the PlasmoCount DOI above; the Cellpose-SAM (`cpsam`) citation; the WHO 2024 malaria figures quoted in the notebook; the Ultralytics licence terms for redistributed weights.

---

*The previous version of this README is preserved verbatim in [`docs/README_previous.md`](docs/README_previous.md).*
