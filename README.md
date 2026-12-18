# AI-Assisted Microscopy Workshop: Building MalarialAI

Notes, notebook, data and trained models from the hands-on **AI-assisted microscopy** session I attended at the
**ICCAR 2026 pre-conference workshop "AI for Microbiology & AMR"** (6th International Conference on Contemporary
Antimicrobial Research), IIT Delhi, **Thursday 10 December 2026**, Lecture Hall Complex 318.

In the session we trained machine-learning models to **find red blood cells in Giemsa-stained thin blood smears and
decide which ones are infected with *Plasmodium falciparum***, then chained them into one pipeline that reports
parasitaemia.

> ⚠️ Teaching material only. The models here are an educational prototype, **not** a diagnostic tool.

| | |
|---|---|
| **Session** | Hands-on: AI-assisted microscopy (11:35 AM to 1:35 PM), after the lecture *Introduction to AI-assisted microscopy* by Prof. Ravikrishnan Elangovan (DBEB, IIT Delhi) |
| **Instructors** | Mohammed Sinad (Lead Product Engineer, AI) and Naman Gautam (Edge AI Engineer), MiMD, DBEB, IIT Delhi |
| **Platform** | Google Colab, free T4 GPU |
| **Notebook** | [`ICCAR-AI-Workshop.ipynb`](ICCAR-AI-Workshop.ipynb) |
| **Workshop files** | https://tinyurl.com/iccar-ai-workshop |

---

## Repository contents

```
AI-Assisted-Microscopy-Workshop/
├── ICCAR-AI-Workshop.ipynb          # the Colab notebook used in the session (no coding needed: forms + ▶)
├── data/
│   ├── README.md                    # full dataset description (format, counts, splits, licence)
│   ├── colony.jpg                   # agar plate photo for the classic colony-counting activity
│   └── plasmocount_subset50/
│       ├── annotations.json         # expert boxes + labels for every cell
│       └── images/                  # 50 Giemsa thin-smear fields (JPEG)
└── models/
    ├── best.pt                      # my trained YOLO11n cell detector (5.5 MB)
    └── resnet18_cell_classifier.pth # my trained ResNet18 infected/uninfected classifier (44.8 MB)
```

---

## Data at a glance

The data is a **50-image subset of PlasmoCount** (Davidson & Baum, 2021; Mendeley Data v2; CC BY 4.0).
See [`data/README.md`](data/README.md) for the full description.

| Property | Value |
|---|---|
| Organism / stain | *P. falciparum*, Giemsa-stained **thin** blood smears, 100x objective |
| Images (fields of view) | **50** JPEGs (40 from PlasmoCount `training.json`, 10 from `test.json`) |
| Annotated cells | **4,544** red blood cells with bounding boxes |
| Labels | uninfected **3,934** (86.6%) · infected **450** (9.9%) · not_sure **160** (3.5%) |
| Cells per image | 12 to 234 (mean 91) |
| Image sizes | 6 different cameras/resolutions, from 1600 × 1200 to 4080 × 3072 px |
| Full PlasmoCount dataset | ~38,000 labelled red cells from 6 research centres, ~6% infected |

**Default split used in the session** (whole images, never single cells; seed 42):

| Split | Images | Cells | Infected | Uninfected | Not sure |
|---|---|---|---|---|---|
| Training (~70%) | 34 | 3,274 | 293 | 2,855 | 126 |
| Validation (~15%) | 8 | 653 | 107 | 514 | 32 |
| Test (~15%, opened once) | 8 | 617 | 50 | 565 | 2 |

The test set keeps its real-life imbalance: 50 of 615 labelled test cells are infected, so a "lazy" model that always
answers *uninfected* is 92% accurate but finds **0** infected cells (sensitivity 0%).

---

## What we built: two models working as a team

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
| Saved file | `models/best.pt` | `models/resnet18_cell_classifier.pth` |

Segmentation was also demonstrated with **Cellpose** (`cpsam` pretrained model), which outlines cells with no
training but cannot tell infected from uninfected.

---

## Session outline (notebook sections)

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

## Key concepts covered

- **AI ⊃ ML ⊃ deep learning ⊃ CNNs**; CNN history (AlexNet 2012, ResNet 2015, Transformer 2017, ViT 2020) and newer transformer models (RF-DETR, DINOv2, SAM).
- **Malaria background**: 282 million cases and 610,000 deaths in 2024 (WHO); five human *Plasmodium* species; ring, trophozoite, schizont and gametocyte stages; thick vs thin smears; microscopy vs RDT vs PCR.
- **Data hygiene**: QC of fields, split by slide/image not by cell, keep the test set at real-life prevalence, augment training data only.
- **Imbalanced data**: augmentation, weighted loss, resampling, and judging by recall/precision/F1 instead of accuracy.
- **Human in the loop**: biologists define the question, make the labels, review flags and sign off; corrections become new training data.

---

## How to reproduce

1. Open `ICCAR-AI-Workshop.ipynb` in [Google Colab](https://colab.research.google.com/) → *File › Save a copy in Drive*.
2. *Runtime › Change runtime type › T4 GPU*.
3. Zip the `data/` folder of this repo as `data.zip` (or download it from the workshop link) and upload it at step 0.2.
4. Run the cells top to bottom (▶). YOLO training takes 3–4 min, ResNet 1–2 min on a T4.

To reuse my trained models without retraining:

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

## Credits and citation

- Workshop designed and taught by **Mohammed Sinad** and **Naman Gautam**, MiMD, DBEB, IIT Delhi, as part of the ICCAR 2026 pre-conference workshop (IIT Delhi). Slides and notebook are their teaching material.
- Dataset: Davidson, M. S., *et al.* (2021). Automated detection and staging of malaria parasites from cytological smears using convolutional neural networks. *Biological Imaging* 1, e2. [doi:10.1017/S2633903X21000015](https://doi.org/10.1017/S2633903X21000015). Data: PlasmoCount, Mendeley Data, v2, licence **CC BY 4.0**.
- Tools: [Ultralytics YOLO11](https://docs.ultralytics.com/), [PyTorch / torchvision](https://pytorch.org/), [Cellpose](https://www.cellpose.org/), [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling), [BioImage.IO](https://bioimage.io/).
