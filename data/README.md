# Data used in the workshop

## 1. `plasmocount_subset50/`: malaria thin-smear images

A 50-image subset of the **PlasmoCount** dataset, prepared by the workshop instructors.

| Property | Value |
|---|---|
| Source | PlasmoCount, Mendeley Data (version 2), Davidson & Baum, 2021 |
| Licence | CC BY 4.0: free to use and redistribute with citation |
| Organism | *Plasmodium falciparum* |
| Sample | Giemsa-stained **thin** blood smears, 100x oil objective |
| Full dataset | ~38,000 red cells labelled infected/uninfected, from 6 research centres, ~6% infected |
| This subset | 50 fields of view, 4,544 annotated cells |
| Origin within PlasmoCount | 40 images from `training.json`, 10 from `test.json` |
| File format | JPEG, file names are UUIDs (e.g. `01d15433-baea-48c1-a48d-5521568846d6.jpg`) |

### Label counts

| Label | Cells | Share |
|---|---|---|
| `uninfected` | 3,934 | 86.6% |
| `infected` | 450 | 9.9% |
| `not_sure` | 160 | 3.5% |
| **Total** | **4,544** | |

Cells per image range from 12 to 234 (mean 91). Some images are not fully annotated (a few cells have no box).

### Image sizes (6 different cameras / set-ups)

| Width × height (px) | Images |
|---|---|
| 1600 × 1200 | 12 |
| 2560 × 1920 | 11 |
| 2752 × 2192 | 10 |
| 1608 × 1608 | 8 |
| 2592 × 1944 | 4 |
| 4080 × 3072 | 5 |

Stain colour, brightness and cell crowding vary between images, which the models must cope with.

### `annotations.json` format

A list with one entry per image. Boxes use **r = row (y)** and **c = column (x)** in pixels.

```json
[
  {
    "image": {"pathname": "images/f890f836-bbd3-4136-9e57-da3aa54657fb.jpg", "source": "training.json"},
    "objects": [
      {"bounding_box": {"minimum": {"r": 0, "c": 1719}, "maximum": {"r": 207, "c": 1886}},
       "category": "uninfected"},
      ...
    ]
  },
  ...
]
```

In the notebook, boxes are converted to YOLO format (`class x_centre y_centre width height`, normalised 0–1,
single class `cell`) for the detector, and cropped into `infected/` and `uninfected/` folders for the classifier.
`not_sure` cells are used as boxes for YOLO but left out of classifier training.

### Default train / validation / test split

Whole images are split (never single cells, because cells from one image share its stain and lighting),
shuffled with seed 42, 15% validation and 15% test:

| Split | Images | Cells | Infected | Uninfected | Not sure |
|---|---|---|---|---|---|
| Training | 34 | 3,274 | 293 | 2,855 | 126 |
| Validation | 8 | 653 | 107 | 514 | 32 |
| Test | 8 | 617 | 50 | 565 | 2 |

For ResNet18 training the uninfected crops are capped at 3 per infected crop:
training 293 infected + 879 uninfected, validation 107 infected + 321 uninfected.
The test set is not rebalanced: it keeps the real-life ratio.

## 2. `colony.jpg`: agar plate

An 800 × 520 px photograph of bacterial colonies on an agar plate, used for the classic computer-vision activity
(background correction → threshold → watershed split → count, about 88 colonies; 90 mm dish for size measurements).
No AI is involved: it shows why fixed rules break with uneven light or touching objects.

## Citation

Davidson, M. S., Andradi-Brown, C., Yahiya, S., Chmielewski, J., O'Donnell, A. J., Gurung, P., Jeninga, M. D.,
Prommana, P., Andrew, D. W., Petter, M., Uthaipibull, C., Boyle, M. J., Ashdown, G. W., Dvorin, J. D., Reece, S. E.,
Wilson, D. W., Cunningham, K. A., Ando, D. M., Dimon, M., & Baum, J. (2021). Automated detection and staging of
malaria parasites from cytological smears using convolutional neural networks. *Biological Imaging*, 1, e2.
https://doi.org/10.1017/S2633903X21000015
