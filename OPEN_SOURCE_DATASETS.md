# Open-Source Datasets

This project is trained only on **publicly available, openly licensed** image data —
no synthetic or manufactured samples. Diagnosis is assigned at the **patient level**:
each patient is a bag of cell/field images, and the bag carries the real diagnosis.

The seven target classes are **Healthy, AML, CML, ALL, CLL, MDS, MPN**. No single open
dataset covers all seven, so coverage is assembled from several peer-reviewed sources.
Cite the **original** repositories (TCIA / Mendeley / figshare / the dataset papers),
not the Kaggle mirrors — Kaggle is only a convenience download.

## Class coverage

| Class | Dataset(s) | Cell modality | Real per-patient clinical data? |
|-------|-----------|---------------|---------------------------------|
| Healthy | PBC-Barcelona; AML-LMU non-malignant controls; C-NMC `hem` | single-cell PBS | no |
| AML | AML-Cytomorphology_LMU; **CPTAC-AML** | single-cell PBS / BM slide | **CPTAC: yes** |
| ALL | C-NMC 2019 (in repo); ALL-IDB | single + multi-cell | no |
| CML | LeukemiaAttri | single + multi-cell PBS | no |
| CLL | LeukemiaAttri | single + multi-cell PBS | no |
| MDS | MDS bone-marrow cell dataset | single-cell BM aspirate | verify on download |
| MPN | Ph-negative MPN histopathology | **bone-marrow trephine tissue** | no |

> **Condition vector:** only CPTAC-AML (and possibly the MDS set) ship real per-patient
> labs. For every other source the condition vector stays all-zeros — it is never
> derived from the label, so it cannot leak the answer.

> **Modality caveat:** MPN is tissue histopathology, the rest are cell images. Mixing
> modalities risks the model learning "which dataset" instead of "which disease." The
> color homologator harmonizes sources, and `run.py shortcut-audit` must confirm the
> model is not reading source/modality before any result is trusted.

## Datasets

### Healthy — PBC-Barcelona (Acevedo et al. 2020)
- Normal peripheral blood cells, 8 cell types, ~17k images.
- License: **CC-BY-4.0**. DOI: `10.17632/snkd93bnjr.1`
- https://data.mendeley.com/datasets/snkd93bnjr/1
- *Acevedo A. et al. (2020), Data in Brief 30:105474.*

### AML + Healthy controls — AML-Cytomorphology_LMU (Matek et al. 2019)
- 18,365 single-cell PBS images, 100 AML patients + 100 non-malignant controls.
- License: **TCIA / CC-BY**. DOI: `10.7937/tcia.2019.36f5o9ld`
- https://www.cancerimagingarchive.net/collection/aml-cytomorphology_lmu/
- *Matek C. et al. (2019), Nature Machine Intelligence 1:538–544.*

### AML + clinical — CPTAC-AML
- Bone-marrow slide microscopy (AML M1/M2) **with clinical supporting data** — the one
  open source that can populate the condition vector.
- License: **TCIA / CC-BY**. DOI: `10.7937/TCIA.2019.B6FOE619`
- https://www.cancerimagingarchive.net/collection/cptac-aml/

### ALL — C-NMC 2019 (Gupta & Gupta) — *already in repo*
- B-ALL vs healthy, patient IDs encoded in filenames.
- License: **TCIA / CC-BY**. DOI: `10.7937/tcia.2019.dc64i46r`
- https://www.cancerimagingarchive.net/collection/c-nmc-2019/

### CLL + CML (and ALL/AML) — LeukemiaAttri (Rehman et al., MICCAI 2024)
- Peripheral blood smears across all four leukemia types, ~28.9k images, multi-microscope.
- License: **unconfirmed** — confirm reuse / request permission before redistribution.
- Paper DOI: `10.1007/978-3-031-72384-1_52`
- https://github.com/intelligentMachines-ITU/Blood-Cancer-Dataset-Lukemia-Attri-MICCAI-2024

### MDS — Bone-marrow cell dataset (Scientific Data 2025)
- 25,009 bone-marrow cell images from 125 MDS-diagnosed patients, 27 cell categories.
- License: **verify** (figshare). DOI: `10.6084/m9.figshare.28737170.v1`
- https://doi.org/10.6084/m9.figshare.28737170.v1

### MPN — Ph-negative MPN histopathology (Data in Brief 2023)
- 300 bone-marrow trephine images (ET / PV / PMF).
- License: **CC-BY-4.0**. DOI: `10.17632/hbdh66ws8d.1`
- https://data.mendeley.com/datasets/hbdh66ws8d/1

## Where the data goes on disk

The loader reads paths from `data/datasets.json`; default layout under `data/`:

```
data/
  matek19/              AML-Cytomorphology_LMU (AML + healthy controls)
  cancer_corpus/        C-NMC 2019 (ALL + healthy)
  bone_marrow/          Matek-2021 BM morphology (auxiliary, cell-type only)
  pbc_barcelona/        Healthy peripheral blood cells
  cptac_aml/
    images/             slide tiles
    metadata.csv        patient_id, diagnosis, blast_pct, wbc, ... (condition vector)
  mds_bone_marrow/      MDS bone-marrow cells (one diagnosis folder)
  mpn_histopathology/   ET/ PV/ MF trephine tiles
  leukemia_attri/
    ALL/  AML/  CLL/  CML/   one diagnosis folder per leukemia type
```

## How to enable a dataset

Each new source is registered in `setup_datasets.json` (and `data/datasets.json`) with
`"enabled": false`. After downloading into the folder above:

1. Set `"enabled": true` for that entry.
2. `python run.py normalize-datasets --manifest data/datasets.json`
3. Check `data/normalized/normalization_summary.json` shows non-zero **patient** counts
   for the class with `label_source: diagnosis`.
4. `python run.py shortcut-audit` — confirm the label is not recoverable from source/modality.

## License compliance

CC-BY / TCIA sources require attribution (cite the DOIs above). LeukemiaAttri and the
MDS figshare license must be confirmed before any redistribution. TCIA collections are
also redistributed under the TCIA data-usage policy — cite the collection DOI and TCIA
(*Clark K. et al. (2013), J. Digit. Imaging 26(6):1045–1057*).
