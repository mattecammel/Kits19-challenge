# KiTS19 — Kidney and Kidney-Tumour Segmentation from Abdominal CT

A 2D deep-learning pipeline for the semantic segmentation of kidneys and renal tumours in contrast-enhanced
abdominal CT, developed on the [KiTS19](https://kits19.grand-challenge.org/) (Kidney Tumour Segmentation)
challenge dataset. The pipeline covers format conversion, intensity windowing, slice-wise dataset generation,
U-Net training with a pre-trained ResNet-18 encoder, and inference on held-out volumes.

---

## 1. Motivation and design rationale

The KiTS19 corpus provides pre-operative arterial-phase CT volumes with voxel-wise reference annotations for
three classes: background, kidney parenchyma, and tumour. The volumes are distributed in NIfTI format
(`imaging.nii.gz` / `segmentation.nii.gz`) and are **anisotropic and non-uniform in depth**: the number of axial
slices varies considerably from case to case.

This heterogeneity motivated the central design decision of this work. Rather than training a fully volumetric
(3D) network — which would require resampling every study to a common voxel grid and would impose a substantial
memory cost — the volumes are **decomposed into 2D axial slices**, segmented independently, and subsequently
recomposed into 3D label volumes. This keeps the input tensor shape constant across cases, allows the reuse of
2D encoders pre-trained on large natural-image corpora, and reduces the training footprint to a level that is
tractable on a single consumer GPU.

---

## 2. Repository contents

| Path | Description |
| --- | --- |
| `src/nifti_to_dicom.py` | Conversion utilities from NIfTI volumes to DICOM series (single-file and batch). |
| `src/kits19_segmentation.py` | End-to-end pipeline: dataset indexing, windowing, JPEG/PNG export, U-Net training, inference. |
| `docs/images/` | Figures reproduced from the original experimental report. |
| `docs/Kits19_report_original_it.pdf` | The original laboratory report (Italian), retained for provenance. |

Both scripts are verbatim `nbconvert` exports of the working Jupyter notebooks and are documented here as an
experimental record. They contain absolute paths from the development machine and a number of transcription
artefacts inherited from the notebook session; see [§8 Limitations](#8-known-limitations).

---

## 3. Data inspection and format conversion

To characterise the raw data, a subset of the NIfTI volumes was first transcoded to DICOM using conversion
functions written from scratch (`src/nifti_to_dicom.py`). Each axial slice is cast to `uint16` and written as a
`MONOCHROME2`, 16-bit, single-sample-per-pixel DICOM object, with `Rows`/`Columns` taken from the source array:

```python
nifti2dicom_1file('.../case_00002/imaging.nii.gz', '.../data_dicom')   # one volume
nifti2dicom_mfiles('.../data', '.../dicom_output')                      # a whole cohort
```

The resulting series were reloaded with `pydicom`, stacked into a NumPy volume, and the voxel spacing recovered
from `PixelSpacing` and `SpacingBetweenSlices`. The mid-volume slice was then rendered together with its
reference mask to confirm geometric consistency between image and label:

![Mid-volume slice and corresponding reference mask](docs/images/01_mid_slice_and_mask.png)

This inspection step confirmed the inter-case variability in slice count that drove the 2D formulation.

---

## 4. Dataset indexing

The cohort is indexed by traversing the data root with `os.walk` and partitioning filenames on the
`segmentation` token, producing two aligned tables that are concatenated column-wise into a single manifest
(`final_df`) pairing each image volume with its annotation:

![Image/segmentation manifest built from the data directory](docs/images/02_file_index_dataframe.png)

Volumes are read through a thin `nibabel` wrapper that also applies a 90° rotation about the `(0, 2)` axes so
that slices are presented in radiological axial orientation:

```python
def read_nii(filepath):
    ct_scan = nib.load(filepath)
    array   = ct_scan.get_fdata()
    return np.rot90(np.array(array), k=1, axes=(0, 2))
```

---

## 5. Intensity windowing and pre-processing

Raw CT intensities span roughly −1000 to +3000 HU, a dynamic range in which soft-tissue contrast is
imperceptible. A standard **window/level transform** is therefore applied, clipping the Hounsfield range to
`[l − w/2, l + w/2]` and rescaling to `[0, 1]`:

```python
def windowed(self: Tensor, w, l):
    px = self.clone()
    px_min, px_max = l - w // 2, l + w // 2
    px[px < px_min] = px_min
    px[px > px_max] = px_max
    return (px - px_min) / (px_max - px_min)
```

A catalogue of clinically conventional windows is defined (`liver`, `abdomen_soft`, `spine_soft`, …); a
**custom abdominal window of W = 200 HU / L = 60 HU** was selected empirically as the one giving the clearest
separation between renal parenchyma, tumour, and perinephric fat:

![Axial slice after application of the custom abdominal window](docs/images/03_windowed_slice.png)

Each exported slice is encoded as a multi-channel image: one channel per window (`liver` at W = 150 / L = 30 and
the custom abdominal window) plus a third channel produced by **frequency-histogram equalisation**
(`freqhist_bins` / `hist_scaled`), which redistributes intensities according to the empirical CDF of the slice
and recovers contrast in poorly exposed studies. The composite is written as a JPEG, matching the 3-channel
input expected by an ImageNet-pre-trained encoder.

The figure below shows, for one training slice, the raw image, its windowed counterpart, the reference mask,
and the overlay:

![Raw slice, windowed slice, reference mask, and overlay](docs/images/04_sample_panel.png)

### Training-set generation

Slices are exported to `train_images/` (JPEG) and `train_masks/` (8-bit PNG) with a matched naming convention
(`<case>_slice_<n>.jpg` ↔ `<case>_slice_<n>_mask.png`). Both the case list and the slice list are **decimated**
— every third case and every second slice — to suppress the strong redundancy between adjacent axial slices and
to keep the training set to a manageable size.

Labels follow the KiTS19 convention:

| Value | Class |
| --- | --- |
| 0 | Background |
| 1 | Kidney |
| 2 | Tumour |

---

## 6. Model and training

The segmentation network is a **U-Net with a ResNet-18 encoder pre-trained on ImageNet**, instantiated through
fastai's `unet_learner`. Transfer learning was preferred over training an encoder from scratch: the pre-trained
filters already encode generic low-level structure (edges, corners, textures), so the network converges in few
epochs and the per-epoch cost stays low.

```python
BATCH_SIZE, IMAGE_SIZE = 2, 512
codes = np.array(["background", "kidney", "tumor"])

db = DataBlock(blocks=(ImageBlock(), MaskBlock(codes)),
               get_items=get_image_files,
               get_y=label_func,
               splitter=RandomSplitter(),
               item_tfms=[Resize(IMAGE_SIZE)],
               batch_tfms=[IntToFloatTensor(), Normalize()])

dls   = db.dataloaders(path/'train_images', bs=BATCH_SIZE)
learn = unet_learner(dls, resnet18, loss_func=CrossEntropyLossFlat(axis=1))
learn.fine_tune(5, wd=0.1, cbs=SaveModelCallback())
```

**Configuration**

| Setting | Value | Rationale |
| --- | --- | --- |
| Input resolution | 512 × 512 | Native KiTS19 in-plane resolution; no downsampling. |
| Batch size | 2 | Constrained by GPU memory at full resolution. |
| Encoder | ResNet-18 (ImageNet) | Fast convergence, low per-epoch cost. |
| Loss | `CrossEntropyLossFlat(axis=1)` | Empirically outperformed the fastai default for this task. |
| Weight decay | 0.1 | Regularisation against overfitting on a decimated training set. |
| Schedule | `fine_tune(5)` — 1 frozen + 5 unfrozen epochs | One-cycle policy with discriminative learning rates. |
| Checkpointing | `SaveModelCallback` | Retains the best-validation-loss weights. |

Data are streamed through a fastai `DataLoaders` object rather than held in memory, which bounds peak RAM usage
independently of cohort size.

### Training behaviour

![Training and validation loss per epoch](docs/images/05_training_log.png)

| Stage | Epoch | Train loss | Valid loss | Time |
| --- | --- | --- | --- | --- |
| Frozen encoder | 0 | 86.9158 | 0.18329 | 00:35 |
| Fine-tuning | 0 | 0.008668 | 0.018492 | 00:36 |
| Fine-tuning | 1 | 0.003671 | 0.003567 | 00:36 |
| Fine-tuning | 2 | 0.001420 | 0.000803 | 00:36 |
| Fine-tuning | 3 | 0.000763 | 0.000541 | 00:36 |
| Fine-tuning | 4 | 0.000653 | 0.000500 | 00:36 |

Validation loss decreases monotonically and plateaus around 5 × 10⁻⁴; extending the schedule beyond five epochs
yielded no appreciable further improvement. Wall-clock cost is approximately **36 s per epoch**, consistent with
the expectation that a pre-trained encoder requires little adaptation.

---

## 7. Results

Paired target/prediction overlays on validation slices (`learn.show_results()`):

![Reference and predicted overlays on validation slices](docs/images/06_show_results.png)

Per-slice error analysis via `SegmentationInterpretation.plot_top_losses(k=50)`. Each row reports the input
slice, the reference labelling, and the prediction with its associated loss; residual error concentrates at the
kidney–tumour boundary and on small, low-contrast tumour components:

![Per-slice loss analysis: input, target, and prediction](docs/images/07_top_losses.png)

Inference on a held-out volume. Slices of the test case are windowed with the same transform used at training
time, batched through `learn.get_preds`, and converted to label maps with a channel-wise `argmax`. Below,
the reference labelling of the test volume:

![Reference labelling of a held-out test volume](docs/images/08_test_ground_truth.png)

and the predicted label map compared against the reference for the same slice:

![Predicted label map versus reference](docs/images/09_prediction_vs_reference.png)

Kidney parenchyma is recovered with good boundary fidelity. Tumour delineation is the harder sub-problem: the
tumour class is the rarest and its intensity profile in the arterial phase frequently overlaps that of healthy
parenchyma, so small lesions are the dominant source of residual error.

---

## 8. Known limitations

These are stated explicitly because they bound how the reported numbers should be read.

1. **The loss values are not a segmentation metric.** Background occupies the overwhelming majority of voxels,
   so an unweighted cross-entropy of 5 × 10⁻⁴ is largely a statement about background accuracy. A per-class
   Dice / Jaccard score — the KiTS19 challenge metric — is required for a meaningful assessment and is not
   computed here.
2. **Slice-wise validation split.** `RandomSplitter` partitions individual slices, not patients. Adjacent
   slices from the same case can therefore fall on both sides of the split, which inflates validation
   performance relative to a patient-level split.
3. **No 3D recomposition metric.** Predicted masks are produced slice by slice; volumetric reassembly is
   performed for visualisation only, without inter-slice consistency regularisation.
4. **No class re-weighting or augmentation.** Neither class-balanced loss weighting nor geometric/intensity
   augmentation was applied; both are natural next steps for the tumour class.
5. **Hard-coded paths and notebook artefacts.** The exported scripts contain absolute paths from the
   development machine and several transcription errors carried over from the interactive session (e.g.
   `cmpa=`/`cmap=`, `unit8`/`uint8`, `salf`/`self`, `dirname_imput`/`dirname_input`). They are preserved as-is
   for provenance and require correction before re-execution.

---

## 9. Reproduction

```bash
git clone https://github.com/mattecammel/Kits19-challenge.git
cd Kits19-challenge
pip install fastai torch nibabel pydicom opencv-python scikit-image imageio tqdm ipywidgets pandas matplotlib
```

Download the KiTS19 cohort from the [official repository](https://github.com/neheller/kits19) so that the data
root contains one directory per case:

```
data/
├── case_00000/
│   ├── imaging.nii.gz
│   └── segmentation.nii.gz
└── case_00001/
    └── ...
```

Then update the hard-coded data paths in `src/kits19_segmentation.py` and run it.

---

## 10. References

- Heller, N. *et al.* **The KiTS19 Challenge Data: 300 Kidney Tumor Cases with Clinical Context, CT Semantic
  Segmentations, and Surgical Outcomes.** *arXiv:1904.00445*, 2019.
- Ronneberger, O., Fischer, P., Brox, T. **U-Net: Convolutional Networks for Biomedical Image Segmentation.**
  *MICCAI*, 2015.
- He, K. *et al.* **Deep Residual Learning for Image Recognition.** *CVPR*, 2016.
- Howard, J., Gugger, S. **fastai: A Layered API for Deep Learning.** *Information* 11(2):108, 2020.
