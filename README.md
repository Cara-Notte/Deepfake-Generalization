# Face deepfake detection

[![tests](https://github.com/Cara-Notte/deepfake-generalization/actions/workflows/tests.yml/badge.svg)](https://github.com/Cara-Notte/deepfake-generalization/actions/workflows/tests.yml)

This project evaluates how well face deepfake detectors generalize to unseen manipulation methods. EfficientNet-B0 and Swin-Tiny achieved approximately 0.99 AUROC on internal test data, but missed around 70% of fake images in the DF40-based external evaluation. The project includes an interactive Streamlit demo with Grad-CAM visualizations and robustness checks.

![Detector scores on familiar images and on DF40](docs/findings.png)

## Results

AUROC measures how well a detector ranks fakes above real photos: 1.0 is perfect and 0.5 is chance. The internal test has 37,835 held-out images from the training sources. DF40 has 6,424 images, with fakes made by other methods.

| Model | Internal AUROC | Internal fakes caught | DF40 AUROC | DF40 fakes caught |
|---|---:|---:|---:|---:|
| EfficientNet-B0 | 0.990 | 96% | 0.641 | 31% |
| Swin-Tiny | 0.993 | 97% | 0.585 | 30% |

- **High scores did not transfer.** Both models caught almost all fakes from familiar sources and missed about 7 in 10 from DF40.
- **DF40 is not one uniform test.** AUROC was about 0.79 on its validation part for both models, but 0.48 (EfficientNet-B0) and 0.38 (Swin-Tiny) on its test part.
- **Noise changed the scores in opposite directions.** At noise strength 0.05, internal AUROC fell to 0.50 for EfficientNet-B0 and 0.59 for Swin-Tiny, while DF40 AUROC rose to 0.82 and 0.74. EfficientNet-B0 still caught only 13% of DF40 fakes at the default threshold. The cause was not established.

[results](results) holds the saved numbers, and [kaggle](kaggle) has the notebooks that produced them.

## Run the demo

```bash
git clone https://github.com/Cara-Notte/deepfake-generalization.git
cd deepfake-generalization
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

The app downloads the trained models (about 126 MB) from this repository's [v1.0 release](https://github.com/Cara-Notte/deepfake-generalization/releases/tag/v1.0) the first time it runs. To use your own, put `efficientnet_best.pt` and `swin_best.pt` in `checkpoints/` first.

For each photo, the demo shows:

- a score from each model, and whether they agree
- a Grad-CAM heatmap of what pushed the score towards fake
- the same photo after compression, downscaling, blur and noise, with any changed answers circled

![Demo interface](docs/demo.jpg)

*The portrait is AI-generated, from [Faker's CC0 collection](https://github.com/faker-js/assets-person-portrait). Swin-Tiny flags it and EfficientNet-B0 does not. This is a favourable example: of 12 portraits tried from that collection, EfficientNet-B0 flagged none and Swin-Tiny flagged one.*

## Train and evaluate

To repeat the reported runs, use [kaggle/retrain.ipynb](kaggle/retrain.ipynb) and then [kaggle/test_df40.ipynb](kaggle/test_df40.ipynb).

To use your own images, create `data/index.csv` with one row per image. Paths are relative to the CSV.

| Column | Meaning |
|---|---|
| `path` | image file |
| `label` | 0 for real, 1 for fake |
| `source` | dataset or generator name |
| `identity` | person or video, so one identity never crosses splits |
| `split` | `train`, `val` or `test` |

```bash
# Train a baseline
python -m deepfake_audit.train --model efficientnet --seed 42

# Copy it to where the demo looks
cp outputs/seed42/efficientnet_best.pt checkpoints/

# Test on another dataset, with the noise grid
python -m deepfake_audit.evaluate --model efficientnet \
  --checkpoint checkpoints/efficientnet_best.pt \
  --manifest data/df40.csv --split external --noise
```

| Command | Purpose |
|---|---|
| `deepfake_audit.finetune` | training interventions, and continued training with extra data |
| `deepfake_audit.leakage` | exact and near-duplicate images shared by two datasets |
| `deepfake_audit.stacking` | combining model scores with a random forest |
| `deepfake_audit.predictor` | scoring one photo from the command line |

The fine-tuning, duplicate and stacking tools are included, but no results are reported for them yet. Run any command with `--help` for options. Training settings are in [configs/experiment.json](configs/experiment.json).

## Data

Images are not included. Get them from the original sources and follow their terms:

- 140K Real and Fake Faces (StyleGAN), 140,000 images
- [DeepFake Detection Challenge](https://ai.meta.com/datasets/dfdc/), 50,000 frames
- [DeepFakeFace](https://github.com/OpenRL-Lab/DeepFakeFace), 120,000 images
- [DF40-based test images](https://huggingface.co/datasets/pujanpaudel/deepfake_face_classification), 6,424 images from its validation and test parts. The fakes come from [DF40](https://github.com/YZY-stack/DF40). The source of the real photos is not stated.

## Limits

- Each model was trained once, with seed 42. Another seed could give noticeably different DF40 scores.
- DFDC images are grouped by video, but a fake video and the original it was made from may still fall in different splits.
- DF40 images were not checked for overlap with the training data.
- Do not use this to decide whether a real person's photo is genuine. It misses many fakes, and false alarms can lead to false accusations.

## Author

Cara Notte

Built the deep learning evaluation pipeline, including model training,
cross-dataset testing, robustness analysis, Grad-CAM visualization,
and interactive Streamlit deployment.
