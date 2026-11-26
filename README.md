# Material Defect Classification

A PyTorch-based image-classification project for the NPPE-1 2026 T3 Deep Learning & Generative AI competition. The notebook trains a custom convolutional neural network to classify images into **20 classes**.

## Model Architecture

The project uses a custom **Residual Multi-Scale Attention CNN (DefectCNN)** built from scratch.

Key components:
- **Residual blocks** to support deeper feature extraction.
- **Four feature stages** with channel depths of 32, 64, 128, and 256.
- **Multi-scale feature fusion** to combine features from different network stages.
- **CBAM (Convolutional Block Attention Module)** to apply channel and spatial attention.
- **Adaptive average pooling** and a fully connected classifier for 20-class prediction.

The model receives RGB images resized to `224 × 224` and produces 20 class logits.

## Validation Results

The notebook uses a stratified 80/20 train-validation split with `random_state=42`. The best checkpoint was selected using validation macro F1-score.

| Metric | Best validation result |
|---|---:|
| Macro F1-score | **44.42%** |
| Accuracy | **45.66%** |
| Cross-entropy loss | 1.9912 |
| Best epoch | 74 / 80 |

The best validation macro F1-score was approximately `0.4442`, achieved at epoch 74. The checkpoint was restored before generating predictions for the competition test set.

**Important:** The competition test set does not contain labels in the notebook, so test accuracy and test F1-score cannot be calculated from this run. The notebook generated predictions for **3,325 test images** and saved them as `submission.csv`. No public leaderboard score is reported here because it is not present in the notebook outputs.

## Workflow

1. Load the competition CSV files and image directories.
2. Create a custom PyTorch `Dataset` for loading RGB images and labels.
3. Resize images to `224 × 224`.
4. Apply training augmentation:
   - Random horizontal flip
   - Random vertical flip
   - Random rotation up to 15 degrees
5. Create a stratified 80/20 training and validation split.
6. Train the custom residual multi-scale attention CNN.
7. Monitor training and validation loss, accuracy, and macro F1-score.
8. Save the best checkpoint based on validation macro F1-score.
9. Restore the best checkpoint and generate test predictions.
10. Validate the submission format and export `submission.csv`.

## Training Configuration

| Setting | Value |
|---|---|
| Framework | PyTorch |
| Input size | 224 × 224 |
| Number of classes | 20 |
| Training batch size | 16 |
| Validation/test batch size | 32 |
| Maximum epochs | 80 |
| Optimizer | AdamW |
| Initial learning rate | 0.0003 |
| Weight decay | 0.0005 |
| Loss function | CrossEntropyLoss with 0.1 label smoothing |
| Learning-rate scheduler | ReduceLROnPlateau |
| Best-checkpoint criterion | Validation macro F1-score |
| Early-stopping patience | 12 epochs |

## Tech Stack

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- scikit-learn
- Pillow
- Matplotlib
- tqdm

## Repository Structure

```text
material-defect-classification/
├── material_defect_classification.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Running the Notebook

The notebook was developed in Kaggle and expects the competition data to be available in the Kaggle input directory:

```text
/kaggle/input/competitions/nppe-1-26-t-3-dl-gen-ai/
├── train.csv
├── test.csv
├── train/
└── test/
```

To run it in Kaggle:

1. Open the notebook in Kaggle.
2. Attach the `nppe-1-26-t-3-dl-gen-ai` competition dataset.
3. Run the cells in order.
4. The notebook saves the best checkpoint as `best_model.pth` and the generated predictions as `submission.csv` in `/kaggle/working/`.

For execution outside Kaggle, update `base_dir` in the notebook to point to your local dataset directory.

## Notes

- The dataset and competition files are not included in this repository.
- The reported metrics are from the notebook's held-out validation split, not the unlabeled competition test set.
- Training time and results may vary with hardware and runtime environment.
