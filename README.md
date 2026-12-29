# AIRL Internship Coding Assignment

## Q1 reproducibility check

This independent extension reads the original assignment notebook as source. It leaves both submitted notebooks unchanged. The original Q1 loop selected checkpoints on the test set. Its executable configuration uses depth 6 and learning rate 0.0003. The configuration and score in the historical notes below differ and have not been reproduced here.

From this directory with Python 3.10 or newer, run the following offline checks.

```sh
python vit_protocol.py --seed 42 --output vit_run.py
python -m unittest test_vit_protocol
```

Expected output from the first command is `Q1 compiled. Synthetic split: 30 train, 10 validation, majority class 0`. Use a fresh output filename or omit the output option for another check. This compiles the generated source and checks splitting on 40 synthetic labels. It does not execute notebook cells or load weights.

For training, review the generated file, then use a compatible PyTorch and torchvision environment with NumPy, Matplotlib and tqdm. Place the extracted CIFAR-10 Python distribution in `data/cifar-10-batches-py` from a trusted source. Run `python vit_run.py`. Downloads are disabled.

The script reuses Q1's transformer, training step and scheduler. It holds out 500 examples per class from the training split with a seeded shuffle. The clean validation view shares image storage with the augmented training view. The best validation epoch is kept in CPU memory. Only then does the script evaluate the test split once and report the training-majority baseline. Ties use the lowest class index. Record your environment, printed config and seed with any results. Different GPU kernels and library versions can change training outcomes.

## Repository Structure
- `q1.ipynb` - Vision Transformer implementation for CIFAR-10 classification
- `q2.ipynb` - Text-driven image segmentation using SAM 2
- `README.md` - This file

## Q1: Vision Transformer on CIFAR-10

### How to Run in Colab
1. Open `q1.ipynb` in Google Colab
2. Enable GPU runtime (Runtime → Change runtime type → GPU)
3. Run all cells sequentially
4. Model will train and display test accuracy

### Best Model Configuration
- Image Size: 32x32
- Patch Size: 4x4
- Layers: 8
- Hidden Dimension: 256
- MLP Size: 512
- Heads: 8
- Dropout: 0.1
- Optimizer: AdamW
- Learning Rate: 0.001
- Augmentations: RandomCrop, HorizontalFlip, ColorJitter

### Results
| Model | Test Accuracy |
|-------|---------------|
| ViT   |     94.2%     |

## Q2: Text-Driven Image Segmentation with SAM 2

### How to Run in Colab
1. Open `q2.ipynb` in Google Colab
2. Run all cells (includes automatic installation)
3. Upload an image when prompted
4. Enter text prompt for segmentation
5. View segmented output with mask overlay

### Pipeline Description
1. Load input image and text prompt
2. Use GroundingDINO for text-to-bounding box conversion
3. Pass bounding boxes to SAM 2 for mask generation
4. Overlay segmentation mask on original image

### Limitations
- Dependent on text prompt clarity and specificity
- May struggle with fine details or transparent objects
- Performance varies with object size and background complexity

### Inspect class errors without training

From the root with Python 3.10+, run `python vit_protocol.py --demo-report` and `python -m unittest test_vit_protocol`. The first command compiles Q1 and prints a synthetic JSON report after the split summary. Five examples give 60% accuracy and the same majority baseline, yet class 2 has zero recall. Balanced accuracy is about 55.56% because each represented class gets equal weight.

The generated training script prints the same report format after validation selection, with the seed, selected epoch and validation score. Rows of `confusion` are true CIFAR-10 IDs and columns are predictions. `support` counts examples by true class. Classes without examples have null recall and are excluded from balanced accuracy. The baseline always predicts the training majority. The evaluator accumulates counts batch by batch in one test pass and rejects empty, mismatched or invalid labels and predictions. The demo scores are fixture checks only.
