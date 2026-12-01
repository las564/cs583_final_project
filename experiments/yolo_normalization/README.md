# YOLO CNN-LSTM Experiments — CS 583

## 1. Objective

Reproduce the original YOLO-based CNN-LSTM pipeline and investigate
whether pose normalization improves squat form classification.

## 2. Dataset

- Exercise: Squat
- Viewpoint: Side
- Clean dataset: 40 videos, 20 participants
- Split: Train 24 / Validation 8 / Test 8
- Participant-wise separation
- Excluded subjects: 005, 006, 015, 023, 026
- Four duplicate video pairs identified in the original dataset

## 3. Experimental Pipeline

RGB Video
    -> YOLO11n Pose (17 keypoints)
    -> EMA Smoothing (alpha=0.4)
    -> Pose Normalization
    -> Uniform Sampling (64 frames)
    -> CNN-LSTM
    -> Good/Bad Prediction

## 4. Experiments

| Experiment | Preprocessing | Val Acc | Val F1 (Good) |
|---|---|---:|---:|
| E1 | Original YOLO | 50.0% | 0.600 |
| E2 | Frame-level hip/torso normalization | 50.0% | 0.000 |
| E3 | Stable video-level normalization | 87.5% | 0.889 |

All experiments used:
- 30 epochs
- Batch size 16
- Seed 42
- Sequence length 64
- Checkpoint selection by lowest validation loss

## 5. Stable Normalization

E3 introduced:
1. Video-level median shoulder-to-hip scale.
2. Hip-center interpolation for short internal gaps (up to 5 frames).
3. Confidence threshold of 0.5.
4. Zero-filled coordinates for missing joints.

Additional joint loss decreased from 1.20% (E2) to 0.00% (E3).

The saved preprocessing function reproduced all 40 E3 pose files
exactly, with maximum numerical difference of 0.0.

## 6. Final Held-Out Test

The selected E3 model achieved:

- Accuracy: 62.5% (5/8)
- Precision (Good): 0.600
- Recall (Good): 0.750
- F1 (Good): 0.667
- Confusion matrix (Bad, Good): [[2, 2], [1, 3]]

The model was selected using validation data before test evaluation.
No additional model tuning was performed after the test.

## 7. Failure Analysis

Three test videos were misclassified:
- Subject 011 Bad -> Good
- Subject 017 Good -> Bad
- Subject 021 Bad -> Good

Selected-leg detection rates exceeded 97% in all three cases,
suggesting that classification errors were not explained by
low detection coverage alone.

Subject 011 was further examined using knee, hip, and trunk angles.

## 8. Files

- `experiment_manifest.csv`: Experiment settings and artifact references
- `src/yolo_stable_normalization.py`: E3 preprocessing implementation

The pose datasets, checkpoints, and evaluation outputs are stored
separately under `CS583_Project` in Google Drive.

## 9. Limitations

- Small dataset and evaluation sets
- Potential overfitting (E3 train accuracy: 100%)
- Validation set reused across preprocessing experiments
- Median torso scaling and interpolation were changed together
- YOLO and MediaPipe use different keypoint representations
- Pose detection quality does not guarantee correct form classification

## 10. Main Finding

Stable video-level pose normalization improved validation performance,
but held-out test accuracy remained limited, highlighting the challenge
of generalization to unseen participants.


## 11. Reproduction Instructions

Run these commands from the root of Lev's original
`cs583_final_project` repository.

### Step 1. Extract YOLO poses

```bash
python -m pose_pipeline \
  --index experiments/yolo_normalization/data/yolo_clean_video_index.csv \
  --dataset-root data/raw \
  --backend yolo \
  --model yolo11n-pose.pt \
  --smoothing-alpha 0.4 \
  --output-dir data/processed/poses/yolo_clean
```

Use the cleaned 40-video index with the original
participant-wise train/validation/test split.

### Step 2. Apply stable normalization

```bash
python experiments/yolo_normalization/src/generate_stable_poses.py \
  --input data/processed/poses/yolo_clean \
  --output data/processed/poses/yolo_stable
```

### Step 3. Train CNN-LSTM

```bash
python -m models.train \
  --index data/processed/poses/yolo_stable/pose_index.csv \
  --pose-root data/processed/poses/yolo_stable \
  --model cnn_lstm \
  --output data/processed/models/yolo_stable.pt \
  --sequence-length 64 \
  --epochs 30 \
  --batch-size 16 \
  --seed 42
```

### Step 4. Evaluate Validation

```bash
python -m models.evaluate \
  --index data/processed/poses/yolo_stable/pose_index.csv \
  --pose-root data/processed/poses/yolo_stable \
  --checkpoint data/processed/models/yolo_stable.pt \
  --split validation
```

### Note

The commands require access to the original video
dataset and the cleaned participant split.

The provided package includes scripts, results,
and figures, but not the raw video dataset or
trained model checkpoints.
