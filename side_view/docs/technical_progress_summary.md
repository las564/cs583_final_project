# CS 583 – Technical Progress Summary

**Project:** Pose-Based Exercise Form Assessment from Video  
**Dataset:** Squat, Side View  
**Status:** Feature extraction and initial Random Forest baseline completed

## 1. Dataset and Preprocessing

- 50 videos from 25 participants (25 Good, 25 Bad).
- Participant-level split: 15 train / 5 validation / 5 test participants.
- MediaPipe Pose Landmarker Full used for pose extraction.
- Extracted 33 body landmarks per frame.
- Mean pose detection rate: approximately 95%.
- Six videos flagged for additional pose-quality review, but none excluded.

For joint-angle features, we selected the more visible leg per video, applied a visibility threshold of 0.5, flagged temporal outliers, interpolated short gaps, and applied median smoothing.

## 2. Feature Extraction

Two feature sets were evaluated:

- **Baseline 1:** Nine knee-angle features, including angle statistics, range of motion, and angular velocity.
- **Baseline 2:** Seventeen features combining knee, hip, and trunk measurements.

Each video was represented by a single feature vector.

## 3. Random Forest Results

Both baselines used 100 trees, maximum depth of 3, and minimum leaf size of 2.

| Metric | Knee Only | Knee + Hip + Trunk |
|---|---:|---:|
| Validation Accuracy | 60% | 60% |
| Precision | 0.60 | 0.60 |
| Recall | 0.60 | 0.60 |
| F1 | 0.60 | 0.60 |

Both models correctly classified 6 of 10 validation videos, although their predictions differed for two videos.

The additional hip and trunk features did not improve aggregate validation performance in this experiment.

## 4. Observations and Limitations

- Pose extraction quality varied across videos and sometimes produced inaccurate joint positions despite high visibility scores.
- Temporal smoothing reduced abrupt angle fluctuations but did not guarantee accurate pose recovery.
- The knee-only model showed a substantial training–validation performance gap.
- The validation set contains only 10 videos, limiting the reliability of performance estimates.
- The test set has not been evaluated.

## 5. Next Steps

- Compare the Random Forest baselines against the CNN/LSTM sequence model.
- Align participant splits and video-level evaluation across both pipelines.
- Investigate pose-extraction failures separately from classification errors.
- Prepare the final video-to-pose-to-prediction demonstration and evaluation results.

**Available outputs:** Full-pose CSV files, participant split, feature datasets, model files, validation predictions, and processing code.
