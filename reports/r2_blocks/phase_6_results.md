Training profile: R2-blocks-user-requested-2026-12-24; 3 CV folds; 10 search candidates per model.

# Phase 6 training results

Validation metrics are computed on validation rows only. No test features are read here.

| Feature set | Model | CV accuracy (mean ± SD) | Validation accuracy | Validation ROC-AUC | Validation Brier |
| --- | --- | ---: | ---: | ---: | ---: |
| frequency | svm | 0.9669 ± 0.0028 | 0.9747 | 0.9975 | 0.0212 |
| frequency | rf | 0.8997 ± 0.0092 | 0.9133 | 0.9732 | 0.0919 |
| frequency | xgb | 0.9614 ± 0.0024 | 0.9680 | 0.9965 | 0.0255 |
| pixel | svm | 0.6417 ± 0.0100 | 0.6547 | 0.7279 | 0.2114 |
| pixel | rf | 0.6791 ± 0.0079 | 0.6867 | 0.7539 | 0.2078 |
| pixel | xgb | 0.6883 ± 0.0053 | 0.6933 | 0.7708 | 0.1962 |

## Validation images after saving them again

Each cell shows AI images found / real photos kept. The copies were saved once more as a JPEG:
like one of the real training photos, or at the lower quality websites use. Same file history
is the accuracy on AI images saved like a photo and photos as they are. These checks did not
choose a model or a setting.

| Feature set | Model | As they are | Saved like a photo | Saved like a website | Same file history |
| --- | --- | ---: | ---: | ---: | ---: |
| frequency | svm | 0.9893 / 0.9600 | 0.9600 / 0.9600 | 0.8880 / 0.9467 | 0.9600 |
| frequency | rf | 0.9440 / 0.8827 | 0.9040 / 0.8613 | 0.8507 / 0.8427 | 0.8933 |
| frequency | xgb | 0.9920 / 0.9440 | 0.9627 / 0.9360 | 0.8560 / 0.9253 | 0.9533 |
| pixel | svm | 0.7333 / 0.5760 | 0.7280 / 0.5733 | 0.7227 / 0.5787 | 0.6520 |
| pixel | rf | 0.6800 / 0.6933 | 0.6720 / 0.6933 | 0.6693 / 0.6933 | 0.6827 |
| pixel | xgb | 0.6933 / 0.6933 | 0.6853 / 0.7067 | 0.6773 / 0.7040 | 0.6893 |

Feature importance plots are descriptive and do not affect model selection.
