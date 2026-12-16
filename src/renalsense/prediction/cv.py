"""Leakage-safe 5-fold cross-validation (notebooks 11, 12, 13)."""

# TO BUILD:
#   - run_cv(target, kind)  - in-fold median fill, in-fold top-5 trend selection, held-out predictions
#   - stable_features()  - keep features chosen in at least 3 of 5 folds
#   - keep the fold models so patient explanations use the model that made the prediction
