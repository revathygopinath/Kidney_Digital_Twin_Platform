"""THE reusable prediction function: engine features in, predictions + score + explanation out."""

# TO BUILD:
#   - predict_patient(feature_row)  - for NEW patients, uses the final model
#   - range checks and missing-value handling using stored training medians
