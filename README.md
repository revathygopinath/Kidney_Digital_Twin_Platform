# RenalSense AI - Kidney Digital Twin Pilot

**Synthetic data only. Technical feasibility prototype. Not clinically validated.**

One application with three connected layers:

```
Layer 1  engine/       (Shrey)    4 visits  -->  feature table
Layer 2  prediction/   (Revathy)  features  -->  6- and 12-month eGFR, deterioration score, explanation
Layer 3  economic/     (Saroj)    output file  -->  hypothetical resource-use and economic scenarios
                                         |
                                  app/  (Streamlit) shows all of it
```

## Folder guide (simple version)

| Folder | What lives there |
|---|---|
| `data/raw/` | The original synthetic Excel workbook. Never edited. |
| `data/processed/` | Files the code creates (feature table, held-out predictions). |
| `data/outputs/` | The standard output file handed to Layer 3. |
| `models/` | Saved trained models. |
| `src/renalsense/` | All the real code, split by layer. |
| `app/` | The Streamlit app (one page per step). |
| `scripts/` | Commands to run the pipeline and train the models. |
| `tests/` | Checks that the new code gives the same numbers as the notebooks. |
| `legacy/notebooks/` | The original notebooks 04 to 18, kept for reference. |
| `docs/` | Handover note and other documents. |

## Build order

1. `engine/`   - rebuild Shrey's feature engine; it must match the old feature table for all 75 patients.
2. `prediction/` - move the notebook 11-18 logic into functions; it must match the old held-out results.
3. `economic/` - connect Saroj's module to the output file.
4. `app/`      - Streamlit pages on top of the three layers.

## Fixed project rules (see src/renalsense/config.py)

- Index date = each patient's Visit 4. Only visits 1 to 4 are used as input.
- Deterioration flag (reconstructed rule): Visit 4 eGFR minus 12-month eGFR is 5 or more.
- Feature selection happens inside each training fold only.
- Held-out predictions are used for every performance number and for the 75 existing patients.
  The final model is used only for new patients.
- Never use as inputs: future eGFR values, the flag, Synthetic_Pattern, Projected_State_12m, Synthetic_Risk_Band.
