# Preprocessing choices: choice, reason, source

Fill the **Source** column with papers/books you have actually opened and verified.

| Step | Choice in code | Reason | Source (TODO) |
|---|---|---|---|
| Leakage | Drop G1, G2 (`config.DROP_COLS`) | Spearman rho with G3 is ~0.88/0.94 (see `src/eda.py`); the task becomes trivial | |
| Missing values | Median / most-frequent imputer in Pipeline | None exist, but pipeline stays robust | |
| Binary categoricals | `OneHotEncoder(drop="if_binary")` | One 0/1 column per binary variable | |
| Nominal categoricals | One-hot (Mjob, Fjob, reason, guardian) | No artificial order | |
| Ordinal (Medu, studytime, ...) | Kept numeric | Common Likert treatment | |
| Scaling | StandardScaler for Ridge/SVR, none for RF | Distance/penalty-based models are scale sensitive | |
| absences skew | Optional `--log-absences` (log1p on that column only) | Reduces outlier influence | |
| G3 = 0 | Kept in main run; removed in sensitivity setup C | Zero-inflated target; report both | |
| Validation | 80/20 hold-out + 5x3 repeated CV + GridSearchCV on train | Small data -> single split is noisy | |
