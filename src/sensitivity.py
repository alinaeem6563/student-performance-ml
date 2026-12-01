"""Optional sensitivity experiments (guide section 8.5).
A: main (no G1/G2)   B: WITH G1/G2 (leakage demo)   C: drop G3==0   D: maths file
Run: python -m src.sensitivity"""
import pandas as pd
from src.config import TAB_DIR
from src.run_experiments import run

SETUPS = {
    "A_main":            dict(subject="por"),
    "B_with_G1_G2":      dict(subject="por", drop_cols=[]),
    "C_no_zero_grades":  dict(subject="por", drop_zeros=True),
    "D_maths_file":      dict(subject="mat"),
}

if __name__ == "__main__":
    frames = []
    for name, kw in SETUPS.items():
        res = run(tag=name, make_figures=False, **kw)
        frames.append(res.assign(Setup=name).drop(columns="Best params"))
    out = pd.concat(frames)[["Setup", "Model", "CV MAE", "CV MAE sd", "CV RMSE",
                             "CV R2", "Test MAE", "Test RMSE", "Test R2"]]
    out.to_csv(TAB_DIR / "sensitivity_summary.csv", index=False)
    print("\n", out.to_string(index=False))
