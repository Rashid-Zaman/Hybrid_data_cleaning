import pandas as pd

def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).replace("nan", "")

inp = pd.read_csv("data/input/dataset_corrupted_30000.csv", dtype=str).apply(norm)
truth = pd.read_csv("data/input/dataset_clean_30000.csv", dtype=str).apply(norm)
out = pd.read_csv("data/cleaned_30000.csv", dtype=str).apply(norm)

fn_mask = (inp != truth) & (out != truth)

print("=== Real Missed Errors (FN) by Column ===")
print(fn_mask.sum().sort_values(ascending=False))

for col in ["City", "Country", "Salary", "Age"]:
    idxs = fn_mask.index[fn_mask[col]].tolist()[:5]
    print(f"\n--- {col} (showing {len(idxs)} of {fn_mask[col].sum()}) ---")
    for r in idxs:
        print(f"Row {r}: input={inp.at[r, col]!r} -> out={out.at[r, col]!r} | truth={truth.at[r, col]!r}")