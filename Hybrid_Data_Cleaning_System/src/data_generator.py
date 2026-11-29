import os
import random
import numpy as np
import pandas as pd

def generate_benchmark_dataset(n_rows: int = 30000, seed: int = 42, output_dir: str = "data/input"):
    """Generates paired clean (ground truth) and corrupted datasets at scale (e.g., 30,000 rows)."""
    np.random.seed(seed)
    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    countries = ["India", "France", "USA", "Germany", "Japan"]
    cities = ["Delhi", "Paris", "New York", "Berlin", "Tokyo"]
    reps = (n_rows // len(countries)) + 1

    clean_df = pd.DataFrame({
        "ID": np.arange(1, n_rows + 1),
        "Name": [f"User_{i}" for i in range(1, n_rows + 1)],
        "Age": np.random.randint(22, 60, size=n_rows),
        "Department": np.random.choice(["Engineering", "HR", "Sales", "Marketing"], size=n_rows),
        "Country": (countries * reps)[:n_rows],
        "City": (cities * reps)[:n_rows],
        "Salary": np.random.randint(50000, 120000, size=n_rows),
    })

    corrupted_df = clean_df.copy()

    # 1. Missing values in Age (5%)
    m_age = np.random.rand(n_rows) < 0.05
    corrupted_df.loc[m_age, "Age"] = np.nan

    # 2. Numerical outliers in Salary (5%)
    m_sal = np.random.rand(n_rows) < 0.05
    corrupted_df.loc[m_sal, "Salary"] = corrupted_df.loc[m_sal, "Salary"] * 5.0

    # 3. Formatting errors in Department (10%)
    m_dept = np.random.rand(n_rows) < 0.10
    corrupted_df.loc[m_dept, "Department"] = corrupted_df.loc[m_dept, "Department"].apply(
        lambda v: (str(v).lower() + "_!?") if random.random() < 0.5 else (" " + str(v).lower())
    )

    # 4. Semantic swaps between Country and City (8%)
    m_swap = np.random.rand(n_rows) < 0.08
    tmp = corrupted_df.loc[m_swap, "Country"].copy()
    corrupted_df.loc[m_swap, "Country"] = corrupted_df.loc[m_swap, "City"]
    corrupted_df.loc[m_swap, "City"] = tmp

    clean_path = os.path.join(output_dir, f"dataset_clean_{n_rows}.csv")
    corr_path = os.path.join(output_dir, f"dataset_corrupted_{n_rows}.csv")
    clean_df.to_csv(clean_path, index=False)
    corrupted_df.to_csv(corr_path, index=False)
    return clean_path, corr_path

if __name__ == "__main__":
    c, d = generate_benchmark_dataset(30000)
    print(f"Generated 30,000-row benchmark: {c} and {d}")
