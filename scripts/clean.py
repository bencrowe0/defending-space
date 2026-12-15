"""Apply every cleaning rule in src/ac2/cleaning.py to all 20 matches.

Run from the project folder:  python scripts/clean.py
Writes data/clean/*.parquet (gitignored), qc/cleaning_log.csv and qc/cleaning_rules.md.
Then re-diagnose:  python scripts/diagnose_clean.py
"""
from ac2 import cleaning

if __name__ == "__main__":
    log = cleaning.run()
    summary = (log.assign(dataset=log.dataset.str.split("/").str[0])
               .groupby(["step", "name", "dataset", "treatment"], sort=True)[["rows_in", "rows_affected"]].sum())
    print(summary.to_string())
