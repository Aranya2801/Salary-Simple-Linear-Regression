from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_original():
    """The original 25-row dataset (Excel file from the first version of the repo).

    Currency isn't stated in the file; the magnitudes look like annual INR.
    """
    df = pd.read_excel(DATA_DIR / "salary_original_25.xlsx")
    df.columns = ["years_experience", "salary"]
    return df


def load_extended():
    """500-row synthetic dataset with extra columns (industry, education, ...).

    Column names are converted to snake_case.
    """
    df = pd.read_csv(DATA_DIR / "salary_dataset.csv")
    df = df.rename(
        columns={
            "YearsExperience": "years_experience",
            "Salary": "salary",
            "Industry": "industry",
            "Education": "education",
            "Location": "location",
            "JobTitle": "job_title",
            "Gender": "gender",
            "Age": "age",
            "SkillScore": "skill_score",
            "PerformanceRating": "performance_rating",
        }
    )
    return df
