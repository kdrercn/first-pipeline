import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy.stats import chi2_contingency
import logging
from datetime import datetime
import time

import os
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/cleaned", exist_ok=True)

pd.set_option('display.max_columns', None)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler()
    ]
)

#graph
palette = {"yes":"green", "no":"red"}

def load_data(path):
    logging.info("Data loading started.")
    try:
        df = pd.read_csv(path, sep=";")
        logging.info("Data loaded successfully.")
        return df
    except FileNotFoundError:
        logging.error("File not found! Please check the path.")
        raise 

def clean_data(df):
    logging.info("Data cleaning started.")
    missing = df.isnull().sum()
    logging.info(f"Missing values per column:\n{missing}")

    df = df.fillna({
        "job": "unknown",
        "education": "unknown",
        "contact": "unknown"
    })
    df = df[df["age"] < 100]
    df.drop_duplicates(inplace=True)

    logging.info("Data cleaning completed.")
    return df

def analyze_education(df):
    # EDUCATION vs Y
    logging.info("Starting education analysis...")

    plt.figure(figsize=(12,6))
    sns.countplot(x="education", hue="y", data=df, palette=palette)
    plt.title("Education vs Y")
    plt.xticks(rotation=45)
    plt.savefig("outputs/figures/educationvsy.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Chi2 - Education
    contingency_edu = pd.crosstab(df["education"], df["y"])
    chi2, edu_p, dof, expected = chi2_contingency(contingency_edu)
    logging.info(f"Education vs Y p-value: {edu_p:.3e}")
    logging.info("Education analysis completed.")
    return edu_p


def analyze_job(df):
    # JOB vs Y
    logging.info("Starting job analysis...")

    plt.figure(figsize=(12,6))
    sns.countplot(x="job", hue="y", data=df, palette=palette)
    plt.title("Job vs Y")
    plt.xticks(rotation=45)
    plt.savefig("outputs/figures/jobvsy.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Chi2 - Job
    contingency_job = pd.crosstab(df["job"], df["y"])
    chi2, job_p, dof, expected = chi2_contingency(contingency_job)
    logging.info(f"Job vs Y p-value: {job_p:.3e}")
    logging.info("Job analysis completed.")
    return job_p

def save_data(df):
    timestamp = datetime.now().strftime("%d%m%Y_%H%M")
    filename = f"outputs/cleaned/cleaned_data_{timestamp}.csv"
    df.to_csv(filename, index=False)
    logging.info("Cleaned data saved successfully.")

def create_report(df, duration, edu_p, job_p):
    timestamp = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    report_content = f"""
        Data Pipeline Summary Report
        ------------------------------------
        Run Time: {timestamp}
        Rows after cleaning: {len(df):,}
        Education vs Y p-value: {edu_p:.3e}
        Job vs Y p-value: {job_p:.3e}
        Total Duration: {duration:.2f} seconds
        """
    with open("outputs/report.txt", "w", encoding="utf-8") as f:
        f.write(report_content)
    logging.info("Summary report created successfully.")


def main():
    start = time.time()
    df = load_data("bank-full.csv")
    df = clean_data(df)
    edu_p = analyze_education(df)
    job_p = analyze_job(df)
    save_data(df)
    end = time.time()
    duration = end - start
    create_report(df, duration, edu_p, job_p)
    logging.info(f"Pipeline completed successfully in {end - start:.2f} seconds.")
    

if __name__ == "__main__":
    main()







