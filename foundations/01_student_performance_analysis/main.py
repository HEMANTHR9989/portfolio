import io
import zipfile
import urllib.request
import pandas as pd
import matplotlib.pyplot as plt

# Download UCI's archive, which contains a nested ZIP with both course tables.
data_url = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
with urllib.request.urlopen(data_url, timeout=30) as response:
    outer_archive_bytes = response.read()
with zipfile.ZipFile(io.BytesIO(outer_archive_bytes)) as outer_archive:
    student_archive_bytes = outer_archive.read("student.zip")
with zipfile.ZipFile(io.BytesIO(student_archive_bytes)) as student_archive:
    mathematics_csv = student_archive.read("student-mat.csv")
df = pd.read_csv(io.BytesIO(mathematics_csv), sep=";")

# Inspect rows, types, and missing values before drawing conclusions.
print(df.head())
print(df.info())
print(df.isna().sum())

# Compare final grades across school and study-time groups.
print(df.groupby("school")["G3"].agg(["mean", "median", "count"]))
print(df.groupby("studytime")["G3"].mean())

# Show how earlier period grades relate to the final grade.
print(df[["G1", "G2", "G3"]].corr())
df.boxplot(column="G3", by="studytime")
plt.title("Final grade by weekly study time")
plt.suptitle("")
plt.xlabel("Study-time category")
plt.ylabel("Final grade")
plt.tight_layout()
plt.show()
