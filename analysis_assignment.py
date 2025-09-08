# ==========================================
# Assignment: Analyzing Data with Pandas & Matplotlib
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -----------------------------
# Task 1: Load and Explore the Dataset
# -----------------------------

try:
    # Load Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to Pandas DataFrame
    df['species'] = df['target'].map(dict(enumerate(iris.target_names)))  # Add species column
    
    print(" Dataset loaded successfully!\n")
    print(" First 5 rows of the dataset:")
    print(df.head(), "\n")
    
    print(" Data types and missing values:")
    print(df.info(), "\n")
    
    # Check for missing values
    print(" Missing values:")
    print(df.isnull().sum(), "\n")

except FileNotFoundError:
    print(" Error: Dataset not found.")
except Exception as e:
    print(f" Error: {e}")


# -----------------------------
# Task 2: Basic Data Analysis
# -----------------------------

print(" Basic Statistics:")
print(df.describe(), "\n")

# Group by species and calculate mean of numerical columns
grouped = df.groupby('species').mean()
print(" Mean values grouped by species:")
print(grouped, "\n")

# Observation
print(" Observation: Each species has distinct average measurements, useful for classification.\n")


# -----------------------------
# Task 3: Data Visualization
# -----------------------------

# 1. Line Chart - cumulative sum of sepal length
plt.figure(figsize=(8,5))
df['sepal length (cm)'].cumsum().plot(kind='line')
plt.title("Trend of Sepal Length (Cumulative)")
plt.xlabel("Sample Index")
plt.ylabel("Cumulative Sepal Length")
plt.show()
print(" Observation: The line chart shows a steadily increasing trend, as expected for cumulative sums. No sudden jumps, meaning sepal length values are distributed consistently across samples.\n")

# 2. Bar Chart - average petal length per species
plt.figure(figsize=(8,5))
grouped['petal length (cm)'].plot(kind='bar', color=['skyblue', 'orange', 'green'])
plt.title("Average Petal Length by Species")
plt.ylabel("Petal Length (cm)")
plt.show()
print(" Observation: Iris-setosa has the smallest average petal length, while Iris-virginica has the largest. Iris-versicolor sits in the middle. This makes petal length a strong feature for classification.\n")

# 3. Histogram - distribution of sepal width
plt.figure(figsize=(8,5))
plt.hist(df['sepal width (cm)'], bins=20, color='purple', alpha=0.7)
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()
print(" Observation: Most sepal widths fall between 2.5–3.5 cm. The distribution is fairly normal with a slight right skew.\n")

# 4. Scatter Plot - Sepal Length vs Petal Length
plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x="sepal length (cm)", y="petal length (cm)", hue="species", palette="deep")
plt.title("Sepal Length vs Petal Length")
plt.show()
print(" Observation: Clear clustering is visible by species. Setosa points are clustered tightly in the bottom-left (small petals), while Virginica occupies the top-right. Versicolor falls in between, showing moderate overlap.\n")

print(" Visualizations complete! All tasks covered: data loading, analysis, and 4 plots with observations.")
