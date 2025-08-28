
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =============================
# 1. Load Dataset
# =============================
# Replace 'your_file.csv' with your dataset path
df = pd.read_csv('sample_dataset.csv')


# =============================
# 2. Basic Info
# =============================
print('\n--- Dataset Overview ---')
print('Shape:', df.shape)
print('\nData Types:\n', df.dtypes)
print('\nMissing Values:\n', df.isnull().sum())
print('\nSummary Statistics:\n', df.describe(include='all'))

# =============================
# 3. Explore Categorical Variables
# =============================
cat_cols = df.select_dtypes(include=['object', 'category']).columns
print('\nCategorical Columns:', list(cat_cols))

for col in cat_cols:
    print(f"\nValue counts for {col}:")
    print(df[col].value_counts())
    plt.figure(figsize=(6,4))
    sns.countplot(x=col, data=df)
    plt.title(f'Distribution of {col}')
    plt.xticks(rotation=45)
    plt.show()

# =============================
# 4. Explore Numerical Variables
# =============================
num_cols = df.select_dtypes(include=['int64','float64']).columns
print('\nNumerical Columns:', list(num_cols))

for col in num_cols:
    plt.figure(figsize=(6,4))
    sns.histplot(df[col], kde=True, bins=30)
    plt.title(f'Distribution of {col}')
    plt.show()

# =============================
# 5. Correlation Analysis
# =============================
plt.figure(figsize=(10,8))
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.show()

# =============================
# 6. Outlier Detection (Boxplots)
# =============================
for col in num_cols:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[col])
    plt.title(f'Boxplot of {col}')
    plt.show()
