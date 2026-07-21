import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('sample_dataset.csv')

print("\nDataset Info")
print(df.info())

print("\nStatistical Summary")
print(df.describe())

print("\nCorrelation Matrix")
print(df.corr(numeric_only=True))

sns.pairplot(df)
plt.savefig('pairplot.png')
plt.close()

plt.figure(figsize=(8,5))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('correlation_heatmap.png')
plt.close()

print("\nEDA completed successfully.")
