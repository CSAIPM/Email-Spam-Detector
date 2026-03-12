import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# load dataset
df = pd.read_csv(r"C:\Users\desal\email-spam-detector\data\spam.csv", encoding="latin-1")

# keep useful columns
df = df[['v1','v2']]
df.columns = ['label','message']

print(df.head())

# check class distribution
print(df['label'].value_counts())

# visualization
sns.countplot(x='label', data=df)
plt.title("Spam vs Ham Distribution")
plt.show()

# message length
df['length'] = df['message'].apply(len)

sns.histplot(df[df['label']=='ham']['length'], label='Ham', kde=True)
sns.histplot(df[df['label']=='spam']['length'], label='Spam', color='red', kde=True)

plt.legend()
plt.title("Message Length Distribution")
plt.show()