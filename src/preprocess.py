import pandas as pd
import nltk
import string
from nltk.corpus import stopwords

nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

def clean_text(text):

    text = text.lower()

    text = "".join([char for char in text if char not in string.punctuation])

    words = text.split()

    words = [word for word in words if word not in stop_words]

    return " ".join(words)


def load_and_clean():

    df = pd.read_csv(r"C:\Users\desal\email-spam-detector\data\spam.csv", encoding="latin-1")

    df = df[['v1','v2']]
    df.columns = ['label','message']

    df['clean_message'] = df['message'].apply(clean_text)

    return df