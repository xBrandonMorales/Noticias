import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import nltk
from nltk.corpus import stopwords

nltk_data_path = "nltk_data"
nltk.data.path.append(nltk_data_path)
nltk.download("stopwords", download_dir=nltk_data_path)

df = pd.read_csv("noticias.csv")

df["Noticia"] = df["Noticia"].fillna("")

spanish_stop_words = stopwords.words("spanish")
vectorizador = TfidfVectorizer(stop_words=spanish_stop_words)
X = vectorizador.fit_transform(df["Noticia"])

modelo = KMeans(n_clusters=14, random_state=1234, n_init=10)
modelo.fit(X)

df["cluster"] = modelo.labels_

for i, row in df.iterrows():
    print(f"{row['Noticia'][:80]}... : Cluster {row['cluster']}")

df.to_csv("noticias_cluster.csv", index=False)