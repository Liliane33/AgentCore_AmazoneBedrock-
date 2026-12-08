"""
Construit l'index FAISS UNE SEULE FOIS, sur votre ordinateur.

Pourquoi ? Votre compte AWS est récent : Bedrock limite le nombre d'appels
par minute (ThrottlingException). Au lieu de calculer tous les embeddings
à chaque démarrage de l'agent, on les calcule ici lentement (une pause
entre chaque appel), puis on enregistre le résultat dans le dossier
"faiss_index". L'agent n'aura plus qu'à charger ce dossier.

Lancer avec :  uv run python build_index.py
"""
import csv
import time
from typing import List

import boto3
from botocore.config import Config
from langchain_aws import BedrockEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

REGION = "eu-north-1"
MODEL_ID = "amazon.titan-embed-text-v2:0"
PAUSE_SECONDES = 3  # augmentez à 5 ou 10 si vous avez encore des ThrottlingException


def load_faq_csv(path: str) -> List[Document]:
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = row["question"].strip()
            a = row["answer"].strip()
            docs.append(Document(page_content=f"Q: {q}\nA: {a}"))
    return docs


# Client Bedrock qui réessaie automatiquement (et ralentit) en cas de limite
client = boto3.client(
    "bedrock-runtime",
    region_name=REGION,
    config=Config(retries={"max_attempts": 10, "mode": "adaptive"}),
)
emb = BedrockEmbeddings(client=client, model_id=MODEL_ID)

docs = load_faq_csv("./lauki_qna.csv")
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=0)
chunks = splitter.split_documents(docs)
texts = [c.page_content for c in chunks]

print(f"{len(texts)} morceaux de texte à transformer en vecteurs...")

vectors = []
for i, text in enumerate(texts, start=1):
    vectors.append(emb.embed_query(text))
    print(f"  {i}/{len(texts)} OK")
    time.sleep(PAUSE_SECONDES)

store = FAISS.from_embeddings(list(zip(texts, vectors)), emb)
store.save_local("faiss_index")
print("Index enregistré dans le dossier 'faiss_index' ✅")
