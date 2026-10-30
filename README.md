# 🤗 HuggingFace LLM & NLP — Demo Portfolio

> **Auteur :** Haytam Naim — M2 Sciences du Numérique & IA, UM5 Rabat  

---

## 📌 Description

Ce projet démontre l'utilisation de **HuggingFace Transformers** pour plusieurs tâches NLP et IA générative, incluant un **pipeline RAG simplifié** (Retrieval-Augmented Generation).

## 🛠️ Tâches couvertes

| Tâche                  | Modèle               | Description                               |
| ---------------------- | -------------------- | ----------------------------------------- |
| Analyse de sentiment   | DistilBERT           | Classification positive/négative          |
| Génération de texte    | GPT-2                | Complétion de texte avec LLM              |
| Question Answering     | RoBERTa              | Extraction de réponses depuis un contexte |
| Embeddings sémantiques | all-MiniLM-L6-v2     | Représentation vectorielle de phrases     |
| **Pipeline RAG**       | MiniLM + RoBERTa     | Retrieval → Augmentation → Generation     |
| Visualisation PCA      | Matplotlib + Sklearn | Espace 2D des embeddings                  |

## 🚀 Lancement rapide

```bash
# Cloner le repo
git clone https://github.com/HaytamNaim/huggingface-llm-demo.git
cd huggingface-llm-demo

# Installer les dépendances
pip install -r requirements.txt

# Lancer le notebook
jupyter notebook huggingface_llm_demo.ipynb
```

## 📦 Dépendances

```
transformers
torch
sentence-transformers
scikit-learn
matplotlib
numpy
jupyter
```

## 🧠 Architecture du Pipeline RAG

```
Question utilisateur
       │
       ▼
  [EMBEDDING]  ──── Encodage de la requête (all-MiniLM-L6-v2)
       │
       ▼
  [RETRIEVAL]  ──── Recherche cosine sur la base de documents
       │
       ▼
  [AUGMENTATION] ── Construction du contexte enrichi
       │
       ▼
  [GENERATION] ──── Réponse extraite par RoBERTa (QA)
       │
       ▼
    Réponse finale
```

## 📊 Résultats — Exemple de sortie RAG

```
❓ Requête : "What is RAG and how does it work?"

🔍 Top 3 documents récupérés :
  [1] Score: 0.8921 | RAG combines document retrieval with language model generation...
  [2] Score: 0.7234 | HuggingFace provides thousands of pre-trained models...
  [3] Score: 0.6891 | Fine-tuning a pre-trained model on a specific dataset...

🤖 Réponse : "combines document retrieval with language model generation"
```

## 🔗 Pour aller plus loin

- **LangChain** / **LlamaIndex** — orchestration de pipelines RAG avancés
- **FAISS** / **Chroma** — bases vectorielles scalables
- **Mistral** / **LLaMA** — LLM open-source
- **FastAPI** — déploiement en production

---

IA — UM5 Rabat | 2026
