# 🤗 HuggingFace LLM & RAG

[![tests](https://github.com/HaytamNaim/huggingface-llm-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/HaytamNaim/huggingface-llm-rag/actions/workflows/tests.yml)

> **Auteur :** Haytam Naim — M2 Sciences du Numérique & IA, UM5 Rabat  

---

## 📌 Description

Ce projet démontre l'utilisation de **HuggingFace Transformers** pour plusieurs tâches NLP et IA générative, incluant un **pipeline RAG** (Retrieval-Augmented Generation) avec génération par un LLM et évaluation du retrieval. Tout tourne sur CPU.

## 🛠️ Tâches couvertes

| Tâche | Modèle | Description |
|---|---|---|
| Analyse de sentiment | DistilBERT (SST-2) | Classification positive/négative |
| Génération de texte | GPT-2 | Complétion de texte |
| Question Answering | RoBERTa (SQuAD2) | Extraction de réponses depuis un contexte |
| Embeddings sémantiques | all-MiniLM-L6-v2 | Représentation vectorielle de phrases |
| **Pipeline RAG** | MiniLM + Qwen2.5-0.5B-Instruct | Retrieval → Augmentation → Generation |
| **Évaluation du RAG** | MiniLM | Hit@k, MRR, refus des questions hors sujet |
| Visualisation PCA | Matplotlib + Sklearn | Espace 2D des embeddings |

## 🚀 Lancement rapide

```bash
# Cloner le repo
git clone https://github.com/HaytamNaim/huggingface-llm-rag.git
cd huggingface-llm-rag

# Créer un environnement (Python ≥ 3.10) et installer les dépendances
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Lancer le notebook
jupyter notebook notebooks/huggingface_llm_rag.ipynb
```

Les modèles (environ 2,5 Go au total) sont téléchargés à la première exécution.

## 📁 Structure du projet

```
├── notebooks/
│   └── huggingface_llm_rag.ipynb   # Notebook complet, avec les sorties
├── src/hf_nlp/
│   ├── qa.py                        # Question answering extractif
│   └── rag.py                       # Pipeline RAG et métriques
├── data/
│   ├── knowledge_base.json          # Documents du RAG
│   └── eval_set.json                # Questions d'évaluation
├── tests/                           # Tests unitaires (sans téléchargement de modèle)
├── assets/                          # Images du README
├── .github/workflows/tests.yml      # Tests automatiques sur GitHub
├── pyproject.toml                   # Configuration de pytest
├── LICENSE                          # MIT
└── requirements.txt
```

Lancer les tests :

```bash
pip install pytest
pytest
```

## 🧠 Architecture du Pipeline RAG

```
Question utilisateur
       │
       ▼
  [EMBEDDING]  ──── Encodage de la requête (all-MiniLM-L6-v2)
       │
       ▼
  [RETRIEVAL]  ──── Top 3 par similarité cosine, score ≥ 0,2
       │
       ├── aucun document ──► « I don't know. »
       ▼
  [AUGMENTATION] ── Insertion des documents dans le prompt
       │
       ▼
  [GENERATION] ──── Réponse rédigée par Qwen2.5-0.5B-Instruct
       │
       ▼
  Réponse + sources
```

## 📊 Résultats

Extrait de la sortie du notebook :

```
❓ Which tool handles real-time event streams?
🤖 Apache Kafka handles real-time event streams.
   📄 0.690 | Apache Kafka is a distributed event streaming platform used for real-time data pipelines.
   📄 0.301 | FastAPI is a modern Python framework for building high-performance REST APIs.

❓ What is the capital of Australia?
🤖 I don't know.
   📄 aucun document au-dessus du seuil
```

| Hit@1 | Hit@3 | MRR | Questions hors sujet refusées |
|---|---|---|---|
| 90 % | 100 % | 0,95 | 5/5 |

![Embeddings en 2D](assets/embeddings_pca.png)

## ⚠️ Limites

- L'évaluation porte sur 10 documents et 15 questions, qui ont aussi servi à choisir le seuil : elle illustre la méthode, pas des performances réelles.
- Elle mesure le retrieval, pas la qualité des réponses générées.
- Qwen2.5-0.5B est un très petit modèle : il peut reformuler de façon imprécise malgré les sources.
- La base de documents et les questions sont en anglais.

## 🔗 Pour aller plus loin

- **LangChain** / **LlamaIndex** — orchestration de pipelines RAG avancés
- **FAISS** / **Chroma** — bases vectorielles scalables
- **Mistral** / **LLaMA** — LLM open-source
- **FastAPI** — déploiement en production

## 📄 Licence

Code distribué sous licence [MIT](LICENSE). Les modèles téléchargés gardent leurs propres licences.

---

IA — UM5 Rabat | 2026
