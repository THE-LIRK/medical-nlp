# Résumé automatique de textes médicaux

Application web de résumé automatique de textes médicaux basée sur des modèles de langage seq2seq (T5 / Flan-T5). Développée dans le cadre d'un projet NLP appliqué au domaine médical.

## Description

L'objectif est de produire automatiquement un résumé structuré à partir d'un texte médical : compte rendu clinique, abstract PubMed, cas clinique, etc. Le résumé cible les informations les plus pertinentes : profil du patient, diagnostic, examens clés, procédure réalisée et traitement prescrit.

## Modèles utilisés

### Flan-T5-base (Google)
Modèle seq2seq de 250 MB, pré-entraîné sur un large corpus puis instruction-tuned par Google sur des centaines de tâches NLP différentes. Il n'a pas besoin de fine-tuning spécifique pour comprendre des consignes comme "summarize this clinical case focusing on diagnosis and treatment". C'est le modèle recommandé pour cette application.

### T5-small fine-tuné
Version plus légère (60 MB) de la famille T5, fine-tunée sur le dataset `ccdv/pubmed-summarization` (2000 articles PubMed avec leurs abstracts). Ce modèle a été entraîné pendant 3 epochs avec le préfixe `"summarize medical:"`. Il est moins performant que Flan-T5-base sur des cas cliniques mais permet d'illustrer concrètement l'effet du fine-tuning.

## Structure du projet

```
medical-nlp-summarizer/
├── app.py                  # Interface Streamlit
├── train_medical.py        # Fine-tuning T5-small sur PubMed (streaming)
├── train.py                # Fine-tuning sur données synthétiques (version initiale)
├── requirements.txt        # Dépendances Python
├── model_medical/          # Modèle fine-tuné sauvegardé (après train_medical.py)
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Lancer l'application

```bash
streamlit run app.py
```

Le modèle Flan-T5-base sera téléchargé automatiquement au premier lancement (~250 MB) et mis en cache.

## Fine-tuner le modèle T5-small sur PubMed

```bash
python train_medical.py
```

Le script télécharge les données en streaming depuis `ccdv/pubmed-summarization` (pas besoin de télécharger tout le dataset), entraîne T5-small pendant 3 epochs et sauvegarde le modèle dans `./model_medical/`.

Durée estimée : 15 à 25 minutes sur CPU.

## Évaluation

L'application calcule les scores ROUGE si un résumé de référence est fourni :

- **ROUGE-1** : correspondance des mots entre le résumé généré et la référence
- **ROUGE-2** : correspondance des paires de mots consécutifs
- **ROUGE-L** : plus longue sous-séquence commune

Ces scores sont compris entre 0 et 1. Sur des textes médicaux, un ROUGE-1 autour de 0.35-0.45 est considéré correct pour un modèle de cette taille.

## Technologies

- Python 3.11+
- PyTorch
- HuggingFace Transformers
- Streamlit
- rouge-score
- Dataset : ccdv/pubmed-summarization (HuggingFace Datasets)
