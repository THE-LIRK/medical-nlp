import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from rouge_score import rouge_scorer
import os

st.set_page_config(
    page_title="Résumé de textes médicaux",
    layout="centered",
)

st.title("Résumé automatique de textes médicaux")

st.markdown("""
Cette application prend en entrée un texte médical (compte rendu clinique, abstract PubMed, cas clinique)
et génère automatiquement un résumé en utilisant un modèle de langage seq2seq.

**Modèles disponibles :**

- **Flan-T5-base** — modèle de Google (250 MB), instruction-tuned sur des milliers de tâches NLP.
  Il comprend des consignes en langage naturel ce qui lui permet de cibler les informations clés
  d'un texte médical (diagnostic, procédure, traitement) sans fine-tuning supplémentaire.

- **T5-small fine-tuné** — version plus légère (60 MB) entraînée sur le dataset PubMed
  (`ccdv/pubmed-summarization`, 2000 articles) pendant 3 epochs. Moins précis que Flan-T5-base
  mais utile pour comparer les résultats avant et après fine-tuning.

Les scores ROUGE mesurent la qualité du résumé par rapport à une référence humaine.
""")

st.divider()

MODEL_BASE      = "google/flan-t5-base"
MODEL_FINETUNED = "./model_medical"


@st.cache_resource
def load_model(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    model.eval()
    return tokenizer, model


model_choice = st.radio(
    "Modèle à utiliser :",
    options=["Flan-T5-base", "T5-small fine-tuné (PubMed)"],
    horizontal=True,
)

use_finetuned = model_choice == "T5-small fine-tuné (PubMed)"

if use_finetuned and not os.path.exists(MODEL_FINETUNED):
    st.warning("Le modèle fine-tuné n'a pas été trouvé. Lance d'abord `python train_medical.py`.")
    use_finetuned = False

with st.spinner("Chargement du modèle en cours..."):
    tokenizer, model = load_model(MODEL_FINETUNED if use_finetuned else MODEL_BASE)

st.subheader("Texte à résumer")

exemple = (
    "Background: Atrial fibrillation (AF) is the most common sustained cardiac arrhythmia. "
    "It is associated with increased risk of stroke, heart failure, and mortality. "
    "Methods: We conducted a retrospective cohort study of 2,500 patients diagnosed with AF "
    "between 2015 and 2020. Patients were followed for a median of 3.2 years. "
    "Results: The annual stroke rate was 2.8% in the anticoagulated group versus 5.1% in the "
    "non-anticoagulated group (p<0.001). Mortality was significantly lower in treated patients. "
    "Conclusion: Oral anticoagulation significantly reduces stroke risk and mortality in AF patients."
)

texte = st.text_area(
    "Coller le texte médical ici :",
    value=exemple,
    height=220,
)

reference = st.text_input(
    "Résumé de référence (optionnel — permet de calculer les scores ROUGE) :",
    placeholder="Ex: Anticoagulation reduces stroke risk in atrial fibrillation patients.",
)


def summarize(text, tokenizer, model):
    prompt = (
        "Summarize the following clinical case in 2-3 sentences. "
        "Include: patient profile, main diagnosis, key findings, procedure performed, and final treatment plan.\n\n"
        + text[:800]
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=200,
            num_beams=5,
            early_stopping=False,
            no_repeat_ngram_size=0,
            length_penalty=1.0,
            min_length=60,
        )
    decoded = tokenizer.decode(output[0], skip_special_tokens=True)
    return decoded if decoded.strip() else "Le modèle n'a pas produit de résumé."


if st.button("Générer le résumé", use_container_width=True):
    if not texte.strip():
        st.error("Veuillez entrer un texte avant de générer.")
    else:
        with st.spinner("Génération en cours..."):
            resume = summarize(texte, tokenizer, model)

        st.subheader("Résumé généré")
        st.info(resume)

        if reference.strip():
            scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
            scores = scorer.score(reference, resume)

            st.subheader("Scores ROUGE")
            st.caption("Les scores ROUGE comparent le résumé généré à la référence humaine (entre 0 et 1, plus c'est haut mieux c'est).")
            col1, col2, col3 = st.columns(3)
            col1.metric("ROUGE-1", f"{scores['rouge1'].fmeasure:.3f}", help="Correspondance des unigrammes")
            col2.metric("ROUGE-2", f"{scores['rouge2'].fmeasure:.3f}", help="Correspondance des bigrammes")
            col3.metric("ROUGE-L", f"{scores['rougeL'].fmeasure:.3f}", help="Plus longue sous-séquence commune")

st.divider()
st.caption("Projet NLP médical — Flan-T5-base / T5-small fine-tuné sur PubMed")
