"""
train_medical.py — Fine-tuning T5-small sur PubMed (résumé médical spécialisé)
Dataset : ccdv/pubmed-summarization (streaming, sans téléchargement complet)
Lancer   : python train_medical.py
Sortie   : ./model_medical/
"""

from datasets import load_dataset, Dataset
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)
import torch

# ── Paramètres ────────────────────────────────────────────────────────────────
MODEL_NAME   = "t5-small"       # déjà en cache HuggingFace
OUTPUT_DIR   = "./model_medical"
MAX_INPUT    = 512
MAX_TARGET   = 128
TRAIN_SIZE   = 2000             # échantillons train (streaming → pas de DL complet)
EVAL_SIZE    = 200              # échantillons validation
EPOCHS       = 3
BATCH_SIZE   = 4

# ── Chargement en streaming ───────────────────────────────────────────────────
print("Chargement de ccdv/pubmed-summarization en streaming...")
print("(Seuls les échantillons nécessaires seront téléchargés)\n")

raw = load_dataset(
    "ccdv/pubmed-summarization",
    "document",
    streaming=True,
    trust_remote_code=True,
)

def collect(split: str, n: int) -> Dataset:
    """Récupère n exemples depuis un split streamé."""
    samples = []
    for i, ex in enumerate(raw[split]):
        if i >= n:
            break
        # Garder uniquement les exemples avec contenu suffisant
        if len(ex.get("article", "")) > 200 and len(ex.get("abstract", "")) > 50:
            samples.append({
                "article":  ex["article"],
                "abstract": ex["abstract"],
            })
        if len(samples) >= n:
            break
    return Dataset.from_list(samples)

print(f"Collecte de {TRAIN_SIZE} exemples d'entraînement...")
train_ds = collect("train",      TRAIN_SIZE)
print(f"Collecte de {EVAL_SIZE} exemples de validation...")
eval_ds  = collect("validation", EVAL_SIZE)

print(f"\nTrain : {len(train_ds)} | Eval : {len(eval_ds)}")
print("Exemple article  :", train_ds[0]["article"][:150], "...")
print("Exemple abstract :", train_ds[0]["abstract"][:150], "...\n")

# ── Tokenisation ──────────────────────────────────────────────────────────────
tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    # Préfixe médical : guide T5 vers le style résumé médical
    inputs  = ["summarize medical: " + a[:1024] for a in batch["article"]]
    targets = batch["abstract"]

    enc = tokenizer(
        inputs,
        max_length=MAX_INPUT,
        truncation=True,
        padding="max_length",
    )
    dec = tokenizer(
        targets,
        max_length=MAX_TARGET,
        truncation=True,
        padding="max_length",
    )

    # Remplacer le padding des labels par -100 (ignoré dans la loss)
    labels = [
        [-100 if tok == tokenizer.pad_token_id else tok for tok in ids]
        for ids in dec["input_ids"]
    ]
    enc["labels"] = labels
    return enc

print("Tokenisation des données...")
train_tok = train_ds.map(tokenize, batched=True, remove_columns=["article", "abstract"])
eval_tok  = eval_ds.map(tokenize,  batched=True, remove_columns=["article", "abstract"])
train_tok.set_format("torch")
eval_tok.set_format("torch")

# ── Modèle ────────────────────────────────────────────────────────────────────
print(f"\nChargement du modèle {MODEL_NAME}...")
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)

# ── Entraînement ──────────────────────────────────────────────────────────────
args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    warmup_steps=200,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    predict_with_generate=True,
    use_cpu=True,
    logging_steps=50,
    fp16=False,
)

collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=train_tok,
    eval_dataset=eval_tok,
    processing_class=tokenizer,
    data_collator=collator,
)

print("\nDémarrage du fine-tuning médical sur PubMed...")
print(f"Epochs : {EPOCHS} | Batch : {BATCH_SIZE} | Train : {len(train_tok)} samples")
print("(~15-25 min sur CPU selon la machine)\n")

trainer.train()

# ── Sauvegarde ────────────────────────────────────────────────────────────────
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\nModèle médical sauvegardé dans {OUTPUT_DIR}/")
print("Lance maintenant : streamlit run app.py")
print("Sélectionne 'T5-small (fine-tuné médical)' dans l'interface.")
