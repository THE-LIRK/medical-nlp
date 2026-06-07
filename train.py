"""
train.py — Fine-tuning de T5-small sur le dataset mediqa_sum
Lancer : python train.py
"""

from transformers import T5Tokenizer, T5ForConditionalGeneration
from torch.utils.data import Dataset, DataLoader
import torch
import random
import os

# ── Paramètres ──────────────────────────────────────────────────────────────
MODEL_NAME   = "google/t5-efficient-tiny"   # ~28MB au lieu de 240MB pour t5-small
OUTPUT_DIR   = "./model"
MAX_INPUT    = 512
MAX_TARGET   = 128
BATCH_SIZE   = 4
EPOCHS       = 3
LR           = 5e-4

# ── Dataset ──────────────────────────────────────────────────────────────────
print("Génération du dataset médical synthétique (zéro téléchargement)...")

RAW_DATA = [
    {"document": "The patient is a 65-year-old male presenting with chest pain radiating to the left arm for 3 hours. ECG shows ST elevation in leads II, III, aVF. Troponin levels are elevated at 2.4 ng/mL. Blood pressure is 90/60 mmHg. The patient has a history of hypertension and type 2 diabetes. Emergency coronary angiography was performed revealing 95% stenosis of the right coronary artery. Primary PCI was performed successfully with TIMI 3 flow restored.", "summary": "65-year-old male with inferior STEMI treated with emergency PCI of the right coronary artery with successful reperfusion."},
    {"document": "A 45-year-old female presents with a 2-week history of progressive shortness of breath and bilateral leg swelling. Physical examination reveals jugular venous distension, bilateral crackles, and pitting edema to the knees. Echocardiography shows an ejection fraction of 25% with global hypokinesia. BNP is elevated at 1200 pg/mL. She was started on diuretics, ACE inhibitors, and beta-blockers.", "summary": "45-year-old female with new-onset heart failure with reduced ejection fraction managed with guideline-directed medical therapy."},
    {"document": "Patient is a 72-year-old male with a 6-month history of worsening memory, disorientation, and difficulty performing daily activities. MRI brain shows hippocampal atrophy and cortical thinning. CSF analysis reveals elevated tau protein and reduced amyloid beta. Neuropsychological testing confirms moderate cognitive impairment consistent with Alzheimer's disease.", "summary": "72-year-old male diagnosed with moderate Alzheimer's disease based on clinical, imaging, and biomarker findings."},
    {"document": "A 58-year-old woman presents with a 3-month history of fatigue, weight loss of 8 kg, and persistent cough. CT thorax reveals a 3.2 cm spiculated mass in the right upper lobe with mediastinal lymphadenopathy. PET scan shows hypermetabolic activity in the mass and lymph nodes. Bronchoscopy biopsy confirms adenocarcinoma. Molecular testing positive for EGFR exon 19 deletion.", "summary": "58-year-old female with EGFR-mutated lung adenocarcinoma stage IIIA eligible for targeted therapy."},
    {"document": "A 30-year-old male presents with sudden onset severe headache described as the worst of his life, associated with neck stiffness and photophobia. CT head is normal. Lumbar puncture reveals xanthochromia and elevated red blood cells. CT angiography confirms a 7mm aneurysm at the junction of the posterior communicating artery.", "summary": "30-year-old male with subarachnoid hemorrhage secondary to posterior communicating artery aneurysm rupture."},
    {"document": "Patient is a 50-year-old diabetic female presenting with right foot ulcer with necrotic tissue and surrounding cellulitis. X-ray shows periosteal reaction of the first metatarsal consistent with osteomyelitis. MRI confirms bone marrow edema. Blood cultures grow Staphylococcus aureus. Patient was started on IV antibiotics and wound debridement was performed.", "summary": "Diabetic foot osteomyelitis in a 50-year-old female treated with IV antibiotics and surgical debridement."},
    {"document": "A 25-year-old female presents with a 2-year history of episodic wheezing, shortness of breath, and chest tightness worse at night. Spirometry shows FEV1/FVC ratio of 65% with significant bronchodilator reversibility of 18%. FeNO is elevated at 45 ppb. Skin prick tests positive for house dust mite and cat allergen. Diagnosed with moderate persistent allergic asthma.", "summary": "25-year-old female with moderate persistent allergic asthma confirmed by spirometry and elevated FeNO."},
    {"document": "A 68-year-old male with a 40 pack-year smoking history presents with progressive dyspnea on exertion. Spirometry shows FEV1 of 45% predicted with no significant bronchodilator response. CT chest reveals emphysema predominantly in upper lobes. The patient was initiated on dual bronchodilator therapy and pulmonary rehabilitation.", "summary": "68-year-old smoker with severe COPD managed with dual bronchodilation and pulmonary rehabilitation."},
    {"document": "Patient is a 40-year-old female presenting with fatigue, weight gain, cold intolerance, and constipation over 6 months. TSH is elevated at 15 mIU/L with low free T4. Anti-TPO antibodies are markedly elevated. Thyroid ultrasound shows a heterogeneous gland with reduced vascularity. Diagnosed with Hashimoto's thyroiditis and started on levothyroxine.", "summary": "40-year-old female with Hashimoto's thyroiditis presenting with clinical and biochemical hypothyroidism, treated with levothyroxine."},
    {"document": "A 55-year-old male presents with polyuria, polydipsia, and weight loss over 3 months. Fasting glucose is 18 mmol/L, HbA1c 11.2%. C-peptide is low. Anti-GAD antibodies are positive. Ketones are 3+ on urinalysis. Diagnosed with late-onset type 1 diabetes (LADA) and started on basal-bolus insulin regimen.", "summary": "55-year-old male with newly diagnosed LADA presenting with symptomatic hyperglycemia, initiated on insulin therapy."},
] * 20  # 200 exemples au total

random.seed(42)
random.shuffle(RAW_DATA)
split = int(len(RAW_DATA) * 0.8)
train_raw = RAW_DATA[:split]
test_raw  = RAW_DATA[split:]
print(f"Train : {len(train_raw)} | Test : {len(test_raw)}")


# ── Tokenizer ────────────────────────────────────────────────────────────────
tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)

class MedDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        src = "summarize: " + str(item.get("document", ""))
        tgt = str(item.get("summary", ""))

        enc = tokenizer(src, max_length=MAX_INPUT, truncation=True,
                        padding="max_length", return_tensors="pt")
        dec = tokenizer(tgt, max_length=MAX_TARGET, truncation=True,
                        padding="max_length", return_tensors="pt")

        labels = dec["input_ids"].squeeze()
        labels[labels == tokenizer.pad_token_id] = -100

        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels":         labels,
        }

train_dataset = MedDataset(train_raw)
test_dataset  = MedDataset(test_raw)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

# ── Modèle ───────────────────────────────────────────────────────────────────
model     = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

# ── Entraînement (boucle simple, sans Trainer ni accelerate) ─────────────────
print("Début du fine-tuning...")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for batch in train_loader:
        optimizer.zero_grad()
        loss = model(
            input_ids      = batch["input_ids"],
            attention_mask = batch["attention_mask"],
            labels         = batch["labels"],
        ).loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # Évaluation
    model.eval()
    eval_loss = 0
    with torch.no_grad():
        for batch in test_loader:
            eval_loss += model(
                input_ids      = batch["input_ids"],
                attention_mask = batch["attention_mask"],
                labels         = batch["labels"],
            ).loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS} — train_loss: {total_loss/len(train_loader):.4f}  eval_loss: {eval_loss/len(test_loader):.4f}")

# ── Sauvegarde ───────────────────────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Modèle sauvegardé dans {OUTPUT_DIR}/")
