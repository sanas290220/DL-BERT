import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from tqdm.auto import tqdm  # Untuk progress bar

# Import library Machine Learning
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# Import Transformers (BERT)
from transformers import AutoTokenizer, AutoModel

# Cek device (GPU is highly recommended)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Device yang digunakan: {device}")
if device.type == 'cpu':
    print("⚠️ PERINGATAN: Anda menggunakan CPU. Proses BERT akan SANGAT LAMBAT.")
    print("👉 Sarankan ganti ke GPU: Menu Runtime > Change runtime type > T4 GPU")

# ======================================================
# 1. Load Dataset
# ======================================================
file_path = "combined_data.csv"

if not os.path.exists(file_path):
    print(f"❌ ERROR: File '{file_path}' tidak ditemukan!")
    print("👉 Silakan upload file 'combined_data.csv' ke menu Files di sebelah kiri.")
else:
    print(f"✅ File ditemukan: {file_path}")
    df = pd.read_csv(file_path)

    # Bersihkan data
    df = df[['label', 'text']].dropna()
    df["label"] = df["label"].astype(int)

    X = df["text"]
    y = df["label"]

    print("Jumlah data:", len(df))
    print("Distribusi label:")
    print(y.value_counts())

    # ======================================================
    # 2. Train-Test Split
    # ======================================================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # ======================================================
    # 3. BERT Vectorizer (Robust Version)
    # ======================================================
    class BERTVectorizer(BaseEstimator, TransformerMixin):
        def __init__(self, model_name="distilbert-base-uncased", max_length=64, batch_size=32):
            self.model_name = model_name
            self.max_length = max_length
            self.batch_size = batch_size
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.tokenizer = None
            self.model = None

        def fit(self, X, y=None):
            # Load model dengan error handling
            if self.model is None:
                print(f"📥 Loading BERT model: {self.model_name}...")
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                    self.model = AutoModel.from_pretrained(self.model_name)
                except Exception as e:
                    print(f"⚠️ Gagal load model dari cache. Mencoba force download... Error: {e}")
                    # Force download jika cache rusak
                    self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, force_download=True)
                    self.model = AutoModel.from_pretrained(self.model_name, force_download=True)
                
                self.model.to(self.device)
                self.model.eval()
            return self

        def transform(self, X):
            if self.model is None:
                self.fit(X)
            
            all_embeddings = []
            texts = list(X)

            with torch.no_grad():
                for i in tqdm(range(0, len(texts), self.batch_size), desc="Encoding BERT"):
                    batch_texts = texts[i:i + self.batch_size]

                    encodings = self.tokenizer(
                        batch_texts,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt"
                    )

                    input_ids = encodings["input_ids"].to(self.device)
                    attention_mask = encodings["attention_mask"].to(self.device)

                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

                    last_hidden_state = outputs.last_hidden_state
                    cls_embeddings = last_hidden_state[:, 0, :]

                    all_embeddings.append(cls_embeddings.cpu().numpy())

            return np.vstack(all_embeddings)

    # ======================================================
    # 4. Daftar Model
    # ======================================================
    models = {
        "Gaussian NB": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "SVM": LinearSVC(random_state=42, dual='auto'),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }

    results = []
    
    # Folder penyimpanan
    save_folder = "."
    cm_bert_folder = os.path.join(save_folder, "cm_bert")
    os.makedirs(cm_bert_folder, exist_ok=True)
    
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    # ======================================================
    # 5. Loop Semua Model
    # ======================================================
    
    # Vektorisasi di LUAR loop agar cepat (Optimasi)
    print("\n🚀 Memulai Proses Vektorisasi Data dengan BERT...")
    bert_vec = BERTVectorizer()
    
    # Proses konversi teks ke angka (hanya sekali)
    X_train_bert = bert_vec.fit_transform(X_train)
    X_test_bert = bert_vec.transform(X_test)
    
    # Gabung data untuk Cross Validation
    X_all_bert = np.vstack([X_train_bert, X_test_bert]) 
    y_all = pd.concat([y_train, y_test]) 
    
    print("✅ Vektorisasi Selesai. Dimensi Training:", X_train_bert.shape)

    for model_name, clf in models.items():
        print(f"\n==================== {model_name} (BERT) ====================")

        # Train & Predict
        clf.fit(X_train_bert, y_train)
        y_pred = clf.predict(X_test_bert)

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1-score : {f1:.4f}")

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                    xticklabels=["Ham (0)", "Spam (1)"],
                    yticklabels=["Ham (0)", "Spam (1)"])
        plt.title(f"Confusion Matrix (BERT + {model_name})")
        
        # Simpan Gambar CM
        slug = model_name.lower().replace(" ", "_")
        cm_file = os.path.join(cm_bert_folder, f"cm_bert_{slug}.png")
        plt.savefig(cm_file, dpi=300, bbox_inches="tight")
        
        plt.show() 
        plt.close()
        print(f"Confusion Matrix saved as: {cm_file}")

        # Cross Validation (Jauh lebih cepat karena data sudah berupa angka)
        cv_scores = cross_val_score(clf, X_all_bert, y_all, cv=kfold, scoring="accuracy")

        print(f"CV Accuracies: {cv_scores}")
        print(f"Mean CV Acc  : {cv_scores.mean():.4f}")
        print(f"Std CV Acc   : {cv_scores.std():.4f}")

        results.append({
            "Model": model_name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-score": f1,
            "Mean CV Acc": cv_scores.mean(),
            "Std CV": cv_scores.std(),
        })

    # ======================================================
    # 6. Tabel Hasil
    # ======================================================
    results_df = pd.DataFrame(results)
    order = ["Gaussian NB", "Random Forest", "SVM", "Logistic Regression", "Decision Tree"]
    results_df["order"] = results_df["Model"].apply(lambda x: order.index(x) if x in order else 99)
    results_df = results_df.sort_values("order").drop(columns="order")

    print("\n\n=== HASIL PERBANDINGAN MODEL (BERT) ===")
    print(results_df.to_string(index=False))

    print("\n=== MARKDOWN TABLE (BERT) ===")
    print(results_df.to_markdown(index=False, floatfmt=".4f"))

    # ======================================================
    # 7. Grafik Perbandingan
    # ======================================================
    plt.figure(figsize=(8, 5))
    plt.bar(results_df["Model"], results_df["Mean CV Acc"], color="purple")
    plt.ylim(0, 1.1)
    plt.ylabel("Mean CV Accuracy")
    plt.title("Perbandingan Mean CV Accuracy (BERT)")
    plt.xticks(rotation=30, ha="right")
    
    # Simpan Gambar Grafik
    plot_path = os.path.join(save_folder, "mean_cv_accuracy_bert_comparison.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    
    plt.show()
    plt.close()
    
    print(f"\nGrafik Perbandingan tersimpan di: {plot_path}")