# Contoh memuat model dan membuat prediksi untuk dashboard
# Jalankan dengan versi scikit-learn yang sama seperti di requirements_dashboard.txt
import json
from pathlib import Path

import joblib
import pandas as pd

OUTPUT_DIR = Path(r"/content/drive/MyDrive/Machine Learning/output_model")   # ubah jika folder dipindahkan

model = joblib.load(OUTPUT_DIR / "best_model_random_forest.joblib")
info = json.loads((OUTPUT_DIR / "model_info.json").read_text(encoding="utf-8"))
fitur = info["fitur"]                       # urutan kolom WAJIB sama dengan saat training
kelas = list(model.named_steps["classifier"].classes_)

def prediksi(nilai: dict):
    """nilai: {nama_fitur: angka}. Mengembalikan (kelas_prediksi, peluang_per_kelas)."""
    X = pd.DataFrame([nilai], columns=fitur)
    hasil = model.predict(X)[0]
    peluang = dict(zip(kelas, model.predict_proba(X)[0]))
    return hasil, peluang

if __name__ == "__main__":
    contoh = {"avg_speed_kmph": 70, "density_veh_per_km": 10, "avg_wait_time_s": 5,
              "occupancy_pct": 10, "flow_veh_per_hr": 2000, "queue_length_veh": 2}
    print(prediksi(contoh))
