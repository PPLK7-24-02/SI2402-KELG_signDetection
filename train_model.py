
import csv
import os
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

DATA_FILE = "hand_sign_dataset.csv"
MODEL_FILE = "hand_sign_b_model.joblib"


def main():
    if not os.path.exists(DATA_FILE):
        print("Dataset belum ada. Jalankan collect_data.py dahulu.")
        return

    features = []
    labels = []

    with open(DATA_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            label = row.get("label")

            if label not in ("B", "NOT_B"):
                continue

            try:
                values = [
                    float(row[f"f{i}"])
                    for i in range(63)
                ]
            except (ValueError, KeyError):
                continue

            features.append(values)
            labels.append(label)

    count_b = labels.count("B")
    count_not_b = labels.count("NOT_B")

    print("Jumlah sampel B:", count_b)
    print("Jumlah sampel NOT_B:", count_not_b)

    if min(count_b, count_not_b) < 30:
        print("Tambahkan minimal 30 sampel untuk setiap kelas.")
        print("Sebaiknya kumpulkan jauh lebih banyak.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1,
    )

    print("Melatih model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\n=== HASIL EVALUASI AWAL ===")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=["B", "NOT_B"],
            zero_division=0,
        )
    )

    print("Confusion matrix (urutan: B, NOT_B):")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=["B", "NOT_B"],
    ))

    joblib.dump(model, MODEL_FILE)
    print(f"\nModel tersimpan di: {MODEL_FILE}")


if __name__ == "__main__":
    main()
