# train_model.py
"""Train LBPH face recognizer using images saved by capture_faces.py."""
import os
import cv2
import numpy as np
import pickle

dataset_dir = "dataset"
trainer_dir = "trainer"

os.makedirs(trainer_dir, exist_ok=True)

faces = []
labels = []
label_map = {}  # numeric_id -> name

if not os.path.exists(dataset_dir):
    raise RuntimeError("Dataset folder not found. Run capture_faces.py first to create dataset/")

for person_folder in os.listdir(dataset_dir):
    folder_path = os.path.join(dataset_dir, person_folder)
    if not os.path.isdir(folder_path):
        continue

    try:
        uid_str, name = person_folder.split("_", 1)
        uid = int(uid_str)
    except Exception:
        print(f"Skipping folder with unexpected name format: {person_folder}. Use <id>_<name>")
        continue

    label_map[uid] = name

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (200, 200))
        faces.append(img)
        labels.append(uid)

if len(faces) == 0:
    raise RuntimeError("No training images found. Run capture_faces.py first and create dataset folder.")

labels_np = np.array(labels)

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, labels_np)

model_path = os.path.join(trainer_dir, "trainer.yml")
recognizer.save(model_path)

labels_path = os.path.join(trainer_dir, "labels.pickle")
with open(labels_path, "wb") as f:
    pickle.dump(label_map, f)

print(f"Training finished. Model saved to: {model_path}")
print(f"Label mapping saved to: {labels_path}")
