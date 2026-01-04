import cv2
import os
import numpy as np

ruta_dataset = "dataset"
faces = []
labels = []

for persona in os.listdir(ruta_dataset):
    ruta_persona = os.path.join(ruta_dataset, persona)
    if not os.path.isdir(ruta_persona):
        continue

    for imagen in os.listdir(ruta_persona):
        img_path = os.path.join(ruta_persona, imagen)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        faces.append(img)
        labels.append(int(persona))

labels = np.array(labels)

modelo = cv2.face.LBPHFaceRecognizer_create()
modelo.train(faces, labels)
modelo.save("modelo.yml")

print("✅ Modelo entrenado correctamente")
