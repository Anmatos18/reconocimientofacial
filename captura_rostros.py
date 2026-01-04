import cv2
import os

persona_id = 1  # Cambia a 2, 3, etc. para otras personas
ruta = os.path.join("dataset", str(persona_id))
os.makedirs(ruta, exist_ok=True)

cam = cv2.VideoCapture(0)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

contador = 0

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rostros = detector.detectMultiScale(gris, 1.3, 5)

    for (x, y, w, h) in rostros:
        contador += 1
        rostro = gris[y:y+h, x:x+w]
        cv2.imwrite(f"{ruta}/rostro_{contador}.jpg", rostro)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

    cv2.imshow("Captura de Rostros", frame)

    if contador >= 30:
        break

cam.release()
cv2.destroyAllWindows()
