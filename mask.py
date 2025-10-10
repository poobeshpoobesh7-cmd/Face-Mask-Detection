import cv2
import numpy as np
from tensorflow.keras.models import load_model
MODEL_PATH = 'mask_detector.h5'  
INPUT_SIZE = (224, 224)           
CONFIDENCE_THRESHOLD = 0.5         
print("[INFO] Loading model...")
model = load_model(MODEL_PATH)
print("[INFO] Model loaded successfully.")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] Could not open webcam.")
    exit()
print("[INFO] Starting webcam... Press 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to grab frame.")
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    for (x, y, w, h) in faces:
        face_roi = frame[y:y+h, x:x+w]
        face_resized = cv2.resize(face_roi, INPUT_SIZE)
        face_array = np.array(face_resized) / 255.0 
        face_batch = np.expand_dims(face_array, axis=0)  
        prediction = model.predict(face_batch)[0][0]
        if prediction > CONFIDENCE_THRESHOLD:
            label = "Without Mask"
            color = (0, 0, 255) 
            conf = prediction
        else:
            label = "With Mask"
            color = (0, 255, 0)  
            conf = 1 - prediction
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
        text = f"{label}: {conf:.2f}"
        cv2.putText(frame, text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    cv2.imshow("Mask Detection - Press 'q' to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
print("[INFO] Webcam closed.")