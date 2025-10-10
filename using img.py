import cv2
import numpy as np
from tensorflow.keras.models import load_model
model = load_model('mask_detector.h5')
image_path = "Replace with your image path" 
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"Image not found: {image_path}")
img_resized = cv2.resize(img, (224, 224))  
img_array = np.array(img_resized) / 255.0  
img_batch = np.expand_dims(img_array, axis=0)  
prediction = model.predict(img_batch)[0][0]
if prediction > 0.5:
    label = "Without Mask"
    confidence = prediction
else:
    label = "With Mask"
    confidence = 1 - prediction
print(f"Prediction: {label} (Confidence: {confidence:.2f})")
cv2.putText(img, f"{label}: {confidence:.2f}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
cv2.imshow("Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()