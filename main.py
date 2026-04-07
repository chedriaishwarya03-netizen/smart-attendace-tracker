import cv2
import os
import numpy as np
import pandas as pd
from datetime import datetime

# --------------------------
# Load dataset
# --------------------------
dataset_path = "dataset"
faces = []
labels = []
names = {}
label_id = 0

for person_name in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person_name)

    if not os.path.isdir(person_path):
        continue

    names[label_id] = person_name

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        faces.append(img)
        labels.append(label_id)

    label_id += 1

labels = np.array(labels)

print("Dataset loaded:", names)

# --------------------------
# Train ML Model (LBPH)
# --------------------------
model = cv2.face.LBPHFaceRecognizer_create()
model.train(faces, labels)

model.save("trainer.yml")
print("Model trained successfully")

# --------------------------
# Attendance function
# --------------------------
def mark_attendance(name):
    file = "attendance.csv"

    if not os.path.exists(file):
        with open(file, "w") as f:
            f.write("Name,Time\n")

    df = pd.read_csv(file)

    if name not in df["Name"].values:
        time = datetime.now().strftime("%H:%M:%S")
        with open(file, "a") as f:
            f.write(f"{name},{time}\n")
        print("Marked:", name)

# --------------------------
# Face detection
# --------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# --------------------------
# Start webcam
# --------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces_detected = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces_detected:
        face = gray[y:y+h, x:x+w]

        label, confidence = model.predict(face)

        if confidence < 100:
            name = names[label]
        else:
            name = "Unknown"

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, name, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        if name != "Unknown":
            mark_attendance(name)

    cv2.imshow("Smart Attendance ML", frame)

    if cv2.waitKey(1) == 13:  # ENTER
        break

cap.release()
cv2.destroyAllWindows()