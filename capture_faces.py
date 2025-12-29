# capture_faces.py
"""Capture face images for one person and store them under dataset/<id>_<name>/"""
import cv2
import os

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def capture_faces(user_id, user_name, samples=30):
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError("Unable to open webcam. Check camera index or drivers.")

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    dataset_dir = "dataset"
    person_dir = os.path.join(dataset_dir, f"{user_id}_{user_name}")
    ensure_dir(person_dir)

    count = 0
    print("Position your face in front of the camera. Images will be saved automatically.")
    print("Press 'q' to quit early.")

    while True:
        ret, frame = cam.read()
        if not ret:
            print("Failed to read from camera. Exiting.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            count += 1
            face_img = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_img, (200, 200))
            file_path = os.path.join(person_dir, f"{user_id}_{user_name}_{count}.jpg")
            cv2.imwrite(file_path, face_resized)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, f"Saved {count}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        cv2.imshow("Capture Faces - Press q to quit", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q') or count >= samples:
            break

    cam.release()
    cv2.destroyAllWindows()
    print(f"Captured {count} images for {user_name}. Files are in: {person_dir}")

if __name__ == '__main__':
    uid = input("Enter numeric ID (e.g. 1): ").strip()
    name = input("Enter name (no spaces, e.g. Alice): ").strip()
    try:
        samples_input = input("Number of samples to collect (default 30): ").strip()
        samples = int(samples_input) if samples_input else 30
    except ValueError:
        samples = 30
    capture_faces(uid, name, samples)
