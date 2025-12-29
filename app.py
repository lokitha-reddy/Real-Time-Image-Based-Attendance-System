from flask import Flask, render_template, Response, send_file
import cv2, os, pickle, csv
from datetime import datetime

app = Flask(__name__)

TRAINER_DIR = "trainer"
MODEL_PATH = os.path.join(TRAINER_DIR, "trainer.yml")
LABELS_PATH = os.path.join(TRAINER_DIR, "labels.pickle")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

recognizer = None
label_map = {}
if os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)
    with open(LABELS_PATH, "rb") as f:
        label_map = pickle.load(f)

camera = cv2.VideoCapture(0)

def generate_frames():
    marked = set()
    THRESHOLD = 70.0  # lower = stricter recognition
    while True:
        success, frame = camera.read()
        if not success:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
        for (x,y,w,h) in faces:
            roi = cv2.resize(gray[y:y+h, x:x+w], (200,200))
            if recognizer is not None:
                label, confidence = recognizer.predict(roi)
                if confidence < THRESHOLD:
                    name = label_map.get(label, "Unknown")
                    if label not in marked:
                        now = datetime.now()
                        csv_file = f"attendance_{now.strftime('%Y%m%d')}.csv"
                        file_exists = os.path.exists(csv_file)
                        with open(csv_file, "a", newline="") as f:
                            writer = csv.writer(f)
                            if not file_exists:  # add header only once
                                writer.writerow(["ID", "Name", "Date", "Time"])
                            writer.writerow([label, name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])
                        marked.add(label)
                    color = (0,255,0)
                    cv2.putText(frame, f"{name} ({confidence:.1f})", (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                else:
                    color = (0,0,255)
                    cv2.putText(frame, f"Unknown ({confidence:.1f})", (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            else:
                color = (255,255,0)
            cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)

        ret, jpeg = cv2.imencode(".jpg", frame)
        frame_bytes = jpeg.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/download_latest")
def download_latest():
    fname = f"attendance_{datetime.now().strftime('%Y%m%d')}.csv"
    if os.path.exists(fname):
        return send_file(fname, as_attachment=True)
    return "No attendance file for today.", 404

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
