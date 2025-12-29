# Real-Time Image-Based Attendance System

Files included:
- capture_faces.py
- train_model.py
- attendance.py
- requirements.txt

Quick steps (for VSCode):
1. Open this folder in VSCode.
2. Create and activate a Python virtual environment.
   - Windows (cmd): python -m venv venv\n  venv\\Scripts\\activate
   - Linux/macOS: python3 -m venv venv\n  source venv/bin/activate
3. Install requirements: pip install -r requirements.txt
4. Run capture_faces.py to collect images for each person.
5. Run train_model.py to train the LBPH model.
6. Run attendance.py to start real-time attendance capture.

Notes and tips:
- Use opencv-contrib-python (contains cv2.face).
- If the webcam doesn't open, try changing VideoCapture(0) to (1) or check permissions.
- Tune THRESHOLD in attendance.py (try values between 50 and 100).
- Check PPT for Project details and Outputs.