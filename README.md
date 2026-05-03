# 📸 Real-Time Image-Based Attendance System

A smart attendance management system that uses face recognition and computer vision to automatically mark attendance in real time, reducing manual work and preventing proxy attendance.

---

## 🚀 Features

### Core Functionality

- **Automatic Attendance**: Marks attendance using live camera input.
- **Face Detection**: Detects faces in real time using Haar Cascade.
- **Face Recognition**: Identifies registered users accurately.
- **Attendance Logging**: Stores name, ID, date, and time digitally.

### Advanced Capabilities

- **Real-Time Processing**: Live video stream recognition.
- **Secure System**: Prevents fake and proxy attendance.
- **Data Storage**: Attendance stored in CSV/database format.
- **Web Interface**: Simple and user-friendly UI.

### 💡Technical Highlights

- **Computer Vision**: OpenCV-based image processing.
- **Machine Learning**: LBPH Face Recognizer.
- **Web Framework**: Flask for backend integration.
- **Efficiency**: Fast and accurate face recognition.
- **Error Handling**: Handles unknown faces and camera errors.

## 📁 Project Structure

```
├── dataset/                # Stored facial images
├── trainer/                # Trained face recognition model
├── static/                 # CSS and assets
├── templates/              # HTML templates
├── attendance.csv          # Attendance records
├── app.py                  # Main Flask application
├── train.py                # Model training script
├── detect.py               # Face detection & recognition
├── haarcascade.xml         # Haar Cascade classifier
└── README.md               # Project documentation
```
---

## 🛠️ Getting Started

### Prerequisites

- Python 3.8 or higher
- OpenCV
- Flask
- NumPy
- Webcam

---

## 🧠 System Workflow

1. Capture face images and create a dataset.
2. Train the face recognition model.
3. Start the live camera feed.
4. Detect and recognize faces in real time.
5. Automatically mark attendance.

## 🧮 Technologies Used

- Python
- OpenCV 
- Flask
- NumPy
- Haar Cascade
- LBPH Algorithm

---

## 🎨 Design Features

- User Interface.
- Simple and intuitive web layout.
- Live camera display.
- Attendance record visualization.
- Performance.
- Real-time recognition.
- Optimized image processing.
- Lightweight and fast execution.

---

## 🧪 Testing & Validation

- Accurate face recognition under different lighting.
- Unknown face detection.
- Duplicate attendance prevention.
- Camera error handling.

---

## 🌐 Applications

- Colleges and universities.
- Schools and training institutes.
- Offices and organizations.
- Secure access control systems.

---

## 🔮 Future Enhancements

- Cloud database integration.
- Mobile application support.
- Mask detection support.
- Multiple camera support.
- AI-based face recognition models.

---

## 📞 Support

For questions, issues, or contributions:
1. Check existing documentation.
2. Search for similar issues.
3. Create detailed bug reports or feature requests.
4. Contact us via email✉: nlokithareddy226@gmail.com, thiruveedhulavenkatasudheer8@gmail.com, anilarayapati@gmail.com, manognanandipati7511@gmail.com.

---

## Notes and tips:
- Use opencv-contrib-python (contains cv2.face).
- If the webcam doesn't open, try changing VideoCapture(0) to (1) or check permissions.
- Tune THRESHOLD in attendance.py (try values between 50 and 100).
- Check PPT for Project details and Outputs.
---
