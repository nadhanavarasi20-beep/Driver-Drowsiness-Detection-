# Driver Drowsiness Detection System - Quick Start Guide

A real-time driver drowsiness and fatigue detection application built with **FastAPI** (Python backend), **Google MediaPipe Face Mesh / Landmarker**, and **HTML5/CSS3/JavaScript** with **WebSockets**.

---

## 🛠️ Prerequisites

- **Python**: Version 3.10, 3.11, or 3.12 installed on your system.
- **Webcam**: A working webcam connected to your device.
- **Browser**: Modern web browser (Google Chrome, Microsoft Edge, Brave, or Mozilla Firefox).

---

## 🚀 How to Setup and Run the Project

Follow these step-by-step instructions to run the application on your computer:

### Step 1: Open Terminal / PowerShell

Open PowerShell or Command Prompt and navigate to the project root directory:

```powershell
cd d:\Personal_Files\teja_sai_kalepalli\smart_bridge_project_files\DDD
```

---

### Step 2: Create & Activate Virtual Environment

1. **Create the Python virtual environment**:
   ```powershell
   python -m venv venv
   ```

2. **Activate the virtual environment**:
   - On **Windows (PowerShell)**:
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - On **Windows (CMD)**:
     ```cmd
     venv\Scripts\activate.bat
     ```
   - On **Linux / macOS**:
     ```bash
     source venv/bin/activate
     ```

   *(You will see `(venv)` at the beginning of your terminal prompt).*

---

### Step 3: Install Required Dependencies

Install all necessary Python libraries from `requirements.txt`:

```powershell
pip install -r requirements.txt
```

---

### Step 4: Run the FastAPI Application Server

Start the FastAPI server using `main.py`:

```powershell
python main.py
```

Upon starting, you will see server output similar to:
```text
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process using StatReload
INFO:     Application startup complete.
```

---

### Step 5: Open the Application in Browser

1. Open your web browser and navigate to:
   👉 **`http://127.0.0.1:8000`**

2. Click the **Start Monitoring** button.

3. **Grant Camera Permissions**: Allow the browser to access your webcam when prompted.

---

## 🎮 Features & How to Use

- **Start Monitoring**: Initializes camera feed & WebSocket connection for real-time drowsiness processing.
- **Stop Monitoring**: Safely releases webcam stream and closes WebSocket connection.
- **Reset Stats**: Resets blink count, yawn count, and closed-eye frame counters back to 0.
- **Audio Alert Alarm Toggle**: Enables/disables synthetic alarm sound when drowsiness is detected.
- **Overlay Face Mesh Toggle**: Toggles green/red facial landmark dots over the live video stream.
- **Drowsiness Alert**: Triggers a loud alarm beep and flashing red alert overlay if eyes remain closed for ~12 consecutive frames (`EAR < 0.22`).

---

## 📁 Project Directory Structure

```
DDD/
├── drowsiness_detector.py # MediaPipe Face Landmarker & EAR/MAR math algorithms
├── main.py                # FastAPI entry point, WebSocket handler & HTTP routes
├── requirements.txt       # Project Python package dependencies
├── README.md              # Project documentation
├── static/
│   ├── css/
│   │   └── style.css      # Dark mode UI styling
│   └── js/
│       └── app.js         # Webcam video capture, WebSockets, canvas overlay & Web Audio synth
└── templates/
    └── index.html         # Main dashboard HTML template
```

---

## 🛑 How to Stop the Application Server

To stop the running FastAPI server, press **`Ctrl + C`** in your terminal window.
