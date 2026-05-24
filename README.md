# Application Supporting Visually Impaired People on Vuzix M400 Glasses 🕶️🎙️

![Android](https://img.shields.io/badge/Android-Kotlin-success?logo=android)
![Hardware](https://img.shields.io/badge/Hardware-Vuzix_M400-blue)
![Backend](https://img.shields.io/badge/Backend-Python-yellow?logo=python)
![AI/CV](https://img.shields.io/badge/AI-Computer_Vision-ff69b4)

An end-to-end assistive technology solution designed to empower visually impaired individuals to navigate their surroundings and interact with objects independently. The system utilizes **Vuzix M400 Smart Glasses** to capture real-time visual data, which is processed by a dedicated Python-based AI backend to provide immediate, natural-language auditory feedback.

---

## 🌟 System Architecture

The project follows a distributed client-server architecture to ensure low-latency processing and battery efficiency on the wearable device:
1. **Client App (`/App`):** A native Android application written in Kotlin, specifically optimized for the Vuzix M400 head-mounted display. It handles camera stream capturing, hardware-accelerated image processing (YUV to RGB), and asynchronous HTTP communication.
2. **AI Server (`/Server`):** A high-performance Python backend server that receives image streams, executes computer vision models (e.g., Vietnamese currency recognition, object detection), and returns actionable textual results to the glasses for speech synthesis.

---

## 📁 Repository Structure

```text
Application_For_Impaired_Peoples/
│
├── App/                    # Native Android Project (Client)
│   ├── build.gradle.kts    # Gradle build configurations
│   └── src/main/java/com/example/vuzix_m400_glasses/
│       ├── MainActivity.kt      # Main entry point & Camera setup
│       ├── AppPipeline.kt       # Real-time frame streaming pipeline
│       ├── AppModeScreen.kt     # UI for mode selection & interaction
│       └── YuvToRgbConverter.kt # Hardware-accelerated image conversion
│
├── Server/                 # AI Processing Backend Server
│   ├── vassist_server.py   # Main Flask/FastAPI routing engine
│   ├── money_server.py     # Currency recognition logic
│   └── requirements.txt    # Python library dependencies
│
├── assets/                 # Demonstration images 
│
└── README.md               # Project documentation

```

---

## ✨ Key Features

* **Hardware-Accelerated Video Pipeline:** Uses a custom `YuvToRgbConverter` to extract and process camera frames with minimal latency, which is critical for real-time wearable assistive devices.
* **Asynchronous Communication:** Built with Kotlin Coroutines to ensure a smooth, responsive UI and uninterrupted camera preview during server-side AI processing.
* **Multi-Mode Recognition:** Supports switching between different AI models (e.g., General Object Detection vs. Currency Recognition) directly via the glasses' touchpad/gesture-based interface.
* **Accessibility-First Design:** Seamlessly translates complex AI inference results into text-to-speech (TTS) voice commands to safely and accurately guide the user.

---

## ⚙️ Installation & Deployment

### 1. Setting up the Backend Server

Requires Python 3.8+

```bash
cd Server
pip install -r requirements.txt
python vassist_server.py

```

*(Note: Ensure your server is accessible via your local network or a public IP).*

### 2. Building the Smart Glasses App

1. Open the `/App` folder using **Android Studio**.
2. Connect your **Vuzix M400** to your computer via USB-C (ensure Developer Options and USB Debugging are enabled).
3. Update the `SERVER_URL` or API endpoint in `AppPipeline.kt` to match your Python server's IP address (e.g., `http://192.168.x.x:5000/predict`).
4. Click **Run** to build and deploy the APK directly to the Vuzix device.

---

## 📸 Real-World System Demonstrations
<img width="2094" height="1149" alt="currency_demo" src="https://github.com/user-attachments/assets/820e910d-8626-4fad-89de-5c24175b7eff" />
<img width="629" height="392" alt="safety_mode" src="https://github.com/user-attachments/assets/cc89f27c-762a-4f55-98e3-ef41f0fd16ed" />

---

## 🔜 Future Roadmap

* [ ] Optimize model inference using **TensorRT/ONNX** for ultra-low latency.
* [ ] Implement lightweight on-device inference for basic features to operate entirely offline.
* [ ] Add support for multi-language text-to-speech customization and voice command navigation.

---

*Developed as an assistive technology initiative to bridge the gap between computer vision and human accessibility.*

```
