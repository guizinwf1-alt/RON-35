# RON-35

Personal 4-wheeled companion robot built in Python, combining local computer vision, speech recognition, neural voice synthesis, and physical actuation on consumer laptop hardware.

## Overview

RON-35 is an ongoing open-source robotics project focused on running a fully local, low-latency interactive agent inside a custom 3D-printed chassis. Instead of relying on expensive robotics compute modules or cloud APIs, the software stack is designed to fit within standard 4GB–6GB VRAM laptops (such as a Dell G15) mounted directly inside the robot's base.

## System Architecture

The codebase is structured into independent Python modules communicating over an asynchronous loop:

- **Vision (`InsightFace` / `OpenCV`)**: Real-time face detection, user identification, and head-tracking coordinates.
- **Hearing (`Faster-Whisper`)**: Local low-latency speech-to-text transcription.
- **Reasoning (`LLM + Function Calling`)**: Quantized 3B–12B local language models handling conversation and outputting structured JSON commands for physical movement.
- **Voice (`XTTS-v2` / `Edge-TTS`)**: Real-time audio response generation with interruption support.
- **Actuation (`ESP32` Serial Bridge)**: 4-wheel differential drive motor control and neck/arm PWM servo actuation (in progress).

## Hardware & 3D Chassis

- **Compute**: Standard 15.6" laptop motherboard and battery integrated into the lower rover bay (`400 x 285 mm` footprint).
- **Enclosure**: Multi-part 3D-printable shell (`.STL` / `.GLB`) split into articulated head, upper torso, arms, 4-wheel base, and rear service hatch.

## Status

- [x] Core Python pipeline (STT, Vision, local LLM loop, TTS)
- [x] 3D-printable 4-wheel rover chassis and upper bust geometry
- [ ] ESP32 serial protocol for wheel motors and neck servos
- [ ] STL files and wiring diagram upload
- [ ] ## Quick Start

1. **Clone the repository and create a virtual environment:**
   ```bash
   git clone https://github.com/guizinwf1-alt/RON-35.git
   cd RON-35
   python -m venv venv
   venv\Scripts\activate
   ```

2. **Install all Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Build the local LLM model on your GPU (via Ollama):**
   ```bash
   ollama pull qwen2.5:3b
   ollama pull nomic-embed-text
   ollama create ron35 -f Modelfile
   ```

4. **Run RON-35:**
   ```bash
   python ron_cerebro.py
   ```
   

## License

MIT

