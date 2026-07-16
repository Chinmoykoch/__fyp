# Geospatial Image Pipeline (Earth Engine + React)

This project consists of a React frontend dashboard and a Python FastAPI backend that interfaces with Google Earth Engine to fetch and download ML-ready Sentinel-2 satellite imagery.

## Prerequisites
- **Node.js** (v16 or higher)
- **Python** (3.10 or higher)

---

## 1. Running the Backend (FastAPI / Earth Engine)

The backend handles authenticating with Google Earth Engine, querying satellite data, and serving imagery locally to the frontend.

1. Open a terminal and navigate to the `backend` directory:
   ```bash
   cd backend
   ```
2. Run the startup script. This script automatically activates the Python virtual environment and starts the Uvicorn server:
   ```bash
   # On Windows:
   start_backend.bat
   ```
   *(If you prefer to run it manually without the script)*:
   ```bash
   .\venv\Scripts\activate
   uvicorn main:app --host 0.0.0.0 --port 5000 --reload
   ```
3. The backend should now be running at **http://localhost:5000**.

> **Note:** The backend uses the credentials stored in `server-credential/melodic-scarab-449316-q1-9b3b8126512a.json`. Ensure this file remains secure and is never committed to a public repository.

---

## 2. Running the Frontend (React / Vite)

The frontend is a React application that provides the interactive map dashboard for selecting an Area of Interest (AOI) and downloading the imagery.

1. Open a **new, separate terminal window** and navigate to the `frontend` directory:
   ```bash
   cd frontend
   ```
2. Install the dependencies (only required the first time):
   ```bash
   npm install
   ```
3. Start the Vite development server:
   ```bash
   npm run dev
   ```
4. Open your browser and navigate to the URL provided in the terminal (usually **http://localhost:5173**).

---

## IDE Setup (VSCode)
To avoid "Missing Import" errors in VSCode when editing the Python backend, you must tell VSCode to use the local virtual environment:
1. Open any Python file (like `backend/main.py`).
2. Press `Ctrl + Shift + P` and search for **"Python: Select Interpreter"**.
3. Click on **"Enter interpreter path..."** -> **"Find..."**
4. Navigate to `backend\venv\Scripts\python.exe` and select it.
