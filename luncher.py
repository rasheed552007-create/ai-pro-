import subprocess
import sys
import os

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

app_file = os.path.join(
    BASE_DIR,
    "app_upgraded_corrected.py"
)

subprocess.run([
    sys.executable,
    "-m",
    "streamlit",
    "run",
    app_file
])