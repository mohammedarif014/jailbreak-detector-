"""
Trains the ML layer of the jailbreak detector and saves it to models/model.joblib.

Usage:
    python train.py
"""

from detector.ml_model import train_model

if __name__ == "__main__":
    train_model()
