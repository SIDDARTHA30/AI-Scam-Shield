import numpy as np
import librosa
import joblib
import os
import subprocess
import uuid

# ==============================
# LOAD MODEL
# ==============================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_PATH = os.path.join(BASE_DIR, "models", "voice_model.pkl")

model = joblib.load(MODEL_PATH)

# ==============================
# CONVERT AUDIO TO STANDARD WAV
# ==============================

def convert_to_wav(input_path):
    output_path = f"{input_path}_{uuid.uuid4().hex}.wav"

    command = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-acodec", "pcm_s16le",   # Force standard PCM WAV
        "-ac", "1",              # Mono
        "-ar", "16000",          # 16kHz
        output_path
    ]

    result = subprocess.run(command, capture_output=True, text=True)

    if result.returncode != 0:
        print("FFmpeg error:")
        print(result.stderr)
        return None

    return output_path


# ==============================
# FEATURE EXTRACTION (100 FEATURES)
# ==============================

def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=16000, mono=True)

        # Ensure exactly 2 seconds
        max_len = 2 * 16000
        if len(audio) < max_len:
            audio = np.pad(audio, (0, max_len - len(audio)))
        else:
            audio = audio[:max_len]

        # MFCC
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)

        # Chroma
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)

        # Spectral Contrast
        contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
        contrast_mean = np.mean(contrast, axis=1)

        # Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(audio)
        zcr_mean = np.mean(zcr)

        # Combine all features
        features = np.hstack([
            mfcc_mean,
            mfcc_std,
            chroma_mean,
            contrast_mean,
            zcr_mean
        ])

        return features.reshape(1, -1)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return None


# ==============================
# PREDICTION
# ==============================

def predict_voice(file_path):

    # Convert uploaded file
    converted_path = convert_to_wav(file_path)

    if converted_path is None or not os.path.exists(converted_path):
        return {"error": "Audio conversion failed"}

    # Extract features
    features = extract_features(converted_path)

    # Delete temporary converted file
    try:
        os.remove(converted_path)
    except:
        pass

    if features is None:
        return {"error": "Feature extraction failed"}

    # Ensure feature size matches model
    if features.shape[1] != model.n_features_in_:
        return {"error": f"Feature mismatch: Model expects {model.n_features_in_}, got {features.shape[1]}"}

    # Predict
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]
    confidence = float(max(probability))

    if prediction == 1:
        return {
            "result": "FAKE (Deepfake Voice)",
            "confidence": round(confidence * 100, 2)
        }
    else:
        return {
            "result": "REAL Voice",
            "confidence": round(confidence * 100, 2)
        }