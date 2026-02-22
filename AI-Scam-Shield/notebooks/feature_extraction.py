import os
import librosa
import numpy as np
from tqdm import tqdm

print("🔥 AUGMENTATION VERSION RUNNING 🔥")

REAL_PATH = r"C:\3rdyear\VHACK\AI-Scam-Shield\datasets\real_audio"
FAKE_PATH = r"C:\3rdyear\VHACK\AI-Scam-Shield\datasets\fake_audio"

SUPPORTED_FORMATS = (".wav", ".flac", ".mp3", ".m4a", ".aac")

X = []
y = []

def extract_features(audio, sr):

    max_len = 2 * 16000
    if len(audio) < max_len:
        audio = np.pad(audio, (0, max_len - len(audio)))
    else:
        audio = audio[:max_len]

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
    contrast_mean = np.mean(contrast, axis=1)

    zcr = librosa.feature.zero_crossing_rate(audio)
    zcr_mean = np.mean(zcr)

    features = np.hstack([
        mfcc_mean,
        mfcc_std,
        chroma_mean,
        contrast_mean,
        zcr_mean
    ])

    return features


def add_noise(audio):
    noise = 0.005 * np.random.randn(len(audio))
    return audio + noise


def change_speed(audio):
    return librosa.effects.time_stretch(audio, rate=1.1)


def process_folder(folder_path, label):

    for file in tqdm(os.listdir(folder_path)):

        if file.lower().endswith(SUPPORTED_FORMATS):

            try:
                file_path = os.path.join(folder_path, file)
                audio, sr = librosa.load(file_path, sr=16000, mono=True)

                # ORIGINAL
                features = extract_features(audio, sr)
                X.append(features)
                y.append(label)

                # NOISE AUGMENTED
                noisy = add_noise(audio)
                features_noise = extract_features(noisy, sr)
                X.append(features_noise)
                y.append(label)

                # SPEED AUGMENTED
                sped = change_speed(audio)
                features_speed = extract_features(sped, sr)
                X.append(features_speed)
                y.append(label)

            except:
                continue


print("Processing REAL...")
process_folder(REAL_PATH, 0)

print("Processing FAKE...")
process_folder(FAKE_PATH, 1)

X = np.array(X)
y = np.array(y)

print("Final Shape:", X.shape)

np.save("X_features.npy", X)
np.save("y_labels.npy", y)

print("Augmented feature extraction complete.")