import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = "spotify.csv"
TOP_K = 6

FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "liveness",
    "tempo",
    "loudness"
]


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("Loading Spotify dataset...")

df = pd.read_csv(DATASET_PATH)

print(f"Dataset loaded: {len(df)} songs")


# Check required columns
missing_columns = [col for col in FEATURES if col not in df.columns]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# Remove rows with missing feature values
df = df.dropna(subset=FEATURES).reset_index(drop=True)

print(f"Songs after cleaning: {len(df)}")


# ============================================================
# 2. PREPARE MUSIC FEATURES
# ============================================================

X = df[FEATURES].astype(float)


print("\nFeature matrix:")
print(X.shape)


# ============================================================
# 3. STANDARDIZE FEATURES
# ============================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


print("Features standardized.")


# ============================================================
# 4. BUILD KNN
# ============================================================

knn = NearestNeighbors(
    n_neighbors=TOP_K,
    metric="euclidean"
)

knn.fit(X_scaled)

print("KNN model ready.")


# ============================================================
# 5. CREATE A TARGET MUSIC PROFILE
# ============================================================

# Example:
# energetic + happy + danceable music

target_features = {
    "danceability": 0.75,
    "energy": 0.80,
    "valence": 0.75,
    "acousticness": 0.15,
    "instrumentalness": 0.05,
    "speechiness": 0.08,
    "liveness": 0.20,
    "tempo": 120.0,
    "loudness": -5.0
}


# Convert dictionary into feature vector
target_vector = pd.DataFrame(
    [[target_features[feature] for feature in FEATURES]],
    columns=FEATURES
)

# IMPORTANT:
# The target must be scaled using the SAME scaler
# that was fitted on the Spotify dataset.

target_scaled = scaler.transform(target_vector)


# ============================================================
# 6. FIND CLOSEST SONGS
# ============================================================

distances, indices = knn.kneighbors(
    target_scaled,
    n_neighbors=TOP_K
)


print("\n" + "=" * 60)
print("RECOMMENDED SONGS")
print("=" * 60)


recommended_tracks = set()
rank = 1

for index, distance in zip(indices[0], distances[0]):

    song = df.iloc[index]

    # Avoid duplicate song names
    track_name = song["track_name"]

    if track_name in recommended_tracks:
        continue

    recommended_tracks.add(track_name)

    print(f"\n{rank}. {track_name}")
    print(f"   Artist: {song['artists']}")
    print(f"   Genre: {song['track_genre']}")
    print(f"   Distance: {distance:.4f}")

    print(
        f"   Energy: {song['energy']:.3f} | "
        f"Danceability: {song['danceability']:.3f} | "
        f"Valence: {song['valence']:.3f} | "
        f"Tempo: {song['tempo']:.1f}"
    )

    rank += 1

    if rank > 6:
        break


# ============================================================
# 7. DISPLAY RECOMMENDATIONS
# ============================================================

print("\n" + "=" * 60)
print("RECOMMENDED SONGS")
print("=" * 60)

for rank, (index, distance) in enumerate(
    zip(indices[0], distances[0]),
    start=1
):

    song = df.iloc[index]

    print(
        f"\n{rank}. {song['track_name']}"
    )

    print(
        f"   Artist: {song['artists']}"
    )

    print(
        f"   Genre: {song['track_genre']}"
    )

    print(
        f"   Distance: {distance:.4f}"
    )

    print(
        f"   Energy: {song['energy']:.3f} | "
        f"Danceability: {song['danceability']:.3f} | "
        f"Valence: {song['valence']:.3f} | "
        f"Tempo: {song['tempo']:.1f}"
    )