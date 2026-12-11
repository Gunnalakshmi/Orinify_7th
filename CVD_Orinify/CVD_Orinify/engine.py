import os
from datetime import datetime
import moviepy
from moviepy import VideoFileClip
import cv2
import numpy as np
import pandas as pd
import requests
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

SPOTIFY_DATASET = "spotify.csv"

# Put your fine-tuned YOLO model here
SCENE_MODEL_PATH = "models/scene_model.pt"

# Pretrained YOLO model for detecting people
# YOLO will download it automatically the first time.
PERSON_MODEL_PATH = "yolo11n.pt"

TOP_K = 20

# Spotify features used by KNN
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
# 1. LOAD SPOTIFY DATASET
# ============================================================

def load_spotify_dataset():

    print("Loading Spotify dataset...")

    df = pd.read_csv(SPOTIFY_DATASET)

    print(f"Dataset loaded: {len(df)} songs")

    # Make sure required columns exist
    missing = [feature for feature in FEATURES if feature not in df.columns]

    if missing:
        raise ValueError(
            f"Missing Spotify columns: {missing}"
        )

    # Remove rows with missing feature values
    df = df.dropna(subset=FEATURES).reset_index(drop=True)

    return df


# ============================================================
# 2. BUILD KNN MODEL
# ============================================================

def build_knn(df):

    print("Building KNN recommender...")

    scaler = StandardScaler()

    X = scaler.fit_transform(
        df[FEATURES]
    )

    knn = NearestNeighbors(
        n_neighbors=TOP_K,
        metric="euclidean"
    )

    knn.fit(X)

    return knn, scaler


# ============================================================
# 3. LOAD YOLO MODELS
# ============================================================

def load_models():

    print("\nLoading YOLO models...")

    # Person detector
    person_model = YOLO(PERSON_MODEL_PATH)

    # Fine-tuned scene detector
    scene_model = None

    if os.path.exists(SCENE_MODEL_PATH):

        print(
            f"Loading fine-tuned scene model: "
            f"{SCENE_MODEL_PATH}"
        )

        scene_model = YOLO(SCENE_MODEL_PATH)

    else:

        print(
            "Fine-tuned scene model not found."
        )

        print(
            "Using dummy scene detector."
        )

    return scene_model, person_model


# ============================================================
# 4. SCENE DETECTION
# ============================================================

def detect_scene(frame, scene_model=None):

    # --------------------------------------------------------
    # TEMPORARY DUMMY DETECTOR
    # --------------------------------------------------------

    if scene_model is None:

        return "cafe"

    # --------------------------------------------------------
    # REAL FINE-TUNED YOLO MODEL
    # --------------------------------------------------------

    results = scene_model(frame, verbose=False)

    result = results[0]

    if result.probs is not None:

        class_id = result.probs.top1

        scene_name = result.names[class_id]

        return scene_name

    return "unknown"


# ============================================================
# 5. PERSON DETECTION + CROWD DENSITY
# ============================================================

def detect_people(frame, person_model):

    results = person_model(
        frame,
        verbose=False
    )

    result = results[0]

    people_count = 0
    total_person_area = 0

    frame_height, frame_width = frame.shape[:2]

    frame_area = frame_width * frame_height

    # COCO class 0 = person
    if result.boxes is not None:

        for box, cls in zip(
            result.boxes.xyxy,
            result.boxes.cls
        ):

            if int(cls) != 0:
                continue

            people_count += 1

            x1, y1, x2, y2 = box.cpu().numpy()

            person_width = max(0, x2 - x1)
            person_height = max(0, y2 - y1)

            person_area = (
                person_width *
                person_height
            )

            total_person_area += person_area

    # Approximate visual occupancy
    occupancy = (
        total_person_area / frame_area
        if frame_area > 0
        else 0
    )

    # Simple crowd-density score
    # This is intentionally basic for V1.
    density_from_count = min(
        people_count / 30,
        1.0
    )

    crowd_density = (
        0.7 * density_from_count +
        0.3 * min(occupancy * 3, 1.0)
    )

    return {
        "people_count": people_count,
        "occupancy": occupancy,
        "crowd_density": crowd_density
    }


# ============================================================
# 6. TIME
# ============================================================

def get_time_context():

    now = datetime.now()

    hour = now.hour

    if 6 <= hour < 10:
        period = "morning"

    elif 10 <= hour < 17:
        period = "day"

    elif 17 <= hour < 21:
        period = "evening"

    elif 21 <= hour or hour < 2:
        period = "night"

    else:
        period = "late_night"

    return {
        "hour": hour,
        "minute": now.minute,
        "period": period
    }


# ============================================================
# 7. WEATHER
# ============================================================

def get_weather(latitude, longitude):

    """
    Uses Open-Meteo.

    No API key is required.

    Example:
        latitude = 28.6139
        longitude = 77.2090
    """

    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={latitude}"
        f"&longitude={longitude}"
        "&current=temperature_2m,"
        "relative_humidity_2m,"
        "precipitation,"
        "weather_code"
    )

    try:

        response = requests.get(
            url,
            timeout=5
        )

        response.raise_for_status()

        data = response.json()

        current = data["current"]

        return {
            "temperature": current[
                "temperature_2m"
            ],

            "humidity": current[
                "relative_humidity_2m"
            ],

            "precipitation": current[
                "precipitation"
            ],

            "weather_code": current[
                "weather_code"
            ]
        }

    except Exception as e:

        print(
            f"Weather API error: {e}"
        )

        return {
            "temperature": None,
            "humidity": None,
            "precipitation": None,
            "weather_code": None
        }


# ============================================================
# 8. AUDIO RMS
# ============================================================

def calculate_audio_rms(audio_chunk):

    """
    audio_chunk should contain audio samples.

    For now, this function simply expects
    a NumPy array.
    """

    if audio_chunk is None:
        return 0.0

    audio_chunk = np.asarray(
        audio_chunk,
        dtype=np.float32
    )

    if len(audio_chunk) == 0:
        return 0.0

    rms = np.sqrt(
        np.mean(
            np.square(audio_chunk)
        )
    )

    # Normalize approximately to 0-1
    normalized_rms = min(
        rms,
        1.0
    )

    return float(normalized_rms)

def extract_audio_rms_from_video(video_path):
    """
    Extract audio from a video and calculate its RMS intensity.

    Returns:
        float: normalized RMS audio intensity between 0 and 1
    """

    try:
        video = VideoFileClip(video_path)

        if video.audio is None:
            print("No audio track found in video.")
            video.close()
            return 0.0

        # Extract audio as numpy array
        audio = video.audio.to_soundarray(fps=22050)

        video.close()

        if audio.size == 0:
            return 0.0

        # Convert stereo audio to mono
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Calculate RMS
        rms = np.sqrt(np.mean(audio ** 2))

        # Normalize approximately to 0-1
        normalized_rms = min(float(rms), 1.0)

        return normalized_rms

    except Exception as e:
        print(f"Audio extraction error: {e}")
        return 0.0

# ============================================================
# 9. CONTEXT → MUSIC FEATURES
# ============================================================

def context_to_music_features(context):

    """
    Converts environment/context information
    into a target Spotify feature vector.

    V1 is rule-based.

    Later you can replace this with:
        - learned mapping
        - regression
        - neural network
        - more sophisticated scoring
    """

    # --------------------------------------------------------
    # Starting/default values
    # --------------------------------------------------------

    features = {

        "danceability": 0.50,

        "energy": 0.50,

        "valence": 0.50,

        "acousticness": 0.40,

        "instrumentalness": 0.20,

        "speechiness": 0.10,

        "liveness": 0.20,

        "tempo": 110.0,

        "loudness": -10.0
    }

    scene = context["scene"]

    people_count = context[
        "people_count"
    ]

    crowd_density = context[
        "crowd_density"
    ]

    time_period = context[
        "time"]["period"
    ]

    weather = context[
        "weather"
    ]

    audio_rms = context[
        "audio_rms"
    ]

    # ========================================================
    # SCENE
    # ========================================================

    if scene == "party":

        features["energy"] += 0.25

        features["danceability"] += 0.25

        features["valence"] += 0.15

        features["tempo"] += 10


    elif scene == "concert":

        features["energy"] += 0.30

        features["danceability"] += 0.15

        features["liveness"] += 0.30

        features["tempo"] += 12


    elif scene == "gym":

        features["energy"] += 0.30

        features["danceability"] += 0.20

        features["tempo"] += 15


    elif scene == "park":

        features["energy"] -= 0.10

        features["acousticness"] += 0.15

        features["tempo"] -= 10


    elif scene == "office":

        features["energy"] -= 0.15

        features["speechiness"] += 0.05

        features["tempo"] -= 10


    elif scene == "classroom":

        features["energy"] -= 0.20

        features["speechiness"] -= 0.03

        features["tempo"] -= 15


    # ========================================================
    # CROWD
    # ========================================================

    crowd_density = min(
        max(crowd_density, 0),
        1
    )

    features["energy"] += (
        crowd_density * 0.15
    )

    features["danceability"] += (
        crowd_density * 0.10
    )

    features["liveness"] += (
        crowd_density * 0.15
    )


    # ========================================================
    # PEOPLE COUNT
    # ========================================================

    if people_count <= 2:

        features["energy"] -= 0.05

        features["acousticness"] += 0.05

    elif people_count >= 20:

        features["energy"] += 0.10

        features["danceability"] += 0.10


    # ========================================================
    # TIME
    # ========================================================

    if time_period == "morning":

        features["energy"] += 0.05

        features["valence"] += 0.10

        features["tempo"] += 5


    elif time_period == "evening":

        features["valence"] += 0.05


    elif time_period == "night":

        features["energy"] += 0.05

        features["danceability"] += 0.05

        features["tempo"] += 5


    elif time_period == "late_night":

        features["energy"] -= 0.10

        features["acousticness"] += 0.10

        features["tempo"] -= 10


    # ========================================================
    # WEATHER
    # ========================================================

    if weather["precipitation"] is not None:

        if weather["precipitation"] > 0:

            features["acousticness"] += 0.10

            features["energy"] -= 0.05

            features["valence"] -= 0.05


    # ========================================================
    # CURRENT AUDIO LEVEL
    # ========================================================

    features["energy"] += (
        audio_rms * 0.15
    )

    features["loudness"] += (
        audio_rms * 5
    )


    # ========================================================
    # CLAMP VALUES
    # ========================================================

    bounded_features = {}

    for feature, value in features.items():

        if feature == "tempo":

            value = max(
                50,
                min(value, 200)
            )

        elif feature == "loudness":

            value = max(
                -30,
                min(value, 0)
            )

        else:

            value = max(
                0,
                min(value, 1)
            )

        bounded_features[
            feature
        ] = value

    return bounded_features


# ============================================================
# 10. RECOMMEND SONGS
# ============================================================

def recommend_songs(
    target_features,
    df,
    knn,
    scaler
):

    target_vector = np.array([[
        target_features[feature]
        for feature in FEATURES
    ]])

    target_scaled = scaler.transform(
        target_vector
    )

    distances, indices = knn.kneighbors(
        target_scaled,
        n_neighbors=TOP_K
    )

    # Keep only unique track names so the same song is not
    # recommended multiple times under different genres.
    recommendations = []
    seen_tracks = set()

    for index, distance in zip(indices[0], distances[0]):
        track_name = df.iloc[index]["track_name"]

        if track_name in seen_tracks:
            continue

        seen_tracks.add(track_name)

        song = df.iloc[index].copy()
        song["distance"] = distance
        recommendations.append(song)

        if len(recommendations) == 6:
            break

    return pd.DataFrame(recommendations)


# ============================================================
# 11. TRANSITION PLANNER
# ============================================================

def create_transition(
    current_features,
    target_features,
    steps=5
):

    """
    Creates intermediate feature vectors
    between the current song and target context.

    """

    transition = {}

    for feature in FEATURES:

        transition[feature] = np.linspace(
            current_features[feature],
            target_features[feature],
            steps
        )

    return transition


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print(
        "\n========================================"
    )

    print(
        " CONTEXT-AWARE MUSIC RECOMMENDER"
    )

    print(
        "========================================\n"
    )


    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    df = load_spotify_dataset()


    # --------------------------------------------------------
    # Build KNN
    # --------------------------------------------------------

    knn, scaler = build_knn(df)


    # --------------------------------------------------------
    # Load YOLO
    # --------------------------------------------------------

    scene_model, person_model = load_models()


    # --------------------------------------------------------
    # Open camera
    # --------------------------------------------------------

    print("\nChoose input source:")
    print("1. Webcam")
    print("2. Video file")

    choice = input("Enter choice (1/2): ").strip()

    if choice == "1":
        camera = cv2.VideoCapture(0)
        audio_rms = 0.50

    elif choice == "2":
        video_path = input("Enter video path: ").strip()

        if not os.path.exists(video_path):
            print(f"Video not found: {video_path}")
            return

        camera = cv2.VideoCapture(video_path)

        # Extract audio intensity once from the video
        print("Analyzing video audio...")
        audio_rms = extract_audio_rms_from_video(video_path)

        print(f"Audio RMS intensity: {audio_rms:.3f}")

    else:
        print("Invalid choice.")
        return

    if not camera.isOpened():
        print("Could not open selected input.")
        return


    while True:

        ret, frame = camera.read()

        if not ret:

            print(
                "Could not read frame."
            )

            break


        # ====================================================
        # VIDEO CONTEXT
        # ====================================================

        scene = detect_scene(
            frame,
            scene_model
        )

        people_data = detect_people(
            frame,
            person_model
        )


        # ====================================================
        # TIME
        # ====================================================

        time_data = get_time_context()


        # ====================================================
        # WEATHER
        # ====================================================

        # Delhi example coordinates.
        # Replace these later with your desired location.

        weather = get_weather(
            latitude=28.6139,
            longitude=77.2090
        )


        # ====================================================
        # AUDIO
        # ====================================================

    


        # ====================================================
        # BUILD CONTEXT
        # ====================================================

        context = {

            "scene": scene,

            "people_count":
                people_data[
                    "people_count"
                ],

            "occupancy":
                people_data[
                    "occupancy"
                ],

            "crowd_density":
                people_data[
                    "crowd_density"
                ],

            "time":
                time_data,

            "weather":
                weather,

            "audio_rms":
                audio_rms
        }


        # ====================================================
        # CONTEXT → MUSIC FEATURES
        # ====================================================

        target_features = (
            context_to_music_features(
                context
            )
        )


        # ====================================================
        # RECOMMEND
        # ====================================================

        recommendations = recommend_songs(
            target_features,
            df,
            knn,
            scaler
        )


        # ====================================================
        # DISPLAY
        # ====================================================

        print("\n------------------------------")

        print(
            f"Scene: {scene}"
        )

        print(
            f"People: "
            f"{people_data['people_count']}"
        )

        print(
            f"Crowd density: "
            f"{people_data['crowd_density']:.2f}"
        )

        print(
            f"Time: "
            f"{time_data['period']}"
        )

        print(
            f"Audio RMS: "
            f"{audio_rms:.2f}"
        )

        print("\nTarget music features:")

        for feature, value in (
            target_features.items()
        ):

            print(
                f"{feature:18} "
                f"{value:.3f}"
            )


        print("\nRecommended songs:")

        # Change these column names if your
        # Spotify dataset uses different names.

        display_columns = []

        for column in [
            "track_name",
            "artists",
            "track_artist",
            "artist_name"
        ]:

            if column in recommendations.columns:

                display_columns.append(
                    column
                )

        display_columns.append(
            "distance"
        )

        print(
            recommendations[
                display_columns
            ].to_string(
                index=False
            )
        )


        # ====================================================
        # SHOW CAMERA
        # ====================================================

        cv2.putText(
            frame,
            f"Scene: {scene}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"People: "
            f"{people_data['people_count']}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "Context Music Recommender",
            frame
        )


        # ====================================================
        # QUIT
        # ====================================================

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()
