import os
import io
import json
import base64
import random
import urllib.parse
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from PIL import Image
import timm
import cv2

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except Exception:
    HAS_YOLO = False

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

SCENE_MAPPINGS = {
    # Energetic / Party / Nightlife
    "bar": {"energy": 0.25, "danceability": 0.22, "valence": 0.18, "tempo": 12, "loudness": 3.0, "acousticness": -0.15},
    "casino": {"energy": 0.22, "danceability": 0.20, "valence": 0.12, "tempo": 10, "loudness": 2.5, "acousticness": -0.10},
    "bowling": {"energy": 0.20, "danceability": 0.18, "valence": 0.15, "tempo": 8, "loudness": 2.0},
    "gameroom": {"energy": 0.22, "danceability": 0.20, "valence": 0.15, "tempo": 10, "instrumentalness": 0.10},
    "concert_hall": {"energy": 0.28, "danceability": 0.15, "liveness": 0.35, "tempo": 12, "loudness": 4.0},
    "auditorium": {"energy": 0.10, "speechiness": 0.15, "liveness": 0.25, "instrumentalness": 0.10},

    # Fitness / Physical
    "gym": {"energy": 0.32, "danceability": 0.22, "tempo": 18, "acousticness": -0.25, "valence": 0.12, "loudness": 3.5},
    "poolinside": {"energy": 0.20, "danceability": 0.15, "tempo": 10, "valence": 0.15, "acousticness": -0.10},
    "locker_room": {"energy": 0.12, "danceability": 0.10, "tempo": 5},

    # Social / Dining / Cafe
    "bakery": {"energy": -0.05, "valence": 0.15, "acousticness": 0.25, "tempo": -5, "danceability": 0.05},
    "deli": {"energy": 0.05, "valence": 0.10, "acousticness": 0.15, "tempo": 0},
    "buffet": {"energy": 0.10, "valence": 0.10, "danceability": 0.08, "tempo": 5},
    "fastfood_restaurant": {"energy": 0.15, "danceability": 0.12, "tempo": 8, "valence": 0.10},
    "restaurant": {"energy": -0.05, "valence": 0.15, "acousticness": 0.22, "tempo": -5, "instrumentalness": 0.15},
    "restaurant_kitchen": {"energy": 0.18, "tempo": 10, "loudness": 2.0},
    "kitchen": {"energy": 0.08, "valence": 0.12, "acousticness": 0.12, "tempo": 4},
    "winecellar": {"energy": -0.18, "valence": 0.05, "acousticness": 0.35, "instrumentalness": 0.28, "tempo": -12},
    "pantry": {"energy": -0.05, "acousticness": 0.10},

    # Study / Work / Focus / Quiet
    "library": {"energy": -0.30, "acousticness": 0.35, "instrumentalness": 0.40, "speechiness": -0.05, "tempo": -20, "loudness": -5.0},
    "bookstore": {"energy": -0.18, "acousticness": 0.30, "instrumentalness": 0.25, "valence": 0.10, "tempo": -12},
    "classroom": {"energy": -0.20, "acousticness": 0.20, "speechiness": 0.05, "instrumentalness": 0.20, "tempo": -15},
    "kindergarden": {"energy": 0.15, "valence": 0.25, "danceability": 0.20, "tempo": 10},
    "computerroom": {"energy": -0.15, "instrumentalness": 0.35, "acousticness": 0.15, "tempo": -10},
    "laboratorywet": {"energy": -0.15, "instrumentalness": 0.30, "tempo": -10},
    "office": {"energy": -0.15, "instrumentalness": 0.25, "speechiness": 0.04, "tempo": -10, "acousticness": 0.15},
    "meeting_room": {"energy": -0.10, "speechiness": 0.10, "instrumentalness": 0.15, "tempo": -8},

    # Rest / Domestic / Cozy
    "bedroom": {"energy": -0.28, "acousticness": 0.38, "valence": 0.05, "tempo": -18, "loudness": -4.0, "danceability": -0.10},
    "livingroom": {"energy": -0.12, "acousticness": 0.25, "valence": 0.12, "tempo": -8, "danceability": 0.05},
    "children_room": {"energy": 0.10, "valence": 0.20, "acousticness": 0.15, "tempo": 5},
    "bathroom": {"energy": -0.10, "acousticness": 0.20, "tempo": -5},
    "closet": {"energy": -0.15, "acousticness": 0.20, "tempo": -10},

    # Arts / Cultural / Contemplative
    "artstudio": {"energy": -0.10, "acousticness": 0.28, "instrumentalness": 0.35, "valence": 0.10, "tempo": -8},
    "museum": {"energy": -0.22, "acousticness": 0.35, "instrumentalness": 0.38, "tempo": -15, "loudness": -3.5},
    "church_inside": {"energy": -0.25, "acousticness": 0.45, "instrumentalness": 0.40, "tempo": -20, "valence": 0.05},
    "cloister": {"energy": -0.28, "acousticness": 0.45, "instrumentalness": 0.45, "tempo": -22},
    "studiomusic": {"energy": 0.15, "danceability": 0.15, "valence": 0.12, "loudness": 2.0},

    # Transit / Public
    "airport_inside": {"energy": -0.05, "acousticness": 0.15, "instrumentalness": 0.25, "tempo": -5},
    "trainstation": {"energy": 0.08, "instrumentalness": 0.18, "tempo": 5},
    "inside_bus": {"energy": -0.05, "acousticness": 0.18, "instrumentalness": 0.20, "tempo": -5},
    "inside_subway": {"energy": 0.10, "instrumentalness": 0.22, "tempo": 8},
    "subway": {"energy": 0.10, "instrumentalness": 0.20, "tempo": 8},
    "corridor": {"energy": -0.05, "instrumentalness": 0.15, "tempo": -5},
    "elevator": {"energy": -0.10, "instrumentalness": 0.25, "tempo": -10},
    "lobby": {"energy": -0.08, "acousticness": 0.20, "instrumentalness": 0.22, "tempo": -8},
    "waitingroom": {"energy": -0.20, "acousticness": 0.28, "instrumentalness": 0.25, "tempo": -12},

    # Retail / Commercial
    "mall": {"energy": 0.12, "danceability": 0.12, "valence": 0.10, "tempo": 5},
    "clothingstore": {"energy": 0.15, "danceability": 0.18, "valence": 0.12, "tempo": 8},
    "shoeshop": {"energy": 0.12, "danceability": 0.15, "tempo": 6},
    "jewelleryshop": {"energy": -0.10, "acousticness": 0.25, "instrumentalness": 0.25, "tempo": -8},
    "toystore": {"energy": 0.18, "valence": 0.25, "danceability": 0.15, "tempo": 10},
    "grocerystore": {"energy": 0.05, "valence": 0.08, "tempo": 0},
    "florist": {"energy": -0.08, "acousticness": 0.25, "valence": 0.18, "tempo": -6},
    "hairsalon": {"energy": 0.15, "danceability": 0.15, "valence": 0.12, "tempo": 8},
    "laundromat": {"energy": 0.02, "acousticness": 0.12, "tempo": 0},
    "videostore": {"energy": 0.05, "acousticness": 0.15, "tempo": 2},

    # Healthcare / Specialty
    "hospitalroom": {"energy": -0.28, "acousticness": 0.40, "instrumentalness": 0.35, "tempo": -18, "loudness": -5.0},
    "dentaloffice": {"energy": -0.20, "acousticness": 0.30, "instrumentalness": 0.30, "tempo": -15},
    "operating_room": {"energy": -0.10, "instrumentalness": 0.40, "tempo": -10},
    "pharmacy": {"energy": -0.05, "acousticness": 0.15, "tempo": -5},

    # Miscellaneous / Industrial
    "warehouse": {"energy": 0.08, "instrumentalness": 0.22, "tempo": 5},
    "garage": {"energy": 0.10, "tempo": 6},
    "greenhouse": {"energy": -0.12, "acousticness": 0.35, "valence": 0.15, "tempo": -10},
    "prisoncell": {"energy": -0.30, "acousticness": 0.35, "tempo": -20},
    "movietheater": {"energy": 0.15, "liveness": 0.20, "instrumentalness": 0.20, "loudness": 3.0},
    "stairscase": {"energy": 0.02, "tempo": 0},
    "tv_studio": {"energy": 0.12, "speechiness": 0.12, "danceability": 0.08}
}

SCENE_DISPLAY_NAMES = {
    "poolinside": "Pool Inside",
    "airport_inside": "Airport Inside",
    "artstudio": "Art Studio",
    "auditorium": "Auditorium",
    "bakery": "Bakery",
    "bar": "Bar",
    "bathroom": "Bathroom",
    "bedroom": "Bedroom",
    "bookstore": "Bookstore",
    "bowling": "Bowling Alley",
    "buffet": "Buffet",
    "casino": "Casino",
    "children_room": "Children's Room",
    "church_inside": "Church Inside",
    "classroom": "Classroom",
    "cloister": "Cloister",
    "closet": "Closet",
    "clothingstore": "Clothing Store",
    "computerroom": "Computer Room",
    "concert_hall": "Concert Hall",
    "corridor": "Corridor",
    "deli": "Deli",
    "dentaloffice": "Dental Office",
    "dining_room": "Dining Room",
    "elevator": "Elevator",
    "fastfood_restaurant": "Fast Food Restaurant",
    "florist": "Florist",
    "gameroom": "Game Room",
    "garage": "Garage",
    "greenhouse": "Greenhouse",
    "grocerystore": "Grocery Store",
    "gym": "Gym",
    "hairsalon": "Hair Salon",
    "hospitalroom": "Hospital Room",
    "inside_bus": "Inside Bus",
    "inside_subway": "Inside Subway",
    "jewelleryshop": "Jewellery Shop",
    "kindergarden": "Kindergarten",
    "kitchen": "Kitchen",
    "laboratorywet": "Wet Laboratory",
    "laundromat": "Laundromat",
    "library": "Library",
    "livingroom": "Living Room",
    "lobby": "Lobby",
    "locker_room": "Locker Room",
    "mall": "Shopping Mall",
    "meeting_room": "Meeting Room",
    "movietheater": "Movie Theater",
    "museum": "Museum",
    "nursery": "Nursery",
    "office": "Office",
    "operating_room": "Operating Room",
    "pantry": "Pantry",
    "prisoncell": "Prison Cell",
    "restaurant": "Restaurant",
    "restaurant_kitchen": "Restaurant Kitchen",
    "shoeshop": "Shoe Shop",
    "stairscase": "Staircase",
    "studiomusic": "Music Studio",
    "subway": "Subway Station",
    "toystore": "Toy Store",
    "trainstation": "Train Station",
    "tv_studio": "TV Studio",
    "videostore": "Video Store",
    "waitingroom": "Waiting Room",
    "warehouse": "Warehouse",
    "winecellar": "Wine Cellar"
}

def format_scene_label(cls_name: str) -> str:
    """Format an indoor scene class name into a clean, human-readable display title."""
    if not cls_name:
        return ""
    cls_lower = cls_name.lower().strip()
    if cls_lower in SCENE_DISPLAY_NAMES:
        return SCENE_DISPLAY_NAMES[cls_lower]
    return cls_name.replace("_", " ").title()

class OrinifyEngine:
    def __init__(self, dataset_path="CVD_Orinify/CVD_Orinify/spotify.csv", model_path="models/convnext_tiny_best.pth"):
        if not os.path.exists(dataset_path):
            if os.path.exists("spotify.csv"):
                dataset_path = "spotify.csv"
            elif os.path.exists("CVD_Orinify/spotify.csv"):
                dataset_path = "CVD_Orinify/spotify.csv"
        self.dataset_path = dataset_path

        if not os.path.exists(model_path):
            if os.path.exists("CVD_Orinify/CVD_Orinify/models/convnext_tiny_best.pth"):
                model_path = "CVD_Orinify/CVD_Orinify/models/convnext_tiny_best.pth"
        self.model_path = model_path
        
        self.df = None
        self.X_scaled = None
        self.means = None
        self.stds = None
        self.model = None
        self.person_model = None
        self.id_to_class = {}
        self.class_to_id = {}
        self.model_metadata = {}
        self.preprocess = None
        
        self._init_data()
        self._init_model()
        self._init_person_model()

    def _init_data(self):
        print(f"Loading Spotify dataset from {self.dataset_path}...")
        df = pd.read_csv(self.dataset_path)
        df = df.dropna(subset=FEATURES).reset_index(drop=True)
        # Deduplicate same track by track_name and artists
        df_dedup = df.drop_duplicates(subset=["track_name", "artists"]).reset_index(drop=True)
        self.df = df_dedup
        print(f"Cleaned Spotify dataset: {len(self.df)} unique tracks")

        # Standardize features using pure NumPy (robust, no blocked DLLs)
        X = self.df[FEATURES].to_numpy(dtype=np.float32)
        self.means = np.mean(X, axis=0)
        self.stds = np.std(X, axis=0)
        # Avoid division by zero
        self.stds[self.stds < 1e-6] = 1.0

        self.X_scaled = (X - self.means) / self.stds
        print("Vector matrix standardized. Ready for nearest-neighbor queries.")

    def _init_model(self):
        if not os.path.exists(self.model_path):
            print(f"Warning: Model file not found at {self.model_path}")
            return

        print(f"Loading ConvNeXt-Tiny checkpoint from {self.model_path}...")
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            self.id_to_class = ckpt.get("id_to_class", {})
            self.class_to_id = ckpt.get("class_to_id", {})
            self.model_metadata = {
                "model_name": ckpt.get("model_name", "convnext_tiny.fb_in1k"),
                "image_size": ckpt.get("image_size", 224),
                "num_classes": len(self.id_to_class),
                "classes": [self.id_to_class[i] for i in sorted(self.id_to_class.keys())]
            }

            self.model = timm.create_model(
                self.model_metadata["model_name"],
                pretrained=False,
                num_classes=self.model_metadata["num_classes"]
            )
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()

            mean = ckpt.get("mean", (0.485, 0.456, 0.406))
            std = ckpt.get("std", (0.229, 0.224, 0.225))
            size = self.model_metadata["image_size"]

            self.preprocess = transforms.Compose([
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std)
            ])
            print(f"ConvNeXt-Tiny model ready ({self.model_metadata['num_classes']} scene classes).")
        except Exception as e:
            print(f"Error loading ConvNeXt model: {e}")

    def _init_person_model(self):
        if not HAS_YOLO:
            print("YOLO not installed.")
            return
        try:
            print("Initializing YOLO person detector...")
            self.person_model = YOLO("yolo11n.pt")
            print("YOLO person detector ready.")
        except Exception as e:
            print(f"YOLO detector notice: {e}")

    def detect_people(self, img_pil):
        """Detect people using YOLO and return count, occupancy, density, and normalized boxes."""
        if self.person_model is None:
            return {"people_count": 0, "occupancy": 0.0, "crowd_density": 0.0, "boxes": []}
        try:
            results = self.person_model(img_pil, verbose=False)
            result = results[0]
            width, height = img_pil.size
            frame_area = width * height if width * height > 0 else 1

            people_count = 0
            total_person_area = 0
            boxes = []

            if result.boxes is not None:
                for box, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
                    if int(cls) == 0 and float(conf) > 0.35: # class 0 is person
                        people_count += 1
                        x1, y1, x2, y2 = box.cpu().numpy()
                        w = float(max(0, x2 - x1))
                        h = float(max(0, y2 - y1))
                        total_person_area += (w * h)
                        boxes.append({
                            "x1": round(float(x1 / width), 4),
                            "y1": round(float(y1 / height), 4),
                            "x2": round(float(x2 / width), 4),
                            "y2": round(float(y2 / height), 4),
                            "confidence": round(float(conf), 2)
                        })

            occupancy = float(min(1.0, total_person_area / frame_area))
            density_from_count = float(min(people_count / 20.0, 1.0))
            crowd_density = round(float(0.65 * density_from_count + 0.35 * min(occupancy * 3.0, 1.0)), 3)

            return {
                "people_count": people_count,
                "occupancy": round(float(occupancy), 3),
                "crowd_density": crowd_density,
                "boxes": boxes
            }
        except Exception as e:
            print(f"People detection error: {e}")
            return {"people_count": 0, "occupancy": 0.0, "crowd_density": 0.0, "boxes": []}

    def classify_image(self, image_data):
        """Classify a PIL image or image bytes using ConvNeXt-Tiny."""
        if self.model is None or self.preprocess is None:
            return {"error": "Model not loaded", "top_class": "unknown", "top_5": []}

        try:
            if isinstance(image_data, bytes):
                img = Image.open(io.BytesIO(image_data)).convert("RGB")
            elif isinstance(image_data, Image.Image):
                img = image_data.convert("RGB")
            else:
                return {"error": "Invalid image format"}

            tensor = self.preprocess(img).unsqueeze(0)
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1)[0]
                top_probs, top_indices = torch.topk(probs, 5)

            top_class = self.id_to_class[top_indices[0].item()]
            top_prob = float(top_probs[0].item())

            top_5 = []
            for prob, idx in zip(top_probs, top_indices):
                cls_name = self.id_to_class[idx.item()]
                top_5.append({
                    "class": cls_name,
                    "label": format_scene_label(cls_name),
                    "confidence": round(float(prob.item()), 4),
                    "confidence_pct": round(float(prob.item()) * 100, 1)
                })

            return {
                "top_class": top_class,
                "top_label": format_scene_label(top_class),
                "confidence": round(top_prob, 4),
                "confidence_pct": round(top_prob * 100, 1),
                "top_5": top_5
            }
        except Exception as e:
            return {"error": str(e), "top_class": "unknown", "top_5": []}

    def context_to_features(self, context):
        """Maps context dictionary to Spotify audio features."""
        base_features = {
            "danceability": 0.50,
            "energy": 0.50,
            "valence": 0.50,
            "acousticness": 0.35,
            "instrumentalness": 0.15,
            "speechiness": 0.08,
            "liveness": 0.18,
            "tempo": 115.0,
            "loudness": -9.0
        }

        scene = str(context.get("scene", "bedroom")).lower().replace(" ", "_")
        people_count = int(context.get("people_count", 0))
        crowd_density = float(context.get("crowd_density", 0.0))
        time_period = str(context.get("time_period", "day")).lower()
        weather_precip = context.get("weather_precipitation", 0.0)
        weather_temp = context.get("weather_temperature", None)
        audio_rms = float(context.get("audio_rms", 0.2))

        # 1. Apply Scene Modifiers
        mapping = SCENE_MAPPINGS.get(scene, {})
        for feat, delta in mapping.items():
            if feat in base_features:
                base_features[feat] += delta

        # 2. Crowd Density & Count
        crowd_density = max(0.0, min(crowd_density, 1.0))
        base_features["energy"] += crowd_density * 0.18
        base_features["danceability"] += crowd_density * 0.12
        base_features["liveness"] += crowd_density * 0.20
        base_features["loudness"] += crowd_density * 2.5

        if people_count <= 1:
            base_features["acousticness"] += 0.06
            base_features["energy"] -= 0.04
        elif people_count >= 15:
            base_features["energy"] += 0.08
            base_features["danceability"] += 0.08

        # 3. Circadian / Time Period
        if time_period == "morning":
            base_features["energy"] += 0.06
            base_features["valence"] += 0.10
            base_features["tempo"] += 6.0
            base_features["acousticness"] += 0.04
        elif time_period == "day":
            base_features["energy"] += 0.08
            base_features["valence"] += 0.05
            base_features["tempo"] += 4.0
        elif time_period == "evening":
            base_features["valence"] += 0.06
            base_features["danceability"] += 0.04
        elif time_period == "night":
            base_features["energy"] += 0.06
            base_features["danceability"] += 0.08
            base_features["tempo"] += 6.0
            base_features["loudness"] += 1.5
        elif time_period == "late_night":
            base_features["energy"] -= 0.15
            base_features["acousticness"] += 0.18
            base_features["tempo"] -= 12.0
            base_features["loudness"] -= 3.0
            base_features["instrumentalness"] += 0.10

        # 4. Weather
        if weather_precip is not None and float(weather_precip or 0.0) > 0.0:
            base_features["acousticness"] += 0.12
            base_features["energy"] -= 0.06
            base_features["valence"] -= 0.04
            base_features["instrumentalness"] += 0.05

        if weather_temp is not None:
            t = float(weather_temp)
            if t > 30: # hot summer
                base_features["danceability"] += 0.05
                base_features["valence"] += 0.05
            elif t < 10: # chill winter
                base_features["acousticness"] += 0.08
                base_features["tempo"] -= 4.0

        # 5. Audio RMS Ambient Noise
        audio_rms = max(0.0, min(audio_rms, 1.0))
        base_features["energy"] += audio_rms * 0.16
        base_features["loudness"] += audio_rms * 6.0

        # Clamping
        final = {}
        for feat, val in base_features.items():
            if feat == "tempo":
                final[feat] = round(float(np.clip(val, 50.0, 205.0)), 1)
            elif feat == "loudness":
                final[feat] = round(float(np.clip(val, -30.0, 0.0)), 2)
            else:
                final[feat] = round(float(np.clip(val, 0.0, 1.0)), 4)

        return final

    def recommend(self, target_features, top_k=6, genre_filter=None):
        """Recommend songs matching target audio features using pure NumPy vectorized L2 distance."""
        target_vec = np.array([target_features[f] for f in FEATURES], dtype=np.float32)
        target_scaled = (target_vec - self.means) / self.stds

        # Vectorized Euclidean distance across all songs
        diff = self.X_scaled - target_scaled
        distances = np.linalg.norm(diff, axis=1)

        # Get candidates
        candidate_count = min(top_k * 5, len(self.df))
        cand_indices = np.argpartition(distances, candidate_count)[:candidate_count]
        sorted_cand_indices = cand_indices[np.argsort(distances[cand_indices])]

        results = []
        seen = set()

        for idx in sorted_cand_indices:
            row = self.df.iloc[idx]
            name = row["track_name"]
            artist = row["artists"]
            key = f"{name}___{artist}"

            if key in seen:
                continue

            if genre_filter and genre_filter.lower() != "all":
                if genre_filter.lower() not in str(row["track_genre"]).lower():
                    continue

            seen.add(key)
            dist = float(distances[idx])
            yt_query = urllib.parse.quote_plus(f"{row['track_name']} {row['artists']}")
            item = {
                "track_id": str(row["track_id"]),
                "track_name": str(row["track_name"]),
                "artists": str(row["artists"]),
                "album_name": str(row.get("album_name", "")),
                "genre": str(row.get("track_genre", "general")),
                "popularity": int(row.get("popularity", 50)),
                "duration_ms": int(row.get("duration_ms", 180000)),
                "distance": round(dist, 4),
                "match_score": round(max(0.0, (1.0 - (dist / 6.0))) * 100, 1),
                "spotify_url": f"https://open.spotify.com/track/{row['track_id']}",
                "youtube_url": f"https://music.youtube.com/search?q={yt_query}",
                "features": {f: round(float(row[f]), 3) for f in FEATURES}
            }
            results.append(item)

            if len(results) >= top_k:
                break

        return results

    def analyze_frame(self, image_data, extra_context=None, top_k=6, genre_filter=None):
        """Combined pipeline: Scene Detection + People Detection + Context Synthesis + Recommendations."""
        if isinstance(image_data, bytes):
            img = Image.open(io.BytesIO(image_data)).convert("RGB")
        elif isinstance(image_data, Image.Image):
            img = image_data.convert("RGB")
        else:
            return {"error": "Invalid image"}

        scene_info = self.classify_image(img)
        people_info = self.detect_people(img)

        ctx = extra_context.copy() if extra_context else {}
        if scene_info.get("top_class") and scene_info["top_class"] != "unknown":
            ctx["scene"] = scene_info["top_class"]
        ctx["people_count"] = people_info.get("people_count", 0)
        ctx["crowd_density"] = people_info.get("crowd_density", 0.0)

        target_features = self.context_to_features(ctx)
        recs = self.recommend(target_features, top_k=top_k, genre_filter=genre_filter)

        return {
            "scene": scene_info,
            "people": people_info,
            "context": ctx,
            "target_features": target_features,
            "recommendations": recs
        }

    def create_transition(self, current_features, target_features, steps=5):
        """Generates an interpolated sonic path and finds closest songs for each step."""
        transition_steps = []
        for step in range(steps):
            alpha = step / max(1, steps - 1)
            step_features = {}
            for f in FEATURES:
                val = (1 - alpha) * current_features[f] + alpha * target_features[f]
                step_features[f] = round(float(val), 3)

            recs = self.recommend(step_features, top_k=1)
            song = recs[0] if recs else None
            transition_steps.append({
                "step": step + 1,
                "progress_pct": int(round(alpha * 100)),
                "features": step_features,
                "song": song
            })

        return transition_steps

    def extract_video_frame(self, video_path, target_timestamp_sec=None):
        """
        Extract a valid, non-corrupt, non-black random (or specific) frame from video using OpenCV.
        Returns dict with PIL Image, base64 data URL, timestamps, and video metadata.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        duration_sec = total_frames / fps if fps > 0 and total_frames > 0 else 0.0

        # Decide timestamp
        selected_frame = None
        selected_ts = 0.0

        if target_timestamp_sec is not None and target_timestamp_sec >= 0:
            ts = min(target_timestamp_sec, max(0.0, duration_sec - 0.1))
            f_idx = int(ts * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, fr = cap.read()
            if ret and fr is not None:
                selected_frame = fr
                selected_ts = ts
        
        # If random or target timestamp failed:
        if selected_frame is None:
            best_fr = None
            best_ts = 0.0
            highest_mean = -1.0

            for _ in range(12):
                if duration_sec > 1.0:
                    cand_ts = random.uniform(0.05 * duration_sec, 0.95 * duration_sec)
                else:
                    cand_ts = random.uniform(0.0, max(0.1, duration_sec))

                cand_idx = max(0, min(total_frames - 1, int(cand_ts * fps)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, cand_idx)
                ret, fr = cap.read()
                if ret and fr is not None:
                    mean_val = float(fr.mean())
                    if mean_val > highest_mean:
                        highest_mean = mean_val
                        best_fr = fr
                        best_ts = cand_ts
                    # If sufficiently bright (not black frame):
                    if mean_val > 15.0:
                        selected_frame = fr
                        selected_ts = cand_ts
                        break

            if selected_frame is None:
                selected_frame = best_fr
                selected_ts = best_ts

        cap.release()

        if selected_frame is None:
            raise ValueError("Failed to extract any readable frame from video")

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(selected_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)

        # Convert to base64 JPEG data URL for browser display
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=85)
        b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
        data_url = f"data:image/jpeg;base64,{b64_str}"

        def fmt_time(s):
            m = int(s // 60)
            sec = s % 60
            return f"{m:02d}:{sec:04.1f}"

        return {
            "pil_image": pil_img,
            "frame_data_url": data_url,
            "timestamp_sec": round(float(selected_ts), 2),
            "formatted_timestamp": fmt_time(selected_ts),
            "duration_sec": round(float(duration_sec), 2),
            "formatted_duration": fmt_time(duration_sec),
            "total_frames": total_frames,
            "fps": round(fps, 2),
            "width": width,
            "height": height
        }

    def extract_video_frames(self, video_path, interval_sec=None, max_frames=12):
        """
        Extract representative frames from a video at configurable time intervals.
        Avoids extracting every frame from long videos while handling short or
        metadata-deficient videos gracefully.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Could not open video file. Format may be unsupported or file is corrupted.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if fps <= 0 or fps > 240:
            fps = 25.0

        def fmt_time(s):
            m = int(s // 60)
            sec = s % 60
            return f"{m:02d}:{sec:04.1f}"

        extracted = []

        if total_frames > 0:
            duration_sec = total_frames / fps
            safe_end = max(0.0, duration_sec - (1.0 / fps))

            if interval_sec is not None and interval_sec > 0:
                # Configurable fixed interval, capped at max_frames
                timestamps = []
                t = 0.0
                while t <= safe_end + 1e-6 and len(timestamps) < max_frames:
                    timestamps.append(t)
                    t += float(interval_sec)
                if not timestamps:
                    timestamps = [0.0]
            else:
                # Auto mode: evenly spaced representative frames across duration
                if total_frames == 1 or duration_sec < 0.2:
                    timestamps = [0.0]
                else:
                    count = min(max_frames, max(2, min(total_frames, int(round(duration_sec)) + 1)))
                    if count == 1:
                        timestamps = [0.0]
                    else:
                        step = safe_end / (count - 1) if count > 1 else 0.0
                        timestamps = [min(safe_end, i * step) for i in range(count)]

            seen_indices = set()
            for ts in timestamps:
                f_idx = max(0, min(total_frames - 1, int(round(ts * fps))))
                if f_idx in seen_indices:
                    continue
                seen_indices.add(f_idx)

                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ret, fr = cap.read()
                if not ret or fr is None or fr.size == 0:
                    continue

                rgb_frame = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_frame)
                buf = io.BytesIO()
                pil_img.save(buf, format="JPEG", quality=95)
                b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")

                actual_ts = f_idx / fps
                extracted.append({
                    "index": len(extracted),
                    "frame_number": f_idx,
                    "timestamp_sec": round(float(actual_ts), 2),
                    "formatted_timestamp": fmt_time(actual_ts),
                    "data_url": f"data:image/jpeg;base64,{b64_str}"
                })
        else:
            # Fallback for containers without frame-count metadata: sequential read
            read_frames = []
            idx = 0
            while len(read_frames) < 3000:
                ret, fr = cap.read()
                if not ret or fr is None or fr.size == 0:
                    break
                if idx % max(1, int(round(fps * (interval_sec or 1.0)))) == 0:
                    read_frames.append((idx, fr))
                idx += 1
            total_frames = idx
            duration_sec = total_frames / fps if total_frames > 0 else 0.0

            if len(read_frames) > max_frames:
                step = len(read_frames) / max_frames
                read_frames = [read_frames[int(i * step)] for i in range(max_frames)]

            for f_idx, fr in read_frames:
                rgb_frame = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_frame)
                buf = io.BytesIO()
                pil_img.save(buf, format="JPEG", quality=95)
                b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
                actual_ts = f_idx / fps
                extracted.append({
                    "index": len(extracted),
                    "frame_number": f_idx,
                    "timestamp_sec": round(float(actual_ts), 2),
                    "formatted_timestamp": fmt_time(actual_ts),
                    "data_url": f"data:image/jpeg;base64,{b64_str}"
                })

        cap.release()

        if not extracted:
            raise ValueError("Video has insufficient readable frames or unsupported codec.")

        return {
            "video_metadata": {
                "duration_sec": round(float(duration_sec), 2),
                "formatted_duration": fmt_time(duration_sec),
                "total_frames": total_frames,
                "fps": round(fps, 2),
                "width": width,
                "height": height
            },
            "frames": extracted
        }

    def analyze_video(self, video_path, target_timestamp_sec=None, extra_context=None, top_k=6, genre_filter=None):
        """
        Complete video processing pipeline:
        1. Extract random non-black frame
        2. Run existing scene classifier (ConvNeXt-Tiny)
        3. Run existing people detector (YOLO-11n)
        4. Synthesize context to 9D audio features
        5. Query nearest neighbors in Spotify dataset
        """
        frame_data = self.extract_video_frame(video_path, target_timestamp_sec=target_timestamp_sec)
        pil_img = frame_data["pil_image"]

        # Run existing pipeline
        analysis = self.analyze_frame(
            pil_img,
            extra_context=extra_context,
            top_k=top_k,
            genre_filter=genre_filter
        )

        return {
            "video_metadata": {
                "duration_sec": frame_data["duration_sec"],
                "formatted_duration": frame_data["formatted_duration"],
                "total_frames": frame_data["total_frames"],
                "fps": frame_data["fps"],
                "width": frame_data["width"],
                "height": frame_data["height"]
            },
            "extracted_frame": {
                "timestamp_sec": frame_data["timestamp_sec"],
                "formatted_timestamp": frame_data["formatted_timestamp"],
                "data_url": frame_data["frame_data_url"]
            },
            "scene": analysis["scene"],
            "people": analysis["people"],
            "context": analysis["context"],
            "target_features": analysis["target_features"],
            "recommendations": analysis["recommendations"]
        }
