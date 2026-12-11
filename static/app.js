/**
 * ORINIFY — Modern Minimalist Client
 * Ambient Intelligence & Context-Aware Music Recommendation
 */

// Application State
const state = {
  activeTab: "home",
  cameraStream: null,
  cameraActive: false,
  camInterval: null,
  micActive: false,
  audioContext: null,
  analyser: null,
  micStream: null,
  micAnimId: null,
  audioRms: 0.20,
  
  weather: {
    temp: 22.0,
    humidity: 50.0,
    precipitation: 0.0,
    status: "Clear"
  },
  
  timePeriod: "day",
  detectedScene: "bedroom",
  occupants: 0,
  crowdDensity: 0.0,
  
  targetFeatures: {
    danceability: 0.5,
    energy: 0.5,
    valence: 0.5,
    acousticness: 0.35,
    instrumentalness: 0.15,
    speechiness: 0.08,
    liveness: 0.18,
    tempo: 115.0,
    loudness: -9.0
  },
  
  synthPlaying: false,
  synthAudioCtx: null,
  synthNodes: [],
  scenesList: []
};

// Clean Human-Readable Scene Label Formatter
function formatSceneLabel(label) {
  if (!label) return "";
  const clean = String(label).trim();
  const lower = clean.toLowerCase().replace(/_/g, "");
  
  const overrides = {
    "poolinside": "Pool Inside",
    "airportinside": "Airport Inside",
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
    "childrenroom": "Children's Room",
    "churchinside": "Church Inside",
    "classroom": "Classroom",
    "cloister": "Cloister",
    "closet": "Closet",
    "clothingstore": "Clothing Store",
    "computerroom": "Computer Room",
    "concerthall": "Concert Hall",
    "corridor": "Corridor",
    "deli": "Deli",
    "dentaloffice": "Dental Office",
    "diningroom": "Dining Room",
    "elevator": "Elevator",
    "fastfoodrestaurant": "Fast Food Restaurant",
    "florist": "Florist",
    "gameroom": "Game Room",
    "garage": "Garage",
    "greenhouse": "Greenhouse",
    "grocerystore": "Grocery Store",
    "gym": "Gym",
    "hairsalon": "Hair Salon",
    "hospitalroom": "Hospital Room",
    "insidebus": "Inside Bus",
    "insidesubway": "Inside Subway",
    "jewelleryshop": "Jewellery Shop",
    "kindergarden": "Kindergarten",
    "kitchen": "Kitchen",
    "laboratorywet": "Wet Laboratory",
    "laundromat": "Laundromat",
    "library": "Library",
    "livingroom": "Living Room",
    "lobby": "Lobby",
    "lockerroom": "Locker Room",
    "mall": "Shopping Mall",
    "meetingroom": "Meeting Room",
    "movietheater": "Movie Theater",
    "museum": "Museum",
    "nursery": "Nursery",
    "office": "Office",
    "operatingroom": "Operating Room",
    "pantry": "Pantry",
    "prisoncell": "Prison Cell",
    "restaurant": "Restaurant",
    "restaurantkitchen": "Restaurant Kitchen",
    "shoeshop": "Shoe Shop",
    "stairscase": "Staircase",
    "studiomusic": "Music Studio",
    "subway": "Subway Station",
    "toystore": "Toy Store",
    "trainstation": "Train Station",
    "tvstudio": "TV Studio",
    "videostore": "Video Store",
    "waitingroom": "Waiting Room",
    "warehouse": "Warehouse",
    "winecellar": "Wine Cellar"
  };

  if (overrides[lower]) return overrides[lower];
  return clean.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
}

// DOM References
const navLinks = document.querySelectorAll(".nav-link");
const tabSections = document.querySelectorAll(".tab-section");
const brandLogo = document.getElementById("brandLogo");

const btnHeroLive = document.getElementById("btnHeroLive");
const btnHeroVideo = document.getElementById("btnHeroVideo");
const btnHeroUpload = document.getElementById("btnHeroUpload");
const btnRefreshHomeRecs = document.getElementById("btnRefreshHomeRecs");
const homeTrackList = document.getElementById("homeTrackList");

// Live Detection Elements
const btnToggleCam = document.getElementById("btnToggleCam");
const btnCamText = document.getElementById("btnCamText");
const camStatusDot = document.getElementById("camStatusDot");
const btnCaptureFrame = document.getElementById("btnCaptureFrame");
const webcamVideo = document.getElementById("webcamVideo");
const viewfinderCanvas = document.getElementById("viewfinderCanvas");
const camPlaceholder = document.getElementById("camPlaceholder");
const detectedSceneBadge = document.getElementById("detectedSceneBadge");
const detectedSceneName = document.getElementById("detectedSceneName");
const detectedSceneConfidence = document.getElementById("detectedSceneConfidence");
const ctxSceneDisplay = document.getElementById("ctxSceneDisplay");
const sceneProbBars = document.getElementById("sceneProbBars");
const sceneProcessTime = document.getElementById("sceneProcessTime");

const teleOccupants = document.getElementById("teleOccupants");
const teleCrowdDensity = document.getElementById("teleCrowdDensity");
const teleCrowdMeter = document.getElementById("teleCrowdMeter");
const teleAudioRms = document.getElementById("teleAudioRms");
const teleAudioMeter = document.getElementById("teleAudioMeter");
const btnToggleMic = document.getElementById("btnToggleMic");

const liveTimeClock = document.getElementById("liveTimeClock");
const liveTimePeriod = document.getElementById("liveTimePeriod");
const liveWeatherTemp = document.getElementById("liveWeatherTemp");
const liveWeatherStatus = document.getElementById("liveWeatherStatus");
const vibeSignature = document.getElementById("vibeSignature");

const genreFilterSelect = document.getElementById("genreFilterSelect");
const trackCardsGrid = document.getElementById("trackCardsGrid");

// Photo Analysis Elements
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const btnBrowseFile = document.getElementById("btnBrowseFile");
const uploadPrompt = document.getElementById("uploadPrompt");
const previewWrapper = document.getElementById("previewWrapper");
const imagePreview = document.getElementById("imagePreview");
const imageCanvas = document.getElementById("imageCanvas");
const btnClearImage = document.getElementById("btnClearImage");
const uploadResults = document.getElementById("uploadResults");
const uploadAnalysisContent = document.getElementById("uploadAnalysisContent");

// Video Analysis Elements (Frame Selection Workflow)
const videoFileInput = document.getElementById("videoFileInput");
const videoDropZone = document.getElementById("videoDropZone");
const videoUploadPrompt = document.getElementById("videoUploadPrompt");
const btnBrowseVideo = document.getElementById("btnBrowseVideo");
const videoPreviewWrapper = document.getElementById("videoPreviewWrapper");
const uploadedVideoPlayer = document.getElementById("uploadedVideoPlayer");
const videoFileNameDisplay = document.getElementById("videoFileNameDisplay");
const videoDurationDisplay = document.getElementById("videoDurationDisplay");
const videoIntervalSelect = document.getElementById("videoIntervalSelect");
const btnReextractFrames = document.getElementById("btnReextractFrames");
const btnChangeVideo = document.getElementById("btnChangeVideo");
const btnRemoveVideo = document.getElementById("btnRemoveVideo");
const extractedFrameCard = document.getElementById("extractedFrameCard");
const extractedTimestampPill = document.getElementById("extractedTimestampPill");
const extractedFrameImg = document.getElementById("extractedFrameImg");
const frameSelectionBadge = document.getElementById("frameSelectionBadge");
const btnAnalyzeSelectedFrame = document.getElementById("btnAnalyzeSelectedFrame");
const videoLoadingIndicator = document.getElementById("videoLoadingIndicator");
const videoLoadingText = document.getElementById("videoLoadingText");
const videoFrameMetaSummary = document.getElementById("videoFrameMetaSummary");
const videoDetectedScene = document.getElementById("videoDetectedScene");
const videoSceneConfidence = document.getElementById("videoSceneConfidence");
const videoOccupantsCount = document.getElementById("videoOccupantsCount");
const videoFramesSection = document.getElementById("videoFramesSection");
const videoFramesGrid = document.getElementById("videoFramesGrid");
const videoFramesCountPill = document.getElementById("videoFramesCountPill");
const videoFramesSubtitle = document.getElementById("videoFramesSubtitle");
const videoResultsSection = document.getElementById("videoResultsSection");
const videoRecsSubtitle = document.getElementById("videoRecsSubtitle");
const videoTrackCardsGrid = document.getElementById("videoTrackCardsGrid");

let currentVideoFile = null;
let extractedVideoFrames = [];
let selectedVideoFrameIndex = 0;
let currentVideoDurationDisplay = "";

// Studio Elements
const studioSceneSelect = document.getElementById("studioSceneSelect");
const rangeCrowdDensity = document.getElementById("rangeCrowdDensity");
const valCrowdDensity = document.getElementById("valCrowdDensity");
const rangePeopleCount = document.getElementById("rangePeopleCount");
const valPeopleCount = document.getElementById("valPeopleCount");
const timePeriodPills = document.getElementById("timePeriodPills");
const rangeAudioRms = document.getElementById("rangeAudioRms");
const valAudioRms = document.getElementById("valAudioRms");
const rangeWeatherTemp = document.getElementById("rangeWeatherTemp");
const valWeatherTemp = document.getElementById("valWeatherTemp");
const checkPrecipitation = document.getElementById("checkPrecipitation");
const btnComputeStudioRecs = document.getElementById("btnComputeStudioRecs");
const btnRandomizeContext = document.getElementById("btnRandomizeContext");
const studioTrackCardsGrid = document.getElementById("studioTrackCardsGrid");

// Player Bar
const playerBar = document.getElementById("playerBar");
const playerTitle = document.getElementById("playerTitle");
const playerArtist = document.getElementById("playerArtist");
const synthBars = document.getElementById("synthBars");
const btnStopAudio = document.getElementById("btnStopAudio");

// ============================================================
// 1. INITIALIZATION & SETUP
// ============================================================
document.addEventListener("DOMContentLoaded", () => {
  setupNavigation();
  setupClock();
  fetchInitialStatus();
  fetchScenes();
  fetchWeather(28.6139, 77.2090); // Default geo coords
  loadInitialHomeRecommendations();

  // Event Listeners
  if (btnHeroLive) btnHeroLive.addEventListener("click", () => switchTab("live"));
  if (btnHeroVideo) btnHeroVideo.addEventListener("click", () => switchTab("video"));
  if (btnHeroUpload) btnHeroUpload.addEventListener("click", () => switchTab("upload"));
  if (brandLogo) brandLogo.addEventListener("click", () => switchTab("home"));
  if (btnRefreshHomeRecs) btnRefreshHomeRecs.addEventListener("click", loadInitialHomeRecommendations);

  // Live Detection
  if (btnToggleCam) btnToggleCam.addEventListener("click", toggleCamera);
  if (btnCaptureFrame) btnCaptureFrame.addEventListener("click", captureAndAnalyzeFrame);
  if (btnToggleMic) btnToggleMic.addEventListener("click", toggleMicrophone);
  if (genreFilterSelect) genreFilterSelect.addEventListener("change", updateLiveRecommendations);

  // Video Analysis (New Feature)
  setupVideoEvents();

  // Photo Lab
  setupUploadEvents();

  // Studio
  setupStudioEvents();

  // Minimal 3D Spatial Audio Field & 3D Tilt
  init3DSoundStage();
  init3DCardTilt();

  // Bottom Audio Player
  if (btnStopAudio) btnStopAudio.addEventListener("click", stopSynthesizer);
});

// ============================================================
// 2. NAVIGATION
// ============================================================
function setupNavigation() {
  navLinks.forEach(link => {
    link.addEventListener("click", () => {
      const targetTab = link.dataset.tab;
      switchTab(targetTab);
    });
  });
}

function switchTab(tabId) {
  navLinks.forEach(l => l.classList.remove("active"));
  tabSections.forEach(s => s.classList.remove("active"));

  const targetLink = document.querySelector(`.nav-link[data-tab="${tabId}"]`);
  const targetSection = document.getElementById(`sec-${tabId}`);

  if (targetLink) targetLink.classList.add("active");
  if (targetSection) targetSection.classList.add("active");

  state.activeTab = tabId;
  window.scrollTo({ top: 0, behavior: "smooth" });

  if (tabId === "music" && studioTrackCardsGrid.children.length <= 1) {
    computeStudioRecs();
  }
}

// ============================================================
// 3. SYSTEM STATUS & TIME CONTEXT
// ============================================================
async function fetchInitialStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    if (data.status === "online") {
      document.getElementById("engineStatusText").textContent = "Online";
      document.getElementById("tracksCount").textContent = `${data.dataset_tracks.toLocaleString()} tracks`;
    }
  } catch (e) {
    console.warn("Status check notice:", e);
  }
}

async function fetchScenes() {
  try {
    const res = await fetch("/api/scenes");
    const data = await res.json();
    state.scenesList = data.scenes || [];

    if (studioSceneSelect) {
      studioSceneSelect.innerHTML = "";
      state.scenesList.forEach(sc => {
        const opt = document.createElement("option");
        opt.value = sc.id;
        const formattedLabel = formatSceneLabel(sc.label || sc.id);
        opt.textContent = formattedLabel;
        if (["cafe", "bedroom", "gym", "bar", "artstudio", "library"].includes(sc.id)) {
          opt.textContent = `${formattedLabel} (Popular)`;
        }
        studioSceneSelect.appendChild(opt);
      });
      studioSceneSelect.value = "bedroom";
    }
  } catch (e) {
    console.warn("Scenes load notice:", e);
  }
}

function setupClock() {
  function tick() {
    const now = new Date();
    const hours = now.getHours();
    const mins = String(now.getMinutes()).padStart(2, "0");
    if (liveTimeClock) liveTimeClock.textContent = `${String(hours).padStart(2, "0")}:${mins}`;

    let period = "day";
    let periodLabel = "Daytime";
    if (hours >= 6 && hours < 10) { period = "morning"; periodLabel = "Morning"; }
    else if (hours >= 10 && hours < 17) { period = "day"; periodLabel = "Daytime"; }
    else if (hours >= 17 && hours < 21) { period = "evening"; periodLabel = "Evening"; }
    else if (hours >= 21 || hours < 2) { period = "night"; periodLabel = "Night"; }
    else { period = "late_night"; periodLabel = "Late Night"; }

    state.timePeriod = period;
    if (liveTimePeriod) liveTimePeriod.textContent = periodLabel;
  }
  tick();
  setInterval(tick, 30000);
}

async function fetchWeather(lat, lon) {
  try {
    const res = await fetch(`/api/weather?lat=${lat}&lon=${lon}`);
    const data = await res.json();
    state.weather.temp = data.temperature ?? 22.0;
    state.weather.humidity = data.humidity ?? 50.0;
    state.weather.precipitation = data.precipitation ?? 0.0;
    
    if (liveWeatherTemp) liveWeatherTemp.textContent = `${Math.round(state.weather.temp)}°C`;
    const isRain = state.weather.precipitation > 0;
    state.weather.status = isRain ? "Rainy" : (state.weather.temp > 28 ? "Warm" : "Clear");
    if (liveWeatherStatus) liveWeatherStatus.textContent = state.weather.status;
  } catch (e) {
    console.warn("Weather sync notice:", e);
  }
}

// ============================================================
// 4. HOME SECTION RECOMMENDATIONS
// ============================================================
async function loadInitialHomeRecommendations() {
  if (!homeTrackList) return;
  homeTrackList.innerHTML = `<div class="empty-state">Loading curated tracks for current ambient baseline...</div>`;

  const payload = {
    scene: "bedroom",
    people_count: 1,
    crowd_density: 0.1,
    time_period: state.timePeriod,
    weather_precipitation: state.weather.precipitation,
    weather_temperature: state.weather.temp,
    audio_rms: 0.15,
    top_k: 5
  };

  try {
    const res = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    renderTrackList(data.recommendations, homeTrackList);
  } catch (e) {
    homeTrackList.innerHTML = `<div class="empty-state">Could not load recommendations. Ensure server is online.</div>`;
  }
}

// ============================================================
// 5. LIVE ENVIRONMENTAL CAMERA DETECTION
// ============================================================
async function toggleCamera() {
  if (state.cameraActive) {
    stopCamera();
  } else {
    startCamera();
  }
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false
    });
    webcamVideo.srcObject = stream;
    state.cameraStream = stream;
    state.cameraActive = true;
    
    camPlaceholder.style.display = "none";
    btnCamText.textContent = "Turn Off Camera";
    btnToggleCam.classList.add("btn-secondary");
    btnToggleCam.classList.remove("btn-primary");
    if (camStatusDot) camStatusDot.classList.remove("offline");

    // Continuous inference interval every 3.5 seconds
    state.camInterval = setInterval(captureAndAnalyzeFrame, 3500);
    setTimeout(captureAndAnalyzeFrame, 600);
  } catch (e) {
    alert("Camera permission denied or device not found: " + e.message);
  }
}

function stopCamera() {
  if (state.camInterval) clearInterval(state.camInterval);
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach(t => t.stop());
  }
  webcamVideo.srcObject = null;
  state.cameraActive = false;
  
  btnCamText.textContent = "Turn On Camera";
  btnToggleCam.classList.remove("btn-secondary");
  btnToggleCam.classList.add("btn-primary");
  if (camStatusDot) camStatusDot.classList.add("offline");
  camPlaceholder.style.display = "flex";
  
  const ctx = viewfinderCanvas.getContext("2d");
  ctx.clearRect(0, 0, viewfinderCanvas.width, viewfinderCanvas.height);
  if (detectedSceneBadge) detectedSceneBadge.style.display = "none";
}

async function captureAndAnalyzeFrame() {
  if (!state.cameraActive && !webcamVideo.videoWidth) return;

  const t0 = performance.now();
  const canvas = document.createElement("canvas");
  canvas.width = webcamVideo.videoWidth || 640;
  canvas.height = webcamVideo.videoHeight || 480;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(webcamVideo, 0, 0, canvas.width, canvas.height);

  const base64Data = canvas.toDataURL("image/jpeg", 0.85);

  try {
    const payload = {
      image_base64: base64Data,
      time_period: state.timePeriod,
      weather_precipitation: state.weather.precipitation,
      weather_temperature: state.weather.temp,
      audio_rms: state.audioRms,
      top_k: 6,
      genre_filter: genreFilterSelect ? genreFilterSelect.value : "all"
    };

    const res = await fetch("/api/analyze_image", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await res.json();
    const latency = Math.round(performance.now() - t0);
    if (sceneProcessTime) sceneProcessTime.textContent = `Latency: ${latency}ms`;

    handleVisionAnalysisResult(data, canvas.width, canvas.height);
  } catch (e) {
    console.warn("Live frame analysis error:", e);
  }
}

function handleVisionAnalysisResult(data, frameWidth, frameHeight) {
  if (!data || data.error) return;

  // 1. Scene Detection
  const scene = data.scene;
  if (scene) {
    state.detectedScene = scene.top_class;
    const label = formatSceneLabel(scene.top_label || scene.top_class);
    if (detectedSceneBadge) detectedSceneBadge.style.display = "flex";
    if (detectedSceneName) detectedSceneName.textContent = label;
    if (detectedSceneConfidence) detectedSceneConfidence.textContent = `${scene.confidence_pct}% match`;
    if (ctxSceneDisplay) ctxSceneDisplay.textContent = label;

    renderProbabilityList(scene.top_5);
  }

  // 2. People Detection
  const people = data.people;
  if (people) {
    state.occupants = people.people_count;
    state.crowdDensity = people.crowd_density;

    if (teleOccupants) teleOccupants.textContent = people.people_count;
    if (teleCrowdDensity) teleCrowdDensity.textContent = people.crowd_density.toFixed(2);
    if (teleCrowdMeter) teleCrowdMeter.style.width = `${Math.min(100, Math.round(people.crowd_density * 100))}%`;

    drawCleanBoundingBoxes(people.boxes, frameWidth, frameHeight);
  }

  // 3. Audio & Music Recommendations
  if (data.target_features) {
    state.targetFeatures = data.target_features;
    updateVibeSignature(data.target_features);
    update3DStageTelemetry();
  }

  if (data.recommendations && trackCardsGrid) {
    renderTrackList(data.recommendations, trackCardsGrid);
  }
}

function drawCleanBoundingBoxes(boxes, width, height) {
  viewfinderCanvas.width = width;
  viewfinderCanvas.height = height;
  const ctx = viewfinderCanvas.getContext("2d");
  ctx.clearRect(0, 0, width, height);

  if (!boxes || boxes.length === 0) return;

  // Minimalist clean bounding box (Apple/Linear clean neutral style)
  ctx.strokeStyle = "#111111";
  ctx.lineWidth = 2;
  ctx.fillStyle = "rgba(17, 17, 17, 0.05)";
  ctx.font = "500 11px Inter, sans-serif";

  boxes.forEach(b => {
    const x = b.x1 * width;
    const y = b.y1 * height;
    const w = (b.x2 - b.x1) * width;
    const h = (b.y2 - b.y1) * height;

    ctx.strokeRect(x, y, w, h);
    ctx.fillRect(x, y, w, h);

    const tag = `Person ${Math.round(b.confidence * 100)}%`;
    const tagWidth = ctx.measureText(tag).width;

    ctx.fillStyle = "#111111";
    ctx.fillRect(x, Math.max(0, y - 20), tagWidth + 10, 20);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(tag, x + 5, Math.max(14, y - 6));
    ctx.fillStyle = "rgba(17, 17, 17, 0.05)";
  });
}

function renderProbabilityList(top5) {
  if (!top5 || !sceneProbBars) return;
  sceneProbBars.innerHTML = "";

  top5.forEach((item, idx) => {
    const row = document.createElement("div");
    row.className = "candidate-item";
    const label = formatSceneLabel(item.label || item.class);
    row.innerHTML = `
      <div class="candidate-row">
        <span class="candidate-name">${label}</span>
        <span class="candidate-pct">${item.confidence_pct}%</span>
      </div>
      <div class="candidate-track">
        <div class="candidate-fill ${idx === 0 ? 'top-fill' : ''}" style="width: ${item.confidence_pct}%"></div>
      </div>
    `;
    sceneProbBars.appendChild(row);
  });
}

// ============================================================
// 6. MICROPHONE NOISE LEVEL SENSING
// ============================================================
async function toggleMicrophone() {
  if (state.micActive) {
    stopMicrophone();
  } else {
    startMicrophone();
  }
}

async function startMicrophone() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.micStream = stream;
    state.audioContext = new (window.AudioContext || window.webkitAudioContext)();
    const source = state.audioContext.createMediaStreamSource(stream);
    state.analyser = state.audioContext.createAnalyser();
    state.analyser.fftSize = 256;
    source.connect(state.analyser);

    state.micActive = true;
    btnToggleMic.textContent = "Disable Mic";
    measureMicrophoneLevel();
  } catch (e) {
    alert("Microphone permission denied: " + e.message);
  }
}

function stopMicrophone() {
  if (state.micAnimId) cancelAnimationFrame(state.micAnimId);
  if (state.micStream) state.micStream.getTracks().forEach(t => t.stop());
  if (state.audioContext) state.audioContext.close();

  state.micActive = false;
  btnToggleMic.textContent = "Enable Mic";
  if (teleAudioRms) teleAudioRms.textContent = "0.20 RMS";
  if (teleAudioMeter) teleAudioMeter.style.width = "20%";
}

function measureMicrophoneLevel() {
  if (!state.micActive || !state.analyser) return;

  const bufferLength = state.analyser.frequencyBinCount;
  const dataArray = new Uint8Array(bufferLength);

  function check() {
    state.micAnimId = requestAnimationFrame(check);
    state.analyser.getByteTimeDomainData(dataArray);

    let sumSq = 0;
    for (let i = 0; i < bufferLength; i++) {
      const v = (dataArray[i] - 128) / 128.0;
      sumSq += v * v;
    }
    const rms = Math.min(1.0, Math.sqrt(sumSq / bufferLength) * 3.5);
    state.audioRms = Math.round(rms * 100) / 100;

    if (teleAudioRms) teleAudioRms.textContent = `${state.audioRms.toFixed(2)} RMS`;
    if (teleAudioMeter) teleAudioMeter.style.width = `${Math.round(state.audioRms * 100)}%`;
  }

  check();
}

function updateVibeSignature(features) {
  if (!vibeSignature) return;
  const energy = features.energy;
  const valence = features.valence;
  const acoustic = features.acousticness;

  let sig = "Balanced & Neutral";
  if (energy > 0.75) sig = "Upbeat & High Energy";
  else if (acoustic > 0.65) sig = "Quiet & Acoustic";
  else if (valence < 0.35 && energy < 0.45) sig = "Nocturnal & Ambient";
  else if (valence > 0.65) sig = "Bright & Uplifting";

  vibeSignature.textContent = sig;
}

// ============================================================
// 7. PHOTO ANALYSIS (UPLOAD)
// ============================================================
function setupUploadEvents() {
  if (!dropZone || !fileInput) return;

  btnBrowseFile.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", handleFileSelect);

  dropZone.addEventListener("dragover", e => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", e => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
  });

  btnClearImage.addEventListener("click", e => {
    e.stopPropagation();
    previewWrapper.style.display = "none";
    uploadPrompt.style.display = "flex";
    uploadResults.style.display = "none";
    fileInput.value = "";
  });
}

function handleFileSelect(e) {
  if (e.target.files.length) handleFile(e.target.files[0]);
}

function handleFile(file) {
  if (!file.type.startsWith("image/")) {
    alert("Please upload a valid image file.");
    return;
  }

  const reader = new FileReader();
  reader.onload = async event => {
    const base64 = event.target.result;
    imagePreview.src = base64;
    uploadPrompt.style.display = "none";
    previewWrapper.style.display = "block";

    try {
      uploadResults.style.display = "block";
      uploadAnalysisContent.innerHTML = `<div class="empty-state">Analyzing photo with ConvNeXt-Tiny & YOLO models...</div>`;

      const payload = {
        image_base64: base64,
        time_period: state.timePeriod,
        weather_precipitation: state.weather.precipitation,
        weather_temperature: state.weather.temp,
        audio_rms: state.audioRms,
        top_k: 6
      };

      const res = await fetch("/api/analyze_image", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      renderUploadAnalysisResult(data);
    } catch (e) {
      uploadAnalysisContent.innerHTML = `<div class="empty-state">Error analyzing photo: ${e.message}</div>`;
    }
  };
  reader.readAsDataURL(file);
}

function renderUploadAnalysisResult(data) {
  if (!data || data.error) {
    uploadAnalysisContent.innerHTML = `<div class="empty-state">Error: ${data?.error || "Analysis failed"}</div>`;
    return;
  }

  const scene = data.scene;
  const people = data.people;
  const recs = data.recommendations;
  const sceneLabel = formatSceneLabel(scene.top_label || scene.top_class);

  uploadAnalysisContent.innerHTML = `
    <div class="photo-result-summary">
      <div class="summary-left">
        <h4>${sceneLabel}</h4>
        <p>${scene.confidence_pct}% scene match</p>
      </div>
      <div class="summary-right">
        <span class="occ-count">${people.people_count} ${people.people_count === 1 ? 'person' : 'people'} detected</span>
        <span class="occ-sub">Crowd Density: ${people.crowd_density.toFixed(2)}</span>
      </div>
    </div>
    <div class="track-list" id="uploadTrackCards"></div>
  `;

  const cardsContainer = document.getElementById("uploadTrackCards");
  renderTrackList(recs, cardsContainer);
}

// ============================================================
// 8. VIDEO ANALYSIS (FRAME EXTRACTION & SELECTION WORKFLOW)
// ============================================================
function setupVideoEvents() {
  if (!videoDropZone || !videoFileInput) return;

  if (btnBrowseVideo) {
    btnBrowseVideo.addEventListener("click", () => videoFileInput.click());
  }

  videoFileInput.addEventListener("change", handleVideoSelect);

  // Drag and drop handlers
  videoDropZone.addEventListener("dragover", e => {
    e.preventDefault();
    videoDropZone.classList.add("dragover");
  });

  videoDropZone.addEventListener("dragleave", () => {
    videoDropZone.classList.remove("dragover");
  });

  videoDropZone.addEventListener("drop", e => {
    e.preventDefault();
    videoDropZone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files.length) {
      handleVideoFile(e.dataTransfer.files[0]);
    }
  });

  // Action buttons
  if (btnChangeVideo) {
    btnChangeVideo.addEventListener("click", () => videoFileInput.click());
  }

  if (btnRemoveVideo) {
    btnRemoveVideo.addEventListener("click", resetVideoSection);
  }

  if (btnReextractFrames) {
    btnReextractFrames.addEventListener("click", () => {
      if (currentVideoFile) extractFramesFromCurrentVideo();
    });
  }

  if (videoIntervalSelect) {
    videoIntervalSelect.addEventListener("change", () => {
      if (currentVideoFile) extractFramesFromCurrentVideo();
    });
  }

  if (btnAnalyzeSelectedFrame) {
    btnAnalyzeSelectedFrame.addEventListener("click", analyzeSelectedVideoFrame);
  }
}

function handleVideoSelect(e) {
  if (e.target.files && e.target.files.length) {
    handleVideoFile(e.target.files[0]);
  }
}

function setVideoLoading(isLoading, text = "Processing...") {
  if (videoLoadingIndicator) {
    videoLoadingIndicator.style.display = isLoading ? "inline-flex" : "none";
  }
  if (videoLoadingText && text) {
    videoLoadingText.textContent = text;
  }
  if (btnAnalyzeSelectedFrame) {
    btnAnalyzeSelectedFrame.disabled = isLoading || extractedVideoFrames.length === 0;
  }
  if (btnReextractFrames) {
    btnReextractFrames.disabled = isLoading;
  }
}

async function handleVideoFile(file) {
  const validExtensions = [".mp4", ".mov", ".avi", ".webm", ".mkv", ".m4v"];
  const isVideo = file.type.startsWith("video/") || validExtensions.some(ext => file.name.toLowerCase().endsWith(ext));
  if (!isVideo) {
    alert("Unsupported file format. Please select a valid video file (MP4, MOV, AVI, or WebM).");
    return;
  }

  currentVideoFile = file;
  extractedVideoFrames = [];
  selectedVideoFrameIndex = 0;

  // 1. Update UI for Video Preview
  if (videoUploadPrompt) videoUploadPrompt.style.display = "none";
  if (videoPreviewWrapper) videoPreviewWrapper.style.display = "block";
  if (videoFileNameDisplay) videoFileNameDisplay.textContent = file.name;
  if (videoDurationDisplay) {
    videoDurationDisplay.textContent = `${(file.size / (1024 * 1024)).toFixed(1)} MB • Loading...`;
  }

  const videoBlobUrl = URL.createObjectURL(file);
  if (uploadedVideoPlayer) {
    uploadedVideoPlayer.src = videoBlobUrl;
    uploadedVideoPlayer.onloadedmetadata = () => {
      const mins = Math.floor(uploadedVideoPlayer.duration / 60);
      const secs = Math.floor(uploadedVideoPlayer.duration % 60);
      if (videoDurationDisplay) {
        videoDurationDisplay.textContent = `${(file.size / (1024 * 1024)).toFixed(1)} MB • ${mins}:${secs < 10 ? "0" : ""}${secs} duration`;
      }
    };
  }

  await extractFramesFromCurrentVideo();
}

async function extractFramesFromCurrentVideo() {
  if (!currentVideoFile) return;

  // Reset previous analysis results until user clicks "Analyse Selected Frame"
  if (videoFrameMetaSummary) videoFrameMetaSummary.style.display = "none";
  if (videoResultsSection) videoResultsSection.style.display = "none";
  if (videoTrackCardsGrid) videoTrackCardsGrid.innerHTML = "";
  if (extractedFrameCard) extractedFrameCard.style.display = "flex";
  if (extractedTimestampPill) extractedTimestampPill.textContent = "Extracting frames...";
  if (extractedFrameImg) {
    extractedFrameImg.src = "";
    extractedFrameImg.alt = "Extracting representative frames...";
  }
  if (frameSelectionBadge) frameSelectionBadge.textContent = "Extracting...";
  if (videoFramesSection) videoFramesSection.style.display = "block";
  if (videoFramesGrid) {
    videoFramesGrid.innerHTML = `<div class="empty-state">Decoding video and extracting frames at intervals...</div>`;
  }

  setVideoLoading(true, "Extracting frames from video...");

  const formData = new FormData();
  formData.append("video", currentVideoFile);
  formData.append("file", currentVideoFile);
  formData.append("max_frames", "12");
  if (videoIntervalSelect && videoIntervalSelect.value !== "auto") {
    formData.append("interval_sec", videoIntervalSelect.value);
  }

  try {
    const res = await fetch("/api/extract_video_frames", {
      method: "POST",
      body: formData
    });
    const data = await res.json();

    if (!res.ok || data.detail || data.error) {
      const errMsg = data.detail || data.error || "Failed to extract frames from video.";
      if (videoFramesGrid) {
        videoFramesGrid.innerHTML = `<div class="empty-state">${errMsg}</div>`;
      }
      if (frameSelectionBadge) frameSelectionBadge.textContent = "Extraction Failed";
      setVideoLoading(false);
      return;
    }

    extractedVideoFrames = data.frames || [];
    currentVideoDurationDisplay = data.video_metadata ? data.video_metadata.formatted_duration : "";

    if (videoFramesCountPill) {
      videoFramesCountPill.textContent = `${extractedVideoFrames.length} ${extractedVideoFrames.length === 1 ? "frame" : "frames"}`;
    }
    if (videoFramesSubtitle) {
      videoFramesSubtitle.textContent = `Extracted ${extractedVideoFrames.length} frames across ${currentVideoDurationDisplay || "video"}. Select a frame and click "Analyse Selected Frame".`;
    }

    renderExtractedFrameThumbnails();
    if (extractedVideoFrames.length > 0) {
      selectVideoFrame(0);
    }
  } catch (err) {
    if (videoFramesGrid) {
      videoFramesGrid.innerHTML = `<div class="empty-state">Network or extraction error: ${err.message}</div>`;
    }
  } finally {
    setVideoLoading(false);
  }
}

function renderExtractedFrameThumbnails() {
  if (!videoFramesGrid) return;
  videoFramesGrid.innerHTML = "";

  if (!extractedVideoFrames.length) {
    videoFramesGrid.innerHTML = `<div class="empty-state">No readable frames found in this video.</div>`;
    return;
  }

  extractedVideoFrames.forEach((frame, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `frame-thumb-item${idx === selectedVideoFrameIndex ? " active" : ""}`;
    btn.dataset.frameIdx = String(idx);
    btn.innerHTML = `
      <img src="${frame.data_url}" alt="Frame at ${frame.formatted_timestamp}" />
      <div class="frame-thumb-footer">
        <span>${frame.formatted_timestamp}</span>
        <span class="frame-thumb-badge">#${idx + 1}</span>
      </div>
    `;
    btn.addEventListener("click", () => selectVideoFrame(idx));
    videoFramesGrid.appendChild(btn);
  });
}

function selectVideoFrame(idx) {
  if (idx < 0 || idx >= extractedVideoFrames.length) return;
  selectedVideoFrameIndex = idx;
  const frame = extractedVideoFrames[idx];

  // Update active thumbnail highlight
  if (videoFramesGrid) {
    videoFramesGrid.querySelectorAll(".frame-thumb-item").forEach((el, i) => {
      el.classList.toggle("active", i === idx);
    });
  }

  // Update larger preview without running prediction automatically
  if (extractedFrameCard) extractedFrameCard.style.display = "flex";
  if (extractedFrameImg) {
    extractedFrameImg.src = frame.data_url;
    extractedFrameImg.alt = `Selected frame at ${frame.formatted_timestamp}`;
  }
  if (extractedTimestampPill) {
    extractedTimestampPill.textContent = `Timestamp: ${frame.formatted_timestamp}${currentVideoDurationDisplay ? " / " + currentVideoDurationDisplay : ""}`;
  }
  if (frameSelectionBadge) {
    frameSelectionBadge.textContent = `Frame #${idx + 1} Selected • Ready`;
  }

  // Hide stale analysis results from any previously analysed frame
  if (videoFrameMetaSummary) videoFrameMetaSummary.style.display = "none";
  if (videoResultsSection) videoResultsSection.style.display = "none";
  if (videoTrackCardsGrid) videoTrackCardsGrid.innerHTML = "";
  if (btnAnalyzeSelectedFrame) btnAnalyzeSelectedFrame.disabled = false;
}

async function analyzeSelectedVideoFrame() {
  if (!extractedVideoFrames.length) {
    alert("Please upload a video and select a frame first.");
    return;
  }

  const frame = extractedVideoFrames[selectedVideoFrameIndex];
  if (!frame || !frame.data_url) return;

  setVideoLoading(true, "Analysing selected frame with existing model...");
  if (frameSelectionBadge) frameSelectionBadge.textContent = "Analysing...";
  if (videoResultsSection) videoResultsSection.style.display = "block";
  if (videoTrackCardsGrid) {
    videoTrackCardsGrid.innerHTML = `<div class="empty-state">Running ConvNeXt-Tiny scene classifier, YOLO detector, and Spotify matching...</div>`;
  }

  try {
    // Reuse the EXACT SAME /api/analyze_image endpoint as Image Upload & Live Camera
    const payload = {
      image_base64: frame.data_url,
      time_period: state.timePeriod,
      weather_precipitation: state.weather.precipitation,
      weather_temperature: state.weather.temp,
      audio_rms: state.audioRms,
      top_k: 6
    };

    const res = await fetch("/api/analyze_image", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();

    if (!res.ok || data.detail || data.error) {
      const errMsg = data.detail || data.error || "Analysis failed.";
      if (videoTrackCardsGrid) {
        videoTrackCardsGrid.innerHTML = `<div class="empty-state">Error analysing frame: ${errMsg}</div>`;
      }
      if (frameSelectionBadge) frameSelectionBadge.textContent = "Analysis Error";
      return;
    }

    displayVideoAnalysisResult(data, frame);
  } catch (err) {
    if (videoTrackCardsGrid) {
      videoTrackCardsGrid.innerHTML = `<div class="empty-state">Network error analysing frame: ${err.message}</div>`;
    }
  } finally {
    setVideoLoading(false);
  }
}

function displayVideoAnalysisResult(data, frame) {
  if (!data) return;

  if (videoFrameMetaSummary) videoFrameMetaSummary.style.display = "grid";
  if (frameSelectionBadge) frameSelectionBadge.textContent = "✓ Frame Analysed";

  // Scene classification
  if (data.scene) {
    state.detectedScene = data.scene.top_class;
    const sceneLabel = formatSceneLabel(data.scene.top_label || data.scene.top_class);
    if (videoDetectedScene) videoDetectedScene.textContent = sceneLabel;
    if (videoSceneConfidence) videoSceneConfidence.textContent = `${data.scene.confidence_pct}% match`;
  }
  if (data.target_features) {
    state.targetFeatures = data.target_features;
  }
  update3DStageTelemetry();

  // Occupants & Crowd
  if (videoOccupantsCount) {
    if (data.people) {
      const count = data.people.people_count;
      videoOccupantsCount.textContent = `${count} ${count === 1 ? "person" : "people"} (${Math.round(data.people.crowd_density * 100)}% density)`;
    } else {
      videoOccupantsCount.textContent = "0 people";
    }
  }

  // Recommendations
  if (videoResultsSection) videoResultsSection.style.display = "block";
  if (data.scene && videoRecsSubtitle) {
    const sceneLabel = formatSceneLabel(data.scene.top_label || data.scene.top_class);
    const tsLabel = frame ? frame.formatted_timestamp : "selected frame";
    videoRecsSubtitle.textContent = `Curated for "${sceneLabel}" scene at ${tsLabel}.`;
  }
  if (videoTrackCardsGrid) {
    renderTrackList(data.recommendations, videoTrackCardsGrid);
  }
}

function resetVideoSection() {
  currentVideoFile = null;
  extractedVideoFrames = [];
  selectedVideoFrameIndex = 0;
  currentVideoDurationDisplay = "";

  if (videoFileInput) videoFileInput.value = "";
  if (uploadedVideoPlayer) {
    uploadedVideoPlayer.pause();
    uploadedVideoPlayer.removeAttribute("src");
    uploadedVideoPlayer.load();
  }

  if (videoPreviewWrapper) videoPreviewWrapper.style.display = "none";
  if (videoUploadPrompt) videoUploadPrompt.style.display = "flex";
  if (extractedFrameCard) extractedFrameCard.style.display = "none";
  if (videoFramesSection) videoFramesSection.style.display = "none";
  if (videoFramesGrid) videoFramesGrid.innerHTML = "";
  if (videoFrameMetaSummary) videoFrameMetaSummary.style.display = "none";
  if (videoResultsSection) videoResultsSection.style.display = "none";
  if (videoTrackCardsGrid) videoTrackCardsGrid.innerHTML = "";
  setVideoLoading(false);
}

// ============================================================
// 9. MUSIC RECOMMENDATIONS STUDIO
// ============================================================
function setupStudioEvents() {
  if (!rangeCrowdDensity) return;

  rangeCrowdDensity.addEventListener("input", e => valCrowdDensity.textContent = Number(e.target.value).toFixed(2));
  rangePeopleCount.addEventListener("input", e => valPeopleCount.textContent = e.target.value);
  rangeAudioRms.addEventListener("input", e => valAudioRms.textContent = Number(e.target.value).toFixed(2));
  rangeWeatherTemp.addEventListener("input", updateTempDisplay);
  checkPrecipitation.addEventListener("change", updateTempDisplay);

  function updateTempDisplay() {
    valWeatherTemp.textContent = `${rangeWeatherTemp.value}°C / ${checkPrecipitation.checked ? "Rain" : "Dry"}`;
  }

  if (timePeriodPills) {
    timePeriodPills.querySelectorAll(".pill-option").forEach(btn => {
      btn.addEventListener("click", () => {
        timePeriodPills.querySelectorAll(".pill-option").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        valTimePeriod.textContent = btn.textContent;
      });
    });
  }

  btnComputeStudioRecs.addEventListener("click", computeStudioRecs);
  btnRandomizeContext.addEventListener("click", randomizeStudioContext);
}

async function computeStudioRecs() {
  btnComputeStudioRecs.textContent = "Updating...";
  btnComputeStudioRecs.disabled = true;

  const payload = {
    scene: studioSceneSelect ? studioSceneSelect.value : "bedroom",
    people_count: parseInt(rangePeopleCount.value),
    crowd_density: parseFloat(rangeCrowdDensity.value),
    time_period: valTimePeriod.textContent.toLowerCase().replace(" ", "_"),
    weather_precipitation: checkPrecipitation.checked ? 2.5 : 0.0,
    weather_temperature: parseFloat(rangeWeatherTemp.value),
    audio_rms: parseFloat(rangeAudioRms.value),
    top_k: 6
  };

  try {
    const res = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    renderTrackList(data.recommendations, studioTrackCardsGrid);
  } catch (e) {
    alert("Error fetching recommendations: " + e.message);
  } finally {
    btnComputeStudioRecs.textContent = "Update Recommendations";
    btnComputeStudioRecs.disabled = false;
  }
}

function randomizeStudioContext() {
  if (state.scenesList.length && studioSceneSelect) {
    const randScene = state.scenesList[Math.floor(Math.random() * state.scenesList.length)];
    studioSceneSelect.value = randScene.id;
  }
  rangeCrowdDensity.value = (Math.random() * 0.85).toFixed(2);
  valCrowdDensity.textContent = rangeCrowdDensity.value;

  rangePeopleCount.value = Math.floor(Math.random() * 20);
  valPeopleCount.textContent = rangePeopleCount.value;

  rangeAudioRms.value = (Math.random() * 0.75).toFixed(2);
  valAudioRms.textContent = rangeAudioRms.value;

  rangeWeatherTemp.value = Math.floor(Math.random() * 32);
  checkPrecipitation.checked = Math.random() > 0.65;
  valWeatherTemp.textContent = `${rangeWeatherTemp.value}°C / ${checkPrecipitation.checked ? "Rain" : "Dry"}`;

  const pills = timePeriodPills.querySelectorAll(".pill-option");
  const randPill = pills[Math.floor(Math.random() * pills.length)];
  pills.forEach(p => p.classList.remove("active"));
  randPill.classList.add("active");
  valTimePeriod.textContent = randPill.textContent;

  computeStudioRecs();
}

async function updateLiveRecommendations() {
  const payload = {
    scene: state.detectedScene,
    people_count: state.occupants,
    crowd_density: state.crowdDensity,
    time_period: state.timePeriod,
    weather_precipitation: state.weather.precipitation,
    weather_temperature: state.weather.temp,
    audio_rms: state.audioRms,
    top_k: 6,
    genre_filter: genreFilterSelect ? genreFilterSelect.value : "all"
  };

  try {
    const res = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    renderTrackList(data.recommendations, trackCardsGrid);
  } catch (e) {
    console.warn("Live recs update notice:", e);
  }
}

// ============================================================
// 9. CLEAN TRACK LIST RENDERING (SPOTIFY / LINEAR STYLE)
// ============================================================
function renderTrackList(tracks, container) {
  if (!tracks || tracks.length === 0) {
    container.innerHTML = `<div class="empty-state">No matching songs found for this context.</div>`;
    return;
  }

  container.innerHTML = "";
  tracks.forEach((t, i) => {
    // Generate clean 2-letter monogram for album thumbnail
    const monogram = t.track_name.slice(0, 2).toUpperCase();

    // Deterministic creative multi-tone gradient for artwork
    const gradients = [
      "linear-gradient(135deg, #6366f1, #a855f7)", // violet-purple
      "linear-gradient(135deg, #06b6d4, #3b82f6)", // cyan-blue
      "linear-gradient(135deg, #f43f5e, #fb923c)", // rose-amber
      "linear-gradient(135deg, #10b981, #06b6d4)", // emerald-cyan
      "linear-gradient(135deg, #8b5cf6, #ec4899)", // purple-pink
      "linear-gradient(135deg, #f59e0b, #ea580c)"  // amber-orange
    ];
    let hash = 0;
    for (let c = 0; c < t.track_name.length; c++) hash = (hash + t.track_name.charCodeAt(c)) % gradients.length;
    const monogramBg = gradients[hash];

    // Creative color-coded genre classification
    const gLower = (t.genre || "").toLowerCase();
    let genreColorClass = "tag-genre-ambient";
    if (gLower.includes("pop") || gLower.includes("dance")) genreColorClass = "tag-genre-pop";
    else if (gLower.includes("electro") || gLower.includes("synth") || gLower.includes("techno") || gLower.includes("edm")) genreColorClass = "tag-genre-electronic";
    else if (gLower.includes("jazz") || gLower.includes("soul") || gLower.includes("blues")) genreColorClass = "tag-genre-jazz";
    else if (gLower.includes("acoustic") || gLower.includes("classical") || gLower.includes("folk") || gLower.includes("piano")) genreColorClass = "tag-genre-classical";
    else if (gLower.includes("rock") || gLower.includes("indie") || gLower.includes("metal") || gLower.includes("punk")) genreColorClass = "tag-genre-rock";

    const matchScore = t.match_score || 85;
    const isHighMatch = matchScore >= 80;
    const matchTagClass = isHighMatch ? "tag-badge tag-match tag-match-high" : "tag-badge tag-match";

    const item = document.createElement("div");
    item.className = "track-item tilt-3d";
    item.innerHTML = `
      <div class="track-item-left">
        <span class="track-index">${i + 1}</span>
        <div class="track-thumbnail" style="background: ${monogramBg};">${monogram}</div>
        <div class="track-details">
          <span class="track-name" title="${t.track_name}">${t.track_name}</span>
          <span class="track-artist">${t.artists}</span>
          <div class="track-tags">
            <span class="tag-badge ${genreColorClass}">${t.genre}</span>
            <span class="${matchTagClass}">${matchScore}% match</span>
            <span class="tag-bpm">${Math.round(t.features.tempo)} BPM</span>
          </div>
        </div>
      </div>
      <div class="track-item-right">
        <button class="btn btn-sm btn-secondary btn-preview-track" data-idx="${i}">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polygon points="5 3 19 12 5 21 5 3"/>
          </svg>
          Preview
        </button>
        ${t.youtube_url ? `
        <a href="${t.youtube_url}" target="_blank" rel="noopener noreferrer" class="btn btn-sm btn-youtube">
          YouTube Music ↗
        </a>` : `
        <a href="https://music.youtube.com/search?q=${encodeURIComponent(t.track_name + ' ' + t.artists)}" target="_blank" rel="noopener noreferrer" class="btn btn-sm btn-youtube">
          YouTube Music ↗
        </a>`}
        <a href="${t.spotify_url}" target="_blank" rel="noopener noreferrer" class="btn btn-sm btn-spotify">
          Spotify ↗
        </a>
      </div>
    `;

    // Hook audio preview
    item.querySelector(".btn-preview-track").addEventListener("click", () => {
      playSongSynthesizer(t);
    });

    container.appendChild(item);
  });
  
  // Re-attach 3D tilt to new cards
  init3DCardTilt();
}

// ============================================================
// 10. HARMONIC WEB AUDIO SYNTHESIZER PREVIEW
// ============================================================
function playSongSynthesizer(track) {
  stopSynthesizer();

  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ctx = new AudioCtx();
  state.synthAudioCtx = ctx;

  const tempo = track.features.tempo || 120;
  const valence = track.features.valence || 0.5;

  playerTitle.textContent = track.track_name;
  playerArtist.textContent = `${track.artists} • Ambient Harmonic Preview (${Math.round(tempo)} BPM)`;
  if (synthBars) synthBars.style.display = "flex";
  state.synthPlaying = true;

  // Trigger 3D Sound Field Wave Pulse
  trigger3DPulse();

  // Polyphonic chord frequencies (gentle, warm sine harmonics)
  const rootFreq = valence > 0.5 ? 261.63 : 220.0; // C4 or A3
  const intervals = valence > 0.5 ? [0, 4, 7, 11] : [0, 3, 7, 10]; // maj7 or min7

  const oscList = [];
  intervals.forEach((semi, idx) => {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.type = "sine";
    const freq = rootFreq * Math.pow(2, semi / 12);
    osc.frequency.setValueAtTime(freq, ctx.currentTime);

    gain.gain.setValueAtTime(0.0001, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.06 / intervals.length, ctx.currentTime + 0.3);
    gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 3.8);

    osc.connect(gain);
    gain.connect(ctx.destination);

    osc.start(ctx.currentTime + idx * 0.06);
    osc.stop(ctx.currentTime + 4.0);
    oscList.push(osc);
  });

  state.synthNodes = oscList;

  setTimeout(() => {
    if (state.synthPlaying) stopSynthesizer();
  }, 4100);
}

function stopSynthesizer() {
  if (state.synthNodes && state.synthNodes.length) {
    state.synthNodes.forEach(node => {
      try { node.stop(); } catch(e){}
    });
    state.synthNodes = [];
  }
  if (state.synthAudioCtx) {
    try { state.synthAudioCtx.close(); } catch(e){}
    state.synthAudioCtx = null;
  }
  if (synthBars) synthBars.style.display = "none";
  playerTitle.textContent = "Orinify Audio Synthesizer";
  playerArtist.textContent = 'Click "Preview" on any song to hear an ambient procedural preview';
  state.synthPlaying = false;
}

// ============================================================
// 11. MINIMAL 3D SPATIAL SOUND FIELD (THREE.JS)
// ============================================================
let scene3D, camera3D, renderer3D, sphereMesh, pointsMesh, ringGroup, pulseIntensity = 0;
let isDragging3D = false, prevMouseX = 0, prevMouseY = 0;
let rotSpeed = 0.0028, currentRenderMode = "mesh_orbit";

function init3DSoundStage() {
  const container = document.getElementById("stage3DContainer");
  const canvas = document.getElementById("ambient3DCanvas");
  if (!container || !canvas || typeof THREE === "undefined") {
    console.warn("3D Container or Three.js library not available.");
    return;
  }

  const width = container.clientWidth || 760;
  const height = container.clientHeight || 330;

  // Scene & Camera
  scene3D = new THREE.Scene();
  camera3D = new THREE.PerspectiveCamera(45, width / height, 0.1, 1000);
  camera3D.position.z = 24;

  // WebGL Renderer
  renderer3D = new THREE.WebGLRenderer({ canvas: canvas, antialias: true, alpha: true });
  renderer3D.setSize(width, height);
  renderer3D.setPixelRatio(Math.min(window.devicePixelRatio, 2));

  // Geodesic 3D Sphere Geometry
  const sphereGeo = new THREE.IcosahedronGeometry(6.8, 2);

  // 1. Wireframe Material (Soft Aurora Indigo)
  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x6366f1,
    wireframe: true,
    transparent: true,
    opacity: 0.38
  });
  sphereMesh = new THREE.Mesh(sphereGeo, wireMat);
  scene3D.add(sphereMesh);

  // 2. Glowing Nodes (Points) at Vertices
  const pointMat = new THREE.PointsMaterial({
    color: 0x38bdf8,
    size: 0.32,
    transparent: true,
    opacity: 0.85
  });
  pointsMesh = new THREE.Points(sphereGeo, pointMat);
  scene3D.add(pointsMesh);

  // 3. Orbital Audio Rings (representing the 9 Spotify Latent Dimensions)
  ringGroup = new THREE.Group();
  const ringColors = [0x818cf8, 0x38bdf8, 0xf43f5e];
  const ringRadii = [8.2, 9.2, 10.2];

  ringRadii.forEach((r, idx) => {
    const ringGeo = new THREE.TorusGeometry(r, 0.045, 8, 80);
    const ringMat = new THREE.MeshBasicMaterial({
      color: ringColors[idx],
      transparent: true,
      opacity: 0.42
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = (idx * Math.PI) / 3.2;
    ring.rotation.y = (idx * Math.PI) / 4.1;
    ringGroup.add(ring);
  });
  scene3D.add(ringGroup);

  // Interactive Mouse Orbit Controls
  container.addEventListener("mousedown", e => {
    isDragging3D = true;
    prevMouseX = e.clientX;
    prevMouseY = e.clientY;
  });

  window.addEventListener("mouseup", () => isDragging3D = false);

  container.addEventListener("mousemove", e => {
    if (!isDragging3D) return;
    const deltaX = e.clientX - prevMouseX;
    const deltaY = e.clientY - prevMouseY;
    prevMouseX = e.clientX;
    prevMouseY = e.clientY;

    sphereMesh.rotation.y += deltaX * 0.008;
    sphereMesh.rotation.x += deltaY * 0.008;
    pointsMesh.rotation.y += deltaX * 0.008;
    pointsMesh.rotation.x += deltaY * 0.008;
    ringGroup.rotation.y += deltaX * 0.005;

    updateHUDCoords();
  });

  // Touch Drag for Mobile
  container.addEventListener("touchstart", e => {
    if (e.touches.length === 1) {
      isDragging3D = true;
      prevMouseX = e.touches[0].clientX;
      prevMouseY = e.touches[0].clientY;
    }
  }, { passive: true });

  container.addEventListener("touchmove", e => {
    if (!isDragging3D || e.touches.length !== 1) return;
    const deltaX = e.touches[0].clientX - prevMouseX;
    const deltaY = e.touches[0].clientY - prevMouseY;
    prevMouseX = e.touches[0].clientX;
    prevMouseY = e.touches[0].clientY;

    sphereMesh.rotation.y += deltaX * 0.008;
    sphereMesh.rotation.x += deltaY * 0.008;
    pointsMesh.rotation.y += deltaX * 0.008;
    pointsMesh.rotation.x += deltaY * 0.008;
    updateHUDCoords();
  }, { passive: true });

  window.addEventListener("touchend", () => isDragging3D = false);

  // Resize Listener
  window.addEventListener("resize", () => {
    if (!container || !renderer3D || !camera3D) return;
    const newW = container.clientWidth;
    const newH = container.clientHeight || 330;
    camera3D.aspect = newW / newH;
    camera3D.updateProjectionMatrix();
    renderer3D.setSize(newW, newH);
  });

  // UI Button Controls
  const btnToggle = document.getElementById("btnToggle3DMode");
  const btnPulse = document.getElementById("btnPulse3D");
  const btnReset = document.getElementById("btnReset3D");

  if (btnToggle) {
    btnToggle.addEventListener("click", () => {
      if (currentRenderMode === "mesh_orbit") {
        currentRenderMode = "points_only";
        sphereMesh.visible = false;
        ringGroup.visible = false;
        pointsMesh.visible = true;
        btnToggle.textContent = "Point Cloud";
      } else if (currentRenderMode === "points_only") {
        currentRenderMode = "wire_only";
        sphereMesh.visible = true;
        ringGroup.visible = false;
        pointsMesh.visible = false;
        btnToggle.textContent = "Wireframe";
      } else {
        currentRenderMode = "mesh_orbit";
        sphereMesh.visible = true;
        ringGroup.visible = true;
        pointsMesh.visible = true;
        btnToggle.textContent = "Mesh + Orbitals";
      }
    });
  }

  if (btnPulse) {
    btnPulse.addEventListener("click", trigger3DPulse);
  }

  if (btnReset) {
    btnReset.addEventListener("click", () => {
      sphereMesh.rotation.set(0, 0, 0);
      pointsMesh.rotation.set(0, 0, 0);
      ringGroup.rotation.set(0, 0, 0);
      updateHUDCoords();
    });
  }

  // Animation Loop
  function animate() {
    requestAnimationFrame(animate);

    if (!isDragging3D) {
      sphereMesh.rotation.y += rotSpeed;
      pointsMesh.rotation.y += rotSpeed;
      sphereMesh.rotation.x += rotSpeed * 0.35;
      pointsMesh.rotation.x += rotSpeed * 0.35;

      ringGroup.rotation.x += rotSpeed * 0.7;
      ringGroup.rotation.y += rotSpeed * 1.1;
      ringGroup.rotation.z += rotSpeed * 0.4;
    }

    // Harmonic Breathing / Wave Pulse
    if (pulseIntensity > 0.001) {
      const scale = 1.0 + Math.sin(Date.now() * 0.01) * pulseIntensity * 0.14;
      sphereMesh.scale.set(scale, scale, scale);
      pointsMesh.scale.set(scale, scale, scale);
      pulseIntensity *= 0.982;
    } else {
      sphereMesh.scale.set(1, 1, 1);
      pointsMesh.scale.set(1, 1, 1);
    }

    renderer3D.render(scene3D, camera3D);
  }

  animate();
  update3DStageTelemetry();
}

function trigger3DPulse() {
  pulseIntensity = 1.0;
  const hudFreq = document.getElementById("hudFreq");
  if (hudFreq) {
    hudFreq.textContent = `${Math.floor(400 + Math.random() * 120)} Hz Pulse`;
    setTimeout(() => {
      if (hudFreq) hudFreq.textContent = "432 Hz Ambient";
    }, 1500);
  }
}

function updateHUDCoords() {
  const hudCoords = document.getElementById("hudCoords");
  if (hudCoords && sphereMesh) {
    const degX = Math.round((sphereMesh.rotation.x * 180) / Math.PI) % 360;
    const degY = Math.round((sphereMesh.rotation.y * 180) / Math.PI) % 360;
    hudCoords.textContent = `X: ${degX}° Y: ${degY}°`;
  }
}

function update3DStageTelemetry() {
  const stageActiveScene = document.getElementById("stageActiveScene");
  const stageEnergy = document.getElementById("stageEnergy");
  const stageValence = document.getElementById("stageValence");
  const stageCircadian = document.getElementById("stageCircadian");

  if (stageActiveScene) stageActiveScene.textContent = formatSceneLabel(state.detectedScene);
  if (stageEnergy) stageEnergy.textContent = Number(state.targetFeatures.energy).toFixed(2);
  if (stageValence) stageValence.textContent = Number(state.targetFeatures.valence).toFixed(2);
  if (stageCircadian) stageCircadian.textContent = (state.timePeriod || "day").replace("_", " ").toUpperCase();
}

// ============================================================
// 12. 3D PERSPECTIVE CARD TILT EFFECT
// ============================================================
function init3DCardTilt() {
  const cards = document.querySelectorAll(".tilt-3d, .feature-card, .camera-card, .video-card, .about-card, .benchmark-card");
  cards.forEach(card => {
    if (card._tiltAttached) return;
    card._tiltAttached = true;

    card.addEventListener("mousemove", e => {
      const rect = card.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const xPercent = (x / rect.width) - 0.5;
      const yPercent = (y / rect.height) - 0.5;
      
      const rotX = (-yPercent * 6).toFixed(2);
      const rotY = (xPercent * 6).toFixed(2);
      
      card.style.transform = `perspective(1000px) rotateX(${rotX}deg) rotateY(${rotY}deg) translateZ(4px)`;
    });

    card.addEventListener("mouseleave", () => {
      card.style.transform = "perspective(1000px) rotateX(0deg) rotateY(0deg) translateZ(0)";
    });
  });
}
