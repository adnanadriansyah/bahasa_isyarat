const GESTURES = {
    berpikir: { emoji: "\u{1F914}", desc: "Berpikir / Thinking", color: "#00c8ff" },
    berdoa: { emoji: "\u{1F64F}", desc: "Berdoa / Praying", color: "#ff9600" },
    pergi: { emoji: "\u{1F6B6}", desc: "Pergi / Going", color: "#00ff78" },
    berapa: { emoji: "\u2753", desc: "Berapa / How Many", color: "#ff32ff" },
    duduk: { emoji: "\u{1FA91}", desc: "Duduk / Sit", color: "#3232ff" },
};

const MAX_FRAMES = 30;
let landmarksBuffer = [];
let predictionHistory = [];
let isTracking = false;
let animFrameId = null;
let stream = null;
let quizState = {
    current: null,
    correct: 0,
    total: 0,
    answered: false,
};
let history = [];

// Navigation
document.querySelectorAll(".nav-link").forEach((link) => {
    link.addEventListener("click", () => {
        document.querySelectorAll(".nav-link").forEach((l) => l.classList.remove("active"));
        link.classList.add("active");
        document.querySelectorAll(".section").forEach((s) => s.classList.remove("active"));
        const section = document.getElementById(link.dataset.section);
        if (section) section.classList.add("active");
        if (link.dataset.section === "camera") startCamera();
        else if (link.dataset.section === "practice") {
            document.getElementById("practice").classList.add("active");
            startCamera();
        } else stopCamera();
    });
});

// Camera
async function startCamera() {
    if (stream) return;
    try {
        stream = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 480, facingMode: "user" },
        });
        const video = document.getElementById("webcam");
        video.srcObject = stream;
        await video.play();
        document.getElementById("statusDot").classList.add("active");
        document.getElementById("camStatus").textContent = "Camera active";
        initHandTracking();
    } catch (e) {
        console.error("Camera error:", e);
        document.getElementById("camStatus").textContent = "Camera not available";
    }
}

function stopCamera() {
    if (animFrameId) {
        cancelAnimationFrame(animFrameId);
        animFrameId = null;
    }
    if (stream) {
        stream.getTracks().forEach((t) => t.stop());
        stream = null;
    }
    const video = document.getElementById("webcam");
    if (video) video.srcObject = null;
    document.getElementById("statusDot").classList.remove("active");
    document.getElementById("camStatus").textContent = "Camera off";
    isTracking = false;
}

// MediaPipe Hand Tracking
async function initHandTracking() {
    const video = document.getElementById("webcam");
    const canvas = document.getElementById("overlay");
    const ctx = canvas.getContext("2d");

    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;

    const hands = new Hands({
        locateFile: (file) =>
            `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
    });

    hands.setOptions({
        maxNumHands: 1,
        modelComplexity: 1,
        minDetectionConfidence: 0.6,
        minTrackingConfidence: 0.5,
    });

    hands.onResults((results) => onHandResults(results, ctx, canvas));

    const camera = new Camera(video, {
        onFrame: async () => {
            try {
                await hands.send({ image: video });
            } catch (e) {}
        },
        width: 640,
        height: 480,
    });
    camera.start();
}

function onHandResults(results, ctx, canvas) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
        const landmarks = results.multiHandLandmarks[0];
        drawLandmarks(ctx, landmarks, canvas.width, canvas.height);

        const feats = [];
        for (const pt of landmarks) {
            feats.push(pt.x);
            feats.push(pt.y);
        }
        landmarksBuffer.push(feats);
        if (landmarksBuffer.length > MAX_FRAMES * 2) {
            landmarksBuffer = landmarksBuffer.slice(-MAX_FRAMES);
        }

        const progress = Math.min(landmarksBuffer.length / MAX_FRAMES, 1);
        document.getElementById("progressFill").style.width = `${progress * 100}%`;

        if (landmarksBuffer.length >= MAX_FRAMES) {
            sendPrediction();
        }
    } else {
        document.getElementById("progressFill").style.width = "0%";
    }
}

const CONNECTIONS = [
    [0, 1],[1, 2],[2, 3],[3, 4],
    [0, 5],[5, 6],[6, 7],[7, 8],
    [5, 9],[9, 10],[10, 11],[11, 12],
    [9, 13],[13, 14],[14, 15],[15, 16],
    [13, 17],[17, 18],[18, 19],[19, 20],
    [0, 17],
];

function drawLandmarks(ctx, landmarks, w, h) {
    const points = landmarks.map((p) => ({ x: p.x * w, y: p.y * h }));
    for (const [i, j] of CONNECTIONS) {
        if (points[i] && points[j]) {
            ctx.beginPath();
            ctx.moveTo(points[i].x, points[i].y);
            ctx.lineTo(points[j].x, points[j].y);
            ctx.strokeStyle = "rgba(108, 92, 231, 0.5)";
            ctx.lineWidth = 2;
            ctx.stroke();
        }
    }
    for (const p of points) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 4, 0, 2 * Math.PI);
        ctx.fillStyle = "#a29bfe";
        ctx.fill();
        ctx.strokeStyle = "rgba(255,255,255,0.3)";
        ctx.lineWidth = 1;
        ctx.stroke();
    }
}

let predictionCooldown = false;

async function sendPrediction() {
    if (predictionCooldown) return;
    predictionCooldown = true;

    try {
        const res = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ landmarks: landmarksBuffer.slice(-MAX_FRAMES) }),
        });
        const data = await res.json();
        if (data.prediction) {
            updatePredictionUI(data);
        }
    } catch (e) {
        console.error("Prediction error:", e);
    }

    setTimeout(() => { predictionCooldown = false; }, 200);
}

function updatePredictionUI(data) {
    const g = GESTURES[data.prediction] || {};
    const emoji = data.emoji || g.emoji || "\u{1F3AF}";
    const label = data.prediction;
    const desc = data.description || label;
    const conf = data.confidence || 0;
    const color = data.color || g.color || "#6c5ce7";

    document.getElementById("predEmoji").textContent = emoji;
    document.getElementById("predEmoji").classList.remove("idle");
    document.getElementById("predLabel").textContent = label.toUpperCase();
    document.getElementById("predDesc").textContent = desc;
    document.getElementById("predLabel").style.color = color;

    const confPct = (conf * 100).toFixed(0);
    document.getElementById("predConf").textContent = `${confPct}% confident`;
    document.getElementById("confFill").style.width = `${confPct}%`;
    document.getElementById("confFill").style.background = color;

    predictionHistory.push({ emoji, label, conf, time: new Date() });
    if (predictionHistory.length > 50) predictionHistory.shift();
    updateHistory();

    history.push({ emoji, label, conf: confPct, time: new Date() });
    if (history.length > 20) history.shift();
    updateHistory();
}

function updateHistory() {
    const list = document.getElementById("historyList");
    list.innerHTML = history
        .slice()
        .reverse()
        .map(
            (h) => `
            <div class="history-item">
                <span class="h-emoji">${h.emoji}</span>
                <span class="h-label">${h.label.toUpperCase()}</span>
                <span class="h-conf">${h.conf}%</span>
                <span class="h-time">${h.time.toLocaleTimeString()}</span>
            </div>`
        )
        .join("");
}

// Quiz
function startQuiz() {
    quizState.correct = 0;
    quizState.total = 0;
    quizState.answered = false;
    document.getElementById("quizScore").style.display = "none";
    nextQuiz();
}

function nextQuiz() {
    const keys = Object.keys(GESTURES);
    const target = keys[Math.floor(Math.random() * keys.length)];
    const options = [target];
    while (options.length < 4) {
        const r = keys[Math.floor(Math.random() * keys.length)];
        if (!options.includes(r)) options.push(r);
    }
    options.sort(() => Math.random() - 0.5);

    quizState.current = target;
    quizState.answered = false;

    document.getElementById("quizEmoji").textContent = GESTURES[target].emoji;
    document.getElementById("quizQuestion").textContent =
        "Apa arti isyarat ini? (What does this gesture mean?)";

    const container = document.getElementById("quizOptions");
    container.innerHTML = options
        .map(
            (o) =>
                `<button class="quiz-option" data-value="${o}">${GESTURES[o].desc}</button>`
        )
        .join("");

    document.querySelectorAll(".quiz-option").forEach((btn) => {
        btn.addEventListener("click", (e) => answerQuiz(e, target));
    });
}

function answerQuiz(e, target) {
    if (quizState.answered) return;
    quizState.answered = true;
    quizState.total++;

    const selected = e.currentTarget.dataset.value;
    const isCorrect = selected === target;

    if (isCorrect) quizState.correct++;

    document.querySelectorAll(".quiz-option").forEach((btn) => {
        btn.disabled = true;
        if (btn.dataset.value === target) btn.classList.add("correct");
        else if (btn.dataset.value === selected && !isCorrect)
            btn.classList.add("wrong");
    });

    document.getElementById("quizCorrect").textContent = quizState.correct;
    document.getElementById("quizTotal").textContent = quizState.total;

    setTimeout(nextQuiz, 1200);
}

// Init
document.addEventListener("DOMContentLoaded", () => {
    startQuiz();
});
