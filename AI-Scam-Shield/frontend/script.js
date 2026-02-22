let mediaRecorder;
let audioChunks = [];

// ============================
// 🎤 MICROPHONE RECORDING
// ============================

document.getElementById("startBtn").addEventListener("click", async () => {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream);
    audioChunks = [];

    mediaRecorder.ondataavailable = e => {
        audioChunks.push(e.data);
    };

    mediaRecorder.onstop = () => {
        const audioBlob = new Blob(audioChunks, { type: "audio/wav" });
        sendToBackend(audioBlob, "Live Recording");
    };

    mediaRecorder.start();
    document.getElementById("startBtn").disabled = true;
    document.getElementById("stopBtn").disabled = false;
});

document.getElementById("stopBtn").addEventListener("click", () => {
    mediaRecorder.stop();
    document.getElementById("startBtn").disabled = false;
    document.getElementById("stopBtn").disabled = true;
});

// ============================
// 📁 FILE UPLOAD
// ============================

async function uploadAudio() {
    const fileInput = document.getElementById("audioFile");
    const file = fileInput.files[0];

    if (!file) {
        alert("Select audio file");
        return;
    }

    sendToBackend(file, file.name);
}

// ============================
// 🚀 SEND AUDIO TO BACKEND
// ============================

async function sendToBackend(audioFile, fileName) {

    document.getElementById("loading").style.display = "block";

    const formData = new FormData();
    formData.append("file", audioFile);

    try {
        const response = await fetch("http://127.0.0.1:5000/predict_voice", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        // 🔥 DEBUG (leave this for now)
        console.log("Backend Response:", data);

        if (data.error) {
            throw new Error(data.error);
        }

        displayResult(data, fileName);

    } catch (error) {
        document.getElementById("loading").style.display = "none";
        alert("Error: " + error.message);
        console.error(error);
    }
}

// ============================
// 📊 DISPLAY RESULT
// ============================

function displayResult(data, fileName) {

    const resultBox = document.getElementById("resultBox");
    const resultText = document.getElementById("resultText");
    const confidenceText = document.getElementById("confidenceText");
    const meterFill = document.getElementById("meter-fill");
    const riskText = document.getElementById("riskText");
    const explanation = document.getElementById("explanation");

    document.getElementById("loading").style.display = "none";
    resultBox.style.display = "block";

    const confidence = parseFloat(data.confidence) * 100;

    if (isNaN(confidence)) {
        resultText.innerText = "Prediction Error";
        confidenceText.innerText = "Model Confidence: 0%";
        riskText.innerText = "Confidence Level: 0%";
        return;
    }

    resultText.innerText = data.result;
    confidenceText.innerText = "Model Confidence: " + confidence.toFixed(2) + "%";

    meterFill.style.width = confidence.toFixed(2) + "%";
    riskText.innerText = "Confidence Level: " + confidence.toFixed(2) + "%";

    if (data.result.includes("FAKE")) {
        meterFill.style.background = "red";
        explanation.innerText = "AI-generated deepfake speech patterns detected.";
    } else {
        meterFill.style.background = "green";
        explanation.innerText = "Natural human speech characteristics detected.";
    }

    addToHistory(fileName, confidence.toFixed(2), data.result);
}

// ============================
// 📜 THREAT HISTORY LOG
// ============================

function addToHistory(fileName, confidence, result) {

    const tableBody = document.getElementById("historyTable").getElementsByTagName("tbody")[0];
    const row = tableBody.insertRow();

    row.insertCell(0).innerText = new Date().toLocaleString();
    row.insertCell(1).innerText = fileName;
    row.insertCell(2).innerText = confidence + "%";
    row.insertCell(3).innerText = result;
}