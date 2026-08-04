async function loadPrediction() {
    try {
        const API = "http://localhost:5000/prediction";
        const response = await fetch(API);
        console.log(response.status);
        const data = await response.json();

        document.getElementById("occupancy").innerText = data.occupancy;
        const occ = document.getElementById("occupancy");

    if (data.occupancy === "LOW") {
        occ.style.color = "orange";
    }
    else if (data.occupancy === "MEDIUM") {
        occ.style.color = "blue";
    }
    else {
        occ.style.color = "green";
    }
        document.getElementById("confidence").innerText =
            data.confidence + "%";
        document.getElementById("ac").innerText = data.ac;
        document.getElementById("students").innerText = data.students;

        document.getElementById("temperature").innerText =
            data.temperature;

        document.getElementById("energySaving").innerText =
            data.energySaving ? "YES" : "NO";

        document.getElementById("time").innerText =
            data.time;

    } catch (error) {
        console.error(error);
    }
}

// Load immediately
loadPrediction();

// Refresh every second
setInterval(loadPrediction, 1000);