"use strict";

/* ==================================
   MIRSAD - Results Dashboard
   ================================== */

const $ = (id) => document.getElementById(id);

const TASK_NAMES = {
    damage_type: "Damage Type",
    damage_severity: "Damage Severity",
    detection: "Object Detection",
    segmentation: "Segmentation",
    fusion: "Fusion"
};

const MODEL_OWNERS = {
    "YOLOv8n": "Joud",
    "RetinaNet": "Lama",
    "SSD300": "Hoda",
    "MobileNetV2 U-Net": "Joud",
    "FCN-ResNet50": "Lama",
    "U-Net ResNet34": "Hoda",
    "Feature Fusion": "Team",
    "Model Fusion": "Team"
};

let currentResult = null;


/* ==================================
   Utility Functions
   ================================== */

function escapeHTML(value) {

    return String(value ?? "").replace(
        /[&<>"']/g,
        char => ({
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
        })[char]
    );
}

function formatLabel(value) {

    return String(value ?? "Unavailable")
        .replace(/_/g, " ");
}

function formatConfidence(value) {

    if (
        value === null ||
        value === undefined ||
        !Number.isFinite(Number(value))
    ) {
        return "N/A";
    }

    return (Number(value) * 100).toFixed(2) + "%";
}

function confidenceWidth(value) {

    if (value === null || value === undefined) {
        return 0;
    }

    const number = Number(value);

    if (!Number.isFinite(number)) {
        return 0;
    }

    return Math.max(0, Math.min(100, number * 100));
}

function formatTime(value) {

    if (
        value === null ||
        value === undefined ||
        !Number.isFinite(Number(value))
    ) {
        return "N/A";
    }

    const milliseconds = Number(value);

    if (milliseconds >= 1000) {

        return (milliseconds / 1000).toFixed(2) + " s";
    }

    return milliseconds.toFixed(2) + " ms";
}

function formatArea(value) {

    if (
        value === null ||
        value === undefined ||
        !Number.isFinite(Number(value))
    ) {
        return "N/A";
    }

    return Number(value).toFixed(2) + "%";
}


/* ==================================
   Model Information
   ================================== */

function getModelInfo(fullName) {

    let name = fullName;
    let owner = MODEL_OWNERS[fullName] || "";
    let version = "";

    const ownerMatch = name.match(
        /^(Lama|Hoda|Joud)\s+/
    );

    if (ownerMatch) {

        owner = ownerMatch[1];

        name = name.slice(ownerMatch[0].length);
    }

    const versions = [
        "Transfer Learning",
        "Fine-Tuning",
        "Improved",
        "Final",
        "without Dropout",
        "with Dropout"
    ];

    for (const item of versions) {

        if (name.endsWith(" " + item)) {

            version = item;

            name = name.slice(
                0,
                -(item.length + 1)
            );

            break;
        }
    }

    if (name === "CNN") {
        name = "Custom CNN";
    }

    return {
        name,
        owner,
        version
    };
}

function modelDisplayName(fullName) {

    const model = getModelInfo(fullName);

    const parts = [
        model.name,
        model.version,
        model.owner
    ].filter(Boolean);

    return parts.join(" - ");
}

function ownerText(owner) {

    if (!owner) return "";

    if (owner === "Team") {
        return "Team Model";
    }

    return owner + "'s Model";
}


/* ==================================
   Page States
   ================================== */

function showState(state) {

    const states = [
        "loading",
        "empty",
        "error",
        "content"
    ];

    states.forEach(item => {

        $("results-" + item).hidden =
            item !== state;
    });
}

function showError(message) {

    $("error-message").textContent = message;

    showState("error");
}


/* ==================================
   Result Image Validation
   ================================== */

function safeImageURL(url) {

    if (
        typeof url !== "string" ||
        !currentResult
    ) {
        return "";
    }

    const prefix =
        "/api/results/" +
        currentResult.result_id +
        "/images/";

    if (!url.startsWith(prefix)) {
        return "";
    }

    const filename = url.slice(prefix.length);

    if (!/^[a-zA-Z0-9_-]+\.png$/.test(filename)) {
        return "";
    }

    return url;
}

function getPanel(result, modelName) {

    return (result.panels || []).find(
        panel => panel.title.startsWith(
            modelName + " ·"
        )
    );
}

function imageMarkup(url, alt, className) {

    const safeURL = safeImageURL(url);

    if (!safeURL) {

        return `
            <p class="no-detections">
                Visualization unavailable.
            </p>
        `;
    }

    return `
        <img
            class="${escapeHTML(className)}"
            src="${escapeHTML(safeURL)}"
            alt="${escapeHTML(alt)}"
            loading="lazy"
        >
    `;
}


/* ==================================
   Task Groups
   ================================== */

function getTaskGroups(result) {

    const predictions = result.predictions || {};

    return {
        damage_type: predictions.damage_type || {},
        damage_severity: predictions.damage_severity || {},
        detection: result.detection || {},
        segmentation: result.segmentation || {},
        fusion: predictions.fusion || {}
    };
}


/* ==================================
   Inspection Overview
   ================================== */


function renderOverview(result, groups) {

    const selected =
        (result.selected_models || []).length;

    const completed =
        result.successful_models ?? 0;

    const errorCount =
        Object.keys(result.errors || {}).length;

    const partial =
        errorCount > 0 || completed < selected;

    $("inspection-status").classList.toggle(
        "partial",
        partial
    );

    $("status-title").textContent = partial
        ? "Inspection Completed with Notices"
        : "Inspection Completed";

    $("status-description").textContent = partial
        ? `${errorCount} model error(s). See inspection notices.`
        : "";

    $("status-description").hidden = !partial;

    $("completed-count").textContent = partial
        ? `${completed}/${selected} models`
        : `${completed} ${completed === 1 ? "model" : "models"}`;

    $("total-time").textContent =
        "Total: " + formatTime(result.analysis_ms);

    const original = (result.panels || []).find(
        panel => panel.title === "Original"
    );

    if (original) {

        $("original-image").src =
            safeImageURL(original.url);
    }

    const activeTasks = Object.entries(groups)
        .filter(([task, models]) =>
            Object.keys(models).length > 0
        );

    $("inspection-summary").innerHTML =
        activeTasks.map(([task, models]) => {

            const count = Object.keys(models).length;

            return `
                <div class="summary-row">

                    <span>
                        ${escapeHTML(TASK_NAMES[task])}
                    </span>

                    <strong>
                        ${count} ${count === 1 ? "model" : "models"}
                    </strong>

                </div>
            `;

        }).join("");

    $("selected-tasks").hidden = true;

    $("selected-tasks").innerHTML = "";

    $("summary-heading").hidden = false;

    $("inspection-summary").hidden = false;

    $("single-model-result").hidden = true;

    $("single-model-result").innerHTML = "";

    $("adaptive-overview").classList.remove(
        "single-model"
    );
}


/* ==================================
   Classification and Fusion Cards
   ================================== */

function renderPredictionCards(
    task,
    predictions,
    timings
) {

    const sectionID = task.replaceAll("_", "-");

    const section = $(sectionID + "-section");

    const container = $(sectionID + "-results");

    const entries = Object.entries(predictions);

    section.hidden = entries.length === 0;

    container.innerHTML = entries.map(
        ([fullName, prediction]) => {

            const model = getModelInfo(fullName);

            return `
                <article class="prediction-card">

                    <div class="model-header">

                        <div>

                            <h3 class="model-name">
                                ${escapeHTML(model.name)}
                            </h3>

                            <p class="model-owner">
                                ${escapeHTML(ownerText(model.owner))}
                            </p>

                        </div>

                        ${model.version ? `
                            <span class="model-version">
                                ${escapeHTML(model.version)}
                            </span>
                        ` : ""}

                    </div>

                    <p class="prediction-label">
                        Predicted Class
                    </p>

                    <div class="prediction-value">
                        ${escapeHTML(formatLabel(prediction.label))}
                    </div>

                    <div class="confidence-row">

                        <span>Prediction Confidence</span>

                        <strong>
                            ${formatConfidence(prediction.confidence)}
                        </strong>

                    </div>

                    <div class="confidence-track">

                        <div
                            class="confidence-fill"
                            style="width: ${confidenceWidth(prediction.confidence)}%"
                        ></div>

                    </div>

                    <div class="prediction-footer">

                        <span>Inference Time</span>

                        <strong>
                            ${formatTime(timings[fullName])}
                        </strong>

                    </div>

                </article>
            `;
        }
    ).join("");
}


/* ==================================
   Object Detection
   ================================== */

function renderDetection(result, detections, timings) {

    const entries = Object.entries(detections);

    $("detection-section").hidden =
        entries.length === 0;

    $("detection-results").innerHTML =
        entries.map(([name, boxes]) => {

            const model = getModelInfo(name);

            const panel = getPanel(result, name);

            const detectionItems = boxes.map(
                (box, index) => `

                    <div class="detection-item">

                        <span>
                            ${index + 1}.
                            ${escapeHTML(formatLabel(box.label))}
                        </span>

                        <strong>
                            ${formatConfidence(box.confidence)}
                        </strong>

                    </div>
                `
            ).join("");

            return `
                <article class="visual-card">

                    <div class="visual-card-header">

                        <h3>${escapeHTML(model.name)}</h3>

                        <p>${escapeHTML(ownerText(model.owner))}</p>

                    </div>

                    ${imageMarkup(
                        panel?.url,
                        name + " detection visualization",
                        "visual-image"
                    )}

                    <div class="visual-card-body">

                        <div class="area-metric">

                            <strong>${boxes.length}</strong>

                            <span>Detected Objects</span>

                        </div>

                        <div class="detection-list">

                            ${boxes.length
                                ? detectionItems
                                : `
                                    <p class="no-detections">
                                        No objects detected above
                                        the model confidence threshold.
                                    </p>
                                `
                            }

                        </div>

                        <div class="prediction-footer">

                            <span>Inference Time</span>

                            <strong>
                                ${formatTime(timings[name])}
                            </strong>

                        </div>

                    </div>

                </article>
            `;
        }).join("");
}


/* ==================================
   Segmentation
   ================================== */

function renderSegmentation(result, segments, timings) {

    const entries = Object.entries(segments);

    const original = (result.panels || []).find(
        panel => panel.title === "Original"
    );

    $("segmentation-section").hidden =
        entries.length === 0;

    $("segmentation-results").innerHTML =
        entries.map(([name, segment]) => {

            const model = getModelInfo(name);

            const panel = getPanel(result, name);

            return `
                <article class="visual-card">

                    <div class="visual-card-header">

                        <h3>${escapeHTML(model.name)}</h3>

                        <p>${escapeHTML(ownerText(model.owner))}</p>

                    </div>

                    <div class="image-pair">

                        <figure>

                            ${imageMarkup(
                                original?.url,
                                "Original road image",
                                "visual-image"
                            )}

                            <figcaption>
                                Original
                            </figcaption>

                        </figure>

                        <figure>

                            ${imageMarkup(
                                panel?.url,
                                name + " segmentation overlay",
                                "visual-image"
                            )}

                            <figcaption>
                                Segmentation Overlay
                            </figcaption>

                        </figure>

                    </div>

                    <div class="visual-card-body">

                        <div class="area-metric">

                            <strong>
                                ${formatArea(segment.damage_percentage)}
                            </strong>

                            <span>
                                Estimated Affected Image Area
                            </span>

                        </div>

                        <details class="mask-details">

                            <summary>
                                View Segmentation Mask
                            </summary>

                            <canvas
                                class="mask-image"
                                data-mask-url="${escapeHTML(
                                    safeImageURL(segment.mask_url)
                                )}"
                                aria-label="${escapeHTML(
                                    name + " segmentation mask"
                                )}"
                                role="img"
                            ></canvas>

                        </details>

                        <div class="prediction-footer">

                            <span>Inference Time</span>

                            <strong>
                                ${formatTime(timings[name])}
                            </strong>

                        </div>

                    </div>

                </article>
            `;
        }).join("");

    renderMasks();
}


/* ==================================
   Segmentation Mask Visualization
   ================================== */

function renderMasks() {

    document.querySelectorAll(
        "canvas[data-mask-url]"
    ).forEach(canvas => {

        const source = safeImageURL(
            canvas.dataset.maskUrl
        );

        if (!source) return;

        const image = new Image();

        image.onload = () => {

            canvas.width = image.naturalWidth;

            canvas.height = image.naturalHeight;

            const context = canvas.getContext(
                "2d",
                { willReadFrequently: true }
            );

            context.drawImage(image, 0, 0);

            const pixels = context.getImageData(
                0,
                0,
                canvas.width,
                canvas.height
            );

            const data = pixels.data;

            for (let i = 0; i < data.length; i += 4) {

                const classID = data[i];

                let color = [0, 0, 0];

                if (classID === 1) {
                    color = [255, 255, 255];
                }

                if (classID === 2) {
                    color = [30, 210, 140];
                }

                data[i] = color[0];
                data[i + 1] = color[1];
                data[i + 2] = color[2];
                data[i + 3] = 255;
            }

            context.putImageData(pixels, 0, 0);
        };

        image.onerror = () => {

            const message = document.createElement("p");

            message.textContent =
                "Segmentation mask unavailable.";

            canvas.replaceWith(message);
        };

        image.src = source;
    });
}


/* ==================================
   Side-by-Side Model Comparison
   ================================== */

/* ==================================
   Inference Timing
   ================================== */

function renderTiming(timings) {

    const entries = Object.entries(timings)
        .filter(([name, time]) =>
            time !== null &&
            Number.isFinite(Number(time)) &&
            Number(time) >= 0
        );

    $("timing-section").hidden =
        entries.length < 2;

    const maximum = Math.max(
        1,
        ...entries.map(([name, time]) =>
            Number(time)
        )
    );

    $("timing-results").innerHTML =
        entries.map(([name, time]) => `

            <div class="timing-row">

                <span class="timing-label">
                    ${escapeHTML(modelDisplayName(name))}
                </span>

                <strong class="timing-value">
                    ${formatTime(time)}
                </strong>

                <div class="timing-track">

                    <div
                        class="timing-fill"
                        style="width: ${Number(time) / maximum * 100}%"
                    ></div>

                </div>

            </div>

        `).join("");
}


/* ==================================
   Partial Errors
   ================================== */

function renderErrors(errors) {

    const entries = Object.entries(errors || {});

    $("partial-errors-section").hidden =
        entries.length === 0;

    $("partial-errors").innerHTML =
        entries.map(([model, message]) => `

            <div class="error-item">

                <strong>
                    ${escapeHTML(modelDisplayName(model))}
                </strong>

                <p>${escapeHTML(message)}</p>

            </div>

        `).join("");
}


/* ==================================
   Render Complete Results
   ================================== */


function applyAdaptiveLayout(result, groups) {

    const selected =
        (result.selected_models || []).length;

    const completed =
        result.successful_models ?? 0;

    const predictionTasks = [
        "damage_type",
        "damage_severity",
        "fusion"
    ];

    if (selected === 1 && completed === 1) {

        const activeTask = predictionTasks.find(
            task => Object.keys(groups[task]).length === 1
        );

        if (activeTask) {

            const sectionID =
                activeTask.replaceAll("_", "-");

            const source =
                $(sectionID + "-results");

            const predictionCard =
                source.querySelector(".prediction-card");

            if (predictionCard) {

                $("single-model-result").appendChild(
                    predictionCard
                );

                $("single-model-result").hidden = false;

                $("inspection-summary").hidden = true;

                $("selected-tasks").hidden = true;

                $("adaptive-overview").classList.add(
                    "single-model"
                );

                const heading = $("summary-heading");

                heading.querySelector(
                    ".section-kicker"
                ).textContent = "ANALYSIS RESULT";

                heading.querySelector(
                    "h2"
                ).textContent = TASK_NAMES[activeTask];

                $(sectionID + "-section").hidden = true;
            }
        }
    }

    Object.entries(groups).forEach(
        ([task, models]) => {

            const sectionID =
                task.replaceAll("_", "-");

            const section =
                $(sectionID + "-section");

            const count =
                Object.keys(models).length;

            if (count > 1) {

                const heading = section.querySelector(
                    ".section-heading h2"
                );

                heading.textContent =
                    TASK_NAMES[task] + " Comparison";
            }
        }
    );
}


function renderResults(result) {

    currentResult = result;

    const groups = getTaskGroups(result);

    const timings = result.timings_ms || {};

    renderOverview(result, groups);

    renderPredictionCards(
        "damage_type",
        groups.damage_type,
        timings
    );

    renderPredictionCards(
        "damage_severity",
        groups.damage_severity,
        timings
    );

    renderDetection(
        result,
        groups.detection,
        timings
    );

    renderSegmentation(
        result,
        groups.segmentation,
        timings
    );

    renderPredictionCards(
        "fusion",
        groups.fusion,
        timings
    );

    renderTiming(timings);

    renderErrors(result.errors);


    applyAdaptiveLayout(result, groups);

    showState("content");

}


/* ==================================
   Download Inspection Results
   ================================== */

function downloadResults() {

    if (!currentResult) return;

    const blob = new Blob(
        [JSON.stringify(currentResult, null, 4)],
        { type: "application/json" }
    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;

    link.download =
        "MIRSAD_Inspection_" +
        currentResult.result_id.slice(0, 8) +
        ".json";

    document.body.appendChild(link);

    link.click();

    link.remove();

    setTimeout(() => URL.revokeObjectURL(url), 1000);
}


/* ==================================
   Load Results from Flask API
   ================================== */

async function loadResults() {

    const params = new URLSearchParams(
        window.location.search
    );

    const resultID = params.get("id");

    if (!resultID) {

        showState("empty");

        return;
    }

    if (!/^[a-f0-9]{32}$/.test(resultID)) {

        showError("Invalid inspection reference.");

        return;
    }

    showState("loading");

    try {

        const response = await fetch(
            "/api/results/" + resultID,
            {
                method: "GET",
                cache: "no-store"
            }
        );

        if (response.status === 404) {

            throw new Error(
                "The requested inspection was not found."
            );
        }

        if (!response.ok) {

            throw new Error(
                "Unable to retrieve inspection data."
            );
        }

        const result = await response.json();

        if (result.result_id !== resultID) {

            throw new Error(
                "Invalid inspection data received."
            );
        }

        renderResults(result);

    } catch (error) {

        console.error("MIRSAD:", error);

        showError(
            error.message ||
            "An unexpected error occurred."
        );
    }
}


/* ==================================
   Initialization
   ================================== */

document.addEventListener("DOMContentLoaded", () => {

    $("download-results").addEventListener(
        "click",
        downloadResults
    );

    loadResults();
});



/* ==========================================
   MIRSAD_STUDENT_NAME_CLEANER_V1
   Display-only student name removal
   ========================================== */

(function () {

    if (window.__mirsadNameCleanerInstalled) {
        return;
    }

    window.__mirsadNameCleanerInstalled = true;

    const studentNames = "Hoda|Lama|Joud";

    const ownerLabel = new RegExp(
        "^\\s*(?:" + studentNames + ")\\s*['’]s\\s+Model\\s*$",
        "i"
    );

    const ownerPhrase = new RegExp(
        "\\b(?:" + studentNames + ")\\s*['’]s\\s+Model\\b",
        "gi"
    );

    const nameSuffix = new RegExp(
        "\\s*[-–—|:]\\s*(?:" + studentNames + ")\\s*$",
        "i"
    );

    const namePrefix = new RegExp(
        "^\\s*(?:" + studentNames + ")\\s*[-–—|:]\\s*",
        "i"
    );

    const ownerSelectors = [
        ".model-owner",
        ".model-owner-label",
        ".model-attribution",
        ".model-author"
    ].join(",");


    // Clean visible model labels only.
    function cleanModelText(value) {

        let cleaned = String(value);

        cleaned = cleaned.replace(ownerPhrase, "");

        cleaned = cleaned.replace(nameSuffix, "");

        cleaned = cleaned.replace(namePrefix, "");

        cleaned = cleaned.replace(/\s{2,}/g, " ");

        return cleaned;
    }


    // Remove standalone student ownership labels.
    function hideOwnerElements(root) {

        if (root.nodeType !== Node.ELEMENT_NODE &&
            root.nodeType !== Node.DOCUMENT_NODE) {
            return;
        }

        if (root.matches &&
            root.matches(ownerSelectors)) {

            root.hidden = true;
            root.setAttribute("aria-hidden", "true");
        }

        if (root.querySelectorAll) {

            root.querySelectorAll(ownerSelectors).forEach(
                element => {
                    element.hidden = true;
                    element.setAttribute("aria-hidden", "true");
                }
            );
        }
    }


    // Clean text nodes without changing model identifiers.
    function cleanTextNode(node) {

        if (!node || node.nodeType !== Node.TEXT_NODE) {
            return;
        }

        const parent = node.parentElement;

        if (!parent) return;

        if (parent.closest(
            "script, style, textarea, input, pre, code"
        )) {
            return;
        }

        const original = node.nodeValue;

        // Hide standalone labels such as Hoda's Model.
        if (ownerLabel.test(original.trim())) {

            parent.hidden = true;
            parent.setAttribute("aria-hidden", "true");

            return;
        }

        const cleaned = cleanModelText(original);

        if (cleaned !== original) {
            node.nodeValue = cleaned;
        }
    }


    // Process existing and newly rendered results.
    function processNode(root) {

        if (root.nodeType === Node.TEXT_NODE) {

            cleanTextNode(root);

            return;
        }

        if (root.nodeType !== Node.ELEMENT_NODE &&
            root.nodeType !== Node.DOCUMENT_NODE) {
            return;
        }

        hideOwnerElements(root);

        const walker = document.createTreeWalker(
            root,
            NodeFilter.SHOW_TEXT
        );

        let node;

        while (node = walker.nextNode()) {
            cleanTextNode(node);
        }
    }


    function initializeCleaner() {

        if (!document.body) return;

        // Clean current page.
        processNode(document.body);

        // Clean cards rendered later by the Results API.
        const observer = new MutationObserver(records => {

            records.forEach(record => {

                if (record.type === "characterData") {

                    cleanTextNode(record.target);

                }

                record.addedNodes.forEach(processNode);

            });

        });

        observer.observe(document.body, {
            childList: true,
            subtree: true,
            characterData: true
        });

        window.__mirsadNameObserver = observer;

        console.log(
            "MIRSAD: Student names hidden from result labels."
        );
    }


    if (document.readyState === "loading") {

        document.addEventListener(
            "DOMContentLoaded",
            initializeCleaner,
            { once: true }
        );

    } else {

        initializeCleaner();
    }

})();

/* End student name cleanup */
