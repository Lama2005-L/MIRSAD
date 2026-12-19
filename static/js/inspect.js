document.addEventListener("DOMContentLoaded", async () => {

    const imageInput = document.getElementById("imageInput");
    const uploadZone = document.getElementById("uploadZone");
    const browseButton = document.getElementById("browseButton");
    const previewContainer = document.getElementById("previewContainer");
    const imagePreview = document.getElementById("imagePreview");
    const imageName = document.getElementById("imageName");
    const imageDetails = document.getElementById("imageDetails");
    const changeImage = document.getElementById("changeImage");

    const imageError = document.getElementById("imageError");
    const inspectionError = document.getElementById("inspectionError");

    const taskCheckboxes = document.querySelectorAll(".task-checkbox");
    const modelContainer = document.getElementById("modelContainer");

    const selectAllButton = document.getElementById("selectAllModels");
    const clearAllButton = document.getElementById("clearAllModels");

    const selectionSummary = document.getElementById("selectionSummary");
    const runButton = document.getElementById("runInspection");
    const inspectionForm = document.getElementById("inspectionForm");
    const loadingOverlay = document.getElementById("loadingOverlay");

    let selectedFile = null;
    let previewURL = null;
    let modelCatalog = {};
    let catalogReady = false;
    let isProcessing = false;
    let imageRequest = 0;

    const selectedModels = new Set();

    const MAX_FILE_SIZE = 10 * 1024 * 1024;
    const MAX_PIXELS = 16000000;

    const taskNames = {
        damage_type: "Damage Type",
        damage_severity: "Damage Severity",
        detection: "Object Detection",
        segmentation: "Segmentation",
        fusion: "Fusion"
    };

    /* =========================
       Error Handling
       ========================= */

    function showError(element, message) {
        element.textContent = message;
        element.hidden = false;
    }

    function hideError(element) {
        element.textContent = "";
        element.hidden = true;
    }

    /* =========================
       Load Model Catalog
       ========================= */

    try {

        const response = await fetch(
            "/static/js/model_catalog.json"
        );

        if (!response.ok) {
            throw new Error("Catalog unavailable");
        }

        modelCatalog = await response.json();
        catalogReady = true;

    } catch (error) {

        showError(
            inspectionError,
            "Unable to load the model catalog. Please refresh the page."
        );
    }

    /* =========================
       Image Upload & Validation
       ========================= */

    function clearImage() {

        selectedFile = null;

        if (previewURL) {
            URL.revokeObjectURL(previewURL);
            previewURL = null;
        }

        imagePreview.removeAttribute("src");
        previewContainer.hidden = true;
        uploadZone.hidden = false;

        updateSummary();
    }

    function handleImage(file) {

        if (!file) return;

        const requestId = ++imageRequest;

        hideError(imageError);
        hideError(inspectionError);

        clearImage();

        const allowedTypes = [
            "image/jpeg",
            "image/png"
        ];

        if (!allowedTypes.includes(file.type)) {

            showError(
                imageError,
                "Please upload a JPG or PNG image."
            );

            return;
        }

        if (file.size > MAX_FILE_SIZE) {

            showError(
                imageError,
                "The image must not exceed 10 MB."
            );

            return;
        }

        const temporaryURL = URL.createObjectURL(file);

        const testImage = new Image();

        testImage.onload = () => {

            if (requestId !== imageRequest) {
                URL.revokeObjectURL(temporaryURL);
                return;
            }

            const width = testImage.naturalWidth;
            const height = testImage.naturalHeight;

            if (width * height > MAX_PIXELS) {

                URL.revokeObjectURL(temporaryURL);

                showError(
                    imageError,
                    "Image resolution must not exceed 16 megapixels."
                );

                return;
            }

            selectedFile = file;
            previewURL = temporaryURL;

            imagePreview.src = previewURL;
            imageName.textContent = file.name;

            imageDetails.textContent =
                width + " × " + height + " px · " +
                (file.size / 1024 / 1024).toFixed(2) +
                " MB";

            uploadZone.hidden = true;
            previewContainer.hidden = false;

            updateSummary();
        };

        testImage.onerror = () => {

            URL.revokeObjectURL(temporaryURL);

            if (requestId !== imageRequest) return;

            showError(
                imageError,
                "Unable to read this image. Please try another file."
            );
        };

        testImage.src = temporaryURL;
    }

    browseButton.addEventListener("click", () => {
        imageInput.value = "";
        imageInput.click();
    });

    changeImage.addEventListener("click", () => {
        imageInput.value = "";
        imageInput.click();
    });

    imageInput.addEventListener("change", () => {
        handleImage(imageInput.files[0]);
    });

    uploadZone.addEventListener("dragover", event => {

        event.preventDefault();
        uploadZone.classList.add("dragover");
    });

    uploadZone.addEventListener("dragleave", () => {

        uploadZone.classList.remove("dragover");
    });

    uploadZone.addEventListener("drop", event => {

        event.preventDefault();

        uploadZone.classList.remove("dragover");

        handleImage(event.dataTransfer.files[0]);
    });

    /* =========================
       Task Selection
       ========================= */

    function getSelectedTasks() {

        return Array.from(taskCheckboxes)
            .filter(checkbox => checkbox.checked)
            .map(checkbox => checkbox.value);
    }

    function getActiveModels() {

        return getSelectedTasks().flatMap(
            task => modelCatalog[task] || []
        );
    }

    /* =========================
       Organize Model Families
       ========================= */


    function getModelGroup(model, task) {

        const parts = model.split(" ");
        const members = ["Lama", "Hoda", "Joud"];

        if (members.includes(parts[0])) {

            const owner = parts[0];
            const family = parts[1];

            const classical = [
                "HOG", "SIFT", "LBP",
                "ORB", "Gabor"
            ];

            if (classical.includes(family)) {

                return {
                    key: owner + " " + family,
                    title: family,
                    variant: parts.slice(2).join(" "),
                    icon: "classical"
                };
            }

            if (family === "CNN") {

                const cnnNumber = owner === "Joud"
                    ? "01" : "02";

                return {
                    key: owner + " CNN",

                    title: task === "damage_severity"
                        ? "Custom CNN"
                        : "Custom CNN " + cnnNumber,

                    variant: parts.slice(2).join(" "),
                    icon: "cnn"
                };
            }

            return {
                key: owner + " " + family,
                title: family,
                variant: parts.slice(2).join(" "),
                icon: "deep"
            };
        }

        return {
            key: model,
            title: model,
            variant: "Select Model",
            icon: task
        };
    }

    function getIcon(type) {

        const paths = {

            deep:
                '<circle cx="12" cy="12" r="3"/>' +
                '<circle cx="4" cy="5" r="2"/>' +
                '<circle cx="20" cy="5" r="2"/>' +
                '<circle cx="4" cy="19" r="2"/>' +
                '<circle cx="20" cy="19" r="2"/>' +
                '<path d="M6 6l4 4m4 0l4-4M6 18l4-4m4 0l4 4"/>',

            classical:
                '<rect x="5" y="5" width="14" height="14" rx="2"/>' +
                '<rect x="9" y="9" width="6" height="6"/>' +
                '<path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/>',

            cnn:
                '<rect x="3" y="3" width="7" height="7" rx="1"/>' +
                '<rect x="14" y="3" width="7" height="7" rx="1"/>' +
                '<rect x="3" y="14" width="7" height="7" rx="1"/>' +
                '<rect x="14" y="14" width="7" height="7" rx="1"/>',

            detection:
                '<path d="M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6"/>' +
                '<rect x="8" y="8" width="8" height="8"/>',

            segmentation:
                '<path d="M12 3l9 5-9 5-9-5 9-5z"/>' +
                '<path d="M3 12l9 5 9-5M3 16l9 5 9-5"/>',

            fusion:
                '<circle cx="5" cy="5" r="3"/>' +
                '<circle cx="19" cy="5" r="3"/>' +
                '<circle cx="12" cy="19" r="3"/>' +
                '<path d="M7 7l5 9m5-9l-5 9"/>'
        };

        return '<svg viewBox="0 0 24 24" ' +
            'fill="none" stroke="currentColor" ' +
            'stroke-width="1.5" stroke-linecap="round" ' +
            'stroke-linejoin="round">' +
            (paths[type] || paths.deep) +
            '</svg>';
    }

    /* =========================
       Dynamic Model Cards
       ========================= */


    const expandedGroups = new Set();

    function renderModels() {

        const selectedTasks = getSelectedTasks();

        modelContainer.replaceChildren();

        if (!catalogReady) {
            updateSummary();
            return;
        }

        if (!selectedTasks.length) {

            modelContainer.innerHTML = `
                <div class="empty-models">
                    <h3>Explore available models</h3>
                    <p>Select an inspection task
                    to get started.</p>
                </div>
            `;

            updateSummary();
            return;
        }

        selectedTasks.forEach(task => {

            const section = document.createElement("section");
            section.className = "model-section";

            const models = modelCatalog[task] || [];

            const title = document.createElement("h3");
            title.className = "model-section-title";

            title.textContent =
                taskNames[task] + " · " +
                models.length + " available models";

            section.appendChild(title);

            const grid = document.createElement("div");
            grid.className = "model-grid";

            const groups = new Map();

            models.forEach(model => {

                const info = getModelGroup(model, task);

                if (!groups.has(info.key)) {

                    groups.set(info.key, {
                        ...info,
                        variants: []
                    });
                }

                groups.get(info.key).variants.push({
                    name: model,
                    label: info.variant
                });
            });

            groups.forEach(group => {

                const groupId = task + ":" + group.key;

                const card = document.createElement("div");
                card.className = "model-group";

                const header = document.createElement("div");
                header.className = "model-group-header";

                const icon = document.createElement("span");
                icon.className = "model-icon";
                icon.innerHTML = getIcon(group.icon);

                const status = document.createElement("span");
                status.className = "model-status";
                status.setAttribute("aria-hidden", "true");

                const info = document.createElement("div");
                info.className = "model-group-info";

                const name = document.createElement("strong");
                name.textContent = group.title;

                const subtitle = document.createElement("small");

                const variantCount = group.variants.length;

                subtitle.textContent = variantCount > 1
                    ? variantCount + " available versions"
                    : "Single model";

                info.append(name, subtitle);
                header.append(icon, status, info);

                card.appendChild(header);


                /* Version selection */

                const variants = document.createElement("div");

                variants.className = "model-variants";

                const toggle = document.createElement("button");

                toggle.type = "button";
                toggle.className = "version-toggle";

                const toggleText = document.createElement("span");

                const toggleArrow = document.createElement("span");

                toggleArrow.innerHTML = `
                    <svg viewBox="0 0 24 24"
                         fill="none"
                         stroke="currentColor"
                         stroke-width="1.8">
                        <path d="M6 9l6 6 6-6"/>
                    </svg>
                `;

                function refreshCard() {

                    const count = group.variants.filter(
                        variant => selectedModels.has(variant.name)
                    ).length;

                    card.classList.toggle(
                        "selected",
                        count > 0
                    );

                    if (variantCount === 1) {

                        toggleText.textContent = count
                            ? "Selected"
                            : "Select Model";

                        toggle.setAttribute(
                            "aria-pressed",
                            String(count > 0)
                        );

                    } else {

                        toggleText.textContent = count
                            ? count + " of " +
                              variantCount + " selected"
                            : "Choose versions";
                    }
                }


                /* Single-model cards */

                if (variantCount === 1) {

                    toggle.classList.add("single-model-toggle");
                    toggle.appendChild(toggleText);

                    toggle.addEventListener("click", () => {

                        const modelName = group.variants[0].name;

                        if (selectedModels.has(modelName)) {
                            selectedModels.delete(modelName);
                        } else {
                            selectedModels.add(modelName);
                        }

                        refreshCard();
                        updateSummary();
                    });

                    card.appendChild(toggle);

                } else {


                    /* Multi-version cards */

                    toggle.append(toggleText, toggleArrow);

                    const isExpanded = expandedGroups.has(groupId);

                    variants.hidden = !isExpanded;

                    toggle.setAttribute(
                        "aria-expanded",
                        String(isExpanded)
                    );

                    toggle.addEventListener("click", () => {

                        const expanded =
                            toggle.getAttribute("aria-expanded")
                            === "true";

                        toggle.setAttribute(
                            "aria-expanded",
                            String(!expanded)
                        );

                        variants.hidden = expanded;

                        if (expanded) {
                            expandedGroups.delete(groupId);
                        } else {
                            expandedGroups.add(groupId);
                        }
                    });

                    group.variants.forEach(variant => {

                        const label =
                            document.createElement("label");

                        label.className = "model-option";

                        const checkbox =
                            document.createElement("input");

                        checkbox.type = "checkbox";
                        checkbox.className = "model-checkbox";
                        checkbox.value = variant.name;

                        checkbox.checked =
                            selectedModels.has(variant.name);

                        const text =
                            document.createElement("span");

                        text.textContent = variant.label;

                        checkbox.addEventListener(
                            "change", () => {

                                if (checkbox.checked) {

                                    selectedModels.add(
                                        variant.name
                                    );

                                } else {

                                    selectedModels.delete(
                                        variant.name
                                    );
                                }

                                refreshCard();
                                updateSummary();
                            }
                        );

                        label.append(checkbox, text);
                        variants.appendChild(label);
                    });

                    card.append(toggle, variants);
                }

                refreshCard();
                grid.appendChild(card);
            });

            section.appendChild(grid);
            modelContainer.appendChild(section);
        });

        updateSummary();
    }

    taskCheckboxes.forEach(checkbox => {

        checkbox.addEventListener("change", () => {

            if (!checkbox.checked) {

                (modelCatalog[checkbox.value] || [])
                    .forEach(model => {
                        selectedModels.delete(model);
                    });
            }

            renderModels();
        });
    });

    selectAllButton.addEventListener("click", () => {

        getActiveModels().forEach(model => {
            selectedModels.add(model);
        });

        renderModels();
    });

    clearAllButton.addEventListener("click", () => {

        selectedModels.clear();
        renderModels();
    });

    /* =========================
       Inspection Summary
       ========================= */

    function updateSummary() {

        const taskCount = getSelectedTasks().length;
        const modelCount = selectedModels.size;

        selectionSummary.textContent =
            taskCount + " tasks selected · " +
            modelCount + " models selected";

        runButton.disabled = !(
            catalogReady &&
            selectedFile &&
            taskCount > 0 &&
            modelCount > 0 &&
            !isProcessing
        );
    }

    /* =========================
       Submit Inspection
       ========================= */

    inspectionForm.addEventListener("submit", async event => {

        event.preventDefault();

        hideError(inspectionError);

        if (isProcessing) return;

        if (!selectedFile || selectedModels.size === 0) {

            showError(
                inspectionError,
                "Please upload an image and select at least one model."
            );

            return;
        }

        const formData = new FormData();

        formData.append("image", selectedFile);

        formData.append(
            "models",
            JSON.stringify(Array.from(selectedModels))
        );

        isProcessing = true;
        loadingOverlay.hidden = false;

        updateSummary();

        try {

            const response = await fetch("/api/inspect", {

                method: "POST",
                body: formData
            });

            if (!response.ok) {

                const errorData = await response.json()
                    .catch(() => ({}));

                throw new Error(
                    errorData.error ||
                    "Inspection service is unavailable."
                );
            }

            const data = await response.json();

            if (!data.success) {

                throw new Error(
                    data.error || "Inspection failed."
                );
            }

            if (!data.result_id ||
                !/^[a-zA-Z0-9_-]+$/.test(data.result_id)) {

                throw new Error("Invalid inspection response.");
            }

            window.location.href =
                "/results?id=" +
                encodeURIComponent(data.result_id);

        } catch (error) {

            showError(
                inspectionError,
                error.message
            );

        } finally {

            isProcessing = false;
            loadingOverlay.hidden = true;

            updateSummary();
        }
    });

    renderModels();

});