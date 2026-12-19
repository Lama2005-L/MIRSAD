document.addEventListener("DOMContentLoaded", () => {

    const slides = document.querySelectorAll(".hero-slide");
    const dots = document.querySelectorAll(".dot");

    const prevButton = document.getElementById("prevSlide");
    const nextButton = document.getElementById("nextSlide");
    const pauseButton = document.getElementById("toggleSlideshow");

    if (!slides.length) return;

    let currentSlide = 0;
    let slideTimer = null;
    let isPlaying = !window.matchMedia(
        "(prefers-reduced-motion: reduce)"
    ).matches;

    const slideInterval = 6000;

    // Display selected slide
    function showSlide(index) {

        currentSlide =
            (index + slides.length) % slides.length;

        slides.forEach((slide, i) => {
            slide.classList.toggle(
                "active", i === currentSlide
            );
        });

        dots.forEach((dot, i) => {
            dot.classList.toggle(
                "active", i === currentSlide
            );

            dot.setAttribute(
                "aria-pressed",
                String(i === currentSlide)
            );
        });
    }

    // Next and previous slides
    function nextSlide() {
        showSlide(currentSlide + 1);
    }

    function previousSlide() {
        showSlide(currentSlide - 1);
    }

    // Automatic slideshow
    function startSlideshow() {

        clearInterval(slideTimer);

        if (isPlaying) {
            slideTimer = setInterval(
                nextSlide, slideInterval
            );
        }
    }

    function stopSlideshow() {
        clearInterval(slideTimer);
        slideTimer = null;
    }

    // Update pause button
    function updatePauseButton() {

        pauseButton.innerHTML = isPlaying
            ? "&#10074;&#10074;"
            : "&#9654;";

        pauseButton.setAttribute(
            "aria-label",
            isPlaying
                ? "Pause slideshow"
                : "Play slideshow"
        );
    }

    // Manual navigation arrows
    nextButton.addEventListener("click", () => {
        nextSlide();
        startSlideshow();
    });

    prevButton.addEventListener("click", () => {
        previousSlide();
        startSlideshow();
    });

    // Navigation dots
    dots.forEach((dot) => {

        dot.addEventListener("click", () => {

            const index = Number(dot.dataset.slide);

            showSlide(index);
            startSlideshow();
        });
    });

    // Play and pause
    pauseButton.addEventListener("click", () => {

        isPlaying = !isPlaying;

        if (isPlaying) {
            startSlideshow();
        } else {
            stopSlideshow();
        }

        updatePauseButton();
    });

    // Keyboard navigation
    document.addEventListener("keydown", (event) => {

        if (event.key === "ArrowRight") {
            nextSlide();
            startSlideshow();
        }

        if (event.key === "ArrowLeft") {
            previousSlide();
            startSlideshow();
        }
    });

    // Pause when the browser tab is hidden
    document.addEventListener("visibilitychange", () => {

        if (document.hidden) {
            stopSlideshow();
        } else {
            startSlideshow();
        }
    });

    // Initialize slideshow
    showSlide(0);
    updatePauseButton();
    startSlideshow();

});