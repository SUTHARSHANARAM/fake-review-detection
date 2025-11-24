const API_BASE_URL = "http://127.0.0.1:5000";

const reviewInput = document.getElementById("review-input");
const analyzeBtn = document.getElementById("analyze-btn");
const errorMessage = document.getElementById("error-message");
const resultLabel = document.getElementById("result-label");
const resultProbability = document.getElementById("result-probability");
const suspiciousWordsContainer = document.getElementById("suspicious-words");
const styleSignalsList = document.getElementById("style-signals");
const explanationText = document.getElementById("explanation-text");
const highlightedReview = document.getElementById("highlighted-review");

function setLoading(isLoading) {
  analyzeBtn.disabled = isLoading;
  analyzeBtn.style.opacity = isLoading ? "0.7" : "1";
  analyzeBtn.textContent = isLoading ? "Analyzing..." : "Analyze Review";
}

function renderSuspiciousWords(words) {
  suspiciousWordsContainer.innerHTML = "";
  if (!words || words.length === 0) {
    suspiciousWordsContainer.textContent = "No strong suspicious phrases detected.";
    suspiciousWordsContainer.classList.add("empty");
    return;
  }
  suspiciousWordsContainer.classList.remove("empty");
  words.forEach((w) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = w;
    suspiciousWordsContainer.appendChild(chip);
  });
}

function renderStyleSignals(featureScores) {
  styleSignalsList.innerHTML = "";
  if (!featureScores) return;

  const { length, sentiment_score, repetition_score, exaggeration_score, bot_likelihood } = featureScores;
  const items = [];

  if (length) {
    items.push(
      `Length: ${Math.round(length.word_count || 0)} words, ${Math.round(length.char_count || 0)} characters.`,
    );
  }

  items.push(`Sentiment score (approx): ${sentiment_score?.toFixed(2) ?? "0.00"}`);
  items.push(`Repetition score: ${(repetition_score ?? 0).toFixed(2)}`);
  items.push(`Exaggeration score: ${(exaggeration_score ?? 0).toFixed(2)}`);
  items.push(`Bot-likeness score: ${(bot_likelihood ?? 0).toFixed(2)}`);

  items.forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    styleSignalsList.appendChild(li);
  });
}

function highlightReviewText(originalText, suspiciousWords) {
  if (!originalText) {
    highlightedReview.textContent = "Suspicious words will be highlighted here after analysis.";
    return;
  }

  if (!suspiciousWords || suspiciousWords.length === 0) {
    highlightedReview.textContent = originalText;
    return;
  }

  let html = originalText;
  suspiciousWords
    .slice()
    .sort((a, b) => b.length - a.length)
    .forEach((w) => {
      const escaped = w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const regex = new RegExp(`(${escaped})`, "gi");
      html = html.replace(regex, '<span class="highlight">$1</span>');
    });

  highlightedReview.innerHTML = html;
}

async function analyzeReview() {
  const review = reviewInput.value.trim();
  errorMessage.hidden = true;
  errorMessage.textContent = "";

  if (!review) {
    errorMessage.hidden = false;
    errorMessage.textContent = "Please paste a review or comment to analyze.";
    return;
  }

  setLoading(true);

  try {
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ review }),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.error || "Server error");
    }

    const data = await response.json();

    const label = data.label || "Unknown";
    const fakeProb = typeof data.fake_probability === "number" ? data.fake_probability : 0;

    resultLabel.textContent = `Detected Review: ${label.toUpperCase()}`;
    resultLabel.classList.remove("fake", "genuine");
    if (label.toLowerCase() === "fake") {
      resultLabel.classList.add("fake");
    } else if (label.toLowerCase() === "genuine") {
      resultLabel.classList.add("genuine");
    }

    resultProbability.textContent = `Fake Probability: ${(fakeProb * 100).toFixed(1)}%`;

    renderSuspiciousWords(data.suspicious_words || []);
    renderStyleSignals(data.feature_scores || {});

    explanationText.textContent = data.explanation || "No detailed explanation provided.";

    highlightReviewText(review, data.suspicious_words || []);
  } catch (err) {
    console.error(err);
    errorMessage.hidden = false;
    errorMessage.textContent = `Error: ${err.message || "Could not analyze review."}`;
  } finally {
    setLoading(false);
  }
}

analyzeBtn.addEventListener("click", analyzeReview);

reviewInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    analyzeReview();
  }
});
