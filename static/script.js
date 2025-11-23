document.addEventListener('DOMContentLoaded', () => {
  const dropZone = document.getElementById('drop-zone');
  const fileInput = document.getElementById('file-input');
  const previewArea = document.getElementById('preview-area');
  const imagePreview = document.getElementById('image-preview');
  const removeBtn = document.getElementById('remove-image');
  const analyzeBtn = document.getElementById('analyze-btn');
  const resultCard = document.getElementById('result-card');
  const scaleMarker = document.getElementById('scale-marker');
  const resultBadge = document.getElementById('result-badge');
  const confidenceVal = document.getElementById('confidence-val');
  const resultDescription = document.getElementById('result-description');
  const malignantWarning = document.getElementById('malignant-warning');
  const modelSelect = document.getElementById('model-select');
  const modelExplanationText = document.querySelector('.model-explanation p');

  let currentFile = null;
  let models = [];

  // Fetch models on load
  fetch('/models')
    .then(response => response.json())
    .then(data => {
      models = data;
      populateModelSelect();
    })
    .catch(error => console.error('Error fetching models:', error));

  function populateModelSelect() {
    modelSelect.innerHTML = '';
    models.forEach(model => {
      const option = document.createElement('option');
      option.value = model.id;
      option.textContent = model.name;
      modelSelect.appendChild(option);
    });

    // Trigger change event to set initial explanation
    if (models.length > 0) {
      updateModelExplanation(models[0].id);
    }
  }

  modelSelect.addEventListener('change', (e) => {
    updateModelExplanation(e.target.value);
  });

  function updateModelExplanation(modelId) {
    const model = models.find(m => m.id === modelId);
    if (model && modelExplanationText) {
      modelExplanationText.textContent = model.explanation;
    }
  }

  // Drag & Drop handlers
  dropZone.addEventListener('click', () => fileInput.click());

  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
  });

  dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
  });

  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
      handleFile(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) {
      handleFile(e.target.files[0]);
    }
  });

  removeBtn.addEventListener('click', () => {
    currentFile = null;
    fileInput.value = '';
    previewArea.classList.add('hidden');
    dropZone.classList.remove('hidden');
    analyzeBtn.disabled = true;
    resultCard.classList.add('hidden');
  });

  function handleFile(file) {
    if (!file.type.startsWith('image/')) {
      alert('Please upload an image file.');
      return;
    }

    currentFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      imagePreview.src = e.target.result;
      dropZone.classList.add('hidden');
      previewArea.classList.remove('hidden');
      analyzeBtn.disabled = false;
      resultCard.classList.add('hidden');
    };
    reader.readAsDataURL(file);
  }

  analyzeBtn.addEventListener('click', async () => {
    if (!currentFile) return;

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = 'Analyzing...';

    const formData = new FormData();
    formData.append('file', currentFile);
    formData.append('model_id', modelSelect.value);

    try {
      const response = await fetch('/predict', {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        throw new Error('Analysis failed');
      }

      const result = await response.json();
      displayResult(result);

    } catch (error) {
      console.error('Error:', error);
      alert('An error occurred during analysis. Please try again.');
    } finally {
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = 'Analyze Image';
    }
  });

  function displayResult(result) {
    const rawScore = result.raw_score !== undefined ? result.raw_score : 0;
    const percentage = (rawScore * 100).toFixed(1);

    confidenceVal.textContent = `${percentage}%`;
    scaleMarker.style.left = `${percentage}%`;

    // Update UI based on score
    if (rawScore < 0.3) {
      // Benign
      resultBadge.textContent = "Benign";
      resultBadge.className = "badge benign";
      resultDescription.textContent = "The model detected patterns consistent with benign skin features. Continue routine self-exams.";
      malignantWarning.classList.add('hidden');
    } else if (rawScore < 0.5) {
      // Likely Benign
      resultBadge.textContent = "Likely Benign";
      resultBadge.className = "badge likely-benign";
      resultDescription.textContent = "The lesion appears mostly benign, but has some minor irregular features. Monitor for changes.";
      malignantWarning.classList.add('hidden');
    } else if (rawScore < 0.7) {
      // Uncertain
      resultBadge.textContent = "Uncertain";
      resultBadge.className = "badge uncertain";
      resultDescription.textContent = "The model is uncertain. The lesion has ambiguous features that require professional evaluation to rule out malignancy.";
      malignantWarning.classList.remove('hidden');
    } else {
      // Needs Review
      resultBadge.textContent = "Needs Review";
      resultBadge.className = "badge needs-review";
      resultDescription.textContent = "The model sees a pattern that may be consistent with a malignant lesion and recommends further clinical review.";
      malignantWarning.classList.remove('hidden');
    }

    resultCard.classList.remove('hidden');
    // Smooth scroll to result
    resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
});
