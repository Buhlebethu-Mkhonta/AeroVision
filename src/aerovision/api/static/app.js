const tabs = document.querySelectorAll('.tab');
const fileInput = document.querySelector('#file-input');
const dropzone = document.querySelector('#dropzone');
const runButton = document.querySelector('#run-button');
const clearButton = document.querySelector('#clear-button');
const status = document.querySelector('#status');
const originalPreview = document.querySelector('#original-preview');
const outputPreview = document.querySelector('#output-preview');
const metrics = document.querySelector('#metrics');
const count = document.querySelector('#count');
const time = document.querySelector('#time');
const countLabel = document.querySelector('#count-label');
const timeLabel = document.querySelector('#time-label');
const detectionList = document.querySelector('#detection-list');
let mode = 'image';
let selectedFile = null;
let originalObjectUrl = null;

// Clear the current selection and release its browser-managed preview URL.
function resetWorkspace() {
  selectedFile = null;
  fileInput.value = '';
  if (originalObjectUrl) {
    URL.revokeObjectURL(originalObjectUrl);
    originalObjectUrl = null;
  }
  runButton.disabled = true;
  clearButton.disabled = true;
  status.textContent = '';
  status.className = 'status';
  originalPreview.className = 'preview empty';
  originalPreview.textContent = 'Upload a file to begin';
  outputPreview.className = 'preview empty';
  outputPreview.textContent = 'Results appear here';
  metrics.hidden = true;
  count.textContent = '—';
  time.textContent = '—';
  detectionList.innerHTML = '<p class="muted">No detections yet.</p>';
}

function setMode(nextMode) {
  mode = nextMode;
  tabs.forEach(tab => tab.classList.toggle('active', tab.dataset.mode === mode));
  resetWorkspace();
  fileInput.accept = mode === 'image'
    ? 'image/jpeg,image/png,image/bmp,image/webp'
    : 'video/mp4,.mp4';
  document.querySelector('#drop-title').textContent = mode === 'image' ? 'Choose an image' : 'Choose an MP4 video';
  document.querySelector('#drop-help').textContent = mode === 'image'
    ? 'JPEG, PNG, BMP or WebP · 10 MB max'
    : 'MP4 · 100 MB and 60 seconds max';
}

tabs.forEach(tab => tab.addEventListener('click', () => setMode(tab.dataset.mode)));

function selectFile(file) {
  if (!file) return;
  selectedFile = file;
  runButton.disabled = false;
  clearButton.disabled = false;
  if (originalObjectUrl) URL.revokeObjectURL(originalObjectUrl);
  // Object URLs preview the local file without uploading it first.
  originalObjectUrl = URL.createObjectURL(file);
  originalPreview.className = 'preview';
  originalPreview.innerHTML = mode === 'image'
    ? `<img src="${originalObjectUrl}" alt="Original upload">`
    : `<video src="${originalObjectUrl}" controls muted></video>`;
  outputPreview.className = 'preview empty';
  outputPreview.textContent = 'Results appear here';
  metrics.hidden = true;
  detectionList.innerHTML = '<p class="muted">No detections yet.</p>';
  status.textContent = file.name;
  status.className = 'status';
}

fileInput.addEventListener('change', event => selectFile(event.target.files[0]));
['dragenter','dragover'].forEach(name => dropzone.addEventListener(name, event => {
  event.preventDefault();
  dropzone.classList.add('dragover');
}));
['dragleave','drop'].forEach(name => dropzone.addEventListener(name, event => {
  event.preventDefault();
  dropzone.classList.remove('dragover');
}));
dropzone.addEventListener('drop', event => selectFile(event.dataTransfer.files[0]));

runButton.addEventListener('click', async () => {
  if (!selectedFile) return;
  const form = new FormData();
  form.append('file', selectedFile);
  runButton.disabled = true;
  clearButton.disabled = true;
  status.className = 'status';
  status.textContent = mode === 'image' ? 'Running image detection…' : 'Processing video…';

  try {
    // Both endpoints accept the same multipart field; only the route and response differ.
    const endpoint = mode === 'image' ? '/detect' : '/detect/video';
    const response = await fetch(endpoint, { method: 'POST', body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Detection failed');

    outputPreview.className = 'preview';
    if (mode === 'image') {
      outputPreview.innerHTML = `<img src="${data.annotated_image_url}" alt="Annotated result">`;
      count.textContent = data.total_detections;
      countLabel.textContent = 'Detections';
      time.textContent = `${data.prediction_time_ms.toFixed(1)} ms`;
      timeLabel.textContent = 'Prediction';
      renderDetections(data.detections);
    } else {
      outputPreview.innerHTML = `<video src="${data.annotated_video_url}" controls></video>`;
      count.textContent = data.total_detections;
      countLabel.textContent = 'Detections';
      time.textContent = `${data.processing_time_ms.toFixed(0)} ms`;
      timeLabel.textContent = 'Processing';
      detectionList.innerHTML = `<p class="muted">${data.processed_frames} of ${data.total_frames} frames processed at ${data.fps} FPS · ${data.width}×${data.height}</p>`;
    }
    metrics.hidden = false;
    status.textContent = 'Detection complete';
  } catch (error) {
    status.textContent = error.message;
    status.className = 'status error';
  } finally {
    runButton.disabled = false;
    clearButton.disabled = false;
  }
});

clearButton.addEventListener('click', () => {
  clearButton.disabled = true;
  resetWorkspace();
});

function renderDetections(detections) {
  if (!detections.length) {
    detectionList.innerHTML = '<p class="muted">No objects detected.</p>'; 
    return;
  }
  detectionList.innerHTML = detections.map(item => `
    <div class="detection-row">
      <strong>${escapeHtml(item.class_name)}</strong>
      <span>${(item.confidence * 100).toFixed(1)}%</span>
    </div>`).join('');
}

// Use textContent before reading HTML so model labels cannot inject markup.
function escapeHtml(value) {
  const node = document.createElement('span');
  node.textContent = value;
  return node.innerHTML;
}
