/**
 * script.js — DocMind Frontend Logic
 * =====================================
 * Handles all client-side behaviour:
 *   - PDF file selection (click + drag-and-drop)
 *   - Uploading to POST /upload-pdf
 *   - Managing the document list
 *   - Sending questions to POST /ask-question
 *   - Rendering chat messages and source snippets
 */

// ── Configuration ──────────────────────────────────────────────────────────────
const API_BASE = "http://localhost:8000";   // Change if your server runs elsewhere

// ── State ──────────────────────────────────────────────────────────────────────
let selectedFile = null;       // The PDF File object chosen by the user
let activeDocId  = null;       // The doc_id of the currently selected document
let isLoading    = false;      // Prevent double-sends

// In-memory store: { doc_id: { name, numChunks } }
const documents = {};

// ── DOM References ─────────────────────────────────────────────────────────────
const uploadZone     = document.getElementById("uploadZone");
const fileInput      = document.getElementById("fileInput");
const uploadBtn      = document.getElementById("uploadBtn");
const docsList       = document.getElementById("docsList");
const messagesArea   = document.getElementById("messagesArea");
const welcomeState   = document.getElementById("welcomeState");
const questionInput  = document.getElementById("questionInput");
const sendBtn        = document.getElementById("sendBtn");
const chatTitle      = document.getElementById("chatTitle");
const chatSubtitle   = document.getElementById("chatSubtitle");
const headerBadge    = document.getElementById("headerBadge");
const toastContainer = document.getElementById("toastContainer");

// ── File Selection ─────────────────────────────────────────────────────────────

uploadZone.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (file) handleFileSelect(file);
});

// Drag-and-drop support
uploadZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadZone.classList.add("drag-over");
});
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag-over"));
uploadZone.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadZone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file && file.type === "application/pdf") {
    handleFileSelect(file);
  } else {
    showToast("Only PDF files are supported.", "error");
  }
});

function handleFileSelect(file) {
  selectedFile = file;
  uploadZone.classList.add("has-file");
  uploadZone.querySelector(".upload-title").textContent = file.name;
  uploadZone.querySelector(".upload-hint").textContent =
    `${(file.size / 1024).toFixed(0)} KB — ready to upload`;
  uploadBtn.disabled = false;
}

// ── PDF Upload ─────────────────────────────────────────────────────────────────

uploadBtn.addEventListener("click", uploadPDF);

async function uploadPDF() {
  if (!selectedFile || isLoading) return;

  setUploadLoading(true);

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const res = await fetch(`${API_BASE}/upload-pdf`, {
      method: "POST",
      body: formData,
    });

    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.detail || "Upload failed");
    }

    // Save to local state
    documents[data.doc_id] = {
      name:      selectedFile.name,
      numChunks: data.num_chunks,
    };

    // Render in the sidebar list
    addDocToList(data.doc_id, selectedFile.name, data.num_chunks);

    // Auto-select the freshly uploaded doc
    selectDocument(data.doc_id);

    showToast(`✅ "${selectedFile.name}" processed — ${data.num_chunks} chunks indexed.`, "success");

    // Reset the upload zone
    resetUploadZone();

  } catch (err) {
    showToast(err.message, "error");
  } finally {
    setUploadLoading(false);
  }
}

function setUploadLoading(loading) {
  isLoading = loading;
  uploadBtn.disabled = loading;
  uploadBtn.querySelector(".btn-text").hidden = loading;
  uploadBtn.querySelector(".btn-loader").hidden = !loading;
}

function resetUploadZone() {
  selectedFile = null;
  fileInput.value = "";
  uploadZone.classList.remove("has-file");
  uploadZone.querySelector(".upload-title").textContent = "Drop your PDF here";
  uploadZone.querySelector(".upload-hint").textContent  = "or click to browse";
  uploadBtn.disabled = true;
}

// ── Document List ──────────────────────────────────────────────────────────────

function addDocToList(docId, name, numChunks) {
  // Remove "no documents" placeholder
  const empty = docsList.querySelector(".docs-empty");
  if (empty) empty.remove();

  const li = document.createElement("li");
  li.className  = "doc-item";
  li.dataset.id = docId;
  li.innerHTML  = `
    <span class="doc-icon">📄</span>
    <div class="doc-info">
      <div class="doc-name" title="${name}">${name}</div>
      <div class="doc-meta">${numChunks} chunks indexed</div>
    </div>
    <button class="doc-delete" title="Delete document">✕</button>
  `;

  li.querySelector(".doc-delete").addEventListener("click", (e) => {
    e.stopPropagation();
    deleteDocument(docId, li);
  });

  li.addEventListener("click", () => selectDocument(docId));

  docsList.appendChild(li);
}

function selectDocument(docId) {
  // Deactivate previous
  docsList.querySelectorAll(".doc-item").forEach((el) => el.classList.remove("active"));

  // Activate chosen
  const item = docsList.querySelector(`[data-id="${docId}"]`);
  if (item) item.classList.add("active");

  activeDocId = docId;

  const doc = documents[docId];

  // Update header
  chatTitle.textContent    = doc.name;
  chatSubtitle.textContent = `${doc.numChunks} chunks · Ask anything about this document`;
  headerBadge.textContent  = "Ready";

  // Enable input
  questionInput.disabled = false;
  questionInput.placeholder = "Ask anything about this document…";
  questionInput.focus();
  updateSendBtn();

  // Clear previous chat and hide welcome state
  welcomeState.remove();
  clearChat();
}

async function deleteDocument(docId, listItem) {
  try {
    const res = await fetch(`${API_BASE}/delete-doc/${docId}`, { method: "DELETE" });
    if (!res.ok) throw new Error("Delete failed");

    delete documents[docId];
    listItem.remove();

    if (Object.keys(documents).length === 0) {
      const li = document.createElement("li");
      li.className = "docs-empty";
      li.textContent = "No documents yet";
      docsList.appendChild(li);
    }

    if (activeDocId === docId) {
      activeDocId = null;
      chatTitle.textContent    = "Select a document";
      chatSubtitle.textContent = "Upload a PDF to start asking questions";
      headerBadge.textContent  = "";
      questionInput.disabled   = true;
      sendBtn.disabled         = true;
      clearChat();
    }

    showToast("Document deleted.", "info");
  } catch (err) {
    showToast("Could not delete document.", "error");
  }
}

// ── Chat ───────────────────────────────────────────────────────────────────────

questionInput.addEventListener("input", () => {
  // Auto-grow textarea
  questionInput.style.height = "auto";
  questionInput.style.height = questionInput.scrollHeight + "px";
  updateSendBtn();
});

questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!sendBtn.disabled) sendQuestion();
  }
});

sendBtn.addEventListener("click", sendQuestion);

function updateSendBtn() {
  sendBtn.disabled = !activeDocId || !questionInput.value.trim() || isLoading;
}

async function sendQuestion() {
  const question = questionInput.value.trim();
  if (!question || !activeDocId || isLoading) return;

  isLoading = true;
  updateSendBtn();
  questionInput.value = "";
  questionInput.style.height = "auto";

  // Render user bubble
  appendMessage("user", question);

  // Show "thinking" indicator
  const thinkingEl = appendThinking();

  try {
    const res = await fetch(`${API_BASE}/ask-question`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, doc_id: activeDocId }),
    });

    const data = await res.json();
    thinkingEl.remove();

    if (!res.ok) {
      throw new Error(data.detail || "Failed to get an answer");
    }

    appendMessage("ai", data.answer, data.sources);

  } catch (err) {
    thinkingEl.remove();
    appendMessage("ai", `⚠️ ${err.message}`);
    showToast(err.message, "error");
  } finally {
    isLoading = false;
    updateSendBtn();
  }
}

// ── Message Rendering ──────────────────────────────────────────────────────────

function appendMessage(role, text, sources = []) {
  const wrap = document.createElement("div");
  wrap.className = `message ${role}`;

  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.textContent = role === "user" ? "👤" : "◈";

  const body   = document.createElement("div");
  body.className = "message-body";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.innerHTML = formatText(text);   // Convert markdown-ish to HTML

  body.appendChild(bubble);

  // Render source snippets if present
  if (sources && sources.length > 0) {
    const sourcesWrap = document.createElement("div");
    sourcesWrap.className = "sources";

    const label = document.createElement("div");
    label.className = "sources-label";
    label.textContent = "RETRIEVED CONTEXT";
    sourcesWrap.appendChild(label);

    sources.forEach((src, i) => {
      const chip = document.createElement("div");
      chip.className = "source-chip";
      chip.textContent = src;
      chip.title = "Click to expand";
      // Toggle full text on click
      chip.addEventListener("click", () => {
        chip.classList.toggle("expanded");
        chip.style.maxHeight = chip.classList.contains("expanded") ? "none" : "";
        chip.style.whiteSpace = chip.classList.contains("expanded") ? "pre-wrap" : "";
      });
      sourcesWrap.appendChild(chip);
    });

    body.appendChild(sourcesWrap);
  }

  wrap.appendChild(avatar);
  wrap.appendChild(body);
  messagesArea.appendChild(wrap);
  messagesArea.scrollTop = messagesArea.scrollHeight;

  return wrap;
}

function appendThinking() {
  const el = document.createElement("div");
  el.className = "message ai";
  el.innerHTML = `
    <div class="message-avatar">◈</div>
    <div class="message-body">
      <div class="thinking">
        <div class="dot"></div><div class="dot"></div><div class="dot"></div>
        <span>Retrieving context…</span>
      </div>
    </div>
  `;
  messagesArea.appendChild(el);
  messagesArea.scrollTop = messagesArea.scrollHeight;
  return el;
}

function clearChat() {
  // Keep only non-message children (like the welcome state if present)
  [...messagesArea.querySelectorAll(".message")].forEach((el) => el.remove());
}

/**
 * Very lightweight Markdown-ish → HTML converter.
 * Handles **bold**, `code`, and newlines → <br>.
 */
function formatText(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, '<code style="background:rgba(255,255,255,0.08);padding:1px 5px;border-radius:3px;font-family:\'DM Mono\',monospace;font-size:12px;">$1</code>')
    .replace(/\n/g, "<br>");
}

// ── Toast Notifications ────────────────────────────────────────────────────────

function showToast(message, type = "info", duration = 4000) {
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = message;
  toastContainer.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transition = "opacity 0.3s ease";
    setTimeout(() => toast.remove(), 300);
  }, duration);
}
