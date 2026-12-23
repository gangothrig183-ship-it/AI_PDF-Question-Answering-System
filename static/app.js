(() => {
  const state = {
    documents: [],
    selectedDocIds: new Set(),
    messages: [],
    settings: null,
    activePreviewDocId: null,
    activePreviewPage: 1,
    activeCitationKey: null,
    busy: false,
  };

  // DOM refs
  const el = {
    workspace: document.getElementById("workspace"),
    providerPill: document.getElementById("providerPill"),
    providerPillText: document.getElementById("providerPillText"),
    togglePreviewBtn: document.getElementById("togglePreviewBtn"),
    clearChatBtn: document.getElementById("clearChatBtn"),
    settingsBtn: document.getElementById("settingsBtn"),

    docCountBadge: document.getElementById("docCountBadge"),
    dropZone: document.getElementById("dropZone"),
    fileInput: document.getElementById("fileInput"),
    uploadStatus: document.getElementById("uploadStatus"),
    filterHint: document.getElementById("filterHint"),
    resetFilterBtn: document.getElementById("resetFilterBtn"),
    documentList: document.getElementById("documentList"),

    chatMessages: document.getElementById("chatMessages"),
    toastBanner: document.getElementById("toastBanner"),
    chatForm: document.getElementById("chatForm"),
    questionInput: document.getElementById("questionInput"),
    sendBtn: document.getElementById("sendBtn"),

    previewPane: document.getElementById("previewPane"),
    previewTitle: document.getElementById("previewTitle"),
    previewPageBadge: document.getElementById("previewPageBadge"),
    openPdfLink: document.getElementById("openPdfLink"),
    previewEmpty: document.getElementById("previewEmpty"),
    pdfFrame: document.getElementById("pdfFrame"),

    settingsModal: document.getElementById("settingsModal"),
    settingsForm: document.getElementById("settingsForm"),
    closeSettingsBtn: document.getElementById("closeSettingsBtn"),
    cancelSettingsBtn: document.getElementById("cancelSettingsBtn"),
    providerSelect: document.getElementById("providerSelect"),
    geminiKeyInput: document.getElementById("geminiKeyInput"),
    geminiKeyStatus: document.getElementById("geminiKeyStatus"),
    clearGeminiKey: document.getElementById("clearGeminiKey"),
    geminiChatModel: document.getElementById("geminiChatModel"),
    geminiEmbedModel: document.getElementById("geminiEmbedModel"),
    openaiKeyInput: document.getElementById("openaiKeyInput"),
    openaiKeyStatus: document.getElementById("openaiKeyStatus"),
    clearOpenaiKey: document.getElementById("clearOpenaiKey"),
    openaiChatModel: document.getElementById("openaiChatModel"),
    openaiEmbedModel: document.getElementById("openaiEmbedModel"),
    ollamaBaseUrl: document.getElementById("ollamaBaseUrl"),
    ollamaChatModel: document.getElementById("ollamaChatModel"),
    ollamaEmbedModel: document.getElementById("ollamaEmbedModel"),
    topKInput: document.getElementById("topKInput"),
    chunkSizeInput: document.getElementById("chunkSizeInput"),
    chunkOverlapInput: document.getElementById("chunkOverlapInput"),
    reindexBtn: document.getElementById("reindexBtn"),
    settingsStatus: document.getElementById("settingsStatus"),
  };

  function escapeHtml(text) {
    return String(text ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function renderInlineMarkdown(escapedText, citations) {
    let html = escapedText;
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\*([^*]+)\*/g, "<em>$1</em>");

    if (citations && citations.length) {
      const byIndex = new Map(citations.map((c) => [c.index, c]));
      html = html.replace(/\[(\d+)\]/g, (match, numStr) => {
        const num = Number(numStr);
        const cit = byIndex.get(num);
        if (!cit) return match;
        return `<button type="button" class="cite-inline" data-doc-id="${escapeHtml(
          cit.document_id
        )}" data-page="${cit.page_number}" data-cit-idx="${num}" title="${escapeHtml(
          cit.filename
        )} — page ${cit.page_number}">[${num}]</button>`;
      });
    }
    return html;
  }

  function renderSafeMarkdown(text, citations) {
    const lines = escapeHtml(text).replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let listType = null;
    let paragraph = [];

    const flushParagraph = () => {
      if (paragraph.length) {
        out.push(`<p>${renderInlineMarkdown(paragraph.join("<br />"), citations)}</p>`);
        paragraph = [];
      }
    };
    const closeList = () => {
      if (listType) {
        out.push(`</${listType}>`);
        listType = null;
      }
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        flushParagraph();
        closeList();
        continue;
      }
      if (line.startsWith("&gt; ")) {
        flushParagraph();
        closeList();
        out.push(`<blockquote>${renderInlineMarkdown(line.slice(5), citations)}</blockquote>`);
        continue;
      }
      const ulMatch = line.match(/^[-*]\s+(.*)$/);
      if (ulMatch) {
        flushParagraph();
        if (listType !== "ul") {
          closeList();
          out.push("<ul>");
          listType = "ul";
        }
        out.push(`<li>${renderInlineMarkdown(ulMatch[1], citations)}</li>`);
        continue;
      }
      const olMatch = line.match(/^\d+\.\s+(.*)$/);
      if (olMatch) {
        flushParagraph();
        if (listType !== "ol") {
          closeList();
          out.push("<ol>");
          listType = "ol";
        }
        out.push(`<li>${renderInlineMarkdown(olMatch[1], citations)}</li>`);
        continue;
      }
      const headingMatch = line.match(/^#{1,3}\s+(.*)$/);
      if (headingMatch) {
        flushParagraph();
        closeList();
        out.push(`<p><strong>${renderInlineMarkdown(headingMatch[1], citations)}</strong></p>`);
        continue;
      }
      closeList();
      paragraph.push(line);
    }

    flushParagraph();
    closeList();
    return out.join("");
  }

  function showToast(message, isError = false) {
    if (!message) {
      el.toastBanner.classList.add("hidden");
      return;
    }
    el.toastBanner.textContent = message;
    el.toastBanner.classList.toggle("error", isError);
    el.toastBanner.classList.remove("hidden");
  }

  function setUploadStatus(message, tone = "") {
    if (!message) {
      el.uploadStatus.classList.add("hidden");
      return;
    }
    el.uploadStatus.textContent = message;
    el.uploadStatus.className = `upload-status ${tone}`.trim();
    el.uploadStatus.classList.remove("hidden");
  }

  async function api(url, options = {}) {
    const resp = await fetch(url, options);
    if (!resp.ok) {
      let detail = `Request failed (${resp.status})`;
      try {
        const data = await resp.json();
        if (data && data.detail) detail = data.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return resp.json();
  }

  function updateProviderBadge() {
    const s = state.settings;
    if (!s) return;
    const active = s.active_provider;
    let label = "Extractive (BM25)";
    let isAi = false;

    if (active === "gemini") {
      label = `Gemini · ${s.gemini_chat_model}`;
      isAi = true;
    } else if (active === "openai") {
      label = `OpenAI · ${s.openai_chat_model}`;
      isAi = true;
    } else if (active === "ollama") {
      label = `Ollama · ${s.ollama_chat_model}`;
      isAi = true;
    }

    el.providerPillText.textContent = label;
    el.providerPill.classList.toggle("active", isAi);
  }

  function openPreview(docId, page = 1) {
    const doc = state.documents.find((d) => d.id === docId);
    if (!doc) return;

    state.activePreviewDocId = docId;
    state.activePreviewPage = Math.max(1, page || 1);

    el.previewTitle.textContent = doc.filename;
    el.previewPageBadge.textContent = `p. ${state.activePreviewPage} / ${doc.page_count}`;
    el.previewPageBadge.classList.remove("hidden");

    const fileUrl = `/api/documents/${encodeURIComponent(doc.id)}/file#page=${state.activePreviewPage}`;
    el.openPdfLink.href = fileUrl;
    el.openPdfLink.classList.remove("hidden");

    el.previewEmpty.classList.add("hidden");
    el.pdfFrame.classList.remove("hidden");
    // Reload fragment reliably across Chromium/Edge PDF viewer
    if (el.pdfFrame.getAttribute("src") === fileUrl) {
      el.pdfFrame.setAttribute("src", "about:blank");
      requestAnimationFrame(() => el.pdfFrame.setAttribute("src", fileUrl));
    } else {
      el.pdfFrame.setAttribute("src", fileUrl);
    }

    // Ensure preview is visible on smaller screens when explicitly clicked
    el.workspace.classList.remove("preview-hidden");
    if (window.innerWidth <= 1100) {
      el.workspace.classList.add("preview-force-open");
    }

    renderDocuments();
  }

  function renderDocuments() {
    el.docCountBadge.textContent = String(state.documents.length);

    if (state.selectedDocIds.size === 0) {
      el.filterHint.textContent =
        state.documents.length === 0 ? "Upload PDFs to begin" : "Searching all PDFs";
      el.resetFilterBtn.classList.add("hidden");
    } else {
      el.filterHint.textContent = `Searching ${state.selectedDocIds.size} selected`;
      el.resetFilterBtn.classList.remove("hidden");
    }

    el.documentList.innerHTML = "";
    for (const doc of state.documents) {
      const li = document.createElement("li");
      li.className = `doc-item${doc.id === state.activePreviewDocId ? " active" : ""}`;

      const checked = state.selectedDocIds.has(doc.id) ? "checked" : "";
      const hasEmbeddings = doc.embedded_count > 0 && doc.embedded_count === doc.chunk_count;
      const indexLabel = hasEmbeddings
        ? `<span class="tag-embed">● Semantic</span>`
        : `<span class="tag-keyword">○ Keyword</span>`;

      li.innerHTML = `
        <input type="checkbox" class="doc-check" data-doc-id="${escapeHtml(doc.id)}" ${checked} title="Filter Q&A to this PDF" />
        <div class="doc-body" data-open-id="${escapeHtml(doc.id)}">
          <div class="doc-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</div>
          <div class="doc-meta">
            <span>${doc.page_count}p</span>
            <span>${doc.chunk_count} chunks</span>
            <span>${formatBytes(doc.file_size)}</span>
            ${indexLabel}
          </div>
        </div>
        <button class="doc-delete" type="button" data-delete-id="${escapeHtml(doc.id)}" title="Delete PDF">×</button>
      `;
      el.documentList.appendChild(li);
    }
  }

  function renderMessages() {
    el.chatMessages.innerHTML = "";

    if (state.messages.length === 0) {
      const welcome = document.createElement("div");
      welcome.className = "welcome-card";
      welcome.innerHTML = `
        <h2>Chat with your PDFs</h2>
        <p>Upload one or more PDF documents on the left, then ask questions to get grounded answers with clickable page citations.</p>
        <div class="starter-grid">
          <button type="button" class="starter-btn" data-prompt="Summarize the key points and main conclusions of this document.">Summarize the key points</button>
          <button type="button" class="starter-btn" data-prompt="What are the most important dates, numbers, or metrics mentioned?">Extract key dates &amp; metrics</button>
          <button type="button" class="starter-btn" data-prompt="List the main recommendations, action items, or next steps.">List action items</button>
          <button type="button" class="starter-btn" data-prompt="What limitations, risks, or open questions are discussed?">Find risks &amp; limitations</button>
        </div>
      `;
      el.chatMessages.appendChild(welcome);
      return;
    }

    for (const msg of state.messages) {
      const wrapper = document.createElement("article");
      wrapper.className = `message ${msg.role}`;

      if (msg.role === "user") {
        wrapper.innerHTML = `
          <div class="msg-role">You</div>
          <div class="msg-bubble">${escapeHtml(msg.content).replace(/\n/g, "<br />")}</div>
        `;
      } else {
        const metaParts = [];
        if (msg.model) metaParts.push(escapeHtml(msg.model));
        if (msg.retrieval_mode && msg.retrieval_mode !== "none") {
          metaParts.push(escapeHtml(msg.retrieval_mode));
        }
        const metaText = metaParts.length ? ` · ${metaParts.join(" · ")}` : "";

        let sourcesHtml = "";
        if (msg.citations && msg.citations.length) {
          const cards = msg.citations
            .map(
              (c) => `
              <button type="button" class="source-card" data-doc-id="${escapeHtml(
                c.document_id
              )}" data-page="${c.page_number}" data-cit-idx="${c.index}">
                <div class="source-card-head">
                  <span class="source-file">[${c.index}] ${escapeHtml(c.filename)}</span>
                  <span>p. ${c.page_number}</span>
                </div>
                <div class="source-snippet">${escapeHtml(c.snippet)}</div>
              </button>`
            )
            .join("");
          sourcesHtml = `
            <div class="sources-wrap">
              <div class="sources-title">Sources (${msg.citations.length})</div>
              <div class="sources-grid">${cards}</div>
            </div>
          `;
        }

        wrapper.innerHTML = `
          <div class="msg-role">Assistant${metaText}</div>
          <div class="msg-bubble">
            ${renderSafeMarkdown(msg.content, msg.citations)}
            ${sourcesHtml}
          </div>
        `;
      }

      el.chatMessages.appendChild(wrapper);
    }

    el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
  }

  function appendThinking() {
    const node = document.createElement("article");
    node.id = "thinkingBubble";
    node.className = "message assistant";
    node.innerHTML = `
      <div class="msg-role">Assistant</div>
      <div class="msg-bubble">
        <span class="thinking"><span class="spinner"></span> Searching PDFs and drafting answer…</span>
      </div>
    `;
    el.chatMessages.appendChild(node);
    el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
  }

  function removeThinking() {
    const node = document.getElementById("thinkingBubble");
    if (node) node.remove();
  }

  async function refreshAll() {
    const [settings, documents, messages] = await Promise.all([
      api("/api/settings"),
      api("/api/documents"),
      api("/api/messages"),
    ]);
    state.settings = settings;
    state.documents = documents;
    state.messages = messages;

    updateProviderBadge();
    renderDocuments();
    renderMessages();

    if (!state.activePreviewDocId && documents.length > 0) {
      openPreview(documents[0].id, 1);
    }
  }

  async function handleUploadFiles(fileList) {
    const files = Array.from(fileList || []).filter((f) =>
      f.name.toLowerCase().endsWith(".pdf")
    );
    if (!files.length) {
      setUploadStatus("Please select one or more .pdf files.", "error");
      return;
    }

    for (let i = 0; i < files.length; i++) {
      const file = files[i];
      setUploadStatus(`Uploading & indexing (${i + 1}/${files.length}): ${file.name}…`);
      const formData = new FormData();
      formData.append("file", file);
      try {
        const res = await api("/api/documents/upload", { method: "POST", body: formData });
        state.documents.unshift(res.document);
        renderDocuments();
        openPreview(res.document.id, 1);
        if (res.warning) {
          setUploadStatus(res.warning, "error");
        } else {
          const mode = res.embedded ? "semantic + keyword" : "keyword";
          setUploadStatus(`Indexed ${res.document.filename} (${res.document.chunk_count} chunks, ${mode}).`, "ok");
        }
      } catch (err) {
        setUploadStatus(`${file.name}: ${err.message}`, "error");
      }
    }
    el.fileInput.value = "";
  }

  async function handleAsk(questionText) {
    const question = questionText.trim();
    if (!question || state.busy) return;
    if (state.documents.length === 0) {
      showToast("Upload at least one PDF before asking a question.", true);
      return;
    }

    showToast("");
    state.busy = true;
    el.sendBtn.disabled = true;

    const optimisticUser = {
      id: "temp-user",
      role: "user",
      content: question,
      citations: [],
    };
    state.messages.push(optimisticUser);
    renderMessages();
    appendThinking();
    el.questionInput.value = "";
    el.questionInput.style.height = "auto";

    try {
      const res = await api("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          document_ids: Array.from(state.selectedDocIds),
        }),
      });
      state.messages.pop();
      state.messages.push(res.user_message, res.assistant_message);
      renderMessages();
      if (res.warning) showToast(res.warning, false);

      // Auto-focus preview on the top citation if none is open yet
      const firstCit = res.assistant_message.citations?.[0];
      if (firstCit && !state.activePreviewDocId) {
        openPreview(firstCit.document_id, firstCit.page_number);
      }
    } catch (err) {
      state.messages.pop();
      renderMessages();
      showToast(err.message, true);
    } finally {
      removeThinking();
      state.busy = false;
      el.sendBtn.disabled = false;
      el.questionInput.focus();
    }
  }

  function openSettingsModal() {
    const s = state.settings;
    if (!s) return;
    el.providerSelect.value = s.llm_provider;

    el.geminiKeyInput.value = "";
    el.clearGeminiKey.checked = false;
    el.geminiKeyStatus.textContent = s.has_gemini_key ? `(saved: ${s.gemini_key_masked})` : "(not set)";
    el.geminiChatModel.value = s.gemini_chat_model;
    el.geminiEmbedModel.value = s.gemini_embed_model;

    el.openaiKeyInput.value = "";
    el.clearOpenaiKey.checked = false;
    el.openaiKeyStatus.textContent = s.has_openai_key ? `(saved: ${s.openai_key_masked})` : "(not set)";
    el.openaiChatModel.value = s.openai_chat_model;
    el.openaiEmbedModel.value = s.openai_embed_model;

    el.ollamaBaseUrl.value = s.ollama_base_url;
    el.ollamaChatModel.value = s.ollama_chat_model;
    el.ollamaEmbedModel.value = s.ollama_embed_model;

    el.topKInput.value = s.top_k;
    el.chunkSizeInput.value = s.chunk_size;
    el.chunkOverlapInput.value = s.chunk_overlap;

    el.settingsStatus.classList.add("hidden");
    el.settingsModal.classList.remove("hidden");
  }

  function closeSettingsModal() {
    el.settingsModal.classList.add("hidden");
  }

  function setSettingsStatus(msg, tone = "") {
    el.settingsStatus.textContent = msg;
    el.settingsStatus.className = `settings-status ${tone}`.trim();
    el.settingsStatus.classList.remove("hidden");
  }

  // Event listeners
  el.fileInput.addEventListener("change", (e) => handleUploadFiles(e.target.files));

  ["dragenter", "dragover"].forEach((evt) => {
    el.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    el.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.remove("dragover");
    });
  });
  el.dropZone.addEventListener("drop", (e) => {
    if (e.dataTransfer?.files?.length) {
      handleUploadFiles(e.dataTransfer.files);
    }
  });

  el.resetFilterBtn.addEventListener("click", () => {
    state.selectedDocIds.clear();
    renderDocuments();
  });

  el.documentList.addEventListener("click", async (e) => {
    const delBtn = e.target.closest("[data-delete-id]");
    if (delBtn) {
      const docId = delBtn.getAttribute("data-delete-id");
      const doc = state.documents.find((d) => d.id === docId);
      if (!doc) return;
      if (!confirm(`Delete "${doc.filename}" and its indexed chunks?`)) return;
      try {
        await api(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
        state.documents = state.documents.filter((d) => d.id !== docId);
        state.selectedDocIds.delete(docId);
        if (state.activePreviewDocId === docId) {
          state.activePreviewDocId = null;
          el.pdfFrame.classList.add("hidden");
          el.pdfFrame.setAttribute("src", "about:blank");
          el.previewEmpty.classList.remove("hidden");
          el.previewTitle.textContent = "PDF Preview";
          el.previewPageBadge.classList.add("hidden");
          el.openPdfLink.classList.add("hidden");
        }
        renderDocuments();
      } catch (err) {
        showToast(err.message, true);
      }
      return;
    }

    const openTarget = e.target.closest("[data-open-id]");
    if (openTarget) {
      openPreview(openTarget.getAttribute("data-open-id"), 1);
    }
  });

  el.documentList.addEventListener("change", (e) => {
    const check = e.target.closest(".doc-check");
    if (!check) return;
    const docId = check.getAttribute("data-doc-id");
    if (check.checked) state.selectedDocIds.add(docId);
    else state.selectedDocIds.delete(docId);
    renderDocuments();
  });

  el.chatMessages.addEventListener("click", (e) => {
    const starter = e.target.closest("[data-prompt]");
    if (starter) {
      el.questionInput.value = starter.getAttribute("data-prompt");
      el.questionInput.focus();
      return;
    }
    const citBtn = e.target.closest("[data-doc-id][data-page]");
    if (citBtn) {
      const docId = citBtn.getAttribute("data-doc-id");
      const page = Number(citBtn.getAttribute("data-page")) || 1;
      openPreview(docId, page);
    }
  });

  el.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    handleAsk(el.questionInput.value);
  });

  el.questionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleAsk(el.questionInput.value);
    }
  });

  el.questionInput.addEventListener("input", () => {
    el.questionInput.style.height = "auto";
    el.questionInput.style.height = `${Math.min(el.questionInput.scrollHeight, 150)}px`;
  });

  el.togglePreviewBtn.addEventListener("click", () => {
    if (window.innerWidth <= 1100) {
      el.workspace.classList.toggle("preview-force-open");
    } else {
      el.workspace.classList.toggle("preview-hidden");
    }
  });

  el.clearChatBtn.addEventListener("click", async () => {
    if (state.messages.length === 0) return;
    if (!confirm("Clear the entire conversation history?")) return;
    try {
      await api("/api/messages", { method: "DELETE" });
      state.messages = [];
      showToast("");
      renderMessages();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  el.settingsBtn.addEventListener("click", openSettingsModal);
  el.providerPill.addEventListener("click", openSettingsModal);
  el.closeSettingsBtn.addEventListener("click", closeSettingsModal);
  el.cancelSettingsBtn.addEventListener("click", closeSettingsModal);
  el.settingsModal.addEventListener("click", (e) => {
    if (e.target === el.settingsModal) closeSettingsModal();
  });

  el.settingsForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      llm_provider: el.providerSelect.value,
      gemini_api_key: el.geminiKeyInput.value.trim() || null,
      clear_gemini_key: el.clearGeminiKey.checked,
      gemini_chat_model: el.geminiChatModel.value.trim() || null,
      gemini_embed_model: el.geminiEmbedModel.value.trim() || null,
      openai_api_key: el.openaiKeyInput.value.trim() || null,
      clear_openai_key: el.clearOpenaiKey.checked,
      openai_chat_model: el.openaiChatModel.value.trim() || null,
      openai_embed_model: el.openaiEmbedModel.value.trim() || null,
      ollama_base_url: el.ollamaBaseUrl.value.trim() || null,
      ollama_chat_model: el.ollamaChatModel.value.trim() || null,
      ollama_embed_model: el.ollamaEmbedModel.value.trim() || null,
      top_k: Number(el.topKInput.value) || 6,
      chunk_size: Number(el.chunkSizeInput.value) || 1100,
      chunk_overlap: Number(el.chunkOverlapInput.value) || 180,
    };

    try {
      const updated = await api("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.settings = updated;
      updateProviderBadge();
      setSettingsStatus("Settings saved.", "ok");
      setTimeout(closeSettingsModal, 450);
    } catch (err) {
      setSettingsStatus(err.message, "error");
    }
  });

  el.reindexBtn.addEventListener("click", async () => {
    el.reindexBtn.disabled = true;
    setSettingsStatus("Generating embeddings for all PDFs…");
    try {
      const res = await api("/api/documents/reindex", { method: "POST" });
      state.documents = await api("/api/documents");
      renderDocuments();
      if (res.warning) setSettingsStatus(res.warning, "error");
      else {
        setSettingsStatus(
          `Embedded ${res.chunks_embedded} chunks across ${res.documents_processed} document(s) with ${res.embed_model}.`,
          "ok"
        );
      }
    } catch (err) {
      setSettingsStatus(err.message, "error");
    } finally {
      el.reindexBtn.disabled = false;
    }
  });

  refreshAll().catch((err) => {
    showToast(`Failed to connect to backend: ${err.message}`, true);
  });
})();
