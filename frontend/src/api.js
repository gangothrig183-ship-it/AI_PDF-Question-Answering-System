const rawApiUrl = (import.meta.env.VITE_API_URL || "").trim().replace(/\/+$/, "");
const API_BASE = rawApiUrl ? (rawApiUrl.endsWith("/api") ? rawApiUrl : `${rawApiUrl}/api`) : "/api";

export function getApiBaseUrl() {
  return API_BASE;
}

async function parseResponse(resp) {
  let data = null;
  try {
    data = await resp.json();
  } catch {
    data = null;
  }

  if (!resp.ok) {
    const message =
      (data && (data.error || data.detail || data.message)) ||
      `Request failed (${resp.status}). Make sure the FastAPI backend is running on port 8000.`;
    throw new Error(message);
  }
  return data;
}

export async function fetchHealth(provider = "auto") {
  const resp = await fetch(`${API_BASE}/health?provider=${encodeURIComponent(provider)}`);
  return parseResponse(resp);
}

export async function fetchDocuments() {
  const resp = await fetch(`${API_BASE}/documents`);
  return parseResponse(resp);
}

export async function fetchDocumentDetails(docId) {
  const resp = await fetch(`${API_BASE}/documents/${encodeURIComponent(docId)}`);
  return parseResponse(resp);
}

export async function fetchSessions() {
  const resp = await fetch(`${API_BASE}/sessions`);
  return parseResponse(resp);
}

export async function createSession(title = "") {
  const resp = await fetch(`${API_BASE}/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  return parseResponse(resp);
}

export async function fetchSession(sessionId) {
  const resp = await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`);
  return parseResponse(resp);
}

export async function deleteSession(sessionId) {
  const resp = await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
  return parseResponse(resp);
}

export async function fetchMessages(sessionId = "") {
  const qs = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
  const resp = await fetch(`${API_BASE}/messages${qs}`);
  return parseResponse(resp);
}

export function uploadPdfs(files, provider = "auto", onProgress = null) {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  formData.append("provider", provider);

  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}/upload`);

    if (xhr.upload && typeof onProgress === "function") {
      xhr.upload.addEventListener("progress", (event) => {
        if (event.lengthComputable) {
          const percent = Math.round((event.loaded / event.total) * 100);
          onProgress(percent);
        }
      });
    }

    xhr.addEventListener("load", () => {
      let data = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        data = null;
      }

      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(data);
      } else {
        const message =
          (data && (data.error || data.detail || data.message)) ||
          `Upload failed (${xhr.status}). Make sure the FastAPI backend is running on port 8000.`;
        reject(new Error(message));
      }
    });

    xhr.addEventListener("error", () => {
      reject(
        new Error(
          "Could not reach the FastAPI backend. Please verify the server is running and try again."
        )
      );
    });

    xhr.addEventListener("timeout", () => {
      reject(new Error("Upload timed out. Please try again with a smaller PDF."));
    });

    xhr.timeout = 120000;
    xhr.send(formData);
  });
}

export async function deleteDocument(docId) {
  const resp = await fetch(`${API_BASE}/documents/${encodeURIComponent(docId)}`, {
    method: "DELETE",
  });
  return parseResponse(resp);
}

export async function askQuestion(
  question,
  { provider = "auto", topK = 5, mode = "pdf_only", docIds = [], sessionId = null } = {}
) {
  const resp = await fetch(`${API_BASE}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      provider,
      top_k: topK,
      mode,
      doc_ids: docIds,
      session_id: sessionId,
    }),
  });
  return parseResponse(resp);
}

export async function clearLibraryAndChat() {
  const resp = await fetch(`${API_BASE}/clear`, { method: "POST" });
  return parseResponse(resp);
}
