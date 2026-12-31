const DEFAULT_PROD_API_URL = "https://ai-pdf-question-answering-system.onrender.com";
const configuredApiUrl = (import.meta.env.VITE_API_URL || "").trim().replace(/\/+$/, "");
const rawApiUrl = configuredApiUrl || (import.meta.env.PROD ? DEFAULT_PROD_API_URL : "");
const API_BASE = rawApiUrl ? (rawApiUrl.endsWith("/api") ? rawApiUrl : `${rawApiUrl}/api`) : "/api";

export function getApiBaseUrl() {
  return API_BASE;
}

function getConfigError() {
  if (
    typeof window !== "undefined" &&
    window.location.protocol === "https:" &&
    rawApiUrl.startsWith("http://")
  ) {
    return (
      "Blocked insecure HTTP backend URL from an HTTPS site. " +
      "Update VITE_API_URL in Vercel to use https://."
    );
  }
  return "";
}

function buildUnreachableMessage() {
  const configErr = getConfigError();
  if (configErr) return configErr;
  if (rawApiUrl) {
    return (
      `Could not reach the backend API at ${API_BASE}. ` +
      "Check that your Render backend is live, VITE_API_URL is correct, and CORS ALLOWED_ORIGINS includes this site."
    );
  }
  return (
    "Could not reach the backend API (/api). " +
    "In production, set VITE_API_URL in Vercel to your Render backend URL and redeploy."
  );
}

async function apiFetch(path, options = {}) {
  const configErr = getConfigError();
  if (configErr) {
    throw new Error(configErr);
  }

  let resp;
  try {
    resp = await fetch(`${API_BASE}${path}`, options);
  } catch {
    throw new Error(buildUnreachableMessage());
  }
  return parseResponse(resp);
}

async function parseResponse(resp) {
  const contentType = (resp.headers.get("content-type") || "").toLowerCase();
  let data = null;

  if (contentType.includes("application/json")) {
    try {
      data = await resp.json();
    } catch {
      data = null;
    }
  } else {
    try {
      const text = await resp.text();
      if (text.trim().startsWith("{") || text.trim().startsWith("[")) {
        data = JSON.parse(text);
      } else if (resp.ok && (contentType.includes("text/html") || text.trim().startsWith("<!"))) {
        throw new Error(
          "Backend returned an HTML page instead of JSON. " +
            "Set VITE_API_URL in Vercel to your live Render backend URL and redeploy."
        );
      }
    } catch (err) {
      if (err instanceof Error && err.message.includes("HTML page instead of JSON")) {
        throw err;
      }
      data = null;
    }
  }

  if (!resp.ok) {
    const message =
      (data && (data.error || data.detail || data.message)) ||
      `Request failed (${resp.status}). ${buildUnreachableMessage()}`;
    throw new Error(message);
  }

  if (data === null) {
    throw new Error("Received an empty or invalid response from the backend API.");
  }

  return data;
}

export async function fetchHealth(provider = "auto") {
  return apiFetch(`/health?provider=${encodeURIComponent(provider)}`);
}

export async function fetchDocuments() {
  return apiFetch("/documents");
}

export async function fetchDocumentDetails(docId) {
  return apiFetch(`/documents/${encodeURIComponent(docId)}`);
}

export async function fetchSessions() {
  return apiFetch("/sessions");
}

export async function createSession(title = "") {
  return apiFetch("/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
}

export async function fetchSession(sessionId) {
  return apiFetch(`/sessions/${encodeURIComponent(sessionId)}`);
}

export async function deleteSession(sessionId) {
  return apiFetch(`/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
}

export async function fetchMessages(sessionId = "") {
  const qs = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
  return apiFetch(`/messages${qs}`);
}

export function uploadPdfs(files, provider = "auto", onProgress = null) {
  const configErr = getConfigError();
  if (configErr) {
    return Promise.reject(new Error(configErr));
  }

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
        if (data === null) {
          reject(
            new Error(
              "Upload returned an unexpected response (not JSON). Verify VITE_API_URL points to your Render backend."
            )
          );
          return;
        }
        resolve(data);
      } else {
        const message =
          (data && (data.error || data.detail || data.message)) ||
          `Upload failed (${xhr.status}). ${buildUnreachableMessage()}`;
        reject(new Error(message));
      }
    });

    xhr.addEventListener("error", () => {
      reject(new Error(buildUnreachableMessage()));
    });

    xhr.addEventListener("timeout", () => {
      reject(new Error("Upload timed out. Please try again with a smaller PDF."));
    });

    xhr.timeout = 120000;
    xhr.send(formData);
  });
}

export async function deleteDocument(docId) {
  return apiFetch(`/documents/${encodeURIComponent(docId)}`, {
    method: "DELETE",
  });
}

export async function askQuestion(
  question,
  { provider = "auto", topK = 5, mode = "pdf_only", docIds = [], sessionId = null } = {}
) {
  return apiFetch("/ask", {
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
}

export async function clearLibraryAndChat() {
  return apiFetch("/clear", { method: "POST" });
}
