import React, { useEffect, useRef, useState } from "react";
import {
  askQuestion,
  clearLibraryAndChat,
  createSession,
  deleteDocument,
  deleteSession,
  fetchDocumentDetails,
  fetchDocuments,
  fetchHealth,
  fetchMessages,
  fetchSession,
  fetchSessions,
  uploadPdfs,
} from "./api.js";

const STARTER_PROMPTS = [
  {
    icon: "summary",
    title: "Summarize key points",
    prompt: "Summarize the main points of my uploaded PDF.",
  },
  {
    icon: "metrics",
    title: "Extract dates & metrics",
    prompt: "List the key dates, numbers, and takeaways.",
  },
  {
    icon: "insights",
    title: "Find conclusions",
    prompt: "What conclusions or recommendations are mentioned?",
  },
  {
    icon: "explain",
    title: "Explain simply",
    prompt: "Explain the most important topic in simple English.",
  },
];

function Icon({ name, size = 16, className = "" }) {
  const props = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: "1.85",
    strokeLinecap: "round",
    strokeLinejoin: "round",
    className,
    "aria-hidden": "true",
  };

  switch (name) {
    case "logo":
      return (
        <svg {...props} strokeWidth="2">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
          <path d="M14 2v6h6" />
          <path d="M9 13h6" />
          <path d="M9 17h4" />
        </svg>
      );
    case "plus":
      return (
        <svg {...props}>
          <path d="M12 5v14M5 12h14" />
        </svg>
      );
    case "upload":
      return (
        <svg {...props}>
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
          <polyline points="17 8 12 3 7 8" />
          <line x1="12" y1="3" x2="12" y2="15" />
        </svg>
      );
    case "file":
      return (
        <svg {...props}>
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
          <polyline points="14 2 14 8 20 8" />
        </svg>
      );
    case "trash":
      return (
        <svg {...props}>
          <path d="M3 6h18" />
          <path d="M8 6V4h8v2" />
          <path d="M19 6l-1 14H6L5 6" />
        </svg>
      );
    case "close":
      return (
        <svg {...props}>
          <path d="M18 6L6 18M6 6l12 12" />
        </svg>
      );
    case "menu":
      return (
        <svg {...props}>
          <path d="M4 6h16M4 12h16M4 18h16" />
        </svg>
      );
    case "message":
      return (
        <svg {...props}>
          <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
        </svg>
      );
    case "settings":
      return (
        <svg {...props}>
          <circle cx="12" cy="12" r="3" />
          <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.01a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.01a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
        </svg>
      );
    case "paperclip":
      return (
        <svg {...props}>
          <path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48" />
        </svg>
      );
    case "arrowUp":
      return (
        <svg {...props} strokeWidth="2.3">
          <line x1="12" y1="19" x2="12" y2="5" />
          <polyline points="5 12 12 5 19 12" />
        </svg>
      );
    case "arrowRight":
      return (
        <svg {...props}>
          <path d="M5 12h14M12 5l7 7-7 7" />
        </svg>
      );
    case "copy":
      return (
        <svg {...props}>
          <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
          <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
        </svg>
      );
    case "check":
      return (
        <svg {...props} strokeWidth="2.3">
          <polyline points="20 6 9 17 4 12" />
        </svg>
      );
    case "chevron":
      return (
        <svg {...props}>
          <polyline points="6 9 12 15 18 9" />
        </svg>
      );
    case "sparkles":
      return (
        <svg {...props}>
          <path d="M12 3l1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3z" />
        </svg>
      );
    case "summary":
      return (
        <svg {...props}>
          <path d="M4 6h16M4 12h12M4 18h8" />
        </svg>
      );
    case "metrics":
      return (
        <svg {...props}>
          <path d="M18 20V10M12 20V4M6 20v-6" />
        </svg>
      );
    case "insights":
      return (
        <svg {...props}>
          <circle cx="12" cy="12" r="9" />
          <path d="M12 8v4l2.5 2.5" />
        </svg>
      );
    case "explain":
      return (
        <svg {...props}>
          <path d="M9 18h6M10 22h4M12 2a7 7 0 0 0-4 12.7c.6.5 1 1.3 1 2.1V17h6v-.2c0-.8.4-1.6 1-2.1A7 7 0 0 0 12 2z" />
        </svg>
      );
    case "book":
      return (
        <svg {...props}>
          <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" />
          <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" />
        </svg>
      );
    case "warning":
      return (
        <svg {...props}>
          <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
          <line x1="12" y1="9" x2="12" y2="13" />
          <line x1="12" y1="17" x2="12.01" y2="17" />
        </svg>
      );
    case "user":
      return (
        <svg {...props}>
          <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" />
          <circle cx="12" cy="7" r="4" />
        </svg>
      );
    case "spinner":
      return (
        <svg {...props} className={`spin ${className}`}>
          <path d="M21 12a9 9 0 1 1-6.219-8.56" />
        </svg>
      );
    default:
      return null;
  }
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function renderInline(text, keyPrefix) {
  const parts = [];
  const regex = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*|\[\d+(?:\s*,\s*p\.\s*\d+)?\])/g;
  let lastIndex = 0;
  let match;
  let idx = 0;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      parts.push(<strong key={`${keyPrefix}-b-${idx}`}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith("`") && token.endsWith("`")) {
      parts.push(<code key={`${keyPrefix}-c-${idx}`}>{token.slice(1, -1)}</code>);
    } else if (token.startsWith("*") && token.endsWith("*")) {
      parts.push(<em key={`${keyPrefix}-i-${idx}`}>{token.slice(1, -1)}</em>);
    } else if (/^\[\d+(?:\s*,\s*p\.\s*\d+)?\]$/.test(token)) {
      parts.push(
        <span key={`${keyPrefix}-r-${idx}`} className="citation-badge">
          {token}
        </span>
      );
    }
    lastIndex = regex.lastIndex;
    idx += 1;
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }
  return parts;
}

function FormattedAnswer({ content }) {
  const lines = String(content || "").replace(/\r\n/g, "\n").split("\n");
  const blocks = [];
  let listItems = [];
  let listType = null;
  let paragraph = [];

  const flushParagraph = () => {
    if (paragraph.length) {
      const idx = blocks.length;
      blocks.push(
        <p key={`p-${idx}`}>
          {paragraph.map((line, i) => (
            <React.Fragment key={i}>
              {i > 0 && <br />}
              {renderInline(line, `p-${idx}-${i}`)}
            </React.Fragment>
          ))}
        </p>
      );
      paragraph = [];
    }
  };

  const flushList = () => {
    if (listItems.length) {
      const idx = blocks.length;
      const Tag = listType === "ol" ? "ol" : "ul";
      blocks.push(
        <Tag key={`l-${idx}`}>
          {listItems.map((item, i) => (
            <li key={i}>{renderInline(item, `l-${idx}-${i}`)}</li>
          ))}
        </Tag>
      );
      listItems = [];
      listType = null;
    }
  };

  lines.forEach((rawLine) => {
    const line = rawLine.trim();
    if (!line) {
      flushParagraph();
      flushList();
      return;
    }
    if (line.startsWith("> ")) {
      flushParagraph();
      flushList();
      const idx = blocks.length;
      blocks.push(
        <blockquote key={`q-${idx}`}>{renderInline(line.slice(2), `q-${idx}`)}</blockquote>
      );
      return;
    }
    const ulMatch = line.match(/^[-*]\s+(.*)$/);
    if (ulMatch) {
      flushParagraph();
      if (listType !== "ul") {
        flushList();
        listType = "ul";
      }
      listItems.push(ulMatch[1]);
      return;
    }
    const olMatch = line.match(/^\d+\.\s+(.*)$/);
    if (olMatch) {
      flushParagraph();
      if (listType !== "ol") {
        flushList();
        listType = "ol";
      }
      listItems.push(olMatch[1]);
      return;
    }
    const hMatch = line.match(/^#{1,3}\s+(.*)$/);
    if (hMatch) {
      flushParagraph();
      flushList();
      const idx = blocks.length;
      blocks.push(
        <h4 key={`h-${idx}`} className="answer-heading">
          {renderInline(hMatch[1], `h-${idx}`)}
        </h4>
      );
      return;
    }
    flushList();
    paragraph.push(line);
  });

  flushParagraph();
  flushList();

  return <div className="formatted-answer">{blocks}</div>;
}

function formatSessionTime(iso) {
  if (!iso) return "";
  try {
    const dt = new Date(iso);
    return dt.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  } catch {
    return "";
  }
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [backendError, setBackendError] = useState("");
  const [provider, setProvider] = useState("auto");
  const [answerMode, setAnswerMode] = useState("pdf_only");
  const [topK, setTopK] = useState(5);

  const [documents, setDocuments] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [isAsking, setIsAsking] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [uploadNotice, setUploadNotice] = useState(null);
  const [chatNotice, setChatNotice] = useState(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(true);
  const [expandedSources, setExpandedSources] = useState({});
  const [previewDoc, setPreviewDoc] = useState(null);
  const [copiedId, setCopiedId] = useState(null);
  const [isMobile, setIsMobile] = useState(
    () => typeof window !== "undefined" && window.matchMedia("(max-width: 640px)").matches
  );

  const fileInputRef = useRef(null);
  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    const mq = window.matchMedia("(max-width: 640px)");
    const onChange = (e) => setIsMobile(e.matches);
    setIsMobile(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  async function syncAll(selectedProvider = provider) {
    try {
      const [h, docsData, sessionsData, msgsData] = await Promise.all([
        fetchHealth(selectedProvider),
        fetchDocuments(),
        fetchSessions(),
        fetchMessages(),
      ]);
      setHealth(h);
      setDocuments(docsData.documents || []);
      setSessions(sessionsData.sessions || []);
      setActiveSessionId(sessionsData.active_session_id || msgsData.session_id || null);
      setMessages(msgsData.messages || []);
      setBackendError("");
    } catch (err) {
      setBackendError(err.message || "Unable to connect to the Flask backend.");
    }
  }

  useEffect(() => {
    syncAll("auto");
  }, []);

  useEffect(() => {
    fetchHealth(provider)
      .then((h) => {
        setHealth(h);
        setBackendError("");
      })
      .catch((err) => setBackendError(err.message));
  }, [provider]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isAsking]);

  async function handleFiles(fileList) {
    const pdfs = Array.from(fileList || []).filter((f) =>
      f.name.toLowerCase().endsWith(".pdf")
    );
    if (!pdfs.length) {
      setUploadNotice({ type: "error", text: "Please select valid .pdf files." });
      return;
    }

    setIsUploading(true);
    setUploadProgress(5);
    setUploadNotice({ type: "info", text: `Uploading ${pdfs.length} PDF file(s)...` });
    try {
      const res = await uploadPdfs(pdfs, provider, (pct) => {
        setUploadProgress(pct);
        if (pct >= 100) {
          setUploadNotice({ type: "info", text: "Extracting text & indexing in FAISS..." });
        }
      });
      const added = res.documents || [];
      setDocuments((prev) => [...added, ...prev]);
      // Keep selection focused on newly added single PDF when uploading into an empty workspace
      if (added.length === 1 && documents.length === 0) {
        setSelectedDocIds([]);
      }

      if (res.errors?.length) {
        setUploadNotice({
          type: "warning",
          text: `Uploaded ${added.length} PDF(s). Skipped: ${res.errors
            .map((e) => `${e.name} (${e.error})`)
            .join("; ")}`,
        });
      } else if (res.warnings?.length) {
        setUploadNotice({ type: "warning", text: res.warnings.join(" ") });
      } else {
        setUploadNotice({
          type: "success",
          text: `Indexed ${added.length} PDF(s) successfully.`,
        });
      }
      const h = await fetchHealth(provider);
      setHealth(h);
      setBackendError("");
    } catch (err) {
      setUploadNotice({ type: "error", text: err.message });
    } finally {
      setIsUploading(false);
      setUploadProgress(0);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function handleDeleteDoc(docId) {
    try {
      await deleteDocument(docId);
      setDocuments((prev) => prev.filter((d) => d.id !== docId));
      setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
      if (previewDoc?.id === docId) setPreviewDoc(null);
      const h = await fetchHealth(provider);
      setHealth(h);
    } catch (err) {
      setUploadNotice({ type: "error", text: err.message });
    }
  }

  function toggleDocSelection(docId) {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  }

  async function handlePreviewDoc(docId) {
    try {
      const res = await fetchDocumentDetails(docId);
      setPreviewDoc(res.document);
      setSidebarOpen(false);
    } catch (err) {
      setUploadNotice({ type: "error", text: err.message });
    }
  }

  async function handleAsk(customText) {
    const prompt = (customText ?? question).trim();
    if (!prompt || isAsking) return;

    if (answerMode === "pdf_only" && documents.length === 0) {
      setChatNotice({
        type: "warning",
        text: "PDF-Only Mode requires at least one uploaded PDF. Upload a PDF or switch to AI Knowledge Mode.",
      });
      return;
    }

    setChatNotice(null);
    setIsAsking(true);
    setQuestion("");
    if (textareaRef.current) textareaRef.current.style.height = "auto";

    const tempUser = {
      id: `temp-${Date.now()}`,
      role: "user",
      content: prompt,
      mode: answerMode,
      target_docs: activeTargetDocs.map((d) => d.name),
    };
    setMessages((prev) => [...prev, tempUser]);

    try {
      const res = await askQuestion(prompt, {
        provider,
        topK,
        mode: answerMode,
        docIds: selectedDocIds,
        sessionId: activeSessionId,
      });
      setMessages((prev) => [
        ...prev.filter((m) => m.id !== tempUser.id),
        res.user_message,
        res.assistant_message,
      ]);
      if (res.session_id) {
        setActiveSessionId(res.session_id);
      }
      if (res.session) {
        setSessions((prev) => [
          res.session,
          ...prev.filter((s) => s.id !== res.session.id),
        ]);
      }
      if (res.warning) {
        setChatNotice({ type: "warning", text: res.warning });
      }
      setBackendError("");
    } catch (err) {
      setMessages((prev) => prev.filter((m) => m.id !== tempUser.id));
      setChatNotice({ type: "error", text: err.message });
    } finally {
      setIsAsking(false);
    }
  }

  async function handleNewChat() {
    try {
      const res = await createSession();
      setActiveSessionId(res.session.id);
      setMessages([]);
      setExpandedSources({});
      setChatNotice(null);
      setSidebarOpen(false);
      // Keep previously saved chats in the sidebar for further study
      const sData = await fetchSessions();
      setSessions(sData.sessions || []);
    } catch (err) {
      setChatNotice({ type: "error", text: err.message });
    }
  }

  async function handleOpenSession(sessionId) {
    try {
      const res = await fetchSession(sessionId);
      setActiveSessionId(res.session.id);
      setMessages(res.messages || []);
      setExpandedSources({});
      setChatNotice(null);
      setSidebarOpen(false);
    } catch (err) {
      setChatNotice({ type: "error", text: err.message });
    }
  }

  async function handleDeleteSession(sessionId) {
    try {
      await deleteSession(sessionId);
      setSessions((prev) => prev.filter((s) => s.id !== sessionId));
      if (activeSessionId === sessionId) {
        setActiveSessionId(null);
        setMessages([]);
        setExpandedSources({});
      }
    } catch (err) {
      setChatNotice({ type: "error", text: err.message });
    }
  }

  async function handleClearAll() {
    if (!documents.length && !messages.length) return;
    try {
      await clearLibraryAndChat();
      setDocuments([]);
      setSelectedDocIds([]);
      setMessages([]);
      setExpandedSources({});
      setUploadNotice(null);
      setChatNotice(null);
      setPreviewDoc(null);
      setSidebarOpen(false);
      const [h, sData] = await Promise.all([fetchHealth(provider), fetchSessions()]);
      setHealth(h);
      setSessions(sData.sessions || []);
    } catch (err) {
      setChatNotice({ type: "error", text: err.message });
    }
  }

  function handleCopy(id, text) {
    navigator.clipboard?.writeText(text).then(() => {
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1600);
    });
  }

  function scrollToMessage(msgId) {
    const node = document.getElementById(`msg-${msgId}`);
    if (node) {
      node.scrollIntoView({ behavior: "smooth", block: "center" });
      setSidebarOpen(false);
    }
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleAsk();
    }
  }

  function handleTextareaInput(e) {
    setQuestion(e.target.value);
    e.target.style.height = "auto";
    e.target.style.height = `${Math.min(e.target.scrollHeight, 160)}px`;
  }

  const activeLabel = health?.active_provider || "offline";
  const isAiReady = activeLabel === "gemini" || activeLabel === "openai";
  const userHistory = messages.filter((m) => m.role === "user").slice().reverse();
  const validSelectedIds = selectedDocIds.filter((id) => documents.some((d) => d.id === id));
  const activeTargetDocs =
    validSelectedIds.length > 0
      ? documents.filter((d) => validSelectedIds.includes(d.id))
      : documents;
  const activeTargetLabel =
    documents.length === 0
      ? "No PDFs loaded"
      : activeTargetDocs.length === 1
        ? activeTargetDocs[0].name
        : validSelectedIds.length > 0
          ? `${activeTargetDocs.length} selected PDFs`
          : `All ${documents.length} PDFs`;

  return (
    <div className="app-layout">
      <div className="ambient-glow ambient-glow-1" aria-hidden="true" />
      <div className="ambient-glow ambient-glow-2" aria-hidden="true" />

      {sidebarOpen && (
        <div
          className="sidebar-backdrop"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Hidden shared file input (used by sidebar upload zone + chat paperclip) */}
      <input
        ref={fileInputRef}
        type="file"
        accept=".pdf,application/pdf"
        multiple
        hidden
        onChange={(e) => handleFiles(e.target.files)}
      />

      {/* Sidebar */}
      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="sidebar-top">
          <div className="brand-row">
            <div className="brand-mark">
              <Icon name="logo" size={18} />
            </div>
            <div className="brand-copy">
              <h1>AI PDF Q&amp;A Assistant</h1>
              <span className="brand-sub">RAG Workspace · FAISS + Gemini</span>
            </div>
            <button
              type="button"
              className="sidebar-close-btn"
              onClick={() => setSidebarOpen(false)}
              aria-label="Close sidebar"
            >
              <Icon name="close" size={16} />
            </button>
          </div>

          <button
            type="button"
            className="new-chat-btn"
            onClick={handleNewChat}
            title="Save current chat and start a new study session"
          >
            <Icon name="plus" size={16} />
            <span>New Chat</span>
          </button>
        </div>

        {/* Scrollable sidebar middle */}
        <div className="sidebar-scroll">
          {/* Upload Zone */}
          <div
            className={`upload-zone ${isDragging ? "dragging" : ""}`}
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              handleFiles(e.dataTransfer.files);
            }}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") fileInputRef.current?.click();
            }}
          >
            <div className="upload-icon-wrap">
              <Icon name={isUploading ? "spinner" : "upload"} size={18} />
            </div>
            <strong>
              {isUploading
                ? uploadProgress < 100
                  ? `Uploading… ${uploadProgress}%`
                  : "Indexing in FAISS…"
                : "Upload PDF(s)"}
            </strong>
            <span>Drag &amp; drop or click to browse</span>
            {isUploading && (
              <div className="upload-progress-track" aria-label={`Upload progress ${uploadProgress}%`}>
                <div
                  className="upload-progress-fill"
                  style={{ width: `${Math.max(8, uploadProgress)}%` }}
                />
              </div>
            )}
          </div>

          {uploadNotice && (
            <div className={`notice-box ${uploadNotice.type}`}>{uploadNotice.text}</div>
          )}

          {/* Uploaded PDFs */}
          <section className="sidebar-section">
            <div className="section-label">
              <span>Uploaded PDFs</span>
              <span className="section-label-actions">
                {validSelectedIds.length > 0 && (
                  <button
                    type="button"
                    className="select-all-link"
                    onClick={() => setSelectedDocIds([])}
                    title="Search across all uploaded PDFs"
                  >
                    All PDFs
                  </button>
                )}
                <span className="pill-count">{documents.length}</span>
              </span>
            </div>
            {documents.length === 0 ? (
              <p className="empty-hint">Upload a document to start indexing.</p>
            ) : (
              <ul className="doc-list">
                {documents.map((doc) => {
                  const isTargeted =
                    validSelectedIds.length > 0 && validSelectedIds.includes(doc.id);
                  return (
                    <li
                      key={doc.id}
                      className={`doc-item ${isTargeted ? "targeted" : ""}`}
                    >
                      <input
                        type="checkbox"
                        className="doc-select-check"
                        checked={isTargeted}
                        onChange={() => toggleDocSelection(doc.id)}
                        title={`Ask questions only in ${doc.name}`}
                        aria-label={`Select ${doc.name} for questions`}
                      />
                      <button
                        type="button"
                        className="doc-main"
                        onClick={() => handlePreviewDoc(doc.id)}
                        title="Preview extracted text"
                      >
                        <span className="doc-icon">
                          <Icon name="file" size={14} />
                        </span>
                        <span className="doc-info">
                          <span className="doc-name">{doc.name}</span>
                          <span className="doc-meta">
                            {doc.total_pages}p · {doc.chunk_count} chunks · {formatBytes(doc.size)}
                          </span>
                          <span className={`doc-tag ${doc.embedded ? "semantic" : "keyword"}`}>
                            {doc.embedded ? "● FAISS semantic" : "○ Keyword index"}
                            {isTargeted ? " · Active" : ""}
                          </span>
                        </span>
                      </button>
                      <button
                        type="button"
                        className="doc-remove"
                        onClick={() => handleDeleteDoc(doc.id)}
                        title="Remove PDF"
                        aria-label={`Remove ${doc.name}`}
                      >
                        <Icon name="trash" size={14} />
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </section>

          {/* Saved Study Chats (persisted in SQLite) */}
          <section className="sidebar-section">
            <div className="section-label">
              <span>Saved Chats</span>
              <span className="pill-count">{sessions.length}</span>
            </div>
            {sessions.length === 0 ? (
              <p className="empty-hint">Chats auto-save here for later study.</p>
            ) : (
              <ul className="history-list">
                {sessions.map((session) => {
                  const isActive = session.id === activeSessionId;
                  return (
                    <li
                      key={session.id}
                      className={`history-row ${isActive ? "active" : ""}`}
                    >
                      <button
                        type="button"
                        className="history-item"
                        onClick={() => handleOpenSession(session.id)}
                        title={session.title}
                      >
                        <Icon name="message" size={13} className="history-icon" />
                        <span className="history-copy">
                          <span className="history-text">{session.title}</span>
                          <span className="history-meta">
                            {session.message_count} msgs · {formatSessionTime(session.updated_at)}
                            {session.pdf_names?.length
                              ? ` · ${session.pdf_names[0]}`
                              : ""}
                          </span>
                        </span>
                      </button>
                      <button
                        type="button"
                        className="history-delete"
                        onClick={() => handleDeleteSession(session.id)}
                        title="Delete saved chat"
                        aria-label={`Delete chat ${session.title}`}
                      >
                        <Icon name="trash" size={13} />
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </section>
        </div>

        {/* Settings */}
        <div className="sidebar-footer">
          <button
            type="button"
            className="settings-toggle"
            onClick={() => setSettingsOpen((v) => !v)}
            aria-expanded={settingsOpen}
          >
            <span className="settings-toggle-left">
              <Icon name="settings" size={15} />
              <span>Settings</span>
            </span>
            <Icon
              name="chevron"
              size={14}
              className={`chevron ${settingsOpen ? "open" : ""}`}
            />
          </button>

          {settingsOpen && (
            <div className="settings-panel">
              <div className="setting-row">
                <span className="setting-label">Answer Mode</span>
                <div className="mode-toggle" role="group" aria-label="Answer mode selector">
                  <button
                    type="button"
                    className={`mode-btn ${answerMode === "pdf_only" ? "active pdf" : ""}`}
                    onClick={() => setAnswerMode("pdf_only")}
                  >
                    PDF-Only
                  </button>
                  <button
                    type="button"
                    className={`mode-btn ${answerMode === "ai_knowledge" ? "active ai" : ""}`}
                    onClick={() => setAnswerMode("ai_knowledge")}
                  >
                    AI Knowledge
                  </button>
                </div>
                <span className="mode-hint">
                  {answerMode === "pdf_only"
                    ? "Strictly grounded in your PDF with page citations."
                    : "Solves MCQs & explains topics in simple English."}
                </span>
              </div>

              <label className="setting-row">
                <span className="setting-label">AI Provider</span>
                <select value={provider} onChange={(e) => setProvider(e.target.value)}>
                  <option value="auto">Auto (from .env)</option>
                  <option value="gemini">Google Gemini</option>
                  <option value="openai">OpenAI</option>
                  <option value="extractive">Keyword Only (no key)</option>
                </select>
              </label>

              <label className="setting-row">
                <span className="setting-label-row">
                  <span className="setting-label">Retrieved Chunks (top-k)</span>
                  <span className="setting-value">{topK}</span>
                </span>
                <input
                  type="range"
                  min="2"
                  max="10"
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                />
              </label>
            </div>
          )}
        </div>
      </aside>

      {/* Main Chat Area */}
      <main className="chat-main">
        <header className="chat-header">
          <div className="header-left">
            <button
              type="button"
              className="menu-btn"
              onClick={() => setSidebarOpen((v) => !v)}
              aria-label="Toggle sidebar"
            >
              <Icon name="menu" size={18} />
            </button>

            <div className="header-title-group">
              <span className="header-title">Chat Workspace</span>
              <span className="header-subtitle" title={activeTargetLabel}>
                {documents.length > 0 ? `Asking in: ${activeTargetLabel}` : "No PDFs loaded"}
              </span>
            </div>

            <div className="header-mode-switch" role="group" aria-label="Quick answer mode switch">
              <button
                type="button"
                className={`mode-chip ${answerMode === "pdf_only" ? "active pdf" : ""}`}
                onClick={() => setAnswerMode("pdf_only")}
              >
                <Icon name="book" size={12} />
                <span>PDF-Only</span>
              </button>
              <button
                type="button"
                className={`mode-chip ${answerMode === "ai_knowledge" ? "active ai" : ""}`}
                onClick={() => setAnswerMode("ai_knowledge")}
              >
                <Icon name="sparkles" size={12} />
                <span>AI Knowledge</span>
              </button>
            </div>
          </div>

          <div
            className={`status-pill ${backendError ? "error" : isAiReady ? "ready" : "local"}`}
          >
            <span className="dot" />
            <span>
              {backendError
                ? "Backend offline"
                : isAiReady
                  ? `${activeLabel === "gemini" ? "Gemini" : "OpenAI"} connected`
                  : "Keyword mode"}
            </span>
          </div>
        </header>

        {backendError && (
          <div className="backend-banner">
            <span>
              <strong>Connection error:</strong> {backendError}
            </span>
            <button type="button" onClick={() => syncAll(provider)}>
              Retry
            </button>
          </div>
        )}

        <div className="chat-scroll">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-badge">
                <Icon name="sparkles" size={24} />
              </div>
              <div className="welcome-eyebrow">Semantic PDF Intelligence</div>
              <h2>Ask anything about your PDFs</h2>
              <p>
                Upload documents, reports, or question papers to extract accurate page-cited
                answers with <strong>FAISS</strong> vector search and <strong>Gemini</strong>.
              </p>

              <div className="starter-grid">
                {STARTER_PROMPTS.map((item, idx) => (
                  <button
                    key={item.title}
                    type="button"
                    className="starter-card"
                    onClick={() => handleAsk(item.prompt)}
                  >
                    <span className="starter-index">0{idx + 1}</span>
                    <span className="starter-icon">
                      <Icon name={item.icon} size={17} />
                    </span>
                    <span className="starter-copy">
                      <strong>{item.title}</strong>
                      <span>{item.prompt}</span>
                    </span>
                    <Icon name="arrowRight" size={15} className="starter-arrow" />
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="messages-list">
              {messages.map((msg) => (
                <div
                  key={msg.id}
                  id={`msg-${msg.id}`}
                  className={`msg-row ${msg.role}`}
                >
                  <div className="avatar">
                    <Icon name={msg.role === "user" ? "user" : "sparkles"} size={15} />
                  </div>
                  <div className="msg-content">
                    <div className="msg-header">
                      <span className="msg-author">
                        {msg.role === "user" ? "You" : "AI Assistant"}
                      </span>
                      {msg.provider && (
                        <span className="msg-meta">{msg.provider}</span>
                      )}
                      {msg.retrieval && msg.retrieval !== "none" && (
                        <span className={`msg-tag ${msg.retrieval}`}>{msg.retrieval}</span>
                      )}
                      {msg.target_docs && msg.target_docs.length > 0 && (
                        <span
                          className="msg-pdf-pill"
                          title={`PDF: ${msg.target_docs.join(", ")}`}
                        >
                          <Icon name="file" size={11} />
                          <span>
                            {msg.target_docs.length === 1
                              ? msg.target_docs[0]
                              : `${msg.target_docs.length} PDFs`}
                          </span>
                        </span>
                      )}
                      {msg.role === "assistant" && (
                        <button
                          type="button"
                          className={`copy-btn ${copiedId === msg.id ? "copied" : ""}`}
                          onClick={() => handleCopy(msg.id, msg.content)}
                        >
                          <Icon name={copiedId === msg.id ? "check" : "copy"} size={13} />
                          <span>{copiedId === msg.id ? "Copied" : "Copy"}</span>
                        </button>
                      )}
                    </div>

                    <div
                      className={`msg-body${
                        msg.role === "assistant" && msg.mode === "ai_knowledge"
                          ? " ai-knowledge-body"
                          : ""
                      }`}
                    >
                      {msg.role === "user" ? (
                        <p>{msg.content}</p>
                      ) : (
                        <FormattedAnswer content={msg.content} />
                      )}
                    </div>

                    {msg.sources && msg.sources.length > 0 && (
                      <div className="sources-block">
                        <button
                          type="button"
                          className="sources-toggle"
                          onClick={() =>
                            setExpandedSources((prev) => ({
                              ...prev,
                              [msg.id]: !prev[msg.id],
                            }))
                          }
                        >
                          <Icon name="file" size={13} />
                          <span>
                            {expandedSources[msg.id] ? "Hide" : "Show"} {msg.sources.length}{" "}
                            {msg.mode === "ai_knowledge"
                              ? "PDF context excerpt(s)"
                              : "source citation(s)"}
                          </span>
                          <Icon
                            name="chevron"
                            size={13}
                            className={`chevron ${expandedSources[msg.id] ? "open" : ""}`}
                          />
                        </button>

                        {expandedSources[msg.id] && (
                          <div className="sources-grid">
                            {msg.sources.map((src) => (
                              <div key={`${msg.id}-${src.index}`} className="source-card">
                                <div className="source-top">
                                  <span className="source-title">
                                    <span className="source-idx">[{src.index}]</span>
                                    <span className="source-filename">{src.source}</span>
                                  </span>
                                  <span className="source-page-pill">p. {src.page}</span>
                                </div>
                                <p className="source-excerpt">{src.text}</p>
                                {src.score > 0 && (
                                  <div className="source-score">
                                    Relevance: {src.score.toFixed(3)}
                                  </div>
                                )}
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              ))}

              {isAsking && (
                <div className="msg-row assistant">
                  <div className="avatar">
                    <Icon name="sparkles" size={15} />
                  </div>
                  <div className="msg-content">
                    <div className="msg-header">
                      <span className="msg-author">AI Assistant</span>
                      <span className="msg-meta">thinking…</span>
                    </div>
                    <div className="typing">
                      <span />
                      <span />
                      <span />
                    </div>
                  </div>
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        <footer className="composer-area">
          {chatNotice && (
            <div className={`notice-box wide ${chatNotice.type}`}>{chatNotice.text}</div>
          )}

          {documents.length > 0 && (
            <div className="active-pdf-bar" role="status" aria-live="polite">
              <span className="active-pdf-label">
                <Icon name="file" size={12} />
                <span>Asking in:</span>
              </span>
              {documents.length === 1 ? (
                <span className="active-pdf-chip" title={documents[0].name}>
                  {documents[0].name}
                </span>
              ) : (
                <select
                  className="active-pdf-select"
                  aria-label="Choose which PDF to ask questions in"
                  value={validSelectedIds.length === 1 ? validSelectedIds[0] : "__all__"}
                  onChange={(e) => {
                    const val = e.target.value;
                    setSelectedDocIds(val === "__all__" ? [] : [val]);
                  }}
                >
                  <option value="__all__">All PDFs ({documents.length})</option>
                  {documents.map((doc) => (
                    <option key={doc.id} value={doc.id}>
                      {doc.name}
                    </option>
                  ))}
                </select>
              )}
              {validSelectedIds.length > 1 && (
                <span className="active-pdf-chip">
                  {validSelectedIds.length} selected
                </span>
              )}
              {validSelectedIds.length > 0 && (
                <button
                  type="button"
                  className="active-pdf-reset"
                  onClick={() => setSelectedDocIds([])}
                  title="Search all uploaded PDFs"
                >
                  × All PDFs
                </button>
              )}
            </div>
          )}

          <form
            className="composer-form"
            onSubmit={(e) => {
              e.preventDefault();
              handleAsk();
            }}
          >
            <button
              type="button"
              className="attach-btn"
              onClick={() => fileInputRef.current?.click()}
              title="Attach PDF file(s)"
              aria-label="Attach PDF file"
              disabled={isUploading}
            >
              <Icon name={isUploading ? "spinner" : "paperclip"} size={17} />
            </button>

            <textarea
              ref={textareaRef}
              rows={1}
              value={question}
              onChange={handleTextareaInput}
              onKeyDown={handleKeyDown}
              placeholder={
                isMobile
                  ? "Ask a question about your PDF..."
                  : answerMode === "pdf_only"
                    ? "Ask a question grounded in your PDFs… (Enter to send)"
                    : "Ask anything or solve PDF questions with AI… (Enter to send)"
              }
            />

            <button
              type="submit"
              className="send-btn"
              disabled={isAsking || !question.trim()}
              aria-label="Send question"
              title="Send message"
            >
              <Icon name="arrowUp" size={17} />
            </button>
          </form>

          <p className="composer-hint">
            {answerMode === "pdf_only"
              ? "PDF-Only Mode · Answers come strictly from your uploaded PDFs with page citations."
              : "AI Knowledge Mode · Uses AI general knowledge — verify important facts."}
          </p>
        </footer>
      </main>

      {/* Extracted text preview modal */}
      {previewDoc && (
        <div className="modal-backdrop" onClick={() => setPreviewDoc(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <div className="modal-title-wrap">
                <span className="modal-icon">
                  <Icon name="file" size={16} />
                </span>
                <div>
                  <h3>{previewDoc.name}</h3>
                  <span>
                    {previewDoc.total_pages} page(s) · {previewDoc.chunk_count} chunks ·{" "}
                    {previewDoc.embedded ? "FAISS semantic index" : "Keyword index"}
                  </span>
                </div>
              </div>
              <button
                type="button"
                className="modal-close"
                onClick={() => setPreviewDoc(null)}
                aria-label="Close preview"
              >
                <Icon name="close" size={18} />
              </button>
            </div>
            <pre className="modal-text">{previewDoc.extracted_text}</pre>
          </div>
        </div>
      )}
    </div>
  );
}
