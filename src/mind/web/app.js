/* ==========================================================================
   Mind RAG — 3-Pane Web UI Controller
   All API traffic goes strictly to local FastAPI relative endpoints:
     - GET  /api/files
     - GET  /api/stats
     - POST /api/eval
     - POST /api/chat/stream
   ========================================================================== */

(() => {
  "use strict";

  const DEFAULT_TOP_K = 5;

  function createEmptySession() {
    return {
      queries: 0,
      promptTokens: 0,
      completionTokens: 0,
      totalTokens: 0,
      totalRetrieveMs: 0,
      totalGenerateMs: 0,
      lastRetrieveMs: null,
      lastGenerateMs: null,
    };
  }

  const state = {
    files: [],
    fileFilter: "",
    folderExpanded: {
      indexed: true,
      unindexed: true,
    },
    expandedDocs: new Set(),
    selectedFilename: null, // null = All Documents
    searchMode: "hybrid",   // "hybrid" | "dense" | "sparse"
    rerank: false,
    topK: DEFAULT_TOP_K,
    messages: [],           // [{ role: "user"|"assistant", content: string }]
    isStreaming: false,
    abortController: null,
    isRunningEval: false,
    lastEval: null,
    session: createEmptySession(),
  };

  // DOM References
  const el = {
    leftPanel: document.getElementById("leftPanel"),
    rightPanel: document.getElementById("rightPanel"),
    drawerBackdrop: document.getElementById("drawerBackdrop"),
    toggleLeftBtn: document.getElementById("toggleLeftBtn"),
    toggleRightBtn: document.getElementById("toggleRightBtn"),

    // Left panel
    filesSubtitle: document.getElementById("filesSubtitle"),
    refreshFilesBtn: document.getElementById("refreshFilesBtn"),
    fileFilterInput: document.getElementById("fileFilterInput"),
    filesTree: document.getElementById("filesTree"),

    // Center header
    activeScopePill: document.getElementById("activeScopePill"),
    activeScopeLabel: document.getElementById("activeScopeLabel"),
    clearScopeBtn: document.getElementById("clearScopeBtn"),
    searchModeControl: document.getElementById("searchModeControl"),
    rerankToggle: document.getElementById("rerankToggle"),

    // Center chat
    chatViewport: document.getElementById("chatViewport"),
    chatStream: document.getElementById("chatStream"),
    welcomeState: document.getElementById("welcomeState"),
    chatForm: document.getElementById("chatForm"),
    chatInput: document.getElementById("chatInput"),
    newChatBtn: document.getElementById("newChatBtn"),
    sendBtn: document.getElementById("sendBtn"),
    sendIcon: document.getElementById("sendIcon"),
    stopIcon: document.getElementById("stopIcon"),

    // Right stats
    statsStatusText: document.getElementById("statsStatusText"),
    refreshStatsBtn: document.getElementById("refreshStatsBtn"),
    queriesRunPill: document.getElementById("queriesRunPill"),
    totalTokensVal: document.getElementById("totalTokensVal"),
    promptTokenBar: document.getElementById("promptTokenBar"),
    completionTokenBar: document.getElementById("completionTokenBar"),
    promptTokensVal: document.getElementById("promptTokensVal"),
    completionTokensVal: document.getElementById("completionTokensVal"),

    lastRetrieveVal: document.getElementById("lastRetrieveVal"),
    avgRetrieveVal: document.getElementById("avgRetrieveVal"),
    lastGenerateVal: document.getElementById("lastGenerateVal"),
    avgGenerateVal: document.getElementById("avgGenerateVal"),

    collectionNamePill: document.getElementById("collectionNamePill"),
    chunksCountVal: document.getElementById("chunksCountVal"),
    indexedTokensVal: document.getElementById("indexedTokensVal"),
    embeddingModelVal: document.getElementById("embeddingModelVal"),
    vectorDimVal: document.getElementById("vectorDimVal"),

    evalDetails: document.getElementById("evalDetails"),
    evalSummaryPill: document.getElementById("evalSummaryPill"),
    runEvalBtn: document.getElementById("runEvalBtn"),
    evalSpinner: document.getElementById("evalSpinner"),
    evalBtnLabel: document.getElementById("evalBtnLabel"),
    evalEmptyState: document.getElementById("evalEmptyState"),
    evalMetricsBody: document.getElementById("evalMetricsBody"),
    hitAtKLabel: document.getElementById("hitAtKLabel"),
    hitAtKVal: document.getElementById("hitAtKVal"),
    hitAtKBar: document.getElementById("hitAtKBar"),
    mrrAtKLabel: document.getElementById("mrrAtKLabel"),
    mrrAtKVal: document.getElementById("mrrAtKVal"),
    mrrAtKBar: document.getElementById("mrrAtKBar"),
    keywordRecallVal: document.getElementById("keywordRecallVal"),
    keywordRecallBar: document.getElementById("keywordRecallBar"),
    evalLatencyVal: document.getElementById("evalLatencyVal"),
    evalErrorMsg: document.getElementById("evalErrorMsg"),

    auditCountPill: document.getElementById("auditCountPill"),
    auditList: document.getElementById("auditList"),
  };

  /* ========================================================================
     Formatting & Escaping Helpers
     ======================================================================== */

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatNumber(n) {
    const num = Number(n);
    if (!Number.isFinite(num)) return "0";
    return num.toLocaleString("en-US");
  }

  function formatCompact(n) {
    const num = Number(n);
    if (!Number.isFinite(num)) return "0";
    if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(1)}M`;
    if (num >= 10_000) return `${(num / 1_000).toFixed(1)}k`;
    return num.toLocaleString("en-US");
  }

  function formatMs(ms) {
    if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "—";
    const val = Number(ms);
    if (val >= 1000) return `${(val / 1000).toFixed(2)} s`;
    return `${Math.round(val)} ms`;
  }

  function formatShortDuration(ms) {
    if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "";
    const val = Number(ms);
    if (val >= 1000) return `${(val / 1000).toFixed(1)}s`;
    return `${Math.round(val)}ms`;
  }

  function normalizeRatio(val) {
    const num = Number(val);
    if (!Number.isFinite(num)) return 0;
    return num > 1 ? Math.min(num / 100, 1) : Math.max(0, Math.min(num, 1));
  }

  function formatPercent(val) {
    return `${(normalizeRatio(val) * 100).toFixed(1)}%`;
  }

  function formatCompactPercent(val) {
    const pct = normalizeRatio(val) * 100;
    const rounded = Number(pct.toFixed(1));
    return Number.isInteger(rounded) ? `${Math.round(rounded)}%` : `${rounded.toFixed(1)}%`;
  }

  function formatSearchModeLabel(searchMode, rerank) {
    const labels = {
      hybrid: "Hybrid",
      dense: "Dense",
      sparse: "Sparse",
    };
    const key = String(searchMode || "").trim().toLowerCase();
    const base = labels[key] || (key ? key.charAt(0).toUpperCase() + key.slice(1) : "");
    if (!base) return "";
    return rerank ? `${base} + Rerank` : base;
  }

  function formatPages(pages) {
    if (!Array.isArray(pages) || pages.length === 0) return "";
    const nums = [...new Set(pages.map(Number).filter(Number.isFinite))].sort((a, b) => a - b);
    if (nums.length === 0) return "";
    if (nums.length === 1) return `p. ${nums[0]}`;
    if (nums.length <= 3) return `pp. ${nums.join(", ")}`;
    return `pp. ${nums[0]}–${nums[nums.length - 1]}`;
  }

  function shortModelName(name) {
    if (!name) return "—";
    const parts = String(name).split("/");
    return parts[parts.length - 1] || String(name);
  }

  function formatRelativeTime(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    const diffSec = Math.floor((Date.now() - d.getTime()) / 1000);
    if (diffSec < 10) return "just now";
    if (diffSec < 60) return `${diffSec}s ago`;
    const diffMin = Math.floor(diffSec / 60);
    if (diffMin < 60) return `${diffMin}m ago`;
    const diffHr = Math.floor(diffMin / 60);
    if (diffHr < 24) return `${diffHr}h ago`;
    return d.toLocaleDateString("en-US", { month: "short", day: "numeric" });
  }

  /* ========================================================================
     Safe Built-In Markdown Renderer (Zero External Dependencies)
     ======================================================================== */

  function renderInlineMarkdown(rawText) {
    const codeSlots = [];
    let text = rawText.replace(/`([^`\n]+)`/g, (_, code) => {
      const idx = codeSlots.length;
      codeSlots.push(`<code class="inline-code">${escapeHtml(code)}</code>`);
      return `\u0000CODE${idx}\u0000`;
    });

    text = escapeHtml(text);

    text = text.replace(/\*\*\*([^*\n]+)\*\*\*/g, "<strong><em>$1</em></strong>");
    text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/__([^_\n]+)__/g, "<strong>$1</strong>");
    text = text.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");

    text = text.replace(/\[(\d{1,2})\]/g, (_, num) => {
      return `<button type="button" class="cite-badge" data-cite-idx="${num}" title="Inspect source [${num}]">${num}</button>`;
    });

    text = text.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeSlots[Number(idx)] || "");
    return text;
  }

  function isTableDivider(line) {
    return /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(line);
  }

  function splitTableRow(line) {
    let trimmed = line.trim();
    if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
    if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
    return trimmed.split("|").map((cell) => cell.trim());
  }

  function renderMarkdown(markdownText) {
    if (!markdownText) return "";
    const normalized = String(markdownText).replace(/\r\n/g, "\n");

    const blocks = [];
    const fencedRegex = /```([a-zA-Z0-9_-]*)\n?([\s\S]*?)```/g;
    const withoutFences = normalized.replace(fencedRegex, (_, lang, code) => {
      const idx = blocks.length;
      const langAttr = lang ? ` data-lang="${escapeHtml(lang)}"` : "";
      blocks.push(`<pre class="code-block"${langAttr}><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`);
      return `\n\u0000BLOCK${idx}\u0000\n`;
    });

    const lines = withoutFences.split("\n");
    const html = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();

      if (!trimmed) {
        i += 1;
        continue;
      }

      const blockMatch = trimmed.match(/^\u0000BLOCK(\d+)\u0000$/);
      if (blockMatch) {
        html.push(blocks[Number(blockMatch[1])] || "");
        i += 1;
        continue;
      }

      if (/^([-*_])\1{2,}$/.test(trimmed)) {
        html.push("<hr />");
        i += 1;
        continue;
      }

      const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (headingMatch) {
        const level = headingMatch[1].length;
        html.push(`<h${level}>${renderInlineMarkdown(headingMatch[2])}</h${level}>`);
        i += 1;
        continue;
      }

      if (line.includes("|") && i + 1 < lines.length && isTableDivider(lines[i + 1])) {
        const headers = splitTableRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
          rows.push(splitTableRow(lines[i]));
          i += 1;
        }
        const thead = `<thead><tr>${headers.map((h) => `<th>${renderInlineMarkdown(h)}</th>`).join("")}</tr></thead>`;
        const tbody = rows.length
          ? `<tbody>${rows.map((r) => `<tr>${headers.map((_, ci) => `<td>${renderInlineMarkdown(r[ci] ?? "")}</td>`).join("")}</tr>`).join("")}</tbody>`
          : "";
        html.push(`<div class="md-table-wrap"><table>${thead}${tbody}</table></div>`);
        continue;
      }

      if (trimmed.startsWith(">")) {
        const quoteLines = [];
        while (i < lines.length && lines[i].trim().startsWith(">")) {
          quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
          i += 1;
        }
        html.push(`<blockquote>${quoteLines.map(renderInlineMarkdown).join("<br />")}</blockquote>`);
        continue;
      }

      if (/^[-*+]\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push(lines[i].trim().replace(/^[-*+]\s+/, ""));
          i += 1;
        }
        html.push(`<ul>${items.map((item) => `<li>${renderInlineMarkdown(item)}</li>`).join("")}</ul>`);
        continue;
      }

      if (/^\d+[.)]\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) {
          items.push(lines[i].trim().replace(/^\d+[.)]\s+/, ""));
          i += 1;
        }
        html.push(`<ol>${items.map((item) => `<li>${renderInlineMarkdown(item)}</li>`).join("")}</ol>`);
        continue;
      }

      const paraLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^\u0000BLOCK\d+\u0000$/.test(lines[i].trim()) &&
        !/^(#{1,4})\s+/.test(lines[i].trim()) &&
        !/^[-*+]\s+/.test(lines[i].trim()) &&
        !/^\d+[.)]\s+/.test(lines[i].trim()) &&
        !lines[i].trim().startsWith(">") &&
        !(lines[i].includes("|") && i + 1 < lines.length && isTableDivider(lines[i + 1]))
      ) {
        paraLines.push(lines[i].trim());
        i += 1;
      }
      html.push(`<p>${paraLines.map(renderInlineMarkdown).join("<br />")}</p>`);
    }

    return html.join("");
  }

  /* ========================================================================
     LEFT PANEL — FILES TREE
     ======================================================================== */

  async function fetchFiles() {
    el.refreshFilesBtn.classList.add("spinning");
    try {
      const res = await fetch("/api/files");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.files = Array.isArray(data.files) ? data.files : [];
      const indexedCount = state.files.filter((f) => f.indexed).length;
      el.filesSubtitle.textContent = `${state.files.length} file${state.files.length === 1 ? "" : "s"} · ${indexedCount} indexed`;
      renderFilesTree();
    } catch (err) {
      el.filesSubtitle.textContent = "Unable to load files";
      el.filesTree.innerHTML = `<div class="tree-empty">Failed to load documents (${escapeHtml(err.message)}).</div>`;
    } finally {
      el.refreshFilesBtn.classList.remove("spinning");
    }
  }

  function selectScope(filename) {
    state.selectedFilename = filename || null;
    if (state.selectedFilename) {
      el.activeScopeLabel.textContent = state.selectedFilename;
      el.activeScopePill.classList.add("scoped");
      el.clearScopeBtn.classList.remove("hidden");
    } else {
      el.activeScopeLabel.textContent = "All Documents";
      el.activeScopePill.classList.remove("scoped");
      el.clearScopeBtn.classList.add("hidden");
    }
    renderFilesTree();
    closeDrawers();
  }

  function renderFilesTree() {
    const query = state.fileFilter.trim().toLowerCase();
    const totalChunks = state.files.reduce((sum, f) => sum + Number(f.chunks || 0), 0);

    const matchesFilter = (f) => {
      if (!query) return true;
      if (String(f.filename || "").toLowerCase().includes(query)) return true;
      return Array.isArray(f.sections) && f.sections.some((s) => String(s).toLowerCase().includes(query));
    };

    const visibleFiles = state.files.filter(matchesFilter);
    const indexedFiles = visibleFiles.filter((f) => f.indexed);
    const unindexedFiles = visibleFiles.filter((f) => !f.indexed);

    const parts = [];

    // Root "All Documents" node
    const allActive = state.selectedFilename === null ? " active" : "";
    parts.push(`
      <button type="button" class="tree-root-item${allActive}" data-action="select-all" role="treeitem" aria-selected="${state.selectedFilename === null}">
        <span class="tree-root-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polygon points="12 2 2 7 12 12 22 7 12 2"></polygon>
            <polyline points="2 17 12 22 22 17"></polyline>
            <polyline points="2 12 12 17 22 12"></polyline>
          </svg>
        </span>
        <span class="tree-root-info">
          <span class="tree-root-name">All Documents</span>
          <span class="tree-root-meta">${state.files.length} ${state.files.length === 1 ? "doc" : "docs"} · ${formatNumber(totalChunks)} chunks</span>
        </span>
      </button>
    `);

    if (visibleFiles.length === 0) {
      parts.push(`<div class="tree-empty">${query ? "No matching files or sections." : "No documents found in Data/ or Qdrant."}</div>`);
      el.filesTree.innerHTML = parts.join("");
      return;
    }

    const renderFolder = (folderKey, label, list) => {
      if (list.length === 0) return "";
      const isExpanded = state.folderExpanded[folderKey] !== false;
      const docsHtml = isExpanded ? list.map((file) => renderDocNode(file, query)).join("") : "";
      return `
        <div class="tree-folder-group">
          <button type="button" class="tree-folder-row" data-action="toggle-folder" data-folder="${folderKey}" aria-expanded="${isExpanded}">
            <span class="tree-chevron${isExpanded ? " expanded" : ""}" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="11" height="11" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="9 18 15 12 9 6"></polyline>
              </svg>
            </span>
            <span>${escapeHtml(label)} (${list.length})</span>
          </button>
          ${isExpanded ? `<div class="tree-folder-children">${docsHtml}</div>` : ""}
        </div>
      `;
    };

    parts.push(renderFolder("indexed", "Indexed", indexedFiles));
    parts.push(renderFolder("unindexed", "Unindexed", unindexedFiles));

    el.filesTree.innerHTML = parts.join("");
  }

  function renderDocNode(file, filterQuery) {
    const filename = String(file.filename || "Untitled");
    const isActive = state.selectedFilename === filename;
    const sections = Array.isArray(file.sections) ? file.sections.filter(Boolean) : [];
    const hasSections = sections.length > 0;
    const isExpanded = state.expandedDocs.has(filename) || (Boolean(filterQuery) && hasSections);
    const pagesCount = Array.isArray(file.pages) ? file.pages.length : 0;
    const chunksCount = Number(file.chunks || 0);

    const chevronHtml = hasSections
      ? `<span class="tree-chevron doc-expand-btn${isExpanded ? " expanded" : ""}" data-action="toggle-doc" data-filename="${escapeHtml(filename)}" title="Show sections">
           <svg viewBox="0 0 24 24" width="11" height="11" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
             <polyline points="9 18 15 12 9 6"></polyline>
           </svg>
         </span>`
      : `<span class="tree-chevron" style="opacity:0.2" aria-hidden="true">•</span>`;

    const metaParts = [];
    if (file.indexed) {
      if (chunksCount > 0) metaParts.push(`${formatNumber(chunksCount)} chunks`);
      if (pagesCount > 0) metaParts.push(`${formatNumber(pagesCount)} pp`);
    }
    const metaText = file.indexed ? (metaParts.join(" · ") || "Indexed") : "Not indexed";

    let sectionsHtml = "";
    if (hasSections && isExpanded) {
      const shownSections = sections.slice(0, 12);
      sectionsHtml = `
        <div class="doc-sections-list">
          ${shownSections
            .map(
              (sec) => `
            <button type="button" class="doc-section-item" data-action="select-section" data-filename="${escapeHtml(filename)}" data-section="${escapeHtml(sec)}" title="${escapeHtml(sec)}">
              <span class="section-bullet"></span>
              <span class="section-name">${escapeHtml(sec)}</span>
            </button>
          `
            )
            .join("")}
        </div>
      `;
    }

    return `
      <div class="tree-doc-node">
        <div class="tree-doc-row${isActive ? " active" : ""}" data-action="select-doc" data-filename="${escapeHtml(filename)}" role="treeitem" aria-selected="${isActive}">
          ${chevronHtml}
          <div class="doc-main">
            <div class="doc-title-line">
              <span class="status-dot ${file.indexed ? "dot-indexed" : "dot-unindexed"}" title="${file.indexed ? "Indexed in Qdrant" : "Not yet indexed"}"></span>
              <span class="doc-filename" title="${escapeHtml(filename)}">${escapeHtml(filename)}</span>
            </div>
            <div class="doc-meta-line">${escapeHtml(metaText)}</div>
          </div>
        </div>
        ${sectionsHtml}
      </div>
    `;
  }

  /* ========================================================================
     RIGHT PANEL — STATS, EVALS & AUDIT LOG
     ======================================================================== */

  async function fetchStats() {
    el.refreshStatsBtn.classList.add("spinning");
    try {
      const res = await fetch("/api/stats");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      renderStats(data);
      el.statsStatusText.textContent = "Live RAG metrics";
    } catch (err) {
      el.statsStatusText.textContent = `Stats unavailable (${err.message})`;
    } finally {
      el.refreshStatsBtn.classList.remove("spinning");
    }
  }

  function renderSessionStats() {
    const s = state.session;

    // 1. Tokens Used (strictly current session)
    el.queriesRunPill.textContent = `${formatNumber(s.queries)} ${s.queries === 1 ? "query" : "queries"}`;
    el.totalTokensVal.textContent = formatNumber(s.totalTokens);
    el.promptTokensVal.textContent = formatNumber(s.promptTokens);
    el.completionTokensVal.textContent = formatNumber(s.completionTokens);

    const denom = s.promptTokens + s.completionTokens;
    const promptPct = denom > 0 ? Math.max(4, Math.min(96, (s.promptTokens / denom) * 100)) : 50;
    el.promptTokenBar.style.width = `${promptPct}%`;
    el.completionTokenBar.style.width = `${100 - promptPct}%`;

    // 2. Time (strictly current session)
    const avgRetrieveMs = s.queries > 0 ? s.totalRetrieveMs / s.queries : 0;
    const avgGenerateMs = s.queries > 0 ? s.totalGenerateMs / s.queries : 0;
    el.avgRetrieveVal.textContent = formatMs(avgRetrieveMs);
    el.avgGenerateVal.textContent = formatMs(avgGenerateMs);
    el.lastRetrieveVal.textContent = formatMs(s.lastRetrieveMs);
    el.lastGenerateVal.textContent = formatMs(s.lastGenerateMs);
  }

  function renderStats(data) {
    if (!data || typeof data !== "object") return;

    // 3. Chunks (from /api/stats)
    el.collectionNamePill.textContent = data.collection || "mind_documents";
    el.chunksCountVal.textContent = formatNumber(data.points_count || 0);
    el.indexedTokensVal.textContent = formatCompact(data.indexed_tokens || 0);

    const embedModel = data.embedding_model || "—";
    el.embeddingModelVal.textContent = shortModelName(embedModel);
    el.embeddingModelVal.title = embedModel;
    el.vectorDimVal.textContent = data.vector_size ? `${data.vector_size}d` : "1024d";

    // 4. Eval Metrics
    renderEvalMetrics(data.eval_metrics || null);

    // 5. Recent Audit
    renderAuditLog(Array.isArray(data.recent_audit) ? data.recent_audit : []);
  }

  function renderEvalMetrics(evalData) {
    state.lastEval = evalData && typeof evalData === "object" ? evalData : null;

    if (!evalData || typeof evalData !== "object") {
      el.evalEmptyState.classList.remove("hidden");
      el.evalMetricsBody.classList.add("hidden");
      if (el.evalSummaryPill) {
        el.evalSummaryPill.textContent = "Not run";
        el.evalSummaryPill.title = "No cached evaluation";
        el.evalSummaryPill.classList.remove("has-score", "is-running");
      }
      return;
    }

    el.evalEmptyState.classList.add("hidden");
    el.evalMetricsBody.classList.remove("hidden");

    const topK = evalData.top_k ?? 5;
    const hitRatio = normalizeRatio(evalData.hit_at_k);
    const mrrRatio = normalizeRatio(evalData.mrr_at_k);
    const kwRatio = normalizeRatio(evalData.avg_keyword_recall);

    if (el.evalSummaryPill) {
      el.evalSummaryPill.textContent = formatCompactPercent(hitRatio);
      el.evalSummaryPill.title = `Hit@${topK}: ${formatPercent(hitRatio)} · MRR@${topK}: ${mrrRatio.toFixed(3)}`;
      el.evalSummaryPill.classList.remove("is-running");
      el.evalSummaryPill.classList.add("has-score");
    }

    el.hitAtKLabel.textContent = `Hit@${topK}`;
    el.hitAtKVal.textContent = formatPercent(hitRatio);
    el.hitAtKBar.style.width = `${(hitRatio * 100).toFixed(1)}%`;

    el.mrrAtKLabel.textContent = `MRR@${topK}`;
    el.mrrAtKVal.textContent = mrrRatio.toFixed(3);
    el.mrrAtKBar.style.width = `${(mrrRatio * 100).toFixed(1)}%`;

    el.keywordRecallVal.textContent = formatPercent(kwRatio);
    el.keywordRecallBar.style.width = `${(kwRatio * 100).toFixed(1)}%`;

    el.evalLatencyVal.textContent = formatMs(evalData.avg_latency_ms);
  }

  function renderAuditLog(entries) {
    el.auditCountPill.textContent = String(entries.length);
    if (!entries.length) {
      el.auditList.innerHTML = `<div class="audit-empty">No queries logged yet.</div>`;
      return;
    }

    el.auditList.innerHTML = entries
      .map((entry) => {
        const totalTok =
          entry.usage && typeof entry.usage === "object"
            ? Number(entry.usage.total_tokens || 0)
            : 0;
        const retMs = entry.retrieval_ms !== undefined ? Number(entry.retrieval_ms) : null;
        const genMs = entry.generation_ms !== undefined ? Number(entry.generation_ms) : null;

        const metaParts = [];
        if (totalTok > 0) metaParts.push(`${formatNumber(totalTok)} tok`);
        if (retMs !== null && genMs !== null) {
          metaParts.push(formatShortDuration(retMs + genMs));
        } else if (genMs !== null) {
          metaParts.push(formatShortDuration(genMs));
        } else if (retMs !== null) {
          metaParts.push(formatShortDuration(retMs));
        }
        if (entry.search_mode) metaParts.push(String(entry.search_mode));

        return `
          <div class="audit-item">
            <div class="audit-top">
              <span class="audit-user">@${escapeHtml(entry.user || "local")}</span>
              <span>${escapeHtml(formatRelativeTime(entry.timestamp))}</span>
            </div>
            <div class="audit-query" title="${escapeHtml(entry.original_query || "")}">${escapeHtml(entry.original_query || "—")}</div>
            ${metaParts.length ? `<div class="audit-meta">${escapeHtml(metaParts.join(" · "))}</div>` : ""}
          </div>
        `;
      })
      .join("");
  }

  async function runEval() {
    if (el.evalDetails) el.evalDetails.open = true;
    if (state.isRunningEval) return;
    state.isRunningEval = true;
    el.runEvalBtn.disabled = true;
    el.evalSpinner.classList.remove("hidden");
    el.evalBtnLabel.textContent = "Running…";
    el.evalErrorMsg.classList.add("hidden");
    if (el.evalSummaryPill) {
      el.evalSummaryPill.textContent = "Running…";
      el.evalSummaryPill.title = "Running retrieval evaluation";
      el.evalSummaryPill.classList.remove("has-score");
      el.evalSummaryPill.classList.add("is-running");
    }

    try {
      const res = await fetch("/api/eval", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: state.searchMode,
          rerank: state.rerank,
          top_k: state.topK,
        }),
      });
      if (!res.ok) {
        const errBody = await res.text();
        throw new Error(errBody || `HTTP ${res.status}`);
      }
      const metrics = await res.json();
      renderEvalMetrics(metrics);
      fetchStats();
    } catch (err) {
      renderEvalMetrics(state.lastEval);
      el.evalErrorMsg.textContent = `Eval failed: ${err.message}`;
      el.evalErrorMsg.classList.remove("hidden");
    } finally {
      state.isRunningEval = false;
      el.runEvalBtn.disabled = false;
      el.evalSpinner.classList.add("hidden");
      el.evalBtnLabel.textContent = "Run Eval";
    }
  }

  /* ========================================================================
     CENTER PANEL — CHAT & SSE STREAMING
     ======================================================================== */

  function scrollToBottom(force = false) {
    const vp = el.chatViewport;
    const nearBottom = vp.scrollHeight - vp.scrollTop - vp.clientHeight < 140;
    if (force || nearBottom) {
      vp.scrollTop = vp.scrollHeight;
    }
  }

  function hideWelcomeIfNeeded() {
    if (el.welcomeState && !el.welcomeState.classList.contains("hidden")) {
      el.welcomeState.classList.add("hidden");
    }
  }

  function appendUserBubble(content) {
    hideWelcomeIfNeeded();
    const row = document.createElement("div");
    row.className = "msg-row msg-row-user";
    row.innerHTML = `
      <div class="msg-sender-label">
        <span>You</span>
        <span class="sender-dot-user"></span>
      </div>
      <div class="speech-bubble bubble-user">${escapeHtml(content).replace(/\n/g, "<br />")}</div>
    `;
    el.chatStream.appendChild(row);
    scrollToBottom(true);
    return row;
  }

  function createAssistantMessageUI() {
    hideWelcomeIfNeeded();
    const row = document.createElement("div");
    row.className = "msg-row msg-row-assistant";
    row.innerHTML = `
      <div class="msg-sender-label">
        <span class="sender-dot-assistant"></span>
        <span>Mind</span>
      </div>
      <div class="rewritten-pill hidden" data-role="rewritten"></div>
      <div class="speech-bubble bubble-assistant" data-role="bubble">
        <div class="md-content" data-role="content">
          <span class="streaming-placeholder">
            <span class="typing-dots"><span></span><span></span><span></span></span>
            <span>Retrieving relevant chunks…</span>
          </span>
        </div>
      </div>
      <div class="msg-assistant-below">
        <div class="sources-block hidden" data-role="sources"></div>
        <div class="msg-micro-footer hidden" data-role="footer"></div>
      </div>
    `;
    el.chatStream.appendChild(row);
    scrollToBottom(true);

    const refs = {
      row,
      rewritten: row.querySelector('[data-role="rewritten"]'),
      bubble: row.querySelector('[data-role="bubble"]'),
      content: row.querySelector('[data-role="content"]'),
      sources: row.querySelector('[data-role="sources"]'),
      footer: row.querySelector('[data-role="footer"]'),
      sourcesList: [],
      sourcesExpanded: false,
      activeSourceIdx: null,
    };

    // Delegate inline [1] citation clicks inside assistant bubble
    refs.bubble.addEventListener("click", (evt) => {
      const badge = evt.target.closest(".cite-badge");
      if (!badge) return;
      const idx = Number(badge.dataset.citeIdx) - 1;
      if (idx >= 0 && idx < refs.sourcesList.length) {
        refs.sourcesExpanded = true;
        refs.activeSourceIdx = refs.activeSourceIdx === idx ? null : idx;
        renderMessageSources(refs);
      }
    });

    return refs;
  }

  function renderMessageSources(refs) {
    const sources = refs.sourcesList;
    if (!Array.isArray(sources) || sources.length === 0) {
      refs.sources.classList.add("hidden");
      return;
    }

    refs.sources.classList.remove("hidden");

    const toggleIcon = refs.sourcesExpanded ? "▾" : "▸";
    const pillsHtml = refs.sourcesExpanded
      ? `<div class="sources-pills-wrap">
          ${sources
            .map((src, idx) => {
              const isSelected = refs.activeSourceIdx === idx;
              const pageStr = formatPages(src.page_numbers);
              const scoreStr =
                typeof src.score === "number" && Number.isFinite(src.score)
                  ? src.score.toFixed(2)
                  : "";
              const label = src.filename || "Document";
              const section = src.section_path ? ` · ${src.section_path}` : "";
              return `
                <button type="button" class="source-pill-btn${isSelected ? " active" : ""}" data-src-idx="${idx}" title="${escapeHtml(label + section)}">
                  <span class="source-idx">[${idx + 1}]</span>
                  <span class="source-name">${escapeHtml(label)}</span>
                  ${pageStr ? `<span class="source-pages">${escapeHtml(pageStr)}</span>` : ""}
                  ${scoreStr ? `<span class="source-score">${escapeHtml(scoreStr)}</span>` : ""}
                </button>
              `;
            })
            .join("")}
        </div>`
      : "";

    let detailHtml = "";
    if (refs.sourcesExpanded && refs.activeSourceIdx !== null && sources[refs.activeSourceIdx]) {
      const s = sources[refs.activeSourceIdx];
      const pageStr = formatPages(s.page_numbers);
      const scoreStr = typeof s.score === "number" ? `score ${s.score.toFixed(3)}` : "";
      detailHtml = `
        <div class="source-detail-drawer">
          <div class="source-detail-head">
            <span class="source-idx">[${refs.activeSourceIdx + 1}]</span>
            <span class="source-detail-section">${escapeHtml(s.filename || "Document")}${s.section_path ? ` — ${escapeHtml(s.section_path)}` : ""}</span>
            ${s.element_type ? `<span class="source-type-tag">${escapeHtml(s.element_type)}</span>` : ""}
            ${pageStr ? `<span class="source-pages">${escapeHtml(pageStr)}</span>` : ""}
            ${scoreStr ? `<span class="source-score">${escapeHtml(scoreStr)}</span>` : ""}
          </div>
          <p class="source-detail-snippet">${escapeHtml(s.text || "No snippet text available.")}</p>
        </div>
      `;
    }

    refs.sources.innerHTML = `
      <button type="button" class="sources-toggle-btn" data-action="toggle-sources" aria-expanded="${refs.sourcesExpanded}">
        <span>${toggleIcon}</span>
        <span>Cited Sources (${sources.length})</span>
      </button>
      ${pillsHtml}
      ${detailHtml}
    `;

    const toggleBtn = refs.sources.querySelector('[data-action="toggle-sources"]');
    if (toggleBtn) {
      toggleBtn.addEventListener("click", () => {
        refs.sourcesExpanded = !refs.sourcesExpanded;
        renderMessageSources(refs);
      });
    }

    refs.sources.querySelectorAll(".source-pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.srcIdx);
        refs.activeSourceIdx = refs.activeSourceIdx === idx ? null : idx;
        renderMessageSources(refs);
      });
    });
  }

  function renderMessageFooter(refs, { usage, retrievalMs, generationMs, model, searchMode, rerank }) {
    const statParts = [];
    const tooltipParts = [];

    const modeKey = String(searchMode || "").trim().toLowerCase();
    const modeLabel = formatSearchModeLabel(modeKey, rerank);
    if (modeLabel) {
      tooltipParts.push(`Mode: ${modeLabel}`);
    }

    if (usage && typeof usage === "object") {
      const p = Number(usage.prompt_tokens || 0);
      const c = Number(usage.completion_tokens || 0);
      const t = Number(usage.total_tokens || p + c);
      if (t > 0) {
        statParts.push(`${formatNumber(t)} tok`);
        tooltipParts.push(`${formatNumber(p)} prompt / ${formatNumber(c)} completion`);
      }
    }

    const hasRet = retrievalMs !== undefined && retrievalMs !== null && Number.isFinite(Number(retrievalMs));
    const hasGen = generationMs !== undefined && generationMs !== null && Number.isFinite(Number(generationMs));
    if (hasRet || hasGen) {
      const totalMs = (hasRet ? Number(retrievalMs) : 0) + (hasGen ? Number(generationMs) : 0);
      statParts.push(formatShortDuration(totalMs));
      if (hasRet) tooltipParts.push(`retrieve ${formatMs(retrievalMs)}`);
      if (hasGen) tooltipParts.push(`generate ${formatMs(generationMs)}`);
    }

    if (model) {
      tooltipParts.push(shortModelName(model));
    }

    if (modeLabel || statParts.length) {
      const htmlParts = [];
      if (modeLabel) {
        const modeClass = ["hybrid", "dense", "sparse"].includes(modeKey) ? ` mode-${modeKey}` : "";
        htmlParts.push(`<span class="footer-mode-badge${modeClass}">${escapeHtml(modeLabel)}</span>`);
      }
      if (modeLabel && statParts.length) {
        htmlParts.push(`<span class="footer-sep" aria-hidden="true">·</span>`);
      }
      if (statParts.length) {
        htmlParts.push(`<span class="footer-stats">${escapeHtml(statParts.join(" · "))}</span>`);
      }
      refs.footer.innerHTML = htmlParts.join("");
      if (tooltipParts.length) {
        refs.footer.title = tooltipParts.join(" · ");
      }
      refs.footer.classList.remove("hidden");
    }
  }

  function setStreamingState(streaming) {
    state.isStreaming = streaming;
    if (streaming) {
      el.sendBtn.classList.add("is-streaming");
      el.sendBtn.title = "Stop generating";
      el.sendBtn.setAttribute("aria-label", "Stop generating");
      el.sendIcon.classList.add("hidden");
      el.stopIcon.classList.remove("hidden");
    } else {
      el.sendBtn.classList.remove("is-streaming");
      el.sendBtn.title = "Send message (Enter)";
      el.sendBtn.setAttribute("aria-label", "Send message");
      el.sendIcon.classList.remove("hidden");
      el.stopIcon.classList.add("hidden");
      state.abortController = null;
    }
  }

  async function sendMessage(rawPrompt) {
    const question = String(rawPrompt ?? el.chatInput.value).trim();
    if (!question || state.isStreaming) return;

    el.chatInput.value = "";
    autoResizeTextarea();

    appendUserBubble(question);
    state.messages.push({ role: "user", content: question });

    const assistantUI = createAssistantMessageUI();
    const controller = new AbortController();
    state.abortController = controller;
    setStreamingState(true);

    let accumulatedText = "";
    let metaInfo = {
      retrievalMs: null,
      searchMode: state.searchMode,
      rerank: state.rerank,
    };
    let finalReceived = false;

    const payload = {
      messages: state.messages.map((m) => ({ role: m.role, content: m.content })),
      filename: state.selectedFilename,
      search_mode: state.searchMode,
      rerank: state.rerank,
      top_k: state.topK,
      user: "local",
    };

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (!response.ok) {
        const errText = await response.text();
        throw new Error(errText || `Server error (${response.status})`);
      }

      if (!response.body) {
        throw new Error("Streaming response body is unavailable.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      const handleSSEBlock = (rawBlock) => {
        const lines = rawBlock.split("\n");
        let eventType = "message";
        const dataLines = [];

        for (const line of lines) {
          if (!line || line.startsWith(":")) continue;
          if (line.startsWith("event:")) {
            eventType = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trimStart());
          }
        }

        if (!dataLines.length) return;
        const dataStr = dataLines.join("\n");
        let parsed;
        try {
          parsed = JSON.parse(dataStr);
        } catch {
          return;
        }

        if (eventType === "meta") {
          metaInfo.retrievalMs = parsed.retrieval_ms ?? null;
          if (parsed.search_mode) {
            metaInfo.searchMode = String(parsed.search_mode);
          }
          if (typeof parsed.rerank === "boolean") {
            metaInfo.rerank = parsed.rerank;
          }

          if (metaInfo.retrievalMs !== null && Number.isFinite(Number(metaInfo.retrievalMs))) {
            state.session.lastRetrieveMs = Number(metaInfo.retrievalMs);
            renderSessionStats();
          }

          if (parsed.rewritten_query && parsed.rewritten_query.trim() && parsed.rewritten_query.trim() !== question) {
            assistantUI.rewritten.innerHTML = `<span>↻</span><strong>Rewritten query:</strong><span>${escapeHtml(parsed.rewritten_query)}</span>`;
            assistantUI.rewritten.classList.remove("hidden");
          }

          if (Array.isArray(parsed.sources) && parsed.sources.length > 0) {
            assistantUI.sourcesList = parsed.sources;
            renderMessageSources(assistantUI);
          }

          if (!accumulatedText) {
            assistantUI.content.innerHTML = `
              <span class="streaming-placeholder">
                <span class="typing-dots"><span></span><span></span><span></span></span>
                <span>Synthesizing answer…</span>
              </span>
            `;
          }
          scrollToBottom();
        } else if (eventType === "token") {
          const delta = typeof parsed.delta === "string" ? parsed.delta : "";
          if (delta) {
            accumulatedText += delta;
            assistantUI.content.innerHTML =
              renderMarkdown(accumulatedText) + `<span class="stream-cursor" aria-hidden="true"></span>`;
            scrollToBottom();
          }
        } else if (eventType === "done") {
          finalReceived = true;
          const finalAnswer = typeof parsed.answer === "string" && parsed.answer ? parsed.answer : accumulatedText;
          accumulatedText = finalAnswer;
          assistantUI.content.innerHTML = renderMarkdown(finalAnswer || "_No response generated._");

          const usage = parsed.usage || {};
          const promptTok = Number(usage.prompt_tokens || 0);
          const compTok = Number(usage.completion_tokens || 0);
          const totalTok = Number(usage.total_tokens || promptTok + compTok);
          const rawRetMs = parsed.retrieval_ms ?? metaInfo.retrievalMs;
          const rawGenMs = parsed.generation_ms ?? null;
          const retMs = rawRetMs !== null && Number.isFinite(Number(rawRetMs)) ? Number(rawRetMs) : null;
          const genMs = rawGenMs !== null && Number.isFinite(Number(rawGenMs)) ? Number(rawGenMs) : null;

          state.session.queries += 1;
          state.session.promptTokens += promptTok;
          state.session.completionTokens += compTok;
          state.session.totalTokens += totalTok;
          if (retMs !== null) {
            state.session.totalRetrieveMs += retMs;
            state.session.lastRetrieveMs = retMs;
          }
          if (genMs !== null) {
            state.session.totalGenerateMs += genMs;
            state.session.lastGenerateMs = genMs;
          }
          renderSessionStats();

          renderMessageFooter(assistantUI, {
            usage,
            retrievalMs: retMs,
            generationMs: genMs,
            model: parsed.model,
            searchMode: metaInfo.searchMode,
            rerank: metaInfo.rerank,
          });

          if (finalAnswer) {
            state.messages.push({ role: "assistant", content: finalAnswer });
          }

          scrollToBottom(true);
          fetchStats();
        } else if (eventType === "error") {
          finalReceived = true;
          assistantUI.bubble.classList.add("is-error");
          const msg = parsed.message || "An error occurred while generating the answer.";
          assistantUI.content.innerHTML = `<p><strong>Error:</strong> ${escapeHtml(msg)}</p>`;
          scrollToBottom(true);
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

        let boundary = buffer.indexOf("\n\n");
        while (boundary !== -1) {
          const block = buffer.slice(0, boundary).trim();
          buffer = buffer.slice(boundary + 2);
          if (block) handleSSEBlock(block);
          boundary = buffer.indexOf("\n\n");
        }
      }

      const trailing = buffer.trim();
      if (trailing) handleSSEBlock(trailing);

      if (!finalReceived) {
        if (accumulatedText) {
          assistantUI.content.innerHTML = renderMarkdown(accumulatedText);
          renderMessageFooter(assistantUI, {
            usage: null,
            retrievalMs: metaInfo.retrievalMs,
            generationMs: null,
            model: null,
            searchMode: metaInfo.searchMode,
            rerank: metaInfo.rerank,
          });
          state.messages.push({ role: "assistant", content: accumulatedText });
        } else {
          assistantUI.content.innerHTML = `<p>Stream ended without a response.</p>`;
        }
        fetchStats();
      }
    } catch (err) {
      if (err.name === "AbortError") {
        if (accumulatedText) {
          assistantUI.content.innerHTML = renderMarkdown(accumulatedText);
          state.messages.push({ role: "assistant", content: accumulatedText });
        } else {
          assistantUI.content.innerHTML = `<p><em>Generation stopped.</em></p>`;
        }
      } else {
        assistantUI.bubble.classList.add("is-error");
        assistantUI.content.innerHTML = `<p><strong>Connection error:</strong> ${escapeHtml(err.message)}</p>`;
      }
    } finally {
      setStreamingState(false);
      el.chatInput.focus();
    }
  }

  function startNewChat() {
    if (state.isStreaming && state.abortController) {
      state.abortController.abort();
    }
    state.messages = [];
    state.session = createEmptySession();
    renderSessionStats();
    Array.from(el.chatStream.children).forEach((child) => {
      if (child !== el.welcomeState) {
        child.remove();
      }
    });
    if (el.welcomeState) {
      el.welcomeState.classList.remove("hidden");
    }
    el.chatInput.value = "";
    autoResizeTextarea();
    el.chatInput.focus();
  }

  function autoResizeTextarea() {
    el.chatInput.style.height = "auto";
    el.chatInput.style.height = `${Math.min(el.chatInput.scrollHeight, 140)}px`;
  }

  /* ========================================================================
     Mobile Drawer Controls
     ======================================================================== */

  function openDrawer(side) {
    closeDrawers();
    if (side === "left") el.leftPanel.classList.add("drawer-open");
    if (side === "right") el.rightPanel.classList.add("drawer-open");
    el.drawerBackdrop.classList.add("visible");
  }

  function closeDrawers() {
    el.leftPanel.classList.remove("drawer-open");
    el.rightPanel.classList.remove("drawer-open");
    el.drawerBackdrop.classList.remove("visible");
  }

  /* ========================================================================
     Event Listeners & Boot
     ======================================================================== */

  function bindEvents() {
    // Left panel tree delegation
    el.filesTree.addEventListener("click", (evt) => {
      const toggleDoc = evt.target.closest('[data-action="toggle-doc"]');
      if (toggleDoc) {
        evt.stopPropagation();
        const fn = toggleDoc.dataset.filename;
        if (state.expandedDocs.has(fn)) {
          state.expandedDocs.delete(fn);
        } else {
          state.expandedDocs.add(fn);
        }
        renderFilesTree();
        return;
      }

      const toggleFolder = evt.target.closest('[data-action="toggle-folder"]');
      if (toggleFolder) {
        const key = toggleFolder.dataset.folder;
        state.folderExpanded[key] = state.folderExpanded[key] === false;
        renderFilesTree();
        return;
      }

      const selectAll = evt.target.closest('[data-action="select-all"]');
      if (selectAll) {
        selectScope(null);
        return;
      }

      const selectSection = evt.target.closest('[data-action="select-section"]');
      if (selectSection) {
        const fn = selectSection.dataset.filename;
        const sec = selectSection.dataset.section;
        selectScope(fn);
        if (!el.chatInput.value.trim() && sec) {
          el.chatInput.value = `Summarize "${sec}" from ${fn}`;
          autoResizeTextarea();
          el.chatInput.focus();
        }
        return;
      }

      const selectDoc = evt.target.closest('[data-action="select-doc"]');
      if (selectDoc) {
        selectScope(selectDoc.dataset.filename);
      }
    });

    el.fileFilterInput.addEventListener("input", (evt) => {
      state.fileFilter = evt.target.value;
      renderFilesTree();
    });

    el.refreshFilesBtn.addEventListener("click", fetchFiles);
    el.refreshStatsBtn.addEventListener("click", fetchStats);
    el.clearScopeBtn.addEventListener("click", () => selectScope(null));

    // Search mode segmented control
    el.searchModeControl.addEventListener("click", (evt) => {
      const btn = evt.target.closest(".seg-btn");
      if (!btn || !btn.dataset.mode) return;
      state.searchMode = btn.dataset.mode;
      el.searchModeControl.querySelectorAll(".seg-btn").forEach((b) => {
        const isActive = b === btn;
        b.classList.toggle("active", isActive);
        b.setAttribute("aria-checked", String(isActive));
      });
    });

    // Rerank toggle
    el.rerankToggle.addEventListener("click", () => {
      state.rerank = !state.rerank;
      el.rerankToggle.setAttribute("aria-checked", String(state.rerank));
    });

    // Chat form submit / stop
    el.chatForm.addEventListener("submit", (evt) => {
      evt.preventDefault();
      if (state.isStreaming && state.abortController) {
        state.abortController.abort();
        return;
      }
      sendMessage();
    });

    el.chatInput.addEventListener("input", autoResizeTextarea);
    el.chatInput.addEventListener("keydown", (evt) => {
      if (evt.key === "Enter" && !evt.shiftKey) {
        evt.preventDefault();
        if (!state.isStreaming) sendMessage();
      }
    });

    el.newChatBtn.addEventListener("click", startNewChat);
    el.runEvalBtn.addEventListener("click", (evt) => {
      evt.preventDefault();
      evt.stopPropagation();
      if (el.evalDetails) el.evalDetails.open = true;
      runEval();
    });
    el.runEvalBtn.addEventListener("keyup", (evt) => {
      if (evt.key === " " || evt.key === "Enter") {
        evt.preventDefault();
        evt.stopPropagation();
      }
    });

    // Mobile drawers
    if (el.toggleLeftBtn) el.toggleLeftBtn.addEventListener("click", () => openDrawer("left"));
    if (el.toggleRightBtn) el.toggleRightBtn.addEventListener("click", () => openDrawer("right"));
    el.drawerBackdrop.addEventListener("click", closeDrawers);
  }

  function init() {
    bindEvents();
    renderSessionStats();
    fetchFiles();
    fetchStats();
  }

  init();
})();
