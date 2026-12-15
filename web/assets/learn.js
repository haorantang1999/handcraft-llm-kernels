/* ============================================================================
 * handcraft-llm-kernels · 学习中心（/learn）
 * ----------------------------------------------------------------------------
 * 零构建 / 原生 ES2020 / 无 CDN / 无外部字体 / 无 import map。
 * 依赖（全部离线内置，加载顺序见 web/learn.html）：
 *   - /vendor/marked/marked.min.js                → window.marked.parse
 *   - /vendor/katex/katex.min.js + auto-render    → window.katex / window.renderMathInElement
 *   - /vendor/monaco/vs/loader.js                 → AMD loader；仅用于练习编辑器与代码高亮
 *   - /api/learn/**                               → FastAPI 后端（engine/server.py）
 *
 * 结构（自顶向下）：
 *   1. 常量 / 零补全 Monaco 配置     2. 状态与工具
 *   3. HTTP 客户端                   4. Markdown / KaTeX / 代码高亮
 *   5. 进度与顶栏统计                6. 题库目录 / 左侧列表
 *   7. 条目阅读区（kernel / hot100 / vlm / tutorials）
 *   8. Hot 100 练习（Monaco + 运行测试）
 *   9. 答疑中心                     10. 我的笔记
 *  11. 视图切换 / 事件绑定 / 启动    12. window.__hclkLearn 验收钩子
 * ==========================================================================*/

(function () {
  'use strict';

  /* ==========================================================================
   * 1. 常量
   * ======================================================================== */

  const APP_VERSION = '1.0.0';

  const LS_KEYS = {
    lastItem: 'hclkLearn.lastItem',
    draftPrefix: 'hclkLearn.draft.'
  };

  const DIFF_OPTIONS = [
    { value: 'Easy', label: 'Easy' },
    { value: 'Medium', label: 'Medium' },
    { value: 'Hard', label: 'Hard' }
  ];

  const TRACK_INFO = {
    T0: '工程与数据结构',
    T1: 'VLM / Transformer 架构',
    T2: '后训练与解码采样',
    T3: '量化位运算与加速',
    T4: 'Triton 融合算子'
  };

  const CATEGORY_FALLBACK = {
    kernel: { short: '手撕算子', title: '手撕算子 · 四重门禁', icon: '⌨' },
    hot100: { short: 'Hot 100', title: 'LeetCode Hot 100', icon: '🧩' },
    vlm: { short: 'VLM 面试题', title: 'VLM 多模态面试题', icon: '👁' },
    tutorials: { short: '专题讲义', title: '专题讲义', icon: '📖' },
    all: { short: '全部', title: '全部学习内容', icon: '◈' }
  };

  const QA_CATEGORY_FALLBACK = {
    all: '全部答疑',
    vlm: 'VLM 面试题',
    kernel: '手撕题防伪追问',
    hot100: 'Hot 100 题解追问',
    general: '通用答疑'
  };

  const ASK_EXAMPLES = [
    'GQA 的 KV Cache 怎么算',
    '手撕题四重门禁',
    'VLM 视觉编码器',
    '滑动窗口最大值',
    'SM-2 复习间隔',
    '静默排错模式'
  ];

  const VERDICT_META = {
    PASSED: { cls: 'passed', icon: '✔', label: 'PASSED', title: '全部用例通过' },
    WRONG_ANSWER: { cls: 'fail', icon: '✘', label: 'WRONG_ANSWER', title: '答案错误' },
    RUNTIME_ERROR: { cls: 'fail', icon: '⚠', label: 'RUNTIME_ERROR', title: '运行时报错' },
    TIMEOUT: { cls: 'warn', icon: '⏱', label: 'TIMEOUT', title: '运行超时' },
    NOT_FOUND: { cls: 'warn', icon: '❓', label: 'NOT_FOUND', title: '未找到题目' },
    ASSET_ERROR: { cls: 'warn', icon: '🧩', label: 'ASSET_ERROR', title: '题库资产异常' }
  };

  /* --------------------------------------------------------------------------
   * 零 AI 练习编辑器：与白板 web/assets/app.js 的 ZERO_AI_OPTIONS 保持一致，
   * 显式关闭全部补全 / 参数提示 / 悬停文档 / 代码透镜 / 内联建议 / 片段 / 灯泡。
   * 页面加载后可用 window.__hclkLearn.editorAudit() 读取「配置值 + 运行时生效值」。
   * ------------------------------------------------------------------------ */
  const ZERO_AI_OPTIONS = {
    value: '# 正在载入练习模板…\n',
    language: 'python',
    theme: 'vs-dark',
    automaticLayout: true,
    minimap: { enabled: false },
    fontSize: 13.5,
    fontFamily: '"Cascadia Code", "JetBrains Mono", "Fira Code", Consolas, "Courier New", monospace',
    tabSize: 4,
    insertSpaces: true,
    lineNumbers: 'on',
    scrollBeyondLastLine: false,
    renderWhitespace: 'boundary',
    padding: { top: 10, bottom: 10 },
    smoothScrolling: true,
    bracketPairColorization: { enabled: true },
    fixedOverflowWidgets: true,
    wordWrap: 'off',

    /* —— 零 AI：以下配置一个都不能少 —— */
    quickSuggestions: false,
    suggestOnTriggerCharacters: false,
    parameterHints: { enabled: false },
    wordBasedSuggestions: 'off',
    inlineSuggest: { enabled: false },
    snippetSuggestions: 'none',
    acceptSuggestionOnEnter: 'off',
    acceptSuggestionOnCommitCharacter: false,
    suggest: {
      showWords: false,
      showSnippets: false,
      preview: false,
      showMethods: false,
      showFunctions: false,
      showClasses: false,
      showVariables: false,
      showConstants: false,
      showFields: false,
      showProperties: false,
      showModules: false,
      showKeywords: false,
      showColors: false
    },
    hover: { enabled: false, delay: 0, sticky: false },
    lightbulb: { enabled: 'off' },
    codeLens: false,
    formatOnType: false,
    formatOnPaste: false,
    autoClosingBrackets: 'always',
    tabCompletion: 'off',
    occurrencesHighlight: 'off',
    inlayHints: { enabled: 'off' },
    unicodeHighlight: {
      ambiguousCharacters: false,
      invisibleCharacters: false,
      nonBasicASCII: false,
      includeComments: false,
      includeStrings: false,
      allowedLocales: { _os: true }
    }
  };

  const PRACTICE_EDITOR_OPTIONS = Object.assign({}, ZERO_AI_OPTIONS, {
    value: '',
    readOnly: false,
    theme: 'vs-dark',
    automaticLayout: true,
    fontSize: 13.5,
    lineNumbers: 'on',
    wordWrap: 'off',
    scrollBeyondLastLine: false,
    minimap: { enabled: false }
  });

  const AUDIT_OPTION_IDS = [
    'quickSuggestions',
    'suggestOnTriggerCharacters',
    'parameterHints',
    'wordBasedSuggestions',
    'inlineSuggest',
    'snippetSuggestions',
    'acceptSuggestionOnEnter',
    'acceptSuggestionOnCommitCharacter',
    'suggest',
    'hover',
    'lightbulb',
    'codeLens',
    'formatOnType',
    'formatOnPaste',
    'tabCompletion',
    'occurrencesHighlight',
    'inlayHints'
  ];

  const LANG_ALIASES = {
    py: 'python', python: 'python', python3: 'python', py3: 'python',
    cpp: 'cpp', 'c++': 'cpp', cxx: 'cpp', cc: 'cpp',
    c: 'c', h: 'c',
    js: 'javascript', javascript: 'javascript', node: 'javascript',
    ts: 'typescript', typescript: 'typescript',
    json: 'json', jsonc: 'json',
    yaml: 'yaml', yml: 'yaml',
    sh: 'shell', bash: 'shell', shell: 'shell', zsh: 'shell', console: 'shell',
    md: 'markdown', markdown: 'markdown',
    txt: 'text', text: 'text', plain: 'text', plaintext: 'text', log: 'text',
    sql: 'sql', html: 'html', xml: 'xml', css: 'css', scss: 'scss',
    java: 'java', go: 'go', golang: 'go', rust: 'rust', rs: 'rust',
    diff: 'diff', patch: 'diff', ini: 'ini', toml: 'ini', dockerfile: 'dockerfile'
  };

  const LANG_LABELS = {
    python: 'Python', cpp: 'C++', c: 'C', javascript: 'JavaScript', typescript: 'TypeScript',
    json: 'JSON', yaml: 'YAML', shell: 'Shell', markdown: 'Markdown', text: 'Text',
    sql: 'SQL', html: 'HTML', xml: 'XML', css: 'CSS', scss: 'SCSS', java: 'Java',
    go: 'Go', rust: 'Rust', diff: 'Diff', ini: 'INI', dockerfile: 'Dockerfile'
  };

  const DEFAULT_DRAFT_TEMPLATE = '# 在下方实现核心函数（评测环境已预置 ListNode / TreeNode / Node 与常用标准库）\n\ndef solve(*args, **kwargs):\n    # TODO: 在这里写下你的实现\n    pass\n';

  /* ==========================================================================
   * 2. 状态与工具
   * ======================================================================== */

  const S = {
    ready: false,
    view: 'library',              // library | qa | notes

    // catalog
    catalog: null,
    items: [],
    itemsById: {},
    categories: [],
    patterns: [],
    vlmCategories: [],
    qaCategories: [],
    totals: {},
    loadErrors: [],
    sources: [],
    progress: {},                 // id -> {learned, favorite, view_count, last_viewed_at}

    // library filters
    category: 'all',
    filters: { pattern: '', difficulty: '', vlmCategory: '', track: '' },
    progressFilter: 'all',         // all | learned | fav
    search: '',
    remoteSearch: null,           // {q, category, items, total, loading, error}
    remoteTimer: null,
    localFiltered: [],

    // current item
    currentId: null,
    currentItem: null,
    currentTab: '',
    itemCache: {},
    loadSeq: 0,
    pendingItem: '',
    pendingTab: '',
    progressBusy: false,
    itemError: null,

    // hot100 code / practice
    codeSource: 'py',
    practice: { result: null, lastError: false, lastMode: null, busyBtn: null, busyOther: null },
    running: false,

    // vlm
    vlmReveal: true,

    // qa
    qa: {
      loaded: false,
      loading: false,
      loadingPromise: null,
      seq: 0,
      error: null,
      items: [],
      byId: {},
      total: 0,
      categories: [],
      category: 'all',
      query: '',
      visible: 30,
      expanded: {},
      activeId: null,
      ask: null,                  // {query, results, tips, loading, error}
      searchTimer: null
    },

    // notes
    notes: [],
    notesLoaded: false,
    notesLoading: false,
    notesError: null,
    notesState: {
      editingId: null,
      activeId: null,
      filter: 'all',              // all | open | done
      query: '',
      busy: false,
      confirmDeleteId: null,
      confirmTimer: null
    },

    // monaco
    monaco: null,
    monacoError: null,
    editor: null,
    editorFallbackEl: null,
    editorItemId: null,
    editorError: null,
    upgradeCode: null,
    pendingCode: [],
    draftTimers: {},

    // diagnostics
    errors: []
  };

  function $(selector, root) {
    return (root || document).querySelector(selector);
  }

  function $$(selector, root) {
    return Array.prototype.slice.call((root || document).querySelectorAll(selector));
  }

  const ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

  function escapeHtml(value) {
    if (value === null || value === undefined) return '';
    return String(value).replace(/[&<>"']/g, function (ch) { return ESCAPES[ch]; });
  }

  function esc(value) { return escapeHtml(value); }

  function truncate(text, max) {
    const s = String(text === null || text === undefined ? '' : text);
    if (s.length <= max) return s;
    return s.slice(0, Math.max(0, max - 1)) + '…';
  }

  function stripMd(text) {
    return String(text === null || text === undefined ? '' : text)
      .replace(/```[\s\S]*?```/g, ' ')
      .replace(/`([^`]*)`/g, '$1')
      .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
      .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
      .replace(/<[^>]+>/g, ' ')
      .replace(/[#>*_~|]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  }

  function pad2(n) { return (n < 10 ? '0' : '') + n; }

  function parseDate(value) {
    if (!value) return null;
    const d = new Date(String(value));
    return isNaN(d.getTime()) ? null : d;
  }

  function fmtDateTime(value) {
    const d = parseDate(value);
    if (!d) return String(value || '');
    return d.getFullYear() + '-' + pad2(d.getMonth() + 1) + '-' + pad2(d.getDate()) + ' ' + pad2(d.getHours()) + ':' + pad2(d.getMinutes());
  }

  function fmtMs(value) {
    const n = Number(value);
    if (!isFinite(n)) return '—';
    if (n >= 1000) return (n / 1000).toFixed(2) + ' s';
    return (Math.round(n * 10) / 10) + ' ms';
  }

  function fmtJson(value) {
    try {
      const out = JSON.stringify(value);
      return out === undefined ? String(value) : out;
    } catch (_err) {
      return String(value);
    }
  }

  function isHttpUrl(value) {
    return /^https?:\/\//i.test(String(value || '').trim());
  }

  function safeHref(value) {
    const s = String(value || '').trim();
    if (!s) return '#';
    if (/^https?:\/\//i.test(s) || s.charAt(0) === '/' || s.charAt(0) === '#') return s;
    return '#';
  }

  function debounce(fn, wait) {
    let timer = null;
    return function () {
      const args = arguments;
      const self = this;
      if (timer) clearTimeout(timer);
      timer = setTimeout(function () { timer = null; fn.apply(self, args); }, wait);
    };
  }

  function recordError(message, source) {
    try {
      S.errors.push({ message: String(message || 'unknown'), source: String(source || ''), at: new Date().toISOString() });
      if (S.errors.length > 60) S.errors.shift();
    } catch (_err) { /* ignore */ }
  }

  function lsGet(key) {
    try { return window.localStorage.getItem(key); } catch (_err) { return null; }
  }

  function lsSet(key, value) {
    try { window.localStorage.setItem(key, value); return true; } catch (_err) { return false; }
  }

  function lsRemove(key) {
    try { window.localStorage.removeItem(key); return true; } catch (_err) { return false; }
  }

  function loadLastItem() {
    const v = lsGet(LS_KEYS.lastItem);
    return v ? String(v) : '';
  }

  function saveLastItem(id) {
    if (id) lsSet(LS_KEYS.lastItem, String(id));
  }

  function draftKey(id) { return LS_KEYS.draftPrefix + id; }

  /* --------------------------------------------------------------------------
   * Toast
   * ------------------------------------------------------------------------ */
  const TOAST_ICONS = { success: '✔', error: '✕', warn: '⚠', info: 'ℹ' };

  function toast(message, kind, timeout) {
    const wrap = $('#toastWrap');
    if (!wrap) return;
    const type = kind === 'success' || kind === 'error' || kind === 'warn' ? kind : 'info';
    const node = document.createElement('div');
    node.className = 'toast is-' + type;
    node.setAttribute('role', type === 'error' ? 'alert' : 'status');
    const ico = document.createElement('span');
    ico.className = 'toast-ico';
    ico.setAttribute('aria-hidden', 'true');
    ico.textContent = TOAST_ICONS[type] || 'ℹ';
    const text = document.createElement('span');
    text.textContent = String(message === null || message === undefined ? '' : message);
    node.appendChild(ico);
    node.appendChild(text);
    wrap.appendChild(node);
    const ttl = Number(timeout) > 0 ? Number(timeout) : (type === 'error' ? 5200 : 3200);
    window.setTimeout(function () {
      node.classList.add('is-out');
      window.setTimeout(function () { if (node.parentNode) node.parentNode.removeChild(node); }, 240);
    }, ttl);
  }

  /* --------------------------------------------------------------------------
   * 按钮 loading / 禁用
   * ------------------------------------------------------------------------ */
  function setBtnLoading(btn, loading, loadingText) {
    if (!btn) return;
    if (loading) {
      if (!btn.dataset.origHtml) btn.dataset.origHtml = btn.innerHTML;
      btn.disabled = true;
      btn.classList.add('is-loading');
      btn.innerHTML = '<span class="spinner spinner-sm" aria-hidden="true"></span> ' + esc(loadingText || '处理中…');
    } else {
      if (btn.dataset.origHtml) {
        btn.innerHTML = btn.dataset.origHtml;
        delete btn.dataset.origHtml;
      }
      btn.disabled = false;
      btn.classList.remove('is-loading');
    }
  }

  /* --------------------------------------------------------------------------
   * 剪贴板
   * ------------------------------------------------------------------------ */
  async function copyText(text) {
    const value = String(text === null || text === undefined ? '' : text);
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function' && window.isSecureContext) {
        await navigator.clipboard.writeText(value);
        return true;
      }
    } catch (_err) { /* fall through */ }
    try {
      const area = document.createElement('textarea');
      area.value = value;
      area.setAttribute('readonly', '');
      area.style.position = 'fixed';
      area.style.top = '0';
      area.style.left = '-9999px';
      area.style.opacity = '0';
      document.body.appendChild(area);
      area.focus();
      area.select();
      area.setSelectionRange(0, area.value.length);
      const ok = document.execCommand('copy');
      area.remove();
      return ok;
    } catch (_err) {
      return false;
    }
  }

  function highlightText(text, query) {
    const safe = escapeHtml(text);
    const tokens = String(query || '').trim().split(/\s+/).filter(function (t) { return t.length > 0; })
      .map(function (t) { return escapeHtml(t); })
      .sort(function (a, b) { return b.length - a.length; });
    if (!tokens.length) return safe;
    const pattern = tokens.map(function (t) { return t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }).join('|');
    try {
      return safe.replace(new RegExp('(' + pattern + ')', 'gi'), '<mark>$1</mark>');
    } catch (_err) {
      return safe;
    }
  }

  /* ==========================================================================
   * 3. HTTP 客户端
   * ======================================================================== */

  class ApiError extends Error {
    constructor(message, status) {
      super(message);
      this.name = 'ApiError';
      this.status = status || 0;
    }
  }

  async function api(path, options) {
    const opts = Object.assign({ headers: {}, method: 'GET' }, options || {});
    const headers = Object.assign({ Accept: 'application/json' }, opts.headers || {});
    if (opts.body !== undefined && opts.body !== null && typeof opts.body !== 'string') {
      headers['Content-Type'] = 'application/json';
      opts.body = JSON.stringify(opts.body);
    }
    opts.headers = headers;
    let res;
    try {
      res = await fetch(path, opts);
    } catch (err) {
      throw new ApiError('网络请求失败：' + (err && err.message ? err.message : String(err)), 0);
    }
    let text = '';
    try { text = await res.text(); } catch (_err) { text = ''; }
    let data = null;
    if (text) {
      try { data = JSON.parse(text); } catch (_err) { data = null; }
    }
    if (!res.ok) {
      let detail = '';
      if (data && typeof data === 'object') detail = data.detail || data.message || '';
      if (detail && typeof detail !== 'string') { try { detail = JSON.stringify(detail); } catch (_e) { detail = String(detail); } }
      throw new ApiError(detail || ('HTTP ' + res.status + ' ' + (res.statusText || '')), res.status);
    }
    if (data === null) throw new ApiError('服务端响应不是合法 JSON', res.status);
    return data;
  }

  /* ==========================================================================
   * 4. Markdown / KaTeX / 代码高亮
   * ======================================================================== */

  /**
   * 在 marked 解析前保护数学公式，避免 `\\`、`*`、`_`、`&` 等被 Markdown 吃掉；
   * 解析后再以转义文本还原，由 renderMathInElement 统一渲染。
   */
  function protectMath(md) {
    const store = [];
    const token = function (index) { return 'HCLKMATH' + index + 'X'; };
    let text = String(md);
    text = text.replace(/\$\$([\s\S]+?)\$\$/g, function (match) {
      store.push(match);
      return token(store.length - 1);
    });
    text = text.replace(/(^|[^\\$])\$(?!\$)([^$\n]+?)\$(?!\$)/g, function (_match, prefix, body) {
      store.push('$' + body + '$');
      return prefix + token(store.length - 1);
    });
    return { text: text, store: store };
  }

  function restoreMath(html, store) {
    if (!store || !store.length) return html;
    return html.replace(/HCLKMATH(\d+)X/g, function (match, index) {
      const raw = store[Number(index)];
      return raw === undefined || raw === null ? match : escapeHtml(raw);
    });
  }

  /** 渲染 Markdown 为 HTML 字符串（已做数学保护；代码高亮由 enhanceMarkdown 异步完成）。 */
  function renderMarkdown(md) {
    const text = md === null || md === undefined ? '' : String(md);
    if (!text.trim()) return '';
    if (!window.marked || typeof window.marked.parse !== 'function') {
      return '<pre class="plain-block">' + escapeHtml(text) + '</pre>';
    }
    let result;
    try {
      const guarded = protectMath(text);
      const parsed = window.marked.parse(guarded.text, { gfm: true, breaks: false, async: false });
      result = restoreMath(String(parsed === null || parsed === undefined ? '' : parsed), guarded.store);
    } catch (err) {
      recordError('marked.parse 失败：' + (err && err.message ? err.message : String(err)), 'markdown');
      return '<pre class="plain-block">' + escapeHtml(text) + '</pre>';
    }
    return result;
  }

  function renderMath(root) {
    if (typeof window.renderMathInElement !== 'function') return;
    try {
      window.renderMathInElement(root, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '$', right: '$', display: false }
        ],
        throwOnError: false,
        errorColor: '#ff5b6e',
        processEscapes: true,
        ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'option', 'kbd', 'samp'],
        ignoredClasses: ['no-math']
      });
    } catch (err) {
      recordError('renderMathInElement 失败：' + (err && err.message ? err.message : String(err)), 'katex');
    }
  }

  function wrapTables(root) {
    $$('table', root).forEach(function (table) {
      if (table.parentElement && table.parentElement.classList.contains('table-wrap')) return;
      const wrap = document.createElement('div');
      wrap.className = 'table-wrap';
      table.parentNode.insertBefore(wrap, table);
      wrap.appendChild(table);
    });
  }

  function normalizeLang(raw) {
    const s = String(raw || '').trim().toLowerCase();
    if (!s) return 'text';
    return LANG_ALIASES[s] || 'text';
  }

  function rawLangFromClass(className) {
    const m = /(?:language|lang)-([a-zA-Z0-9_+#.-]+)/.exec(String(className || ''));
    return m ? m[1] : '';
  }

  function langLabel(raw, canonical) {
    const c = canonical || normalizeLang(raw);
    return LANG_LABELS[c] || (raw ? String(raw).toUpperCase() : 'TEXT');
  }

  /**
   * 生成静态代码块（带语言标签 + 复制按钮 + 转义后的纯文本）；
   * 若 Monaco 已就绪，enhanceCodeBlocks 会随后做语法着色。
   */
  function codeBlockHtml(rawCode, rawLang) {
    const raw = rawCode === null || rawCode === undefined ? '' : String(rawCode);
    const canonical = normalizeLang(rawLang);
    const label = langLabel(rawLang, canonical);
    return '<div class="code-block" data-lang="' + esc(canonical) + '">'
      + '<div class="code-head"><span class="code-lang mono">' + esc(label) + '</span>'
      + '<button type="button" class="code-copy" data-action="copy-code" aria-label="复制代码">⧉ 复制</button></div>'
      + '<pre><code class="language-' + esc(canonical) + '">' + esc(raw.replace(/\r\n/g, '\n')) + '</code></pre>'
      + '</div>';
  }

  function tryColorize(codeEl, raw, lang, wrap) {
    if (!S.monaco || !S.monaco.editor || typeof S.monaco.editor.colorize !== 'function') {
      S.pendingCode.push({ codeEl: codeEl, raw: raw, lang: lang, wrap: wrap });
      return;
    }
    if (lang === 'text' || lang === 'plaintext') return;
    let promise;
    try {
      promise = S.monaco.editor.colorize(raw, lang, { tabSize: 4 });
    } catch (err) {
      return;
    }
    if (!promise || typeof promise.then !== 'function') return;
    promise.then(function (html) {
      if (typeof html !== 'string' || !html) return;
      if (!codeEl.isConnected) return;
      codeEl.innerHTML = html;
      codeEl.classList.add('monaco-colorized');
      if (wrap) wrap.classList.add('is-highlighted');
    }).catch(function (_err) { /* 高亮失败保持纯文本 */ });
  }

  function flushPendingCode() {
    const pending = S.pendingCode || [];
    S.pendingCode = [];
    pending.forEach(function (item) {
      if (item && item.codeEl && item.codeEl.isConnected) {
        tryColorize(item.codeEl, item.raw, item.lang, item.wrap);
      }
    });
  }

  function enhanceCodeBlocks(root) {
    if (!root) return;
    // 1) 预构建的 .code-block（参考实现 / 代码 tab / 测试等）
    $$('.code-block[data-lang]', root).forEach(function (wrap) {
      if (wrap.dataset.enhanced === '1') return;
      wrap.dataset.enhanced = '1';
      const pre = wrap.querySelector('pre');
      const codeEl = pre ? pre.querySelector('code') : null;
      if (!codeEl) return;
      const raw = codeEl.textContent || '';
      const lang = wrap.dataset.lang || 'text';
      if (raw && lang && lang !== 'text') tryColorize(codeEl, raw, lang, wrap);
    });
    // 2) marked 生成的裸 <pre><code>
    $$('pre', root).forEach(function (pre) {
      if (pre.closest('.code-block')) return;
      if (pre.classList.contains('plain-block') || pre.classList.contains('sig')) return;
      if (pre.dataset.enhanced === '1') return;
      const codeEl = pre.querySelector('code');
      if (!codeEl) {
        // 没有 <code> 的裸 <pre>：跳过，保持原文（例如自定义 HTML）
        return;
      }
      pre.dataset.enhanced = '1';
      const raw = codeEl.textContent || '';
      const cls = codeEl.className || '';
      const rawLang = rawLangFromClass(cls);
      const canonical = normalizeLang(rawLang);
      const wrap = document.createElement('div');
      wrap.className = 'code-block';
      wrap.dataset.lang = canonical;
      wrap.dataset.enhanced = '1';
      const head = document.createElement('div');
      head.className = 'code-head';
      const label = document.createElement('span');
      label.className = 'code-lang mono';
      label.textContent = langLabel(rawLang, canonical);
      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'code-copy';
      copyBtn.dataset.action = 'copy-code';
      copyBtn.setAttribute('aria-label', '复制代码');
      copyBtn.textContent = '⧉ 复制';
      head.appendChild(label);
      head.appendChild(copyBtn);
      pre.parentNode.insertBefore(wrap, pre);
      wrap.appendChild(head);
      wrap.appendChild(pre);
      if (raw && canonical !== 'text') tryColorize(codeEl, raw, canonical, wrap);
    });
  }

  /** 对已插入 DOM 的 Markdown 容器做：KaTeX 公式、表格包裹、代码着色。 */
  function enhanceMarkdown(root) {
    if (!root) return;
    renderMath(root);
    wrapTables(root);
    enhanceCodeBlocks(root);
  }

  /** 对任意新插入的内容容器做统一增强。 */
  function enhanceAll(container) {
    if (!container) return;
    $$('[data-md-root]', container).forEach(function (node) {
      if (node.dataset.enhancedRoot === '1') return;
      node.dataset.enhancedRoot = '1';
      enhanceMarkdown(node);
    });
    enhanceCodeBlocks(container);
  }

  /* ==========================================================================
   * 5. 进度与顶栏统计
   * ======================================================================== */

  function defaultProgress() {
    return { learned: false, favorite: false, view_count: 0, last_viewed_at: null };
  }

  function progressOf(id) {
    return S.progress[id] || defaultProgress();
  }

  function updateProgressLocal(id, patch) {
    const merged = Object.assign({}, defaultProgress(), S.progress[id] || {}, patch || {});
    S.progress[id] = merged;
    const item = S.itemsById[id];
    if (item) item.progress = merged;
    const cached = S.itemCache[id];
    if (cached) cached.progress = merged;
    return merged;
  }

  function renderTopStats() {
    const host = $('#topStats');
    if (!host) return;
    const learned = S.items.filter(function (item) { return !!progressOf(item.id).learned; }).length;
    const fav = S.items.filter(function (item) { return !!progressOf(item.id).favorite; }).length;
    const totals = S.totals || {};
    const qaTotal = Number(totals.qa || 0);
    host.innerHTML = ''
      + '<span class="top-stat stat-learned" title="已标记已学习的条目数"><span>已学习</span> <b>' + learned + '</b></span>'
      + '<span class="top-stat stat-fav" title="已收藏的条目数"><span>收藏</span> <b>' + fav + '</b></span>'
      + '<span class="top-stat stat-lib" title="题库条目总数"><span>题库</span> <b>' + S.items.length + '</b></span>'
      + '<span class="top-stat stat-qa" title="答疑总数"><span>答疑</span> <b>' + qaTotal + '</b></span>';
  }

  function marksHtml(progress) {
    let html = '';
    if (progress && progress.learned) html += '<i class="mark mark-learned" title="已学习" aria-label="已学习">✓</i>';
    if (progress && progress.favorite) html += '<i class="mark mark-fav" title="已收藏" aria-label="已收藏">★</i>';
    if (!progress || (!progress.learned && !progress.favorite)) html += '<i class="mark mark-unread" title="未读" aria-label="未读"></i>';
    return html;
  }

  function refreshItemMarks(id) {
    const p = progressOf(id);
    $$('.item-row[data-item-id="' + id + '"] .marks').forEach(function (node) {
      node.innerHTML = marksHtml(p);
    });
  }

  function updateHeaderProgress(detail) {
    if (!detail) return;
    const p = progressOf(detail.id);
    const favBtn = $('#btnFav');
    const learnedBtn = $('#btnLearned');
    if (favBtn) {
      favBtn.innerHTML = p.favorite ? '★ 已收藏' : '☆ 收藏';
      favBtn.setAttribute('aria-pressed', p.favorite ? 'true' : 'false');
    }
    if (learnedBtn) {
      learnedBtn.innerHTML = p.learned ? '✓ 已学习' : '○ 标记已学习';
      learnedBtn.setAttribute('aria-pressed', p.learned ? 'true' : 'false');
    }
    const l = $('#progLearned');
    const f = $('#progFav');
    const v = $('#progViews');
    const t = $('#progTime');
    if (l) {
      l.className = 'prog-chip' + (p.learned ? ' is-on-learned' : '');
      l.textContent = p.learned ? '✓ 已学习' : '✓ 未学习';
    }
    if (f) {
      f.className = 'prog-chip' + (p.favorite ? ' is-on-fav' : '');
      f.textContent = p.favorite ? '★ 已收藏' : '★ 未收藏';
    }
    if (v) v.textContent = '👁 浏览 ' + Number(p.view_count || 0) + ' 次';
    if (t) t.textContent = p.last_viewed_at ? ('🕘 最近浏览 ' + fmtDateTime(p.last_viewed_at)) : '🕘 尚未浏览';
  }

  async function toggleProgress(kind) {
    const detail = S.currentItem;
    if (!detail) return null;
    if (S.progressBusy) return null;
    const id = detail.id;
    const cur = progressOf(id);
    const next = kind === 'learned' ? !cur.learned : !cur.favorite;
    S.progressBusy = true;
    const btn = kind === 'learned' ? $('#btnLearned') : $('#btnFav');
    setBtnLoading(btn, true, '保存中…');
    const payload = { item_id: id };
    payload[kind === 'learned' ? 'learned' : 'favorite'] = next;
    try {
      const res = await api('/api/learn/progress', { method: 'POST', body: payload });
      updateProgressLocal(id, res.progress || {});
      refreshItemMarks(id);
      renderTopStats();
      toast(kind === 'learned' ? (next ? '已标记为已学习 ✓' : '已取消已学习标记') : (next ? '已收藏 ★' : '已取消收藏'), 'success');
      return progressOf(id);
    } catch (err) {
      toast('更新进度失败：' + (err && err.message ? err.message : String(err)), 'error');
      return null;
    } finally {
      S.progressBusy = false;
      setBtnLoading(btn, false);
      updateHeaderProgress(detail);
      refreshItemMarks(id);
      renderMarkFilter();
      if (S.progressFilter !== 'all') renderItemList();
      renderTopStats();
    }
  }

  function currentLearnUrl() {
    return location.origin + buildUrl(S.view, S.currentId, S.currentTab);
  }

  async function copyCurrentLink(btn) {
    const url = currentLearnUrl();
    const ok = await copyText(url);
    if (ok) {
      toast('链接已复制：' + url, 'success');
      if (btn) {
        const orig = btn.innerHTML;
        btn.innerHTML = '✓ 已复制';
        btn.classList.add('is-active');
        window.setTimeout(function () { btn.innerHTML = orig; btn.classList.remove('is-active'); }, 1500);
      }
    } else {
      toast('复制失败，请手动复制地址栏链接：' + url, 'warn');
    }
  }

  async function copyCodeBlock(btn) {
    const wrap = btn.closest('.code-block');
    const code = wrap ? wrap.querySelector('code') : null;
    const text = code ? (code.textContent || '') : '';
    if (!text) { toast('没有可复制的代码', 'warn'); return; }
    const ok = await copyText(text);
    if (ok) {
      const orig = btn.textContent;
      btn.textContent = '✓ 已复制';
      btn.classList.add('is-copied');
      window.setTimeout(function () { btn.textContent = orig; btn.classList.remove('is-copied'); }, 1500);
      toast('已复制代码（' + text.split('\n').length + ' 行）', 'success', 1800);
    } else {
      toast('复制失败，请手动选择代码复制', 'warn');
    }
  }

  /* ==========================================================================
   * 6. 题库目录 / 左侧列表
   * ======================================================================== */

  function categoryMeta(key) {
    const found = S.categories.find(function (c) { return c.key === key; });
    if (found) return found;
    return CATEGORY_FALLBACK[key] || { key: key, short: key, title: key, icon: '◈', count: 0 };
  }

  function categoryShort(key) {
    return categoryMeta(key).short || categoryMeta(key).title || key;
  }

  function categoryIcon(key) {
    return categoryMeta(key).icon || '◈';
  }

  function defaultFirstItemId() {
    const kernels = S.items.filter(function (i) { return i.category === 'kernel'; });
    const first = kernels[0] || S.items[0];
    return first ? first.id : '';
  }

  function defaultTabFor(category) {
    if (category === 'kernel') return 'lecture';
    if (category === 'hot100') return 'statement';
    return '';
  }

  function normalizeContentTab(category, raw) {
    const t = String(raw || '').trim().toLowerCase();
    if (!t) return '';
    if (category === 'kernel') {
      if (t === 'lecture' || t === 'reference' || t === 'bugs' || t === 'defense') return t;
      if (t === 'bug' || t === 'buggies' || t === 'bughunt' || t === 'silent-bugs') return 'bugs';
      if (t === 'defense-qa' || t === 'defense_qa') return 'defense';
      if (t === 'ref' || t === 'solution' || t === 'code') return 'reference';
      return '';
    }
    if (category === 'hot100') {
      if (t === 'statement' || t === 'explanation' || t === 'code' || t === 'practice' || t === 'tests') return t;
      if (t === 'question' || t === 'problem' || t === 'desc' || t === 'description') return 'statement';
      if (t === 'explain' || t === 'solution' || t === 'analysis' || t === '题解') return 'explanation';
      if (t === 'reference' || t === 'solution-code' || t === 'source') return 'code';
      if (t === 'test' || t === 'cases') return 'tests';
      return '';
    }
    return '';
  }

  function contentTabsFor(detail) {
    if (!detail) return [];
    if (detail.category === 'kernel') {
      return [
        { key: 'lecture', icon: '📖', label: '教学讲义' },
        { key: 'reference', icon: '🧪', label: '参考实现' },
        { key: 'bugs', icon: '🐞', label: '静默 Bug 复盘', count: Array.isArray(detail.buggies) ? detail.buggies.length : 0 },
        { key: 'defense', icon: '🛡', label: '防伪追问', count: Array.isArray(detail.defense_qa) ? detail.defense_qa.length : 0 }
      ];
    }
    if (detail.category === 'hot100') {
      return [
        { key: 'statement', icon: '📋', label: '题目' },
        { key: 'explanation', icon: '💡', label: '题解精讲' },
        { key: 'code', icon: '🧪', label: '参考代码' },
        { key: 'practice', icon: '⌨', label: '练习' },
        { key: 'tests', icon: '✅', label: '测试用例' }
      ];
    }
    return [];
  }

  function buildUrl(view, item, tab) {
    const params = new URLSearchParams();
    if (view === 'qa') params.set('view', 'qa');
    else if (view === 'notes') params.set('view', 'notes');
    else if (item) {
      params.set('item', item);
      const summary = S.itemsById[item];
      const category = summary ? summary.category : '';
      const def = defaultTabFor(category);
      if (tab && tab !== def) params.set('tab', tab);
    }
    const qs = params.toString();
    return '/learn' + (qs ? '?' + qs : '');
  }

  function syncUrl() {
    const url = buildUrl(S.view, S.currentId, S.currentTab);
    try {
      history.replaceState({ view: S.view, item: S.view === 'library' ? S.currentId : null, tab: S.currentTab || null }, '', url);
    } catch (_err) { /* file:// 等环境下忽略 */ }
    return url;
  }

  function parseUrlState() {
    const params = new URLSearchParams(location.search || '');
    const viewRaw = String(params.get('view') || '').trim().toLowerCase();
    let view = 'library';
    if (viewRaw === 'qa' || viewRaw === 'questions' || viewRaw === 'help') view = 'qa';
    else if (viewRaw === 'notes' || viewRaw === 'note' || viewRaw === 'mine') view = 'notes';
    return {
      view: view,
      item: String(params.get('item') || '').trim(),
      tab: String(params.get('tab') || '').trim()
    };
  }

  /* --------------------------------------------------------------------------
   * 搜索 / 过滤
   * ------------------------------------------------------------------------ */
  function itemHaystack(item) {
    const tags = Array.isArray(item.tags) ? item.tags.join(' ') : '';
    return [item.id, item.title, item.subtitle, tags, item.summary, item.pattern, item.vlm_category, item.tutorial_category, item.track, item.number]
      .filter(function (v) { return v !== null && v !== undefined && v !== ''; })
      .join(' ')
      .toLowerCase();
  }

  function filterStatsOf(item) {
    try {
      if (item.category === 'hot100') return { pattern: item.pattern || '', difficulty: item.difficulty || '' };
      if (item.category === 'vlm') return { vlmCategory: item.vlm_category || '', difficulty: item.difficulty || '' };
      if (item.category === 'kernel') return { track: item.track || '', difficulty: item.difficulty || '' };
    } catch (_err) { /* ignore */ }
    return {};
  }

  function filteredItems() {
    let list = S.items;
    if (S.category !== 'all') list = list.filter(function (i) { return i.category === S.category; });
    const f = S.filters || {};
    if (S.category === 'hot100') {
      if (f.pattern) list = list.filter(function (i) { return i.pattern === f.pattern; });
      if (f.difficulty) list = list.filter(function (i) { return i.difficulty === f.difficulty; });
    } else if (S.category === 'vlm') {
      if (f.vlmCategory) list = list.filter(function (i) { return i.vlm_category === f.vlmCategory; });
      if (f.difficulty) list = list.filter(function (i) { return i.difficulty === f.difficulty; });
    } else if (S.category === 'kernel') {
      if (f.track) list = list.filter(function (i) { return i.track === f.track; });
      if (f.difficulty) list = list.filter(function (i) { return i.difficulty === f.difficulty; });
    }
    if (S.progressFilter === 'learned') list = list.filter(function (i) { return !!progressOf(i.id).learned; });
    else if (S.progressFilter === 'fav') list = list.filter(function (i) { return !!progressOf(i.id).favorite; });
    const q = S.search.trim().toLowerCase();
    if (q) {
      const tokens = q.split(/\s+/).filter(Boolean);
      list = list.filter(function (item) {
        const hay = itemHaystack(item);
        return tokens.every(function (tok) { return hay.indexOf(tok) >= 0; });
      });
    }
    return list;
  }

  function scheduleRemoteSearch(q, category) {
    if (S.remoteTimer) clearTimeout(S.remoteTimer);
    S.remoteSearch = { q: q, category: category, items: null, total: 0, loading: true, error: null };
    S.remoteTimer = setTimeout(async function () {
      try {
        const params = new URLSearchParams();
        params.set('q', q);
        params.set('category', category || 'all');
        params.set('limit', '100');
        const data = await api('/api/learn/search?' + params.toString());
        if (S.search.trim() !== q || S.category !== category) return;
        S.remoteSearch = {
          q: q,
          category: category,
          items: Array.isArray(data.items) ? data.items : [],
          total: Number(data.total || 0),
          loading: false,
          error: null
        };
      } catch (err) {
        if (S.search.trim() !== q || S.category !== category) return;
        S.remoteSearch = { q: q, category: category, items: [], total: 0, loading: false, error: err && err.message ? err.message : String(err) };
      }
      if (S.view === 'library') renderItemList();
    }, 180);
  }

  function diffClass(difficulty) {
    const s = String(difficulty || '').toLowerCase();
    if (s === 'easy') return 'diff-easy';
    if (s === 'medium') return 'diff-medium';
    if (s === 'hard') return 'diff-hard';
    return 'diff-other';
  }

  function diffHtml(difficulty) {
    if (!difficulty) return '';
    return '<span class="diff ' + diffClass(difficulty) + '">' + esc(String(difficulty)) + '</span>';
  }

  function itemRowHtml(item) {
    const p = progressOf(item.id);
    let prefix = item.id || '';
    let title = item.title || item.id || '';
    let sub = '';
    if (item.category === 'hot100') {
      title = item.subtitle || ((item.number !== null && item.number !== undefined ? item.number + '. ' : '') + (item.title || ''));
      const bits = [];
      if (item.pattern) bits.push(item.pattern);
      if (Array.isArray(item.topics)) bits.push(item.topics.slice(0, 3).join(' / '));
      sub = bits.join(' · ');
    } else if (item.category === 'kernel') {
      const bits = [];
      if (item.track) bits.push(item.track);
      if (item.time_limit_min) bits.push('限时 ' + item.time_limit_min + ' 分钟');
      if (Array.isArray(item.tags)) {
        const tags = item.tags.filter(function (t) { return t && t !== item.difficulty && t !== item.track; }).slice(0, 2);
        if (tags.length) bits.push(tags.join(' · '));
      }
      sub = bits.join(' · ');
    } else if (item.category === 'vlm') {
      const bits = [];
      if (item.vlm_category) bits.push(item.vlm_category);
      if (item.section) bits.push(item.section);
      sub = bits.join(' · ');
    } else if (item.category === 'tutorials') {
      const bits = [];
      if (item.tutorial_category) bits.push(item.tutorial_category);
      if (item.reading_min) bits.push('约 ' + item.reading_min + ' 分钟');
      sub = bits.join(' · ');
    }
    const active = item.id === S.currentId;
    return '<button type="button" class="item-row' + (active ? ' is-active' : '') + '" data-action="select-item" data-item-id="' + esc(item.id) + '"' + (active ? ' aria-current="true"' : '') + ' title="' + esc(title) + '">'
      + '<span class="item-id">' + esc(prefix) + '</span>'
      + '<span class="item-main"><span class="item-title">' + esc(title) + '</span>' + (sub ? '<span class="item-sub">' + esc(sub) + '</span>' : '') + '</span>'
      + '<span class="item-right">' + diffHtml(item.difficulty) + '<span class="marks">' + marksHtml(p) + '</span></span>'
      + '</button>';
  }

  function selectionSummary() {
    const q = S.search.trim();
    const bits = [];
    bits.push('共 <b>' + (S.localFiltered.length || 0) + '</b> 条');
    if (S.category !== 'all') bits.push(esc(categoryShort(S.category)));
    if (q) bits.push('搜索「' + esc(truncate(q, 18)) + '」');
    return bits.join(' · ');
  }

  function renderItemList() {
    const listEl = $('#itemList');
    const headEl = $('#libListHead');
    if (!listEl || !headEl) return;

    if (!S.items.length) {
      headEl.innerHTML = '题库为空';
      listEl.innerHTML = ''
        + '<div class="empty-state"><div class="empty-icon" aria-hidden="true">📚</div>'
        + '<div class="empty-title">题库正在生成中</div>'
        + '<div class="empty-desc">后端尚未扫描到学习条目。数据就绪后点击刷新即可，无需重启页面。</div>'
        + '<button type="button" class="btn btn-ghost btn-sm" data-action="reload-library">↻ 刷新题库</button></div>';
      S.localFiltered = [];
      return;
    }

    const q = S.search.trim();
    const local = filteredItems();
    S.localFiltered = local;
    let items = local;
    let showingRemote = false;
    let remotePending = false;
    const remote = S.remoteSearch;
    const remoteMatch = remote && remote.q === q && remote.category === S.category;

    if (q && local.length === 0) {
      if (remoteMatch && remote.loading) {
        remotePending = true;
        items = [];
      } else if (remoteMatch && !remote.error) {
        items = remote.items || [];
        showingRemote = true;
      } else if (remoteMatch && remote.error) {
        items = [];
      } else {
        scheduleRemoteSearch(q, S.category);
        remotePending = true;
        items = [];
      }
    }

    let head = '共 <b>' + items.length + '</b> 条';
    if (showingRemote) head += ' · <span class="head-warn">后端搜索</span>';
    if (S.category !== 'all') head += ' · ' + esc(categoryShort(S.category));
    if (S.progressFilter === 'learned') head += ' · ✓ 已学习';
    else if (S.progressFilter === 'fav') head += ' · ★ 收藏';
    if (q) head += ' · 搜索「' + esc(truncate(q, 16)) + '」';
    if (remotePending) head += ' · <span class="head-warn">检索中…</span>';
    if (remoteMatch && remote.error) head += ' · <span class="head-warn">后端搜索失败</span>';
    headEl.innerHTML = head;

    if (!items.length) {
      if (remotePending) {
        listEl.innerHTML = '<div class="loading-state"><span class="spinner" aria-hidden="true"></span><span>正在调用后端搜索…</span></div>';
      } else if (remoteMatch && remote.error) {
        listEl.innerHTML = ''
          + '<div class="empty-state"><div class="empty-icon" aria-hidden="true">⚠</div>'
          + '<div class="empty-title">搜索请求失败</div>'
          + '<div class="empty-desc">' + esc(remote.error) + '</div>'
          + '<button type="button" class="btn btn-ghost btn-sm" data-action="clear-search">清空搜索与筛选</button></div>';
      } else {
        const pfActive = S.progressFilter !== 'all';
        listEl.innerHTML = ''
          + '<div class="empty-state"><div class="empty-icon" aria-hidden="true">🔎</div>'
          + '<div class="empty-title">' + (pfActive ? '该进度筛选下暂无条目' : '没有匹配的条目') + '</div>'
          + '<div class="empty-desc">' + (pfActive ? '在右侧条目头部点击「✓ 标记已学习」或「☆ 收藏」后，条目会出现在这里；也可以切回「全部」继续浏览。' : '当前分类与筛选条件下没有结果。可以更换关键词，或清空二级筛选后重试。') + '</div>'
          + '<button type="button" class="btn btn-ghost btn-sm" data-action="clear-search">清空搜索与筛选</button></div>';
      }
      return;
    }

    listEl.innerHTML = items.map(itemRowHtml).join('');
  }

  function renderCatGrid() {
    const host = $('#catGrid');
    if (!host) return;
    const cats = S.categories && S.categories.length ? S.categories : [
      { key: 'all', title: '全部学习内容', short: '全部', icon: '◈', count: S.items.length },
      { key: 'kernel', title: '手撕算子', short: '手撕算子', icon: '⌨', count: 0 },
      { key: 'hot100', title: 'LeetCode Hot 100', short: 'Hot 100', icon: '🧩', count: 0 },
      { key: 'vlm', title: 'VLM 多模态面试题', short: 'VLM 面试题', icon: '👁', count: 0 },
      { key: 'tutorials', title: '专题讲义', short: '专题讲义', icon: '📖', count: 0 }
    ];
    host.innerHTML = cats.map(function (c) {
      const on = S.category === c.key;
      return '<button type="button" class="cat-btn' + (on ? ' is-active' : '') + '" data-action="set-category" data-cat="' + esc(c.key) + '" aria-pressed="' + (on ? 'true' : 'false') + '" title="' + esc(c.title || c.short || c.key) + '">'
        + '<span class="cat-icon" aria-hidden="true">' + esc(c.icon || '◈') + '</span>'
        + '<span class="cat-name">' + esc(c.short || c.title || c.key) + '</span>'
        + '<span class="cat-count">' + Number(c.count || 0) + '</span>'
        + '</button>';
    }).join('');
  }

  function selectFieldHtml(label, id, value, options) {
    let html = '<div class="filter-field"><label for="' + id + '">' + esc(label) + '</label><select id="' + id + '" data-filter="' + id + '"><option value="">全部</option>';
    options.forEach(function (opt) {
      const v = String(opt.value);
      html += '<option value="' + esc(v) + '"' + (v === String(value || '') ? ' selected' : '') + '>' + esc(opt.label) + '</option>';
    });
    html += '</select></div>';
    return html;
  }

  function trackOptions() {
    const counts = {};
    S.items.forEach(function (item) {
      if (item.category !== 'kernel') return;
      const t = item.track || '其他';
      counts[t] = (counts[t] || 0) + 1;
    });
    return Object.keys(counts).sort().map(function (t) {
      const name = TRACK_INFO[t] ? ' · ' + TRACK_INFO[t] : '';
      return { value: t, label: t + name + '（' + counts[t] + '）' };
    });
  }

  function renderLibFilters() {
    const host = $('#libFilters');
    if (!host) return;
    let html = '';
    if (S.category === 'hot100') {
      html += selectFieldHtml('专题 pattern', 'filterPattern', S.filters.pattern || '', S.patterns.map(function (p) { return { value: p.name, label: p.name + '（' + p.count + '）' }; }));
      html += selectFieldHtml('难度', 'filterDifficulty', S.filters.difficulty || '', DIFF_OPTIONS);
    } else if (S.category === 'vlm') {
      html += selectFieldHtml('VLM 分类', 'filterVlmCat', S.filters.vlmCategory || '', S.vlmCategories.map(function (v) { return { value: v.name, label: v.name + '（' + v.count + '）' }; }));
      html += selectFieldHtml('难度', 'filterDifficulty', S.filters.difficulty || '', DIFF_OPTIONS);
    } else if (S.category === 'kernel') {
      html += selectFieldHtml('Track', 'filterTrack', S.filters.track || '', trackOptions());
      html += selectFieldHtml('难度', 'filterDifficulty', S.filters.difficulty || '', DIFF_OPTIONS);
    }
    const active = Object.keys(S.filters).some(function (k) { return !!S.filters[k]; });
    if (active) html += '<button type="button" class="filter-reset" data-action="reset-filters" title="清空二级筛选">清空</button>';
    host.innerHTML = html;
  }

  function renderMarkFilter() {
    const host = $('#libMarkFilter');
    if (!host) return;
    if (!S.items.length) { host.innerHTML = ''; return; }
    const learned = S.items.filter(function (i) { return !!progressOf(i.id).learned; }).length;
    const fav = S.items.filter(function (i) { return !!progressOf(i.id).favorite; }).length;
    const chips = [
      { key: 'all', label: '全部', n: S.items.length },
      { key: 'learned', label: '✓ 已学习', n: learned },
      { key: 'fav', label: '★ 收藏', n: fav }
    ];
    host.innerHTML = chips.map(function (c) {
      const on = (S.progressFilter || 'all') === c.key;
      return '<button type="button" class="mark-chip' + (on ? ' is-active' : '') + '" data-action="set-progress-filter" data-pf="' + c.key + '" aria-pressed="' + (on ? 'true' : 'false') + '" title="' + (c.key === 'all' ? '显示全部条目' : c.key === 'learned' ? '只看已标记已学习的条目' : '只看已收藏的条目') + '">' + esc(c.label) + ' <span class="chip-n">' + c.n + '</span></button>';
    }).join('');
  }

  function renderSidebarFoot() {
    const host = $('#sidebarFoot');
    if (!host) return;
    const errs = S.loadErrors || [];
    const tip = errs.length
      ? '加载告警：' + errs.slice(0, 6).join('；')
      : '本地离线资产：problems/ 与 library/ · 无 CDN · 无外部字体';
    host.innerHTML = '<span title="' + esc(tip) + '">' + (errs.length ? '⚠ ' + errs.length + ' 条加载告警 · ' : '') + '本地离线 · 无 AI 补全</span>'
      + '<button type="button" class="foot-link" data-action="reload-library" title="重新扫描 problems/ 与 library/ 下的学习资产（POST /api/learn/reload）">↻ 刷新题库</button>';
  }

  function renderSidebarActive(scrollIntoView) {
    $$('.item-row[data-item-id]').forEach(function (row) {
      const on = row.dataset.itemId === S.currentId;
      row.classList.toggle('is-active', on);
      if (on) row.setAttribute('aria-current', 'true');
      else row.removeAttribute('aria-current');
    });
    if (scrollIntoView) {
      const active = document.querySelector('.item-row.is-active');
      if (active && typeof active.scrollIntoView === 'function') {
        try { active.scrollIntoView({ block: 'nearest' }); } catch (_err) { /* ignore */ }
      }
    }
  }

  function setCategory(key) {
    const next = String(key || 'all');
    S.category = next;
    S.filters = { pattern: '', difficulty: '', vlmCategory: '', track: '' };
    S.remoteSearch = null;
    renderCatGrid();
    renderLibFilters();
    renderMarkFilter();
    renderItemList();
    const list = $('#libScroll');
    if (list) list.scrollTop = 0;
  }

  function applyLibrarySearch(value, source) {
    const v = String(value === null || value === undefined ? '' : value);
    S.search = v;
    S.remoteSearch = null;
    if (S.remoteTimer) { clearTimeout(S.remoteTimer); S.remoteTimer = null; }
    const libInput = $('#libSearch');
    if (libInput && source !== 'lib' && libInput.value !== v) libInput.value = v;
    const globalInput = $('#globalSearch');
    if (globalInput && source !== 'global' && globalInput.value !== v) globalInput.value = v;
    renderItemList();
    updateSearchClear();
  }

  function updateSearchClear() {
    const btn = $('#globalSearchClear');
    const input = $('#globalSearch');
    if (!btn || !input) return;
    btn.hidden = !input.value;
  }

  function syncSearchInputs() {
    const target = S.view === 'library' ? S.search : (S.view === 'qa' ? S.qa.query : S.notesState.query);
    const globalInput = $('#globalSearch');
    if (globalInput) {
      if (globalInput.value !== target) globalInput.value = target;
      globalInput.placeholder = S.view === 'library'
        ? '全局搜索：题目 / 标签 / 摘要'
        : (S.view === 'qa' ? '搜索答疑：问题 / 答案关键词' : '搜索我的笔记：问题 / 笔记内容');
    }
    const libInput = $('#libSearch');
    if (libInput && libInput.value !== S.search) libInput.value = S.search;
    const qaInput = $('#qaSearch');
    if (qaInput && qaInput.value !== S.qa.query) qaInput.value = S.qa.query;
    updateSearchClear();
  }

  /* ==========================================================================
   * 7. 条目阅读区
   * ======================================================================== */

  function itemDisplayTitle(detail) {
    if (!detail) return '';
    if (detail.category === 'hot100') {
      const n = detail.number;
      if (n !== null && n !== undefined && n !== '') return String(n) + '. ' + (detail.title || detail.id);
    }
    return detail.title || detail.id || '';
  }

  function crumbHtml(detail) {
    const cat = detail.category;
    let seg = '';
    if (cat === 'kernel') seg = detail.track || '手撕题';
    else if (cat === 'hot100') seg = detail.pattern || 'Hot 100';
    else if (cat === 'vlm') seg = detail.vlm_category || 'VLM 面试题';
    else if (cat === 'tutorials') seg = detail.tutorial_category || '专题讲义';
    let html = '<span class="crumb-cat">' + esc(categoryIcon(cat)) + ' ' + esc(categoryShort(cat)) + '</span>';
    if (seg) html += '<span class="crumb-sep">/</span><span>' + esc(seg) + '</span>';
    html += '<span class="crumb-sep">/</span><span class="crumb-id mono">' + esc(detail.id || '') + '</span>';
    return html;
  }

  function sourceBoxHtml(detail) {
    const src = (detail && detail.source) || {};
    const repo = src.repo || 'handcraft-llm-kernels';
    const license = src.license || 'MIT';
    const url = isHttpUrl(src.url) ? src.url : (isHttpUrl(detail && detail.source_url) ? detail.source_url : '');
    const commit = src.commit ? String(src.commit) : '';
    const pathText = src.path ? String(src.path) : '';
    const summary = '来源与许可：' + repo + ' · ' + license + (url ? ' · 含原题链接' : '');
    let body = '';
    body += '<span class="src-kv"><span>repo</span><code>' + esc(repo) + '</code></span>';
    body += '<span class="src-kv"><span>license</span><code>' + esc(license) + '</code></span>';
    if (commit) body += '<span class="src-kv"><span>commit</span><code>' + esc(commit.slice(0, 12)) + '</code></span>';
    if (pathText) body += '<span class="src-kv"><span>path</span><code>' + esc(truncate(pathText, 60)) + '</code></span>';
    if (url) body += '<a href="' + esc(url) + '" target="_blank" rel="noopener noreferrer">查看原题 / 来源 ↗</a>';
    return '<details class="source-box"><summary><strong>来源与许可</strong>：' + esc(summary.replace(/^来源与许可：/, '')) + '</summary><div class="source-body">' + body + '</div></details>';
  }

  function itemTags(detail) {
    const skip = {};
    [detail.difficulty, detail.track, detail.pattern, detail.vlm_category, detail.tutorial_category].forEach(function (v) {
      if (v) skip[String(v)] = true;
    });
    return (Array.isArray(detail.tags) ? detail.tags : []).filter(function (t) {
      return t && !skip[String(t)];
    }).slice(0, 6);
  }

  function renderItemHeader(detail) {
    const p = progressOf(detail.id);
    const tags = itemTags(detail);
    let meta = '';
    meta += diffHtml(detail.difficulty);
    if (detail.track) meta += '<span class="tag tag-track">' + esc(detail.track) + '</span>';
    if (detail.category === 'hot100' && detail.freq && (detail.freq.rank || detail.freq.value)) {
      meta += '<span class="meta-dot">🔥 频率 <b>#' + esc(String(detail.freq.rank === null || detail.freq.rank === undefined ? '—' : detail.freq.rank)) + '</b>' + (detail.freq.value ? '（' + esc(String(detail.freq.value)) + '）' : '') + '</span>';
    }
    tags.forEach(function (t) { meta += '<span class="tag">' + esc(t) + '</span>'; });
    if (detail.time_limit_min) meta += '<span class="meta-dot">⏱ 限时 <b>' + esc(String(detail.time_limit_min)) + '</b> 分钟</span>';
    if (detail.reading_min) meta += '<span class="meta-dot">📖 约 <b>' + esc(String(detail.reading_min)) + '</b> 分钟</span>';
    if (detail.requires_cuda) meta += '<span class="tag tag-cuda">⚡ 需要 CUDA</span>';
    if (detail.requires_grad) meta += '<span class="tag tag-grad">∂ 需要梯度</span>';
    if (detail.category === 'tutorials' && detail.order) meta += '<span class="meta-dot">📚 第 <b>' + esc(String(detail.order)) + '</b> 篇</span>';

    return '<header class="item-head">'
      + '<div class="crumb">' + crumbHtml(detail) + '</div>'
      + '<div class="item-head-row">'
      + '<h1 class="item-h1">' + esc(itemDisplayTitle(detail)) + '</h1>'
      + '<div class="item-actions">'
      + '<button type="button" class="btn btn-ghost btn-star" id="btnFav" data-action="toggle-favorite" aria-pressed="' + (p.favorite ? 'true' : 'false') + '" title="收藏 / 取消收藏（POST /api/learn/progress）">' + (p.favorite ? '★ 已收藏' : '☆ 收藏') + '</button>'
      + '<button type="button" class="btn btn-ghost btn-learn" id="btnLearned" data-action="toggle-learned" aria-pressed="' + (p.learned ? 'true' : 'false') + '" title="标记已学习 / 取消标记">' + (p.learned ? '✓ 已学习' : '○ 标记已学习') + '</button>'
      + '<button type="button" class="btn btn-ghost" data-action="copy-link" title="复制当前学习链接">🔗 复制链接</button>'
      + '<button type="button" class="btn btn-ghost" data-action="write-note" title="把疑问或理解记到「我的笔记」">✎ 写笔记</button>'
      + '</div></div>'
      + '<div class="item-meta-row">' + meta + '</div>'
      + '<div class="prog-row">'
      + '<span class="prog-chip' + (p.learned ? ' is-on-learned' : '') + '" id="progLearned">' + (p.learned ? '✓ 已学习' : '✓ 未学习') + '</span>'
      + '<span class="prog-chip' + (p.favorite ? ' is-on-fav' : '') + '" id="progFav">' + (p.favorite ? '★ 已收藏' : '★ 未收藏') + '</span>'
      + '<span class="prog-chip" id="progViews">👁 浏览 ' + Number(p.view_count || 0) + ' 次</span>'
      + '<span class="prog-chip" id="progTime">' + (p.last_viewed_at ? '🕘 最近浏览 ' + esc(fmtDateTime(p.last_viewed_at)) : '🕘 尚未浏览') + '</span>'
      + '</div>'
      + sourceBoxHtml(detail)
      + '</header>';
  }

  function renderContentTabs(detail) {
    const tabs = contentTabsFor(detail);
    if (!tabs.length) return '';
    let html = '<nav class="content-tabs" role="tablist" aria-label="内容视图">';
    tabs.forEach(function (t) {
      const on = S.currentTab === t.key;
      html += '<button type="button" class="ctab' + (on ? ' is-active' : '') + '" role="tab" aria-selected="' + (on ? 'true' : 'false') + '" data-action="content-tab" data-tab="' + esc(t.key) + '">'
        + '<span aria-hidden="true">' + esc(t.icon || '') + '</span><span>' + esc(t.label) + '</span>'
        + (t.count !== undefined && t.count !== null ? '<span class="ctab-count">' + Number(t.count) + '</span>' : '')
        + '</button>';
    });
    if (detail.category === 'kernel') {
      const links = detail.links || {};
      const wb = safeHref(links.whiteboard || ('/?problem=' + encodeURIComponent(detail.id)));
      const bh = safeHref(links.bughunt || ('/?problem=' + encodeURIComponent(detail.id) + '&mode=bughunt&variant=1'));
      html += '<span class="ctab-spacer"></span>'
        + '<a class="btn btn-ghost btn-sm ctab-link" href="' + esc(wb) + '" title="回到白板手撕这道题（白板会锁定答案与追问）">⌨ 去白板手撕</a>'
        + '<a class="btn btn-ghost btn-sm ctab-link" href="' + esc(bh) + '" title="进入静默排错模式">🐞 去静默排错</a>';
    }
    html += '</nav>';
    return html;
  }

  function emptyStateHtml(icon, title, desc, actionHtml, main) {
    return '<div class="empty-state' + (main ? ' is-main' : '') + '">'
      + '<div class="empty-icon" aria-hidden="true">' + esc(icon || '📭') + '</div>'
      + '<div class="empty-title">' + esc(title || '') + '</div>'
      + (desc ? '<div class="empty-desc">' + esc(desc) + '</div>' : '')
      + (actionHtml || '')
      + '</div>';
  }

  function noticeHtml(title, desc, kind, actionsHtml) {
    return '<div class="notice notice-' + (kind || 'info') + '"><div class="notice-title">' + esc(title) + '</div>'
      + '<p class="notice-desc">' + esc(desc) + '</p>'
      + (actionsHtml ? '<div class="notice-actions">' + actionsHtml + '</div>' : '')
      + '</div>';
  }

  /* --------------------------------------------------------------------------
   * 7.1 kernel
   * ------------------------------------------------------------------------ */
  function kernelLinks(detail) {
    const links = detail.links || {};
    return {
      whiteboard: safeHref(links.whiteboard || ('/?problem=' + encodeURIComponent(detail.id))),
      bughunt: safeHref(links.bughunt || ('/?problem=' + encodeURIComponent(detail.id) + '&mode=bughunt&variant=1'))
    };
  }

  function renderKernelLecture(detail) {
    const links = kernelLinks(detail);
    const md = (detail.lecture_md || '').trim();
    const foot = '<div class="ref-toolbar" style="margin-top:16px;padding-top:12px;border-top:1px solid var(--border-soft)">'
      + '<div class="ref-actions">'
      + '<button type="button" class="btn btn-ghost btn-sm" data-action="content-tab" data-tab="reference">🧪 查看参考实现</button>'
      + '<button type="button" class="btn btn-ghost btn-sm" data-action="content-tab" data-tab="bugs">🐞 静默 Bug 复盘</button>'
      + '<button type="button" class="btn btn-ghost btn-sm" data-action="content-tab" data-tab="defense">🛡 防伪追问</button>'
      + '</div>'
      + '<div class="ref-actions">'
      + '<a class="btn btn-primary btn-sm" href="' + esc(links.whiteboard) + '" title="去白板手撕（白板会锁定参考答案与追问）">⌨ 去白板手撕</a>'
      + '<a class="btn btn-ghost btn-sm" href="' + esc(links.bughunt) + '" title="去静默排错模式">🐞 去静默排错</a>'
      + '</div></div>';
    if (md) {
      return '<div class="lecture-panel"><article class="md-body" data-md-root>' + renderMarkdown(md) + '</article>' + foot + '</div>';
    }
    const ref = (detail.reference_code || '').trim();
    const defense = Array.isArray(detail.defense_qa) ? detail.defense_qa : [];
    let html = noticeHtml(
      '📝 讲义生成中',
      '这道题的教学讲义（lecture.md）尚未生成。你仍然可以先看参考实现、静默 Bug 复盘与防伪追问；讲义就绪后点击左下角「↻ 刷新题库」或重新打开本页即可看到。',
      'warn',
      '<button type="button" class="btn btn-ghost btn-sm" data-action="content-tab" data-tab="reference">🧪 查看参考实现</button>'
        + '<button type="button" class="btn btn-ghost btn-sm" data-action="content-tab" data-tab="defense">🛡 查看防伪追问</button>'
        + '<a class="btn btn-primary btn-sm" href="' + esc(links.whiteboard) + '">⌨ 去白板手撕</a>'
    );
    if (ref) {
      html += '<div class="lecture-panel"><div class="ref-toolbar"><h2>🧪 参考实现（兜底）</h2><span class="toolbar-note">学习模式直接展示；讲义生成后这里会替换为教学讲义</span></div>' + codeBlockHtml(ref, 'python') + '</div>';
    }
    if (defense.length) {
      const mdText = defense.map(function (entry, i) {
        return '**Q' + (i + 1) + '：' + (entry.question || '') + '**\n\n' + (entry.answer || '') + (entry.calculation ? '\n\n**核算过程**\n\n' + entry.calculation : '');
      }).join('\n\n');
      html += '<div class="lecture-panel" style="margin-top:10px"><div class="ref-toolbar"><h2>🛡 防伪追问（' + defense.length + '）</h2><span class="toolbar-note">讲义兜底内容</span></div><div class="md-body" data-md-root>' + renderMarkdown(mdText) + '</div></div>';
    }
    return html;
  }

  function renderIoContract(io) {
    if (!io || typeof io !== 'object') return '';
    const inputs = Array.isArray(io.inputs) ? io.inputs : null;
    const outputs = Array.isArray(io.outputs) ? io.outputs : null;
    if (!inputs && !outputs) {
      try { return '<pre class="plain-block">' + esc(JSON.stringify(io, null, 2)) + '</pre>'; } catch (_err) { return ''; }
    }
    function table(rows) {
      const body = rows.map(function (r) {
        if (!r || typeof r !== 'object') {
          return '<tr><td>—</td><td>' + esc(String(r)) + '</td><td></td><td></td></tr>';
        }
        const name = r.name !== undefined ? String(r.name) : '—';
        const shape = r.shape !== undefined ? String(r.shape) : (r.type !== undefined ? String(r.type) : '—');
        const dtype = r.dtype !== undefined ? String(r.dtype) : '';
        const note = r.note !== undefined ? String(r.note) : (r.desc !== undefined ? String(r.desc) : '');
        return '<tr><td>' + esc(name) + '</td><td>' + esc(shape) + '</td><td>' + esc(dtype) + '</td><td>' + esc(note) + '</td></tr>';
      }).join('');
      return '<div class="table-wrap"><table class="io-table"><thead><tr><th>名称</th><th>形状</th><th>类型</th><th>说明</th></tr></thead><tbody>' + body + '</tbody></table></div>';
    }
    let html = '';
    if (inputs && inputs.length) html += '<div class="io-sub">▸ 输入 inputs</div>' + table(inputs);
    if (outputs && outputs.length) html += '<div class="io-sub">▸ 输出 outputs</div>' + table(outputs);
    return html;
  }

  function renderKernelReference(detail) {
    const meta = detail.meta || {};
    const ref = (detail.reference_code || '').trim();
    const starter = (detail.starter_code || '').trim();
    const cards = [];
    if (meta.signature) cards.push('<div class="meta-card is-wide"><h3>🧬 函数签名</h3><pre class="sig">' + esc(String(meta.signature)) + '</pre></div>');
    if (meta.core_formula) cards.push('<div class="meta-card is-wide"><h3>🧮 核心公式 / 维度流</h3>' + codeBlockHtml(String(meta.core_formula), 'text') + '</div>');
    const ioHtml = renderIoContract(meta.io_contract);
    if (ioHtml) cards.push('<div class="meta-card is-wide"><h3>📐 输入输出契约</h3>' + ioHtml + '</div>');
    if (meta.roofline) cards.push('<div class="meta-card is-wide"><h3>📈 Roofline / 显存账本</h3><pre class="plain-block">' + esc(String(meta.roofline)) + '</pre></div>');
    if (Array.isArray(meta.edge_cases) && meta.edge_cases.length) {
      cards.push('<div class="meta-card"><h3>🧷 边界用例</h3><ul class="edge-list">' + meta.edge_cases.map(function (e) { return '<li>' + esc(String(e)) + '</li>'; }).join('') + '</ul></div>');
    }
    if (Array.isArray(meta.banned_calls) && meta.banned_calls.length) {
      cards.push('<div class="meta-card"><h3>🚫 禁止调用</h3><div class="chip-row">' + meta.banned_calls.map(function (b) { return '<span class="chip-mini is-ban">' + esc(String(b)) + '</span>'; }).join('') + '</div></div>');
    }
    let html = cards.length ? '<div class="meta-grid">' + cards.join('') + '</div>' : '';
    html += '<div class="ref-toolbar"><h2>🧪 参考实现</h2><span class="toolbar-note">学习模式不锁答案 · 对照思路后再回白板手撕</span></div>';
    if (ref) html += codeBlockHtml(ref, 'python');
    else html += noticeHtml('参考实现尚未就绪', '该题的 reference.py 暂未生成或为空。可以先看教学讲义与防伪追问。', 'warn');
    if (starter) {
      html += '<details class="fold-card" style="margin-top:10px"><summary><span class="fold-caret">▸</span><span class="fold-head"><span class="fold-title">📄 空白模板（starter.py）</span><span class="fold-sub">白板手撕时从这里开始</span></span></summary><div class="fold-body">' + codeBlockHtml(starter, 'python') + '</div></details>';
    }
    return '<div class="kernel-reference">' + html + '</div>';
  }

  function renderKernelBugs(detail) {
    const bugs = Array.isArray(detail.buggies) ? detail.buggies : [];
    if (!bugs.length) return emptyStateHtml('🐞', '暂无静默 Bug 复盘', '该题尚未生成带 Bug 的变体或复盘信息；可以查看参考实现与防伪追问。');
    const hint = '<div class="hint-bar warn"><span class="hint-ico" aria-hidden="true">🐞</span><span>以下为本题的静默 Bug 变体、根因与检测方式复盘。<b>在「静默排错」模式下这些内容会被隐藏</b>；学习模式可直接对照，建议先自己定位再展开。</span></div>';
    const cards = bugs.map(function (bug, i) {
      const variant = bug.variant !== undefined && bug.variant !== null ? bug.variant : (i + 1);
      const title = bug.title || ('Bug 变体 ' + variant);
      const body = [];
      if (bug.symptom) body.push('<div class="fold-block"><div class="fold-label is-symptom">🩺 症状 symptom</div><div class="md-body" data-md-root>' + renderMarkdown(String(bug.symptom)) + '</div></div>');
      if (bug.root_cause) body.push('<div class="fold-block"><div class="fold-label is-cause">🧨 根因 root cause</div><div class="md-body" data-md-root>' + renderMarkdown(String(bug.root_cause)) + '</div></div>');
      if (bug.detection) body.push('<div class="fold-block"><div class="fold-label is-detect">🔍 检测方式 detection</div><div class="md-body" data-md-root>' + renderMarkdown(String(bug.detection)) + '</div></div>');
      if (bug.code) body.push('<div class="fold-block"><div class="fold-label">🐍 带 Bug 的代码 · variant ' + esc(String(variant)) + '</div>' + codeBlockHtml(String(bug.code), 'python') + '</div>');
      const sub = bug.symptom ? truncate(stripMd(String(bug.symptom)), 88) : '展开查看根因、检测方式与带 Bug 的代码';
      return '<details class="fold-card"' + (i === 0 ? ' open' : '') + '><summary><span class="fold-caret" aria-hidden="true">▸</span><span class="fold-head"><span class="fold-title">' + esc(title) + '</span><span class="fold-sub">' + esc(sub) + '</span></span><span class="fold-tags"><span class="variant-chip">variant ' + esc(String(variant)) + '</span></span></summary><div class="fold-body">' + body.join('') + '</div></details>';
    }).join('');
    return hint + cards;
  }

  function renderKernelDefense(detail) {
    const list = Array.isArray(detail.defense_qa) ? detail.defense_qa : [];
    if (!list.length) return emptyStateHtml('🛡', '暂无防伪追问', '该题尚未登记 defense_qa；可以先看教学讲义与参考实现，再回白板手撕。');
    const hint = '<div class="hint-bar"><span class="hint-ico" aria-hidden="true">🛡</span><span>防伪追问用来检验你是否真的理解，而不只是背出代码。<b>先自己口述</b>，再展开答案与核算过程对照；白板手撕通关后也会以同样的方式追问你。</span></div>';
    const cards = list.map(function (entry, i) {
      const q = String(entry.question || ('追问 ' + (i + 1)));
      const ans = String(entry.answer || '');
      const calc = String(entry.calculation || '');
      let body = '';
      if (ans) body += '<div class="fold-block"><div class="fold-label is-answer">💬 参考回答</div><div class="md-body" data-md-root>' + renderMarkdown(ans) + '</div></div>';
      else body += '<div class="ask-empty">暂无参考答案。</div>';
      if (calc) body += '<div class="fold-block"><div class="fold-label is-calc">🧮 核算过程</div><div class="md-body" data-md-root>' + renderMarkdown(calc) + '</div></div>';
      return '<details class="fold-card"' + (i === 0 ? ' open' : '') + '><summary><span class="defense-num" aria-hidden="true">Q' + (i + 1) + '</span><span class="fold-head"><span class="fold-title">' + esc(q) + '</span><span class="fold-sub">' + (calc ? '含核算过程 · ' : '') + '点击展开 / 收起参考答案</span></span></summary><div class="fold-body">' + body + '</div></details>';
    }).join('');
    return hint + cards;
  }

  function renderKernelTab(detail, tab) {
    if (tab === 'reference') return renderKernelReference(detail);
    if (tab === 'bugs') return renderKernelBugs(detail);
    if (tab === 'defense') return renderKernelDefense(detail);
    return renderKernelLecture(detail);
  }

  /* --------------------------------------------------------------------------
   * 7.2 hot100
   * ------------------------------------------------------------------------ */
  function fmtVal(value) {
    if (typeof value === 'string') {
      if (/^[A-Za-z][A-Za-z0-9_]*:/.test(value)) return value;
      return JSON.stringify(value);
    }
    return fmtJson(value);
  }

  function formatCoreInput(test, core) {
    if (test === null || test === undefined) return '—';
    if (typeof test !== 'object') return String(test);
    if (typeof test.input === 'string') return test.input;
    const ops = test.ops;
    const args = test.args;
    if (Array.isArray(ops)) {
      const parts = [];
      for (let i = 0; i < ops.length; i += 1) {
        const name = String(ops[i]);
        const row = Array.isArray(args) ? args[i] : undefined;
        let argText;
        if (Array.isArray(row)) argText = row.map(fmtVal).join(', ');
        else argText = row === undefined ? '' : fmtVal(row);
        parts.push(name + '(' + argText + ')');
      }
      return parts.join(' → ');
    }
    if (Array.isArray(args)) {
      const params = core && Array.isArray(core.params) ? core.params : [];
      if (params.length === args.length) {
        return args.map(function (v, i) { return (params[i] && params[i].name ? params[i].name : 'arg' + (i + 1)) + '=' + fmtVal(v); }).join(', ');
      }
      return args.map(fmtVal).join(', ');
    }
    if (args && typeof args === 'object') {
      return Object.keys(args).map(function (k) { return k + '=' + fmtVal(args[k]); }).join(', ');
    }
    return fmtJson(test);
  }

  function formatCoreExpected(test) {
    if (test === null || test === undefined) return '—';
    if (typeof test === 'object' && Object.prototype.hasOwnProperty.call(test, 'expected')) return fmtVal(test.expected);
    return fmtVal(test);
  }

  function renderHotStatement(detail) {
    const md = (detail.statement_md || '').trim();
    if (md) return '<div class="lecture-panel"><article class="md-body" data-md-root>' + renderMarkdown(md) + '</article></div>';
    let html = noticeHtml('📋 题目描述生成中', '该题的 statement.md 尚未生成。可以先看题解精讲、参考代码，或直接进入「练习」标签动手。', 'warn',
      '<button type="button" class="btn btn-ghost btn-sm" data-action="content-tab" data-tab="practice">⌨ 去练习</button>'
      + '<button type="button" class="btn btn-ghost btn-sm" data-action="content-tab" data-tab="code">🧪 看参考代码</button>');
    if (detail.summary) {
      html += '<div class="lecture-panel"><div class="md-body" data-md-root>' + renderMarkdown(String(detail.summary)) + '</div></div>';
    }
    return html;
  }

  function renderHotExplanation(detail) {
    const md = (detail.explanation_md || '').trim();
    if (md) return '<div class="lecture-panel"><article class="md-body" data-md-root>' + renderMarkdown(md) + '</article></div>';
    let html = noticeHtml('💡 题解精讲生成中', '该题的 explanation.md 尚未生成。可以先读题目与参考代码，或直接进入练习。', 'warn',
      '<button type="button" class="btn btn-ghost btn-sm" data-action="content-tab" data-tab="statement">📋 看题目</button>'
      + '<button type="button" class="btn btn-ghost btn-sm" data-action="content-tab" data-tab="code">🧪 看参考代码</button>'
      + '<button type="button" class="btn btn-ghost btn-sm" data-action="content-tab" data-tab="practice">⌨ 去练习</button>');
    if (detail.summary) {
      html += '<div class="lecture-panel"><div class="ref-toolbar"><h2>💡 一句话思路（摘要）</h2></div><div class="md-body" data-md-root>' + renderMarkdown(String(detail.summary)) + '</div></div>';
    }
    return html;
  }

  function codeSourcesFor(detail) {
    const list = [];
    if ((detail.solution_py || '').trim()) list.push({ key: 'py', label: 'Python 参考', lang: 'python', code: detail.solution_py, hint: '核心代码模式，与练习评测一致' });
    if ((detail.solution_acm_py || '').trim()) list.push({ key: 'acm', label: 'ACM Python', lang: 'python', code: detail.solution_acm_py, hint: 'ACM 标准输入输出模式' });
    if ((detail.solution_cpp || '').trim()) list.push({ key: 'cpp', label: 'C++', lang: 'cpp', code: detail.solution_cpp, hint: 'C++ 核心代码模式，仅作对照，不参与本地评测' });
    return list;
  }

  function preferredCodeSource(detail) {
    const list = codeSourcesFor(detail);
    if (S.codeSource && list.some(function (s) { return s.key === S.codeSource; })) return S.codeSource;
    return list.length ? list[0].key : 'py';
  }

  function renderCodePanelInner(detail, active) {
    const core = detail.core || {};
    const bits = [];
    if (core.kind) bits.push('<span class="contract-item"><span>模式</span><code>' + esc(String(core.kind)) + '</code></span>');
    if (core.method) bits.push('<span class="contract-item"><span>函数</span><code>' + esc(String(core.method)) + '</code></span>');
    if (core.className) bits.push('<span class="contract-item"><span>类</span><code>' + esc(String(core.className)) + '</code></span>');
    if (Array.isArray(core.params) && core.params.length) {
      bits.push('<span class="contract-item"><span>参数</span><code>' + esc(core.params.map(function (p) { return p.name + ': ' + p.type; }).join(', ')) + '</code></span>');
    }
    if (core.returns) bits.push('<span class="contract-item"><span>返回</span><code>' + esc(String(core.returns)) + '</code></span>');
    if (typeof core.mutates === 'number' && core.mutates >= 0) bits.push('<span class="contract-item"><span>原地修改</span><code>参数 #' + esc(String(core.mutates)) + '</code></span>');
    if (detail.compare) bits.push('<span class="contract-item"><span>比较</span><code>' + esc(String(detail.compare)) + '</code></span>');
    let html = bits.length ? '<div class="contract-card">' + bits.join('') + '</div>' : '';
    if (active) {
      html += '<div class="ref-toolbar"><h2>' + esc(active.label) + '</h2><span class="toolbar-note">' + esc(active.hint || '') + '</span></div>' + codeBlockHtml(active.code, active.lang);
    } else {
      html += noticeHtml('参考代码尚未生成', '该题的 solution.py 暂未生成或为空，可以先看题目与题解精讲。', 'warn');
    }
    return html;
  }

  function renderHotCode(detail) {
    const list = codeSourcesFor(detail);
    const activeKey = preferredCodeSource(detail);
    const active = list.find(function (s) { return s.key === activeKey; }) || list[0] || null;
    const switcher = list.map(function (s) {
      const on = active && s.key === active.key;
      return '<button type="button" class="src-btn' + (on ? ' is-active' : '') + '" role="tab" aria-selected="' + (on ? 'true' : 'false') + '" data-action="code-source" data-source="' + esc(s.key) + '"><span class="src-dot" aria-hidden="true"></span>' + esc(s.label) + '</button>';
    }).join('');
    return '<div class="code-toolbar">'
      + (switcher ? '<div class="source-switch" role="tablist" aria-label="参考代码语言">' + switcher + '</div>' : '<span class="code-note">暂无参考代码版本</span>')
      + '<span class="code-note">学习模式可对照参考解；白板手撕时会锁定答案。</span>'
      + '</div>'
      + '<div class="lecture-panel"><div id="codePanel">' + renderCodePanelInner(detail, active) + '</div></div>';
  }

  function switchCodeSource(key) {
    const detail = S.currentItem;
    if (!detail || detail.category !== 'hot100') return;
    S.codeSource = key;
    const list = codeSourcesFor(detail);
    const active = list.find(function (s) { return s.key === key; }) || list[0] || null;
    $$('.src-btn[data-action="code-source"]').forEach(function (btn) {
      const on = active && btn.dataset.source === active.key;
      btn.classList.toggle('is-active', !!on);
      btn.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    const panel = $('#codePanel');
    if (!panel) return;
    panel.innerHTML = renderCodePanelInner(detail, active);
    enhanceAll(panel);
  }

  function renderHotTests(detail) {
    const core = detail.core || {};
    const coreTests = detail.tests && Array.isArray(detail.tests.core) ? detail.tests.core : [];
    const acmTests = detail.tests && Array.isArray(detail.tests.acm) ? detail.tests.acm : [];
    if (!coreTests.length && !acmTests.length) {
      return '<div class="lecture-panel">' + emptyStateHtml('✅', '暂无测试用例', '该题的 tests.json 尚未生成或为空；仍可在「练习」标签中运行参考解查看运行器状态。') + '</div>';
    }
    let html = '<div class="lecture-panel">';
    html += '<div class="hint-bar"><span class="hint-ico" aria-hidden="true">✅</span><span>以下为本地运行器实际使用的测试数据。切到「练习」标签可直接在页面内编辑运行；参考答案与测试用例均来自本地题库。</span></div>';
    if (coreTests.length) {
      const rows = coreTests.map(function (t, i) {
        return '<tr><td class="test-idx">#' + (i + 1) + '</td><td class="test-in">' + esc(formatCoreInput(t, core)) + '</td><td class="test-out">' + esc(formatCoreExpected(t)) + '</td></tr>';
      }).join('');
      html += '<div class="tests-section"><h3 class="tests-title">🧪 core 用例（核心代码模式）<span class="tests-count">' + coreTests.length + ' 组</span></h3>'
        + '<div class="tests-table-wrap"><table class="tests-table"><thead><tr><th>#</th><th>输入</th><th>期望输出</th></tr></thead><tbody>' + rows + '</tbody></table></div></div>';
    }
    if (acmTests.length) {
      const cases = acmTests.map(function (t, i) {
        const input = t && t.input !== undefined && t.input !== null ? String(t.input) : '';
        const output = t && t.output !== undefined && t.output !== null ? String(t.output) : (t && t.expected !== undefined ? String(t.expected) : '');
        return '<div class="acm-case"><div class="acm-case-head">ACM CASE #' + (i + 1) + '</div><div class="acm-cols">'
          + '<div><div class="acm-col-label">stdin</div><pre>' + esc(input.replace(/\r\n/g, '\n')) + '</pre></div>'
          + '<div><div class="acm-col-label">stdout</div><pre>' + esc(output.replace(/\r\n/g, '\n')) + '</pre></div>'
          + '</div></div>';
      }).join('');
      html += '<div class="tests-section"><h3 class="tests-title">⌨ ACM 用例（标准输入输出）<span class="tests-count">' + acmTests.length + ' 组</span></h3><div class="acm-grid">' + cases + '</div></div>';
    }
    html += '</div>';
    return html;
  }

  function renderHotPractice(detail) {
    const core = detail.core || {};
    const method = core.method || 'solve';
    const params = Array.isArray(core.params) ? core.params.map(function (p) { return p.name; }).join(', ') : '';
    let evalHint;
    if (core.kind === 'ops') {
      evalHint = '评测方式：操作类模式，实现 <code>class ' + esc(core.className || 'Solution') + '</code> 及其方法；评测环境已预置 <code>ListNode</code> / <code>TreeNode</code> / <code>Node</code> 与常用标准库。';
    } else {
      evalHint = '评测方式：核心代码模式，实现 <code>def ' + esc(method) + '(' + esc(params) + ')</code>；评测环境已预置 <code>ListNode</code> / <code>TreeNode</code> / <code>Node</code> 与常用标准库。';
    }
    const resultHtml = S.practice.result
      ? practiceResultHtml(S.practice.result)
      : '<div class="result-empty">还没有运行结果。写好实现后点击 <b>▶ 运行测试</b>（编辑器内 <kbd>Ctrl</kbd>/<kbd>⌘</kbd> + <kbd>Enter</kbd> 也可触发），会在本地子进程中逐用例评测；也可以点 <b>⚡ 只跑参考解</b> 验证题库与测试用例。</div>';
    return '<div class="practice-wrap">'
      + '<div class="practice-head">'
      + '<div class="practice-title"><span aria-hidden="true">⌨</span> 在线练习 · <span class="mono">' + esc(detail.id) + '</span> ' + esc(detail.title || '') + '</div>'
      + '<div class="practice-tools">'
      + '<span class="zero-ai-badge" title="已显式关闭 quickSuggestions / parameterHints / suggestOnTriggerCharacters / wordBasedSuggestions / inlineSuggest / snippetSuggestions / hover / lightbulb，Ctrl+Space 不触发补全">🛡 零补全编辑器</span>'
      + '<button type="button" class="btn btn-ghost btn-sm" data-action="reset-starter" title="清空当前草稿，恢复 starter.py 模板">↺ 重置为模板</button>'
      + '<button type="button" class="btn btn-ghost btn-sm" data-action="fill-reference" title="学习模式允许对照参考解；白板手撕时会锁定">📋 填入参考解</button>'
      + '</div></div>'
      + '<div class="practice-hint">' + evalHint + ' 代码草稿会自动保存在浏览器本地（按题目分键）；运行测试在本地子进程中执行，不会影响页面。</div>'
      + '<div class="practice-editor-host"><div class="practice-editor" id="practiceEditor"></div></div>'
      + '<div class="practice-actions">'
      + '<button type="button" class="btn btn-primary" data-action="run-candidate" id="btnRunCandidate">▶ 运行测试</button>'
      + '<button type="button" class="btn btn-ghost" data-action="run-reference" id="btnRunReference">⚡ 只跑参考解</button>'
      + '<span class="practice-status" id="practiceStatus" role="status" aria-live="polite"></span>'
      + '</div>'
      + '<div class="practice-result" id="practiceResult">' + resultHtml + '</div>'
      + '</div>';
  }

  function renderHotTab(detail, tab) {
    if (tab === 'explanation') return renderHotExplanation(detail);
    if (tab === 'code') return renderHotCode(detail);
    if (tab === 'practice') return renderHotPractice(detail);
    if (tab === 'tests') return renderHotTests(detail);
    return renderHotStatement(detail);
  }

  /* --------------------------------------------------------------------------
   * 7.3 vlm
   * ------------------------------------------------------------------------ */
  function relatedItemsOf(detail) {
    if (Array.isArray(detail.related) && detail.related.length) return detail.related;
    const ids = Array.isArray(detail.related_items) ? detail.related_items : [];
    return ids.map(function (id) { return S.itemsById[id]; }).filter(Boolean);
  }

  function relatedCardHtml(rel) {
    return '<button type="button" class="related-card" data-action="open-item" data-item-id="' + esc(rel.id) + '">'
      + '<span class="related-top"><span class="related-id">' + esc(rel.id) + '</span>' + diffHtml(rel.difficulty) + '</span>'
      + '<span class="related-title">' + esc(rel.title || rel.id) + '</span>'
      + '<span class="related-sub">' + esc(rel.subtitle || rel.track || '') + '</span>'
      + '<span class="related-go">查看讲义与参考实现 →</span>'
      + '</button>';
  }

  function renderVlmAnswerArea(detail) {
    const revealed = S.vlmReveal !== false;
    const answerMd = (detail.answer_md || '').trim();
    let bodyHtml;
    if (!answerMd) {
      bodyHtml = '<div class="answer-body">' + noticeHtml('📖 参考答案生成中', '该题的 answer.md 尚未生成，可以先看答题要点与追问。', 'warn') + '</div><div class="answer-mask" hidden></div>';
    } else if (revealed) {
      bodyHtml = '<div class="answer-body md-body" data-md-root>' + renderMarkdown(answerMd) + '</div><div class="answer-mask" hidden></div>';
    } else {
      bodyHtml = '<div class="answer-body md-body" data-md-root hidden></div>'
        + '<div class="answer-mask"><div class="mask-icon" aria-hidden="true">🙈</div><div class="mask-title">答案已遮住</div><div class="mask-text">先自己口述 30 秒，再展开对照。</div><button type="button" class="btn btn-primary btn-sm" data-action="toggle-reveal">👁 显示答案</button></div>';
    }
    return '<div class="answer-toolbar">'
      + '<h2 class="sec-title">📖 参考答案 <span class="sec-sub">' + (revealed ? '对照答案，检查自己漏了哪一层' : '已遮住答案，先自己口述 30 秒') + '</span></h2>'
      + '<button type="button" class="btn btn-ghost btn-sm" data-action="toggle-reveal" aria-pressed="' + (revealed ? 'true' : 'false') + '">' + (revealed ? '🙈 遮住答案' : '👁 显示答案') + '</button>'
      + '</div>'
      + bodyHtml;
  }

  function toggleVlmReveal() {
    const detail = S.currentItem;
    if (!detail || detail.category !== 'vlm') return;
    S.vlmReveal = S.vlmReveal === false;
    const section = $('#vlmAnswerSection');
    if (!section) return;
    section.innerHTML = renderVlmAnswerArea(detail);
    enhanceAll(section);
    updateRevealButton();
  }

  function updateRevealButton() {
    const btn = document.querySelector('.answer-toolbar [data-action="toggle-reveal"]');
    if (!btn) return;
    const revealed = S.vlmReveal !== false;
    btn.textContent = revealed ? '🙈 遮住答案' : '👁 显示答案';
    btn.setAttribute('aria-pressed', revealed ? 'true' : 'false');
    const sub = document.querySelector('.answer-toolbar .sec-sub');
    if (sub) sub.textContent = revealed ? '对照答案，检查自己漏了哪一层' : '已遮住答案，先自己口述 30 秒';
  }

  function renderVlmBody(detail) {
    const keyPoints = Array.isArray(detail.key_points) ? detail.key_points : [];
    const followUps = Array.isArray(detail.follow_ups) ? detail.follow_ups : [];
    const related = relatedItemsOf(detail);
    const kpHtml = keyPoints.length
      ? '<section class="vlm-section"><h2 class="sec-title">🎯 答题要点 <span class="sec-sub">面试时按这 ' + keyPoints.length + ' 条展开，先给结论再补细节</span></h2><div class="keypoints">'
        + keyPoints.map(function (point, i) {
          return '<div class="kp-card"><span class="kp-num" aria-hidden="true">' + (i + 1) + '</span><div class="kp-text md-body" data-md-root>' + renderMarkdown(String(point)) + '</div></div>';
        }).join('') + '</div></section>'
      : '';
    const followHtml = followUps.length
      ? '<section class="vlm-section"><h2 class="sec-title">🧠 面试官追问 <span class="sec-sub">先自己回答，再展开对照</span></h2><div class="followups">'
        + followUps.map(function (f, i) {
          return '<details class="fold-card"><summary><span class="fold-caret" aria-hidden="true">▸</span><span class="fold-head"><span class="fold-title">追问 ' + (i + 1) + '：' + esc(String(f.question || '')) + '</span><span class="fold-sub">点击展开参考答案</span></span></summary><div class="fold-body"><div class="md-body" data-md-root>' + renderMarkdown(String(f.answer || '')) + '</div></div></details>';
        }).join('') + '</div></section>'
      : '';
    const relatedHtml = related.length
      ? '<div class="related-grid">' + related.map(relatedCardHtml).join('') + '</div>'
      : emptyStateHtml('🔗', '暂无关联手撕题', '这道 VLM 面试题没有登记关联的代码题；可以回到左侧浏览 24 道手撕题。');
    return '<div class="vlm-view">'
      + kpHtml
      + '<section class="vlm-section" id="vlmAnswerSection">' + renderVlmAnswerArea(detail) + '</section>'
      + followHtml
      + '<section class="vlm-section"><h2 class="sec-title">🔗 关联手撕题 <span class="sec-sub">把面试题里的概念落到代码上</span></h2>' + relatedHtml + '</section>'
      + '<div class="vlm-foot"><span>💡 这道题没有代码练习；建议去 24 道手撕题里练对应的代码题，再回来用「遮住答案」自测口述。</span><a class="btn btn-ghost btn-sm" href="/" title="返回白板手撕刷题台">去白板手撕 24 题 →</a></div>'
      + '</div>';
  }

  /* --------------------------------------------------------------------------
   * 7.4 tutorials
   * ------------------------------------------------------------------------ */
  function renderTutorialBody(detail) {
    const md = (detail.content_md || '').trim();
    if (!md) {
      return '<div class="lecture-panel">' + emptyStateHtml('📖', '讲义内容生成中', '该专题讲义的 content.md 尚未生成，请稍后点击「↻ 刷新题库」或重新打开。') + '</div>';
    }
    return '<div class="tutorial-view"><div id="tocHost"></div><div class="tutorial-panel"><article class="md-body tutorial-body" data-md-root id="tutorialBody">' + renderMarkdown(md) + '</article></div></div>';
  }

  function buildToc() {
    const host = $('#tocHost');
    const body = $('#tutorialBody');
    if (!host || !body) return;
    const heads = $$('h1, h2, h3', body);
    if (heads.length < 3) { host.innerHTML = ''; return; }
    const items = [];
    heads.forEach(function (h, i) {
      const text = (h.textContent || '').trim();
      if (!text) return;
      const id = 'sec-' + (i + 1);
      h.id = id;
      items.push({ id: id, level: h.tagName.toLowerCase(), text: text });
    });
    host.innerHTML = '<details class="toc-card"><summary>📑 本页目录 <span class="muted">· ' + items.length + ' 节</span></summary><nav class="toc-list" aria-label="本页目录">'
      + items.map(function (it) {
        return '<button type="button" class="toc-link toc-' + it.level + '" data-action="toc-jump" data-target="' + esc(it.id) + '">' + esc(it.text) + '</button>';
      }).join('') + '</nav></details>';
  }

  function jumpToc(target) {
    const el = document.getElementById(String(target || ''));
    if (!el) return;
    try { el.scrollIntoView({ behavior: 'smooth', block: 'start' }); } catch (_err) { el.scrollIntoView(); }
  }

  /* --------------------------------------------------------------------------
   * 7.5 阅读区总装 / 切换
   * ------------------------------------------------------------------------ */
  function renderTabContent(detail) {
    if (!detail) return '';
    if (detail.category === 'kernel') return renderKernelTab(detail, S.currentTab || 'lecture');
    if (detail.category === 'hot100') return renderHotTab(detail, S.currentTab || 'statement');
    if (detail.category === 'vlm') return renderVlmBody(detail);
    if (detail.category === 'tutorials') return renderTutorialBody(detail);
    return emptyStateHtml('❓', '未知分类', '该条目的分类暂不支持展示。');
  }

  function scrollMainTop() {
    const main = $('#main');
    if (!main) return;
    try { main.scrollTo({ top: 0, behavior: 'auto' }); } catch (_err) { main.scrollTop = 0; }
  }

  function afterItemRender(detail) {
    if (!detail) return;
    const panel = $('#tabPanel');
    enhanceAll(panel || $('#content'));
    updateHeaderProgress(detail);
    if (detail.category === 'tutorials' && !S.currentTab) buildToc();
    if (detail.category === 'hot100' && S.currentTab === 'practice') mountPracticeEditor(detail);
  }

  function renderItem(detail) {
    const tabs = contentTabsFor(detail);
    const nav = tabs.length ? renderContentTabs(detail) : '';
    const contentEl = $('#content');
    if (!contentEl) return;
    contentEl.innerHTML = '<div class="item-view">'
      + renderItemHeader(detail)
      + nav
      + '<div class="tab-panel" id="tabPanel" role="tabpanel">' + renderTabContent(detail) + '</div>'
      + '</div>';
    afterItemRender(detail);
  }

  function renderTabsArea(detail) {
    const nav = $('.content-tabs');
    const panel = $('#tabPanel');
    if (!nav || !panel) { renderItem(detail); return; }
    nav.outerHTML = renderContentTabs(detail);
    panel.innerHTML = renderTabContent(detail);
    afterItemRender(detail);
    scrollMainTop();
  }

  function switchContentTab(tab) {
    const detail = S.currentItem;
    if (!detail) return;
    const norm = normalizeContentTab(detail.category, tab) || defaultTabFor(detail.category);
    if (!norm) return;
    if (norm === S.currentTab) {
      // 重复点击当前 tab：保持状态即可
      return;
    }
    S.currentTab = norm;
    if (detail.category === 'vlm') S.vlmReveal = true;
    syncUrl();
    renderTabsArea(detail);
  }

  function renderItemLoading(summary) {
    const contentEl = $('#content');
    if (!contentEl) return;
    const title = summary ? itemDisplayTitle(summary) : '题目';
    contentEl.innerHTML = '<div class="item-view">'
      + '<div class="item-head"><div class="crumb">' + (summary ? crumbHtml(summary) : '') + '</div><h1 class="item-h1">' + esc(title) + '</h1></div>'
      + '<div class="loading-state"><span class="spinner" aria-hidden="true"></span><span>正在加载「' + esc(title) + '」…</span></div>'
      + '<div class="skeleton-list">'
      + '<div class="sk-line sk-wide"></div><div class="sk-line sk-mid"></div><div class="sk-line sk-wide"></div><div class="sk-line sk-short"></div>'
      + '<div class="sk-line sk-wide"></div><div class="sk-line sk-mid"></div><div class="sk-line sk-wide"></div><div class="sk-line sk-short"></div>'
      + '</div></div>';
  }

  function renderItemError(summary, message) {
    const contentEl = $('#content');
    if (!contentEl) return;
    const title = summary ? itemDisplayTitle(summary) : (S.currentId || '条目');
    const id = summary ? summary.id : S.currentId;
    contentEl.innerHTML = '<div class="item-view">'
      + '<div class="item-head"><div class="crumb">' + (summary ? crumbHtml(summary) : '') + '</div><h1 class="item-h1">' + esc(title) + '</h1></div>'
      + emptyStateHtml('⚠️', '条目加载失败', String(message || '未知错误') + '。请确认本地服务正在运行，或稍后重试。',
        '<button type="button" class="btn btn-primary" data-action="retry-item" data-item-id="' + esc(id || '') + '">重新加载</button>'
        + '<button type="button" class="btn btn-ghost" data-action="switch-view" data-view="qa">去答疑中心</button>', true)
      + '</div>';
  }

  function renderEmptyLibraryMain() {
    const contentEl = $('#content');
    if (!contentEl) return;
    const errs = S.loadErrors || [];
    let errHtml = '';
    if (errs.length) {
      errHtml = '<details class="fold-card" style="margin-top:14px;text-align:left"><summary><span class="fold-caret" aria-hidden="true">▸</span><span class="fold-head"><span class="fold-title">⚠ 后端加载告警（' + errs.length + '）</span><span class="fold-sub">部分资产可能缺失或解析失败</span></span></summary><div class="fold-body"><ul class="edge-list">' + errs.slice(0, 12).map(function (e) { return '<li>' + esc(String(e)) + '</li>'; }).join('') + '</ul></div></details>';
    }
    contentEl.innerHTML = '<div class="empty-state is-main"><div class="empty-icon" aria-hidden="true">📚</div>'
      + '<div class="empty-title">学习题库正在生成中</div>'
      + '<div class="empty-desc">后端尚未扫描到可用的学习条目（手撕讲义 / Hot 100 / VLM / 专题讲义）。数据就绪后点击下方按钮重新扫描即可，无需重启页面；也可以先去答疑中心或白板。</div>'
      + '<div style="display:flex;gap:8px;flex-wrap:wrap;justify-content:center"><button type="button" class="btn btn-primary" data-action="reload-library">↻ 刷新题库</button><button type="button" class="btn btn-ghost" data-action="switch-view" data-view="qa">💬 去答疑中心</button><a class="btn btn-ghost" href="/">← 返回白板</a></div>'
      + errHtml
      + '</div>';
  }

  function renderNotFound(id) {
    const contentEl = $('#content');
    if (!contentEl) return;
    contentEl.innerHTML = '<div class="item-view">'
      + emptyStateHtml('🔍', '未找到学习条目', '条目「' + String(id || '') + '」不在当前题库中，可能尚未生成或 id 有误。可以回到列表选择其他内容。',
        '<button type="button" class="btn btn-primary" data-action="switch-view" data-view="library">返回题库学习</button>'
        + '<button type="button" class="btn btn-ghost" data-action="reload-library">↻ 刷新题库</button>', true)
      + '</div>';
  }

  async function openItem(id, opts) {
    const options = opts || {};
    const itemId = String(id || '').trim();
    if (!itemId) return null;
    const summary = S.itemsById[itemId];
    if (!summary) {
      toast('未找到学习条目：' + itemId, 'error');
      if (!S.currentId && !S.currentItem) renderNotFound(itemId);
      return null;
    }
    if (S.view !== 'library') {
      S.view = 'library';
      renderViewChrome();
    }
    S.pendingItem = itemId;
    const defaultTab = defaultTabFor(summary.category);
    const wantedTab = normalizeContentTab(summary.category, options.tab) || defaultTab;
    const sameLoaded = S.currentId === itemId && S.currentItem && S.currentItem.id === itemId && S.itemCache[itemId];

    S.currentId = itemId;
    S.currentTab = wantedTab;
    saveLastItem(itemId);

    if (sameLoaded && !options.force) {
      S.currentItem = S.itemCache[itemId];
      syncUrl();
      renderSidebarActive(true);
      renderItem(S.currentItem);
      scrollMainTop();
      closeSidebar();
      return S.currentItem;
    }

    // 切换题目：重置题目级临时状态
    S.currentItem = null;
    S.practice = { result: null, lastError: false, lastMode: null, busyBtn: null, busyOther: null };
    S.vlmReveal = true;
    S.codeSource = preferredCodeSource(summary);
    S.itemError = null;
    syncUrl();
    renderSidebarActive(true);
    renderItemLoading(summary);
    closeSidebar();
    scrollMainTop();

    const token = ++S.loadSeq;
    try {
      const detail = await api('/api/learn/item/' + encodeURIComponent(itemId));
      if (token !== S.loadSeq || S.currentId !== itemId) return null;
      S.itemCache[itemId] = detail;
      if (detail.progress) {
        updateProgressLocal(itemId, detail.progress);
        refreshItemMarks(itemId);
        renderTopStats();
      }
      S.currentItem = detail;
      renderItem(detail);
      scrollMainTop();
      return detail;
    } catch (err) {
      if (token !== S.loadSeq || S.currentId !== itemId) return null;
      const message = err && err.message ? err.message : String(err);
      S.itemError = { id: itemId, message: message };
      recordError('加载条目 ' + itemId + ' 失败：' + message, 'item');
      renderItemError(summary, message);
      toast('加载条目失败：' + message, 'error');
      return null;
    }
  }

  /* ==========================================================================
   * 8. Hot 100 练习（Monaco 零补全 + 运行测试）
   * ======================================================================== */

  let monacoPromise = null;

  function ensureMonaco() {
    if (S.monaco) return Promise.resolve(S.monaco);
    if (monacoPromise) return monacoPromise;
    monacoPromise = (async function () {
      if (typeof window.require !== 'function') throw new Error('Monaco AMD loader（/vendor/monaco/vs/loader.js）未加载');
      window.MonacoEnvironment = window.MonacoEnvironment || {};
      window.MonacoEnvironment.getWorkerUrl = function () { return '/vendor/monaco/vs/base/worker/workerMain.js'; };
      window.require.config({ paths: { vs: '/vendor/monaco/vs' } });
      await new Promise(function (resolve, reject) {
        window.require(['vs/editor/editor.main'], resolve, function (err) {
          reject(new Error('Monaco editor.main 模块加载失败：' + ((err && err.message) || err)));
        });
      });
      const monaco = window.monaco;
      if (!monaco || !monaco.editor) throw new Error('Monaco 全局对象缺失');
      try { monaco.editor.setTheme('vs-dark'); } catch (_err) { /* ignore */ }
      S.monaco = monaco;
      S.monacoError = null;
      window.__hclkLearnMonaco = monaco;
      document.body.setAttribute('data-monaco-ready', '1');
      flushPendingCode();
      return monaco;
    })().catch(function (err) {
      monacoPromise = null;
      S.monacoError = err && err.message ? err.message : String(err);
      document.body.setAttribute('data-monaco-ready', 'error');
      throw err;
    });
    return monacoPromise;
  }

  function initMonacoLazy() {
    ensureMonaco().then(function () {
      // 若练习 tab 已用 textarea 兜底渲染，升级为 Monaco（保留已输入内容）
      const ta = document.getElementById('practiceEditorFallback');
      if (ta && S.currentItem && S.currentTab === 'practice' && document.getElementById('practiceEditor')) {
        S.upgradeCode = ta.value;
      }
      if (S.currentItem && S.currentItem.category === 'hot100' && S.currentTab === 'practice' && document.getElementById('practiceEditor')) {
        mountPracticeEditor(S.currentItem);
      }
    }).catch(function (err) {
      const message = err && err.message ? err.message : String(err);
      recordError('Monaco 载入失败：' + message, 'monaco');
      if (S.currentItem && S.currentTab === 'practice' && document.getElementById('practiceEditor')) {
        updatePracticeStatus('Monaco 不可用，已降级为纯文本编辑器（仍零补全）', 'bad');
      }
      toast('Monaco 载入失败，代码高亮/编辑器已降级为纯文本：' + message, 'warn', 7000);
    });
  }

  function disposePracticeEditor() {
    if (S.editor) {
      try { S.editor.dispose(); } catch (_err) { /* ignore */ }
      S.editor = null;
    }
    S.editorFallbackEl = null;
    S.editorItemId = null;
  }

  function draftTemplateFor(detail) {
    const core = (detail && detail.core) || {};
    const method = core.method || 'solve';
    const params = Array.isArray(core.params) ? core.params.map(function (p) { return p.name; }).join(', ') : '*args, **kwargs';
    if (core.kind === 'ops' && core.className) {
      return '# TODO: 实现 class ' + core.className + ' 及其方法\n# 评测环境已预置 ListNode / TreeNode / Node 与常用标准库\n\nclass ' + core.className + ':\n    def __init__(self):\n        pass\n';
    }
    return '# TODO: 实现 ' + method + '(' + params + ')，返回结果\n# 评测环境已预置 ListNode / TreeNode / Node 与常用标准库\n\ndef ' + method + '(' + params + '):\n    pass\n';
  }

  function practiceInitialCode(detail) {
    if (S.upgradeCode !== null && S.upgradeCode !== undefined) {
      const v = S.upgradeCode;
      S.upgradeCode = null;
      return v;
    }
    const draft = lsGet(draftKey(detail.id));
    if (draft !== null && draft !== undefined && String(draft).length > 0) return String(draft);
    const starter = (detail.starter_py || '').trim();
    if (starter) return detail.starter_py;
    return draftTemplateFor(detail);
  }

  function scheduleDraftSave(id, code) {
    if (S.draftTimers[id]) clearTimeout(S.draftTimers[id]);
    S.draftTimers[id] = setTimeout(function () {
      delete S.draftTimers[id];
      lsSet(draftKey(id), String(code === null || code === undefined ? '' : code));
    }, 280);
  }

  function getPracticeCode() {
    if (S.editor) {
      try { return S.editor.getValue(); } catch (_err) { /* fallthrough */ }
    }
    if (S.editorFallbackEl) return S.editorFallbackEl.value;
    const ta = document.getElementById('practiceEditorFallback');
    if (ta) return ta.value;
    return '';
  }

  function setPracticeCode(code) {
    const text = String(code === null || code === undefined ? '' : code);
    if (S.editor) {
      try {
        S.editor.setValue(text);
        if (typeof S.editor.pushUndoStop === 'function') S.editor.pushUndoStop();
      } catch (_err) { /* ignore */ }
    } else if (S.editorFallbackEl) {
      S.editorFallbackEl.value = text;
    } else {
      const ta = document.getElementById('practiceEditorFallback');
      if (ta) ta.value = text;
    }
    if (S.editorItemId) lsSet(draftKey(S.editorItemId), text);
  }

  function updatePracticeStatus(text, kind) {
    const el = $('#practiceStatus');
    if (!el) return;
    el.className = 'practice-status' + (kind === 'ok' ? ' is-ok' : kind === 'bad' ? ' is-bad' : '');
    if (kind === 'loading') {
      el.innerHTML = '<span class="spinner spinner-sm" aria-hidden="true"></span> ' + esc(text || '');
    } else {
      el.textContent = String(text || '');
    }
  }

  function mountPracticeEditor(detail) {
    const host = document.getElementById('practiceEditor');
    if (!host || !detail) return;
    const initial = practiceInitialCode(detail);
    disposePracticeEditor();
    if (S.monaco) {
      try {
        const editor = S.monaco.editor.create(host, Object.assign({}, PRACTICE_EDITOR_OPTIONS, { value: initial }));
        S.editor = editor;
        S.editorItemId = detail.id;
        S.editorError = null;
        // 零补全：Ctrl/Cmd+Space 吞掉；Ctrl/Cmd+Enter 运行测试
        try {
          editor.addCommand(S.monaco.KeyMod.CtrlCmd | S.monaco.KeyCode.Space, function () { /* 零补全：什么都不做 */ });
          editor.addCommand(S.monaco.KeyMod.CtrlCmd | S.monaco.KeyCode.Enter, function () { runPractice('candidate'); });
        } catch (_err) { /* ignore */ }
        editor.onDidChangeModelContent(function () { scheduleDraftSave(detail.id, getPracticeCode()); });
        updatePracticeStatus('Monaco 就绪 · 零补全 / 无参数提示 / 无悬停文档 / Ctrl+Space 已禁用', 'ok');
        return;
      } catch (err) {
        S.editorError = err && err.message ? err.message : String(err);
        recordError('Monaco 编辑器创建失败：' + S.editorError, 'monaco');
        disposePracticeEditor();
      }
    }
    // 降级：纯文本 textarea（仍无任何补全）
    host.innerHTML = '';
    const area = document.createElement('textarea');
    area.className = 'editor-fallback';
    area.id = 'practiceEditorFallback';
    area.spellcheck = false;
    area.setAttribute('aria-label', 'Python 练习代码编辑器（Monaco 降级 / 载入中）');
    area.value = initial;
    area.addEventListener('input', function () { scheduleDraftSave(detail.id, area.value); });
    host.appendChild(area);
    S.editorFallbackEl = area;
    S.editorItemId = detail.id;
    updatePracticeStatus(S.monacoError ? 'Monaco 不可用，已降级为纯文本编辑器（仍零补全）' : 'Monaco 载入中… 已先使用纯文本编辑器', S.monacoError ? 'bad' : '');
  }

  function setPracticeBusy(busy, mode) {
    const runBtn = $('#btnRunCandidate');
    const refBtn = $('#btnRunReference');
    if (busy) {
      S.practice.busyBtn = mode === 'reference' ? refBtn : runBtn;
      S.practice.busyOther = mode === 'reference' ? runBtn : refBtn;
      if (S.practice.busyBtn) setBtnLoading(S.practice.busyBtn, true, mode === 'reference' ? '运行参考解…' : '运行测试…');
      if (S.practice.busyOther) S.practice.busyOther.disabled = true;
    } else {
      if (S.practice.busyBtn) setBtnLoading(S.practice.busyBtn, false);
      if (S.practice.busyOther) S.practice.busyOther.disabled = false;
      S.practice.busyBtn = null;
      S.practice.busyOther = null;
    }
  }

  function editorAudit() {
    const report = {
      monacoReady: !!S.monaco,
      monacoError: S.monacoError || null,
      mode: S.editor ? 'monaco' : (S.editorFallbackEl ? 'fallback' : 'none'),
      itemId: S.editorItemId || null,
      configured: {},
      live: {},
      liveSource: null,
      zeroAiCompliant: false
    };
    AUDIT_OPTION_IDS.forEach(function (id) {
      report.configured[id] = PRACTICE_EDITOR_OPTIONS[id];
    });
    if (S.editor) {
      // Monaco 0.52 的 getOptions().get(id) 需要数字枚举 id；这里优先用 getRawOptions()
      // 读取编辑器实际生效的选项值（与白板同样的验证目标），失败再退回 getOptions()。
      let raw = null;
      try {
        if (typeof S.editor.getRawOptions === 'function') raw = S.editor.getRawOptions();
      } catch (_err) { raw = null; }
      if (raw && typeof raw === 'object') {
        report.liveSource = 'getRawOptions';
        AUDIT_OPTION_IDS.forEach(function (id) {
          if (Object.prototype.hasOwnProperty.call(raw, id)) {
            let value = raw[id];
            if (id === 'quickSuggestions' && value && typeof value === 'object') value = Object.assign({}, value);
            report.live[id] = value;
          } else {
            report.live[id] = 'unavailable';
          }
        });
      } else {
        report.liveSource = 'getOptions';
        let options = null;
        try { options = S.editor.getOptions(); } catch (_err) { options = null; }
        AUDIT_OPTION_IDS.forEach(function (id) {
          try {
            report.live[id] = options && typeof options.get === 'function' ? options.get(id) : 'unavailable';
          } catch (_err) {
            report.live[id] = 'unavailable';
          }
        });
      }
      const live = report.live || {};
      const qs = live.quickSuggestions;
      const qsOff = qs === false || (!!qs && typeof qs === 'object' && qs.comments === 'off' && qs.strings === 'off' && qs.other === 'off');
      const enabledOff = function (value) {
        if (value === false || value === 'off') return true;
        if (value && typeof value === 'object') return value.enabled === false || value.enabled === 'off';
        return false;
      };
      report.zeroAiCompliant = !!(
        qsOff
        && live.suggestOnTriggerCharacters === false
        && enabledOff(live.parameterHints)
        && live.wordBasedSuggestions === 'off'
        && enabledOff(live.inlineSuggest)
        && live.snippetSuggestions === 'none'
        && live.acceptSuggestionOnEnter === 'off'
        && live.acceptSuggestionOnCommitCharacter === false
        && enabledOff(live.hover)
        && enabledOff(live.lightbulb)
        && live.codeLens === false
        && live.formatOnType === false
        && live.formatOnPaste === false
        && live.tabCompletion === 'off'
        && enabledOff(live.inlayHints)
        && !!live.suggest && live.suggest.showWords === false && live.suggest.showSnippets === false && live.suggest.preview === false
      );
    }
    return report;
  }

  function focusPracticeEditor() {
    if (S.editor) {
      try { S.editor.focus(); return; } catch (_err) { /* ignore */ }
    }
    const ta = document.getElementById('practiceEditorFallback');
    if (ta) ta.focus();
  }

  async function runPractice(mode) {
    const runMode = mode === 'reference' ? 'reference' : 'candidate';
    const detail = S.currentItem;
    if (!detail || detail.category !== 'hot100') {
      toast('当前条目不是 Hot 100 练习题，无法运行测试', 'warn');
      return null;
    }
    if (S.running) {
      toast('上一次运行尚未结束，请稍候…', 'info', 1600);
      return null;
    }
    const body = { problem_id: detail.id };
    if (runMode === 'reference') {
      body.mode = 'reference';
    } else {
      const code = getPracticeCode();
      if (!code || !code.trim()) {
        toast('请先编写代码，再运行测试', 'warn');
        focusPracticeEditor();
        return null;
      }
      body.mode = 'candidate';
      body.code = code;
    }
    S.running = true;
    S.practice.lastError = false;
    S.practice.lastMode = runMode;
    setPracticeBusy(true, runMode);
    updatePracticeStatus(runMode === 'reference' ? '正在运行参考解（本地子进程）…' : '正在运行测试（本地子进程，逐用例评测）…', 'loading');
    try {
      const result = await api('/api/learn/run', { method: 'POST', body: body });
      if (S.currentItem && S.currentItem.id === detail.id) {
        S.practice.result = result;
        renderPracticeResult(result);
      }
      if (result && result.verdict === 'PASSED') {
        toast(runMode === 'reference' ? '参考解全部通过 ✔（' + result.passed_count + '/' + result.total + '）' : '全部用例通过 ✔（' + result.passed_count + '/' + result.total + '）', 'success');
      } else {
        const verdict = (result && result.verdict) || 'UNKNOWN';
        toast('运行完成：' + verdict + (result && typeof result.passed_count === 'number' ? '（' + result.passed_count + '/' + result.total + '）' : ''), verdict === 'WRONG_ANSWER' ? 'warn' : 'error');
      }
      return result;
    } catch (err) {
      const message = err && err.message ? err.message : String(err);
      S.practice.lastError = true;
      if (S.currentItem && S.currentItem.id === detail.id) renderPracticeError(message);
      toast('运行失败：' + message, 'error');
      return null;
    } finally {
      S.running = false;
      setPracticeBusy(false);
      updatePracticeStatus(S.practice.lastError ? '运行失败 · 请查看上方错误信息' : '就绪 · 修改代码后可再次运行', S.practice.lastError ? 'bad' : 'ok');
    }
  }

  function renderPracticeResult(result) {
    const host = $('#practiceResult');
    if (!host) return;
    host.innerHTML = practiceResultHtml(result);
    enhanceAll(host);
  }

  function renderPracticeError(message) {
    const host = $('#practiceResult');
    if (!host) return;
    host.innerHTML = '<div class="result-card verdict-fail">'
      + '<div class="result-head"><span class="verdict verdict-fail">✘ 请求失败</span><span class="result-title">后端未返回运行结果</span></div>'
      + '<div class="error-summary">' + esc(String(message || '未知错误')) + '</div>'
      + '<div class="result-empty">请确认本地服务正在运行（POST /api/learn/run），或检查题目资产是否就绪后重试。</div>'
      + '</div>';
  }

  function practiceResultHtml(result) {
    if (!result || typeof result !== 'object') {
      return '<div class="result-empty">运行器返回了空结果，请稍后重试。</div>';
    }
    const verdictKey = String(result.verdict || 'UNKNOWN').toUpperCase();
    const meta = VERDICT_META[verdictKey] || { cls: 'warn', icon: '⚠', label: verdictKey, title: '运行结果' };
    const total = Number(result.total || 0);
    const passedCount = Number(result.passed_count || 0);
    const modeLabel = result.mode === 'reference' ? '参考解' : '候选代码';
    const cases = Array.isArray(result.cases) ? result.cases : [];
    let html = '<div class="result-card verdict-' + meta.cls + '">';
    html += '<div class="result-head">'
      + '<span class="verdict verdict-' + meta.cls + '">' + esc(meta.icon + ' ' + meta.label) + '</span>'
      + '<span class="result-title">' + esc(meta.title) + '</span>'
      + '<span class="result-meta">'
      + '<span>通过 <b>' + passedCount + ' / ' + total + '</b> 用例</span><span class="meta-sep">·</span>'
      + '<span>耗时 <b>' + esc(fmtMs(result.elapsed_ms)) + '</b></span><span class="meta-sep">·</span>'
      + '<span>模式：<b>' + esc(modeLabel) + '</b></span><span class="meta-sep">·</span>'
      + '<span>题目：<b>' + esc(result.problem_id || '—') + '</b></span>'
      + '</span></div>';
    if (result.error_summary) {
      html += '<div class="error-summary">' + esc(String(result.error_summary)) + '</div>';
    }
    if (!cases.length) {
      html += '<div class="result-empty">运行器没有返回逐用例结果（verdict=' + esc(verdictKey) + '）。请检查题目资产或稍后重试。</div>';
    } else {
      let firstFailSeen = false;
      const rows = cases.map(function (c, i) {
        const index = c && c.index !== undefined && c.index !== null ? c.index : i;
        const passed = !!(c && c.passed);
        const isFirstFail = !passed && !firstFailSeen;
        if (!passed) firstFailSeen = true;
        const statusText = passed ? '✔ 通过' : (isFirstFail ? '✘ 失败 · 首个失败' : '✘ 失败');
        const input = c && c.input !== undefined && c.input !== null ? String(c.input) : '—';
        const expected = c && c.expected !== undefined && c.expected !== null ? String(c.expected) : '—';
        const actual = c && c.actual !== undefined && c.actual !== null ? String(c.actual) : '—';
        const errorText = c && c.error !== undefined && c.error !== null ? String(c.error) : '';
        return '<tr class="case-row' + (passed ? '' : ' case-row-fail') + '">'
          + '<td class="c-idx">#' + esc(String(index)) + '</td>'
          + '<td class="c-status ' + (passed ? 'case-ok' : 'case-fail') + '">' + esc(statusText) + '</td>'
          + '<td><pre class="case-pre">' + esc(input) + '</pre></td>'
          + '<td><pre class="case-pre">' + esc(expected) + '</pre></td>'
          + '<td><pre class="case-pre">' + esc(actual) + '</pre></td>'
          + '<td>' + (errorText ? '<div class="c-err">' + esc(errorText) + '</div>' : '<span class="muted">—</span>') + '</td>'
          + '</tr>';
      }).join('');
      html += '<div class="cases-table-wrap"><table class="cases-table"><thead><tr><th>#</th><th>状态</th><th>输入</th><th>期望</th><th>实际</th><th>错误</th></tr></thead><tbody>' + rows + '</tbody></table></div>';
    }
    html += '</div>';
    return html;
  }

  function resetPracticeStarter() {
    const detail = S.currentItem;
    if (!detail || detail.category !== 'hot100') return;
    const starter = (detail.starter_py || '').trim() ? detail.starter_py : draftTemplateFor(detail);
    setPracticeCode(starter);
    lsRemove(draftKey(detail.id));
    toast('已重置为空白模板（草稿已清空）', 'success');
    focusPracticeEditor();
  }

  function fillPracticeReference() {
    const detail = S.currentItem;
    if (!detail || detail.category !== 'hot100') return;
    const ref = (detail.solution_py || '').trim();
    if (!ref) { toast('该题暂无参考解可填入', 'warn'); return; }
    setPracticeCode(detail.solution_py);
    toast('已填入参考解（学习模式允许对照；白板手撕时会锁定）', 'success');
    focusPracticeEditor();
    updatePracticeStatus('已填入参考解 · 可直接点「运行测试」验证', 'ok');
  }

  /* ==========================================================================
   * 9. 答疑中心
   * ======================================================================== */

  function qaCatTitle(key) {
    const found = (S.qa.categories || S.qaCategories || []).find(function (c) { return c.key === key; });
    if (found && found.title) return found.title;
    return QA_CATEGORY_FALLBACK[key] || key || '答疑';
  }

  function qaCatClass(category) {
    const c = String(category || '');
    if (c === 'vlm' || c === 'kernel' || c === 'hot100' || c === 'general') return 'cat-' + c;
    return '';
  }

  function findQa(id) {
    if (!id) return null;
    if (S.qa.byId && S.qa.byId[id]) return S.qa.byId[id];
    return (S.qa.items || []).find(function (q) { return q.id === id; }) || null;
  }

  function qaExtraHtml(qa) {
    const src = qa.source || {};
    const itemId = src.item_id || '';
    const known = itemId && S.itemsById[itemId];
    const isGeneral = qa.category === 'general' || src.item_category === 'general';
    let html = '';
    if (qa.answer) html += '<div class="qa-answer md-body" data-md-root>' + renderMarkdown(String(qa.answer)) + '</div>';
    else html += '<div class="ask-empty">这条答疑暂无答案正文。</div>';
    const followUps = Array.isArray(qa.follow_ups) ? qa.follow_ups : [];
    if (followUps.length) {
      html += '<div class="qa-followups">' + followUps.map(function (f, i) {
        return '<details class="fold-card"><summary><span class="fold-caret" aria-hidden="true">▸</span><span class="fold-head"><span class="fold-title">追问 ' + (i + 1) + '：' + esc(String(f.question || '')) + '</span></span></summary><div class="fold-body"><div class="md-body" data-md-root>' + renderMarkdown(String(f.answer || '')) + '</div></div></details>';
      }).join('') + '</div>';
    }
    html += '<div class="qa-actions">';
    if (known) {
      html += '<button type="button" class="btn btn-ghost btn-xs" data-action="open-item" data-item-id="' + esc(itemId) + '">📖 ' + (isGeneral ? '查看关联条目' : '查看原题') + ' ' + esc(itemId) + '</button>';
    }
    html += '<button type="button" class="btn btn-ghost btn-xs" data-action="qa-read" data-qa-id="' + esc(qa.id) + '">📖 在右侧阅读全文</button>';
    if (isHttpUrl(src.url)) html += '<a class="qa-src-link" href="' + esc(src.url) + '" target="_blank" rel="noopener noreferrer">来源链接 ↗</a>';
    html += '</div>';
    return html;
  }

  function qaCardHtml(qa) {
    const open = !!S.qa.expanded[qa.id];
    const reading = S.qa.activeId === qa.id;
    const src = qa.source || {};
    const srcLabel = src.label || (src.item_id ? String(src.item_id) : '');
    let meta = '<span class="qa-cat-badge ' + qaCatClass(qa.category) + '">' + esc(qa.category_label || qaCatTitle(qa.category)) + '</span>';
    if (qa.difficulty) meta += diffHtml(qa.difficulty);
    (Array.isArray(qa.tags) ? qa.tags : []).slice(0, 2).forEach(function (t) { meta += '<span class="tag">' + esc(String(t)) + '</span>'; });
    if (srcLabel) meta += '<span class="qa-src-label">' + esc(truncate(srcLabel, 22)) + '</span>';
    return '<article class="qa-card' + (open ? ' is-open' : '') + (reading ? ' is-reading' : '') + '" data-qa-id="' + esc(qa.id) + '">'
      + '<button type="button" class="qa-q" data-action="qa-toggle" data-qa-id="' + esc(qa.id) + '" aria-expanded="' + (open ? 'true' : 'false') + '">'
      + '<span class="qa-q-text">' + esc(qa.question || '') + '</span>'
      + '<span class="qa-caret" aria-hidden="true">▸</span>'
      + '</button>'
      + '<div class="qa-meta">' + meta + '</div>'
      + (open ? '<div class="qa-extra">' + qaExtraHtml(qa) + '</div>' : '')
      + '</article>';
  }

  function renderQaCats() {
    const host = $('#qaCatRow');
    if (!host) return;
    const cats = (S.qa.categories && S.qa.categories.length) ? S.qa.categories : S.qaCategories;
    if (!cats || !cats.length) { host.innerHTML = ''; return; }
    host.innerHTML = cats.map(function (c) {
      const on = S.qa.category === c.key;
      return '<button type="button" class="qa-chip' + (on ? ' is-active' : '') + '" data-action="set-qa-cat" data-qa-cat="' + esc(c.key) + '" aria-pressed="' + (on ? 'true' : 'false') + '" title="' + esc(c.title || c.key) + '">'
        + esc(c.title || c.key) + ' <span class="chip-n">' + Number(c.count || 0) + '</span></button>';
    }).join('');
  }

  function renderAskExamples() {
    const host = $('#askExamples');
    if (!host) return;
    host.innerHTML = ASK_EXAMPLES.map(function (q) {
      return '<button type="button" class="ask-example" data-action="ask-example" data-q="' + esc(q) + '">' + esc(q) + '</button>';
    }).join('');
  }

  function renderAskResults() {
    const host = $('#askResults');
    if (!host) return;
    const ask = S.qa.ask;
    if (!ask) { host.innerHTML = ''; return; }
    if (ask.loading) {
      host.innerHTML = '<div class="ask-results-head"><span class="spinner spinner-sm" aria-hidden="true"></span> 正在检索「' + esc(truncate(ask.query, 20)) + '」…</div>';
      return;
    }
    if (ask.error) {
      host.innerHTML = '<div class="ask-results-head">🔎 检索「' + esc(truncate(ask.query, 20)) + '」<button type="button" class="ask-clear-btn" data-action="ask-clear">清空</button></div>'
        + '<div class="ask-empty">检索失败：' + esc(ask.error) + '。请确认服务正在运行后重试。</div>';
      return;
    }
    const results = Array.isArray(ask.results) ? ask.results : [];
    let html = '<div class="ask-results-head">🔎 检索「<b>' + esc(truncate(ask.query, 20)) + '</b>」· 命中 <b>' + results.length + '</b> 条<button type="button" class="ask-clear-btn" data-action="ask-clear">清空</button></div>';
    if (!results.length) {
      html += '<div class="ask-empty">知识库中没有找到相关片段。换个更具体的关键词（如「GQA」「KV Cache」「四重门禁」），或到「题库学习」里直接浏览。</div>';
      host.innerHTML = html;
      return;
    }
    html += results.map(function (r) {
      const itemId = r.item_id || '';
      const itemTitle = r.item_title || r.heading || '知识库片段';
      const jumpable = !!(itemId || r.item_url);
      const titleHtml = jumpable
        ? '<button type="button" class="ask-result-title" data-action="open-item" data-item-id="' + esc(itemId) + '" data-url="' + esc(r.item_url || '') + '">' + esc(itemTitle) + '</button>'
        : '<div class="ask-result-title">' + esc(itemTitle) + '</div>';
      return '<article class="ask-result">'
        + '<div class="ask-result-top"><span class="qa-cat-badge ' + qaCatClass(r.item_category) + '">' + esc(r.item_category_label || qaCatTitle(r.item_category)) + '</span><span class="ask-score mono">score ' + esc(String(r.score === undefined || r.score === null ? '—' : r.score)) + '</span></div>'
        + titleHtml
        + (r.heading ? '<div class="ask-result-heading">§ ' + esc(String(r.heading)) + '</div>' : '')
        + '<div class="ask-result-snippet">' + highlightText(r.snippet || '', ask.query) + '</div>'
        + '<div class="ask-result-foot">' + (jumpable ? '<button type="button" class="ask-jump" data-action="open-item" data-item-id="' + esc(itemId) + '" data-url="' + esc(r.item_url || '') + '">查看原文 →</button>' : '') + '</div>'
        + '</article>';
    }).join('');
    host.innerHTML = html;
  }

  function renderQaList() {
    const listEl = $('#qaList');
    const headEl = $('#qaListHead');
    if (!listEl || !headEl) return;
    const qa = S.qa;
    const items = Array.isArray(qa.items) ? qa.items : [];
    if (!qa.loaded && qa.loading) {
      headEl.innerHTML = '正在加载答疑…';
      listEl.innerHTML = '<div class="loading-state"><span class="spinner" aria-hidden="true"></span><span>正在加载答疑数据…</span></div>';
      return;
    }
    if (qa.error && !items.length) {
      headEl.innerHTML = '答疑加载失败';
      listEl.innerHTML = '<div class="empty-state"><div class="empty-icon" aria-hidden="true">⚠</div><div class="empty-title">答疑数据加载失败</div><div class="empty-desc">' + esc(qa.error) + '</div><button type="button" class="btn btn-ghost btn-sm" data-action="qa-reload">重新加载</button></div>';
      return;
    }
    const visible = Math.max(1, Number(qa.visible) || 30);
    const shown = items.slice(0, visible);
    let head = '共 <b>' + Number(qa.total || items.length || 0) + '</b> 条';
    if (Number(qa.total || 0) > items.length) head += ' · 已加载 ' + items.length + ' 条';
    if (qa.query) head += ' · 搜索「' + esc(truncate(qa.query, 16)) + '」';
    if (qa.category !== 'all') head += ' · ' + esc(qaCatTitle(qa.category));
    if (shown.length < items.length) head += ' · 已显示 ' + shown.length;
    if (qa.loading && items.length) head += ' · <span class="head-warn">检索中…</span>';
    headEl.innerHTML = head;
    if (!items.length) {
      listEl.innerHTML = emptyStateHtml('💬',
        qa.query ? '没有找到相关答疑' : '暂无答疑数据',
        qa.query ? '换个关键词，或清空搜索重新浏览；也可以在左侧用知识库检索。' : '答疑数据可能仍在生成中，稍后点击「↻ 刷新题库」重试。',
        qa.query ? '<button type="button" class="btn btn-ghost btn-sm" data-action="clear-qa-search">清空搜索与分类</button>' : '<button type="button" class="btn btn-ghost btn-sm" data-action="reload-library">↻ 刷新题库</button>');
      return;
    }
    listEl.innerHTML = shown.map(qaCardHtml).join('')
      + (shown.length < items.length ? '<button type="button" class="qa-more" data-action="qa-more">加载更多（还有 ' + (items.length - shown.length) + ' 条）</button>' : '');
    enhanceAll(listEl);
  }

  function renderQaPanel() {
    renderQaCats();
    renderAskExamples();
    renderAskResults();
    renderQaList();
  }

  async function loadQa() {
    if (S.qa.loading && S.qa.loadingPromise) return S.qa.loadingPromise;
    S.qa.loading = true;
    S.qa.error = null;
    const seq = ++S.qa.seq;
    const q = S.qa.query.trim();
    const category = S.qa.category || 'all';
    renderQaPanel();
    if (S.view === 'qa') renderQaMain();
    const params = new URLSearchParams();
    if (q) params.set('q', q);
    params.set('category', category);
    params.set('limit', '1000');
    const promise = api('/api/learn/qa?' + params.toString()).then(function (data) {
      if (seq !== S.qa.seq) return;
      const items = Array.isArray(data.items) ? data.items : [];
      S.qa.loading = false;
      S.qa.loadingPromise = null;
      S.qa.loaded = true;
      S.qa.items = items;
      S.qa.byId = {};
      items.forEach(function (item) { S.qa.byId[item.id] = item; });
      S.qa.total = Number(data.total !== undefined && data.total !== null ? data.total : items.length);
      if (Array.isArray(data.categories) && data.categories.length) {
        S.qa.categories = data.categories;
        S.qaCategories = data.categories;
      }
      S.qa.visible = 30;
      S.qa.error = null;
      renderQaPanel();
      if (S.view === 'qa') renderQaMain();
    }).catch(function (err) {
      if (seq !== S.qa.seq) return;
      S.qa.loading = false;
      S.qa.loadingPromise = null;
      S.qa.error = err && err.message ? err.message : String(err);
      S.qa.loaded = true;
      recordError('加载答疑失败：' + S.qa.error, 'qa');
      toast('加载答疑失败：' + S.qa.error, 'error');
      renderQaPanel();
      if (S.view === 'qa') renderQaMain();
    }).finally(function () {
      if (seq === S.qa.seq) {
        S.qa.loading = false;
        S.qa.loadingPromise = null;
      }
    });
    S.qa.loadingPromise = promise;
    return promise;
  }

  function setQaCategory(key) {
    const next = String(key || 'all');
    if (S.qa.category === next) return;
    S.qa.category = next;
    S.qa.visible = 30;
    S.qa.activeId = null;
    renderQaCats();
    loadQa();
  }

  function applyQaSearch(value, source) {
    const v = String(value === null || value === undefined ? '' : value);
    S.qa.query = v;
    const qaInput = $('#qaSearch');
    if (qaInput && source !== 'qa' && qaInput.value !== v) qaInput.value = v;
    const globalInput = $('#globalSearch');
    if (globalInput && source !== 'global' && globalInput.value !== v) globalInput.value = v;
    updateSearchClear();
    if (S.qa.searchTimer) clearTimeout(S.qa.searchTimer);
    S.qa.searchTimer = setTimeout(function () {
      S.qa.searchTimer = null;
      S.qa.visible = 30;
      S.qa.activeId = null;
      loadQa();
    }, 280);
  }

  function updateQaCardDom(card, qa) {
    const open = !!S.qa.expanded[qa.id];
    const reading = S.qa.activeId === qa.id;
    card.classList.toggle('is-open', open);
    card.classList.toggle('is-reading', reading);
    const btn = card.querySelector('.qa-q');
    if (btn) btn.setAttribute('aria-expanded', open ? 'true' : 'false');
    let extra = card.querySelector('.qa-extra');
    if (open) {
      if (!extra) {
        extra = document.createElement('div');
        extra.className = 'qa-extra';
        extra.innerHTML = qaExtraHtml(qa);
        card.appendChild(extra);
        enhanceAll(extra);
      }
    } else if (extra) {
      extra.parentNode.removeChild(extra);
    }
  }

  function syncQaCards() {
    $$('.qa-card[data-qa-id]').forEach(function (card) {
      const qa = findQa(card.dataset.qaId);
      if (qa) updateQaCardDom(card, qa);
    });
  }

  function qaToggle(id) {
    const qa = findQa(id);
    if (!qa) return;
    if (S.qa.expanded[id]) delete S.qa.expanded[id];
    else S.qa.expanded[id] = true;
    S.qa.activeId = id;
    syncQaCards();
    if (S.view === 'qa') renderQaMain();
    if (S.qa.expanded[id]) {
      scrollReadingIntoView();
      try { if (window.matchMedia && window.matchMedia('(max-width: 900px)').matches) closeSidebar(); } catch (_err) { /* ignore */ }
    }
  }

  function scrollReadingIntoView() {
    const el = document.querySelector('#qaReading .qa-read-card');
    if (!el || typeof el.scrollIntoView !== 'function') return;
    try { el.scrollIntoView({ block: 'start', behavior: 'auto' }); } catch (_err) { /* ignore */ }
  }

  function openQaReading(id, opts) {
    const options = opts || {};
    const qa = findQa(id);
    if (!qa) return;
    if (S.view !== 'qa') {
      S.view = 'qa';
      renderViewChrome();
    }
    S.qa.expanded[id] = true;
    S.qa.activeId = id;
    syncQaCards();
    renderQaMain();
    if (options.revealSidebar) {
      const card = document.querySelector('.qa-card[data-qa-id="' + id + '"]');
      if (card && typeof card.scrollIntoView === 'function') {
        try { card.scrollIntoView({ block: 'nearest' }); } catch (_err) { /* ignore */ }
      }
    }
    if (options.scroll) scrollReadingIntoView();
    closeSidebar();
  }

  function askGuideHtml(compact) {
    const chips = ASK_EXAMPLES.map(function (q) {
      return '<button type="button" class="ask-example" data-action="ask-example" data-q="' + esc(q) + '">' + esc(q) + '</button>';
    }).join('');
    if (compact) return chips;
    return '<div class="card"><div class="sec-title">🔎 知识库检索怎么用 <span class="sec-sub">本地全文检索 · 离线可用</span></div>'
      + '<p class="view-sub" style="margin:0 0 8px">在左侧「知识库检索」里输入自然语言问题，系统会在 24 题教学讲义、Hot 100 题解、VLM 面试题、专题讲义与答疑中定位最相关的片段，并给出原文跳转。也可以直接点下面的示例试试：</p>'
      + '<div class="qa-guide">' + chips + '</div></div>';
  }

  function renderAskMainHtml() {
    const ask = S.qa.ask;
    if (!ask) return askGuideHtml(false);
    if (ask.loading) {
      return '<div class="card"><div class="loading-state" style="padding:18px 8px"><span class="spinner" aria-hidden="true"></span><span>正在检索知识库「' + esc(ask.query) + '」…</span></div></div>';
    }
    if (ask.error) {
      return '<div class="notice notice-warn"><div class="notice-title">⚠ 知识库检索失败</div><p class="notice-desc">' + esc(ask.error) + '</p><div class="notice-actions"><button type="button" class="btn btn-ghost btn-sm" data-action="ask-example" data-q="' + esc(ask.query) + '">重试</button><button type="button" class="btn btn-ghost btn-sm" data-action="ask-clear">清空检索</button></div></div>';
    }
    const results = Array.isArray(ask.results) ? ask.results : [];
    let html = '<div class="ask-main-head"><h2>🔎 知识库检索结果</h2><span class="ask-main-q">「' + esc(ask.query) + '」</span><span class="ask-main-count">命中 ' + results.length + ' 个片段</span><button type="button" class="btn btn-ghost btn-xs" data-action="ask-clear" style="margin-left:auto">清空检索</button></div>';
    if (!results.length) {
      html += '<div class="card"><div class="sec-title">没有找到相关片段</div><p class="view-sub" style="margin:0 0 8px">知识库偏向技术关键词检索，试试更短、更具体的词（例如「GQA」「KV Cache」「四重门禁」），或直接点下面的示例：</p><div class="qa-guide">' + askGuideHtml(true) + '</div></div>';
      return html;
    }
    html += '<div class="ask-main-list">' + results.map(function (r) {
      const itemId = r.item_id || '';
      const itemTitle = r.item_title || r.heading || '知识库片段';
      const jumpable = !!(itemId || r.item_url);
      const titleHtml = jumpable
        ? '<button type="button" class="ask-main-title" data-action="open-item" data-item-id="' + esc(itemId) + '" data-url="' + esc(r.item_url || '') + '">' + esc(itemTitle) + '</button>'
        : '<span class="ask-main-title">' + esc(itemTitle) + '</span>';
      return '<article class="ask-main-card">'
        + '<div class="ask-main-card-top"><span class="qa-cat-badge ' + qaCatClass(r.item_category) + '">' + esc(r.item_category_label || qaCatTitle(r.item_category)) + '</span>'
        + (itemId ? '<span class="related-id">' + esc(itemId) + '</span>' : '')
        + (r.heading ? '<span class="ask-main-heading">§ ' + esc(String(r.heading)) + '</span>' : '')
        + '</div>'
        + titleHtml
        + '<div class="ask-main-snippet">' + highlightText(r.snippet || '', ask.query) + '</div>'
        + '<div class="ask-main-foot"><span class="ask-score mono">score ' + esc(String(r.score === undefined || r.score === null ? '—' : r.score)) + '</span>'
        + (jumpable ? '<button type="button" class="btn btn-ghost btn-xs" data-action="open-item" data-item-id="' + esc(itemId) + '" data-url="' + esc(r.item_url || '') + '">查看原文 →</button>' : '')
        + '</div></article>';
    }).join('') + '</div>';
    return html;
  }

  function qaReadCardHtml(qa) {
    const src = qa.source || {};
    const itemId = src.item_id || '';
    const known = itemId && S.itemsById[itemId];
    const isGeneral = qa.category === 'general' || src.item_category === 'general';
    const followUps = Array.isArray(qa.follow_ups) ? qa.follow_ups : [];
    let meta = '<span class="qa-cat-badge ' + qaCatClass(qa.category) + '">' + esc(qa.category_label || qaCatTitle(qa.category)) + '</span>';
    if (qa.difficulty) meta += diffHtml(qa.difficulty);
    (Array.isArray(qa.tags) ? qa.tags : []).forEach(function (t) { meta += '<span class="tag">' + esc(String(t)) + '</span>'; });
    if (qa.id) meta += '<span class="muted mono" style="font-size:10px">' + esc(qa.id) + '</span>';
    let body = qa.answer
      ? '<div class="qa-read-body md-body" data-md-root>' + renderMarkdown(String(qa.answer)) + '</div>'
      : '<div class="qa-read-body"><div class="ask-empty">这条答疑暂无答案正文。</div></div>';
    let followHtml = '';
    if (followUps.length) {
      followHtml = '<div class="qa-followups" style="margin-top:10px">' + followUps.map(function (f, i) {
        return '<details class="fold-card"><summary><span class="fold-caret" aria-hidden="true">▸</span><span class="fold-head"><span class="fold-title">追问 ' + (i + 1) + '：' + esc(String(f.question || '')) + '</span><span class="fold-sub">点击展开参考答案</span></span></summary><div class="fold-body"><div class="md-body" data-md-root>' + renderMarkdown(String(f.answer || '')) + '</div></div></details>';
      }).join('') + '</div>';
    }
    let foot = '';
    if (known) foot += '<button type="button" class="btn btn-primary btn-sm" data-action="open-item" data-item-id="' + esc(itemId) + '">📖 ' + (isGeneral ? '查看关联条目' : '查看原题') + ' ' + esc(itemId) + '</button>';
    if (isHttpUrl(src.url)) foot += '<a class="btn btn-ghost btn-sm" href="' + esc(src.url) + '" target="_blank" rel="noopener noreferrer">来源链接 ↗</a>';
    foot += '<button type="button" class="btn btn-ghost btn-sm" data-action="write-note">✎ 记到我的笔记</button>';
    foot += '<span class="foot-note">' + esc(src.label || (src.item_title ? '来源：' + src.item_title : '来自本地答疑库')) + '</span>';
    return '<article class="qa-read-card">'
      + '<div class="qa-read-top"><div class="qa-read-top-left">' + meta + '</div><button type="button" class="qa-read-close" data-action="qa-close-reading" title="关闭阅读区，回到概览">✕ 关闭阅读</button></div>'
      + '<h2 class="qa-read-q">' + esc(qa.question || '') + '</h2>'
      + '<div class="qa-read-meta"><span>📚 ' + esc(qa.category_label || qaCatTitle(qa.category)) + '</span>' + (src.item_title ? '<span>· 关联：' + esc(src.item_title) + '</span>' : '') + '</div>'
      + body + followHtml
      + '<div class="qa-read-foot">' + foot + '</div>'
      + '</article>';
  }

  function renderQaFeaturedHtml() {
    const items = Array.isArray(S.qa.items) ? S.qa.items : [];
    if (!items.length) return '';
    const picks = [];
    const seen = {};
    function addFrom(cat, n) {
      items.filter(function (q) { return q.category === cat && !seen[q.id]; }).slice(0, n).forEach(function (q) {
        seen[q.id] = true;
        picks.push(q);
      });
    }
    addFrom('general', 2);
    addFrom('vlm', 2);
    addFrom('kernel', 2);
    addFrom('hot100', 2);
    if (picks.length < 8) {
      items.forEach(function (q) {
        if (picks.length < 8 && !seen[q.id]) { seen[q.id] = true; picks.push(q); }
      });
    }
    return '<div class="qa-featured-head"><h2 class="sec-title">✨ 精选答疑 <span class="sec-sub">从 ' + Number(S.qa.total || items.length) + ' 条答疑中挑选，点击在右侧阅读全文</span></h2>'
      + '<span class="muted" style="font-size:11px">也可以在左侧按分类 / 关键词筛选</span></div>'
      + '<div class="qa-featured-grid">' + picks.map(function (q) {
        const on = S.qa.activeId === q.id;
        return '<button type="button" class="featured-card' + (on ? ' is-reading' : '') + '" data-action="qa-select" data-qa-id="' + esc(q.id) + '">'
          + '<span class="featured-top"><span class="qa-cat-badge ' + qaCatClass(q.category) + '">' + esc(q.category_label || qaCatTitle(q.category)) + '</span>' + diffHtml(q.difficulty) + '</span>'
          + '<span class="featured-q">' + esc(q.question || '') + '</span>'
          + '<span class="featured-snippet">' + esc(truncate(stripMd(String(q.answer || '')), 110)) + '</span>'
          + '<span class="featured-go">阅读全文 →</span>'
          + '</button>';
      }).join('') + '</div>';
  }

  function renderQaMain() {
    if (S.view !== 'qa') return;
    const contentEl = $('#content');
    if (!contentEl) return;
    const qa = S.qa;
    const cats = (qa.categories && qa.categories.length) ? qa.categories : S.qaCategories;
    const total = Number((S.totals && S.totals.qa) || 0) || Number(qa.total || 0);
    const statCards = (cats || []).filter(function (c) { return c.key !== 'all'; }).map(function (c) {
      return '<div class="stat-card"><div class="stat-num">' + Number(c.count || 0) + '</div><div class="stat-label">' + esc(c.title || c.key) + '</div></div>';
    }).join('');
    const active = qa.activeId ? findQa(qa.activeId) : null;
    const loadingQa = !qa.loaded && qa.loading;
    const featuredHtml = loadingQa
      ? '<div class="loading-state"><span class="spinner" aria-hidden="true"></span><span>正在加载答疑数据…</span></div>'
      : renderQaFeaturedHtml();
    contentEl.innerHTML = '<section class="qa-main">'
      + '<header class="view-head"><h1 class="view-title">💬 答疑中心</h1><p class="view-sub">覆盖 VLM 面试题、手撕题防伪追问、Hot 100 题解追问与学习中心通用答疑。左侧可按分类 / 关键词筛选，或直接输入自然语言问题检索本地知识库；点击任意问题在右侧阅读全文。</p></header>'
      + '<div class="stat-grid is-auto"><div class="stat-card"><div class="stat-num is-accent">' + total + '</div><div class="stat-label">全部答疑</div></div>' + statCards + '</div>'
      + '<div id="qaAskMain" class="qa-ask-main">' + renderAskMainHtml() + '</div>'
      + '<div id="qaReading" class="qa-reading">' + (active ? qaReadCardHtml(active) : '') + '</div>'
      + '<div id="qaFeatured" class="qa-featured">' + featuredHtml + '</div>'
      + '</section>';
    enhanceAll(contentEl);
  }

  async function submitAsk(rawQuery) {
    let q = rawQuery;
    if (q === undefined || q === null) {
      const input = $('#askInput');
      q = input ? input.value : '';
    }
    q = String(q || '').trim();
    if (!q) {
      toast('请输入要检索的问题，例如：GQA 的 KV Cache 怎么算？', 'warn');
      const input = $('#askInput');
      if (input) input.focus();
      return null;
    }
    const input = $('#askInput');
    if (input && input.value !== q) input.value = q;
    const btn = $('#btnAsk');
    setBtnLoading(btn, true, '检索中…');
    S.qa.ask = { query: q, results: [], tips: '', loading: true, error: null };
    renderAskResults();
    if (S.view === 'qa') renderQaMain();
    const scrollBox = $('#qaScroll');
    if (scrollBox) { try { scrollBox.scrollTo({ top: 0, behavior: 'smooth' }); } catch (_err) { scrollBox.scrollTop = 0; } }
    try {
      const data = await api('/api/learn/ask?q=' + encodeURIComponent(q) + '&limit=6');
      S.qa.ask = {
        query: data.query || q,
        results: Array.isArray(data.results) ? data.results : [],
        tips: data.tips || '',
        loading: false,
        error: null
      };
      if (S.view === 'qa') {
        renderAskResults();
        renderQaMain();
      }
      if (!S.qa.ask.results.length) toast('知识库中没有找到相关片段，换个关键词试试', 'warn');
      return S.qa.ask;
    } catch (err) {
      const message = err && err.message ? err.message : String(err);
      S.qa.ask = { query: q, results: [], tips: '', loading: false, error: message };
      if (S.view === 'qa') {
        renderAskResults();
        renderQaMain();
      }
      toast('知识库检索失败：' + message, 'error');
      return null;
    } finally {
      setBtnLoading(btn, false);
    }
  }

  function clearAsk() {
    S.qa.ask = null;
    const input = $('#askInput');
    if (input) input.value = '';
    renderAskResults();
    if (S.view === 'qa') renderQaMain();
  }

  function closeQaReading() {
    S.qa.activeId = null;
    syncQaCards();
    if (S.view === 'qa') renderQaMain();
  }

  /* ==========================================================================
   * 10. 我的笔记
   * ======================================================================== */

  function updateNotesCount() {
    const el = $('#notesCount');
    if (!el) return;
    if (S.notesLoaded) el.textContent = String(S.notes.length);
    else el.textContent = S.notesLoading ? '…' : '0';
  }

  function updateQaCounts() {
    const el = $('#qaCount');
    if (!el) return;
    let n = 0;
    if (S.totals && S.totals.qa !== undefined && S.totals.qa !== null) n = Number(S.totals.qa);
    else {
      const all = (S.qaCategories || []).find(function (c) { return c.key === 'all'; });
      n = all ? Number(all.count || 0) : 0;
    }
    el.textContent = String(n || 0);
  }

  function populateNoteItemSelect() {
    const select = $('#noteItem');
    if (!select) return;
    const current = select.value || '';
    const groups = [
      { key: 'kernel', label: '手撕算子' },
      { key: 'hot100', label: 'Hot 100' },
      { key: 'vlm', label: 'VLM 面试题' },
      { key: 'tutorials', label: '专题讲义' }
    ];
    let html = '<option value="">不关联条目</option>';
    groups.forEach(function (g) {
      const items = S.items.filter(function (i) { return i.category === g.key; });
      if (!items.length) return;
      html += '<optgroup label="' + esc(g.label + '（' + items.length + '）') + '">' + items.map(function (i) {
        return '<option value="' + esc(i.id) + '">' + esc(i.id + ' · ' + truncate(i.title || '', 46)) + '</option>';
      }).join('') + '</optgroup>';
    });
    select.innerHTML = html;
    if (current && Array.from(select.options).some(function (o) { return o.value === current; })) select.value = current;
  }

  function noteItemTitle(itemId) {
    if (!itemId) return '';
    const item = S.itemsById[itemId];
    return item ? (item.id + ' · ' + (item.title || item.id)) : itemId;
  }

  function filteredNotes() {
    const st = S.notesState;
    const q = st.query.trim().toLowerCase();
    let list = S.notes.slice();
    if (st.filter === 'open') list = list.filter(function (n) { return !n.resolved; });
    else if (st.filter === 'done') list = list.filter(function (n) { return !!n.resolved; });
    if (q) {
      const tokens = q.split(/\s+/).filter(Boolean);
      list = list.filter(function (n) {
        const hay = [n.question, n.note, n.item_id, n.category, noteItemTitle(n.item_id)].join(' ').toLowerCase();
        return tokens.every(function (tok) { return hay.indexOf(tok) >= 0; });
      });
    }
    list.sort(function (a, b) {
      const ra = a.resolved ? 1 : 0;
      const rb = b.resolved ? 1 : 0;
      if (ra !== rb) return ra - rb;
      const ta = parseDate(a.updated_at || a.created_at);
      const tb = parseDate(b.updated_at || b.created_at);
      if (ta && tb) return tb.getTime() - ta.getTime();
      return Number(b.id || 0) - Number(a.id || 0);
    });
    return list;
  }

  function sortNotes() {
    S.notes.sort(function (a, b) {
      const ra = a.resolved ? 1 : 0;
      const rb = b.resolved ? 1 : 0;
      if (ra !== rb) return ra - rb;
      const ta = parseDate(a.updated_at || a.created_at);
      const tb = parseDate(b.updated_at || b.created_at);
      if (ta && tb) return tb.getTime() - ta.getTime();
      return Number(b.id || 0) - Number(a.id || 0);
    });
  }

  function noteCounts() {
    const notes = S.notes;
    const open = notes.filter(function (n) { return !n.resolved; }).length;
    const done = notes.length - open;
    const linked = notes.filter(function (n) { return n.item_id && S.itemsById[n.item_id]; }).length;
    return { total: notes.length, open: open, done: done, linked: linked };
  }

  function noteFormIsPristine() {
    const q = $('#noteQuestion');
    const b = $('#noteBody');
    const item = $('#noteItem');
    if (S.notesState.editingId !== null) return false;
    return !(q && q.value.trim()) && !(b && b.value.trim()) && !(item && item.value);
  }

  function maybePreselectNoteItem() {
    if (!noteFormIsPristine()) return;
    const item = $('#noteItem');
    if (item && S.currentId && S.itemsById[S.currentId]) item.value = S.currentId;
  }

  function syncNoteFormUI() {
    const editing = S.notesState.editingId !== null;
    const title = $('#noteFormTitle');
    if (title) title.textContent = editing ? '✎ 编辑笔记 #' + S.notesState.editingId + '（关联条目与分类不可改）' : '✎ 新增提问 / 笔记';
    const submit = $('#noteSubmit');
    if (submit && !submit.classList.contains('is-loading')) submit.textContent = editing ? '保存修改' : '保存笔记';
    const cancel = $('#noteCancel');
    if (cancel) cancel.hidden = !editing;
    const item = $('#noteItem');
    if (item) item.disabled = editing;
    const cat = $('#noteCategory');
    if (cat) cat.disabled = editing;
  }

  function setNoteMsg(text, kind) {
    const el = $('#noteMsg');
    if (!el) return;
    el.className = 'form-msg' + (kind === 'ok' ? ' is-ok' : kind === 'bad' ? ' is-bad' : '');
    el.textContent = String(text || '');
  }

  function resetNoteForm(preselectCurrent) {
    S.notesState.editingId = null;
    const q = $('#noteQuestion');
    if (q) q.value = '';
    const b = $('#noteBody');
    if (b) b.value = '';
    const cat = $('#noteCategory');
    if (cat) cat.value = '我的提问';
    const item = $('#noteItem');
    if (item) {
      item.disabled = false;
      item.value = (preselectCurrent !== false && S.currentId && S.itemsById[S.currentId]) ? S.currentId : '';
    }
    syncNoteFormUI();
    setNoteMsg('');
  }

  function cancelEdit() {
    resetNoteForm(true);
    const q = $('#noteQuestion');
    if (q) q.focus();
  }

  function noteCardHtml(note) {
    const resolved = !!note.resolved;
    const confirm = S.notesState.confirmDeleteId === note.id;
    const linked = note.item_id && S.itemsById[note.item_id];
    const linkedHtml = note.item_id
      ? (linked
        ? '<button type="button" class="note-item-link" data-action="open-item" data-item-id="' + esc(note.item_id) + '">📖 ' + esc(note.item_id) + '</button>'
        : '<span class="muted">📖 ' + esc(note.item_id) + '</span>')
      : '';
    return '<article class="note-card' + (resolved ? ' is-resolved' : '') + '" data-note-id="' + esc(String(note.id)) + '">'
      + '<div class="note-card-top"><span class="note-state ' + (resolved ? 'is-done' : 'is-open') + '">' + (resolved ? '✓ 已解决' : '○ 未解决') + '</span>'
      + '<span class="note-cat">' + esc(note.category || '我的提问') + '</span><span class="note-id mono">#' + esc(String(note.id)) + '</span></div>'
      + '<button type="button" class="note-q-btn" data-action="note-focus" data-note-id="' + esc(String(note.id)) + '" title="在右侧定位这条笔记">' + esc(note.question || '') + '</button>'
      + '<div class="note-card-meta">' + linkedHtml + '<span>' + esc(fmtDateTime(note.updated_at || note.created_at)) + '</span></div>'
      + '<div class="note-card-actions">'
      + '<button type="button" class="btn btn-ghost btn-xs" data-action="note-edit" data-note-id="' + esc(String(note.id)) + '">✎ 编辑</button>'
      + '<button type="button" class="btn btn-ghost btn-xs" data-action="note-resolve" data-note-id="' + esc(String(note.id)) + '">' + (resolved ? '↺ 重新打开' : '✓ 标记已解决') + '</button>'
      + '<button type="button" class="btn btn-ghost btn-xs' + (confirm ? ' btn-danger' : '') + '" data-action="note-delete" data-note-id="' + esc(String(note.id)) + '">' + (confirm ? '确认删除？' : '🗑 删除') + '</button>'
      + '</div></article>';
  }

  function renderNotesPanel() {
    const listEl = $('#noteList');
    const headEl = $('#notesHead');
    if (!listEl || !headEl) return;
    const st = S.notesState;
    const counts = noteCounts();
    const filters = [
      { key: 'all', label: '全部', n: counts.total },
      { key: 'open', label: '未解决', n: counts.open },
      { key: 'done', label: '已解决', n: counts.done }
    ];
    let head = '<div class="qa-cat-row">' + filters.map(function (f) {
      return '<button type="button" class="qa-chip' + (st.filter === f.key ? ' is-active' : '') + '" data-action="notes-filter" data-filter="' + f.key + '" aria-pressed="' + (st.filter === f.key ? 'true' : 'false') + '">' + f.label + ' <span class="chip-n">' + f.n + '</span></button>';
    }).join('') + '</div>';
    if (st.query) head += '<span class="muted" style="font-size:10px">搜索「' + esc(truncate(st.query, 14)) + '」</span>';
    headEl.innerHTML = head;

    if (!S.notesLoaded && S.notesLoading) {
      listEl.innerHTML = '<div class="loading-state"><span class="spinner" aria-hidden="true"></span><span>正在加载笔记…</span></div>';
      return;
    }
    if (S.notesError && !S.notes.length) {
      listEl.innerHTML = '<div class="empty-state"><div class="empty-icon" aria-hidden="true">⚠</div><div class="empty-title">笔记加载失败</div><div class="empty-desc">' + esc(S.notesError) + '</div><button type="button" class="btn btn-ghost btn-sm" data-action="notes-reload">重新加载</button></div>';
      return;
    }
    if (!S.notes.length) {
      listEl.innerHTML = emptyStateHtml('📝', '还没有笔记', '在左侧写下你的第一个问题或理解；支持关联当前题目，未解决在前、解决后自动沉底。');
      return;
    }
    const list = filteredNotes();
    if (!list.length) {
      listEl.innerHTML = emptyStateHtml('🔎', '当前筛选下没有笔记', '试试清空搜索词或切换筛选条件。', '<button type="button" class="btn btn-ghost btn-sm" data-action="notes-clear-filter">清空筛选</button>');
      return;
    }
    listEl.innerHTML = list.map(noteCardHtml).join('');
  }

  function noteBoardCardHtml(note) {
    const resolved = !!note.resolved;
    const confirm = S.notesState.confirmDeleteId === note.id;
    const itemId = note.item_id || '';
    const linked = itemId && S.itemsById[itemId];
    let body;
    if (note.note && String(note.note).trim()) {
      body = '<div class="note-board-body md-body" data-md-root>' + renderMarkdown(String(note.note)) + '</div>';
    } else {
      body = '<div class="note-board-empty-body">（未填写笔记正文，可以点「编辑」补充你的理解。）</div>';
    }
    let itemHtml = '';
    if (itemId) {
      itemHtml = linked
        ? '<button type="button" class="note-board-item" data-action="open-item" data-item-id="' + esc(itemId) + '" title="打开关联条目"><span class="mono">' + esc(itemId) + '</span><span>' + esc(linked.title || '') + '</span><span>→</span></button>'
        : '<span class="note-board-item" title="关联条目当前不在题库中"><span class="mono">' + esc(itemId) + '</span><span>（当前题库未找到该条目）</span></span>';
    }
    return '<article class="note-board-card' + (resolved ? ' is-resolved' : '') + '" id="noteCard-' + esc(String(note.id)) + '" data-note-id="' + esc(String(note.id)) + '">'
      + '<div class="note-board-head">'
      + '<span class="note-state ' + (resolved ? 'is-done' : 'is-open') + '">' + (resolved ? '✓ 已解决' : '○ 未解决') + '</span>'
      + '<span class="note-cat">' + esc(note.category || '我的提问') + '</span>'
      + '<span class="note-id mono">#' + esc(String(note.id)) + '</span>'
      + '<span class="note-time">更新于 ' + esc(fmtDateTime(note.updated_at || note.created_at)) + (note.created_at && note.updated_at && note.created_at !== note.updated_at ? ' · 创建于 ' + esc(fmtDateTime(note.created_at)) : '') + '</span>'
      + '<div class="note-board-actions">'
      + '<button type="button" class="btn btn-ghost btn-xs" data-action="note-edit" data-note-id="' + esc(String(note.id)) + '">✎ 编辑</button>'
      + '<button type="button" class="btn btn-ghost btn-xs" data-action="note-resolve" data-note-id="' + esc(String(note.id)) + '">' + (resolved ? '↺ 重新打开' : '✓ 标记已解决') + '</button>'
      + '<button type="button" class="btn btn-ghost btn-xs' + (confirm ? ' btn-danger' : '') + '" data-action="note-delete" data-note-id="' + esc(String(note.id)) + '">' + (confirm ? '确认删除？' : '🗑 删除') + '</button>'
      + '</div></div>'
      + '<h3 class="note-q">' + esc(note.question || '') + '</h3>'
      + body
      + (itemHtml ? '<div style="margin-top:8px">' + itemHtml + '</div>' : '')
      + '</article>';
  }

  function renderNotesMain() {
    if (S.view !== 'notes') return;
    const contentEl = $('#content');
    if (!contentEl) return;
    const counts = noteCounts();
    const list = filteredNotes();
    let boardHtml = '';
    if (!S.notesLoaded && S.notesLoading) {
      boardHtml = '<div class="loading-state"><span class="spinner" aria-hidden="true"></span><span>正在加载笔记…</span></div>';
    } else if (S.notesError && !S.notes.length) {
      boardHtml = '<div class="notice notice-warn"><div class="notice-title">⚠ 笔记加载失败</div><p class="notice-desc">' + esc(S.notesError) + '</p><div class="notice-actions"><button type="button" class="btn btn-ghost btn-sm" data-action="notes-reload">重新加载</button></div></div>';
    } else if (!S.notes.length) {
      boardHtml = emptyStateHtml('📝', '还没有笔记', '把疑问、自己的理解或错题反思记下来：左侧表单填写问题与笔记，可选关联当前题目。未解决在前，标记已解决后自动沉底；数据保存在本地 SQLite 中。',
        '<button type="button" class="btn btn-primary btn-sm" data-action="note-new">✎ 写第一条笔记</button>', true);
    } else if (!list.length) {
      boardHtml = emptyStateHtml('🔎', '当前筛选 / 搜索下没有笔记', '清空筛选条件即可查看全部笔记。',
        '<button type="button" class="btn btn-ghost btn-sm" data-action="notes-clear-filter">清空筛选</button>', true);
    } else {
      boardHtml = list.map(noteBoardCardHtml).join('');
    }
    const guide = '<div class="notes-guide"><b>使用建议</b>'
      + '<ul><li><b>提问式笔记</b>：把「哪里没想通」写成问题（例如：为什么 GQA 要用 repeat_interleave？），再写自己的理解；</li>'
      + '<li><b>关联题目</b>：新建时下拉选择条目，笔记卡片上可直接跳回讲义 / 题解；</li>'
      + '<li><b>解决闭环</b>：弄懂后点「✓ 标记已解决」，未解决笔记始终排在前面；</li>'
      + '<li>笔记正文支持 Markdown 与 <code>$...$</code> 公式；编辑仅可修改问题与正文，关联条目与分类在新建时指定。</li></ul></div>';
    contentEl.innerHTML = '<section class="notes-main">'
      + '<header class="view-head"><h1 class="view-title">📝 我的笔记</h1><p class="view-sub">记录疑问、理解与错题反思；未解决在前，标记解决后自动沉底。左侧表单可新增 / 编辑 / 解决 / 删除，数据保存在本地 SQLite（<code style="font-family:var(--mono);font-size:11px">data/progress.db</code>），刷新或重启服务都不会丢。</p></header>'
      + '<div class="stat-grid">'
      + '<div class="stat-card"><div class="stat-num is-accent">' + counts.total + '</div><div class="stat-label">全部笔记</div></div>'
      + '<div class="stat-card"><div class="stat-num is-warn">' + counts.open + '</div><div class="stat-label">未解决</div></div>'
      + '<div class="stat-card"><div class="stat-num is-pass">' + counts.done + '</div><div class="stat-label">已解决</div></div>'
      + '<div class="stat-card"><div class="stat-num is-violet">' + counts.linked + '</div><div class="stat-label">已关联题目</div></div>'
      + '</div>'
      + '<div class="notes-board">' + boardHtml + '</div>'
      + guide
      + '</section>';
    enhanceAll(contentEl);
  }

  function renderNotesAllViews() {
    updateNotesCount();
    renderNotesPanel();
    if (S.view === 'notes') renderNotesMain();
  }

  async function loadNotes() {
    if (S.notesLoading) return;
    S.notesLoading = true;
    S.notesError = null;
    renderNotesAllViews();
    try {
      const data = await api('/api/learn/notes?limit=200');
      S.notes = Array.isArray(data.notes) ? data.notes : [];
      S.notesLoaded = true;
      sortNotes();
    } catch (err) {
      const message = err && err.message ? err.message : String(err);
      S.notesError = message;
      S.notesLoaded = true;
      recordError('加载笔记失败：' + message, 'notes');
      toast('加载笔记失败：' + message, 'error');
    } finally {
      S.notesLoading = false;
    }
    renderNotesAllViews();
  }

  function flashNoteCard(id) {
    if (!id) return;
    window.setTimeout(function () {
      const card = document.getElementById('noteCard-' + id);
      if (!card) return;
      card.classList.add('is-flash');
      try { card.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); } catch (_err) { /* ignore */ }
      window.setTimeout(function () { card.classList.remove('is-flash'); }, 1600);
    }, 60);
  }

  function focusNote(id) {
    const noteId = Number(id);
    if (!noteId) return;
    S.notesState.activeId = noteId;
    const card = document.getElementById('noteCard-' + noteId);
    if (card && typeof card.scrollIntoView === 'function') {
      try { card.scrollIntoView({ block: 'center', behavior: 'smooth' }); } catch (_err) { /* ignore */ }
      card.classList.add('is-flash');
      window.setTimeout(function () { card.classList.remove('is-flash'); }, 1400);
    }
    closeSidebar();
  }

  function editNote(id) {
    const noteId = Number(id);
    const note = S.notes.find(function (n) { return Number(n.id) === noteId; });
    if (!note) { toast('笔记不存在或已被删除', 'warn'); return; }
    if (S.view !== 'notes') switchView('notes');
    S.notesState.editingId = note.id;
    S.notesState.activeId = note.id;
    const q = $('#noteQuestion');
    if (q) q.value = note.question || '';
    const b = $('#noteBody');
    if (b) b.value = note.note || '';
    const cat = $('#noteCategory');
    if (cat) {
      const c = note.category || '我的提问';
      if (!Array.from(cat.options).some(function (o) { return o.value === c; })) {
        const opt = document.createElement('option');
        opt.value = c;
        opt.textContent = c;
        cat.appendChild(opt);
      }
      cat.value = c;
    }
    const item = $('#noteItem');
    if (item) {
      const v = note.item_id || '';
      if (v && !Array.from(item.options).some(function (o) { return o.value === v; })) {
        const opt = document.createElement('option');
        opt.value = v;
        opt.textContent = v + '（当前题库未找到）';
        item.appendChild(opt);
      }
      item.value = v;
    }
    syncNoteFormUI();
    setNoteMsg('正在编辑笔记 #' + note.id + '；修改后点「保存修改」', '');
    openSidebarIfMobile();
    const scrollBox = $('#notesScroll');
    if (scrollBox) scrollBox.scrollTop = 0;
    if (q) {
      try { q.focus(); q.select(); } catch (_err) { /* ignore */ }
    }
  }

  async function submitNote() {
    if (S.notesState.busy) return;
    const qEl = $('#noteQuestion');
    const bEl = $('#noteBody');
    const itemEl = $('#noteItem');
    const catEl = $('#noteCategory');
    const question = (qEl ? qEl.value : '').trim();
    const noteText = (bEl ? bEl.value : '').trim();
    const itemId = itemEl ? itemEl.value : '';
    const category = catEl ? catEl.value : '我的提问';
    if (!question) {
      setNoteMsg('问题不能为空（必填）', 'bad');
      toast('请填写问题（必填）', 'warn');
      if (qEl) qEl.focus();
      return;
    }
    S.notesState.busy = true;
    setNoteMsg('');
    const btn = $('#noteSubmit');
    setBtnLoading(btn, true, '保存中…');
    const editingId = S.notesState.editingId;
    try {
      let note;
      if (editingId !== null) {
        const res = await api('/api/learn/notes/' + encodeURIComponent(String(editingId)), { method: 'PATCH', body: { question: question, note: noteText } });
        note = res.note;
        const idx = S.notes.findIndex(function (n) { return Number(n.id) === Number(note.id); });
        if (idx >= 0) S.notes[idx] = note;
        else S.notes.push(note);
        toast('笔记 #' + note.id + ' 已更新 ✓', 'success');
      } else {
        const payload = { question: question, note: noteText, category: category || '我的提问' };
        if (itemId) payload.item_id = itemId;
        const res = await api('/api/learn/notes', { method: 'POST', body: payload });
        note = res.note;
        S.notes.unshift(note);
        toast('笔记已保存 ✓', 'success');
      }
      S.notesState.editingId = null;
      S.notesState.activeId = note && note.id ? note.id : null;
      resetNoteForm(true);
      sortNotes();
      renderNotesAllViews();
      flashNoteCard(note && note.id);
    } catch (err) {
      const message = err && err.message ? err.message : String(err);
      setNoteMsg('保存失败：' + message, 'bad');
      toast('保存笔记失败：' + message, 'error');
    } finally {
      S.notesState.busy = false;
      setBtnLoading(btn, false);
      syncNoteFormUI();
    }
  }

  async function resolveNote(id) {
    const noteId = Number(id);
    const note = S.notes.find(function (n) { return Number(n.id) === noteId; });
    if (!note) return;
    const next = !note.resolved;
    try {
      const res = await api('/api/learn/notes/' + encodeURIComponent(String(noteId)), { method: 'PATCH', body: { resolved: next } });
      const updated = res.note;
      const idx = S.notes.findIndex(function (n) { return Number(n.id) === noteId; });
      if (idx >= 0) S.notes[idx] = updated;
      sortNotes();
      renderNotesAllViews();
      toast(next ? '笔记 #' + noteId + ' 已标记为已解决 ✓' : '笔记 #' + noteId + ' 已重新打开', 'success');
    } catch (err) {
      toast('更新笔记失败：' + (err && err.message ? err.message : String(err)), 'error');
    }
  }

  async function deleteNote(id) {
    const noteId = Number(id);
    const note = S.notes.find(function (n) { return Number(n.id) === noteId; });
    if (!note) return;
    if (S.notesState.confirmDeleteId !== noteId) {
      S.notesState.confirmDeleteId = noteId;
      if (S.notesState.confirmTimer) clearTimeout(S.notesState.confirmTimer);
      S.notesState.confirmTimer = setTimeout(function () {
        if (S.notesState.confirmDeleteId === noteId) {
          S.notesState.confirmDeleteId = null;
          renderNotesAllViews();
        }
      }, 4000);
      renderNotesAllViews();
      toast('再点一次「确认删除？」即可删除笔记 #' + noteId, 'warn', 3600);
      return;
    }
    if (S.notesState.confirmTimer) { clearTimeout(S.notesState.confirmTimer); S.notesState.confirmTimer = null; }
    try {
      await api('/api/learn/notes/' + encodeURIComponent(String(noteId)), { method: 'DELETE' });
      S.notes = S.notes.filter(function (n) { return Number(n.id) !== noteId; });
      S.notesState.confirmDeleteId = null;
      if (S.notesState.editingId !== null && Number(S.notesState.editingId) === noteId) {
        resetNoteForm(true);
      }
      if (S.notesState.activeId === noteId) S.notesState.activeId = null;
      renderNotesAllViews();
      toast('笔记 #' + noteId + ' 已删除', 'success');
    } catch (err) {
      S.notesState.confirmDeleteId = null;
      renderNotesAllViews();
      toast('删除笔记失败：' + (err && err.message ? err.message : String(err)), 'error');
    }
  }

  function setNotesFilter(filter) {
    const f = filter === 'open' || filter === 'done' ? filter : 'all';
    S.notesState.filter = f;
    renderNotesPanel();
    renderNotesMain();
  }

  function applyNotesSearch(value) {
    S.notesState.query = String(value === null || value === undefined ? '' : value);
    const globalInput = $('#globalSearch');
    if (globalInput && globalInput.value !== S.notesState.query) globalInput.value = S.notesState.query;
    updateSearchClear();
    renderNotesPanel();
    renderNotesMain();
  }

  function clearNotesFilter() {
    S.notesState.filter = 'all';
    S.notesState.query = '';
    S.notesState.confirmDeleteId = null;
    const globalInput = $('#globalSearch');
    if (globalInput) globalInput.value = '';
    updateSearchClear();
    renderNotesPanel();
    renderNotesMain();
  }

  function startNoteFromItem() {
    const itemId = S.currentId;
    if (S.view !== 'notes') switchView('notes');
    if (S.notesState.editingId !== null) resetNoteForm(false);
    const q = $('#noteQuestion');
    if (q && !q.value.trim()) q.value = '';
    const item = $('#noteItem');
    if (item) {
      item.disabled = false;
      if (itemId && S.itemsById[itemId]) {
        if (!Array.from(item.options).some(function (o) { return o.value === itemId; })) populateNoteItemSelect();
        item.value = itemId;
      }
    }
    syncNoteFormUI();
    setNoteMsg(itemId && S.itemsById[itemId] ? '已关联当前条目 ' + itemId + '；写下你的问题或理解即可保存' : '');
    openSidebarIfMobile();
    const scrollBox = $('#notesScroll');
    if (scrollBox) scrollBox.scrollTop = 0;
    if (q) {
      try { q.focus(); } catch (_err) { /* ignore */ }
    }
  }

  /* ==========================================================================
   * 11. 视图切换 / 事件绑定 / 启动
   * ======================================================================== */

  function openSidebar() {
    document.body.classList.add('sidebar-open');
    const scrim = $('#sidebarScrim');
    if (scrim) scrim.hidden = false;
    const btn = $('#btnSidebar');
    if (btn) btn.setAttribute('aria-expanded', 'true');
  }

  function closeSidebar() {
    document.body.classList.remove('sidebar-open');
    const scrim = $('#sidebarScrim');
    if (scrim) scrim.hidden = true;
    const btn = $('#btnSidebar');
    if (btn) btn.setAttribute('aria-expanded', 'false');
  }

  function toggleSidebar() {
    if (document.body.classList.contains('sidebar-open')) closeSidebar();
    else openSidebar();
  }

  function openSidebarIfMobile() {
    try {
      if (window.matchMedia && window.matchMedia('(max-width: 900px)').matches) openSidebar();
    } catch (_err) { /* ignore */ }
  }

  function renderViewChrome() {
    $$('.side-tab[data-view]').forEach(function (tab) {
      const on = tab.dataset.view === S.view;
      tab.classList.toggle('is-active', on);
      tab.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    const panels = { library: $('#panelLibrary'), qa: $('#panelQa'), notes: $('#panelNotes') };
    Object.keys(panels).forEach(function (key) {
      if (panels[key]) panels[key].hidden = key !== S.view;
    });
    syncSearchInputs();
  }

  function pickLibraryTarget(optsTab) {
    let target = '';
    if (S.currentId && S.itemsById[S.currentId]) target = S.currentId;
    else if (S.pendingItem && S.itemsById[S.pendingItem]) target = S.pendingItem;
    else {
      const last = loadLastItem();
      if (last && S.itemsById[last]) target = last;
    }
    if (!target) target = defaultFirstItemId();
    return target;
  }

  function enterQaView() {
    renderQaCats();
    renderAskExamples();
    renderAskResults();
    renderQaList();
    renderQaMain();
    if (!S.qa.loaded || S.qa.loading) loadQa();
  }

  function enterNotesView() {
    populateNoteItemSelect();
    maybePreselectNoteItem();
    syncNoteFormUI();
    renderNotesPanel();
    renderNotesMain();
    if (!S.notesLoaded || S.notesLoading) loadNotes();
  }

  async function switchView(view, opts) {
    const options = opts || {};
    const targetView = view === 'qa' || view === 'notes' ? view : 'library';
    S.view = targetView;
    closeSidebar();
    renderViewChrome();
    if (targetView === 'library') {
      const target = pickLibraryTarget(options.tab);
      if (!target) {
        syncUrl();
        renderEmptyLibraryMain();
        scrollMainTop();
        return;
      }
      const same = S.currentId === target && S.currentItem && S.currentItem.id === target;
      if (same) {
        S.currentTab = normalizeContentTab(S.currentItem.category, options.tab) || defaultTabFor(S.currentItem.category);
        syncUrl();
        renderItem(S.currentItem);
        scrollMainTop();
      } else {
        await openItem(target, { tab: options.tab || '' });
      }
      return;
    }
    syncUrl();
    if (targetView === 'qa') enterQaView();
    else enterNotesView();
    scrollMainTop();
  }

  async function loadCatalog() {
    const data = await api('/api/learn/catalog');
    S.catalog = data;
    S.items = Array.isArray(data.items) ? data.items : [];
    S.itemsById = {};
    S.items.forEach(function (item) {
      if (!item || !item.id) return;
      S.itemsById[item.id] = item;
      const p = Object.assign({}, defaultProgress(), item.progress || {});
      S.progress[item.id] = p;
      item.progress = p;
    });
    S.categories = Array.isArray(data.categories) && data.categories.length ? data.categories : [];
    S.patterns = Array.isArray(data.patterns) ? data.patterns : [];
    S.vlmCategories = Array.isArray(data.vlm_categories) ? data.vlm_categories : [];
    S.qaCategories = Array.isArray(data.qa_categories) && data.qa_categories.length ? data.qa_categories : [];
    S.totals = data.totals || {};
    S.loadErrors = Array.isArray(data.load_errors) ? data.load_errors : [];
    S.sources = Array.isArray(data.sources) ? data.sources : [];
    if (S.qaCategories.length) S.qa.categories = S.qaCategories;
    if (S.category !== 'all' && !S.items.some(function (i) { return i.category === S.category; })) S.category = 'all';
    if (S.qa.category !== 'all' && !S.qaCategories.some(function (c) { return c.key === S.qa.category; })) S.qa.category = 'all';

    renderCatGrid();
    renderLibFilters();
    renderMarkFilter();
    renderItemList();
    renderSidebarFoot();
    renderTopStats();
    populateNoteItemSelect();
    updateQaCounts();
    updateNotesCount();
    return data;
  }

  async function reloadLibrary() {
    const btn = document.querySelector('[data-action="reload-library"]');
    if (btn) setBtnLoading(btn, true, '刷新中…');
    try {
      const res = await api('/api/learn/reload', { method: 'POST' });
      S.itemCache = {};
      S.qa.loaded = false;
      S.qa.items = [];
      S.qa.byId = {};
      S.qa.ask = null;
      S.qa.error = null;
      await loadCatalog();
      const prevId = S.currentId;
      const totals = res && res.totals ? res.totals : (S.totals || {});
      const summary = '手撕 ' + (totals.kernel || 0) + ' · Hot100 ' + (totals.hot100 || 0) + ' · VLM ' + (totals.vlm || 0) + ' · 讲义 ' + (totals.tutorials || 0) + ' · 答疑 ' + (totals.qa || 0);
      if (S.view === 'library') {
        if (prevId && S.itemsById[prevId]) {
          await openItem(prevId, { tab: S.currentTab, force: true });
        } else {
          S.currentItem = null;
          S.currentId = null;
          const target = pickLibraryTarget('');
          if (target) await openItem(target, { force: true });
          else renderEmptyLibraryMain();
        }
      } else if (S.view === 'qa') {
        renderQaPanel();
        renderQaMain();
        await loadQa();
      } else {
        renderNotesPanel();
        renderNotesMain();
      }
      toast('题库已刷新：' + summary, 'success', 4200);
      return res;
    } catch (err) {
      const message = err && err.message ? err.message : String(err);
      toast('刷新题库失败：' + message, 'error');
      if (btn) {
        const fresh = document.querySelector('[data-action="reload-library"]');
        if (fresh) setBtnLoading(fresh, false);
      }
      return null;
    }
  }

  /* --------------------------------------------------------------------------
   * 全局事件
   * ------------------------------------------------------------------------ */
  function parseItemIdFromUrl(url) {
    const s = String(url || '');
    const m = /[?&]item=([^&#]+)/.exec(s);
    return m ? decodeURIComponent(m[1]) : '';
  }

  function handleOpenItemAction(el) {
    const itemId = el.dataset.itemId || parseItemIdFromUrl(el.dataset.url);
    if (itemId && S.itemsById[itemId]) {
      openItem(itemId);
      return;
    }
    if (itemId) {
      openItem(itemId);
      return;
    }
    const url = el.dataset.url || '';
    if (url && /^\/learn\?/.test(url)) {
      location.href = url;
    } else {
      toast('该片段暂无可跳转的原文条目', 'warn', 2200);
    }
  }

  function onDocumentClick(event) {
    const target = event.target;
    if (!(target instanceof Element)) return;

    // 1) 带 data-action 的按钮 / 卡片
    const actionEl = target.closest('[data-action]');
    if (actionEl) {
      const action = actionEl.dataset.action;
      if (actionEl.tagName === 'A') {
        // 带 href 的链接（去白板 / 返回白板 / 来源外链）交给浏览器默认行为
        if (actionEl.getAttribute('href')) return;
      }
      if (actionEl.disabled || actionEl.classList.contains('is-loading')) return;
      switch (action) {
        case 'switch-view':
          event.preventDefault();
          switchView(actionEl.dataset.view);
          return;
        case 'set-category':
          event.preventDefault();
          setCategory(actionEl.dataset.cat);
          return;
        case 'reset-filters':
          event.preventDefault();
          S.filters = { pattern: '', difficulty: '', vlmCategory: '', track: '' };
          S.remoteSearch = null;
          renderLibFilters();
          renderItemList();
          return;
        case 'clear-search':
          event.preventDefault();
          S.search = '';
          S.filters = { pattern: '', difficulty: '', vlmCategory: '', track: '' };
          S.progressFilter = 'all';
          S.remoteSearch = null;
          if (S.remoteTimer) { clearTimeout(S.remoteTimer); S.remoteTimer = null; }
          renderLibFilters();
          renderMarkFilter();
          syncSearchInputs();
          renderItemList();
          return;
        case 'set-progress-filter': {
          event.preventDefault();
          const pf = actionEl.dataset.pf;
          S.progressFilter = pf === 'learned' || pf === 'fav' ? pf : 'all';
          S.remoteSearch = null;
          renderMarkFilter();
          renderItemList();
          const libScroll = $('#libScroll');
          if (libScroll) libScroll.scrollTop = 0;
          return;
        }
        case 'select-item': {
          event.preventDefault();
          const id = actionEl.dataset.itemId || '';
          if (id && id !== S.currentId) openItem(id);
          else closeSidebar();
          return;
        }
        case 'retry-item':
          event.preventDefault();
          if (actionEl.dataset.itemId) openItem(actionEl.dataset.itemId, { force: true });
          return;
        case 'reload-library':
          event.preventDefault();
          reloadLibrary();
          return;
        case 'boot-retry':
          event.preventDefault();
          location.reload();
          return;
        case 'content-tab':
          event.preventDefault();
          switchContentTab(actionEl.dataset.tab);
          return;
        case 'toggle-favorite':
          event.preventDefault();
          toggleProgress('favorite');
          return;
        case 'toggle-learned':
          event.preventDefault();
          toggleProgress('learned');
          return;
        case 'copy-link':
          event.preventDefault();
          copyCurrentLink(actionEl);
          return;
        case 'copy-code':
          event.preventDefault();
          copyCodeBlock(actionEl);
          return;
        case 'write-note':
          event.preventDefault();
          startNoteFromItem();
          return;
        case 'open-item':
          event.preventDefault();
          handleOpenItemAction(actionEl);
          return;
        case 'code-source':
          event.preventDefault();
          switchCodeSource(actionEl.dataset.source);
          return;
        case 'reset-starter':
          event.preventDefault();
          resetPracticeStarter();
          return;
        case 'fill-reference':
          event.preventDefault();
          fillPracticeReference();
          return;
        case 'run-candidate':
          event.preventDefault();
          runPractice('candidate');
          return;
        case 'run-reference':
          event.preventDefault();
          runPractice('reference');
          return;
        case 'toggle-reveal':
          event.preventDefault();
          toggleVlmReveal();
          return;
        case 'toc-jump':
          event.preventDefault();
          jumpToc(actionEl.dataset.target);
          return;

        // ---- QA ----
        case 'set-qa-cat':
          event.preventDefault();
          setQaCategory(actionEl.dataset.qaCat);
          return;
        case 'ask-example':
          event.preventDefault();
          submitAsk(actionEl.dataset.q || actionEl.textContent || '');
          return;
        case 'ask-clear':
          event.preventDefault();
          clearAsk();
          return;
        case 'qa-toggle':
          event.preventDefault();
          qaToggle(actionEl.dataset.qaId);
          return;
        case 'qa-read':
          event.preventDefault();
          openQaReading(actionEl.dataset.qaId, { scroll: true });
          return;
        case 'qa-select':
          event.preventDefault();
          openQaReading(actionEl.dataset.qaId, { scroll: true, revealSidebar: true });
          return;
        case 'qa-close-reading':
          event.preventDefault();
          closeQaReading();
          return;
        case 'qa-more':
          event.preventDefault();
          S.qa.visible = (Number(S.qa.visible) || 30) + 40;
          renderQaList();
          return;
        case 'qa-reload':
          event.preventDefault();
          S.qa.loaded = false;
          loadQa();
          return;
        case 'clear-qa-search':
          event.preventDefault();
          S.qa.query = '';
          S.qa.category = 'all';
          S.qa.activeId = null;
          syncSearchInputs();
          renderQaCats();
          loadQa();
          return;

        // ---- Notes ----
        case 'notes-filter':
          event.preventDefault();
          setNotesFilter(actionEl.dataset.filter);
          return;
        case 'notes-reload':
          event.preventDefault();
          loadNotes();
          return;
        case 'notes-clear-filter':
          event.preventDefault();
          clearNotesFilter();
          return;
        case 'note-new':
          event.preventDefault();
          resetNoteForm(true);
          openSidebarIfMobile();
          {
            const q = $('#noteQuestion');
            if (q) q.focus();
          }
          return;
        case 'note-edit':
          event.preventDefault();
          editNote(actionEl.dataset.noteId);
          return;
        case 'note-resolve':
          event.preventDefault();
          resolveNote(actionEl.dataset.noteId);
          return;
        case 'note-delete':
          event.preventDefault();
          deleteNote(actionEl.dataset.noteId);
          return;
        case 'note-focus':
          event.preventDefault();
          focusNote(actionEl.dataset.noteId);
          return;
        default:
          return;
      }
    }

    // 2) Markdown / 卡片里的普通 <a href="/learn?..."> 链接：SPA 内跳转
    const link = target.closest('a[href]');
    if (link && !event.defaultPrevented && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey && event.button === 0) {
      const href = link.getAttribute('href') || '';
      if (href === '/learn' || href.indexOf('/learn?') === 0) {
        event.preventDefault();
        try {
          const u = new URL(href, location.origin);
          const view = String(u.searchParams.get('view') || '').toLowerCase();
          const item = String(u.searchParams.get('item') || '').trim();
          const tab = String(u.searchParams.get('tab') || '').trim();
          if (view === 'qa') switchView('qa');
          else if (view === 'notes') switchView('notes');
          else if (item) openItem(item, { tab: tab });
          else switchView('library');
        } catch (_err) { /* ignore */ }
      }
    }
  }

  function onDocumentChange(event) {
    const target = event.target;
    if (!(target instanceof Element)) return;
    if (target.matches('select[data-filter]')) {
      const id = target.dataset.filter;
      const value = target.value || '';
      if (id === 'filterPattern') S.filters.pattern = value;
      else if (id === 'filterDifficulty') S.filters.difficulty = value;
      else if (id === 'filterVlmCat') S.filters.vlmCategory = value;
      else if (id === 'filterTrack') S.filters.track = value;
      S.remoteSearch = null;
      renderLibFilters();
      renderItemList();
      const scrollBox = $('#libScroll');
      if (scrollBox) scrollBox.scrollTop = 0;
    }
  }

  function onGlobalSearchInput() {
    const input = $('#globalSearch');
    if (!input) return;
    const value = input.value;
    if (S.view === 'library') applyLibrarySearch(value, 'global');
    else if (S.view === 'qa') applyQaSearch(value, 'global');
    else applyNotesSearch(value);
  }

  function clearGlobalSearch() {
    const input = $('#globalSearch');
    if (input) input.value = '';
    if (S.view === 'library') applyLibrarySearch('', 'global');
    else if (S.view === 'qa') applyQaSearch('', 'global');
    else applyNotesSearch('');
    if (input) input.focus();
  }

  let documentListenersBound = false;

  function bindEvents() {
    if (documentListenersBound) return;
    documentListenersBound = true;

    const sidebarToggle = $('#btnSidebar');
    if (sidebarToggle) sidebarToggle.addEventListener('click', toggleSidebar);
    const scrim = $('#sidebarScrim');
    if (scrim) scrim.addEventListener('click', closeSidebar);

    const globalSearch = $('#globalSearch');
    if (globalSearch) globalSearch.addEventListener('input', onGlobalSearchInput);
    const globalClear = $('#globalSearchClear');
    if (globalClear) globalClear.addEventListener('click', clearGlobalSearch);

    const libSearch = $('#libSearch');
    if (libSearch) libSearch.addEventListener('input', function () { applyLibrarySearch(libSearch.value, 'lib'); });
    const qaSearch = $('#qaSearch');
    if (qaSearch) qaSearch.addEventListener('input', function () { applyQaSearch(qaSearch.value, 'qa'); });

    const askForm = $('#askForm');
    if (askForm) askForm.addEventListener('submit', function (event) { event.preventDefault(); submitAsk(); });
    const noteForm = $('#noteForm');
    if (noteForm) noteForm.addEventListener('submit', function (event) { event.preventDefault(); submitNote(); });
    const noteCancel = $('#noteCancel');
    if (noteCancel) noteCancel.addEventListener('click', cancelEdit);

    document.addEventListener('click', onDocumentClick);
    document.addEventListener('change', onDocumentChange);

    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape') {
        if (document.body.classList.contains('sidebar-open')) closeSidebar();
      }
    });

    window.addEventListener('resize', function () {
      try {
        if (window.innerWidth > 900 && document.body.classList.contains('sidebar-open')) closeSidebar();
      } catch (_err) { /* ignore */ }
    });

    window.addEventListener('popstate', function () {
      const state = parseUrlState();
      if (state.view === 'qa') switchView('qa');
      else if (state.view === 'notes') switchView('notes');
      else if (state.item) openItem(state.item, { tab: state.tab });
      else switchView('library');
    });

    window.addEventListener('error', function (event) {
      recordError((event && event.message) || 'window error', (event && event.filename) || 'window');
    });
    window.addEventListener('unhandledrejection', function (event) {
      const reason = event && event.reason;
      recordError((reason && reason.message) || String(reason), 'unhandledrejection');
    });
  }

  function renderBootState() {
    const listEl = $('#itemList');
    const headEl = $('#libListHead');
    if (headEl) headEl.textContent = '正在载入题库…';
    if (listEl) listEl.innerHTML = '<div class="loading-state"><span class="spinner" aria-hidden="true"></span><span>正在读取学习资产…</span></div>';
    const topStats = $('#topStats');
    if (topStats) topStats.innerHTML = '<span class="top-stat"><span>已学习</span> <b>—</b></span><span class="top-stat"><span>收藏</span> <b>—</b></span><span class="top-stat"><span>题库</span> <b>—</b></span>';
    const foot = $('#sidebarFoot');
    if (foot) foot.innerHTML = '<span>正在连接本地服务…</span><span></span>';
  }

  function renderFatal(title, err) {
    const contentEl = $('#content');
    if (!contentEl) return;
    const message = err && err.message ? err.message : String(err);
    contentEl.innerHTML = '<div class="empty-state is-main"><div class="empty-icon" aria-hidden="true">⚠️</div>'
      + '<div class="empty-title">' + esc(title || '学习中心加载失败') + '</div>'
      + '<div class="empty-desc">' + esc(message) + '<br>请确认本地服务已启动（<code>python -m engine.server</code>），然后重试。</div>'
      + '<button type="button" class="btn btn-primary" data-action="boot-retry">重新加载</button></div>';
  }

  async function boot() {
    bindEvents();
    renderBootState();
    initMonacoLazy();

    const url = parseUrlState();
    S.view = url.view;
    S.pendingItem = url.item || '';
    S.pendingTab = url.tab || '';

    try {
      await loadCatalog();
    } catch (err) {
      const message = err && err.message ? err.message : String(err);
      recordError('加载 catalog 失败：' + message, 'catalog');
      renderFatal('无法加载学习题库', err);
      return;
    }

    renderViewChrome();
    syncSearchInputs();

    if (S.view === 'notes') {
      await loadNotes();
      enterNotesView();
    } else if (S.view === 'qa') {
      await loadQa();
      enterQaView();
      scrollMainTop();
    } else {
      let target = S.pendingItem;
      if (target && !S.itemsById[target]) {
        toast('未找到深链条目「' + target + '」，已展示默认题目', 'warn', 4200);
        target = '';
      }
      if (!target && !S.pendingItem) {
        const last = loadLastItem();
        if (last && S.itemsById[last]) target = last;
      }
      if (!target) target = defaultFirstItemId();
      if (target) {
        await openItem(target, { tab: target === S.pendingItem ? S.pendingTab : '', force: true });
      } else {
        syncUrl();
        renderEmptyLibraryMain();
      }
    }

    // 笔记数量与表单下拉（后台补加载，不阻塞首屏）
    if (S.view !== 'notes') {
      loadNotes().catch(function () { /* already toasted in loadNotes */ });
    } else {
      updateNotesCount();
    }

    S.ready = true;
    document.body.setAttribute('data-learn-ready', '1');
    if (window.__hclkLearn) window.__hclkLearn.ready = true;
  }

  /* ==========================================================================
   * 12. 验收钩子
   * ======================================================================== */
  window.__hclkLearn = {
    version: APP_VERSION,
    get appState() { return S; },
    state: S,
    ready: false,
    openItem: openItem,
    loadCatalog: loadCatalog,
    runPractice: runPractice,
    renderMarkdown: renderMarkdown,
    switchView: switchView,
    switchContentTab: switchContentTab,
    setCategory: setCategory,
    setSearch: applyLibrarySearch,
    setQaCategory: setQaCategory,
    loadQa: loadQa,
    submitAsk: submitAsk,
    clearAsk: clearAsk,
    loadNotes: loadNotes,
    submitNote: submitNote,
    editNote: editNote,
    resolveNote: resolveNote,
    deleteNote: deleteNote,
    toggleProgress: toggleProgress,
    reloadLibrary: reloadLibrary,
    editorAudit: editorAudit,
    formatCoreTest: function (test, core) { return { input: formatCoreInput(test, core), expected: formatCoreExpected(test) }; },
    getErrors: function () { return S.errors.slice(); },
    ZERO_AI_OPTIONS: PRACTICE_EDITOR_OPTIONS,
    api: api
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function () { boot(); });
  } else {
    boot();
  }
})();
