/* ============================================================================
 * handcraft-llm-kernels · 本地单页刷题台
 * ----------------------------------------------------------------------------
 * 零构建 / 原生 ES2020 / 无 CDN / 无 import map。
 * 依赖：
 *   - /vendor/monaco/vs/loader.js  →  Monaco Editor 0.52.2（AMD，离线内置）
 *   - /api/**                       →  FastAPI 后端（engine/server.py）
 * 结构（本文件内自顶向下）：
 *   1. 常量与零补全 Monaco 配置      2. DOM / 格式化工具
 *   3. Toast / Modal / Confirm       4. HTTP API 客户端
 *   5. Monaco 引导与 window 验收钩子  6. 导航树 / 顶栏 / 战前数学卡片
 *   7. 题目会话 / 三大模式 / 计时器   8. 判题与四重门禁终端
 *   9. 防伪追问 / 熟练度 / 放弃看参考 10. 事件绑定与启动
 * ==========================================================================*/

(function () {
  'use strict';

  /* ==========================================================================
   * 1. 常量
   * ======================================================================== */

  const APP_VERSION = '1.0.0';

  const MODE_LABEL = {
    handcraft: '白板手撕',
    bughunt: '静默排错',
    mock: '45 分钟模拟考'
  };

  const QUALITY_LABEL = { rusty: '生疏', normal: '一般', fluent: '熟练' };

  const VERDICT_ICON = { PASSED: '✔', SKIPPED_CUDA: '⊘', ASSET_ERROR: '⚠' };

  /** Gate 1-4 顺序（终端逐行渲染）。 */
  const GATE_KEYS = ['gate1', 'gate2', 'gate3', 'gate4'];

  /** 需要在验收时自检的编辑器选项 id（见 docs/API_CONTRACT.md §1）。 */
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

  const LS_KEYS = {
    mode: 'hclk.lastMode',
    problem: 'hclk.lastProblemId',
    variant: 'hclk.lastVariant'
  };

  /* --------------------------------------------------------------------------
   * 零 AI 白板：Monaco 创建选项。
   * 严格对齐 docs/API_CONTRACT.md §1 与 SPEC §4 模式 A，一个都不能少。
   * 页面加载后可用 window.__hclkEditorAudit() 读取「配置值 + 运行时生效值」。
   * ------------------------------------------------------------------------ */
  const ZERO_AI_OPTIONS = {
    value: '# 正在载入题目…\n',
    language: 'python',
    theme: 'vs-dark',
    automaticLayout: true,
    minimap: { enabled: false },
    fontSize: 14,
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

    /* —— 零 AI 白板：以下配置一个都不能少 —— */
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
    /* 中文注释/全角标点很多，关闭 unicode 高亮框，保持白板视觉干净 */
    unicodeHighlight: {
      ambiguousCharacters: false,
      invisibleCharacters: false,
      nonBasicASCII: false,
      includeComments: false,
      includeStrings: false,
      allowedLocales: { _os: true }
    }
  };

  /* ==========================================================================
   * 2. DOM / 格式化工具
   * ======================================================================== */

  const ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

  function $(selector, root) {
    return (root || document).querySelector(selector);
  }

  function $$(selector, root) {
    return Array.prototype.slice.call((root || document).querySelectorAll(selector));
  }

  /** 全字段 HTML 转义：所有来自后端 / 用户输入的自由文本都必须经过它。 */
  function esc(value) {
    if (value === null || value === undefined) return '';
    return String(value).replace(/[&<>"']/g, function (ch) { return ESCAPES[ch]; });
  }

  function fmtClock(totalSec) {
    const seconds = Math.max(0, Math.round(Number(totalSec) || 0));
    const minutes = Math.floor(seconds / 60);
    const rest = seconds % 60;
    return String(minutes).padStart(2, '0') + ':' + String(rest).padStart(2, '0');
  }

  function fmtNum(value) {
    if (value === null || value === undefined || value === '') return '—';
    const num = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(num)) return String(value);
    if (num === 0) return '0';
    const abs = Math.abs(num);
    if (abs >= 1e-3 && abs < 1e5) return String(Number(num.toPrecision(4)));
    return num.toExponential(2);
  }

  function fmtMs(value) {
    const num = Number(value);
    return Number.isFinite(num) ? num.toFixed(3) + ' ms' : '—';
  }

  function fmtSec(value) {
    const num = Number(value);
    return Number.isFinite(num) ? num.toFixed(3) + ' s' : '—';
  }

  function fmtDateTime(value) {
    if (!value) return '—';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return String(value);
    const pad = function (num) { return String(num).padStart(2, '0'); };
    return date.getFullYear() + '-' + pad(date.getMonth() + 1) + '-' + pad(date.getDate()) +
      ' ' + pad(date.getHours()) + ':' + pad(date.getMinutes());
  }

  function fmtShapeValue(value) {
    if (value === null || value === undefined || value === '') return '';
    if (Array.isArray(value)) return JSON.stringify(value);
    if (typeof value === 'object') {
      try { return JSON.stringify(value); } catch (err) { return String(value); }
    }
    return String(value);
  }

  /** 把 harness._shape_hint 的结构压缩成一行可读文本。 */
  function shapeHintText(hint) {
    if (hint === null || hint === undefined) return '—';
    if (typeof hint === 'string') return hint;
    try {
      if (hint.shape !== undefined || hint.dtype !== undefined) {
        return 'shape=' + JSON.stringify(hint.shape) + '  dtype=' + String(hint.dtype);
      }
      return JSON.stringify(hint);
    } catch (err) {
      return String(hint);
    }
  }

  function normalizeVariant(value) {
    return Number(value) === 2 ? 2 : 1;
  }

  function randomVariant() {
    return Math.random() < 0.5 ? 1 : 2;
  }

  function toneOfVerdict(verdict) {
    if (verdict === 'PASSED') return 'pass';
    if (verdict === 'SKIPPED_CUDA') return 'skip';
    if (verdict === 'ASSET_ERROR') return 'neutral';
    return 'fail';
  }

  /* ==========================================================================
   * 3. 全局状态
   * ======================================================================== */

  const S = {
    version: APP_VERSION,
    curriculum: null,
    env: null,
    mode: 'handcraft',
    problem: null,
    variant: null,
    judging: false,
    loading: false,
    modeBusy: false,
    sessionReady: false,
    loadToken: 0,
    problemStartedAt: 0,
    lastResult: null,
    mock: null,
    dueOnly: false,
    collapsedTracks: new Set(),
    editor: null,
    submitIdleHtml: '提交核验',
    timer: { id: null, total: 0, remaining: 0, expired: false }
  };

  /** 最近一次 surrender 拉到的参考实现（供「复制」按钮使用）。 */
  let lastReferenceCode = '';

  /** 模态框栈（Esc 关闭最顶层）。 */
  const modalStack = [];

  /* ==========================================================================
   * 4. Toast
   * ======================================================================== */

  const TOAST_ICONS = { success: '✔', error: '✖', warn: '⚠', info: 'ℹ' };

  function toast(message, kind, ttl) {
    const wrap = $('#toastWrap');
    if (!wrap) return;
    const type = kind || 'info';
    const node = document.createElement('div');
    node.className = 'toast toast-' + type;
    node.innerHTML = '<span class="toast-icon">' + (TOAST_ICONS[type] || 'ℹ') + '</span>' +
      '<span class="toast-text">' + esc(message) + '</span>';
    wrap.appendChild(node);
    window.requestAnimationFrame(function () { node.classList.add('show'); });
    const remove = function () {
      if (!node.isConnected) return;
      node.classList.remove('show');
      window.setTimeout(function () { node.remove(); }, 260);
    };
    window.setTimeout(remove, typeof ttl === 'number' ? ttl : 4200);
    node.addEventListener('click', remove);
  }

  /* ==========================================================================
   * 5. Modal / Confirm
   * ======================================================================== */

  /**
   * 创建一个模态框。
   * spec: { title, titleHtml, subtitle(HTML 片段), bodyHtml, footerHtml, wide,
   *         closeOnBackdrop, onMount(handle), onClose() }
   * 注意：title 会被转义；titleHtml / subtitle / bodyHtml / footerHtml 由调用方
   * 自行保证已转义（本文件内全部通过 esc() 拼装）。
   */
  function openModal(spec) {
    const config = spec || {};
    const root = $('#modalRoot');
    const backdrop = document.createElement('div');
    backdrop.className = 'modal-backdrop';
    backdrop.innerHTML =
      '<div class="modal' + (config.wide ? ' modal-wide' : '') + '" role="dialog" aria-modal="true">' +
        '<div class="modal-head">' +
          '<div class="modal-head-main">' +
            '<h2 class="modal-title">' + (config.titleHtml || esc(config.title || '对话框')) + '</h2>' +
            (config.subtitle ? '<p class="modal-subtitle">' + config.subtitle + '</p>' : '') +
          '</div>' +
          '<button type="button" class="modal-close" data-modal-close aria-label="关闭">×</button>' +
        '</div>' +
        '<div class="modal-body" data-modal-body>' + (config.bodyHtml || '') + '</div>' +
        (config.footerHtml ? '<div class="modal-foot">' + config.footerHtml + '</div>' : '') +
      '</div>';
    root.appendChild(backdrop);

    const handle = {
      el: backdrop,
      body: backdrop.querySelector('[data-modal-body]'),
      close: function () {
        if (!backdrop.isConnected) return;
        backdrop.remove();
        const index = modalStack.indexOf(handle);
        if (index >= 0) modalStack.splice(index, 1);
        if (typeof config.onClose === 'function') {
          try { config.onClose(); } catch (err) { /* 关闭回调异常不应影响页面 */ }
        }
      }
    };
    modalStack.push(handle);

    backdrop.addEventListener('click', function (event) {
      if (event.target.closest('[data-modal-close]')) { handle.close(); return; }
      if (event.target === backdrop && config.closeOnBackdrop !== false) handle.close();
    });

    if (typeof config.onMount === 'function') {
      try { config.onMount(handle); } catch (err) {
        toast('对话框初始化异常：' + (err && err.message ? err.message : err), 'error');
      }
    }
    const focusTarget = backdrop.querySelector('[data-autofocus]') || backdrop.querySelector('.modal-close');
    if (focusTarget && typeof focusTarget.focus === 'function') focusTarget.focus();
    return handle;
  }

  function closeTopModal() {
    const handle = modalStack[modalStack.length - 1];
    if (handle) handle.close();
  }

  function confirmDialog(title, message, okLabel) {
    return new Promise(function (resolve) {
      let settled = false;
      let handle = null;
      const finish = function (value) {
        if (settled) return;
        settled = true;
        if (handle) handle.close();
        resolve(value);
      };
      handle = openModal({
        title: '确认操作',
        titleHtml: '⚠ ' + esc(title),
        bodyHtml: '<p class="report-line">' + esc(message) + '</p>',
        footerHtml: '<span class="modal-foot-note">该操作不可撤销</span>' +
          '<span style="flex:1 1 auto"></span>' +
          '<button type="button" class="btn btn-ghost" data-modal-close data-autofocus>取消</button>' +
          '<button type="button" class="btn btn-warn" data-confirm-ok>' + esc(okLabel || '确定') + '</button>',
        onClose: function () {
          if (!settled) { settled = true; resolve(false); }
        }
      });
      handle.el.addEventListener('click', function (event) {
        if (event.target.closest('[data-confirm-ok]')) {
          event.stopPropagation();
          finish(true);
        }
      });
    });
  }

  /* ==========================================================================
   * 6. HTTP API
   * ======================================================================== */

  class ApiError extends Error {
    constructor(message, status, data) {
      super(message);
      this.name = 'ApiError';
      this.status = status || 0;
      this.data = data || null;
    }
  }

  async function api(path, options) {
    const opts = options || {};
    const init = { method: opts.method || 'GET', headers: Object.assign({}, opts.headers || {}) };
    if (opts.body !== undefined && opts.body !== null) {
      init.body = typeof opts.body === 'string' ? opts.body : JSON.stringify(opts.body);
      init.headers['Content-Type'] = 'application/json';
    }
    let response;
    try {
      response = await fetch(path, init);
    } catch (err) {
      throw new ApiError('网络请求失败：' + path + '（' + ((err && err.message) || '网络错误') + '）', 0);
    }
    let data = null;
    let text = '';
    try { text = await response.text(); } catch (err) { text = ''; }
    if (text) {
      try { data = JSON.parse(text); } catch (err) { data = null; }
    }
    if (!response.ok) {
      let detail = '';
      if (data && data.detail !== undefined && data.detail !== null) {
        detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
      } else {
        detail = text.slice(0, 400);
      }
      throw new ApiError('[HTTP ' + response.status + '] ' + (detail || response.statusText || '请求失败'), response.status, data);
    }
    return data;
  }

  function copyText(text) {
    const payload = typeof text === 'string' ? text : String(text == null ? '' : text);
    if (!payload) { toast('没有可复制的内容', 'warn', 2200); return Promise.resolve(false); }
    const fallbackCopy = function () {
      try {
        const area = document.createElement('textarea');
        area.value = payload;
        area.setAttribute('readonly', 'readonly');
        area.style.position = 'fixed';
        area.style.top = '-1000px';
        area.style.opacity = '0';
        document.body.appendChild(area);
        area.select();
        const ok = document.execCommand('copy');
        area.remove();
        toast(ok ? '已复制到剪贴板' : '复制失败，请手动选择文本', ok ? 'success' : 'warn', 2600);
        return ok;
      } catch (err) {
        toast('复制失败：' + ((err && err.message) || err), 'error', 4000);
        return false;
      }
    };
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      return navigator.clipboard.writeText(payload).then(function () {
        toast('已复制到剪贴板', 'success', 2200);
        return true;
      }).catch(function () { return fallbackCopy(); });
    }
    return Promise.resolve(fallbackCopy());
  }

  /* ==========================================================================
   * 7. Monaco 引导（零补全）+ 验收钩子
   * ======================================================================== */

  function setEditorStatus(text, kind) {
    const node = $('#editorStatus');
    if (!node) return;
    node.textContent = text;
    node.classList.toggle('is-ok', kind === 'ok');
    node.classList.toggle('is-bad', kind === 'bad');
  }

  function getEditorValue() {
    if (S.editor) {
      try { return S.editor.getValue(); } catch (err) { /* 回退到 textarea */ }
    }
    const fallback = $('#editorFallback');
    return fallback ? fallback.value : '';
  }

  function setEditorValue(code) {
    const text = typeof code === 'string' ? code : String(code === null || code === undefined ? '' : code);
    if (S.editor) {
      try {
        S.editor.setValue(text);
        S.editor.setPosition({ lineNumber: 1, column: 1 });
        S.editor.setScrollPosition({ scrollTop: 0 });
        S.editor.pushUndoStop();
        return;
      } catch (err) { /* 回退到 textarea */ }
    }
    const fallback = $('#editorFallback');
    if (fallback) fallback.value = text;
  }

  /** 读取 Monaco 的「配置值 + 运行时生效值」，供验收与调试。 */
  function editorAudit() {
    const report = { ready: !!S.editor, config: {}, live: {} };
    AUDIT_OPTION_IDS.forEach(function (id) {
      if (Object.prototype.hasOwnProperty.call(ZERO_AI_OPTIONS, id)) {
        report.config[id] = ZERO_AI_OPTIONS[id];
      }
    });
    if (S.editor) {
      let options = null;
      try { options = S.editor.getOptions(); } catch (err) { options = null; }
      AUDIT_OPTION_IDS.forEach(function (id) {
        try {
          report.live[id] = options ? options.get(id) : 'unavailable';
        } catch (err) {
          report.live[id] = 'unavailable';
        }
      });
    }
    return report;
  }

  function mountEditorFallback(err) {
    const host = $('#editorHost');
    if (!host) return;
    const area = document.createElement('textarea');
    area.id = 'editorFallback';
    area.className = 'editor-fallback mono';
    area.spellcheck = false;
    area.setAttribute('aria-label', '代码编辑器（Monaco 降级 textarea）');
    area.value = '# Monaco 载入失败，已降级为纯文本白板（仍无任何补全）。\n';
    host.innerHTML = '';
    host.appendChild(area);
    setEditorStatus('Monaco 载入失败 · 已降级为纯文本编辑器（仍零补全）', 'bad');
    toast('Monaco 载入失败，已降级为纯文本白板：' + ((err && err.message) || err), 'warn', 8000);
  }

  async function bootstrapMonaco() {
    if (typeof window.require !== 'function') {
      throw new Error('Monaco AMD loader（/vendor/monaco/vs/loader.js）未加载');
    }
    window.MonacoEnvironment = window.MonacoEnvironment || {};
    // AMD 版本：显式指定离线 worker 入口，避免任何 CDN 回退。
    window.MonacoEnvironment.getWorkerUrl = function () {
      return '/vendor/monaco/vs/base/worker/workerMain.js';
    };
    window.require.config({ paths: { vs: '/vendor/monaco/vs' } });

    await new Promise(function (resolve, reject) {
      window.require(['vs/editor/editor.main'], resolve, function (err) {
        reject(new Error('Monaco editor.main 模块加载失败：' + ((err && err.message) || err)));
      });
    });

    const monaco = window.monaco;
    if (!monaco || !monaco.editor) throw new Error('Monaco 全局对象缺失');

    const host = $('#editor');
    if (!host) throw new Error('编辑器容器 #editor 缺失');

    S.editor = monaco.editor.create(host, ZERO_AI_OPTIONS);

    // Ctrl/Cmd + Enter：提交核验（编辑器内也生效）。
    S.editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.Enter, function () {
      handleSubmitClick();
    });
    // 白板零补全：Ctrl/Cmd + Space 什么都不做（吞掉默认补全快捷键）。
    S.editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.Space, function () {
      /* 有意为空：白板模式不提供任何词法补全 */
    });

    /* ------------------------- 验收钩子（window 全局） ------------------------ */
    window.__hclkMonaco = monaco;
    window.__hclkEditor = S.editor;
    window.__hclkEditorZeroAiOptions = Object.assign({}, ZERO_AI_OPTIONS);
    window.__hclkEditorAudit = editorAudit;

    const audit = editorAudit();
    setEditorStatus('Monaco 就绪 · 零补全 / 无参数提示 / 无悬停文档 / Ctrl+Space 已禁用', 'ok');
    const statusNode = $('#editorStatus');
    if (statusNode) statusNode.title = 'zero-AI audit: ' + JSON.stringify(audit.live);
    document.body.setAttribute('data-editor-ready', '1');
    return S.editor;
  }

  /* ==========================================================================
   * 8. 计时器
   * ======================================================================== */

  function renderTimer() {
    const timerEl = $('#timer');
    const labelEl = $('#timerLabel');
    if (!timerEl) return;
    const timer = S.timer;
    timerEl.textContent = timer.total > 0 || timer.expired ? fmtClock(timer.remaining) : '--:--';
    timerEl.classList.toggle('is-warning', !timer.expired && timer.remaining > 0 && timer.remaining <= 300);
    timerEl.classList.toggle('is-expired', !!timer.expired);
    if (labelEl) {
      labelEl.textContent = timer.expired ? '已超时' : (S.mode === 'mock' ? '模拟考剩余' : '倒计时');
    }
  }

  function clearTimer() {
    if (S.timer.id) {
      window.clearInterval(S.timer.id);
      S.timer.id = null;
    }
  }

  function resetTimer(seconds) {
    clearTimer();
    const total = Math.max(0, Math.round(Number(seconds) || 0));
    S.timer.total = total;
    S.timer.remaining = total;
    S.timer.expired = false;
    S.problemStartedAt = Date.now();
    renderTimer();
    if (total > 0) {
      S.timer.id = window.setInterval(tickTimer, 1000);
    }
  }

  function setTimerIdle() {
    clearTimer();
    S.timer.total = 0;
    S.timer.remaining = 0;
    S.timer.expired = false;
    renderTimer();
  }

  function tickTimer() {
    if (S.timer.expired) { clearTimer(); return; }
    S.timer.remaining = Math.max(0, S.timer.remaining - 1);
    if (S.timer.remaining <= 0) {
      S.timer.remaining = 0;
      S.timer.expired = true;
      clearTimer();
      renderTimer();
      onTimerExpired();
      return;
    }
    renderTimer();
  }

  function onTimerExpired() {
    const banner = $('#timerBanner');
    if (S.mode === 'mock') {
      if (banner) {
        banner.hidden = false;
        banner.className = 'banner banner-danger';
        banner.textContent = '⏰ 45 分钟已到！时间用尽，请点击「交卷 · 核验报告」生成核验报告（代码不会被自动清空）。';
      }
      const paperBtn = $('#btnSubmitPaper');
      if (paperBtn) paperBtn.classList.add('is-pulse');
      toast('⏰ 模拟考时间到，请交卷生成核验报告', 'warn', 7000);
      return;
    }
    if (banner) {
      banner.hidden = false;
      banner.className = 'banner banner-warn';
      banner.textContent = '⏰ 倒计时结束（已超时）。可以继续作答并提交，系统会记录实际用时；代码不会被自动清空。';
    }
    toast('⏰ 倒计时结束，可继续作答或直接提交核验', 'warn', 6000);
  }

  function hideTimerBanner() {
    const banner = $('#timerBanner');
    if (!banner) return;
    banner.hidden = true;
    banner.className = 'banner';
    banner.textContent = '';
    const paperBtn = $('#btnSubmitPaper');
    if (paperBtn) paperBtn.classList.remove('is-pulse');
  }

  function elapsedSec() {
    const base = (S.mode === 'mock' && S.mock) ? S.mock.startedAt : S.problemStartedAt;
    if (!base) return 0;
    return Math.max(1, Math.round((Date.now() - base) / 1000));
  }

  /* ==========================================================================
   * 9. 顶栏 / 导航树
   * ======================================================================== */

  function allProblemSummaries() {
    const out = [];
    const tracks = (S.curriculum && S.curriculum.tracks) || [];
    tracks.forEach(function (track) {
      (track.problems || []).forEach(function (problem) { out.push(problem); });
    });
    return out;
  }

  function findProblemSummary(problemId) {
    if (!problemId) return null;
    const list = allProblemSummaries();
    for (let i = 0; i < list.length; i += 1) {
      if (list[i].id === problemId) return list[i];
    }
    return null;
  }

  /** 当前环境无 CUDA 且题目要求 CUDA → 提交会被后端判为 SKIPPED_CUDA。 */
  function isCudaBlocked(problemMeta) {
    if (!problemMeta || !problemMeta.requires_cuda) return false;
    const env = S.env || (S.curriculum && S.curriculum.environment) || {};
    return env.cuda_available === false;
  }

  function activeProblemIds() {
    if (S.mode === 'mock') {
      if (!S.mock) return [];
      return S.mock.items.map(function (item) { return item.problem.id; });
    }
    return S.problem ? [S.problem.problem.id] : [];
  }

  function currentProblemId() {
    if (S.mode === 'mock') {
      if (S.mock && S.mock.items[S.mock.active]) return S.mock.items[S.mock.active].problem.id;
      return null;
    }
    return S.problem ? S.problem.problem.id : null;
  }

  function renderTopbar() {
    const curriculum = S.curriculum;
    if (!curriculum) return;
    const env = curriculum.environment || S.env || {};
    const cuda = !!env.cuda_available;
    const badges = [];
    badges.push(
      '<span class="env-badge ' + (cuda ? 'gpu' : 'cpu') + '" title="' + esc(env.gpu_label || '') + '">' +
      (cuda ? '🟢 GPU' : '🖥 CPU') + ' · ' + esc(cuda ? (env.device_name || 'GPU') : 'CPU 回退') +
      '</span>'
    );
    badges.push('<span class="env-badge" title="PyTorch 版本">torch ' + esc(env.torch_version || '未探测') + '</span>');
    if (env.triton_version) {
      badges.push('<span class="env-badge" title="Triton 版本">triton ' + esc(env.triton_version) + '</span>');
    }
    if (cuda) {
      badges.push('<span class="env-badge gpu" title="CUDA 版本">CUDA ' + esc(env.cuda_version || '') + '</span>');
    }
    const envNode = $('#envBadges');
    if (envNode) envNode.innerHTML = badges.join('');

    const stats = curriculum.stats || {};
    const total = allProblemSummaries().length;
    const statsNode = $('#topStats');
    if (statsNode) {
      statsNode.innerHTML =
        '<span class="stat">白板 <b>' + esc(stats.solved_handcraft || 0) + '</b>/' + total + '</span>' +
        '<span class="stat">排错 <b>' + esc(stats.solved_bughunt || 0) + '</b>/' + total + '</span>' +
        '<span class="stat">通过率 <b>' + esc(stats.pass_rate === null || stats.pass_rate === undefined ? 0 : stats.pass_rate) + '</b>%</span>' +
        '<span class="stat">尝试 <b>' + esc(stats.total_attempts || 0) + '</b> 次</span>';
    }
    const dueCount = Array.isArray(curriculum.due_problems)
      ? curriculum.due_problems.length
      : (stats.due_reviews || 0);
    const dueNode = $('#dueCount');
    if (dueNode) dueNode.textContent = String(dueCount);
    const dueChip = $('#dueChip');
    if (dueChip) {
      dueChip.classList.toggle('is-hot', dueCount > 0);
      dueChip.classList.toggle('is-active-filter', !!S.dueOnly);
      dueChip.title = S.dueOnly ? '点击取消「只看待复习」筛选' : '点击只看今日待复习题目';
    }
  }

  function renderSidebarSum() {
    const list = allProblemSummaries();
    const solvedHandcraft = list.filter(function (p) { return p.state && p.state.handcraft_passed; }).length;
    const solvedBughunt = list.filter(function (p) { return p.state && p.state.bughunt_passed; }).length;
    const due = (S.curriculum && S.curriculum.due_problems ? S.curriculum.due_problems.length : 0);
    const node = $('#sidebarSum');
    if (node) {
      node.textContent = '白板 ' + solvedHandcraft + '/' + list.length + ' · 排错 ' + solvedBughunt + ' · 待复习 ' + due;
    }
  }

  function renderNavItem(problem) {
    const state = problem.state || {};
    const dueSet = (S.curriculum && S.curriculum.due_problems) || [];
    const due = !!state.due || dueSet.indexOf(problem.id) >= 0;
    const badges = [];
    badges.push('<span class="badge badge-hc' + (state.handcraft_passed ? ' on' : '') + '" title="白板手撕通关">' +
      (state.handcraft_passed ? '白' : '白') + '</span>');
    badges.push('<span class="badge badge-bh' + (state.bughunt_passed ? ' on' : '') + '" title="静默排错通关">排</span>');
    if (due) badges.push('<span class="badge badge-due" title="今日待复习">🔁</span>');
    if (problem.requires_cuda) badges.push('<span class="badge badge-cuda" title="需要 CUDA 环境（无 CUDA 时优雅跳过）">CUDA</span>');
    const sub = [problem.difficulty || '—', (problem.time_limit_min || '?') + 'min'];
    if (state.best_time_sec) sub.push('best ' + fmtClock(state.best_time_sec));
    return '<button type="button" class="nav-item" data-problem="' + esc(problem.id) + '" title="' +
      esc(problem.id + ' · ' + (problem.title || '')) + '">' +
      '<span class="nav-id mono">' + esc(problem.id) + '</span>' +
      '<span class="nav-item-main">' +
        '<span class="nav-title">' + esc(problem.title || '') + '</span>' +
        '<span class="nav-sub mono">' + esc(sub.join(' · ')) + '</span>' +
      '</span>' +
      '<span class="nav-badges">' + badges.join('') + '</span>' +
      '</button>';
  }

  function renderNav() {
    const nav = $('#navTree');
    if (!nav) return;
    const curriculum = S.curriculum;
    if (!curriculum) {
      nav.innerHTML = '<p class="empty">正在载入题库…</p>';
      return;
    }
    const dueSet = curriculum.due_problems || [];
    const tracks = curriculum.tracks || [];
    const html = tracks.map(function (track) {
      const all = track.problems || [];
      const visible = all.filter(function (problem) {
        if (!S.dueOnly) return true;
        return (problem.state && problem.state.due) || dueSet.indexOf(problem.id) >= 0;
      });
      if (!visible.length) return '';
      const handcraftPassed = all.filter(function (p) { return p.state && p.state.handcraft_passed; }).length;
      const bughuntPassed = all.filter(function (p) { return p.state && p.state.bughunt_passed; }).length;
      const collapsed = S.collapsedTracks.has(track.id);
      const head = '<button type="button" class="nav-track-head" aria-expanded="' + (collapsed ? 'false' : 'true') + '">' +
        '<span class="track-id">' + esc(track.id) + '</span>' +
        '<span class="track-name" title="' + esc(track.name || '') + '">' + esc(track.name || '') + '</span>' +
        (track.requires_cuda ? '<span class="track-cuda">需 CUDA</span>' : '') +
        '<span class="track-count">' + handcraftPassed + '白/' + bughuntPassed + '排 · ' + all.length + '</span>' +
        '</button>';
      const items = visible.map(renderNavItem).join('');
      return '<section class="nav-track' + (collapsed ? ' is-collapsed' : '') + '" data-track="' + esc(track.id) + '">' +
        head + '<div class="nav-items">' + items + '</div></section>';
    }).join('');
    nav.innerHTML = html || '<p class="empty">' + (S.dueOnly ? '今天没有待复习题目 🎉' : '题库尚未生成任何题目资产') + '</p>';
    markActiveNav();
  }

  function markActiveNav() {
    const ids = activeProblemIds();
    const locked = S.mode === 'mock' && !(S.mock && S.mock.finished);
    $$('#navTree .nav-item').forEach(function (node) {
      const id = node.getAttribute('data-problem');
      node.classList.toggle('is-active', ids.indexOf(id) >= 0);
      node.classList.toggle('is-locked', locked);
    });
  }

  function updateModeButtons() {
    $$('#modeSwitch .mode-btn').forEach(function (button) {
      const active = button.getAttribute('data-mode') === S.mode;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-selected', String(active));
    });
  }

  /* ==========================================================================
   * 10. 战前数学与维度卡片（只有公式 / shape / dtype / 禁止 API）
   * ======================================================================== */

  function ioRow(kind, item) {
    const data = (item && typeof item === 'object') ? item : { name: String(item) };
    return '<tr>' +
      '<td><span class="io-role io-' + kind + '">' + (kind === 'input' ? '输入' : '输出') + '</span></td>' +
      '<td class="mono">' + esc(data.name || '') + '</td>' +
      '<td class="mono">' + esc(fmtShapeValue(data.shape)) + '</td>' +
      '<td class="mono">' + esc(fmtShapeValue(data.dtype)) + '</td>' +
      '<td class="muted">' + esc(data.note || '') + '</td>' +
      '</tr>';
  }

  function renderIoContract(io) {
    if (!io || typeof io !== 'object') return '<p class="muted">（本题未提供 io 契约）</p>';
    const inputs = Array.isArray(io.inputs) ? io.inputs : null;
    const outputs = Array.isArray(io.outputs) ? io.outputs : null;
    if (!inputs && !outputs) {
      let text = '';
      try { text = JSON.stringify(io, null, 2); } catch (err) { text = String(io); }
      return '<pre class="formula">' + esc(text) + '</pre>';
    }
    const rows = [];
    (inputs || []).forEach(function (item) { rows.push(ioRow('input', item)); });
    (outputs || []).forEach(function (item) { rows.push(ioRow('output', item)); });
    return '<table class="io-table"><thead><tr>' +
      '<th>方向</th><th>名称</th><th>shape</th><th>dtype</th><th>说明</th>' +
      '</tr></thead><tbody>' + rows.join('') + '</tbody></table>';
  }

  function renderMathCard(problemMeta) {
    const body = $('#mathBody');
    if (!body) return;
    const problem = problemMeta || {};
    const formula = problem.core_formula || '';
    const roofline = problem.roofline || '';
    const banned = Array.isArray(problem.banned_calls) ? problem.banned_calls : [];
    const blocks = [];
    blocks.push('<div class="math-block">' +
      '<div class="math-block-title">core_formula · <b>核心公式</b></div>' +
      (formula
        ? '<pre class="formula">' + esc(String(formula).trim()) + '</pre>'
        : '<p class="muted">（本题未提供核心公式）</p>') +
      '</div>');
    blocks.push('<div class="math-block">' +
      '<div class="math-block-title">io_contract · <b>输入输出维度契约</b></div>' +
      renderIoContract(problem.io_contract) +
      '</div>');
    blocks.push('<div class="math-block">' +
      '<div class="math-block-title">roofline · <b>性能上界与访存账本</b></div>' +
      (roofline
        ? '<pre class="roofline">' + esc(String(roofline).trim()) + '</pre>'
        : '<p class="muted">（本题未提供 roofline 分析）</p>') +
      '</div>');
    blocks.push('<div class="math-block">' +
      '<div class="math-block-title">banned_calls · <b>Gate 1 禁用 API</b></div>' +
      (banned.length
        ? '<div class="banned">' + banned.map(function (name) { return '<code>' + esc(name) + '</code>'; }).join('') + '</div>'
        : '<p class="muted">本题无额外禁用 API</p>') +
      '</div>');
    body.innerHTML = blocks.join('');
  }

  /* ==========================================================================
   * 11. 题目头部 / 模式条 / 会话切换
   * ======================================================================== */

  function tag(text, tone) {
    return '<span class="p-tag' + (tone ? ' tone-' + tone : '') + '">' + esc(text) + '</span>';
  }

  function renderProblemHead() {
    const data = S.problem;
    if (!data) return;
    const problem = data.problem || {};
    const summary = findProblemSummary(problem.id) || {};
    const state = summary.state || problem.state || {};
    const crumb = $('#problemCrumb');
    if (crumb) {
      crumb.innerHTML =
        '<span class="crumb-track">' + esc(problem.track || '—') + '</span>' +
        '<span class="crumb-sep">/</span>' +
        '<span class="mono">' + esc(problem.id || '—') + '</span>' +
        '<span class="crumb-sep">/</span>' +
        '<span>' + esc(MODE_LABEL[data.mode || S.mode] || '') + '</span>';
    }
    const titleNode = $('#problemTitle');
    if (titleNode) titleNode.textContent = problem.title || problem.id || '—';

    const tags = [];
    tags.push(tag('难度 ' + (problem.difficulty || '—'), 'diff'));
    if (problem.time_limit_min) tags.push(tag(problem.time_limit_min + ' 分钟限时'));
    if (problem.requires_grad) tags.push(tag('含反向梯度校验', 'grad'));
    if (problem.requires_cuda) tags.push(tag('需要 CUDA', 'cuda'));
    if (data.variant) tags.push(tag('Bug 变体 ' + data.variant, 'variant'));
    if (problem.defense_question_count) tags.push(tag('防伪追问 ×' + problem.defense_question_count));
    if (problem.silent_bug_count) tags.push(tag('静默 Bug ×' + problem.silent_bug_count, 'bug'));
    if (state.handcraft_passed) tags.push(tag('✔ 白板已通关', 'pass'));
    if (state.bughunt_passed) tags.push(tag('✔ 排错已通关', 'pass'));
    if (state.due) tags.push(tag('🔁 今日待复习', 'diff'));
    if (state.best_time_sec) tags.push(tag('最好成绩 ' + fmtClock(state.best_time_sec)));
    if (data.cuda_blocked) tags.push(tag('当前无 CUDA · 提交将 SKIPPED_CUDA', 'cuda'));
    const tagsNode = $('#problemTags');
    if (tagsNode) tagsNode.innerHTML = tags.join('');

    const signatureNode = $('#problemSignature');
    if (signatureNode) {
      const signature = problem.signature || '';
      signatureNode.hidden = !signature;
      signatureNode.textContent = signature;
    }
    const fileNode = $('#editorFile');
    if (fileNode) fileNode.textContent = data.filename || '—';

    renderTimer();
  }

  function renderMockStrip() {
    const paper = S.mock;
    if (!paper) return '<div class="strip-hint">正在生成 45 分钟模拟考套卷…</div>';
    const tabs = paper.items.map(function (item, index) {
      const state = mockItemState(item);
      return '<button type="button" class="mock-tab' + (index === paper.active ? ' is-active' : '') + '" data-mock-tab="' + index + '">' +
        '<span class="mock-tab-idx">题 ' + (index + 1) + '</span>' +
        '<span class="mock-tab-id mono">' + esc(item.problem.id) + '</span>' +
        '<span class="mock-tab-role">' + esc(item.role || '') + '</span>' +
        '<span class="mock-tab-state ' + state.cls + '">' + esc(state.text) + '</span>' +
        '</button>';
    }).join('');
    const rules = (paper.rules || []).map(function (rule) { return '<span>· ' + esc(rule) + '</span>'; }).join('');
    const activeItem = paper.items[paper.active];
    const cudaNote = isCudaBlocked(activeItem ? activeItem.problem : null)
      ? '🟡 当前题需要 NVIDIA CUDA 环境：本机无 CUDA，提交后会返回 SKIPPED_CUDA（按规范优雅跳过，不计失败）。'
      : '';
    return '<div class="mock-strip">' +
      (cudaNote ? '<div class="strip-hint strip-cuda">' + cudaNote + '</div>' : '') +
      '<div class="strip-hint"><span class="strip-warn">⏱ 45 分钟模拟考</span>' +
        '<span>套卷 <b class="mono">' + esc(paper.paperId) + '</b> · 共 ' + paper.items.length + ' 题 · ' +
        (paper.finished ? '<b>已交卷</b>' : '<b>答题中</b>') +
        ' · Ctrl/⌘ + Enter 可随时核验当前题</span></div>' +
      '<div class="mock-tabs">' + tabs + '</div>' +
      '<div class="mock-rules">' + rules + '</div>' +
      '</div>';
  }

  /** 当前载入题目在无 CUDA 环境下的黄色提示（Track 4 提交会 SKIPPED_CUDA）。 */
  function cudaBlockedHint(payload) {
    const data = payload || S.problem;
    if (!data || !data.cuda_blocked) return '';
    const note = data.cuda_note ? ' ' + data.cuda_note : '';
    return '🟡 当前环境无 NVIDIA CUDA：本题属于 Track 4 Triton 算子，提交后会返回 SKIPPED_CUDA（优雅跳过，不计失败）。' + note;
  }

  function mockItemState(item) {
    if (S.mock && S.mock.submitting) return { cls: 'st-busy', text: '核验中…' };
    if (item.error && !item.result) return { cls: 'st-fail', text: '请求失败' };
    if (item.result) {
      const verdict = String(item.result.verdict || 'UNKNOWN');
      const tone = toneOfVerdict(verdict);
      const cls = tone === 'pass' ? 'st-pass' : (tone === 'skip' ? 'st-skip' : 'st-fail');
      return { cls: cls, text: verdict };
    }
    return { cls: '', text: '未核验' };
  }

  function renderModeStrip() {
    const strip = $('#modeStrip');
    if (!strip) return;
    if (S.mode === 'mock') {
      strip.innerHTML = renderMockStrip();
      return;
    }
    const data = S.problem;
    if (!data) { strip.innerHTML = ''; return; }
    const cudaHint = cudaBlockedHint(data);
    const cudaHtml = cudaHint ? '<div class="strip-hint strip-cuda">' + esc(cudaHint) + '</div>' : '';
    if (S.mode === 'bughunt') {
      const variant = normalizeVariant(S.variant || 1);
      strip.innerHTML =
        cudaHtml +
        '<div class="strip-hint"><span class="strip-warn">🕵 静默排错</span>' +
        '<span>当前载入的是一份 <b>可以运行、但数值 / 梯度 / 掩码静默出错</b> 的实现；' +
        '界面<b>绝不显示 Bug 根因</b>。定位缺陷后直接提交核验（限时 15 分钟）。</span></div>' +
        '<div class="variant-bar">' +
          '<span class="variant-label">Bug 变体</span>' +
          '<button type="button" class="variant-btn' + (variant === 1 ? ' is-active' : '') + '" data-variant="1">变体 1</button>' +
          '<button type="button" class="variant-btn' + (variant === 2 ? ' is-active' : '') + '" data-variant="2">变体 2</button>' +
          '<button type="button" class="variant-btn" data-variant="random">🎲 随机</button>' +
          '<span class="variant-label">切换变体会重新载入源码并重置倒计时</span>' +
        '</div>';
      return;
    }
    strip.innerHTML =
      cudaHtml +
      '<div class="strip-hint"><span style="color:var(--accent)">✍ 白板手撕</span>' +
      '<span>从 <b class="mono">starter.py</b> 空白模板开始；编辑器已关闭全部 AI 补全 / 参数提示 / 悬停文档。' +
      '先展开上方「战前数学与维度卡片」推演 shape，再动手实现。</span></div>';
  }

  function restoreSubmitButton() {
    const button = $('#btnSubmit');
    if (!button) return;
    button.innerHTML = S.submitIdleHtml;
    button.disabled = !S.problem || S.judging;
  }

  function showSession(data, options) {
    const opts = options || {};
    const payload = data || {};
    S.problem = payload;
    S.sessionReady = true;
    if (payload.mode !== 'mock' && payload.problem && payload.problem.id) {
      try { localStorage.setItem(LS_KEYS.problem, payload.problem.id); } catch (err) { /* 忽略隐私模式 */ }
    }
    setEditorValue(payload.code || '');
    renderProblemHead();
    renderModeStrip();
    renderMathCard(payload.problem || {});
    if (opts.resetTimerSec !== null && opts.resetTimerSec !== undefined) {
      resetTimer(opts.resetTimerSec);
    }
    hideTimerBanner();
    renderIdleTerminal();
    S.lastResult = null;
    restoreSubmitButton();
    markActiveNav();
  }

  async function loadProblem(problemId, options) {
    const opts = options || {};
    const mode = opts.mode || S.mode;
    if (mode === 'mock') return loadMockPaper();
    S.loadToken += 1;
    const token = S.loadToken;
    S.loading = true;
    const submitButton = $('#btnSubmit');
    if (submitButton) submitButton.disabled = true;
    try {
      const params = new URLSearchParams();
      params.set('mode', mode);
      let variant = null;
      if (mode === 'bughunt') {
        const candidate = opts.variant !== undefined && opts.variant !== null
          ? opts.variant
          : (Number(localStorage.getItem(LS_KEYS.variant)) || randomVariant());
        variant = normalizeVariant(candidate);
        params.set('variant', String(variant));
      }
      const data = await api('/api/problem/' + encodeURIComponent(problemId) + '?' + params.toString());
      if (token !== S.loadToken) return false;
      S.mode = mode;
      S.variant = mode === 'bughunt' ? normalizeVariant(data.variant || variant) : null;
      if (mode === 'bughunt') {
        try { localStorage.setItem(LS_KEYS.variant, String(S.variant)); } catch (err) { /* 忽略 */ }
      }
      try { localStorage.setItem(LS_KEYS.mode, mode); } catch (err) { /* 忽略 */ }
      updateModeButtons();
      showSession(data, { resetTimerSec: data.timer_sec });
      return true;
    } catch (err) {
      if (token !== S.loadToken) return false;
      if (!opts.quiet) {
        toast('题目载入失败（' + problemId + '）：' + ((err && err.message) || err), 'error', 8000);
        const button = $('#btnSubmit');
        if (button) button.disabled = true;
      }
      return false;
    } finally {
      if (token === S.loadToken) S.loading = false;
    }
  }

  async function loadCurriculum() {
    const data = await api('/api/curriculum');
    S.curriculum = data;
    S.env = data.environment || S.env || {};
    renderTopbar();
    renderNav();
    renderSidebarSum();
    return data;
  }

  let refreshHandle = null;

  /** 通关 / 打卡后静默刷新徽章与待复习标记（去抖）。 */
  function refreshCurriculumQuietly() {
    if (refreshHandle) return;
    refreshHandle = window.setTimeout(function () {
      refreshHandle = null;
      loadCurriculum().then(function () {
        renderProblemHead();
        if (S.mode === 'mock') renderModeStrip();
      }).catch(function () { /* 静默：徽章刷新失败不影响主流程 */ });
    }, 120);
  }

  /* ==========================================================================
   * 12. 模拟考（45 分钟套卷）
   * ======================================================================== */

  function mockSessionPayload(item) {
    const summary = findProblemSummary(item.problem.id) || {};
    const meta = Object.assign({}, item.problem, { state: summary.state || {} });
    return {
      problem: meta,
      mode: 'mock',
      variant: null,
      code: item.code,
      filename: item.filename,
      timer_sec: S.mock ? S.mock.durationSec : 2700,
      cuda_blocked: isCudaBlocked(item.problem),
      cuda_note: '',
      hint_policy: { reference_locked: true, defense_locked: true, allow_surrender: false }
    };
  }

  function saveActiveMockCode() {
    if (!S.mock || !S.sessionReady) return;
    const item = S.mock.items[S.mock.active];
    if (item) item.code = getEditorValue();
  }

  async function loadMockPaper() {
    S.loading = true;
    S.sessionReady = false;
    const submitButton = $('#btnSubmit');
    if (submitButton) submitButton.disabled = true;
    const strip = $('#modeStrip');
    if (strip) strip.innerHTML = '<div class="strip-hint"><span class="spinner"></span><span>正在生成 45 分钟模拟考套卷（Track 0 + 核心算子各 1 题）…</span></div>';
    try {
      const paper = await api('/api/mock');
      const items = Array.isArray(paper.problems) ? paper.problems : [];
      if (!items.length) {
        toast('套卷生成失败：后端没有返回任何题目', 'error', 8000);
        return false;
      }
      S.mock = {
        paperId: paper.paper_id || 'paper',
        durationSec: Number(paper.duration_sec) || 2700,
        rules: Array.isArray(paper.rules) ? paper.rules : [],
        items: items.map(function (entry) {
          return {
            problem: entry.problem,
            code: entry.code || '',
            filename: entry.filename || '',
            role: entry.role || '',
            result: null,
            error: null
          };
        }),
        active: 0,
        startedAt: Date.now(),
        finished: false,
        finishedAt: null,
        submitting: false
      };
      S.mode = 'mock';
      try { localStorage.setItem(LS_KEYS.mode, 'mock'); } catch (err) { /* 忽略 */ }
      updateModeButtons();
      const paperButton = $('#btnSubmitPaper');
      if (paperButton) {
        paperButton.hidden = false;
        paperButton.disabled = false;
        paperButton.classList.remove('is-pulse');
      }
      const exitButton = $('#btnExitMock');
      if (exitButton) exitButton.hidden = false;
      switchMockTab(0, { resetTimer: false });
      resetTimer(S.mock.durationSec);
      toast('套卷已生成：' + S.mock.items.map(function (item) { return item.problem.id; }).join(' + ') +
        ' · 45:00 开始计时', 'info', 5000);
      return true;
    } catch (err) {
      toast('模拟考套卷加载失败：' + ((err && err.message) || err), 'error', 8000);
      const button = $('#btnSubmit');
      if (button) button.disabled = true;
      return false;
    } finally {
      S.loading = false;
    }
  }

  function switchMockTab(index, options) {
    const opts = options || {};
    const paper = S.mock;
    if (!paper) return;
    const target = Number(index);
    if (!Number.isFinite(target) || target < 0 || target >= paper.items.length) return;
    if (target === paper.active && S.problem && S.problem.mode === 'mock' && S.sessionReady && !opts.force) return;
    saveActiveMockCode();
    paper.active = target;
    const item = paper.items[target];
    showSession(mockSessionPayload(item), { resetTimerSec: opts.resetTimer ? paper.durationSec : null });
    if (item.result) {
      S.lastResult = item.result;
      renderResult(item.result);
    } else if (item.error) {
      renderRequestError({ message: item.error });
    } else {
      renderIdleTerminal();
    }
    renderModeStrip();
    markActiveNav();
  }

  function submitMockProblem(index) {
    if (!S.mock) { toast('模拟考套卷尚未生成完成', 'warn'); return Promise.resolve(); }
    if (S.judging) return Promise.resolve();
    const paper = S.mock;
    const target = Number(index);
    if (!Number.isFinite(target) || target < 0 || target >= paper.items.length) return Promise.resolve();
    saveActiveMockCode();
    const item = paper.items[target];
    const code = item.code || '';
    if (!code.trim()) { toast('第 ' + (target + 1) + ' 题代码为空，无法提交', 'warn'); return Promise.resolve(); }

    setJudgingUI(true, 'JUDGING…');
    renderLoadingTerminal('正在核验第 ' + (target + 1) + ' 题：' + item.problem.id + ' …');
    return api('/api/judge', {
      method: 'POST',
      body: {
        problem_id: item.problem.id,
        code: code,
        mode: 'mock',
        variant: null,
        duration_sec: elapsedSec()
      }
    }).then(function (result) {
      item.result = result;
      item.error = null;
      if (target === paper.active) {
        S.lastResult = result;
        renderResult(result);
      }
      renderModeStrip();
      handleVerdict(result, { locked: isMockLocked() });
      refreshCurriculumQuietly();
    }).catch(function (err) {
      item.error = (err && err.message) || String(err);
      toast('第 ' + (target + 1) + ' 题判题失败：' + item.error, 'error', 8000);
      if (target === paper.active) renderRequestError(err);
      renderModeStrip();
    }).then(function () {
      setJudgingUI(false);
    });
  }

  async function submitMockPaper() {
    const paper = S.mock;
    if (!paper) { toast('模拟考套卷尚未生成完成', 'warn'); return; }
    if (paper.submitting) return;
    if (S.judging) { toast('单题核验进行中，请稍候再交卷', 'warn'); return; }
    saveActiveMockCode();
    paper.submitting = true;
    setJudgingUI(true, '交卷核验中…');
    const results = [];
    try {
      for (let index = 0; index < paper.items.length; index += 1) {
        const item = paper.items[index];
        renderLoadingTerminal('正在核验第 ' + (index + 1) + '/' + paper.items.length + ' 题：' + item.problem.id + ' …');
        try {
          const result = await api('/api/judge', {
            method: 'POST',
            body: {
              problem_id: item.problem.id,
              code: item.code || '',
              mode: 'mock',
              variant: null,
              duration_sec: elapsedSec()
            }
          });
          item.result = result;
          item.error = null;
          results.push(result);
          if (index === paper.active) {
            S.lastResult = result;
            renderResult(result);
          }
        } catch (err) {
          const message = (err && err.message) || String(err);
          item.error = message;
          results.push({
            verdict: 'REQUEST_ERROR',
            problem_id: item.problem.id,
            title: item.problem.title,
            verdict_label: '判题请求失败',
            duration_sec: elapsedSec(),
            max_abs_diff: null,
            error_summary: message
          });
          toast('第 ' + (index + 1) + ' 题判题失败：' + message, 'error', 8000);
        }
        renderModeStrip();
      }
      paper.finished = true;
      paper.finishedAt = Date.now();
      renderModeStrip();
      markActiveNav();
      openMockReport(results);
      refreshCurriculumQuietly();
      toast('📄 模拟考交卷完成，核验报告已生成', 'success', 5000);
    } finally {
      paper.submitting = false;
      setJudgingUI(false);
    }
  }

  function openMockReport(results) {
    const paper = S.mock;
    if (!paper) return;
    const done = Array.isArray(results) ? results : [];
    const failed = done.filter(function (result) { return !result || result.verdict !== 'PASSED'; });
    const shapeErrors = done.filter(function (result) { return result && result.verdict === 'SHAPE_ERROR'; }).length;
    const runtimeErrors = done.filter(function (result) { return result && result.verdict === 'RUNTIME_ERROR'; }).length;
    const totalSec = Math.max(0, Math.round(((paper.finishedAt || Date.now()) - paper.startedAt) / 1000));

    const rows = paper.items.map(function (item, index) {
      const result = done[index] || item.result;
      const verdict = result ? String(result.verdict || 'UNKNOWN') : (item.error ? 'REQUEST_ERROR' : 'NOT_SUBMITTED');
      const tone = toneOfVerdict(verdict);
      const verdictClass = tone === 'pass' ? 'stage-ok' : (tone === 'skip' ? 'stage-numerical' : 'stage-shape');
      const summaryText = result
        ? (result.error_summary || '')
        : (item.error || '未提交核验');
      return '<tr>' +
        '<td class="mono">' + esc(item.problem.id) + '</td>' +
        '<td>' + esc(item.role || '') + '</td>' +
        '<td><span class="stage ' + verdictClass + '">' + esc(verdict) + '</span></td>' +
        '<td>' + esc(result ? (result.verdict_label || '') : (item.error ? '判题请求失败' : '未提交')) + '</td>' +
        '<td class="mono">' + (result ? fmtClock(result.duration_sec) : '—') + '</td>' +
        '<td class="mono">' + (result ? fmtNum(result.max_abs_diff) : '—') + '</td>' +
        '<td class="detail">' + esc(summaryText) + '</td>' +
        '</tr>';
    }).join('');

    const summary = '<div class="report-summary">' +
      '<div class="metric"><span class="metric-label">套卷 paper_id</span><span class="metric-value mono">' + esc(paper.paperId) + '</span></div>' +
      '<div class="metric"><span class="metric-label">总耗时</span><span class="metric-value mono">' + fmtClock(totalSec) + '</span></div>' +
      '<div class="metric"><span class="metric-label">失败次数</span><span class="metric-value mono ' + (failed.length ? 'num-bad' : 'num-good') + '">' + failed.length + ' / ' + paper.items.length + '</span></div>' +
      '<div class="metric"><span class="metric-label">Shape 报错</span><span class="metric-value mono">' + shapeErrors + '</span></div>' +
      '<div class="metric"><span class="metric-label">运行期异常</span><span class="metric-value mono">' + runtimeErrors + '</span></div>' +
      '</div>';

    const verdictLine = failed.length === 0
      ? '<p class="report-line" style="color:var(--pass)">✔ 两题均通过四重门禁。交卷后「参考实现 / 防伪追问」已解锁，可退出模拟考进入白板或排错模式复盘。</p>'
      : '<p class="report-line" style="color:var(--fail)">✖ 本次套卷有 ' + failed.length + ' 题未通过四重门禁，请对照下方逐题 verdict 与 error_summary 复盘。</p>';

    openModal({
      title: '模拟考核验报告',
      titleHtml: '📄 模拟考核验报告',
      subtitle: '套卷 <span class="mono">' + esc(paper.paperId) + '</span> · 45 分钟限时 · 共 ' + paper.items.length + ' 题',
      wide: true,
      bodyHtml: summary + verdictLine +
        '<h3>逐题核验结果</h3>' +
        '<table class="case-table report-table"><thead><tr>' +
        '<th>题目</th><th>角色</th><th>verdict</th><th>结论</th><th>耗时</th><th>max_abs_diff</th><th>诊断</th>' +
        '</tr></thead><tbody>' + rows + '</tbody></table>',
      footerHtml: '<span class="modal-foot-note">交卷后「参考实现 / 防伪追问」已解锁</span>' +
        '<span style="flex:1 1 auto"></span>' +
        '<button type="button" class="btn btn-ghost" data-modal-close>关闭</button>' +
        '<button type="button" class="btn btn-warn" data-exit-mock>退出模拟考</button>'
    });
  }

  function isMockLocked() {
    return S.mode === 'mock' && !(S.mock && S.mock.finished);
  }

  async function exitMockMode() {
    if (S.judging) { toast('核验进行中，请稍候再退出', 'warn'); return; }
    if (!S.mock) { toast('当前不在模拟考模式', 'info', 2400); return; }
    if (!S.mock.finished) {
      const ok = await confirmDialog(
        '退出模拟考？',
        '本套卷尚未交卷，退出会丢弃套卷进度（已提交过的单题核验仍会写入历史记录）。',
        '退出模拟考'
      );
      if (!ok) return;
    }
    S.mock = null;
    S.sessionReady = false;
    clearTimer();
    hideTimerBanner();
    S.mode = 'handcraft';
    try { localStorage.setItem(LS_KEYS.mode, 'handcraft'); } catch (err) { /* 忽略 */ }
    updateModeButtons();
    const paperButton = $('#btnSubmitPaper');
    if (paperButton) { paperButton.hidden = true; paperButton.classList.remove('is-pulse'); }
    const exitButton = $('#btnExitMock');
    if (exitButton) exitButton.hidden = true;
    setJudgingUI(false);
    const savedId = localStorage.getItem(LS_KEYS.problem);
    const fallbackId = (allProblemSummaries()[0] || {}).id;
    const targetId = savedId || fallbackId;
    if (targetId) {
      const ok = await loadProblem(targetId, { mode: 'handcraft' });
      if (ok) toast('已退出模拟考，返回白板手撕模式', 'info', 3200);
    } else {
      renderEmptyState('题库为空');
    }
  }

  /* ==========================================================================
   * 13. 判题提交
   * ======================================================================== */

  function setJudgingUI(active, label) {
    S.judging = !!active;
    const button = $('#btnSubmit');
    if (button) {
      if (active) {
        button.disabled = true;
        button.innerHTML = '<span class="spinner"></span><span>' + esc(label || 'JUDGING…') + '</span>';
      } else {
        button.innerHTML = S.submitIdleHtml;
        button.disabled = !S.problem;
      }
    }
    const paperButton = $('#btnSubmitPaper');
    if (paperButton) paperButton.disabled = !!active;
    const exitButton = $('#btnExitMock');
    if (exitButton) exitButton.disabled = !!active;
  }

  async function handleSubmitClick() {
    if (S.judging) return;
    if (S.loading) { toast('题目正在载入，请稍候…', 'info', 2000); return; }
    if (S.mode === 'mock') {
      if (!S.mock) { toast('模拟考套卷尚未生成完成', 'warn'); return; }
      await submitMockProblem(S.mock.active);
      return;
    }
    await submitSingleProblem();
  }

  async function submitSingleProblem() {
    if (S.judging || !S.problem) return;
    const session = S.problem;
    const problemId = (session.problem && session.problem.id) || currentProblemId();
    if (!problemId) { toast('请先在左侧选择题目', 'warn'); return; }
    const code = getEditorValue();
    if (!code || !code.trim()) { toast('代码为空，无法提交核验', 'warn'); return; }
    const mode = S.mode === 'bughunt' ? 'bughunt' : 'handcraft';
    setJudgingUI(true, 'JUDGING…');
    renderLoadingTerminal('正在子进程沙盒中执行 Gate 1 → Gate 4 核验…');
    try {
      const result = await api('/api/judge', {
        method: 'POST',
        body: {
          problem_id: problemId,
          code: code,
          mode: mode,
          variant: mode === 'bughunt' ? S.variant : null,
          duration_sec: elapsedSec()
        }
      });
      S.lastResult = result;
      renderResult(result);
      handleVerdict(result, { locked: false });
      refreshCurriculumQuietly();
    } catch (err) {
      toast('判题请求失败：' + ((err && err.message) || err), 'error', 8000);
      renderRequestError(err);
    } finally {
      setJudgingUI(false);
    }
  }

  function handleVerdict(result, options) {
    const opts = options || {};
    const verdict = result && result.verdict;
    const label = (result && result.verdict_label) || verdict;
    if (verdict === 'PASSED') {
      toast('✅ ' + label + ' · 耗时 ' + fmtClock(result.duration_sec), 'success', 5200);
      if (opts.locked || isMockLocked()) {
        toast('🔒 模拟考期间防伪追问已锁定，交卷后可展开复盘', 'warn', 5200);
      } else if (result.problem_id) {
        openDefenseModal(result.problem_id);
      }
      return;
    }
    if (verdict === 'SKIPPED_CUDA') {
      toast('🟡 已优雅跳过：Track 4 需要 CUDA 环境，不计为失败', 'warn', 6500);
      return;
    }
    toast('✖ 未通过：' + label, 'error', 6500);
  }

  /* ==========================================================================
   * 14. 四重门禁终端
   * ======================================================================== */

  function renderLoadingTerminal(message) {
    const body = $('#terminalBody');
    if (!body) return;
    body.innerHTML = '<div class="term-loading"><span class="spinner"></span><span>' +
      esc(message || '正在核验…') + '</span></div>';
    const copyButton = $('#btnCopyResult');
    if (copyButton) copyButton.hidden = true;
  }

  function renderIdleTerminal(message) {
    const body = $('#terminalBody');
    if (!body) return;
    const text = message || '尚未提交。完成实现后按 <kbd>Ctrl</kbd> / <kbd>⌘</kbd> + <kbd>Enter</kbd> 触发四重门禁核验：' +
      ' Gate 1 AST 反作弊 → Gate 2 形状/边界契约 → Gate 3 数值/梯度 → Gate 4 性能与显存账本。';
    body.innerHTML = '<p class="terminal-idle">' + text + '</p>';
    const copyButton = $('#btnCopyResult');
    if (copyButton) copyButton.hidden = true;
  }

  function renderRequestError(err) {
    const body = $('#terminalBody');
    if (!body) return;
    const message = (err && err.message) || String(err);
    body.innerHTML = '<div class="term-error"><span class="term-error-label">request error</span>' +
      '<pre>' + esc(message) + '</pre></div>' +
      '<p class="terminal-idle">判题请求未完成。请确认本地服务仍在运行（<span class="mono">python -m engine.server</span>），然后重试。</p>';
    const copyButton = $('#btnCopyResult');
    if (copyButton) copyButton.hidden = false;
  }

  function renderGate(key, gate) {
    if (!gate) return '';
    const status = String(gate.status || 'PENDING').toUpperCase();
    const statusClass = status.toLowerCase();
    const extras = [];
    if (key === 'gate1' && Array.isArray(gate.violations) && gate.violations.length) {
      extras.push('<ul class="violation-list">' + gate.violations.map(function (violation) {
        const resolved = violation && violation.resolved ? ' · 替代：' + esc(violation.resolved) : '';
        return '<li>' + esc((violation && violation.name) || '?') +
          ' @ line ' + esc((violation && violation.line) || '?') + ':' + esc((violation && violation.col) || '?') +
          ' — ' + esc((violation && violation.reason) || '') + resolved + '</li>';
      }).join('') + '</ul>');
    }
    if (key === 'gate3') {
      extras.push('<div class="gate-extra">' +
        '<span>forward_max_abs_diff <b>' + fmtNum(gate.forward_max_abs_diff) + '</b></span>' +
        '<span>grad_max_abs_diff <b>' + fmtNum(gate.grad_max_abs_diff) + '</b></span>' +
        '</div>');
    }
    if (key === 'gate4' && (gate.impl_ms !== null || gate.ref_ms !== null || gate.speedup !== null)) {
      const speedup = Number(gate.speedup);
      const speedupText = Number.isFinite(speedup) ? speedup.toFixed(2) + 'x' : '—';
      extras.push('<div class="gate-extra">' +
        '<span>impl <b>' + fmtMs(gate.impl_ms) + '</b></span>' +
        '<span>ref <b>' + fmtMs(gate.ref_ms) + '</b></span>' +
        '<span>speedup <b class="speedup">' + speedupText + '</b></span>' +
        '<span>device <b>' + esc(gate.device || '—') + '</b></span>' +
        '<span>峰值显存 <b>' + (gate.impl_peak_mb !== null && gate.impl_peak_mb !== undefined ? Number(gate.impl_peak_mb).toFixed(2) + ' MB' : '—') +
        '</b> / ' + (gate.ref_peak_mb !== null && gate.ref_peak_mb !== undefined ? Number(gate.ref_peak_mb).toFixed(2) + ' MB' : '—') + '</span>' +
        '</div>');
    }
    return '<div class="gate gate-' + statusClass + '">' +
      '<div class="gate-head">' +
        '<span class="gate-key mono">' + esc(key.toUpperCase()) + '</span>' +
        '<span class="gate-title">' + esc(gate.title || '') + '</span>' +
        '<span class="gate-status">' + esc(status) + '</span>' +
      '</div>' +
      (gate.detail ? '<div class="gate-detail">' + esc(gate.detail) + '</div>' : '') +
      extras.join('') +
      '</div>';
  }

  function renderCaseTable(cases) {
    if (!Array.isArray(cases) || !cases.length) return '';
    const failedCount = cases.filter(function (entry) { return entry && entry.ok === false; }).length;
    const rows = cases.map(function (entry) {
      const item = entry || {};
      const ok = item.ok === true;
      const stage = String(item.stage || '');
      const seed = item.seed !== null && item.seed !== undefined ? ' <span class="muted">#' + esc(item.seed) + '</span>' : '';
      const grad = item.grad_max_abs_diff !== null && item.grad_max_abs_diff !== undefined
        ? ' <span class="muted">· grad=' + fmtNum(item.grad_max_abs_diff) + '</span>'
        : '';
      return '<tr class="' + (ok ? 'ok' : 'bad') + '">' +
        '<td class="mono">' + esc(item.case) + seed + '</td>' +
        '<td class="mono">' + esc(item.kind) + '</td>' +
        '<td><span class="stage stage-' + esc(stage || 'unknown') + '">' + esc(stage || '—') + '</span></td>' +
        '<td class="mono num">' + fmtNum(item.max_abs_diff) + '</td>' +
        '<td class="detail">' + esc(item.detail || '') + grad + '</td>' +
        '</tr>';
    }).join('');
    return '<div class="case-block">' +
      '<div class="case-head"><span>用例矩阵 · case_results</span>' +
      '<span class="muted">' + cases.length + ' 组用例 · ' + failedCount + ' 组失败</span></div>' +
      '<table class="case-table"><thead><tr>' +
      '<th>case</th><th>kind</th><th>stage</th><th>max_abs_diff</th><th>detail</th>' +
      '</tr></thead><tbody>' + rows + '</tbody></table>' +
      '</div>';
  }

  function renderShapeDiffs(cases) {
    if (!Array.isArray(cases)) return '';
    const bad = cases.filter(function (entry) {
      return entry && entry.ok === false && (entry.shape_expected !== undefined || entry.shape_actual !== undefined);
    });
    if (!bad.length) return '';
    return bad.slice(0, 4).map(function (entry) {
      const mismatches = Array.isArray(entry.mismatches) ? entry.mismatches : [];
      const mismatchHtml = mismatches.length
        ? '<ul class="mismatch-list">' + mismatches.map(function (item) {
          return '<li>' + esc((item && (item.detail || item.path)) || '') + '</li>';
        }).join('') + '</ul>'
        : '';
      return '<div class="shape-diff">' +
        '<div class="shape-diff-head"><span>维度对比 · dimension diff</span>' +
        '<span class="mono">' + esc(entry.case) + '</span>' +
        '<span class="stage stage-' + esc(String(entry.stage || '')) + '">' + esc(entry.stage || '') + '</span></div>' +
        '<div class="shape-diff-row"><span class="lbl">shape_expected</span><code>' + esc(shapeHintText(entry.shape_expected)) + '</code></div>' +
        '<div class="shape-diff-row bad"><span class="lbl">shape_actual</span><code>' + esc(shapeHintText(entry.shape_actual)) + '</code></div>' +
        mismatchHtml +
        '</div>';
    }).join('');
  }

  function renderResultActions(result) {
    const locked = isMockLocked();
    const parts = ['<div class="action-row">'];
    if (locked) {
      parts.push('<span class="lock-note">🔒 模拟考期间锁定参考答案与防伪追问，交卷后解锁</span>');
    } else {
      if (result.verdict === 'PASSED') {
        parts.push('<button type="button" class="btn btn-ghost" data-action="defense">🎤 查看防伪追问</button>');
      }
      parts.push('<button type="button" class="btn btn-ghost" data-action="surrender">🙈 放弃并查看参考实现</button>');
    }
    parts.push('<button type="button" class="btn btn-ghost" data-action="retry">↻ 重新核验（Ctrl/⌘+Enter）</button>');
    parts.push('</div>');
    if (result.verdict === 'PASSED' && !locked) {
      parts.push('<p class="report-line muted">通关后请完成上方「防伪追问」自检，并选择熟练度以触发艾宾浩斯复习计划。</p>');
    }
    return parts.join('');
  }

  function renderResult(result) {
    const body = $('#terminalBody');
    if (!body || !result) return;
    S.lastResult = result;
    const verdict = String(result.verdict || 'UNKNOWN');
    const tone = toneOfVerdict(verdict);
    const icon = VERDICT_ICON[verdict] || '✖';
    const label = result.verdict_label || verdict;
    const gates = result.gates || {};
    const cases = Array.isArray(result.case_results) ? result.case_results : [];
    const failedCases = cases.filter(function (entry) { return entry && entry.ok === false; }).length;
    const gate4 = gates.gate4 || {};
    const speedup = Number(gate4.speedup);
    const parts = [];

    parts.push('<div class="verdict-bar tone-' + tone + '">' +
      '<span class="verdict-icon">' + icon + '</span>' +
      '<span class="verdict-name">' + esc(verdict) + '</span>' +
      '<span class="verdict-label">' + esc(label) + '</span>' +
      '<span class="verdict-meta">耗时 ' + fmtClock(result.duration_sec) +
      ' · 计算 ' + fmtSec(result.compute_elapsed_sec) +
      ' · attempt #' + esc(result.attempt_id !== undefined && result.attempt_id !== null ? result.attempt_id : '—') +
      ' · ' + esc(MODE_LABEL[result.mode] || result.mode || '') + '</span>' +
      '</div>');

    const maxDiff = result.max_abs_diff;
    const gradDiff = result.grad_max_abs_diff;
    parts.push('<div class="metric-grid">' +
      '<div class="metric"><span class="metric-label">verdict</span>' +
      '<span class="metric-value">' + esc(verdict) + '</span></div>' +
      '<div class="metric"><span class="metric-label">max_abs_diff</span>' +
      '<span class="metric-value ' + (maxDiff === 0 ? 'num-good' : (maxDiff === null || maxDiff === undefined ? '' : 'num-bad')) + '">' +
      fmtNum(maxDiff) + '</span></div>' +
      '<div class="metric"><span class="metric-label">grad_max_abs_diff</span>' +
      '<span class="metric-value ' + (gradDiff === 0 ? 'num-good' : (gradDiff === null || gradDiff === undefined ? '' : 'num-bad')) + '">' +
      fmtNum(gradDiff) + '</span></div>' +
      '<div class="metric"><span class="metric-label">用例 / 失败</span>' +
      '<span class="metric-value">' + cases.length + ' / ' + failedCases + '</span></div>' +
      '<div class="metric"><span class="metric-label">Gate4 impl / ref</span>' +
      '<span class="metric-value">' + fmtMs(gate4.impl_ms) + ' / ' + fmtMs(gate4.ref_ms) + '</span></div>' +
      '<div class="metric"><span class="metric-label">Gate4 speedup</span>' +
      '<span class="metric-value ' + (Number.isFinite(speedup) ? (speedup >= 1 ? 'num-good' : 'num-bad') : '') + '">' +
      (Number.isFinite(speedup) ? speedup.toFixed(2) + 'x' : '—') + '</span></div>' +
      '</div>');

    if (verdict === 'SKIPPED_CUDA') {
      parts.push('<div class="cuda-notice">🟡 <b>SKIPPED_CUDA</b> · Track 4 需要 NVIDIA CUDA 环境，本项目已按规范优雅跳过该题执行，<b>不计为失败</b>。' +
        '安装 CUDA 版 torch 后重新提交即可执行完整四重门禁。</div>');
    }

    parts.push('<div class="gates">' + GATE_KEYS.map(function (key) {
      return renderGate(key, gates[key]);
    }).join('') + '</div>');

    if (result.error_summary) {
      parts.push('<div class="term-error"><span class="term-error-label">error_summary</span>' +
        '<pre>' + esc(result.error_summary) + '</pre></div>');
    }

    const shapeDiffs = renderShapeDiffs(cases);
    if (shapeDiffs) parts.push(shapeDiffs);

    parts.push(renderCaseTable(cases));
    parts.push(renderResultActions(result));

    body.innerHTML = parts.join('');
    const copyButton = $('#btnCopyResult');
    if (copyButton) copyButton.hidden = false;
    const terminal = $('#terminal');
    if (terminal && typeof terminal.scrollIntoView === 'function') {
      try { terminal.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); } catch (err) { /* 忽略 */ }
    }
  }

  function formatResultText(result) {
    if (!result) return '';
    const lines = [];
    lines.push('# handcraft-llm-kernels · 四重门禁核验结果');
    lines.push('problem : ' + (result.problem_id || '') + '  ' + (result.title || ''));
    lines.push('mode    : ' + (result.mode || '') + (result.variant ? ('  variant=' + result.variant) : ''));
    lines.push('verdict : ' + (result.verdict || '') + '  ' + (result.verdict_label || ''));
    lines.push('duration: ' + fmtClock(result.duration_sec) + ' · compute ' + fmtSec(result.compute_elapsed_sec) +
      ' · attempt #' + (result.attempt_id === undefined ? '—' : result.attempt_id));
    lines.push('max_abs_diff=' + fmtNum(result.max_abs_diff) + '  grad_max_abs_diff=' + fmtNum(result.grad_max_abs_diff));
    if (result.error_summary) {
      lines.push('');
      lines.push('--- error_summary ---');
      lines.push(String(result.error_summary));
    }
    const gates = result.gates || {};
    GATE_KEYS.forEach(function (key) {
      const gate = gates[key];
      if (!gate) return;
      lines.push('');
      lines.push('[' + key + '] ' + (gate.status || '') + '  ' + (gate.title || ''));
      if (gate.detail) lines.push('  ' + String(gate.detail).replace(/\n/g, '\n  '));
    });
    const cases = result.case_results || [];
    if (cases.length) {
      lines.push('');
      lines.push('--- case_results ---');
      cases.forEach(function (entry) {
        const expected = entry.shape_expected !== undefined && entry.shape_expected !== null
          ? ' expected=' + shapeHintText(entry.shape_expected) : '';
        const actual = entry.shape_actual !== undefined && entry.shape_actual !== null
          ? ' actual=' + shapeHintText(entry.shape_actual) : '';
        lines.push(
          String(entry.stage || '').padEnd(10) +
          String(entry.case || '').padEnd(24) +
          String(entry.kind || '').padEnd(12) +
          'max_abs_diff=' + fmtNum(entry.max_abs_diff) +
          expected + actual +
          (entry.detail ? '  ' + String(entry.detail).replace(/\n/g, '\n    ') : '')
        );
      });
    }
    return lines.join('\n');
  }

  /* ==========================================================================
   * 15. 防伪追问 + 熟练度打卡
   * ======================================================================== */

  async function openDefenseModal(problemId) {
    const id = problemId || currentProblemId();
    if (!id) { toast('请先在左侧选择题目', 'warn'); return; }
    let data;
    try {
      data = await api('/api/defense/' + encodeURIComponent(id));
    } catch (err) {
      toast('防伪追问加载失败：' + ((err && err.message) || err), 'error', 8000);
      return;
    }
    const qa = Array.isArray(data && data.defense_qa) ? data.defense_qa : [];
    const bodyHtml = qa.length
      ? qa.map(function (item, index) {
        const entry = item || {};
        return '<article class="qa">' +
          '<button type="button" class="qa-q" data-qa-toggle="' + index + '" aria-expanded="false">' +
            '<span class="qa-idx">Q' + (index + 1) + '</span>' +
            '<span class="qa-question">' + esc(entry.question || '') + '</span>' +
            '<span class="qa-caret">▸</span>' +
          '</button>' +
          '<div class="qa-body" data-qa-body="' + index + '" hidden>' +
            '<div class="qa-section"><span class="qa-label">面试官期望回答</span><p>' + esc(entry.answer || '（未提供）') + '</p></div>' +
            (entry.calculation
              ? '<div class="qa-section"><span class="qa-label">标准核算过程</span><pre>' + esc(entry.calculation) + '</pre></div>'
              : '') +
          '</div>' +
          '</article>';
      }).join('')
      : '<p class="empty">该题暂无防伪追问数据。</p>';

    const masteryButtons = Object.keys(QUALITY_LABEL).map(function (grade) {
      return '<button type="button" class="btn btn-mastery grade-' + grade + '" data-grade="' + grade +
        '" data-problem="' + esc(id) + '">' + QUALITY_LABEL[grade] + '</button>';
    }).join('');

    const handle = openModal({
      title: '面试官底层防伪追问',
      titleHtml: '🎤 面试官底层防伪追问',
      subtitle: esc(data && data.title ? data.title : id) + ' · 通过全部门禁后自动解锁 · 先自己口算，再展开核对答案与核算过程',
      bodyHtml: bodyHtml,
      footerHtml: '<span class="modal-foot-note" data-mastery-note>自评熟练度 → 写入 SQLite 并触发艾宾浩斯间隔复习</span>' +
        '<span style="flex:1 1 auto"></span>' +
        '<div class="mastery-btns" data-mastery-group>' + masteryButtons + '</div>'
    });

    handle.el.addEventListener('click', function (event) {
      const toggle = event.target.closest('[data-qa-toggle]');
      if (toggle) {
        const index = toggle.getAttribute('data-qa-toggle');
        const bodyNode = handle.el.querySelector('[data-qa-body="' + index + '"]');
        const expanded = toggle.getAttribute('aria-expanded') === 'true';
        toggle.setAttribute('aria-expanded', String(!expanded));
        if (bodyNode) bodyNode.hidden = expanded;
        return;
      }
      const gradeButton = event.target.closest('[data-grade]');
      if (gradeButton) recordMastery(gradeButton, handle);
    });
  }

  async function recordMastery(button, handle) {
    const problemId = button.getAttribute('data-problem');
    const grade = button.getAttribute('data-grade');
    const group = button.closest('[data-mastery-group]');
    if (!problemId || !grade) return;
    if (group) {
      if (group.getAttribute('data-busy') === '1') return;
      group.setAttribute('data-busy', '1');
    }
    const buttons = $$('[data-grade]', handle.el);
    buttons.forEach(function (node) { node.disabled = true; });
    button.classList.add('is-picked');
    try {
      const data = await api('/api/mastery', { method: 'POST', body: { problem_id: problemId, grade: grade } });
      const label = (data && data.label) || QUALITY_LABEL[grade] || grade;
      const mastery = (data && data.mastery) || {};
      const note = handle.el.querySelector('[data-mastery-note]');
      if (note) {
        note.textContent = '已记录「' + label + '」 · efactor ' + fmtNum(mastery.efactor) +
          ' · interval ' + (mastery.interval_days === undefined ? '—' : mastery.interval_days) + ' 天' +
          ' · 下次复习 ' + fmtDateTime(mastery.next_review_at);
      }
      toast('已记录熟练度「' + label + '」，艾宾浩斯复习计划已更新', 'success', 4800);
      refreshCurriculumQuietly();
    } catch (err) {
      toast('熟练度记录失败：' + ((err && err.message) || err), 'error', 8000);
      buttons.forEach(function (node) { node.disabled = false; });
      button.classList.remove('is-picked');
    } finally {
      if (group) group.setAttribute('data-busy', '');
    }
  }

  /* ==========================================================================
   * 16. 放弃并查看参考实现 / 排错模式根因
   * ======================================================================== */

  async function openSurrenderModal() {
    if (isMockLocked()) {
      toast('🔒 模拟考期间锁定参考答案，请先交卷', 'warn', 4200);
      return;
    }
    const problemId = currentProblemId();
    if (!problemId) { toast('请先在左侧选择题目', 'warn'); return; }
    const mode = S.mode === 'bughunt' ? 'bughunt' : 'handcraft';
    let data;
    try {
      data = await api('/api/surrender', {
        method: 'POST',
        body: {
          problem_id: problemId,
          mode: mode,
          variant: mode === 'bughunt' ? S.variant : null
        }
      });
    } catch (err) {
      toast('参考实现加载失败：' + ((err && err.message) || err), 'error', 8000);
      return;
    }
    lastReferenceCode = (data && data.reference_code) || '';
    const bugs = Array.isArray(data && data.silent_bugs) ? data.silent_bugs : [];
    const bugHtml = bugs.length
      ? '<h3>🕵 静默 Bug 根因（已放弃，解锁查看）</h3>' + bugs.map(function (bug) {
        const entry = bug || {};
        const isCurrent = S.mode === 'bughunt' && Number(entry.variant) === Number(S.variant);
        return '<div class="bug-card">' +
          '<div class="bug-card-head">' +
            '<span class="bug-variant">变体 ' + esc(entry.variant === undefined ? '?' : entry.variant) + '</span>' +
            '<span class="bug-title">' + esc(entry.title || '') + '</span>' +
            (isCurrent ? '<span class="p-tag tone-variant">当前载入变体</span>' : '') +
          '</div>' +
          (entry.root_cause ? '<p class="bug-field"><b>root_cause</b>' + esc(entry.root_cause) + '</p>' : '') +
          (entry.symptom ? '<p class="bug-field"><b>symptom</b>' + esc(entry.symptom) + '</p>' : '') +
          (entry.detection ? '<p class="bug-field"><b>detection</b>' + esc(entry.detection) + '</p>' : '') +
          '</div>';
      }).join('')
      : '';

    openModal({
      title: '参考实现',
      titleHtml: '🙈 参考实现 · reference.py',
      subtitle: esc(data && data.title ? data.title : problemId) + ' · ' + esc(problemId) + ' · 已记录一次「放弃查看参考」',
      wide: true,
      bodyHtml: '<h3>官方等价实现</h3><pre class="code-block">' + esc(lastReferenceCode) + '</pre>' + bugHtml,
      footerHtml: '<button type="button" class="btn btn-ghost" data-copy-reference>复制参考实现</button>' +
        '<span style="flex:1 1 auto"></span>' +
        '<button type="button" class="btn" data-modal-close>我已理解，关闭</button>'
    });
  }

  /* ==========================================================================
   * 17. 侧栏折叠 / 空状态
   * ======================================================================== */

  function isNarrowScreen() {
    return window.matchMedia('(max-width: 960px)').matches;
  }

  function toggleSidebar() {
    if (isNarrowScreen()) {
      const open = document.body.classList.toggle('sidebar-open');
      const scrim = $('#sidebarScrim');
      if (scrim) scrim.hidden = !open;
      return;
    }
    document.body.classList.toggle('sidebar-collapsed');
  }

  function closeMobileSidebar() {
    document.body.classList.remove('sidebar-open');
    const scrim = $('#sidebarScrim');
    if (scrim) scrim.hidden = true;
  }

  function renderEmptyState(message) {
    S.problem = null;
    S.sessionReady = false;
    setTimerIdle();
    hideTimerBanner();
    const crumb = $('#problemCrumb');
    if (crumb) crumb.textContent = '—';
    const title = $('#problemTitle');
    if (title) title.textContent = message || '暂无可用题目';
    const tags = $('#problemTags');
    if (tags) tags.innerHTML = '';
    const signature = $('#problemSignature');
    if (signature) { signature.hidden = true; signature.textContent = ''; }
    const file = $('#editorFile');
    if (file) file.textContent = '—';
    setEditorValue('');
    const submitButton = $('#btnSubmit');
    if (submitButton) submitButton.disabled = true;
    const strip = $('#modeStrip');
    if (strip) strip.innerHTML = '';
    renderIdleTerminal('无可加载的题目资产。请确认 problems/ 下已生成题目，或稍后刷新页面。');
    markActiveNav();
  }

  /* ==========================================================================
   * 18. 事件绑定
   * ======================================================================== */

  function onNavClick(event) {
    const head = event.target.closest('.nav-track-head');
    if (head) {
      const trackNode = head.closest('.nav-track');
      const trackId = trackNode ? trackNode.getAttribute('data-track') : null;
      if (trackId) {
        if (S.collapsedTracks.has(trackId)) S.collapsedTracks.delete(trackId);
        else S.collapsedTracks.add(trackId);
        renderNav();
      }
      return;
    }
    const item = event.target.closest('.nav-item[data-problem]');
    if (!item) return;
    const problemId = item.getAttribute('data-problem');
    closeMobileSidebar();
    if (S.mode === 'mock') {
      if (!(S.mock && S.mock.finished)) {
        toast('🔒 模拟考进行中，左侧题库已锁定；交卷后可退出模拟考继续刷题', 'warn', 4200);
        return;
      }
      // 已交卷：退出模拟考并切到该题的白板模式
      S.mock = null;
      S.sessionReady = false;
      clearTimer();
      hideTimerBanner();
      S.mode = 'handcraft';
      try { localStorage.setItem(LS_KEYS.mode, 'handcraft'); } catch (err) { /* 忽略 */ }
      updateModeButtons();
      const paperButton = $('#btnSubmitPaper');
      if (paperButton) { paperButton.hidden = true; paperButton.classList.remove('is-pulse'); }
      const exitButton = $('#btnExitMock');
      if (exitButton) exitButton.hidden = true;
      loadProblem(problemId, { mode: 'handcraft' });
      return;
    }
    if (S.modeBusy) return;
    loadProblem(problemId, { mode: S.mode });
  }

  function onDueFilterClick() {
    S.dueOnly = !S.dueOnly;
    renderNav();
    renderTopbar();
    selectedToastForDue();
  }

  function selectedToastForDue() {
    if (!S.dueOnly) {
      toast('已取消「只看今日待复习」筛选', 'info', 2400);
      return;
    }
    const due = (S.curriculum && S.curriculum.due_problems) || [];
    toast('已筛选今日待复习：' + due.length + ' 题' + (due.length ? '（' + due.slice(0, 6).join('、') + (due.length > 6 ? '…' : '') + '）' : ''), 'info', 3800);
  }

  async function onModeSwitchClick(event) {
    const button = event.target.closest('[data-mode]');
    if (!button) return;
    const mode = button.getAttribute('data-mode');
    if (!MODE_LABEL[mode]) return;
    try {
      await switchMode(mode);
    } catch (err) {
      toast('模式切换失败：' + ((err && err.message) || err), 'error', 8000);
    }
  }

  async function switchMode(mode) {
    if (mode === S.mode) { updateModeButtons(); return; }
    if (S.modeBusy) return;
    if (mode !== 'mock' && S.mock && !S.mock.finished) {
      const ok = await confirmDialog(
        '退出模拟考？',
        '当前套卷尚未交卷，切走会丢弃本次套卷进度（已提交的单题核验仍保留在历史记录中）。',
        '退出模拟考'
      );
      if (!ok) { updateModeButtons(); return; }
      S.mock = null;
      S.sessionReady = false;
    }
    S.modeBusy = true;
    try {
      clearTimer();
      hideTimerBanner();
      S.mode = mode;
      try { localStorage.setItem(LS_KEYS.mode, mode); } catch (err) { /* 忽略 */ }
      updateModeButtons();
      const paperButton = $('#btnSubmitPaper');
      if (paperButton) {
        paperButton.hidden = mode !== 'mock';
        paperButton.disabled = false;
        paperButton.classList.remove('is-pulse');
      }
      const exitButton = $('#btnExitMock');
      if (exitButton) exitButton.hidden = mode !== 'mock';

      if (mode === 'mock') {
        await loadMockPaper();
        return;
      }
      S.mock = null;
      S.sessionReady = false;
      const targetId = currentProblemId() ||
        localStorage.getItem(LS_KEYS.problem) ||
        (allProblemSummaries()[0] || {}).id;
      if (!targetId) { renderEmptyState('题库为空 · 请先生成题目资产'); return; }
      const variant = mode === 'bughunt' ? randomVariant() : null;
      await loadProblem(targetId, { mode: mode, variant: variant });
    } finally {
      S.modeBusy = false;
    }
  }

  function onModeStripClick(event) {
    const variantButton = event.target.closest('[data-variant]');
    if (variantButton) { onVariantPicked(variantButton.getAttribute('data-variant')); return; }
    const tabButton = event.target.closest('[data-mock-tab]');
    if (tabButton) { switchMockTab(Number(tabButton.getAttribute('data-mock-tab'))); return; }
  }

  async function onVariantPicked(rawValue) {
    if (S.mode !== 'bughunt') return;
    const problemId = currentProblemId();
    if (!problemId) { toast('请先在左侧选择题目', 'warn'); return; }
    const variant = rawValue === 'random' ? randomVariant() : normalizeVariant(Number(rawValue));
    if (variant === S.variant && rawValue !== 'random') return;
    try { localStorage.setItem(LS_KEYS.variant, String(variant)); } catch (err) { /* 忽略 */ }
    const ok = await loadProblem(problemId, { mode: 'bughunt', variant: variant });
    if (ok) toast('已载入 Bug 变体 ' + variant + '（界面不会显示根因）', 'info', 3000);
  }

  function onMathToggle() {
    const body = $('#mathBody');
    const toggle = $('#mathToggle');
    if (!body || !toggle) return;
    const willOpen = body.hidden;
    body.hidden = !willOpen;
    toggle.setAttribute('aria-expanded', String(willOpen));
  }

  function onTerminalAction(event) {
    const button = event.target.closest('[data-action]');
    if (!button) return;
    const action = button.getAttribute('data-action');
    if (action === 'retry') { handleSubmitClick(); return; }
    if (action === 'surrender') { openSurrenderModal(); return; }
    if (action === 'defense') {
      const problemId = currentProblemId();
      if (problemId) openDefenseModal(problemId);
      return;
    }
  }

  function onModalRootClick(event) {
    if (event.target.closest('[data-copy-reference]')) { copyText(lastReferenceCode); return; }
    if (event.target.closest('[data-exit-mock]')) {
      closeTopModal();
      exitMockMode();
    }
  }

  function onKeyDown(event) {
    const isEnter = event.key === 'Enter' || event.key === 'NumpadEnter';
    if ((event.ctrlKey || event.metaKey) && isEnter) {
      event.preventDefault();
      handleSubmitClick();
      return;
    }
    if (event.key === 'Escape') closeTopModal();
  }

  function onWindowError(event) {
    const message = (event && event.message) || '未知页面脚本异常';
    toast('页面脚本异常：' + message, 'error', 7000);
  }

  function onUnhandledRejection(event) {
    const reason = event && event.reason;
    const message = (reason && reason.message) || reason || '未知异步异常';
    toast('未处理的异步异常：' + message, 'error', 7000);
    if (event && typeof event.preventDefault === 'function') event.preventDefault();
  }

  function onWindowResize() {
    if (!isNarrowScreen()) closeMobileSidebar();
  }

  function bindStaticEvents() {
    const pairs = [
      ['#btnSidebar', 'click', toggleSidebar],
      ['#sidebarScrim', 'click', closeMobileSidebar],
      ['#dueChip', 'click', onDueFilterClick],
      ['#modeSwitch', 'click', onModeSwitchClick],
      ['#modeStrip', 'click', onModeStripClick],
      ['#navTree', 'click', onNavClick],
      ['#mathToggle', 'click', onMathToggle],
      ['#btnSubmit', 'click', handleSubmitClick],
      ['#btnSubmitPaper', 'click', submitMockPaper],
      ['#btnExitMock', 'click', exitMockMode],
      ['#btnCopyResult', 'click', function () { copyText(formatResultText(S.lastResult)); }],
      ['#terminalBody', 'click', onTerminalAction],
      ['#modalRoot', 'click', onModalRootClick]
    ];
    pairs.forEach(function (pair) {
      const node = $(pair[0]);
      if (!node) return;
      node.addEventListener(pair[1], function (event) {
        try {
          const outcome = pair[2](event);
          if (outcome && typeof outcome.catch === 'function') {
            outcome.catch(function (err) {
              toast('操作失败：' + ((err && err.message) || err), 'error', 7000);
            });
          }
        } catch (err) {
          toast('操作失败：' + ((err && err.message) || err), 'error', 7000);
        }
      });
    });
    document.addEventListener('keydown', onKeyDown);
    window.addEventListener('error', onWindowError);
    window.addEventListener('unhandledrejection', onUnhandledRejection);
    window.addEventListener('resize', onWindowResize);
  }

  /* ==========================================================================
   * 19. 启动
   * ======================================================================== */

  async function restoreSession() {
    if (!S.curriculum) return;
    // 深链（便于快速跳到指定题目/模式，例如 ?problem=T1-03&mode=bughunt&variant=2）
    let deepLink = null;
    try {
      const query = new URLSearchParams(window.location.search);
      const queryProblem = (query.get('problem') || '').trim();
      const queryMode = (query.get('mode') || '').trim().toLowerCase();
      const queryVariant = Number(query.get('variant')) || 0;
      if (queryProblem) {
        deepLink = {
          problemId: queryProblem,
          mode: queryMode === 'bughunt' ? 'bughunt' : 'handcraft',
          variant: queryVariant ? normalizeVariant(queryVariant) : null
        };
      }
    } catch (err) { deepLink = null; }
    let savedMode = 'handcraft';
    try {
      const stored = localStorage.getItem(LS_KEYS.mode);
      if (stored === 'bughunt') savedMode = 'bughunt';
    } catch (err) { savedMode = 'handcraft'; }
    if (deepLink) savedMode = deepLink.mode;
    S.mode = savedMode;
    updateModeButtons();
    const paperButton = $('#btnSubmitPaper');
    if (paperButton) paperButton.hidden = true;
    const exitButton = $('#btnExitMock');
    if (exitButton) exitButton.hidden = true;

    const candidateIds = [];
    if (deepLink) candidateIds.push(deepLink.problemId);
    try {
      const savedId = localStorage.getItem(LS_KEYS.problem);
      if (savedId) candidateIds.push(savedId);
    } catch (err) { /* 忽略 */ }
    allProblemSummaries().forEach(function (problem) {
      if (candidateIds.indexOf(problem.id) < 0) candidateIds.push(problem.id);
    });
    if (!candidateIds.length) {
      renderEmptyState('题库为空 · curriculum_manifest.yaml 尚未注册题目');
      return;
    }
    let variant = null;
    if (savedMode === 'bughunt') {
      if (deepLink && deepLink.variant) {
        variant = deepLink.variant;
      } else {
        let storedVariant = 0;
        try { storedVariant = Number(localStorage.getItem(LS_KEYS.variant)) || 0; } catch (err) { storedVariant = 0; }
        variant = normalizeVariant(storedVariant || randomVariant());
      }
    }
    // 题目资产可能还在并行生成：依次尝试，最多 10 次。
    const attempts = candidateIds.slice(0, 10);
    for (let index = 0; index < attempts.length; index += 1) {
      const ok = await loadProblem(attempts[index], { mode: savedMode, variant: variant, quiet: true });
      if (ok) {
        if (savedMode === 'bughunt') {
          toast('已恢复到上次的「静默排错」模式 · 随机 Bug 变体 ' + variant, 'info', 3200);
        }
        return;
      }
    }
    toast('题目资产暂不可用：problems/ 下的 starter/reference 可能仍在并行生成，稍后刷新页面即可', 'error', 9000);
    renderEmptyState('题目资产尚未生成完毕 · 其它题目可能正在并行生成，稍后刷新页面');
  }

  function bootstrap() {
    try { bindStaticEvents(); } catch (err) {
      toast('UI 事件绑定异常：' + ((err && err.message) || err), 'error', 7000);
    }
    const submitButton = $('#btnSubmit');
    if (submitButton) S.submitIdleHtml = submitButton.innerHTML;
    renderLoadingPlaceholder();

    // 验收钩子：便于在浏览器控制台 / 自动化脚本中检查状态。
    window.__hclkApp = {
      version: APP_VERSION,
      state: S,
      editorAudit: editorAudit,
      submit: handleSubmitClick
    };

    const monacoPromise = bootstrapMonaco().catch(function (err) {
      mountEditorFallback(err);
    });
    const curriculumPromise = loadCurriculum().catch(function (err) {
      toast('题库加载失败：' + ((err && err.message) || err) +
        ' · 请确认本地服务已启动（python -m engine.server）', 'error', 9000);
      renderEmptyState('题库加载失败 · 请确认本地服务正在运行');
    });

    Promise.all([monacoPromise, curriculumPromise]).then(function () {
      if (!S.curriculum) return null;
      return restoreSession().catch(function (err) {
        toast('恢复上次题目失败：' + ((err && err.message) || err), 'error', 7000);
      });
    }).catch(function (err) {
      toast('初始化失败：' + ((err && err.message) || err), 'error', 8000);
    });
  }

  /** 占位提示：题库接口返回前让编辑器和终端不要显得「死掉」。 */
  function renderLoadingPlaceholder() {
    setTimerIdle();
    const strip = $('#modeStrip');
    if (strip && !S.problem) {
      strip.innerHTML = '<div class="strip-hint"><span class="spinner"></span><span>正在载入题库与运行环境…</span></div>';
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bootstrap);
  } else {
    bootstrap();
  }
})();
