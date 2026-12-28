/* VeriFact — Frontend Logic, API Integration & Local History */

(() => {
  const HISTORY_KEY = 'verifact_recent_checks_v1';
  const MAX_HISTORY = 5;

  const SAMPLE_PRESETS = {
    real: {
      title: 'Central Bank Keeps Benchmark Interest Rate Unchanged Amid Moderating Inflation',
      text:
        'Policymakers voted unanimously on Thursday to hold the overnight lending rate steady following three consecutive months of slower consumer price growth. According to the quarterly committee statement, labor market gains remained balanced while manufacturing output posted modest improvement across regional hubs. Economists noted the central bank will continue reviewing incoming inflation and employment data before adjusting borrowing costs.',
    },
    fake: {
      title: 'BREAKING: Secret Miracle Kitchen Tonic Cures All Diseases Overnight!',
      text:
        'Shocking leaked hospital memo reveals doctors are desperately hiding a forbidden lemon and salt drink that destroys every virus and tumor in just 24 hours! Big pharma is terrified you will discover this 100 percent proven cure before censors delete it forever. Wake up people and share this urgent bombshell alert with everyone immediately!',
    },
  };

  // DOM References
  const form = document.getElementById('predict-form');
  const headlineInput = document.getElementById('headline-input');
  const articleInput = document.getElementById('article-input');
  const liveStats = document.getElementById('live-stats');
  const errorBanner = document.getElementById('error-banner');
  const errorText = document.getElementById('error-text');
  const analyzeBtn = document.getElementById('analyze-btn');
  const analyzeSpinner = document.getElementById('analyze-spinner');
  const analyzeIcon = document.getElementById('analyze-icon');
  const analyzeLabel = document.getElementById('analyze-label');
  const clearBtn = document.getElementById('clear-btn');

  // Sample popover controls
  const sampleWrapper = document.getElementById('sample-menu-wrapper');
  const pasteSampleBtn = document.getElementById('paste-sample-btn');
  const samplePopover = document.getElementById('sample-popover');
  const sampleChevron = document.getElementById('sample-chevron');

  // Health & snapshot
  const healthDot = document.getElementById('health-dot');
  const healthLabel = document.getElementById('health-label');
  const infoModel = document.getElementById('info-model');
  const infoAccuracy = document.getElementById('info-accuracy');
  const infoCv = document.getElementById('info-cv');
  const infoDataset = document.getElementById('info-dataset');
  const infoVocab = document.getElementById('info-vocab');
  const infoSize = document.getElementById('info-size');

  // Result card
  const resultPlaceholder = document.getElementById('result-placeholder');
  const resultCard = document.getElementById('result-card');
  const resultAccentBar = document.getElementById('result-accent-bar');
  const verdictBadge = document.getElementById('verdict-badge');
  const verdictIcon = document.getElementById('verdict-icon');
  const verdictText = document.getElementById('verdict-text');
  const verdictSummary = document.getElementById('verdict-summary');
  const resultHeadlineEcho = document.getElementById('result-headline-echo');
  const confidenceValue = document.getElementById('confidence-value');
  const probRealLabel = document.getElementById('prob-real-label');
  const probFakeLabel = document.getElementById('prob-fake-label');
  const meterReal = document.getElementById('meter-real');
  const meterFake = document.getElementById('meter-fake');
  const metricWords = document.getElementById('metric-words');
  const metricReadtime = document.getElementById('metric-readtime');
  const metricTokens = document.getElementById('metric-tokens');
  const metricModel = document.getElementById('metric-model');
  const keywordsContainer = document.getElementById('keywords-container');

  // History
  const historyList = document.getElementById('history-list');
  const historyEmpty = document.getElementById('history-empty');
  const clearHistoryBtn = document.getElementById('clear-history-btn');

  // --- Utilities ---

  function countWords(text) {
    const trimmed = text.trim();
    if (!trimmed) return 0;
    return trimmed.split(/\s+/).length;
  }

  function updateLiveStats() {
    const combined = [headlineInput.value.trim(), articleInput.value.trim()]
      .filter(Boolean)
      .join(' ');
    const words = countWords(combined);
    const chars = combined.length;
    liveStats.textContent = `${words} ${words === 1 ? 'word' : 'words'} · ${chars} chars`;
  }

  function showError(message) {
    errorText.textContent = message;
    errorBanner.classList.remove('hidden');
  }

  function clearError() {
    errorText.textContent = '';
    errorBanner.classList.add('hidden');
  }

  function setLoading(isLoading) {
    analyzeBtn.disabled = isLoading;
    clearBtn.disabled = isLoading;
    if (isLoading) {
      analyzeSpinner.classList.remove('hidden');
      analyzeIcon.classList.add('hidden');
      analyzeLabel.textContent = 'Analyzing…';
    } else {
      analyzeSpinner.classList.add('hidden');
      analyzeIcon.classList.remove('hidden');
      analyzeLabel.textContent = 'Analyze News';
    }
  }

  function formatReadTime(seconds) {
    if (!seconds || seconds <= 0) return '0s';
    if (seconds < 60) return `${seconds}s`;
    const mins = Math.floor(seconds / 60);
    const rem = seconds % 60;
    return rem > 0 ? `${mins}m ${rem}s` : `${mins}m`;
  }

  function relativeTime(isoString) {
    const diffMs = Date.now() - new Date(isoString).getTime();
    const diffSec = Math.max(0, Math.floor(diffMs / 1000));
    if (diffSec < 45) return 'Just now';
    const diffMin = Math.floor(diffSec / 60);
    if (diffMin < 60) return `${diffMin}m ago`;
    const diffHr = Math.floor(diffMin / 60);
    if (diffHr < 24) return `${diffHr}h ago`;
    const diffDay = Math.floor(diffHr / 24);
    return `${diffDay}d ago`;
  }

  function escapeDisplayHeadline(title, text) {
    const cleanTitle = (title || '').trim();
    if (cleanTitle) return cleanTitle;
    const snippet = (text || '').trim().replace(/\s+/g, ' ');
    return snippet.length > 72 ? `${snippet.slice(0, 72)}…` : snippet;
  }

  function createVerdictSvg(isReal) {
    if (isReal) {
      return '<svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>';
    }
    return '<svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>';
  }

  // --- Sample Menu Popover ---

  function toggleSampleMenu(forceOpen) {
    const isHidden = samplePopover.classList.contains('hidden');
    const shouldOpen = typeof forceOpen === 'boolean' ? forceOpen : isHidden;
    if (shouldOpen) {
      samplePopover.classList.remove('hidden');
      pasteSampleBtn.setAttribute('aria-expanded', 'true');
      sampleChevron.style.transform = 'rotate(180deg)';
    } else {
      samplePopover.classList.add('hidden');
      pasteSampleBtn.setAttribute('aria-expanded', 'false');
      sampleChevron.style.transform = 'rotate(0deg)';
    }
  }

  pasteSampleBtn.addEventListener('click', (event) => {
    event.stopPropagation();
    toggleSampleMenu();
  });

  document.addEventListener('click', (event) => {
    if (!sampleWrapper.contains(event.target)) {
      toggleSampleMenu(false);
    }
  });

  samplePopover.querySelectorAll('[data-sample]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const kind = btn.getAttribute('data-sample');
      const preset = SAMPLE_PRESETS[kind];
      if (!preset) return;
      headlineInput.value = preset.title;
      articleInput.value = preset.text;
      clearError();
      updateLiveStats();
      toggleSampleMenu(false);
      articleInput.focus();
    });
  });

  // --- Health Check ---

  async function fetchHealth() {
    try {
      const res = await fetch('/api/health');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      if (data.model_loaded) {
        healthDot.className = 'w-2 h-2 rounded-full bg-real-bright';
        const accText = typeof data.accuracy === 'number' ? ` · ${data.accuracy.toFixed(0)}% acc` : '';
        healthLabel.textContent = `Model ready${accText}`;
      } else {
        healthDot.className = 'w-2 h-2 rounded-full bg-fake-bright';
        healthLabel.textContent = 'Model unavailable';
      }

      infoModel.textContent = data.model_name || '—';
      infoAccuracy.textContent = typeof data.accuracy === 'number' ? `${data.accuracy.toFixed(1)}%` : '—';
      infoCv.textContent =
        typeof data.cv_accuracy_mean === 'number' ? `${data.cv_accuracy_mean.toFixed(1)}%` : '—';
      infoDataset.textContent = data.dataset_size ? `${data.dataset_size} articles` : '—';
      infoVocab.textContent = data.vocab_size ? `${Number(data.vocab_size).toLocaleString()} terms` : '—';

      if (typeof data.model_size_kb === 'number' && typeof data.vectorizer_size_kb === 'number') {
        const totalKb = data.model_size_kb + data.vectorizer_size_kb;
        infoSize.textContent = `${totalKb.toFixed(1)} KB`;
      } else if (typeof data.model_size_kb === 'number') {
        infoSize.textContent = `${data.model_size_kb.toFixed(1)} KB`;
      } else {
        infoSize.textContent = '—';
      }
    } catch {
      healthDot.className = 'w-2 h-2 rounded-full bg-fake-bright';
      healthLabel.textContent = 'API offline';
    }
  }

  // --- Result Rendering ---

  function renderResult(data, title, text) {
    const isReal = data.prediction === 'REAL';
    const probReal = data.probabilities ? Number(data.probabilities.real) : isReal ? data.confidence : 100 - data.confidence;
    const probFake = data.probabilities ? Number(data.probabilities.fake) : 100 - probReal;

    resultPlaceholder.classList.add('hidden');
    resultCard.classList.remove('hidden');

    // Retrigger smooth reveal animation
    resultCard.classList.remove('result-reveal');
    void resultCard.offsetWidth;
    resultCard.classList.add('result-reveal');

    // Accent bar & verdict badge
    resultAccentBar.className = isReal
      ? 'h-1.5 w-full bg-real-bright'
      : 'h-1.5 w-full bg-fake-bright';

    verdictBadge.className = isReal
      ? 'inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full text-sm font-bold tracking-tight bg-real-soft text-real border border-real-border'
      : 'inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full text-sm font-bold tracking-tight bg-fake-soft text-fake border border-fake-border';

    verdictIcon.innerHTML = createVerdictSvg(isReal);
    verdictText.textContent = isReal ? 'Likely Real' : 'Likely Fake';

    const displayTitle = escapeDisplayHeadline(title, text);
    resultHeadlineEcho.textContent = displayTitle ? `“${displayTitle}”` : '';

    verdictSummary.textContent = isReal
      ? 'Language patterns align more closely with measured, neutrally attributed journalism in the training corpus.'
      : 'Language patterns show sensationalist, urgent, or unverified phrasing associated with misleading articles in the training corpus.';

    // Confidence & split meter
    confidenceValue.textContent = `${Number(data.confidence).toFixed(1)}%`;
    confidenceValue.className = isReal
      ? 'font-mono text-3xl sm:text-4xl font-semibold tracking-tight text-real tabular-nums'
      : 'font-mono text-3xl sm:text-4xl font-semibold tracking-tight text-fake tabular-nums';

    probRealLabel.textContent = `${probReal.toFixed(1)}%`;
    probFakeLabel.textContent = `${probFake.toFixed(1)}%`;

    // Defer bar width update slightly so transition animates smoothly on reveal
    requestAnimationFrame(() => {
      meterReal.style.width = `${Math.max(0, Math.min(100, probReal))}%`;
      meterFake.style.width = `${Math.max(0, Math.min(100, probFake))}%`;
    });

    // Metadata tiles
    metricWords.textContent = Number(data.word_count || 0).toLocaleString();
    metricReadtime.textContent = formatReadTime(data.read_time_sec);
    metricTokens.textContent = Number(data.cleaned_token_count || 0).toLocaleString();
    metricModel.textContent = data.model_name || 'Linear';
    metricModel.title = data.model_name || '';

    // Key signal chips
    keywordsContainer.innerHTML = '';
    const keywords = Array.isArray(data.top_keywords) ? data.top_keywords : [];
    if (keywords.length === 0) {
      const note = document.createElement('p');
      note.className = 'text-xs text-slate italic';
      note.textContent = 'No strong known vocabulary signals matched in this snippet.';
      keywordsContainer.appendChild(note);
    } else {
      keywords.forEach((kw, idx) => {
        const chip = document.createElement('span');
        const dir = kw.direction;
        const variant =
          dir === 'REAL'
            ? 'signal-chip-real'
            : dir === 'FAKE'
            ? 'signal-chip-fake'
            : 'signal-chip-neutral';
        chip.className = `signal-chip ${variant}`;
        chip.style.animationDelay = `${idx * 45}ms`;

        const symbol = dir === 'REAL' ? '+' : dir === 'FAKE' ? '−' : '·';
        const contrib = typeof kw.contribution === 'number' ? kw.contribution : kw.score;
        chip.title = `Term "${kw.word}" pushed toward ${dir} (impact: ${contrib > 0 ? '+' : ''}${Number(contrib).toFixed(4)})`;

        const dot = document.createElement('span');
        dot.className = 'signal-dot';
        dot.textContent = symbol;

        const word = document.createElement('span');
        word.textContent = kw.word;

        const weight = document.createElement('span');
        weight.className = 'signal-weight';
        weight.textContent = Number(kw.score || 0).toFixed(2);

        chip.append(dot, word, weight);
        keywordsContainer.appendChild(chip);
      });
    }
  }

  // --- History (localStorage) ---

  function loadHistory() {
    try {
      const raw = localStorage.getItem(HISTORY_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveHistory(items) {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, MAX_HISTORY)));
    } catch {
      // Ignore storage quota or privacy-mode restrictions gracefully.
    }
  }

  function addToHistory(title, text, result) {
    const items = loadHistory();
    const label = escapeDisplayHeadline(title, text);
    const entry = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      label,
      title: title || '',
      text: text || '',
      prediction: result.prediction,
      confidence: Number(result.confidence),
      timestamp: new Date().toISOString(),
      result,
    };
    const updated = [entry, ...items].slice(0, MAX_HISTORY);
    saveHistory(updated);
    renderHistory(updated);
  }

  function renderHistory(items = loadHistory()) {
    historyList.innerHTML = '';
    if (!items.length) {
      historyEmpty.classList.remove('hidden');
      historyList.classList.add('hidden');
      clearHistoryBtn.disabled = true;
      return;
    }

    historyEmpty.classList.add('hidden');
    historyList.classList.remove('hidden');
    clearHistoryBtn.disabled = false;

    items.forEach((item) => {
      const isReal = item.prediction === 'REAL';
      const li = document.createElement('li');

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className =
        'history-item w-full text-left rounded-lg border border-rule/80 bg-paper/45 px-3 py-2.5 focus:outline-none focus:ring-2 focus:ring-navy/25';

      const topRow = document.createElement('div');
      topRow.className = 'flex items-center justify-between gap-2 mb-1';

      const badge = document.createElement('span');
      badge.className = isReal
        ? 'inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold bg-real-soft text-real border border-real-border'
        : 'inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold bg-fake-soft text-fake border border-fake-border';
      badge.textContent = isReal ? 'REAL' : 'FAKE';

      const meta = document.createElement('span');
      meta.className = 'text-[10px] font-mono text-slate';
      meta.textContent = `${Number(item.confidence).toFixed(1)}% · ${relativeTime(item.timestamp)}`;

      topRow.append(badge, meta);

      const titleEl = document.createElement('p');
      titleEl.className = 'text-xs font-medium text-ink leading-snug line-clamp-2';
      titleEl.textContent = item.label || 'Untitled snippet';

      btn.append(topRow, titleEl);
      btn.addEventListener('click', () => {
        headlineInput.value = item.title || '';
        articleInput.value = item.text || '';
        updateLiveStats();
        clearError();
        if (item.result) {
          renderResult(item.result, item.title || '', item.text || '');
        }
        resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      });

      li.appendChild(btn);
      historyList.appendChild(li);
    });
  }

  clearHistoryBtn.addEventListener('click', () => {
    saveHistory([]);
    renderHistory([]);
  });

  // --- Form Submission ---

  async function handleAnalyze(event) {
    event.preventDefault();
    clearError();

    const title = headlineInput.value.trim();
    const text = articleInput.value.trim();
    const combined = [title, text].filter(Boolean).join(' ');

    if (!combined) {
      showError('Please enter an article headline or body text before analyzing.');
      articleInput.focus();
      return;
    }

    if (combined.length < 15 || countWords(combined) < 4) {
      showError('Please provide at least 4 words (15 characters) so the model has enough text to evaluate.');
      articleInput.focus();
      return;
    }

    setLoading(true);
    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title, text }),
      });

      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        const msg = payload.detail || payload.error || `Request failed (HTTP ${response.status}).`;
        showError(msg);
        return;
      }

      renderResult(payload, title, text);
      addToHistory(title, text, payload);
    } catch {
      showError('Unable to reach the VeriFact server. Ensure FastAPI is running and try again.');
    } finally {
      setLoading(false);
    }
  }

  form.addEventListener('submit', handleAnalyze);

  // Allow Ctrl/Cmd + Enter inside textarea/input to trigger analysis
  [headlineInput, articleInput].forEach((el) => {
    el.addEventListener('input', updateLiveStats);
    el.addEventListener('keydown', (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
        event.preventDefault();
        form.requestSubmit();
      }
    });
  });

  clearBtn.addEventListener('click', () => {
    headlineInput.value = '';
    articleInput.value = '';
    clearError();
    updateLiveStats();
    articleInput.focus();
  });

  // --- Initial Boot ---
  updateLiveStats();
  renderHistory();
  fetchHealth();
})();
