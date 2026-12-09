SCRIPT = """
  const still = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const busyWatch = () => {
    const pairs = [['fd-go', 'fd-busy-inspect'], ['fd-go-compare', 'fd-busy-compare']];
    for (const [id, name] of pairs) {
      const button = document.getElementById(id);
      const busy = !!button && /Working/.test(button.textContent || '');
      document.body.classList.toggle(name, busy);
    }
  };
  const countUp = (node) => {
    node.dataset.done = '1';
    const target = Number(node.dataset.count || 0);
    if (still() || target === 0) { node.textContent = String(target); return; }
    const start = performance.now();
    const length = Math.min(520, 220 + target * 40);
    const step = (now) => {
      const t = Math.min(1, (now - start) / length);
      const eased = 1 - Math.pow(1 - t, 4);
      node.textContent = String(Math.round(target * eased));
      if (t < 1) { requestAnimationFrame(step); }
    };
    node.textContent = '0';
    requestAnimationFrame(step);
  };
  const tileWatch = () => {
    document.querySelectorAll('.fd-tile-count[data-count]:not([data-done])').forEach(countUp);
    document.querySelectorAll('.fd-tile[data-class]:not([tabindex])').forEach((tile) => {
      tile.setAttribute('tabindex', '0');
      tile.setAttribute('role', 'button');
      const hidden = tile.classList.contains('fd-off');
      tile.setAttribute('aria-pressed', hidden ? 'false' : 'true');
      tile.setAttribute('title', `Show or hide ${tile.dataset.class}`);
    });
  };
  const toggleClass = (name) => {
    const group = document.getElementById('fd-classes');
    if (!group) { return; }
    for (const label of group.querySelectorAll('label')) {
      if ((label.textContent || '').trim() === name) {
        const box = label.querySelector('input[type=checkbox]');
        if (box) { box.click(); }
        return;
      }
    }
  };
  document.addEventListener('click', (event) => {
    const tile = event.target.closest('#fd-result .fd-tile[data-class]');
    if (tile) { toggleClass(tile.dataset.class); }
  });
  document.addEventListener('keydown', (event) => {
    const tile = event.target.closest && event.target.closest('#fd-result .fd-tile[data-class]');
    if (tile && (event.key === 'Enter' || event.key === ' ')) {
      event.preventDefault();
      toggleClass(tile.dataset.class);
    }
  });
  const motionObserver = new MutationObserver(() => { busyWatch(); tileWatch(); });
  motionObserver.observe(document.body, { childList: true, subtree: true, characterData: true });
"""
