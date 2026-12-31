(() => {
  // 1. Multimodal gallery category filtering
  const filterRoot = document.getElementById("mm-filters");
  const mmGrid = document.getElementById("mm-grid");
  if (filterRoot && mmGrid) {
    filterRoot.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".filter-btn");
      if (!btn) return;
      const tag = btn.dataset.filter;
      filterRoot.querySelectorAll(".filter-btn").forEach((b) => b.classList.toggle("active", b === btn));
      mmGrid.querySelectorAll(".vcard").forEach((card) => {
        const tags = (card.dataset.tags || "").split(/\s+/);
        card.classList.toggle("hidden", tag !== "all" && !tags.includes(tag));
      });
    });
  }

  // 2. Synchronized A/B video group play/pause (muted during sync play to avoid overlapping audio)
  document.querySelectorAll("[data-sync-play]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const group = btn.dataset.syncPlay;
      const container = document.querySelector(`[data-sync-group="${group}"]`);
      if (!container) return;
      container.querySelectorAll("video").forEach((v) => {
        v.muted = true;
        v.currentTime = 0;
        v.play().catch(() => {});
      });
    });
  });

  document.querySelectorAll("[data-sync-pause]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const group = btn.dataset.syncPause;
      const container = document.querySelector(`[data-sync-group="${group}"]`);
      if (!container) return;
      container.querySelectorAll("video").forEach((v) => v.pause());
    });
  });

  // 3. Copy-to-clipboard for Quickstart code cards
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pre = btn.closest(".code-card")?.querySelector("pre");
      if (!pre) return;
      try {
        await navigator.clipboard.writeText(pre.textContent || "");
        const prev = btn.textContent;
        btn.textContent = "已复制 ✓";
        setTimeout(() => (btn.textContent = prev), 1400);
      } catch {
        btn.textContent = "复制失败";
        setTimeout(() => (btn.textContent = "复制"), 1400);
      }
    });
  });

  // 4. Active nav highlight on scroll
  const sections = [...document.querySelectorAll("main section[id]")];
  const links = [...document.querySelectorAll(".nav nav a[href^='#']")];
  const onScroll = () => {
    const y = window.scrollY + 140;
    let current = sections[0]?.id || "";
    for (const sec of sections) {
      if (sec.offsetTop <= y) current = sec.id;
    }
    links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${current}`));
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
})();
