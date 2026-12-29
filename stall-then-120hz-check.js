async () => {
  // A 300 ms stall, then a 120 Hz display: catching up must still respect the 60 fps cap.
  let first = true;
  window.requestAnimationFrame = cb => setTimeout(() => cb(performance.now()), first ? (first = false, 300) : 8.3);
  const times = [], seen = [];
  const el = document.getElementById("rust-frame");
  const observer = new MutationObserver(() => { times.push(performance.now()); seen.push(parseInt(el.textContent)); });
  observer.observe(el, {childList: true, characterData: true, subtree: true});
  document.getElementById("play").click();
  await new Promise(r => setTimeout(r, 2500));
  observer.disconnect();
  const gaps = times.slice(2).map((t, i) => t - times[i + 1]);
  return {shown: seen.length, skipped: seen.slice(1).filter((v, i) => v !== seen[i] + 1).length,
          last: seen[seen.length - 1], shortestMs: Math.min(...gaps).toFixed(1), totalMs: (times[times.length - 1] - times[0]).toFixed(0)};
}
