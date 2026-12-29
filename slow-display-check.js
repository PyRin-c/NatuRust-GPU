async () => {
  // A display that paints every 50 ms: every frame must still be shown, in order.
  window.requestAnimationFrame = cb => setTimeout(() => cb(performance.now()), 50);
  const seen = [];
  const el = document.getElementById("rust-frame");
  const observer = new MutationObserver(() => seen.push(parseInt(el.textContent)));
  observer.observe(el, {childList: true, characterData: true, subtree: true});
  document.getElementById("play").click();
  await new Promise(r => setTimeout(r, 4500));
  observer.disconnect();
  const skipped = seen.slice(1).filter((v, i) => v !== seen[i] + 1).length;
  return {shown: seen.length, skipped, last: seen[seen.length - 1]};
}
