// ---------- CUSTOM CURSOR ----------
// Only enabled for real mouse users (not touch devices), and skipped
// entirely on pages with data-no-custom-cursor (functional/input-heavy
// pages, where a custom cursor gets in the way of precise clicking).
if (window.matchMedia('(hover: hover) and (pointer: fine)').matches
    && !document.body.hasAttribute('data-no-custom-cursor')) {
  document.body.classList.add('has-custom-cursor');

  const dot = document.createElement('div');
  dot.id = 'cursor-dot';
  const ring = document.createElement('div');
  ring.id = 'cursor-ring';
  document.body.appendChild(dot);
  document.body.appendChild(ring);

  let mouseX = 0, mouseY = 0, ringX = 0, ringY = 0;
  window.addEventListener('mousemove', (e) => {
    mouseX = e.clientX; mouseY = e.clientY;
    dot.style.left = mouseX + 'px';
    dot.style.top = mouseY + 'px';
  });

  // The ring lags slightly behind the dot (lerp toward mouse position
  // every frame) - this lag is what makes it feel like it has weight,
  // rather than snapping instantly.
  function animateRing() {
    ringX += (mouseX - ringX) * 0.18;
    ringY += (mouseY - ringY) * 0.18;
    ring.style.left = ringX + 'px';
    ring.style.top = ringY + 'px';
    requestAnimationFrame(animateRing);
  }
  animateRing();

  // Cursor grows near clickable elements
  document.querySelectorAll('a, button, .chip, .magnetic-node').forEach(el => {
    el.addEventListener('mouseenter', () => document.body.classList.add('cursor-hover'));
    el.addEventListener('mouseleave', () => document.body.classList.remove('cursor-hover'));
  });
}

// ---------- MAGNETIC NODES ----------
// Floating accent dots that light up and pull slightly toward the
// cursor as it approaches - a direct, visible "the page notices you"
// effect distinct from the ambient glow.
const magneticNodes = document.querySelectorAll('.magnetic-node');
window.addEventListener('mousemove', (e) => {
  magneticNodes.forEach(node => {
    const rect = node.getBoundingClientRect();
    const nodeX = rect.left + rect.width / 2;
    const nodeY = rect.top + rect.height / 2;
    const dx = e.clientX - nodeX;
    const dy = e.clientY - nodeY;
    const dist = Math.sqrt(dx * dx + dy * dy);
    const radius = 120;

    if (dist < radius) {
      node.classList.add('near');
      const pull = (1 - dist / radius) * 10;
      node.style.transform = `translate(${(dx / dist) * pull}px, ${(dy / dist) * pull}px) scale(${1 + (1 - dist / radius) * 1.5})`;
    } else {
      node.classList.remove('near');
      node.style.transform = 'translate(0, 0) scale(1)';
    }
  });
});

// ---------- GLOBAL CURSOR GLOW ----------
// Tracks mouse position and updates CSS variables on every dark
// "blueprint" section, so the ambient glow follows the cursor
// continuously across the whole page - not just on discrete hovers.
const glowSections = document.querySelectorAll('.blueprint-bg, .sidebar');
window.addEventListener('mousemove', (e) => {
  glowSections.forEach(section => {
    const rect = section.getBoundingClientRect();
    if (e.clientY >= rect.top && e.clientY <= rect.bottom) {
      const x = ((e.clientX - rect.left) / rect.width) * 100;
      const y = ((e.clientY - rect.top) / rect.height) * 100;
      section.style.setProperty('--mx', `${x}%`);
      section.style.setProperty('--my', `${y}%`);
    }
  });
});

// ---------- 3D TILT ON HOVER ----------
// Applies a perspective tilt following the mouse position, to any
// element with class "tilt". Gives panels genuine depth instead of
// a flat hover-color-change.
document.querySelectorAll('.tilt').forEach(el => {
  el.addEventListener('mousemove', (e) => {
    const rect = el.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const centerX = rect.width / 2;
    const centerY = rect.height / 2;
    const rotateX = ((y - centerY) / centerY) * -6;  // max 6deg tilt
    const rotateY = ((x - centerX) / centerX) * 6;
    el.style.transform = `perspective(900px) rotateX(${rotateX}deg) rotateY(${rotateY}deg) translateY(-4px)`;
  });
  el.addEventListener('mouseleave', () => {
    el.style.transform = 'perspective(900px) rotateX(0) rotateY(0) translateY(0)';
  });
});

// ---------- SCROLL REVEAL ----------
const revealEls = document.querySelectorAll('.reveal');
const revealObserver = new IntersectionObserver((entries) => {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      entry.target.classList.add('is-visible');
      revealObserver.unobserve(entry.target);
    }
  });
}, { threshold: 0.15 });
revealEls.forEach(el => revealObserver.observe(el));
