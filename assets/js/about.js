/* About page motion: typed terminal intro, scroll reveal, and counters.
 * Runs only when the layout script added html.about-motion, which it does
 * only if the user has not asked for reduced motion. All content is in the
 * HTML already, so without this file the page is complete and static. */
(function () {
  'use strict';

  var root = document.documentElement;
  if (!root.classList.contains('about-motion')) return;
  window.__aboutMotionReady = true;

  var page = document.querySelector('.about-page');
  if (!page) return;

  // If the user turns on reduced motion mid-visit, show everything at once.
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  function stopMotion() {
    root.classList.remove('about-motion');
    page.querySelectorAll('.about-type').forEach(function (el) {
      if (el.dataset.full) el.textContent = el.dataset.full;
      el.removeAttribute('data-typing');
    });
    page.querySelectorAll('.about-stat-num').forEach(function (el) {
      el.textContent = el.dataset.count;
    });
  }
  if (reduce.addEventListener) reduce.addEventListener('change', function (e) {
    if (e.matches) stopMotion();
  });

  function wait(ms) {
    return new Promise(function (resolve) { setTimeout(resolve, ms); });
  }

  function typeInto(el, speed) {
    var full = el.dataset.full = el.textContent;
    el.textContent = '';
    el.setAttribute('data-typing', 'active');
    var i = 0;
    return new Promise(function (resolve) {
      (function tick() {
        if (!root.classList.contains('about-motion')) return resolve();
        i += 1;
        el.textContent = full.slice(0, i);
        if (i < full.length) {
          setTimeout(tick, speed + Math.random() * speed * 0.6);
        } else {
          el.setAttribute('data-typing', 'done');
          resolve();
        }
      })();
    });
  }

  function show(step) {
    var el = page.querySelector('.about-hero [data-step="' + step + '"]');
    if (el) el.classList.add('is-shown');
  }

  // Hero sequence: $ whoami -> intro -> $ cat README.md -> bio -> idle prompt.
  var typed = page.querySelectorAll('.about-hero .about-type');
  (async function () {
    await wait(250);
    await typeInto(typed[0], 70);
    await wait(180);
    show(1);
    await wait(380);
    show(2);
    await typeInto(typed[1], 45);
    await wait(160);
    show(3);
    await wait(300);
    show(4);
  })();

  // Counters: count up from zero to the build-time value.
  function countUp(el) {
    var target = parseInt(el.dataset.count, 10);
    if (!target) return;
    var start = null;
    var duration = 900;
    el.textContent = '0';
    function frame(now) {
      if (start === null) start = now;
      var t = Math.min((now - start) / duration, 1);
      var eased = 1 - Math.pow(1 - t, 3);
      el.textContent = String(Math.round(target * eased));
      if (t < 1 && root.classList.contains('about-motion')) {
        requestAnimationFrame(frame);
      } else {
        el.textContent = String(target);
      }
    }
    requestAnimationFrame(frame);
  }

  // Scroll reveal with a small stagger for siblings entering together.
  var batch = 0;
  var observer = new IntersectionObserver(function (entries) {
    batch = 0;
    entries.forEach(function (entry) {
      if (!entry.isIntersecting) return;
      var el = entry.target;
      el.style.setProperty('--about-delay', Math.min(batch, 6) * 70 + 'ms');
      batch += 1;
      el.classList.add('is-in');
      observer.unobserve(el);
      var num = el.querySelector('.about-stat-num');
      if (num) countUp(num);
      // Drop the stagger delay afterwards so hover feedback is immediate.
      setTimeout(function () { el.style.removeProperty('--about-delay'); }, 1100);
    });
  }, { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });

  page.querySelectorAll('[data-reveal]').forEach(function (el) {
    observer.observe(el);
  });
})();
