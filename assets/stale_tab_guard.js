/* Reload a tab whose server has restarted underneath it.
 *
 * Dash bakes the callback signature into every request. A browser that loaded the
 * page before a deploy keeps posting the OLD signature, and the server answers each
 * one with "Callback function not found for output '...'" -- so that tab is frozen,
 * shows no error, and is only fixed by a hard reload the user has no reason to try.
 * Observed on this demo the moment it was shared with more than one person.
 *
 * /debug/app-version returns a per-process boot id. When it changes, the page we are
 * looking at belongs to a server that no longer exists: reload once.
 *
 * Deliberately NOT a Dash callback. The whole point is that this must keep working
 * when the Dash callback layer is the thing that has broken.
 */
(function () {
  var boot = null;
  var reloading = false;

  function check() {
    if (reloading || document.hidden) return;
    fetch('/debug/app-version', { cache: 'no-store' })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (d) {
        if (!d || !d.boot) return;
        if (boot === null) { boot = d.boot; return; }
        if (d.boot !== boot) {
          reloading = true;
          console.info('[rocm-ls] server restarted (' + boot + ' -> ' + d.boot +
                       '); reloading this tab');
          window.location.reload();
        }
      })
      .catch(function () { /* a blip is not a restart; try again next tick */ });
  }

  // 10 s is well under how long anyone tolerates a frozen page, and the request is
  // a few dozen bytes. Also check on refocus, so a backgrounded tab -- where timers
  // are throttled hard -- catches up the moment someone looks at it.
  setInterval(check, 10000);
  document.addEventListener('visibilitychange', function () {
    if (!document.hidden) check();
  });
  check();
})();
