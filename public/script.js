/* The source panel opens only when the user asks for it.
 *
 * Chainlit pops a `display="side"` element open whenever a message carrying
 * elements is sent or updated. Measured in 2.11: it is not conditional on the
 * element's name appearing in the text, not affected by the name's characters,
 * and [UI] default_sidebar_state = "closed" does not suppress it. Element has
 * only `display`, and of its three modes only "side" renders content at all,
 * so there is nothing to set on the Python side.
 *
 * TWO LAYERS, because each covers the other's gap:
 *
 *   1. CSS (public/style.css) hides the panel unless <body> has `crm-src-open`.
 *      Instant and flicker-free -- but it needs the :has() selector to find
 *      the panel from its title, and a browser without :has() ignores the rule
 *      completely.
 *
 *   2. This file hides the panel element directly, by inline style, on every
 *      DOM change. No :has(), and no race either: it does not have to catch
 *      the open event and win, it just re-asserts the state on every mutation,
 *      so a React re-render is re-hidden on the next tick.
 *
 * An earlier version clicked the panel's close button when it saw it appear.
 * That IS a race, and it failed on answers carrying several sources.
 */
(() => {
  const OPEN = "crm-src-open";
  let allowed = false; // has the user asked to see a source

  /* The element that must be hidden, which is NOT the same element at every
   * window size. Chainlit renders the source view two ways:
   *
   *   narrow  a fixed-position dialog over the chat
   *   wide    a flex COLUMN beside the chat -- nothing is positioned, and the
   *           column reserves its width from the layout
   *
   * Hiding the inner card works in the first case and leaves an empty 560px
   * gutter with a scrollbar in the second. So: a positioned ancestor wins if
   * there is one, otherwise climb to the last ancestor still narrower than the
   * viewport -- that is the column itself, the one holding the space.
   */
  const panelRoot = () => {
    const title = document.querySelector("#side-view-title");
    if (!title) return null;
    let node = title.parentElement;
    let widest = title.parentElement;
    for (let i = 0; i < 8 && node && node !== document.body; i++) {
      const position = getComputedStyle(node).position;
      if (position === "fixed" || position === "absolute") return node;
      if (node.getBoundingClientRect().width < window.innerWidth - 1) {
        widest = node;
      } else {
        break; // reached the full-width layout row; the column is behind us
      }
      node = node.parentElement;
    }
    return widest;
  };

  const apply = () => {
    const root = panelRoot();
    if (!root) return;
    if (allowed) {
      root.style.removeProperty("display");
    } else if (root.style.display !== "none") {
      root.style.setProperty("display", "none", "important");
    }
  };

  const allow = () => {
    allowed = true;
    document.body.classList.add(OPEN);
    apply();
  };

  const deny = () => {
    allowed = false;
    document.body.classList.remove(OPEN);
    apply();
  };

  document.addEventListener(
    "click",
    (event) => {
      const target = event.target;
      if (!(target instanceof Element)) return;

      const root = panelRoot();
      if (root && root.contains(target)) {
        // Inside the panel: only its close button means "done".
        if (target.closest("button")) deny();
        return;
      }
      // Sending a new question drops the previous source, so the next
      // answer's panel does not inherit permission to show itself.
      if (target.closest('#message-composer button, button[type="submit"]')) {
        deny();
        return;
      }
      // A citation in the answer. These render as <a href="#">.
      if (target.closest("a")) allow();
    },
    true
  );

  document.addEventListener(
    "keydown",
    (event) => {
      if (event.key === "Escape") deny();
      else if (event.key === "Enter" && !event.shiftKey) deny();
    },
    true
  );

  new MutationObserver(apply).observe(document.body, {
    childList: true,
    subtree: true,
  });
  apply();
})();
