"""
tracing.py  --  making the agent's steps visible, without the agent knowing.
============================================================================
CRMAgent.ask() is one blocking call that returns a finished Answer, so a chat UI
wrapped around it shows a spinner for up to ~35 seconds and then a wall of text.
Nothing in the Answer arrives early enough to narrate the turn.

The way in is the injection the eval harness already uses. `retriever` and
`dispatch` are constructor arguments, so the UI can hand the agent wrapped
versions that report to Chainlit on the way past:

    CRMAgent(retriever=traced_retriever(R), dispatch=traced_dispatch(D))

src/ stays untouched, and the same seam that lets the gates replay fixtures
lets the UI draw the execution.

RUNNING FROM A WORKER THREAD
----------------------------
ask() is synchronous and runs on ui.backend's own thread, not on the event
loop, so none of this can touch Chainlit's async API directly. Two consequences,
both load-bearing:

  * run_on_backend copies the contextvars across, which is what makes the
    Chainlit context -- and therefore its event loop -- reachable from here.
  * steps are driven through cl.run_sync, never through `with cl.Step(...)`.
    See _step: the synchronous form calls asyncio.create_task() in the calling
    thread and raises "no running event loop" off the main thread.

Every step still degrades to a no-op if anything goes wrong. A tracing bug must
never cost the user an answer -- though it did cost us the steps themselves for
a while, because the silent fallback hid the error above. If steps stop
appearing, raise from _step before reaching for anything else.
"""
from __future__ import annotations

import contextvars
from contextlib import contextmanager

import chainlit as cl

# What each tool is doing, in the user's language. A tool absent from this map
# still gets a step, under its own name.
_TOOL_LABELS = {
    "check_entity_size": "Проверка на големина на субјект",
    "get_entity_profile": "Читање основен профил",
    "get_registration_decision": "Читање решение за упис",
    "search_announcements": "Пребарување објави на уписи",
    "search_entity_profile": "Пребарување субјект по назив",
    "get_status_info": "Проверка на статус на предмет",
}


# Shown the moment a tool starts, replaced by the result when it finishes.
# Reading a profile or a decision means a vision call: 3-4 seconds on its own,
# and a question that chains a search into a fetch can run half a minute. A
# spinner with no words reads as a hung app long before that.
WAIT_NOTICE = ("⏳ Се процесира, ве молиме почекајте — ова може да потрае "
               "(читање на документ од Централниот регистар).")


# The assistant message for the turn in progress, set by app.py before the
# backend runs. Steps cannot be moved above the answer -- Chainlit reserves the
# assistant-message slot when the user hits send, and everything emitted later
# is appended after it (verified: timestamps and parent_id both fail to
# reorder) -- so the running commentary goes INTO that message instead, and is
# replaced by the answer when it arrives. The steps stay below as the record.
STATUS: contextvars.ContextVar = contextvars.ContextVar("crm_status_message",
                                                        default=None)


def _status(text: str) -> None:
    """Rewrite the pending assistant message. Never fatal."""
    message = STATUS.get()
    if message is None:
        return
    try:
        message.content = text
        cl.run_sync(message.update())
    except Exception:
        pass


def _progress(step, text: str) -> None:
    """Push an interim output to a step that is still running.

    Step.update() is async and we are on the backend worker thread, so it goes
    through cl.run_sync. Failing silently is deliberate: a progress notice is
    never worth losing an answer over.
    """
    try:
        step.output = text
        cl.run_sync(step.update())
    except Exception:
        pass


class _Silent:
    """Stand-in for a step that could not be created. Absorbs the writes."""
    input = output = ""


@contextmanager
def _step(name: str, *, type_: str = "tool", input_: str = ""):
    """A Chainlit step that cannot break the turn it is describing.

    NOT `with cl.Step(...)`. The synchronous context manager calls
    asyncio.create_task() directly (chainlit/step.py __enter__), which needs a
    running event loop IN THE CALLING THREAD -- and we are on the backend
    worker thread, which has none:

        RuntimeError: no running event loop

    That raised on entry, so every step fell through to the silent fallback and
    the UI showed a bare spinner while the answer itself worked perfectly.

    The async API is the thread-safe one. cl.run_sync() hands the coroutine to
    the loop with asyncio.run_coroutine_threadsafe(loop=context.loop), which is
    valid from any thread as long as the Chainlit context var is set -- and
    run_on_backend copies it across. So: build the Step, send() and update() it
    through run_sync, and never touch the `with` form.
    """
    step = None
    try:
        step = cl.Step(name=name, type=type_)
        if input_:
            step.input = input_
        cl.run_sync(step.send())
    except Exception:
        step = None

    if step is None:
        yield _Silent()      # no Chainlit context: run the body regardless
        return

    try:
        yield step
    except Exception as exc:
        step.is_error = True
        step.output = f"{type(exc).__name__}: {exc}"
        _flush(step)
        raise
    _flush(step)


def _flush(step) -> None:
    """Push a step's final state to the UI, never at the cost of the turn."""
    try:
        cl.run_sync(step.update())
    except Exception:
        pass


def _summarise(name: str, result) -> str:
    """One line describing what a tool returned, without dumping the payload."""
    if result is None:
        return "нема резултат"
    hits = getattr(result, "hits", None)
    if hits is not None:
        if not hits:
            return "нема пронајдено записи во офлајн архивата"
        found = [getattr(h, "deloveden_broj", None) or getattr(h, "embs", "?")
                 for h in hits]
        return f"{len(hits)} пронајдено: " + ", ".join(str(f) for f in found[:5])
    if getattr(result, "available", True) is False:
        return "не е достапно офлајн"
    for attr in ("size", "status"):
        value = getattr(result, attr, None)
        if value:
            return f"{attr}: {value}"
    info = getattr(result, "info", None) or getattr(result, "profile", None)
    if info is not None:
        return "податоците се прочитани"
    decision = getattr(result, "decision", None)
    if decision is not None:
        return f"решение {decision.deloveden_broj} прочитано"
    return "готово"


def traced_dispatch(table: dict) -> dict:
    """The tool table, each entry wrapped in a Chainlit step.

    A failing tool re-raises after the step records the error: the agent's own
    rule is that a broken lookup must not be narrated around, and that rule
    belongs to the agent, not to the UI.
    """
    def wrap(name, fn):
        def traced(**kwargs):
            shown = ", ".join(f"{k}={v}" for k, v in kwargs.items() if v)
            label = _TOOL_LABELS.get(name, name)
            with _step(label, input_=shown or name) as step:
                _status(f"⏳ {label}…")
                _progress(step, WAIT_NOTICE)
                try:
                    result = fn(**kwargs)
                except Exception as exc:
                    step.output = f"⛔ {type(exc).__name__}: {exc}"
                    raise
                step.output = _summarise(name, result)
                return result
        return traced

    return {name: wrap(name, fn) for name, fn in table.items()}


class TracedRetriever:
    """The retriever, reporting each search as a step.

    Delegates everything it does not override, so the structured-fetch and alias
    layers keep whatever attributes the agent reads off them.
    """

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, item):
        return getattr(self._inner, item)

    def search(self, query, k=10, *, filters=None):
        detail = query if not filters else f"{query}   ⟨{filters}⟩"
        with _step("Консултирање на правната рамка", type_="retrieval",
                   input_=detail) as step:
            _status("⏳ Консултирање на правната рамка…")
            hits = self._inner.search(query, k, filters=filters)
            step.output = f"{len(hits)} блока"
            return hits


def traced_retriever(inner) -> TracedRetriever:
    return TracedRetriever(inner)
