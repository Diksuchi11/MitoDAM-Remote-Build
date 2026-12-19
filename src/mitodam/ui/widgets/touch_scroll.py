"""Kinetic touch scrolling for every QScrollArea in the app.

Why this exists: on a touchscreen Windows laptop the Gallery (and Folders)
scroll areas only responded to the trackpad / mouse wheel. Nothing in the UI
ever enabled Qt's kinetic scroller, so a finger drag on the viewport did
nothing. This module is the single place that turns it on.

What it does, per scroll area:
  * ``QScroller.grabGesture(viewport, TouchGesture)`` — finger drag scrolls
    with kinetic (fling) deceleration, the behaviour users expect from a
    touchscreen.
  * ``QScroller.grabGesture(viewport, LeftMouseButtonGesture)`` — mouse drag
    also scrolls, matching the touch behaviour; the mouse wheel is untouched
    and keeps working exactly as before.
  * A tap is NOT a scroll: QScroller only takes over once the pointer has
    moved past its drag threshold, and a press-and-release without movement
    is forwarded to the widget underneath as a normal click, so tap-to-select
    on gallery tiles / folder cards keeps working. That tap path is the one
    thing that must still be verified on real touchscreen hardware (see
    BUILD_2026-12-11-touch-filters.md) because the Linux sandbox has no
    touchscreen to test it on.

``enable_touch_scrolling(root)`` walks a widget tree and enables every
``QScrollArea`` it finds, so new scroll areas added later are covered as long
as the view (or the main window) calls it once. Calling it twice on the same
area is a no-op (guarded by a viewport property).
"""

from __future__ import annotations

from PySide6.QtWidgets import QScroller, QScrollerProperties, QScrollArea, QWidget


def enable_touch_scroll(scroll_area: QScrollArea) -> QScroller:
    """Enable kinetic touch + mouse-drag scrolling on one QScrollArea."""
    viewport = scroll_area.viewport()
    if viewport.property("_mitodam_touch_scroll_enabled"):
        return QScroller.scroller(viewport)

    scroller = QScroller.scroller(viewport)
    props = scroller.scrollerProperties()
    # Smooth out finger-velocity noise so flings feel steady, not twitchy.
    # Deceleration / overshoot keep Qt defaults (long smooth glide, gentle
    # rubber-band at the ends) — tuned values are a Windows-hardware check.
    props.setScrollMetric(
        QScrollerProperties.ScrollMetric.DragVelocitySmoothingFactor, 0.6
    )
    scroller.setScrollerProperties(props)

    QScroller.grabGesture(
        viewport, QScroller.ScrollerGestureType.TouchGesture
    )
    QScroller.grabGesture(
        viewport, QScroller.ScrollerGestureType.LeftMouseButtonGesture
    )
    viewport.setProperty("_mitodam_touch_scroll_enabled", True)
    return scroller


def enable_touch_scrolling(root: QWidget) -> int:
    """Enable kinetic touch scrolling on every QScrollArea under ``root``.

    Returns the number of scroll areas enabled (0 for a tree with none).
    Safe to call on the main window after all views are built, and from a
    view's own ``__init__`` so the view works standalone too.
    """
    count = 0
    for area in root.findChildren(QScrollArea):
        enable_touch_scroll(area)
        count += 1
    # The root itself is never a QScrollArea in our views, but cover it anyway.
    if isinstance(root, QScrollArea):
        enable_touch_scroll(root)
        count += 1
    return count
