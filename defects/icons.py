PATHS = {
    "clear": (
        "M10 1.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17Z"
        "m-1.3 12.1-3.4-3.4 1.1-1.1 2.3 2.3 4.9-4.9 1.1 1.1Z"
    ),
    "found": ("M10 1.8 1.2 17.5h17.6Zm-.8 5.2h1.6v5.4H9.2Zm.8 8.6a1 1 0 1 1 0-2 1 1 0 0 1 0 2Z"),
    "error": (
        "M10 1.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17Z"
        "m3.5 10.9-1.1 1.1-2.4-2.4-2.4 2.4-1.1-1.1L8.9 10 6.5 7.6l1.1-1.1"
        "L10 8.9l2.4-2.4 1.1 1.1L11.1 10Z"
    ),
    "camera": (
        "M7 3.5 5.6 5.5H2.5v11h15v-11h-3.1L13 3.5Z"
        "m3 4a3.75 3.75 0 1 1 0 7.5 3.75 3.75 0 0 1 0-7.5Z"
        "m0 1.5a2.25 2.25 0 1 0 0 4.5 2.25 2.25 0 0 0 0-4.5Z"
    ),
}


def svg(name: str, size: int = 20) -> str:
    return (
        f"<svg class='fd-icon' width='{size}' height='{size}' viewBox='0 0 20 20' "
        f"aria-hidden='true' focusable='false'><path d='{PATHS[name]}'/></svg>"
    )


def viewfinder() -> str:
    threads = "".join(
        f"<line x1='{x}' y1='18' x2='{x}' y2='102'/>" for x in range(30, 151, 12)
    ) + "".join(f"<line x1='22' y1='{y}' x2='158' y2='{y}'/>" for y in range(26, 99, 12))
    corners = "M8 24V8h16M156 8h16v16M172 96v16h-16M24 112H8V96"
    return (
        "<svg class='fd-finder' viewBox='0 0 180 120' aria-hidden='true' focusable='false'>"
        f"<g class='fd-finder-weave'>{threads}</g>"
        "<rect class='fd-finder-mark' x='96' y='50' width='26' height='18'/>"
        f"<path class='fd-finder-corners' d='{corners}'/></svg>"
    )
