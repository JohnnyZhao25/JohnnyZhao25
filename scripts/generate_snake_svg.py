#!/usr/bin/env python3
"""Generate high-tech Cyber-Spectrum CSS-animated contribution-grid snake SVGs for JOHNNY.

Features:
  - Full 10-letter 5x5 typography: JOHNNYZHAO (symmetric 65x7 matrix).
  - Exact Bitmask DP (Held-Karp on fast integer-indexed 7x7 local grid) +
    Inter-letter Transition DP for globally step-optimal 4-connected traversal.
  - Futuristic Quantum-Cyan -> Electric-Azure -> Cyber-Indigo gradient palette,
    plasma-tapered multi-color snake trail, subtle neon glow filter, and HUD progress bar.

Produces:
  - assets/johnny-snake-light.svg
  - assets/johnny-snake-dark.svg
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import time
import xml.etree.ElementTree as ET

WORD = "JOHNNYZHAO"
COLS = len(WORD) * 5 + (len(WORD) - 1) + 6  # 59 + 6 = 65 cols (3-col margins)
ROWS = 7
CELL = 12
GAP = 4
PITCH = CELL + GAP  # 16 px
PAD_X = 20
PAD_Y = 20
GRID_W = COLS * PITCH - GAP  # 1036 px
GRID_H = ROWS * PITCH - GAP  # 108 px
BAR_Y = PAD_Y + GRID_H + 20  # 148 px
BAR_H = 6
VIEW_W = PAD_X * 2 + GRID_W  # 1076 px
VIEW_H = BAR_Y + BAR_H + 20  # 174 px

DURATION_SEC = 18.0
ACTIVE_PCT = 68.0
HOLD_PCT = 94.0
RESET_PCT = 98.8

FONT_5X5: dict[str, list[str]] = {
    "J": [
        "#####",
        "...#.",
        "...#.",
        "#..#.",
        ".###.",
    ],
    "O": [
        ".###.",
        "#...#",
        "#...#",
        "#...#",
        ".###.",
    ],
    "H": [
        "#...#",
        "#...#",
        "#####",
        "#...#",
        "#...#",
    ],
    "N": [
        "#...#",
        "##..#",
        "#.#.#",
        "#..##",
        "#...#",
    ],
    "Y": [
        "#...#",
        ".#.#.",
        "..#..",
        "..#..",
        "..#..",
    ],
    "Z": [
        "#####",
        "...#.",
        "..#..",
        ".#...",
        "#####",
    ],
    "A": [
        ".###.",
        "#...#",
        "#####",
        "#...#",
        "#...#",
    ],
}

DIRS: tuple[tuple[int, int], ...] = ((1, 0), (0, 1), (0, -1), (-1, 0))
INF = 10**9


def build_letter_cells() -> tuple[list[tuple[str, list[tuple[int, int]]]], set[tuple[int, int]]]:
    """Place WORD symmetrically inside the 65x7 matrix."""
    col_offset = 3
    row_offset = 1
    letters: list[tuple[str, list[tuple[int, int]]]] = []
    all_cells: set[tuple[int, int]] = set()

    for idx, ch in enumerate(WORD):
        bitmap = FONT_5X5[ch]
        cells = [
            (col_offset + c, row_offset + r)
            for r, row_str in enumerate(bitmap)
            for c, val in enumerate(row_str)
            if val == "#"
        ]
        for pt in cells:
            assert 0 <= pt[0] < COLS and 0 <= pt[1] < ROWS, f"Out of bounds: {pt}"
            all_cells.add(pt)
        letters.append((ch, cells))
        col_offset += 5 + (1 if idx < len(WORD) - 1 else 0)

    assert col_offset == COLS - 3
    return letters, all_cells


def bfs_shortest_path(
    start: tuple[int, int],
    goal: tuple[int, int],
    forbidden: set[tuple[int, int]],
    preferred: set[tuple[int, int]],
    bounds: tuple[int, int, int, int] = (0, COLS - 1, 0, ROWS - 1),
) -> list[tuple[int, int]]:
    """Find shortest 4-connected path from start to goal avoiding forbidden cells.

    Tie-breaks by fewer direction changes and preferring already-lit cells.
    """
    if start == goal:
        return [start]

    min_x, max_x, min_y, max_y = bounds
    best_cost: dict[tuple[tuple[int, int], int], tuple[int, int, int]] = {}
    parent: dict[tuple[tuple[int, int], int], tuple[tuple[int, int], int] | None] = {}
    q: deque[tuple[tuple[int, int], int]] = deque()

    init_state = (start, -1)
    best_cost[init_state] = (0, 0, 0)
    parent[init_state] = None
    q.append(init_state)

    best_goal_state: tuple[tuple[int, int], int] | None = None
    best_goal_cost: tuple[int, int, int] = (INF, INF, INF)

    while q:
        cur, d_prev = q.popleft()
        steps, turns, lit_pen = best_cost[(cur, d_prev)]
        if steps >= best_goal_cost[0]:
            continue

        cx, cy = cur
        for d_idx, (dx, dy) in enumerate(DIRS):
            nx, ny = cx + dx, cy + dy
            if not (min_x <= nx <= max_x and min_y <= ny <= max_y):
                continue
            nxt = (nx, ny)
            if nxt in forbidden and nxt != goal:
                continue

            new_steps = steps + 1
            new_turns = turns + (1 if d_prev != -1 and d_idx != d_prev else 0)
            new_lit_pen = lit_pen + (0 if nxt in preferred else 1)
            cand_cost = (new_steps, new_turns, new_lit_pen)

            if nxt == goal:
                if cand_cost < best_goal_cost:
                    best_goal_cost = cand_cost
                    best_goal_state = (nxt, d_idx)
                    parent[best_goal_state] = (cur, d_prev)
                continue

            n_state = (nxt, d_idx)
            prev_best = best_cost.get(n_state)
            if prev_best is None or cand_cost < prev_best:
                best_cost[n_state] = cand_cost
                parent[n_state] = (cur, d_prev)
                q.append(n_state)

    if best_goal_state is None:
        raise RuntimeError(f"No path found from {start} to {goal}")

    rev: list[tuple[int, int]] = []
    node: tuple[tuple[int, int], int] | None = best_goal_state
    while node is not None:
        rev.append(node[0])
        node = parent[node]
    rev.reverse()
    return rev


def solve_glyph_bitmask_dp(ch: str) -> dict[int, dict[int, tuple[int, list[int]]]]:
    """Solve exact Bitmask DP for a 5x5 glyph in local 7x7 integer coordinates.

    Local box is cols 0..6 (glyph at 1..5), rows 0..6 (glyph at 1..5).
    Since adjacent letters have a 1-column empty gap, solutions are translation-invariant.
    Returns: entry_idx -> exit_idx -> (min_steps, visit_order_indices).
    """
    bitmap = FONT_5X5[ch]
    local_pts = [
        (1 + c, 1 + r)
        for r, row_str in enumerate(bitmap)
        for c, val in enumerate(row_str)
        if val == "#"
    ]
    k = len(local_pts)
    full_mask = (1 << k) - 1

    # Encode 7x7 local grid as ints 0..48
    adj: list[list[int]] = [[] for _ in range(49)]
    for y in range(7):
        for x in range(7):
            u = y * 7 + x
            for dx, dy in DIRS:
                nx, ny = x + dx, y + dy
                if 0 <= nx < 7 and 0 <= ny < 7:
                    adj[u].append(ny * 7 + nx)

    pt_nodes = [y * 7 + x for x, y in local_pts]
    node_to_idx = [-1] * 49
    for idx, u in enumerate(pt_nodes):
        node_to_idx[u] = idx

    bfs_cache: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def reachable_next(cur_idx: int, visited_mask: int) -> list[tuple[int, int]]:
        unvisited_mask = full_mask ^ visited_mask
        key = (cur_idx, unvisited_mask)
        cached = bfs_cache.get(key)
        if cached is not None:
            return cached

        start_u = pt_nodes[cur_idx]
        seen = 1 << start_u
        q: deque[tuple[int, int]] = deque([(start_u, 0)])
        hits: list[tuple[int, int]] = []

        while q:
            u, dist = q.popleft()
            nd = dist + 1
            for v in adj[u]:
                bit = 1 << v
                if seen & bit:
                    continue
                seen |= bit
                t_idx = node_to_idx[v]
                if t_idx != -1 and (unvisited_mask & (1 << t_idx)):
                    hits.append((t_idx, nd))
                    continue
                q.append((v, nd))

        bfs_cache[key] = hits
        return hits

    all_entry_results: dict[int, dict[int, tuple[int, list[int]]]] = {}
    for entry_idx in range(k):
        start_mask = 1 << entry_idx
        dp: dict[tuple[int, int], int] = {(start_mask, entry_idx): 0}
        back: dict[tuple[int, int], tuple[int, int]] = {}

        layers: list[list[tuple[int, int]]] = [[] for _ in range(k + 1)]
        layers[1].append((start_mask, entry_idx))
        in_layers: set[tuple[int, int]] = {(start_mask, entry_idx)}

        for pop in range(1, k):
            for mask, cur_idx in layers[pop]:
                cur_cost = dp[(mask, cur_idx)]
                for nxt_idx, step_dist in reachable_next(cur_idx, mask):
                    n_mask = mask | (1 << nxt_idx)
                    n_state = (n_mask, nxt_idx)
                    n_cost = cur_cost + step_dist
                    prev = dp.get(n_state)
                    if prev is None or n_cost < prev:
                        dp[n_state] = n_cost
                        back[n_state] = (mask, cur_idx)
                        if n_state not in in_layers:
                            in_layers.add(n_state)
                            layers[pop + 1].append(n_state)

        exit_map: dict[int, tuple[int, list[int]]] = {}
        for exit_idx in range(k):
            state = (full_mask, exit_idx)
            if state not in dp:
                continue
            order: list[int] = []
            cur_state: tuple[int, int] | None = state
            while cur_state is not None:
                order.append(cur_state[1])
                cur_state = back.get(cur_state)
            order.reverse()
            exit_map[exit_idx] = (dp[state], order)
        all_entry_results[entry_idx] = exit_map

    return all_entry_results


def build_optimal_snake_path(
    letters: list[tuple[str, list[tuple[int, int]]]],
    all_cells: set[tuple[int, int]],
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], int], dict[str, int]]:
    """Compute globally optimal left-to-right letter-by-letter snake path."""
    glyph_cache: dict[str, dict[int, dict[int, tuple[int, list[int]]]]] = {}
    for ch, _ in letters:
        if ch not in glyph_cache:
            glyph_cache[ch] = solve_glyph_bitmask_dp(ch)

    start_pos = (0, 3)
    prev_states: dict[tuple[int, int], tuple[int, list[list[tuple[int, int]]]]] = {
        start_pos: (0, [])
    }

    for l_idx, (ch, cells) in enumerate(letters):
        future_cells = {pt for _, fut in letters[l_idx + 1 :] for pt in fut}
        letter_forbidden = future_cells | set(cells)
        intra_solutions = glyph_cache[ch]

        next_states: dict[tuple[int, int], tuple[int, list[list[tuple[int, int]]]]] = {}
        for prev_pt, (prev_cost, prev_orders) in prev_states.items():
            for entry_idx, entry_pt in enumerate(cells):
                min_x = max(0, min(prev_pt[0], entry_pt[0]) - 1)
                max_x = min(COLS - 1, max(prev_pt[0], entry_pt[0]) + 1)
                trans_path = bfs_shortest_path(
                    prev_pt,
                    entry_pt,
                    forbidden=letter_forbidden - {entry_pt},
                    preferred=set(),
                    bounds=(min_x, max_x, 0, ROWS - 1),
                )
                trans_steps = len(trans_path) - 1

                for exit_idx, (intra_steps, idx_order) in intra_solutions[entry_idx].items():
                    total = prev_cost + trans_steps + intra_steps
                    exit_pt = cells[exit_idx]
                    best_so_far = next_states.get(exit_pt)
                    if best_so_far is None or total < best_so_far[0]:
                        cell_order = [cells[i] for i in idx_order]
                        next_states[exit_pt] = (total, prev_orders + [cell_order])

        prev_states = next_states

    best_final_pt: tuple[int, int] | None = None
    best_total_with_exit = INF
    best_letter_orders: list[list[tuple[int, int]]] = []

    for exit_pt, (cost_so_far, orders) in prev_states.items():
        exit_dist = (COLS + 4) - exit_pt[0]
        if cost_so_far + exit_dist < best_total_with_exit:
            best_total_with_exit = cost_so_far + exit_dist
            best_final_pt = exit_pt
            best_letter_orders = orders

    assert best_final_pt is not None

    cur = start_pos
    path: list[tuple[int, int]] = [cur]
    hit_step: dict[tuple[int, int], int] = {}

    expected_sequence = [pt for order in best_letter_orders for pt in order]
    unvisited = set(expected_sequence)
    visited_lit: set[tuple[int, int]] = set()

    for goal in expected_sequence:
        forbidden = unvisited - {goal}
        seg = bfs_shortest_path(cur, goal, forbidden=forbidden, preferred=visited_lit)
        for pt in seg[1:]:
            path.append(pt)
            step_idx = len(path) - 1
            if pt == goal and pt not in hit_step:
                hit_step[pt] = step_idx
                unvisited.discard(pt)
                visited_lit.add(pt)
            cur = pt

    exit_y = cur[1]
    for exit_x in range(cur[0] + 1, COLS + 5):
        nxt = (exit_x, exit_y)
        path.append(nxt)
        cur = nxt

    for i in range(len(path) - 1):
        dx = abs(path[i + 1][0] - path[i][0])
        dy = abs(path[i + 1][1] - path[i][1])
        assert dx + dy == 1, f"Non-adjacent step at {i}: {path[i]} -> {path[i + 1]}"

    ordered_hits = sorted(hit_step.keys(), key=lambda p: hit_step[p])
    assert ordered_hits == expected_sequence
    assert set(hit_step.keys()) == all_cells

    turns = sum(
        1
        for i in range(1, len(path) - 1)
        if (path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
        != (path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
    )
    stats = {
        "target_cells": len(all_cells),
        "total_steps": len(path) - 1,
        "dp_predicted_steps": best_total_with_exit,
        "turns": turns,
    }
    return path, hit_step, stats


def cell_xy(col: int, row: int) -> tuple[float, float]:
    return float(PAD_X + col * PITCH), float(PAD_Y + row * PITCH)


def compress_segment_stops(
    positions: list[tuple[int, int]],
) -> list[tuple[int, tuple[int, int]]]:
    """Keep first, last, and corner-turn indices for exact linear translation."""
    n = len(positions)
    stops: list[tuple[int, tuple[int, int]]] = [(0, positions[0])]
    for i in range(1, n - 1):
        dx1 = positions[i][0] - positions[i - 1][0]
        dy1 = positions[i][1] - positions[i - 1][1]
        dx2 = positions[i + 1][0] - positions[i][0]
        dy2 = positions[i + 1][1] - positions[i][1]
        if (dx1, dy1) != (dx2, dy2):
            stops.append((i, positions[i]))
    stops.append((n - 1, positions[-1]))
    return stops


def lerp_hex(c1: str, c2: str, t: float) -> str:
    """Linearly interpolate between two #RRGGBB colors."""
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    r = round(r1 + (r2 - r1) * t)
    g = round(g1 + (g2 - g1) * t)
    b = round(b1 + (b2 - b1) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def pick_cyber_spectrum_color(col: int, row: int, stops: list[str]) -> str:
    """Smooth left-to-right cyber spectrum with subtle diagonal depth."""
    min_col = 3
    max_col = COLS - 4
    t = (col - min_col + (row - 1) * 0.45) / (max_col - min_col + 1.8)
    t = max(0.0, min(1.0, t))
    scaled = t * (len(stops) - 1)
    idx = min(int(scaled), len(stops) - 2)
    frac = scaled - idx
    return lerp_hex(stops[idx], stops[idx + 1], frac)


def render_svg(
    theme: str,
    all_cells: set[tuple[int, int]],
    path: list[tuple[int, int]],
    hit_step: dict[tuple[int, int], int],
) -> str:
    if theme == "light":
        bg_frame = "none"
        empty_color = "#ebedf0"
        flash_color = "#7dd3fc"
        spectrum = ["#38bdf8", "#0ea5e9", "#2563eb", "#6366f1"]
        snake_colors = ["#1e40af", "#2563eb", "#3b82f6", "#60a5fa", "#93c5fd"]
        bar_grad = ("#38bdf8", "#2563eb", "#6366f1")
        bar_track = "#ebedf0"
        glow_opacity = "0.24"
    elif theme == "dark":
        bg_frame = "#0b101b"
        empty_color = "#151d2e"
        flash_color = "#a5f3fc"
        spectrum = ["#22d3ee", "#38bdf8", "#3b82f6", "#818cf8"]
        snake_colors = ["#ffffff", "#67e8f9", "#38bdf8", "#3b82f6", "#818cf8"]
        bar_grad = ("#22d3ee", "#3b82f6", "#818cf8")
        bar_track = "#1e293b"
        glow_opacity = "0.65"
    else:
        raise ValueError(theme)

    total_steps = len(path) - 1
    css_parts: list[str] = []
    cell_class_map: dict[tuple[int, int], str] = {}

    for cell in sorted(all_cells):
        step_idx = hit_step[cell]
        pct = (step_idx / total_steps) * ACTIVE_PCT
        pct_flash = min(pct + 0.7, HOLD_PCT - 0.5)
        pct_settle = min(pct + 2.0, HOLD_PCT - 0.1)
        final_color = pick_cyber_spectrum_color(cell[0], cell[1], spectrum)
        cls = f"c{cell[0]}_{cell[1]}"
        cell_class_map[cell] = cls

        css_parts.append(
            f"@keyframes k{cls}{{"
            f"0%,{max(0.0, pct - 0.15):.2f}%{{fill:{empty_color}}}"
            f"{pct_flash:.2f}%{{fill:{flash_color}}}"
            f"{pct_settle:.2f}%,{HOLD_PCT:.2f}%{{fill:{final_color}}}"
            f"{RESET_PCT:.2f}%,100%{{fill:{empty_color}}}"
            f"}}"
        )
        css_parts.append(
            f".{cls}{{animation:k{cls} {DURATION_SEC:.0f}s linear infinite}}"
        )

    seg_sizes = [11.5, 9.8, 8.4, 7.0, 5.6]
    seg_radii = [3.2, 2.6, 2.2, 1.9, 1.6]
    start_pt = path[0]
    extended = [
        (start_pt[0] - 4, start_pt[1]),
        (start_pt[0] - 3, start_pt[1]),
        (start_pt[0] - 2, start_pt[1]),
        (start_pt[0] - 1, start_pt[1]),
    ] + path

    snake_rects: list[str] = []
    for k in range(5):
        size = seg_sizes[k]
        radius = seg_radii[k]
        offset = (CELL - size) / 2.0
        seg_positions = [extended[i + (4 - k)] for i in range(len(path))]
        stops = compress_segment_stops(seg_positions)

        stop_rules: list[str] = []
        for step_i, (cx, cy) in stops:
            pct = (step_i / total_steps) * ACTIVE_PCT
            px, py = cell_xy(cx, cy)
            tx = px + offset
            ty = py + offset
            if step_i == len(path) - 1:
                stop_rules.append(
                    f"{pct:.2f}%{{transform:translate({tx:.2f}px,{ty:.2f}px);opacity:1}}"
                )
                stop_rules.append(
                    f"{pct + 0.2:.2f}%,99.8%{{transform:translate({tx:.2f}px,{ty:.2f}px);opacity:0}}"
                )
            else:
                stop_rules.append(
                    f"{pct:.2f}%{{transform:translate({tx:.2f}px,{ty:.2f}px);opacity:1}}"
                )

        start_px, start_py = cell_xy(seg_positions[0][0], seg_positions[0][1])
        stop_rules.append(
            f"99.9%{{transform:translate({start_px + offset:.2f}px,{start_py + offset:.2f}px);opacity:0}}"
        )
        stop_rules.append(
            f"100%{{transform:translate({start_px + offset:.2f}px,{start_py + offset:.2f}px);opacity:1}}"
        )

        css_parts.append(f"@keyframes s{k}{{{''.join(stop_rules)}}}")
        css_parts.append(
            f".s{k}{{fill:{snake_colors[k]};animation:s{k} {DURATION_SEC:.0f}s linear infinite}}"
        )
        filter_attr = ' filter="url(#hud-glow)"' if k == 0 else ""
        snake_rects.append(
            f'<rect class="s{k}"{filter_attr} width="{size:.1f}" height="{size:.1f}" rx="{radius:.1f}" ry="{radius:.1f}"/>'
        )

    css_parts.append(
        f"@keyframes bar{{"
        f"0%{{transform:scaleX(0);opacity:1}}"
        f"{ACTIVE_PCT:.2f}%,{HOLD_PCT:.2f}%{{transform:scaleX(1);opacity:1}}"
        f"{RESET_PCT:.2f}%{{transform:scaleX(1);opacity:0}}"
        f"99.5%,100%{{transform:scaleX(0);opacity:0}}"
        f"}}"
    )
    css_parts.append(
        f".pbar{{fill:url(#cyber-bar);transform-origin:0 0;animation:bar {DURATION_SEC:.0f}s linear infinite}}"
    )

    grid_rects: list[str] = []
    for r in range(ROWS):
        for c in range(COLS):
            x, y = cell_xy(c, r)
            cls = cell_class_map.get((c, r))
            if cls:
                grid_rects.append(
                    f'<rect class="{cls}" x="{x:.0f}" y="{y:.0f}" width="{CELL}" height="{CELL}" rx="2.5" ry="2.5" fill="{empty_color}"/>'
                )
            else:
                grid_rects.append(
                    f'<rect x="{x:.0f}" y="{y:.0f}" width="{CELL}" height="{CELL}" rx="2.5" ry="2.5" fill="{empty_color}"/>'
                )

    bg_rect = (
        f'<rect x="0" y="0" width="{VIEW_W}" height="{VIEW_H}" rx="12" ry="12" fill="{bg_frame}"/>\n'
        if bg_frame != "none"
        else ""
    )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {VIEW_W} {VIEW_H}" width="100%" role="img" aria-label="{WORD} cyber contribution grid snake animation">\n'
        f"<defs>\n"
        f'  <clipPath id="grid-clip"><rect x="{PAD_X}" y="{PAD_Y}" width="{GRID_W}" height="{GRID_H}" rx="2"/></clipPath>\n'
        f'  <linearGradient id="cyber-bar" x1="0%" y1="0%" x2="100%" y2="0%">\n'
        f'    <stop offset="0%" stop-color="{bar_grad[0]}"/>\n'
        f'    <stop offset="50%" stop-color="{bar_grad[1]}"/>\n'
        f'    <stop offset="100%" stop-color="{bar_grad[2]}"/>\n'
        f"  </linearGradient>\n"
        f'  <filter id="hud-glow" x="-40%" y="-40%" width="180%" height="180%">\n'
        f'    <feGaussianBlur stdDeviation="2.2" result="blur"/>\n'
        f'    <feFlood flood-color="{flash_color}" flood-opacity="{glow_opacity}" result="tint"/>\n'
        f'    <feComposite in="tint" in2="blur" operator="in" result="glow"/>\n'
        f"    <feMerge><feMergeNode in=\"glow\"/><feMergeNode in=\"SourceGraphic\"/></feMerge>\n"
        f"  </filter>\n"
        f"  <style>{''.join(css_parts)}</style>\n"
        f"</defs>\n"
        f"{bg_rect}"
        f"<g>\n  "
        + "\n  ".join(grid_rects)
        + "\n</g>\n"
        + '<g clip-path="url(#grid-clip)">\n  '
        + "\n  ".join(snake_rects)
        + "\n</g>\n"
        + f'<g transform="translate({PAD_X},{BAR_Y})">'
        + f'<rect x="0" y="0" width="{GRID_W}" height="{BAR_H}" rx="3" ry="3" fill="{bar_track}"/>'
        + f'<rect class="pbar" filter="url(#hud-glow)" x="0" y="0" width="{GRID_W}" height="{BAR_H}" rx="3" ry="3"/>'
        + "</g>\n"
        + "</svg>\n"
    )
    return svg


def main() -> None:
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parent.parent
    assets_dir = repo_root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    letters, all_cells = build_letter_cells()
    path, hit_step, stats = build_optimal_snake_path(letters, all_cells)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"Word: {WORD} | Grid: {COLS}x{ROWS} | Target cells: {stats['target_cells']} | "
        f"Optimal path steps: {stats['total_steps']} (DP={stats['dp_predicted_steps']}) | "
        f"Turns: {stats['turns']} | Solved in {elapsed_ms:.1f} ms"
    )
    print(f"Bitmap preview ({COLS}x{ROWS}):")
    for r in range(ROWS):
        row_chars = ["#" if (c, r) in all_cells else "." for c in range(COLS)]
        print(f"r{r}: " + "".join(row_chars))

    for theme in ("light", "dark"):
        svg_text = render_svg(theme, all_cells, path, hit_step)
        assert "<script" not in svg_text.lower()
        ET.fromstring(svg_text)
        out_path = assets_dir / f"johnny-snake-{theme}.svg"
        out_path.write_text(svg_text, encoding="utf-8")
        size_kb = out_path.stat().st_size / 1024.0
        print(f"Wrote {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
