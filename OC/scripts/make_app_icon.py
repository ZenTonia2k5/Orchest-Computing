"""
Generates crisp application icons (PNG + Windows .ico) using pure Python stdlib
so macOS (.app), Windows (.lnk), and Linux (.desktop) installers get a real icon
with zero external image-library dependencies.
"""

import argparse
import os
import struct
import zlib


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def render_icon_rgba(size: int = 256) -> bytes:
    """Renders a rounded-square dark-navy icon with a glowing cyan/emerald swarm emblem."""
    rows = bytearray()
    cx = cy = size / 2.0
    r_corner = size * 0.22
    pad = size * 0.04

    # 3 swarm nodes forming a triangle inside the icon
    nodes = [
        (cx, size * 0.30),
        (size * 0.30, size * 0.67),
        (size * 0.70, size * 0.67),
    ]
    node_r = size * 0.085
    line_w = size * 0.022

    def dist_seg(px, py, ax, ay, bx, by):
        vx, vy = bx - ax, by - ay
        wx, wy = px - ax, py - ay
        c1 = vx * wx + vy * wy
        if c1 <= 0:
            return ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
        c2 = vx * vx + vy * vy
        if c2 <= c1:
            return ((px - bx) ** 2 + (py - by) ** 2) ** 0.5
        t = c1 / c2
        projx, projy = ax + t * vx, ay + t * vy
        return ((px - projx) ** 2 + (py - projy) ** 2) ** 0.5

    for y in range(size):
        rows.append(0)  # PNG filter type 0
        for x in range(size):
            # Rounded rectangle SDF
            dx = max(abs(x - cx) - (cx - pad - r_corner), 0.0)
            dy = max(abs(y - cy) - (cy - pad - r_corner), 0.0)
            sdf = (dx * dx + dy * dy) ** 0.5 - r_corner

            if sdf > 1.0:
                rows.extend((0, 0, 0, 0))
                continue

            alpha = 255 if sdf <= 0 else int(max(0.0, min(1.0, 1.0 - sdf)) * 255)
            # Subtle navy-to-slate gradient background
            t_bg = (x + y) / (2.0 * size)
            r = int(15 + t_bg * 18)
            g = int(28 + t_bg * 34)
            b = int(58 + t_bg * 54)

            # Connecting edges between the 3 swarm nodes
            for i in range(3):
                ax, ay = nodes[i]
                bx, by = nodes[(i + 1) % 3]
                d_edge = dist_seg(x, y, ax, ay, bx, by)
                if d_edge < line_w:
                    r, g, b = 56, 189, 248  # sky cyan

            # Glowing nodes
            for idx, (nx, ny) in enumerate(nodes):
                dn = ((x - nx) ** 2 + (y - ny) ** 2) ** 0.5
                if dn < node_r:
                    if idx == 0:
                        r, g, b = 16, 185, 129  # emerald host node
                    else:
                        r, g, b = 56, 189, 248  # cyan worker nodes
                elif dn < node_r * 1.4:
                    glow = 1.0 - (dn - node_r) / (node_r * 0.4)
                    r = int(r + (56 - r) * glow * 0.45)
                    g = int(g + (210 - g) * glow * 0.45)
                    b = int(b + (248 - b) * glow * 0.45)

            rows.extend((r, g, b, alpha))
    return bytes(rows)


def write_png(path: str, size: int = 256) -> bytes:
    raw = render_icon_rgba(size)
    ihdr = struct.pack("!IIBBBBB", size, size, 8, 6, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw, level=6))
        + _png_chunk(b"IEND", b"")
    )
    with open(path, "wb") as f:
        f.write(png_bytes)
    return png_bytes


def write_ico_from_png(ico_path: str, png_bytes: bytes, size: int = 256) -> None:
    # Modern Windows Vista+ .ico supports embedded PNG directly
    w = 0 if size >= 256 else size
    h = 0 if size >= 256 else size
    header = struct.pack("<HHH", 0, 1, 1)
    entry = struct.pack("<BBBBHHII", w, h, 0, 0, 1, 32, len(png_bytes), 6 + 16)
    with open(ico_path, "wb") as f:
        f.write(header + entry + png_bytes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--png", required=True, help="Output PNG path")
    parser.add_argument("--ico", default=None, help="Optional output Windows .ico path")
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
    png_bytes = write_png(args.png, args.size)
    if args.ico:
        write_ico_from_png(args.ico, png_bytes, args.size)


if __name__ == "__main__":
    main()

