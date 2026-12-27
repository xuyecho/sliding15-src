import base64
import os
import heapq
import lzma

# Additive disjoint pattern databases over 2x2 quadrant tile groups.
# Each table maps a packed code (blank cell, then the group tiles' cells,
# 4 bits each) to the fewest moves of those tiles that bring them home,
# blank moves through other tiles costing 0. The four values sum to an
# admissible heuristic because every move slides a tile of exactly one
# group. Tables are stored lzma-compressed and base85-encoded as one
# line of text in tables.txt (concatenated byte tables of 2^20, 2^20,
# 2^20 and 2^16 entries) and decompressed once at start.
GROUPS = [[1, 2, 5, 6], [3, 4, 7, 8], [9, 10, 13, 14], [11, 12, 15]]
TILE_OFF = [0] * 16
for _gi, _g in enumerate(GROUPS):
    for _i, _t in enumerate(_g):
        TILE_OFF[_t] = 20 * _gi + 4 * (_i + 1)
NEIGH = []
for _c in range(16):
    _r, _cc = divmod(_c, 4)
    _ns = []
    for _dr, _dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        _nr, _nc = _r + _dr, _cc + _dc
        if 0 <= _nr < 4 and 0 <= _nc < 4:
            _nb = _nr * 4 + _nc
            _ns.append((_nb, 4 * _nb, _nb | (_nb << 20) | (_nb << 40) | (_nb << 60)))
    NEIGH.append(tuple(_ns))
BLANK_MASK = ~(15 | (15 << 20) | (15 << 40) | (15 << 60))
GOAL_CB = sum((c + 1) << (4 * c) for c in range(15))
MASK64 = (1 << 64) - 1
MASK80 = (1 << 80) - 1
MASK160 = (1 << 160) - 1

def load_tables():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "tables.txt"), "r", encoding="ascii") as fh:
        raw = lzma.decompress(base64.b85decode(fh.read().strip()))
    return (raw[0:1048576], raw[1048576:2097152],
            raw[2097152:3145728], raw[3145728:3211264])

TABLES = load_tables()
T0, T1, T2, T3 = TABLES

def solve(board):
    pos = [0] * 16
    for cell, t in enumerate(board):
        pos[t] = cell
    blank = pos[0]
    packed = 0
    for gi, g in enumerate(GROUPS):
        code = blank
        for i, t in enumerate(g):
            code |= pos[t] << (4 * (i + 1))
        packed |= code << (20 * gi)
    h = (T0[packed & 1048575] + T1[(packed >> 20) & 1048575]
         + T2[(packed >> 40) & 1048575] + T3[(packed >> 60) & 1048575])
    cb = 0
    for cell, t in enumerate(board):
        cb |= t << (4 * cell)
    if cb == GOAL_CB:
        return 0
    # A* with heap of packed ints: priority (f, -g) in the high bits,
    # then board code, packed pattern codes, blank, previous blank, g.
    heap = [(((h << 8) | 255) << 160)
            | (cb | (packed << 64) | (blank << 144) | (blank << 148))]
    best = {cb: 0}
    push = heapq.heappush
    pop = heapq.heappop
    while heap:
        st = pop(heap) & MASK160
        cb = st & MASK64
        g = (st >> 152) & 255
        if best[cb] < g:
            continue
        if cb == GOAL_CB:
            return g
        packed = (st >> 64) & MASK80
        blank = (st >> 144) & 15
        prev = (st >> 148) & 15
        ng = g + 1
        base_packed = packed & BLANK_MASK
        sh_blank = 4 * blank
        for nb, sh_nb, pat in NEIGH[blank]:
            if nb == prev:
                continue
            t = (cb >> sh_nb) & 15
            ncb = cb ^ (t << sh_blank) ^ (t << sh_nb)
            try:
                if best[ncb] <= ng:
                    continue
            except KeyError:
                pass
            best[ncb] = ng
            off = TILE_OFF[t]
            npacked = (base_packed | pat) & ~(15 << off) | (blank << off)
            nh = (T0[npacked & 1048575] + T1[(npacked >> 20) & 1048575]
                  + T2[(npacked >> 40) & 1048575]
                  + T3[(npacked >> 60) & 1048575])
            push(heap, ((((ng + nh) << 8) | (255 - ng)) << 160)
                 | (ncb | (npacked << 64) | (nb << 144)
                    | (blank << 148) | (ng << 152)))
    return -1

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = [n for n in os.listdir(in_dir) if n.endswith(".in")][0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = list(map(int, fh.read().split()))
    ans = [str(solve(data[i:i + 16])) for i in range(0, len(data), 16)]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(ans) + "\n")

if __name__ == "__main__":
    main()
