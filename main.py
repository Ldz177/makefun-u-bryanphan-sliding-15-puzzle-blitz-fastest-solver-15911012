"""Exact 15-puzzle solver: bucket A* guided by additive pattern databases.

Two partitions of the fifteen tiles into groups of five.  For each group a
precomputed table gives, for every placement of the group's tiles, the fewest
moves of those tiles that bring them home (the blank may start anywhere and
travel through the other tiles for free), minus the group's Manhattan
distance.  The tables are stored deflated and base64-encoded in table.txt.

Each partition is read two ways: as it stands, and transposed.  Transposing
the board (swapping rows and columns) turns one partition into another
partition of the tiles, and the same tables read at transposed positions
give that second partition's bound, so two stored partitions yield four
bounds.  For one reading the bound is the Manhattan distance of the whole
board plus the sum of its three group table values; the search bound is the
largest of the four reading bounds.  Each bound never overshoots the true
number of moves, and the A* search expands boards in order of moves made
plus bound (deepest first inside one round) until no shorter answer can
exist, so every answer printed is proven to be the fewest moves.
"""
import os
import zlib
import base64

PARTS = [[[1, 2, 3, 4, 8], [5, 6, 9, 10, 13], [7, 11, 12, 14, 15]],
         [[1, 2, 5, 6, 9], [3, 4, 7, 8, 12], [10, 11, 13, 14, 15]]]

# DIGITS[partition][group][i]: which base-16 digit of the group's table
# index holds the position of the group's i-th tile.  The assignment is
# chosen so the stored tables deflate smaller; it changes nothing else.
DIGITS = [[[0, 3, 2, 1, 4], [2, 0, 3, 4, 1], [3, 4, 0, 2, 1]],
          [[1, 4, 3, 0, 2], [4, 1, 0, 3, 2], [4, 0, 1, 3, 2]]]

# TR[cell]: cell mirrored across the main diagonal.
TR = [(c % 4) * 4 + c // 4 for c in range(16)]
ID = list(range(16))
# Readings: (partition index, position transform).  For a transposed
# reading the digit stored for a group tile t is TR[pos[inv[t]]], where
# inv[t] is the tile whose home transposes to t's home.
READINGS = [(0, ID), (0, TR), (1, ID), (1, TR)]
INV = []
for _pi, _sigma in READINGS:
    _tm = [0] + [_sigma[t - 1] + 1 for t in range(1, 16)]
    _inv = [0] * 16
    for _x in range(1, 16):
        _inv[_tm[_x]] = _x
    INV.append(_inv)

# MDIST[t][cell]: Manhattan distance of tile t sitting in cell from its home.
MDIST = [[0] * 16]
for _t in range(1, 16):
    _home = _t - 1
    MDIST.append([abs(c // 4 - _home // 4) + abs(c % 4 - _home % 4)
                  for c in range(16)])

# NEIGH[blank]: (cell, 4*cell, digit deltas for the four readings,
# Manhattan-distance change per tile) for each cell beside the blank.
NEIGH = []
for _blank in range(16):
    _r, _col = divmod(_blank, 4)
    _ns = []
    for _a in ((_blank - 4) if _r > 0 else None,
               (_blank + 4) if _r < 3 else None,
               (_blank - 1) if _col > 0 else None,
               (_blank + 1) if _col < 3 else None):
        if _a is None:
            continue
        _deltas = tuple(sigma[_blank] - sigma[_a] for _pi, sigma in READINGS)
        _mdd = tuple(MDIST[t][_blank] - MDIST[t][_a] for t in range(16))
        _ns.append((_a, 4 * _a) + _deltas + (_mdd,))
    NEIGH.append(tuple(_ns))


def load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'table.txt')
    with open(path, 'rb') as fh:
        raw = zlib.decompress(base64.b64decode(fh.read()))
    tables = [raw[i * 1048576:(i + 1) * 1048576] for i in range(6)]
    # td[t]: per reading (table, digit shift in packed index, group shift,
    # digit shift within its group)
    td = [None] * 16
    for t in range(1, 16):
        row = []
        for ri, (pi, sigma) in enumerate(READINGS):
            tt = sigma[t - 1] + 1
            for gi, group in enumerate(PARTS[pi]):
                if tt in group:
                    sh = 20 * gi + 4 * DIGITS[pi][gi][group.index(tt)]
                    row += [tables[pi * 3 + gi], sh, 20 * gi, sh - 20 * gi]
        td[t] = tuple(row)
    return tables, td


def solve(board, tables, td):
    pos = [0] * 16
    bint = 0
    md = 0
    for c, t in enumerate(board):
        pos[t] = c
        bint |= t << (4 * c)
        if t:
            md += MDIST[t][c]
    ips = []
    ds = []
    for ri, (pi, sigma) in enumerate(READINGS):
        inv = INV[ri]
        ip = 0
        dsum = 0
        for gi, group in enumerate(PARTS[pi]):
            idx = 0
            for ii, t in enumerate(group):
                idx |= sigma[pos[inv[t]]] << (4 * DIGITS[pi][gi][ii])
            ip |= idx << (20 * gi)
            dsum += tables[pi * 3 + gi][idx]
        ips.append(ip)
        ds.append(dsum)
    nds = ds[0]
    if ds[1] > nds:
        nds = ds[1]
    if ds[2] > nds:
        nds = ds[2]
    if ds[3] > nds:
        nds = ds[3]
    h = md + nds
    if h == 0:
        return 0
    blank = pos[0]
    # Buckets hold flat node fields: board, ip0..ip3, ds0..ds3, md,
    # blank|prev<<4.  Bucket key is f*64+g.
    buckets = [None] * 12800
    buckets[h * 64] = [bint, ips[0], ips[1], ips[2], ips[3],
                       ds[0], ds[1], ds[2], ds[3], md, blank | blank << 4]
    seen = {bint: 0}
    seen_get = seen.get
    fptr = h
    gcur = 0
    best = 999
    neigh = NEIGH
    while fptr < best:
        key = fptr * 64 + gcur
        lst = buckets[key]
        if lst is None:
            if gcur > 0:
                gcur -= 1
                continue
            fptr += 1
            gcur = fptr
            continue
        while lst:
            bp = lst.pop()
            md = lst.pop()
            ds3 = lst.pop()
            ds2 = lst.pop()
            ds1 = lst.pop()
            ds0 = lst.pop()
            ip3 = lst.pop()
            ip2 = lst.pop()
            ip1 = lst.pop()
            ip0 = lst.pop()
            board_i = lst.pop()
            g = gcur
            if seen_get(board_i, 99) < g:
                continue
            blank = bp & 15
            prev = bp >> 4
            ng = g + 1
            sb = 4 * blank
            jump = False
            for a, sa, d0, d1, d2, d3, mdd in neigh[blank]:
                if a == prev:
                    continue
                t = (board_i >> sa) & 15
                cb = board_i ^ (t << sa) ^ (t << sb)
                if seen_get(cb, 99) <= ng:
                    continue
                (tab0, sh0, gs0, sr0, tab1, sh1, gs1, sr1,
                 tab2, sh2, gs2, sr2, tab3, sh3, gs3, sr3) = td[t]
                nip0 = ip0 + (d0 << sh0)
                idx0 = (ip0 >> gs0) & 0xFFFFF
                nds0 = ds0 - tab0[idx0] + tab0[idx0 + (d0 << sr0)]
                nip1 = ip1 + (d1 << sh1)
                idx1 = (ip1 >> gs1) & 0xFFFFF
                nds1 = ds1 - tab1[idx1] + tab1[idx1 + (d1 << sr1)]
                nip2 = ip2 + (d2 << sh2)
                idx2 = (ip2 >> gs2) & 0xFFFFF
                nds2 = ds2 - tab2[idx2] + tab2[idx2 + (d2 << sr2)]
                nip3 = ip3 + (d3 << sh3)
                idx3 = (ip3 >> gs3) & 0xFFFFF
                nds3 = ds3 - tab3[idx3] + tab3[idx3 + (d3 << sr3)]
                nmd = md + mdd[t]
                nds = nds0
                if nds1 > nds:
                    nds = nds1
                if nds2 > nds:
                    nds = nds2
                if nds3 > nds:
                    nds = nds3
                nh = nmd + nds
                if nh == 0:
                    if ng < best:
                        best = ng
                    seen[cb] = ng
                    continue
                f = ng + nh
                if f >= best:
                    continue
                seen[cb] = ng
                k2 = f * 64 + ng
                lst2 = buckets[k2]
                if lst2 is None:
                    buckets[k2] = [cb, nip0, nip1, nip2, nip3,
                                   nds0, nds1, nds2, nds3, nmd,
                                   a | blank << 4]
                else:
                    lst2.extend((cb, nip0, nip1, nip2, nip3,
                                 nds0, nds1, nds2, nds3, nmd,
                                 a | blank << 4))
                if f < fptr:
                    fptr = f
                    gcur = 63
                    jump = True
                elif f == fptr and ng > gcur:
                    gcur = ng
                    jump = True
            if jump:
                break
        if not lst:
            buckets[key] = None
    return best


def solve_md(board, cap=60000):
    """Exact A* on the Manhattan bound alone, for boards near home.
    Returns None if the expansion cap is hit, so the caller can fall back
    to the pattern-database search."""
    bint = 0
    md = 0
    blank = 0
    for c, t in enumerate(board):
        bint |= t << (4 * c)
        if t:
            md += MDIST[t][c]
        else:
            blank = c
    if md == 0:
        return 0
    neigh = []
    for blank_c in range(16):
        r, col = divmod(blank_c, 4)
        ns = []
        if r > 0:
            ns.append((blank_c - 4, 4 * (blank_c - 4)))
        if r < 3:
            ns.append((blank_c + 4, 4 * (blank_c + 4)))
        if col > 0:
            ns.append((blank_c - 1, 4 * (blank_c - 1)))
        if col < 3:
            ns.append((blank_c + 1, 4 * (blank_c + 1)))
        neigh.append(tuple(ns))
    buckets = [None] * 12800
    buckets[md * 64] = [(bint, md, blank | blank << 4)]
    seen = {bint: 0}
    seen_get = seen.get
    fptr = md
    gcur = 0
    best = 999
    exp = 0
    while fptr < best:
        key = fptr * 64 + gcur
        lst = buckets[key]
        if lst is None:
            if gcur > 0:
                gcur -= 1
                continue
            fptr += 1
            gcur = fptr
            continue
        board_i, md, bp = lst.pop()
        if not lst:
            buckets[key] = None
        g = gcur
        if seen_get(board_i, 99) < g:
            continue
        exp += 1
        if exp > cap:
            return None
        blank = bp & 15
        prev = bp >> 4
        ng = g + 1
        sb = 4 * blank
        for a, sa in neigh[blank]:
            if a == prev:
                continue
            t = (board_i >> sa) & 15
            cb = board_i ^ (t << sa) ^ (t << sb)
            if seen_get(cb, 99) <= ng:
                continue
            nmd = md + MDIST[t][blank] - MDIST[t][a]
            if nmd == 0:
                if ng < best:
                    best = ng
                seen[cb] = ng
                continue
            f = ng + nmd
            if f >= best:
                continue
            seen[cb] = ng
            k2 = f * 64 + ng
            lst2 = buckets[k2]
            if lst2 is None:
                buckets[k2] = [(cb, nmd, a | blank << 4)]
            else:
                lst2.append((cb, nmd, a | blank << 4))
            if f < fptr:
                fptr = f
                gcur = 63
            elif f == fptr and ng > gcur:
                gcur = ng
    return best


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    names = os.listdir(in_dir)
    name = names[0]
    with open(os.path.join(in_dir, name), 'rb') as fh:
        nums = list(map(int, fh.read().split()))
    boards = [nums[i:i + 16] for i in range(0, len(nums), 16)]
    answers = None
    mds = [sum(MDIST[t][c] for c, t in enumerate(board) if t)
           for board in boards]
    if max(mds) <= 12:
        trial = [solve_md(board) for board in boards]
        if all(v is not None for v in trial):
            answers = [str(v) for v in trial]
    if answers is None:
        tables, td = load_tables()
        answers = [str(solve(board, tables, td)) for board in boards]
    out_name = name[:-3] + '.out' if name.endswith('.in') else name + '.out'
    with open(os.path.join(out_dir, out_name), 'w') as fh:
        fh.write('\n'.join(answers) + '\n')


if __name__ == '__main__':
    main()
