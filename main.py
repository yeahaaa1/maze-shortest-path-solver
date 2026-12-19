import os

# Open cells become 0, walls/newlines become 1.
TRANS = bytes(0 if i not in (35, 10) else 1 for i in range(256))


def make_grid(maze):
    cols = maze.find(b"\n")
    if cols == -1:
        cols = len(maze)
    stride = cols + 1
    # Newlines become walls, so moving left/right off a row hits a wall;
    # the extra wall rows above and below stop moves off the top/bottom.
    grid = bytearray(b"\x01" * stride + maze.translate(TRANS) + b"\x01" * (stride + 1))
    return grid, stride


def bfs(grid, stride, start, goal):
    grid[start] = 1
    frontier = [start]
    dist = 0
    while frontier:
        dist += 1
        nxt = []
        append = nxt.append
        for u in frontier:
            v = u - 1
            if not grid[v]:
                grid[v] = 1
                append(v)
            v = u + 1
            if not grid[v]:
                grid[v] = 1
                append(v)
            v = u - stride
            if not grid[v]:
                grid[v] = 1
                append(v)
            v = u + stride
            if not grid[v]:
                grid[v] = 1
                append(v)
        if grid[goal]:
            return dist
        frontier = nxt
    return -1


def astar(grid, stride, start, goal):
    """A* with a Manhattan heuristic. Returns None if it expands too many
    cells, so the caller can fall back to plain BFS."""
    import heapq
    from array import array

    gr, gc = divmod(goal, stride)
    sr, sc = divmod(start, stride)
    gscore = array("i", [-1]) * len(grid)
    gscore[start] = 0
    heap = [(abs(sr - gr) + abs(sc - gc), 0, start, sr, sc)]
    push = heapq.heappush
    pop = heapq.heappop
    pops = 0
    while heap:
        _, negg, u, r, c = pop(heap)
        g = -negg
        if u == goal:
            return g
        if g != gscore[u]:
            continue
        pops += 1
        if pops > 6000:
            return None
        ng = g + 1
        v = u - 1
        if not grid[v] and (gscore[v] < 0 or ng < gscore[v]):
            gscore[v] = ng
            push(heap, (ng + abs(r - gr) + abs(c - 1 - gc), -ng, v, r, c - 1))
        v = u + 1
        if not grid[v] and (gscore[v] < 0 or ng < gscore[v]):
            gscore[v] = ng
            push(heap, (ng + abs(r - gr) + abs(c + 1 - gc), -ng, v, r, c + 1))
        v = u - stride
        if not grid[v] and (gscore[v] < 0 or ng < gscore[v]):
            gscore[v] = ng
            push(heap, (ng + abs(r - 1 - gr) + abs(c - gc), -ng, v, r - 1, c))
        v = u + stride
        if not grid[v] and (gscore[v] < 0 or ng < gscore[v]):
            gscore[v] = ng
            push(heap, (ng + abs(r + 1 - gr) + abs(c - gc), -ng, v, r + 1, c))
    return -1


def bidir(grid, stride, start, goal):
    """Bidirectional BFS, expanding the smaller frontier. Wins on dense
    mazes with cycles; plain BFS wins on tree-like perfect mazes."""
    grid[start] = 2
    grid[goal] = 3
    fa = [start]
    fb = [goal]
    da = db = 0
    while fa and fb:
        if len(fa) <= len(fb):
            da += 1
            nxt = []
            append = nxt.append
            for u in fa:
                v = u - 1
                c = grid[v]
                if c == 3:
                    return da + db
                if not c:
                    grid[v] = 2
                    append(v)
                v = u + 1
                c = grid[v]
                if c == 3:
                    return da + db
                if not c:
                    grid[v] = 2
                    append(v)
                v = u - stride
                c = grid[v]
                if c == 3:
                    return da + db
                if not c:
                    grid[v] = 2
                    append(v)
                v = u + stride
                c = grid[v]
                if c == 3:
                    return da + db
                if not c:
                    grid[v] = 2
                    append(v)
            fa = nxt
        else:
            db += 1
            nxt = []
            append = nxt.append
            for u in fb:
                v = u - 1
                c = grid[v]
                if c == 2:
                    return da + db
                if not c:
                    grid[v] = 3
                    append(v)
                v = u + 1
                c = grid[v]
                if c == 2:
                    return da + db
                if not c:
                    grid[v] = 3
                    append(v)
                v = u - stride
                c = grid[v]
                if c == 2:
                    return da + db
                if not c:
                    grid[v] = 3
                    append(v)
                v = u + stride
                c = grid[v]
                if c == 2:
                    return da + db
                if not c:
                    grid[v] = 3
                    append(v)
            fb = nxt
    return -1


INVERT = bytes([1, 0] + [0] * 254)


def dense_solve(maze, stride):
    grid, stride = make_grid(maze)
    start = maze.find(83) + stride
    goal = maze.find(69) + stride
    if len(maze) > 30000:
        # Count open cells and edges with C-speed bit operations.
        # Tree-like mazes (edges ~= cells) suit plain BFS; mazes with
        # cycles suit bidirectional BFS.
        bits = int.from_bytes(maze.translate(TRANS).translate(INVERT), "little")
        cells = bits.bit_count()
        edges = (bits & (bits >> 8)).bit_count() + \
            (bits & (bits >> (8 * stride))).bit_count()
        if edges * 100 > cells * 101:
            return bidir(grid, stride, start, goal)
    return bfs(grid, stride, start, goal)


def segment_solve(maze, stride):
    """Compress each horizontal run of open cells into one node and run
    Dijkstra over runs. Wins big on long corridors / open rooms, where
    the number of runs is tiny compared with the number of cells."""
    import heapq

    runs = []
    rows = {}
    flat = maze.replace(b"S", b".").replace(b"E", b".")
    pos = 0
    n = len(maze)
    while pos < n:
        start = flat.find(b".", pos)
        if start == -1:
            break
        ends = [x for x in (flat.find(b"#", start), flat.find(b"\n", start))
                if x != -1]
        end = min(ends) if ends else n
        r, c0 = divmod(start, stride)
        rows.setdefault(r, []).append(len(runs))
        runs.append((c0, c0 + (end - start) - 1))
        pos = end
    adj = [[] for _ in runs]
    for r, ids in rows.items():
        below = rows.get(r + 1)
        if not below:
            continue
        i = j = 0
        while i < len(ids) and j < len(below):
            a = runs[ids[i]]
            b = runs[below[j]]
            lo = a[0] if a[0] > b[0] else b[0]
            hi = a[1] if a[1] < b[1] else b[1]
            if lo <= hi:
                adj[ids[i]].append((below[j], lo, hi))
                adj[below[j]].append((ids[i], lo, hi))
            if a[1] < b[1]:
                i += 1
            else:
                j += 1
    sr, sc = divmod(maze.find(83), stride)
    gr, gc = divmod(maze.find(69), stride)

    def find_run(r, c):
        for i in rows[r]:
            if runs[i][0] <= c <= runs[i][1]:
                return i

    s_run = find_run(sr, sc)
    g_run = find_run(gr, gc)
    best = {(s_run, sc): 0}
    heap = [(0, s_run, sc)]
    best_goal = 1 << 60
    while heap:
        d, u, c = heapq.heappop(heap)
        if d >= best_goal:
            break
        if best.get((u, c), -1) != d:
            continue
        if u == g_run:
            cand = d + abs(c - gc)
            if cand < best_goal:
                best_goal = cand
            continue
        for v, lo, hi in adj[u]:
            nc = lo if c < lo else hi if c > hi else c
            nd = d + abs(c - nc) + 1
            key = (v, nc)
            if nd < best.get(key, 1 << 60):
                best[key] = nd
                heapq.heappush(heap, (nd, v, nc))
    return best_goal if best_goal < (1 << 60) else -1


def few_runs(maze):
    """Estimate from samples whether horizontal runs are rare enough for
    segment compression to pay off."""
    n = len(maze)
    if n < 20000:
        return False
    sample = 0
    runs = 0
    step = n // 8
    for k in range(8):
        chunk = maze[k * step:k * step + 4096]
        sample += len(chunk)
        runs += (chunk.count(b"#.") + chunk.count(b"#S") + chunk.count(b"#E")
                 + chunk.count(b"\n.") + chunk.count(b"\nS")
                 + chunk.count(b"\nE"))
    # Average sampled run covers more than 32 cells
    return runs * 32 < sample


def solve(maze):
    cols = maze.find(b"\n")
    stride = (cols if cols != -1 else len(maze)) + 1
    if few_runs(maze):
        return segment_solve(maze, stride)
    # Open mazes: A* heads almost straight for the exit.
    # Dense mazes (perfect mazes, long corridors): plain BFS wins.
    if maze.count(35) * 5 < len(maze) * 2:
        grid, stride = make_grid(maze)
        result = astar(grid, stride, maze.find(83) + stride, maze.find(69) + stride)
        if result is not None:
            return result
    return dense_solve(maze, stride)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = next(n for n in os.listdir(in_dir) if n.endswith(".in"))
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    answers = [str(solve(m)) for m in data.rstrip(b"\n").split(b"\n\n")]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
        f.write("\n".join(answers) + "\n")


main()
