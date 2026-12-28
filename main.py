import sys
sys.setrecursionlimit(10000)

def solve_one(U, sets):
    full = (1 << U) - 1
    # dedupe, drop empty, drop dominated (subset of another)
    uniq = list({s for s in sets if s})
    uniq.sort(key=lambda s: -s.bit_count())
    kept = []
    for s in uniq:
        if any(s | k == k for k in kept):
            continue
        kept.append(s)
    sets = kept
    union = 0
    for s in sets:
        union |= s
    if union != full:
        return -1
    # greedy upper bound (several tie-break variants)
    def greedy(score_fn):
        covered = 0; cnt = 0
        while covered != full:
            best = max(sets, key=lambda s: score_fn(s, covered))
            gain = (best & ~covered).bit_count()
            if gain == 0:
                return 10**9
            covered |= best; cnt += 1
        return cnt
    best = min(
        greedy(lambda s, c: (s & ~c).bit_count()),
        greedy(lambda s, c: (s & ~c).bit_count() / (1 + (s & c).bit_count())),
    )
    # element -> sets covering it
    elem_sets = [[] for _ in range(U)]
    for s in sets:
        m = s
        while m:
            b = m & -m
            elem_sets[b.bit_length() - 1].append(s)
            m ^= b
    # incompatibility: elements no single set covers together (for packing bound)
    incompat = [0] * U
    for e in range(U):
        together = 0
        for s in elem_sets[e]:
            together |= s
        incompat[e] = full & ~together
    max_cover = max(s.bit_count() for s in sets)
    seen = {}

    def lower_bound(uncovered):
        lb = -(-uncovered.bit_count() // max_cover)
        # packing bound: greedy maximal pairwise-incompatible subset
        rest = uncovered; pack = 0
        while rest:
            b = rest & -rest
            e = b.bit_length() - 1
            pack += 1
            rest &= incompat[e]
        return max(lb, pack)

    def dfs(uncovered, depth):
        nonlocal best
        if uncovered == 0:
            if depth < best:
                best = depth
            return
        if depth + lower_bound(uncovered) >= best:
            return
        prev = seen.get(uncovered)
        if prev is not None and prev <= depth:
            return
        seen[uncovered] = depth
        # branch on uncovered element with fewest covering sets (that add coverage)
        chosen = None; chosen_opts = None
        m = uncovered
        while m:
            b = m & -m
            e = b.bit_length() - 1
            opts = [s for s in elem_sets[e] if s & uncovered]
            if chosen_opts is None or len(opts) < len(chosen_opts):
                chosen, chosen_opts = e, opts
                if len(opts) <= 2:
                    break
            m ^= b
        # try largest coverage first; skip options dominated within this branch
        opts = sorted(chosen_opts, key=lambda s: -(s & uncovered).bit_count())
        tried = []
        for s in opts:
            cov = s & uncovered
            if any(cov | t == t for t in tried):
                continue
            tried.append(cov)
            dfs(uncovered & ~s, depth + 1)

    dfs(full, 0)
    return best

def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    it = iter(data)
    t = next(it)
    out = []
    for _ in range(t):
        try:
            U = next(it); M = next(it)
        except StopIteration:
            break
        sets = []
        for _ in range(M):
            k = next(it)
            mask = 0
            for _ in range(k):
                mask |= 1 << next(it)
            sets.append(mask)
        out.append(str(solve_one(U, sets)))
    sys.stdout.write("\n".join(out) + ("\n" if out else ""))

if __name__ == "__main__":
    main()
