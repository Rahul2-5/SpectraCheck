"""Helpers: single files, rows of parquet files, members of tar.gz archives. All read over the network, nothing kept."""
import io, random, tarfile, time, sys; sys.path.insert(0, "/tmp/claude-0/s/794284144744/scratchpad/v6/py"); from webfile import WebFile, url, ask; from listing import listing; import httpx, pyarrow.parquet as pq
def file_bytes(repo, rev, path):
    u = url(repo, rev, path)
    for _ in range(4):
        q = ask("GET", u)
        if q.status_code in (301, 302, 303, 307, 308): u = str(httpx.URL(u).join(q.headers["location"])); continue
        if q.status_code == 200: return q.content
        raise OSError(f"{q.status_code} {path}")
    raise OSError("redirects")
def names(repo, end=(".png", ".jpg", ".jpeg", ".webp")): return sorted(f[0] for f in listing(repo)["files"] if f[0].lower().endswith(end))
def rows(repo, path, group=None, columns=None, rev=None):
    q = pq.ParquetFile(WebFile(url(repo, rev or listing(repo)["rev"], path), 2**20)); g = random.randrange(q.metadata.num_row_groups) if group is None else group; return g, q.read_row_group(g, columns=columns).to_pylist(), q
