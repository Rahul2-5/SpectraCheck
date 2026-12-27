"""Read parts of large public files over HTTPS: seek and read, without asking the site's interface for every file."""
import io, threading, time; import httpx
_local = threading.local()
def client():
    if not hasattr(_local, "c"): _local.c = httpx.Client(follow_redirects=False, timeout=60)
    return _local.c
def url(repo, rev, path, kind="datasets/"): return f"https://huggingface.co/{kind}{repo}/resolve/{rev}/{path}"
def ask(method, u, headers=None, tries=7):
    for k in range(tries):
        try: q = client().request(method, u, headers=headers or {})
        except httpx.HTTPError: time.sleep(1.5 * (k + 1)); continue
        if q.status_code == 429: time.sleep(min(60, 12 * (k + 1))); continue
        if q.status_code >= 500: time.sleep(2 * (k + 1)); continue
        return q
    raise OSError("no answer from " + u.split("?")[0][-90:])
class WebFile(io.RawIOBase):
    def __init__(self, u, block=2**18): self.u, self.block, self.pos, self.t, self.real, self.cache, self.got = u, block, 0, 0, None, (0, b""), 0; self.size = self._open()
    def _open(self):
        u = self.u
        for _ in range(4):
            q = ask("GET", u, {"Range": "bytes=0-0"})
            if q.status_code in (301, 302, 303, 307, 308): u = str(httpx.URL(u).join(q.headers["location"])); continue
            if q.status_code == 206: self.real, self.t = u, time.time(); return int(q.headers["content-range"].split("/")[1])
            raise OSError(f"{q.status_code} for {self.u[-90:]}")
        raise OSError("too many redirects")
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, o, w=0): self.pos = o if w == 0 else self.pos + o if w == 1 else self.size + o; return self.pos
    def _range(self, a, n):
        if time.time() - self.t > 2400: self._open()
        q = ask("GET", self.real, {"Range": f"bytes={a}-{min(self.size, a + n) - 1}"})
        if q.status_code in (401, 403): self._open(); q = ask("GET", self.real, {"Range": f"bytes={a}-{min(self.size, a + n) - 1}"})
        if q.status_code != 206: raise OSError(f"{q.status_code} while reading {self.u[-80:]}")
        self.got += len(q.content); return q.content
    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0: return b""
        a, d = self.cache
        if not (a <= self.pos and self.pos + n <= a + len(d)): self.cache = (self.pos, self._range(self.pos, max(n, self.block))); a, d = self.cache
        r = d[self.pos - a : self.pos - a + n]; self.pos += len(r); return r
    def readinto(self, b): r = self.read(len(b)); b[: len(r)] = r; return len(r)
