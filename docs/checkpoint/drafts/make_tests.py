"""usage: make_tests.py <suite folder 3.13> <suite folder 3.11> <react passed> <browser passed>   Writes tests.md from the real summary lines."""
import re, sys; from pathlib import Path
D = Path(__file__).parent; total = {}
for name, folder in (("3.13", sys.argv[1]), ("3.11", sys.argv[2])):
    c = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    for i in range(1, 5):
        last = (Path(folder) / f"{i}.txt").read_text().strip().split("\n")[-1]; assert " passed" in last and " in " in last, last
        for n, k in re.findall(r"(\d+) (passed|failed|skipped|error)", last): c[k] += int(n)
    assert c["failed"] == c["error"] == 0, (name, c); total[name] = c
a, b = total["3.13"], total["3.11"]; assert a == b, total
text = f'''- Command: `python -m pytest -q`, run in four parts with Python 3.13 and with Python 3.11.
- Result with each version: {a["passed"]} passed, 0 failed, {a["skipped"]} skipped. The skipped test checks the earlier
  model file, which is only on the team's Drive.
- `npx vitest run`: {sys.argv[3]} passed. `npx playwright test`: {sys.argv[4]} passed.
- Synthetic images cover a freeze, one evaluation and the app with this profile.
- After training, in the real page: a photo, an AI image and a large photo gave a class, a score
  and, for the large one, the caution. Fourteen unusual uploads (blank images, a screenshot, a
  cut-off file, a GIF and others) gave either a result or a clear message.
- Not run: anything that reads test images, and a physical phone.'''
(D / "tests.md").write_text(text + "\n"); print(text)
