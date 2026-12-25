"""List the finished phone photos (final.jpg) of Google's public HDR+ burst collection. usage: phone_list.py <out.json>"""
import json, sys, urllib.parse, urllib.request
B = "https://storage.googleapis.com/storage/v1/b/hdrplusdata/o?"; out, token = [], None
for page in range(40):
    q = {"prefix": "20171106/results_20171023/", "fields": "items(name,size,md5Hash),nextPageToken", "maxResults": 1000, "matchGlob": "20171106/results_20171023/*/final.jpg"}
    if token: q["pageToken"] = token
    r = json.load(urllib.request.urlopen(B + urllib.parse.urlencode(q), timeout=30)); out += r.get("items", []); token = r.get("nextPageToken")
    if not token: break
json.dump(out, open(sys.argv[1], "w")); print(len(out), "photos;", out[:2], "typical size MB", round(sorted(int(i["size"]) for i in out)[len(out) // 2] / 1e6, 1) if out else None)
