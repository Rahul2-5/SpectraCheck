import zipfile, hashlib; S="/tmp/claude-0/s/794284144744/scratchpad/"; f=S+"v4/m/fourth.joblib"; o=S+"spectracheck_newer_tools_model_2.zip"
with zipfile.ZipFile(o,"w",zipfile.ZIP_DEFLATED) as z: z.write(f,"artifacts/newer_tools/models/frequency_model.joblib")
with zipfile.ZipFile(o) as z: print(z.namelist(), hashlib.sha256(z.read(z.namelist()[0])).hexdigest())
