"""Pictures that are neither photos nor made by an AI image tool: screenshots of the demo page, charts, drawings. Small and descriptive."""
from lib import *
import glob,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from PIL import ImageDraw,ImageFont; import pandas as pd
r=np.random.default_rng(9); out=[]
def add(kind,name,im):
    if min(im.size)<256: return
    F=feats(im); J=feats(jpg(im,85)); out.append((kind,name,im.size,score(M['now'],F),score(M['old'],F),score(M['now'],J)))
for f in sorted(glob.glob(S+'/shots/*.png')+glob.glob(S+'/shots_final/*.png')+glob.glob(S+'/uishots/*.png')+glob.glob(S+'/ui_*.png')+['/home/user/SpectraCheck/reports/phase_8_desktop.png','/home/user/SpectraCheck/reports/phase_8_mobile.png']): add('page screenshot',f.split('/')[-1],rgb(f))
for f in glob.glob('/home/user/SpectraCheck/reports/*/figures/phase_6*.png'): add('project chart',f.split('/')[-3]+f[-8:],rgb(f))
sp=S+'/venv/lib/python3.13/site-packages/'
for f in('matplotlib/mpl-data/sample_data/logo2.png','matplotlib/mpl-data/sample_data/Minduka_Present_Blue_Pack.png'): add('logo/clip art',f.split('/')[-1],rgb(sp+f))
for f in('matplotlib/mpl-data/sample_data/grace_hopper.jpg','sklearn/datasets/images/flower.jpg','sklearn/datasets/images/china.jpg'): add('photo from a library',f.split('/')[-1],rgb(sp+f))
styles=['default','ggplot','dark_background','seaborn-v0_8','bmh','fivethirtyeight']
for i in range(24):
    with plt.style.context(styles[i%6]):
        fig,ax=plt.subplots(figsize=(10.24,[10.24,6.4,7.68][i%3]),dpi=100); t=i%4
        if t==0: ax.plot(np.cumsum(r.normal(size=60)),lw=3); ax.plot(np.cumsum(r.normal(size=60)),lw=3)
        if t==1: ax.barh([f'Item {j}' for j in range(9)],np.sort(r.random(9)))
        if t==2: ax.scatter(*r.normal(size=(2,300)),c=r.random(300),s=60)
        if t==3: ax.pie(r.random(5),labels=list('ABCDE'))
        ax.set_title(f'Yearly results by group, part {i}',fontsize=20); s=io.BytesIO(); fig.savefig(s); plt.close(fig); add('own chart',f'c{i}',rgb(s.getvalue()))
font=lambda n:ImageFont.truetype(sp+'matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf',n)
for i in range(20):
    im=Image.new('RGB',(1024,[1024,768][i%2]),tuple(int(v) for v in r.integers(0,256,3))); d=ImageDraw.Draw(im)
    for _ in range(int(r.integers(3,14))):
        x,y=r.integers(0,900,2); w,h=r.integers(60,400,2); c=tuple(int(v) for v in r.integers(0,256,3)); (d.ellipse if r.random()<.5 else d.rectangle)((int(x),int(y),int(x+w),int(y+h)),fill=c)
    d.text((90,300),['DAY OFF','OPEN','STABILITY','Hello you','SALE'][i%5],font=font(int(r.integers(80,170))),fill='white'); add('own flat drawing with text',f'd{i}',im)
o=pd.DataFrame(out,columns=['kind','name','size','new','old','new_jpg85']); print(o.groupby('kind').agg(n=('new','size'),called_AI_new=('new',lambda x:(x>.5).sum()),over80=('new',lambda x:(x>.8).sum()),called_AI_old=('old',lambda x:(x>.5).sum()),jpg85_new=('new_jpg85',lambda x:(x>.5).sum()),median=('new','median')).round(3).to_string()); print(o[o.kind.isin(['page screenshot','photo from a library','project chart','logo/clip art'])].round(3).to_string())
