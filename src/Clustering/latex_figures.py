"""Rebuild the report plots with python -m src.Clustering.latex_figures."""
from pathlib import Path
import joblib, nbformat
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_samples, adjusted_rand_score
from sklearn import config_context
from threadpoolctl import threadpool_limits
from .cleaning import clean_booking_inputs
from .kmeans import booking_split
from .run_gmm import DATA,MODEL
root=DATA.parents[1]
dest=root/"reports"/"Clustering_Task"/"figures"
dest.mkdir(parents=True,exist_ok=True)
folder=MODEL.parent
navy="#15334B"
green="#008071"
orange="#BC552A"
blue="#3B6DA5"
colors=[green,orange,blue]
mpl.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
 "axes.spines.left":False,"axes.spines.bottom":False,"axes.labelcolor":navy,
 "axes.titlecolor":navy,"axes.titleweight":"bold","axes.titlesize":10,
 "text.color":navy,"xtick.color":navy,"ytick.color":navy,"axes.axisbelow":True,
 "xtick.major.size":0,"ytick.major.size":0,"grid.color":"#DEE7EC","pdf.fonttype":42})
def panels(n=2,h=2.45):
    fig,axs=plt.subplots(1,n,figsize=(7.15,h),layout="constrained",squeeze=False)
    for ax in axs[0]: ax.grid(axis="y",lw=.65)
    return axs[0]
def save(name):
    plt.savefig(dest/(name+".pdf"),dpi=220)
    plt.close()
raw=pd.read_csv(DATA,dtype="string",keep_default_na=False)
b=clean_booking_inputs(raw)
split=booking_split(b)
valid=b[split=="validation"]
test=b[split=="test"]
print("raw amendments",raw.BookingChanges.astype(int).gt(0).sum())
print(b[["LeadTime","TotalNights","Adults","TotalOfSpecialRequests"]].quantile([0,.5,.95,.99,1]))
print(raw.iloc[:,0].value_counts())
a,c=panels(h=2.22)
for ax,x,bins,names,title in [(a,b.LeadTime,[-1,0,7,30,90,180,365,np.inf],["0","1-7","8-30","31-90","91-180","181-365","366+"],"Days booked ahead"),(c,b.TotalNights,[0,1,2,3,4,5,7,14,np.inf],["1","2","3","4","5","6-7","8-14","15+"],"Nights booked")]:
    rates=pd.cut(x,bins).value_counts(sort=False,normalize=True)*100
    bars=ax.bar(names,rates,color=green if ax==a else blue,width=.78)
    ax.bar_label(bars,fmt="%.1f",fontsize=7,padding=2)
    ax.set(title=title,ylim=(0,max(rates)*1.18))
    ax.tick_params(axis="x",labelsize=7,rotation=24)
a.set_ylabel("Bookings (%)")
save("distributions")
s=nbformat.read(next((root/"notebooks").glob("06_*.ipynb")),4).cells[4].outputs[1].data["text/plain"]
arr=np.array([[float(i) for i in line.split()] for line in s.splitlines()[2:13]])
assert arr.shape==(11,7)
for ax,j,title in zip(panels(3,2.25),[1,3,4],["Silhouette (higher)","DB (lower)","Seed ARI (higher)"]):
    ax.plot(arr[:,0],arr[:,j],"o-",color=green,lw=1.5,ms=4)
    ax.scatter(3,arr[1,j],color=orange,s=44,zorder=3)
    ax.set(title=title,xticks=[2,3,5,7,9,11],xlabel="K")
    ax.tick_params(labelsize=8)
save("ksearch")
a,c=panels(h=2.26)
for ax,x,values,title in [(a,["Full","Diag.","Tied","Sphere"],[.06870,.09278,.10570,.14624],"Shape at regularization 0.01"),(c,["2","3","4","5","6"],[.13417,.15313,.14449,.14298,.13215],"Spherical components at 0.1")]:
    bars=ax.bar(x,values,color=[orange if v==max(values) else green for v in values],width=.72)
    ax.bar_label(bars,fmt="%.3f",fontsize=8,padding=2)
    ax.set(title=title,ylim=(0,.18))
a.set_ylabel("Mean Silhouette")
save("gmmsearch")
models=[joblib.load(folder/f"{name}.joblib") for name in ("kmeans","gmm")]
prep=joblib.load(folder/"pca_display.joblib")
xy=prep["pca"].transform(prep["preprocess"].transform(valid))[:,:2]
for ax,m,name in zip(panels(h=2.75),models,["K-Means","GMM"]):
    ax.grid(False)
    ax.set_facecolor("#F3F6F8")
    labels=m.predict(valid)
    # Mix drawing order so no group always covers another in dense areas.
    order=np.random.default_rng(42).permutation(len(labels))
    ax.scatter(*xy[order].T,c=np.asarray(colors)[labels[order]],s=3,alpha=.42,rasterized=True,linewidths=0)
    for i in range(3):
        ax.scatter([],[],c=colors[i],s=3,label=str(i+1))
    ax.legend(loc="upper right",ncol=3,markerscale=3,columnspacing=.45,handlelength=.7,frameon=False)
    ax.set(title=name,xlabel="PC1 (20.81%)",ylabel="PC2 (18.17%)",
           ylim=(xy[:,1].min()-.2,xy[:,1].max()+1.45))
    ax.set_aspect("equal",adjustable="box")
save("pca")
km,gm=[m.predict(test) for m in models]
print("ARI",adjusted_rand_score(km,gm))
X=models[0]["preprocess"].transform(test)
a,c=panels(h=2.4)
with threadpool_limits(limits=1),config_context(working_memory=96):
    for ax,l,name,col in [(a,km,"K-Means",blue),(c,gm,"GMM",green)]:
        v=silhouette_samples(X,l)
        print(name,v.mean(),(v<0).mean(),np.quantile(v,[.1,.5,.9]))
        ax.hist(v,bins=np.arange(-.5,.76,.025),weights=np.full(len(v),100/len(v)),color=col)
        ax.axvline(0,c=orange,lw=1.5)
        ax.set(title=name,xlabel="Booking Silhouette",xlim=(-.35,.6))
a.set_ylabel("Test bookings (%)")
a.set_ylim(0,max(a.get_ylim()[1],c.get_ylim()[1]))
c.set_ylim(a.get_ylim())
save("silhouette")
a,c=panels(h=2.55)
overlap=pd.crosstab(km,gm).to_numpy()[:,[1,0,2]]
a.grid(False)
a.imshow(overlap,cmap="GnBu",aspect="auto")
for (i,j),v in np.ndenumerate(overlap):
    a.text(j,i,f"{v:,}",ha="center",va="center",color="white" if v>2500 else navy,fontweight="bold")
a.set(xticks=[0,1,2],xticklabels=["GMM 2","GMM 1","GMM 3"],yticks=[0,1,2],yticklabels=["KM 1","KM 2","KM 3"],title="Shared test bookings")
p=models[1].predict_proba(test).max(axis=1)
print("low confidence",(p<.8).sum(),overlap)
v=np.histogram(p,[0,.5,.6,.7,.8,.9,1.0001])[0]
bars=c.bar(["<50","50-60","60-70","70-80","80-90","90+"],v,color=[orange]*4+[green]*2)
c.bar_label(bars,fontsize=8,padding=2)
c.tick_params(axis="x",labelsize=7)
c.set(title="Highest GMM probability",xlabel="Probability band (%)",ylim=(0,v.max()*1.16))
save("agreement")
a,c=panels(h=2.5)
for ax,name in zip((a,c),("kmeans","gmm")):
    df=pd.read_csv(root/"reports"/"optuna"/(name+"_trials.csv"))
    ax.plot(df.trial,df.silhouette.cummax().ffill(),color=orange,lw=1.6,drawstyle="steps-post")
    ax.scatter(df.trial,df.silhouette,s=18,color=green)
    ax.set(title="K-Means" if name=="kmeans" else "GMM",xlabel="Trial number",xticks=[0,5,10,15,20,25,29])
a.set_ylabel("Validation Silhouette")
save("optuna")
df=pd.read_csv(folder/"compact_scores.csv")
a,c=panels(h=2.3)
for ax,name in [(a,"K-Means"),(c,"GMM")]:
    sub=df[df.Model==name]
    for off,y,color,lab in [(-.18,sub.OwnSil,blue,"Own inputs"),(.18,sub.CommonSil,green,"All 32")]:
        bars=ax.bar(np.arange(3)+off,y,.34,color=color,label=lab)
        ax.bar_label(bars,fmt="%.3f",fontsize=7.5,padding=2)
    ax.set(xticks=range(3),xticklabels=["Original","Requests","Children"],ylim=(0,.425),title=name)
    ax.legend(ncol=2,loc="upper center",frameon=False,fontsize=8)
a.set_ylabel("Validation Silhouette")
save("compact")
# Use the exact ten-shuffle output in notebook 16.
cell=nbformat.read(next((root/"notebooks").glob("16_*.ipynb")),4).cells[5]
frames=[]
for o in cell.outputs:
    s=o.get("data",{}).get("text/plain","")
    if "LeadTime" in s:
        frames.append({line.split()[0]:float(line.split()[1]) for line in s.splitlines() if len(line.split())==5})
ax=panels(1,3.3)[0]
keys=sorted(frames[0],key=frames[0].get)
ax.grid(False)
ax.grid(axis='x')
for offset,values,color,lab in [(.18,frames[0],blue,"K-Means"),(-.18,frames[1],green,"GMM")]:
    ax.barh(np.arange(len(keys))+offset,[values[i] for i in keys],height=.34,color=color,label=lab)
ax.set(yticks=range(len(keys)),yticklabels=keys,xlabel="Validation bookings changing group (%)")
ax.tick_params(labelsize=8)
ax.legend(frameon=False,loc="lower right")
save("sensitivity")
