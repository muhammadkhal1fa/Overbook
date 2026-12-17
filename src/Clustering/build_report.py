"""Generate the CSE382 clustering report after running both comparison commands."""
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties, findfont
from PIL import ImageFont
import numpy as np
import pandas as pd
import joblib
from .run_gmm import MODEL, DATA
from .cleaning import clean_booking_inputs
from .kmeans import booking_split

mpl.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":9})
out=DATA.parents[1]/"reports"
out.mkdir(exist_ok=True)
folder=MODEL.parent
scores=pd.read_csv(folder/"compact_scores.csv")
pcs=pd.read_csv(folder/"pca_comparison.csv")
raw=pd.read_csv(DATA,dtype="string",keep_default_na=False)
book=clean_booking_inputs(raw)
split=booking_split(book)
val=book[split=="validation"]
assert len(val)==11421
W,H=595,842
navy="#142E45"
ink="#1D3747"
teal="#087B72"
gold="#C56228"
grey="#51697A"
pale="#E6F3F0"
blue="#356FA0"
white="#FFFFFF"
extended = "--with-optuna" in sys.argv
filename = "CSE382_H2_Clustering_Optuna.pdf" if extended else "CSE382_H2_Clustering.pdf"
pdf=PdfPages(out/filename,metadata={"Title":"City Hotel | Booking segmentation","Author":"Overbook | CSE382","Subject":"Task C: K-Means and Gaussian mixtures"})
def box(x,y,w,h,c):
    fig.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,transform=fig.transFigure,facecolor=c,edgecolor="none",zorder=-1))
def txt(x,y,s,z=10,c=ink,b=False,f="DejaVu Sans",align="left"):
    t=fig.text(x/W,1-y/H,str(s),fontsize=z,color=c,weight="bold" if b else "normal",family=f,va="top",ha=align)
    return t
def para(y,s,z=10,x=40,w=514,c=ink):
    font=ImageFont.truetype(findfont(FontProperties(family="DejaVu Sans")),int(z*4))
    line=""
    for word in s.split():
        if font.getlength(line+" "+word)/4>w-3:
            txt(x,y,line,z,c)
            y+=z*1.43
            line=""
        line=(line+" "+word).strip()
    txt(x,y,line,z,c)
    return y+z*1.43
def heading(y,s):
    txt(40,y,s,13,navy,True)
def page(n,section,title,sub):
    global fig,num
    fig=plt.figure(figsize=(W/72,H/72),dpi=100)
    num=n
    box(0,0,W,6,teal)
    txt(40,29,"CSE382     /     CITY HOTEL     /     TASK C",8,teal,True)
    txt(555,29,section.upper(),8,grey,True,align="right")
    txt(40,56,title,22,navy,True)
    para(94,sub,10.5,c=grey)
    box(40,792,515,0.7,"#C9D9DC")
    txt(40,803,"OVERBOOK     /     K-MEANS + GAUSSIAN MIXTURES",7.6,grey,True)
    txt(555,803,f"{n:02d}    /    {11 if extended else 10}",8,teal,True,align="right")
def end():
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for t in fig.texts:
        r=t.get_window_extent(renderer)
        if r.x1>fig.bbox.width-25 or r.y0<15:
            print("Margin",num,t.get_text())
    pdf.savefig(fig)
    fig.savefig(folder/f"review{num}.png",dpi=85)
    plt.close(fig)
def table(y,headers,rows,widths,h=24,z=9):
    assert sum(widths)==515
    for i,row in enumerate([headers]+rows):
        box(40,y,515,h,navy if i==0 else ("#EDF3F5" if i%2 else "#F7F9FA"))
        x=40
        for j,(v,w) in enumerate(zip(row,widths)):
            t=txt(x+7,y+(h-z)/2-0.6,v,z,white if i==0 else (teal if j==0 else ink),i==0 or j==0)
            if t.get_window_extent(fig.canvas.get_renderer()).width*72/fig.dpi>w-10:
                print("Cell",num,v)
            x+=w
        y+=h
def note(y,title,body,h=83):
    box(40,y,515,h,pale)
    box(40,y,3,h,teal)
    txt(53,y+11,title,10,teal,True)
    bottom=para(y+30,body,9.5,53,490)
    if bottom>y+h: print("Note",num,bottom-y)
def code(y,s):
    lines=s.splitlines()
    box(40,y,515,19+len(lines)*13,navy)
    for i,line in enumerate(lines):txt(52,y+10+i*13,line,8.6,"#E1F6F1",False,"DejaVu Sans Mono")
def axes(x,y,w,h):
    ax=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelsize=8,colors=grey,pad=5)
    ax.set_axisbelow(True)
    return ax
def bars(y,names,a,b,limit,fmt,legend,ht=116):
    ax=axes(165,y+25,345,ht)
    for i,(data,color) in enumerate([(a,teal),(b,blue)]):
        pos=np.arange(len(names))+(i-.5)*.34
        ax.barh(pos,data,.29,color=color)
        for row,v in zip(pos,data):
            ax.text(v+limit*.012,row,format(v,fmt),va="center",color=ink,fontsize=8)
    ax.set_yticks(range(len(names)),names)
    ax.set_xlim(0,limit)
    ax.invert_yaxis()
    ax.set_xticks([])
    for x,name,color in zip([165,350],legend,[teal,blue]):
        box(x,y,8,8,color)
        txt(x+13,y-1,name,8.5,grey,True)

page(1,"Executive summary","How do City Hotel bookings differ?",
     "Three patterns emerge from the H2 bookings. The strongest differences are how early people book and whether they make special requests.")
for x,v,cap in [(40,"78,672","Eligible bookings"),(216,"3","Groups per model"),(392,"86.9%","Matched assignments")]:
    box(x,148,163,75,navy)
    txt(x+12,159,v,22,white,True)
    txt(x+12,194,cap,9,"#B3E6DF",True)
heading(250,"Three booking patterns")
para(275,"The fitted Gaussian mixture model (GMM) assigned the following groups on 12,140 test bookings. Each row represents a reservation. One guest may have made several reservations.")
table(321,["Profile","Bookings","Lead days","Nights","Any request"],[
["Closer to arrival","2,699","11","2","28.2%"],["Booked early","6,289","157","3","13.6%"],["Request-heavy","3,152","54","3","96.2%"]],[161,86,90,68,110],28)
para(445,"Lead days and nights are medians. Group descriptions summarize tendencies. An individual booking can differ from the typical booking in its group.",9,c=grey)
heading(498,"Which model should the hotel use?")
para(522,"For planning, we recommend the original three-component GMM. It had slightly higher validation Silhouette than K-Means and can flag bookings that fit several groups. K-Means is a simpler alternative with a slightly better test Davies–Bouldin score. Both models show considerable overlap.")
note(609,"A higher score can answer a narrower question","A four-input K-Means model reached 0.316 Silhouette on its own inputs. The same assignments scored 0.112 across all 32 columns. It is useful for describing party size and stay length, while the full model also captures booking arrangements and service needs.",93)
para(727,"Scope   /   This report covers the K-Means and GMM contribution to Task C. It evaluates booking segments, without assigning customer identities or predicting cancellations.",9,c=grey)
end()

page(2,"Data and eligibility","From H2 records to overnight stays",
     "The City Hotel file contains 79,330 bookings and 31 source fields. Scheduled arrivals span July 2015 through August 2017. The analysis uses H2 alone.")
heading(145,"Cleaning decisions")
table(170,["Sequential rule","Removed","Remaining","Reason"],[
["Missing Children","4","79,326","Family flag unknown"],
["No recorded guests","167","79,159","No party to describe"],
["Children but no adult","223","78,936","Unclear room allocation"],
["Zero nights","264","78,672","Overnight stays only"]],[163,73,87,192],26)
para(317,"The 223 bookings with children and no adult may be valid linked rooms. Adding them in a sensitivity run changed mean K-Means validation Silhouette from 0.14703 to 0.14790. The main analysis keeps the overnight, adult-present population consistent.")
heading(393,"Data quality checks")
para(418,"Agent and Company contain 8,131 and 75,641 missing markers. Country has 24. We omitted these identifiers and location codes from clustering. Missing values in those fields therefore caused no row removals. We trimmed category labels and checked required counts and categories.")
para(491,"We retained unusually long booking windows and stays. Large values can describe genuine trips. Square-root and log transformations reduce their influence. A suspicious ADR does not invalidate a booking for this task because the model never sees ADR.")
heading(565,"Why repeated bookings were kept")
para(591,"There are 25,902 rows identical to an earlier row across the raw fields (32.7%). H2 lacks a unique booking ID. Multiple rooms booked together may share every recorded value. Removing all repeats risks undercounting common patterns.")
note(674,"Sensitivity to repetition","Training K-Means on one row per exact pattern changed mean validation Silhouette from 0.14703 to 0.14541 when evaluated on all bookings. Counting each pattern once also changes historical cancellation rates substantially (page 9).",94)
end()

page(3,"Design and leakage audit","What was known at booking time?",
     "The analysis approximates booking creation. The recorded H2 values may include later changes. The data cannot reconstruct every original reservation.")
heading(146,"Fourteen cleaned columns become 32 model inputs")
table(172,["Source or derived input","Transformation","Reason"],[
["LeadTime","Square root, standardize","Reduce the long right tail"],
["TotalNights","log(1 + nights), standardize","Preserve short-stay differences"],
["WeekendNightPct","Divide by 100","Describe timing within a stay"],
["Adults, special requests","Standardize separately","Compare party and service needs"],
["ArrivalDateMonth","Sine and cosine","Keep December near January"],
["Three binary flags","Keep values at 0 or 1","Limit the weight of rare flags"],
["Four categories","Full one-hot encoding","Avoid false numeric ordering"]],[149,158,208],24,8.6)
para(380,"TotalNights adds StaysInWeekNights and StaysInWeekendNights. Weekend share divides weekend nights by that total. HasKids combines Children and Babies. IsRepeatedGuest and a flag for positive PreviousCancellations summarize history available before this stay.",9.6)
para(446,"MarketSegment and CustomerType describe the sales source and booking arrangement. Meal and ReservedRoomType capture requested products. DistributionChannel overlaps with MarketSegment. Keeping both could give the sales source extra weight.",9.6)
heading(519,"Leakage audit")
para(544,"IsCanceled, ReservationStatus, ReservationStatusDate and ADR were excluded from fitting and selection. Only after assignment did we inspect historical cancellations and ADR. AssignedRoomType, BookingChanges and DaysInWaitingList can reflect later events. Payment timing is unclear for DepositType, so it was omitted too.",9.6)
note(646,"Residual risk","Dates, party size, reserved products and TotalOfSpecialRequests may have changed. Requests and lead time strongly affect assignments. A live hotel should validate these fields against creation-time snapshots before relying on the profiles.",98)
end()

page(4,"Experimental design","A shared split for both models",
     "We split distinct combinations of all 14 cleaned columns before fitting scalers, encoders or PCA. Bookings with identical input values stay together.")
table(144,["Role","Patterns","Bookings","Use"],[
["Training","32,059","55,111","Fit preprocessing and models"],
["Validation","6,870","11,421","Compare settings and stability"],
["Test","6,870","12,140","Report fixed model performance"]],[95,86,88,246],27)
para(268,"GroupShuffleSplit reserves 30% of patterns with seed 42 and divides the reserve equally with seed 43. Pattern sizes differ, so the booking shares are 70.05%, 14.52% and 15.43%. No full input pattern crosses sets. A guest can still occur more than once.")
code(336,'''split = booking_split(bookings, seed=42)
train = bookings[split == "train"]
valid = bookings[split == "validation"]
pipeline = selected_gmm()
pipeline.fit(train)
labels = pipeline.predict(valid)''')
heading(453,"How performance was measured")
para(480,"Silhouette compares the mean distance to a booking’s own group (a) with the lowest mean distance to another group (b). The score is (b − a) / max(a, b). Values near zero indicate overlap. Negative values flag bookings closer on average to another group.",9.7)
para(550,"Davies–Bouldin (DB) compares group spread with distances between group centers. Lower is better. Adjusted Rand index (ARI) compares two partitions while ignoring group numbers. A value of 1 means identical partitions. High stability can coexist with weak separation.",9.7)
note(641,"Evaluation boundary","We used Euclidean distances and the most likely GMM group. Earlier K-Means sensitivity work revisited test rows. The test results are shared evidence, not an independent replication. Later PCA and four-input comparisons used validation data only.",100)
end()

page(5,"Model selection","Why three groups?",
     "The search ranked candidates using validation Silhouette. We also checked DB, group sizes and agreement across random starts. No cancellation labels or prices entered tuning.")
heading(144,"K-Means   /   nearest center")
para(169,"K-Means assigns each booking to its nearest center and updates each center to the group mean. Inertia sums squared distances to centers. It usually falls with more groups, so we compared K = 2 through 12 with ten starts per fit and seeds 42, 43 and 44.",9.6)
table(236,["Selected K values","Mean Silhouette","Mean DB","Mean seed ARI"],[
["3","0.14703","2.00702","0.98499"],["4","0.14182","2.09694","0.99899"],["8","0.14335","1.99050","0.76524"],["11","0.13302","1.92018","0.78622"]],[142,134,98,141],21)
para(356,"K = 6 with 20 starts reached 0.14817, then fell to 0.13646 with fresh seeds versus 0.14694 for K = 3. Random starts and a tighter tolerance failed to produce a repeatable 0.001 gain. We kept K-Means++, Lloyd, ten starts, tolerance 0.0001 and 300 iterations maximum.",9.5)
heading(436,"GMM   /   probability of group membership")
para(461,"A Gaussian mixture fits a mean, spread and mixing weight per group. It assigns a probability to each group. The full-covariance baseline put 77.8% of validation bookings in one group. Binary inputs led to tiny estimated variances, making probabilities look very certain.",9.5)
table(528,["Search stage","Candidates","Finding"],[
["Covariance","Full, diagonal, tied, spherical","Spherical led at 0.14624"],
["Regularization","0.001, 0.01, 0.05, 0.1","0.1 led at 0.15313"],
["Components","2, 3, 4, 5, 6","Three led at 0.15313"],
["Initializations","One or three","Three improved stability"]],[121,202,192],23,8.9)
para(660,"Across 45 fits we required convergence and nonempty validation groups. Within 0.002 Silhouette, we favored seed agreement, then lower DB. With fresh seeds 101, 202 and 303, both start counts averaged 0.15305. Three starts gave ARI 0.98773 versus 0.98716.",9.6)
para(744,"Evidence   /   Notebooks 06, 09, 13 and 14 contain the search rounds and individual run times.",8.6,c=grey)
end()

page(6,"Results","What tuning changed",
     "We evaluated each fixed model on the same 12,140 test bookings. Both tuned models improved over their own baselines. The difference between the two tuned models was smaller.")
heading(143,"Baseline and selected models")
table(167,["Fit","Val. Sil.","Val. DB","Test Sil.","Test DB","Neg. %","Fit (s)"],[
["K-Means default, K = 8","0.1413","2.0392","0.13696","2.0354","7.70","0.19"],
["K-Means tuned, K = 3","0.14699","2.0066","0.14533","1.9996","7.20","0.91"],
["GMM full, K = 3","0.04620","4.0461","0.04853","3.9379","28.72","0.91"],
["GMM spherical, K = 3","0.15320","2.0024","0.15155","2.0142","1.64","1.44"]],[145,65,62,66,61,61,55],26,8.4)
para(310,"Seed 42. Neg. % is the share of test bookings with negative Silhouette. Fit times are example pipeline runs from notebooks 10 and 15 and vary by machine. The K-Means default used one start. GMM began with three components, one start and regularization of 0.000001.",9,c=grey)
heading(385,"Test Silhouette   /   higher is better")
bars(418,["K-Means","GMM"],[.13696,.04853],[.14533,.15155],.17,".3f",["Baseline","Tuned"],103)
para(573,"The GMM improvement was 0.10302. K-Means improved by 0.00837. GMM had fewer negative scores, while K-Means had a slightly lower DB. Neither result establishes sharply separated customer types.")
note(662,"Selection for the two-model contribution","Use the original GMM for a probability-based view of booking segments. Keep K-Means as a simpler reference. In the GMM test set, 1,509 bookings had maximum membership below 80%. This is an ambiguity flag, not a measured prediction error.",98)
end()

page(7,"Dimensionality reduction","What the PCA picture can show",
     "Principal component analysis (PCA) finds directions of high variance. We fit the directions on training bookings and projected the same validation rows for both models.")
saved=joblib.load(folder/"pca_display.joblib")
xy=saved["pca"].transform(saved["preprocess"].transform(val))[:,:2]
var=saved["pca"].explained_variance_ratio_
for i,(name,file) in enumerate([("K-Means","kmeans"),("GMM","gmm")]):
    x=57+i*262
    ax=axes(x,174,225,165)
    labels=joblib.load(folder/(file+".joblib")).predict(val)
    for g,color in enumerate([teal,gold,blue]):
        points=xy[labels==g]
        ax.scatter(*points.T,s=3,alpha=.35,c=color,rasterized=True,edgecolors="none")
    ax.set_facecolor("#F1F5F6")
    ax.set_xlabel(f"PC1  ({var[0]:.2%})",color=grey,fontsize=8)
    ax.set_ylabel(f"PC2  ({var[1]:.2%})",color=grey,fontsize=8)
    txt(x,150,name,11,navy,True)
    for g,color in enumerate([teal,gold,blue]):
        box(x+150+26*g,152,7,7,color)
        txt(x+159+26*g,151,g+1,8,grey)
para(393,"Each dot is a booking colored by its original model assignment. Group IDs belong to each model. The first two axes show only 38.98% of training variance. Differences on the remaining axes disappear from this view.",9.5,c=grey)
heading(464,"Does training on fewer components help?")
table(490,["Model","Inputs","Variance","Own Sil.","Full Sil.","Full DB"],
[[r.Model,str(r.Dims),f"{r[3]:.2f}%",f"{r[6]:.5f}",f"{r[4]:.5f}",f"{r[5]:.4f}"] for r in pcs.itertuples(index=False,name="Score")],
[107,65,94,84,87,78],22,8.8)
para(663,"We kept the smallest number of components reaching 90% or 95% variance. Own Silhouette uses the fitted representation. Full scores evaluate every grouping on the same original 32 columns. Compression saved dimensions but gave no clear improvement on that common scale.",9.7)
para(748,"Decision   /   Keep PCA for the two-dimensional view. Both prediction pipelines use the original inputs.",8.5,c=teal)
end()

page(8,"Alternative scenarios","When fewer inputs score higher",
     "Both four-input experiments keep the three-group settings and the original validation rows. These are exploratory comparisons. Neither experiment changed the saved models.")
para(142,"Requests uses LeadTime, TotalNights, Adults and TotalOfSpecialRequests with the original transformations. Children replaces requests with the child count, excluding babies. It uses robust scaling after square root for lead time and log(1 + nights) for stay length. Adults are standardized and Children uses log(1 + count).",9.6)
para(214,"The Children version changes both scaling and inputs. The training-median safeguard had no missing counts to fill because the same four incomplete rows remained excluded in all comparisons.",9.2,c=grey)
heading(273,"Validation Silhouette   /   same groups, different distances")
bars(307,["Requests · K-Means","Requests · GMM","Children · K-Means","Children · GMM"],scores.OwnSil[2:].tolist(),scores.CommonSil[2:].tolist(),.34,".3f",["Four-input distances","Full 32-column distances"],127)
table(486,["Inputs","Model","Own DB","Full DB","Seed ARI","Fit (s)"],
[[r.Space,r.Model,f"{r.OwnDB:.3f}",f"{r.CommonDB:.3f}",f"{r.SeedARI:.3f}",f"{r.FitSeconds:.2f}"] for r in scores.itertuples()],
[102,90,78,80,95,70],20,8.5)
para(639,"Seed ARI averages agreement across seeds 42–44. Fit time covers the estimator only at seed 42. Lower-dimensional patterns recur across the split for 9,248 validation bookings with Requests and 10,023 with Children. Full input patterns never cross the split.",9.2)
para(705,"For a party-size study, the Children K-Means fit separates one-adult stays from two-adult stays of different lengths. For broader hotel planning, its full Silhouette falls to 0.11239 versus 0.14699 originally. The smaller GMM fits also change more across starts.",9.2)
end()

page(9,"Hotel interpretation","How the two models agree",
     "Matching group numbers by maximum overlap gives 10,553 shared assignments out of 12,140. ARI is 0.629. Agreement describes similarity between the models, not accuracy.")
table(147,["Profile","Model ID","Rows","Days","Nights","Request","ADR","Canceled"],[
["Near arrival","KM 1","3,467","18","2","25.3%","92.65","30.6%"],
["Near arrival","GMM 2","2,699","11","2","28.2%","93.56","26.9%"],
["Early","KM 2","4,781","193","3","10.7%","91.70","63.4%"],
["Early","GMM 1","6,289","157","3","13.6%","95.00","59.5%"],
["Requests","KM 3","3,892","60","4","83.8%","116.62","32.0%"],
["Requests","GMM 3","3,152","54","3","96.2%","117.88","27.6%"]],[94,69,54,46,53,68,58,73],23,8.3)
para(323,"Test bookings. Days ahead, nights and recorded average daily rate (ADR) are medians. Request is the share with at least one special request. ADR includes recorded zeros. Cancellations and ADR were examined after prediction.",9,c=grey)
heading(386,"How repeated rows affect historical cancellation rates")
bars(421,["K-Means early","GMM early"],[63.44,59.50],[42.82,42.64],70,".1f",["All test rows (%)","Distinct raw rows (%)"],85)
para(556,"Counting each identical raw row once reduces the early group’s historical cancellation rate by 20.62 percentage points for K-Means and 16.86 points for GMM. It still ranks highest. This descriptive check held the assignments fixed.")
heading(644,"How a hotel could use these profiles")
para(673,"Review expected occupancy regularly for early bookings. Check short-stay availability close to arrival. For the request-heavy group, plan staff time to confirm customer needs. Online travel agencies account for 87.6% of the GMM request group. These patterns cannot establish causes or predict whether a specific guest will cancel.",9.8)
end()

page(10,"Robustness and reproduction","Which inputs drive the groups?",
     "We shuffled each input across validation bookings ten times and counted changed assignments. One-hot categories and both month coordinates moved together.")
bars(146,["Lead time","Special requests","Total nights","Adults","Market segment"],[30.24,23.42,17.22,12.60,7],[24.24,27.86,14.63,13.21,4.70],33,".2f",["K-Means changed (%)","GMM changed (%)"],135)
para(335,"The same four inputs led both rankings. Rare flags seldom change when shuffled. Shuffling may create unusual combinations, so low sensitivity alone cannot justify dropping a feature.",9.3)
heading(394,"Other K-Means checks")
para(421,"Across three seeds, square-root nights scored 0.14575 versus 0.14703 with log nights. Omitting weekend share gave 0.14699. Omitting lead time raised Silhouette to 0.15034 but worsened DB to 2.148 and changed the early profile. Halving month weight gave a small gain to 0.14880. Doubling binary weight fell to 0.14162.",9.2)
para(491,"A six-input fit used the Requests set plus HasKids and weekend share. Its test Silhouette was 0.25083 on six inputs and 0.14553 on all 32. We kept the full representation for the wider question.",9.2)
heading(548,"Reproduce from the repository root")
code(575,'''python -m pip install -r requirements.txt
python -m src.Clustering.run_kmeans train
python -m src.Clustering.run_gmm train
python -m src.Clustering.compare_pca
python -m src.Clustering.compare_compact
python -m src.Clustering.build_report''')
para(683,"For inference replace train with predict --csv data/H2.csv. Each command loads its local pipeline. The numbered notebooks 01–18 document inspection, model searches, test tables and alternatives. Only the comparison charts and tables use the new exploratory runs.",8.7,c=grey)
txt(40,744,"Source   /   António, Almeida & Nunes (2019). Hotel booking demand datasets. Data in Brief, 22, 41–49.",8.1,navy,True)
txt(40,760,"doi.org/10.1016/j.dib.2018.11.126     •     H2.csv, City Hotel     •     CSE382 project brief, sections 5–6 and 9–17",8.1,grey)
end()
if extended:
    page(11,"Validation follow-up","Did Optuna improve the models?",
         "Two seeded TPE studies maximized Silhouette on the original 11,421 validation bookings. Each budget of 30 trials included the saved settings at trial zero. No test bookings were scored.")
    para(146,"Both searches allowed 2 to 12 groups. K-Means tested random or k-means++ starts, 5 to 30 initializations and tolerance from 1e-5 to 1e-3. GMM allowed four covariance types, 1 to 10 starts, three initialization methods and regularization from 1e-6 to 1. Both continuous ranges used log scales.",9.5)
    heading(222,"Current settings versus the strongest alternative")
    rows = []
    for family, model in [("kmeans","K-Means"),("gmm","GMM")]:
        trials = pd.read_csv(out/"optuna"/f"{family}_trials.csv")
        checks = pd.read_csv(out/"optuna"/f"{family}_checks.csv")
        for trial, group in checks.groupby("trial"):
            row = trials.loc[trial]
            k = int(row["n_clusters" if family=="kmeans" else "n_components"])
            assert group.silhouette.count() == 3
            rows.append([model, str(trial), str(k), f"{row.silhouette:.5f}",
                         f"{group.silhouette.mean():.5f}", f"{group.db.mean():.4f}",
                         f"{group.seed_ari.iloc[0]:.4f}"])
    table(248,["Model","Trial","K","Seed 42","Fresh Sil.","Fresh DB","Seed ARI"],rows,
          [100,48,38,79,87,80,83],23,8.8)
    para(376,"Fresh columns average seeds 517, 829 and 1237 on the same validation rows. ARI measures agreement across these three runs. We required convergence and nonempty validation groups. This checks initialization sensitivity. It does not provide a new independent evaluation.",9.3)
    heading(441,"Changing only GMM regularization")
    probe = trials.iloc[:5]
    table(467,["reg_covar","Silhouette","DB","Largest group","Smallest group"],
          [[str(r.reg_covar),f"{r.silhouette:.5f}",f"{r.db:.4f}",f"{r.largest/11421:.1%}",
            f"{r.smallest/11421:.1%}"] for r in probe.itertuples()],[85,95,75,125,135],19,8.8)
    para(596,"At 1.0, DB improved but 82.5% of bookings fell into one group. The original value of 0.1 had the highest Silhouette among these five controlled trials.",9.5)
    para(638,"K-Means trial 1 used k-means++, 20 starts and tolerance 0.00002051. Its repeat gain of 0.00029 fell below our 0.001 rule. GMM trial 1 (0.15) was slightly more stable. It is a candidate for a future fit. The original models remain fixed. One GMM trial left two groups empty and was excluded.",9.2)
    code(704,'''python -m src.Clustering.optuna_search kmeans
python -m src.Clustering.optuna_search gmm
python -m src.Clustering.build_report --with-optuna''')
    end()
pdf.close()
