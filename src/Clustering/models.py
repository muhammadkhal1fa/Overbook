from Overbook.src.clustering.preprocessing.pipeline import run_preprocessing

from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN ,AgglomerativeClustering
from sklearn.metrics import silhouette_score , davies_bouldin_score
import numpy as np
x = run_preprocessing()

pca = PCA(n_components=0.90, random_state=42)
x_pca = pca.fit_transform(x)

rng = np.random.default_rng(42)
rows = rng.choice(len(x_pca), size=8000, replace=False)
x_sample = x_pca[rows]

base_db = DBSCAN().fit_predict(x_pca)
print("DBSCAN baseline noise %:", round(100 * (base_db == -1).mean(), 1))

base_agg = AgglomerativeClustering().fit_predict(x_sample)
print("Agglomerative baseline:", round(silhouette_score(x_sample, base_agg), 3), round(davies_bouldin_score(x_sample, base_agg), 3))

def run_clustering():
    highest = -2
    best_eps = None
    best_min_samples= None
    for eps in [1.0, 1.5, 2.0, 2.5, 3.0]:
        for min_samples in [5, 10 ,20]:
            DBmodel = DBSCAN(eps= eps, min_samples=min_samples)
            labels = DBmodel.fit_predict(x_pca)
            keep = (labels != -1) # clusters without the noise 
            
            n_clusters = len(set(labels[keep])) # no o clusters without counting the noise

            if n_clusters < 2: # bcs silhouette will cry if one and  will throw an error
                continue
            
            x_keep = x_pca[keep]
            labels_keep = labels[keep]
            score = silhouette_score(x_keep ,labels=labels_keep , sample_size=10000 ,random_state=42 ) 
            noise_pct = 100 * (~keep).mean() # this to check if the model decided to just make small cluster and mostly noise 
            
            db_score = davies_bouldin_score(x_keep, labels_keep)
            print(eps, min_samples, round(score, 3), round(db_score, 3))
            if score > highest and noise_pct < 20:
                highest = score
                best_eps = eps
                best_min_samples = min_samples
                

    best_score_agg = -2
    best_n_clusters = None
    best_linkage = None

    for n_clusters in [3, 4, 5, 6, 7, 8]:
        for linkage in ["ward", "average", "complete"]:
            model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
            labels = model.fit_predict(x_sample)

            score = silhouette_score(x_sample, labels , sample_size= 10000 ,random_state=42)
            db_score = davies_bouldin_score(x_sample, labels)
            print(n_clusters, linkage, round(score, 3), round(db_score, 3))

            
            
            if score > best_score_agg :
                best_score_agg = score
                best_n_clusters = n_clusters
                best_linkage = linkage
    print("DBSCAN best:", best_eps, best_min_samples, round(highest, 3))
    print("Agglomerative best:", best_n_clusters, best_linkage, round(best_score_agg, 3))