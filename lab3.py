import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium.plugins import MarkerCluster

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.model_selection import GridSearchCV
from sklearn.base import BaseEstimator, ClusterMixin

import warnings
warnings.filterwarnings("ignore")


df = pd.read_csv('AB_NYC_2019.csv')

print("Исходный размер:", df.shape)

cols_to_drop = ['id', 'name', 'host_id', 'host_name', 'last_review']
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

df['reviews_per_month'] = df['reviews_per_month'].fillna(0)
df = df.dropna()

df = pd.get_dummies(df, columns=['neighbourhood_group', 'neighbourhood', 'room_type'], drop_first=True)

df = df.select_dtypes(include=[np.number])

print("Размер после обработки:", df.shape)
print("Столбцы:", df.columns.tolist())


coords = df[['latitude', 'longitude']].copy()

X_all = df.copy()

X_no_geo = df.drop(columns=['latitude', 'longitude'])

scaler = StandardScaler()
X_all_scaled = scaler.fit_transform(X_all)
X_no_geo_scaled = scaler.fit_transform(X_no_geo)



def evaluate_clustering(X, labels, name=""):
    """Вычисляет 3 метрики качества кластеризации."""
    mask = labels != -1
    X_eval = X[mask] if hasattr(X, 'iloc') else X[mask]
    labels_eval = labels[mask]

    if len(set(labels_eval)) < 2:
        return {'name': name, 'silhouette': -1, 'calinski': -1, 'davies': -1}

    sil = silhouette_score(X_eval, labels_eval)
    cal = calinski_harabasz_score(X_eval, labels_eval)
    dav = davies_bouldin_score(X_eval, labels_eval)
    return {'name': name, 'silhouette': sil, 'calinski': cal, 'davies': dav}

def find_best_kmeans(X, max_k=10):
    best = {'silhouette': -1, 'calinski': -1, 'davies': -1, 'labels': None, 'k': None}
    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X)
        res = evaluate_clustering(X, labels)
        if res['silhouette'] > best['silhouette']:
            best = {**res, 'labels': labels, 'k': k}
    return best

def find_best_dbscan(X, eps_values, min_samples_values):
    best = {'silhouette': -1, 'calinski': -1, 'davies': -1, 'labels': None, 'eps': None, 'min_samples': None}
    for eps in eps_values:
        for ms in min_samples_values:
            model = DBSCAN(eps=eps, min_samples=ms)
            labels = model.fit_predict(X)
            res = evaluate_clustering(X, labels)
            if res['silhouette'] > best['silhouette']:
                best = {**res, 'labels': labels, 'eps': eps, 'min_samples': ms}
    return best

def find_best_agglomerative(X, max_k=10):
    best = {'silhouette': -1, 'calinski': -1, 'davies': -1, 'labels': None, 'k': None}
    for k in range(2, max_k + 1):
        model = AgglomerativeClustering(n_clusters=k)
        labels = model.fit_predict(X)
        res = evaluate_clustering(X, labels)
        if res['silhouette'] > best['silhouette']:
            best = {**res, 'labels': labels, 'k': k}
    return best


print("\n=== ВАРИАНТ А: Все признаки (включая координаты) ===")

best_kmeans_a = find_best_kmeans(X_all_scaled)
print(f"KMeans: k={best_kmeans_a['k']}, Silhouette={best_kmeans_a['silhouette']:.4f}")

best_dbscan_a = find_best_dbscan(X_all_scaled, eps_values=[0.5, 1.0, 1.5, 2.0], min_samples_values=[5, 10, 15])
print(f"DBSCAN: eps={best_dbscan_a['eps']}, min_samples={best_dbscan_a['min_samples']}, Silhouette={best_dbscan_a['silhouette']:.4f}")

best_agg_a = find_best_agglomerative(X_all_scaled)
print(f"Agglomerative: k={best_agg_a['k']}, Silhouette={best_agg_a['silhouette']:.4f}")


print("\n=== ВАРИАНТ Б: Без координат (только атрибуты) ===")

best_kmeans_b = find_best_kmeans(X_no_geo_scaled)
print(f"KMeans: k={best_kmeans_b['k']}, Silhouette={best_kmeans_b['silhouette']:.4f}")

best_dbscan_b = find_best_dbscan(X_no_geo_scaled, eps_values=[0.5, 1.0, 1.5, 2.0], min_samples_values=[5, 10, 15])
print(f"DBSCAN: eps={best_dbscan_b['eps']}, min_samples={best_dbscan_b['min_samples']}, Silhouette={best_dbscan_b['silhouette']:.4f}")

best_agg_b = find_best_agglomerative(X_no_geo_scaled)
print(f"Agglomerative: k={best_agg_b['k']}, Silhouette={best_agg_b['silhouette']:.4f}")


def pick_best(results_list):
    return max(results_list, key=lambda r: r['silhouette'])

best_overall_a = pick_best([best_kmeans_a, best_dbscan_a, best_agg_a])
best_overall_b = pick_best([best_kmeans_b, best_dbscan_b, best_agg_b])

print(f"\nЛучшая модель для варианта А: {best_overall_a['name']}")
print(f"Лучшая модель для варианта Б: {best_overall_b['name']}")

def plot_clusters_on_map(coords, labels, title, filename, sample_size=500):
    df_plot = coords.copy()
    df_plot['cluster'] = labels
    
    if len(df_plot) > sample_size:
        df_plot = df_plot.sample(n=sample_size, random_state=42)
    
    center_lat = df_plot['latitude'].mean()
    center_lon = df_plot['longitude'].mean()
    m = folium.Map(location=[center_lat, center_lon], zoom_start=10, tiles='OpenStreetMap')

    colors = ['red', 'blue', 'green', 'purple', 'orange', 'darkred', 'lightred', 'beige',
              'darkblue', 'darkgreen', 'cadetblue', 'darkpurple', 'white', 'pink', 'lightblue',
              'lightgreen', 'gray', 'black', 'lightgray']

    for lat, lon, label in zip(df_plot['latitude'], df_plot['longitude'], df_plot['cluster']):
        color = 'lightgray' if label == -1 else colors[label % len(colors)]
        folium.CircleMarker(
            location=[lat, lon],
            radius=0.5,             
            color=color,
            fill=True,
            fill_opacity=0.5,       
            popup=f"Cluster: {label}"
        ).add_to(m)

    m.save(filename)
    print(f"Карта сохранена: {filename} (отрисовано {len(df_plot)} точек)")

# 1. KMeans
plot_clusters_on_map(coords, best_kmeans_a['labels'], f"Вариант А (KMeans, k={best_kmeans_a['k']})", "map_variant_a_kmeans.html")
plot_clusters_on_map(coords, best_kmeans_b['labels'], f"Вариант Б (KMeans, k={best_kmeans_b['k']})", "map_variant_b_kmeans.html")

# 2. DBSCAN
plot_clusters_on_map(coords, best_dbscan_a['labels'], "Вариант А (DBSCAN)", "map_variant_a_dbscan.html")
plot_clusters_on_map(coords, best_dbscan_b['labels'], "Вариант Б (DBSCAN)", "map_variant_b_dbscan.html")

# 3. Agglomerative Clustering
plot_clusters_on_map(coords, best_agg_a['labels'], f"Вариант А (Agglomerative, k={best_agg_a['k']})", "map_variant_a_agg.html")
plot_clusters_on_map(coords, best_agg_b['labels'], f"Вариант Б (Agglomerative, k={best_agg_b['k']})", "map_variant_b_agg.html")


results_table = pd.DataFrame([
    {'Вариант': 'А (с гео)', 'Модель': 'KMeans', 'Silhouette': best_kmeans_a['silhouette'], 'Calinski': best_kmeans_a['calinski'], 'Davies': best_kmeans_a['davies']},
    {'Вариант': 'А (с гео)', 'Модель': 'DBSCAN', 'Silhouette': best_dbscan_a['silhouette'], 'Calinski': best_dbscan_a['calinski'], 'Davies': best_dbscan_a['davies']},
    {'Вариант': 'А (с гео)', 'Модель': 'Agglomerative', 'Silhouette': best_agg_a['silhouette'], 'Calinski': best_agg_a['calinski'], 'Davies': best_agg_a['davies']},
    {'Вариант': 'Б (без гео)', 'Модель': 'KMeans', 'Silhouette': best_kmeans_b['silhouette'], 'Calinski': best_kmeans_b['calinski'], 'Davies': best_kmeans_b['davies']},
    {'Вариант': 'Б (без гео)', 'Модель': 'DBSCAN', 'Silhouette': best_dbscan_b['silhouette'], 'Calinski': best_dbscan_b['calinski'], 'Davies': best_dbscan_b['davies']},
    {'Вариант': 'Б (без гео)', 'Модель': 'Agglomerative', 'Silhouette': best_agg_b['silhouette'], 'Calinski': best_agg_b['calinski'], 'Davies': best_agg_b['davies']},
])

print("\n=== ИТОГОВАЯ ТАБЛИЦА МЕТРИК ===")
print(results_table.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, metric in zip(axes, ['Silhouette', 'Calinski', 'Davies']):
    sns.barplot(data=results_table, x='Вариант', y=metric, hue='Модель', ax=ax)
    ax.set_title(metric)
    ax.legend(loc='best', fontsize='small')
plt.tight_layout()
plt.savefig('metrics_comparison.png')
plt.show()
