"""
Sosyal Medyada Yalan Haberlerin Sosyal Ağ Analizi
=================================================
Bu dosya teslim paketindeki analiz mantığını açıklar.
Her çıktı için hangi verinin kullanıldığı ve hangi tablonun/görselin üretildiği yorum satırlarında belirtilmiştir.
"""

from pathlib import Path
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

DATA_DIR = Path("05_VERI_SETI")
FIG_DIR = Path("06_CIKTILAR/Gorseller")
TAB_DIR = Path("06_CIKTILAR/Tablolar")
GEPHI_DIR = Path("07_GEPHI_DOSYALARI")

# 1) Veri okuma
# UserUser dosyaları sosyal ağdaki kenar listesidir: source -> target.
def oku_platform(platform):
    edges = pd.read_csv(DATA_DIR / f"{platform}UserUser.txt", sep="\t", header=None, names=["source", "target"])
    edges["source"] = platform + "_U" + edges["source"].astype(str)
    edges["target"] = platform + "_U" + edges["target"].astype(str)
    edges["platform"] = platform
    return edges

buzz_edges = oku_platform("BuzzFeed")
politifact_edges = oku_platform("PolitiFact")
edges = pd.concat([buzz_edges, politifact_edges], ignore_index=True)

# 2) Ağ kurma: G=(V,E)
# V: kullanıcılar, E: kullanıcılar arası bağlantılar.
G = nx.from_pandas_edgelist(edges, "source", "target", edge_attr=["platform"], create_using=nx.DiGraph())
G_undirected = G.to_undirected()

# 3) Görselleştirme ve ağır hesaplamalar için Top 300 alt ağ
# Büyük ağda görseller okunaksız olacağı için en yüksek dereceye sahip 300 kullanıcı seçilir.
degree_dict = dict(G_undirected.degree())
top_nodes = [n for n, d in sorted(degree_dict.items(), key=lambda x: x[1], reverse=True)[:300]]
S = G.subgraph(top_nodes).copy()
S_undirected = S.to_undirected()

# 4) Temel metrikler
# Bu sonuçlar rapordaki "Temel Ağ Ölçütleri" bölümünde yorumlanır.
metrics = {
    "dugum_sayisi": S.number_of_nodes(),
    "kenar_sayisi": S.number_of_edges(),
    "yogunluk": nx.density(S),
    "ortalama_derece": sum(dict(S_undirected.degree()).values()) / S.number_of_nodes(),
    "bilesen_sayisi": nx.number_connected_components(S_undirected),
    "ortalama_kumeleme": nx.average_clustering(S_undirected)
}
pd.DataFrame([metrics]).to_csv(TAB_DIR / "temel_ag_metrikleri_alt_ag.csv", index=False)

# 5) Merkezilik analizleri
# Degree: popüler/hub kullanıcılar
# Betweenness: köprü kullanıcılar
# Closeness: hızlı erişen kullanıcılar
# Eigenvector: önemli düğümlere bağlı kullanıcılar
# PageRank: yönlü ağda otorite/etki potansiyeli
centrality = pd.DataFrame({"node": list(S.nodes())})
centrality["degree_centrality"] = centrality["node"].map(nx.degree_centrality(S_undirected))
centrality["betweenness_centrality"] = centrality["node"].map(nx.betweenness_centrality(S_undirected, k=min(80, S_undirected.number_of_nodes()), normalized=True, seed=42))
centrality["closeness_centrality"] = centrality["node"].map(nx.closeness_centrality(S_undirected))
centrality["eigenvector_centrality"] = centrality["node"].map(nx.eigenvector_centrality(S_undirected, max_iter=1000, tol=1e-5))
centrality["pagerank"] = centrality["node"].map(nx.pagerank(S, alpha=0.85))
centrality.to_csv(TAB_DIR / "merkezilik_sonuclari_top300.csv", index=False)

# 6) Topluluk analizi
# Louvain algoritması ağdaki doğal grupları bulur.
communities = nx.algorithms.community.louvain_communities(S_undirected, seed=42)
community_map = {node: i + 1 for i, community in enumerate(communities) for node in community}
pd.DataFrame({"node": list(community_map.keys()), "topluluk": list(community_map.values())}).to_csv(TAB_DIR / "topluluk_dugumleri.csv", index=False)

# 7) Görsel üretimi örneği
# Bu kod 01_Genel_Ag_Grafigi_Top300_Kullanici.png görselini oluşturur.
pos = nx.spring_layout(S_undirected, seed=42)
plt.figure(figsize=(12, 10))
nx.draw_networkx_edges(S_undirected, pos, alpha=0.08, width=0.4)
nx.draw_networkx_nodes(S_undirected, pos, node_size=35, alpha=0.85)
plt.title("Genel Sosyal Ağ Grafiği - Top 300 Kullanıcı")
plt.axis("off")
plt.savefig(FIG_DIR / "01_Genel_Ag_Grafigi_Top300_Kullanici.png", dpi=220, bbox_inches="tight")
plt.close()

# 8) Gephi çıktısı
# Bu dosya Gephi programında açılarak etkileşimli ağ görselleştirmesi yapılabilir.
nx.write_gexf(S, GEPHI_DIR / "top300_alt_ag.gexf")
