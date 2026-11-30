# ═══ CÉLULA 13: figuras para a Regional Environmental Change (Fig1.tif a Fig6.tif) ═══
# Formato da revista: TIFF RGB de 600 dpi, largura de 174 mm, letras sem serifa de 7 a 9 pt, sem títulos dentro da
# figura (a descrição vai na legenda), séries distinguidas por cor e por marcador.
# Lê os arquivos já gravados em v4 pelas células anteriores; não refaz nenhum cálculo de aptidão.
# Fonte: Arial, se instalada; senão Liberation Sans (mesmas métricas da Arial). No Colab: !apt-get -qq install fonts-liberation
import os, io, glob, json, zipfile, requests, numpy as np, pandas as pd, xarray as xr, geopandas as gpd
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.colors import ListedColormap, BoundaryNorm, Normalize
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from PIL import Image

DIR = "/content/drive/MyDrive/era5_brasil"; V4 = f"{DIR}/v4"
FIG = f"{V4}/figuras_revista"; os.makedirs(FIG, exist_ok=True)
MM = 1 / 25.4; LARG = 174 * MM
for f in glob.glob("/usr/share/fonts/truetype/liberation*/*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "lines.linewidth": 1.2, "figure.facecolor": "white", "savefig.facecolor": "white"})
TINTA, CINZA, FUNDO = "#0b0b0b", "#52514e", "#f0efec"
AZUIS = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SERIES = {"SSP2-4.5": "#2a78d6", "SSP3-7.0": "#eb6834", "SSP5-8.5": "#1baf7a"}
MARCA = {"SSP2-4.5": "o", "SSP3-7.0": "s", "SSP5-8.5": "^"}
EN = {"Lúpulo": "Hops", "Pistache": "Pistachio", "Avelã": "Hazelnut", "Amêndoa": "Almond"}
CULTURAS = ["Lúpulo", "Pistache", "Avelã", "Amêndoa"]
VARS = {"tmean": "Mean annual\ntemperature", "tmin": "Coldest-month\nTmin", "tmax": "Warmest-month\nTmax",
        "precip": "Annual\nprecipitation", "frio": "Chilling\nhours"}
QUENTES = ["ukesm1_0_ll", "ipsl_cm6a_lr"]
SUL = (-58.5, -38, -34, -14)

def salvar(fig, n):
    buf = io.BytesIO(); fig.savefig(buf, dpi=600, format="png"); buf.seek(0)
    Image.open(buf).convert("RGB").save(f"{FIG}/Fig{n}.tif", compression="tiff_lzw", dpi=(600, 600))
    fig.savefig(f"{FIG}/Fig{n}.png", dpi=200); plt.show(); plt.close(fig); print("salvo:", f"{FIG}/Fig{n}.tif")

def letra(ax, txt, x=-0.02, y=1.02):
    ax.text(x, y, txt, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="left", va="bottom")

def natural_earth(pasta, url):
    if not glob.glob(f"/tmp/{pasta}/*.shp"):
        r = requests.get(url, stream=True, timeout=120)
        with open(f"/tmp/{pasta}.zip", "wb") as f:
            for parte in r.iter_content(1 << 20): f.write(parte)
        with zipfile.ZipFile(f"/tmp/{pasta}.zip") as z: z.extractall(f"/tmp/{pasta}/")
    return gpd.read_file(glob.glob(f"/tmp/{pasta}/*.shp")[0])
estados = natural_earth("estados_shp", "https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_1_states_provinces.zip")
estados = estados[estados["iso_a2"] == "BR"]
paises = natural_earth("paises_shp", "https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip")

def mapa(ax, dados, lat, lon, cmap, norm, zoom=(-74.5, -34, -34.5, 6), eixos=False):
    im = ax.pcolormesh(lon, lat, np.ma.masked_invalid(dados), cmap=cmap, norm=norm, shading="nearest", rasterized=True)
    estados.boundary.plot(ax=ax, linewidth=0.3, color=CINZA)
    ax.set_xlim(*zoom[:2]); ax.set_ylim(*zoom[2:]); ax.set_aspect("equal"); ax.set_xlabel(""); ax.set_ylabel("")
    if eixos:
        ax.set_xticks(range(int(np.ceil(zoom[0] / 5) * 5), int(zoom[1]) + 1, 5))
        ax.set_yticks(range(int(np.ceil(zoom[2] / 5) * 5), int(zoom[3]) + 1, 5))
        ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°W"); ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°S")
        ax.tick_params(length=2, pad=1, labelsize=6.5)
    else:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
    return im

def discreto(cores): return ListedColormap(cores), BoundaryNorm(np.arange(-0.5, len(cores)), len(cores))
def limpa(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)

# ── Fig. 1: validação do frio simulado com as estações do INMET ────────────────
v = pd.read_csv(f"{V4}/validacao_porcoes_inmet_v4.csv")
fig, axs = plt.subplots(1, 2, figsize=(LARG, 80 * MM))
for ax, (obs, sim, rot), l in zip(axs, (("porcoes_obs", "porcoes_sim_phi", "chill portions"),
                                        ("horas_obs", "horas_sim_phi", "chilling hours")), "ab"):
    e = v[sim] - v[obs]; r = np.corrcoef(v[obs], v[sim])[0, 1]
    lim = max(v[obs].max(), v[sim].max()) * 1.05
    ax.scatter(v[obs], v[sim], s=9, facecolor=AZUIS[4], edgecolor="white", linewidth=0.3, alpha=0.85)
    ax.plot([0, lim], [0, lim], color=CINZA, lw=0.8, ls="--")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
    ax.set_xlabel(f"Observed {rot} (mean 2008-2020)"); ax.set_ylabel(f"Simulated {rot}")
    ax.text(0.04, 0.96, f"n = {len(v)}\nbias = {e.mean():+.1f}\nMAE = {e.abs().mean():.1f}\nRMSE = {np.sqrt((e ** 2).mean()):.1f}\nr = {r:.2f}",
            transform=ax.transAxes, va="top", fontsize=7)
    limpa(ax); letra(ax, l)
fig.tight_layout(w_pad=3); salvar(fig, 1)

# ── Fig. 2: índice de aptidão calibrado no mundo ────────────────────────────────
WC = dict(np.load(f"{V4}/worldclim_vars.npz")); PAR = json.load(open(f"{V4}/parametros_v4.json"))
def trap(x, a, b, c, d):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(x <= a, 0., np.where(x < b, (x - a) / (b - a), np.where(x <= c, 1., np.where(x < d, (d - x) / (d - c), 0.)))).astype(float)
cores5 = [FUNDO, AZUIS[1], AZUIS[3], AZUIS[4], AZUIS[6]]
cmap5, norm5 = ListedColormap(cores5), BoundaryNorm([-1, 0.001, 0.25, 0.5, 0.75, 1.0001], 5)
fig, axs = plt.subplots(2, 2, figsize=(LARG, 100 * MM))
for ax, c, l in zip(axs.flat, CULTURAS, "abcd"):
    s = [trap(WC[k], *PAR[c][k]) for k in VARS]; ind = np.where(np.minimum.reduce(s) > 0, sum(s) / 5, 0.); ind[np.isnan(WC["tmean"])] = np.nan
    ax.imshow(np.ma.masked_invalid(ind), extent=(-180, 180, -90, 90), cmap=cmap5, norm=norm5, interpolation="nearest", rasterized=True)
    paises.boundary.plot(ax=ax, linewidth=0.25, color=CINZA)
    ax.set_xlim(-170, 180); ax.set_ylim(-58, 75); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    for sp in ax.spines.values(): sp.set_visible(False)
    letra(ax, f"{l}  {EN[c]}", x=0.0, y=1.0)
fig.legend(handles=[Patch(facecolor=k, edgecolor=CINZA, linewidth=0.4, label=r) for k, r in zip(cores5, ["0", "0-0.25", "0.25-0.50", "0.50-0.75", "0.75-1"])],
           loc="lower center", ncol=5, frameon=False, title="Climatic suitability index", title_fontsize=8, bbox_to_anchor=(0.5, 0))
fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.12, wspace=0.03, hspace=0.14); salvar(fig, 2)

# ── Fig. 3: critério que exclui cada região (culturas x critérios) ──────────────
fl = xr.open_dataset(f"{V4}/fatores_limitantes_v4.nc"); lat, lon = fl.lat.values, fl.lon.values
cmap2, norm2 = discreto([FUNDO, AZUIS[4]])
fig, axs = plt.subplots(4, 5, figsize=(LARG, 150 * MM))
for i, c in enumerate(CULTURAS):
    for j, (k, rot) in enumerate(VARS.items()):
        mapa(axs[i, j], fl[f"{c}_zerado_{k}"].values, lat, lon, cmap2, norm2)
        if i == 0: axs[i, j].text(0.5, 1.03, rot, transform=axs[i, j].transAxes, ha="center", va="bottom", fontsize=7.5)
    axs[i, 0].text(-0.06, 0.5, EN[c], transform=axs[i, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8.5, fontweight="bold")
fig.legend(handles=[Patch(facecolor=AZUIS[4], label="Excluded by this criterion"), Patch(facecolor=FUNDO, edgecolor=CINZA, linewidth=0.4, label="Within the envelope")],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0))
fig.subplots_adjust(left=0.04, right=0.995, top=0.94, bottom=0.05, wspace=0.02, hspace=0.03); salvar(fig, 3)

# ── Fig. 4: área termicamente apta por cenário, com a dispersão entre modelos ──
em = pd.read_csv(f"{V4}/ensemble_modelos_v4.csv"); rs = pd.read_csv(f"{V4}/ensemble_resumo_v4.csv")
fig, axs = plt.subplots(1, 2, figsize=(LARG, 70 * MM))
for ax, c, l in zip(axs, ["Pistache", "Amêndoa"], "ab"):
    atual = float(rs[rs.cultura == c].termica_atual.iloc[0])
    for d, (cen, cor) in zip((-0.09, 0, 0.09), SERIES.items()):
        sub = em[(em.cultura == c) & (em.cenario == cen)]
        med = [atual] + [sub[sub.periodo == p].termica_MapBiomas_Mha.median() for p in ("2041-2060", "2071-2090")]
        ax.plot([0, 1 + d, 2 + d], med, color=cor, lw=1.2, marker=MARCA[cen], ms=4.5, zorder=3, label=cen)
        for x, p in ((1 + d, "2041-2060"), (2 + d, "2071-2090")):
            q = sub[sub.periodo == p].termica_MapBiomas_Mha
            ax.plot([x, x], [q.min(), q.max()], color=cor, lw=0.8, alpha=0.6, zorder=2)
            ax.scatter([x] * len(q), q, s=6, marker=MARCA[cen], facecolor="none", edgecolor=cor, linewidth=0.5, zorder=2)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["1991-2020", "2041-2060", "2071-2090"]); ax.set_xlim(-0.3, 2.3); ax.set_ylim(0, None)
    ax.grid(axis="y", color=FUNDO, lw=0.6); ax.set_axisbelow(True); limpa(ax); letra(ax, f"{l}  {EN[c]}")
for ax in axs: ax.set_ylabel("Farmland thermally within the envelope (Mha)")
h = [Line2D([], [], color=k, marker=MARCA[s], ms=4.5, lw=1.2, label=s) for s, k in SERIES.items()]
h += [Line2D([], [], color=CINZA, marker="o", ms=3, ls="", mfc="none", label="Individual model")]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0))
fig.tight_layout(rect=(0, 0.08, 1, 1)); salvar(fig, 4)

# ── Fig. 5: frio seguro atual e área agrícola que atende cada exigência ─────────
pf = xr.open_dataset(f"{V4}/porcoes_frio_v4.nc", engine="h5netcdf").load()
cur = pd.read_csv(f"{V4}/frio_curva_exigencia_v4.csv")
eq = f"{V4}/avela_horas_porcoes_v4.csv"
cp_eq = float(pd.read_csv(eq).porcoes_equivalentes.iloc[0]) if os.path.exists(eq) else 33.7
fig = plt.figure(figsize=(LARG, 82 * MM)); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=0.28)
ax = fig.add_subplot(gs[0]); m = pf["porcoes_seguras_atual"].values
im = mapa(ax, np.where(m > 0, m, np.nan), pf.lat, pf.lon, "Blues", Normalize(0, 40), zoom=SUL, eixos=True)
cb = fig.colorbar(im, ax=ax, shrink=0.8, extend="max", pad=0.02); cb.set_label("Safe winter chill (chill portions)"); cb.ax.tick_params(labelsize=6.5)
letra(ax, "a")
ax = fig.add_subplot(gs[1]); c = cur[(cur.metrica == "porcoes") & (cur.exigencia >= 1)]
a0 = c[c.cenario == "atual"]; ax.plot(a0.exigencia, a0.area_MapBiomas_Mha, color=TINTA, lw=2, label="1991-2020")
for cen, cor in SERIES.items():
    for per, ls in (("2041-2060", "--"), ("2071-2090", "-")):
        g = c[(c.cenario == cen) & (c.periodo == per)].groupby("exigencia").area_MapBiomas_Mha.median()
        ax.plot(g.index, g.values, color=cor, lw=1, ls=ls, marker=MARCA[cen], ms=3, markevery=6, label=f"{cen}, {per}")
ax.set_xlim(0, 60); ax.set_ylim(0, a0.area_MapBiomas_Mha.max() * 1.45)
ax.set_xlabel("Chilling requirement (chill portions)"); ax.set_ylabel("Farmland meeting the requirement (Mha)")
for x, txt, lado in ((3.4, "almond (local)", -1), (6.7, "almond (foreign)", 1),
                     (32.1, "pistachio", -1), (cp_eq, "hazelnut (365 h)", 1)):
    ax.axvline(x, color="#888888", lw=0.6, ls=":")
    ax.text(x + 0.5 * lado, ax.get_ylim()[1] * 0.98, txt, rotation=90, va="top", ha="left" if lado > 0 else "right",
            fontsize=6.5, color=CINZA)
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.6), fontsize=6.5); limpa(ax); letra(ax, "b")
fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.14); salvar(fig, 5)

# ── Fig. 6: nível 3 (teto de chuva documentado), mapa atual e área por modelo ──
a = pf["apta_frio+chuva_atual|Avelã"].values == 1; b = pf["apta_frio+chuva_atual|Amêndoa"].values == 1
cat = np.where(a & b, 3, np.where(a, 1, np.where(b, 2, np.nan)))
cores3 = ["#ffffff", SERIES["SSP2-4.5"], SERIES["SSP3-7.0"], SERIES["SSP5-8.5"]]
t = pd.read_csv(f"{V4}/cenario_cultivares_v4.csv"); t = t[(t.nivel == "frio+chuva") & t.cultura.isin(["Avelã", "Amêndoa"])]
fig = plt.figure(figsize=(LARG, 80 * MM)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.1, 1.1], wspace=0.35)
ax = fig.add_subplot(gs[0]); mapa(ax, cat, pf.lat, pf.lon, *discreto(cores3), zoom=SUL, eixos=True); letra(ax, "a")
ax.legend(handles=[Patch(facecolor=cores3[1], label="Hazelnut"), Patch(facecolor=cores3[2], label="Almond"), Patch(facecolor=cores3[3], label="Both")],
          loc="lower right", frameon=False, fontsize=6.5)
X = [("atual", "1991-2020")] + [(s, p) for s in SERIES for p in ("2041-2060", "2071-2090")]
for k, (c, l) in enumerate((("Avelã", "b"), ("Amêndoa", "c"))):
    ax = fig.add_subplot(gs[k + 1]); sub = t[t.cultura == c]
    for i, (s, p) in enumerate(X):
        q = sub[(sub.cenario == s) & (sub.periodo == p)]
        cor = TINTA if s == "atual" else SERIES[s]; mk = "D" if s == "atual" else MARCA[s]
        quente = q.modelo.isin(QUENTES)
        ax.scatter(np.full(int((~quente).sum()), i), q.apta_MapBiomas_Mha[~quente], s=10, marker=mk, color=cor, zorder=3, linewidth=0)
        ax.scatter(np.full(int(quente.sum()), i), q.apta_MapBiomas_Mha[quente], s=10, marker=mk, facecolor="none", edgecolor=cor, linewidth=0.6, zorder=3)
        ax.hlines(q.apta_MapBiomas_Mha.median(), i - 0.3, i + 0.3, color=cor, lw=1.2)
    ax.set_xticks(range(len(X))); ax.set_xticklabels(["1991-\n2020"] + ["2041-\n2060", "2071-\n2090"] * 3, fontsize=6)
    for j, s in enumerate(SERIES): ax.text(1.5 + 2 * j, -0.2, s, transform=ax.get_xaxis_transform(), ha="center", fontsize=6.5, color=SERIES[s])
    ax.set_ylim(0, max(1.0, t.apta_MapBiomas_Mha.max() * 1.1)); ax.set_ylabel("Suitable farmland, level 3 (Mha)" if k == 0 else "")
    limpa(ax); letra(ax, f"{l}  {EN[c]}")
fig.legend(handles=[Line2D([], [], color=CINZA, marker="o", ls="", ms=3.5, label="Model"),
                    Line2D([], [], color=CINZA, marker="o", ls="", ms=3.5, mfc="none", label="Model with ECS above the AR6 very likely range"),
                    Line2D([], [], color=CINZA, lw=1.2, label="Ensemble median")], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 0))
fig.subplots_adjust(left=0.06, right=0.99, top=0.92, bottom=0.24); salvar(fig, 6)
print("Célula 13 concluída. Figuras em", FIG)
