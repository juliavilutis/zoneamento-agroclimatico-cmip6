# ═══ CÉLULA 11: cenário de cultivares de baixa exigência de frio (clima atual e ensemble CMIP6) ═══
# Substitui o critério de frio do envelope (horas de frio do nicho realizado) pela exigência fisiológica
# mais baixa documentada para cada cultura, comparada ao frio seguro (10º percentil de 30 anos simulados):
#   pistache: 32,1 porções de frio (Benmoussa et al., 2017b; menor exigência entre 7 cultivares, Sfax, Tunísia)
#   amêndoa:   3,4 porções de frio (Benmoussa et al., 2017a; menor exigência entre 12 cultivares locais, Sfax)
#   avelã:     365 horas de frio  (Mehlenbacher, 1991; menor exigência de gemas vegetativas entre 44 genótipos)
#   lúpulo:    sem exigência de frio (produção comercial no Brasil com luz suplementar e dupla safra)
# Os limites superiores da temperatura média anual e da Tmin do mês mais frio são retirados: no envelope eles
# representam sobretudo invernos quentes, isto é, falta de frio, que agora é avaliada diretamente.
# Continuam os do envelope: os limites inferiores de temperatura média e Tmin (tolerância ao frio),
# a Tmax do mês mais quente (calor) e a chuva anual.
# Níveis (no artigo: nível 2 = "frio"; nível 3 = "frio+chuva"):
#   "frio":       só as mudanças acima; a chuva continua com os limites do envelope.
#   "frio+chuva": além disso, o teto de chuva passa a ser o da região produtora mais úmida documentada na
#                 validação independente (célula 2): avelã 1800 mm (Zugdidi, Geórgia) e amêndoa 1250 mm
#                 (Mirandela, Portugal). Corte no teto documentado.
#   "frio+chuva_rampa": sensibilidade; mantém a rampa original do envelope acima do teto.
#                 Pistache e lúpulo ficam iguais (sem região produtora úmida fora do Brasil na validação).
# Precisa das células 9 e 10 já rodadas (arquivos em v4). Demora de 20 a 40 minutos.
import os, glob, json, zipfile, requests, numpy as np, pandas as pd, xarray as xr, geopandas as gpd, numba as nb
import matplotlib.pyplot as plt, warnings
warnings.filterwarnings("ignore", message="All-NaN slice")     # pixels de oceano, sem efeito no resultado
from rasterio import features
from rasterio.transform import from_origin

DIR = os.environ.get("DIR_ERA5", "/content/drive/MyDrive/era5_brasil")
V4  = f"{DIR}/v4"; ENS = f"{DIR}/cmip6/ensemble"; os.makedirs(f"{V4}/figuras", exist_ok=True)
IDIOMA = "en"
LIMIAR = 0.5
SIGMA = json.load(open(f"{V4}/frio_sigma_v4.json"))["sigma"]
PHI   = json.load(open(f"{V4}/inmet_autocorrelacao_v4.json"))["phi"]
ANOS_SIM, SEMENTE, TMIN_CORTE = 30, 2026, 16.0      # pixels com Tmin mínima mensal >= 16 °C não acumulam frio
PAR = json.load(open(f"{V4}/parametros_v4.json"))
for c in PAR:                                        # sem limite superior de temperatura média e Tmin no cenário
    for v in ("tmean", "tmin"): PAR[c][v] = PAR[c][v][:2] + [1e9, 2e9]
CHUVA_DOC = {"Avelã": 1800.0, "Amêndoa": 1250.0}       # região produtora mais úmida documentada (validação independente)
NIVEIS = {"frio": PAR, "frio+chuva": json.loads(json.dumps(PAR)), "frio+chuva_rampa": json.loads(json.dumps(PAR))}
for c, teto in CHUVA_DOC.items():
    a, b, cc, d = PAR[c]["precip"]
    NIVEIS["frio+chuva"][c]["precip"] = [a, b, teto, teto]                   # corte no máximo documentado
    NIVEIS["frio+chuva_rampa"][c]["precip"] = [a, b, teto, teto + (d - cc)]  # sensibilidade: rampa original acima do teto
EXIG = {"Lúpulo":   (None, 0.0),
        "Pistache": ("porcoes", 32.1),
        "Avelã":    ("horas", 365.0),
        "Amêndoa":  ("porcoes", 3.4)}
MODELOS  = ["miroc6", "gfdl_esm4", "ipsl_cm6a_lr", "mpi_esm1_2_lr", "mri_esm2_0", "ukesm1_0_ll"]
CENARIOS = {"ssp2_4_5": "SSP2-4.5", "ssp3_7_0": "SSP3-7.0", "ssp5_8_5": "SSP5-8.5"}
PERIODOS = {"2041-2060": (2041, 2060), "2071-2090": (2071, 2090)}

# ── Simulador (o mesmo da célula 10) ────────────────────────────────────────────
E0, E1, A0, A1, SLP, TF = 4153.5, 12888.8, 139500.0, 2.567e18, 1.6, 277.0
TGRADE = np.arange(-40.0, 60.0, 0.01); TK = TGRADE + 273.0
_sr = np.exp(SLP * TF * (TK - TF) / TK)
XI, XS, EAK1 = _sr / (1 + _sr), A0 / A1 * np.exp((E1 - E0) / TK), np.exp(-A1 * np.exp(-E1 / TK))
H = np.cos(2 * np.pi * (np.arange(24) + 0.5) / 24)
DIAS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])

def anomalias(anos, phi, semente=SEMENTE):
    rng = np.random.default_rng(semente); e = rng.standard_normal(anos * 365 + 365)
    a = np.zeros(e.size); a[0] = e[0]
    for i in range(1, e.size): a[i] = phi * a[i - 1] + np.sqrt(1 - phi ** 2) * e[i]
    return a[365:].reshape(anos, 365)
ANOM = anomalias(ANOS_SIM, PHI)

@nb.njit(parallel=True, cache=True)
def simular(tmin, tmax, anom, sigma, H, DIAS, XI, XS, EAK1):
    n = tmin.shape[1]; ny = anom.shape[0]
    CP = np.zeros((ny, n)); CH = np.zeros((ny, n))
    for i in nb.prange(n):
        x = 0.0; xi_ant = 0.0
        for y in range(ny):
            cp = 0.0; ch = 0.0; d = 0
            for m in range(12):
                med = 0.5 * (tmin[m, i] + tmax[m, i]); amp = 0.5 * (tmax[m, i] - tmin[m, i])
                for _ in range(DIAS[m]):
                    a = anom[y, d] * sigma; d += 1
                    for h in range(24):
                        t = med + amp * H[h] + a
                        if t > 0.0 and t <= 7.2: ch += 1.0
                        k = int((t + 40.0) * 100.0)
                        if k < 0: k = 0
                        if k > XI.size - 1: k = XI.size - 1
                        xi = XI[k]
                        S = x if x < 1.0 else x - x * xi_ant
                        x = XS[k] - (XS[k] - S) * EAK1[k]
                        if x >= 1.0: cp += x * xi
                        xi_ant = xi
            CP[y, i] = cp; CH[y, i] = ch
    return CP, CH

# ── Clima atual, máscara do Brasil, área e uso do solo (igual às células 3 e 5) ─
ds = xr.open_dataset(f"{DIR}/climatologia_completa_brasil.nc", engine="h5netcdf", decode_timedelta=False)
lat, lon = ds.lat.values, ds.lon.values
tmean_m, tmin_m, tmax_m = ds.tmean.values, ds.tmin.values, ds.tmax.values
precip_anual = ds.precip.sum("month").values
if not glob.glob("/tmp/estados_shp/*.shp"):
    r = requests.get("https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_1_states_provinces.zip", stream=True, timeout=120)
    with open("/tmp/estados.zip", "wb") as f:
        for parte in r.iter_content(1 << 20): f.write(parte)
    with zipfile.ZipFile("/tmp/estados.zip") as z: z.extractall("/tmp/estados_shp/")
estados = gpd.read_file(glob.glob("/tmp/estados_shp/*.shp")[0]); estados = estados[estados["iso_a2"] == "BR"]
br = features.rasterize([(g, 1) for g in estados.geometry], out_shape=(lat.size, lon.size),
                        transform=from_origin(lon[0] - 0.05, lat[0] + 0.05, 0.1, 0.1)).astype(bool)
br &= ~np.isnan(tmean_m[0]) & ~np.isnan(tmin_m[0])
area_ha = np.repeat(((111.32 * 0.1) ** 2 * np.cos(np.deg2rad(lat)) * 100)[:, None], lon.size, axis=1)
agri = xr.open_dataset(f"{DIR}/mapbiomas_mask_era5.nc", engine="h5netcdf")["mascara"].values == 1
mha = lambda cond, uso=True: area_ha[br & cond & (agri if uso else True)].sum() / 1e6

def frio_seguro(tn, tx):
    """Frio seguro (10º percentil de 30 anos) e frio médio, em porções e horas, na grade do Brasil."""
    alvo = br & (np.nanmin(tn, axis=0) < TMIN_CORTE)
    CP, CH = simular(np.ascontiguousarray(tn[:, alvo], dtype=np.float64), np.ascontiguousarray(tx[:, alvo], dtype=np.float64),
                     ANOM, SIGMA, H, DIAS, XI, XS, EAK1)
    saida = {k: np.zeros(br.shape) for k in ("cp_seguro", "ch_seguro", "cp_medio", "ch_medio")}
    saida["cp_seguro"][alvo] = np.percentile(CP, 10, axis=0); saida["ch_seguro"][alvo] = np.percentile(CH, 10, axis=0)
    saida["cp_medio"][alvo] = CP.mean(0); saida["ch_medio"][alvo] = CH.mean(0)
    return saida

def trap(v, a, b, c, d):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(v <= a, 0., np.where(v < b, (v - a) / (b - a),
               np.where(v <= c, 1., np.where(v < d, (d - v) / (d - c), 0.)))).astype(float)

CRIT = ["tmean", "tmin", "tmax", "precip", "frio"]
def avaliar(cultura, tm, tn, tx, pr, frio, nivel="frio"):
    par = NIVEIS[nivel][cultura]; tipo, req = EXIG[cultura]
    X = {"tmean": tm.mean(0), "tmin": tn.min(0), "tmax": tx.max(0), "precip": pr}
    s = {k: trap(X[k], *par[k]) for k in CRIT[:4]}
    if tipo is None: s["frio"] = np.ones(br.shape)
    else: s["frio"] = (frio["cp_seguro" if tipo == "porcoes" else "ch_seguro"] >= req).astype(float)
    media = sum(s.values()) / 5
    apta = (np.minimum.reduce(list(s.values())) > 0) & (media > LIMIAR)
    term = np.minimum.reduce([s[k] for k in ("tmean", "tmin", "tmax", "frio")]) > 0
    return apta, term, s

def linha(cultura, rotulo, tm, tn, tx, pr, frio, nivel):
    apta, term, s = avaliar(cultura, tm, tn, tx, pr, frio, nivel)
    base = br & agri; ab = area_ha[base].sum()
    r = {"nivel": nivel, "cultura": cultura, **rotulo, "apta_bruta_Mha": mha(apta, uso=False), "apta_MapBiomas_Mha": mha(apta),
         "termica_MapBiomas_Mha": mha(term), "frio_atendido_MapBiomas_Mha": mha(s["frio"] > 0)}
    for k in CRIT: r[f"excluido_{k}_%agricola"] = area_ha[base & (s[k] == 0)].sum() / ab * 100
    so_chuva = (s["precip"] == 0) & np.all([s[k] > 0 for k in ("tmean", "tmin", "tmax", "frio")], axis=0)
    r["so_chuva_impede_MapBiomas_Mha"] = mha(so_chuva)
    return r

CURVA_CP, CURVA_CH = np.arange(0, 61, 1.0), np.arange(0, 1501, 25.0)
def curva(frio, rotulo):
    out = [{**rotulo, "metrica": "porcoes", "exigencia": v, "area_MapBiomas_Mha": mha(frio["cp_seguro"] >= v)} for v in CURVA_CP]
    out += [{**rotulo, "metrica": "horas", "exigencia": v, "area_MapBiomas_Mha": mha(frio["ch_seguro"] >= v)} for v in CURVA_CH]
    return out

# ── Clima atual ─────────────────────────────────────────────────────────────────
FRIO_ATUAL = frio_seguro(tmin_m, tmax_m)
atual = {"cenario": "atual", "periodo": "1991-2020", "modelo": "referência"}
linhas = [linha(c, atual, tmean_m, tmin_m, tmax_m, precip_anual, FRIO_ATUAL, nv) for nv in NIVEIS for c in PAR]
curvas = curva(FRIO_ATUAL, atual)
APTA_N2 = {c: avaliar(c, tmean_m, tmin_m, tmax_m, precip_anual, FRIO_ATUAL, "frio+chuva")[0] for c in PAR}
print("Clima atual:")
print(pd.DataFrame(linhas)[["nivel", "cultura", "apta_MapBiomas_Mha", "termica_MapBiomas_Mha", "frio_atendido_MapBiomas_Mha",
                            "so_chuva_impede_MapBiomas_Mha"]].round(2).to_string(index=False))

# ── Ensemble CMIP6 (método delta, igual à célula 5) ─────────────────────────────
def clim(modelo, var, exp, anos):
    d = xr.open_dataset(f"{ENS}/{modelo}/{var}_{exp}.nc")[var]
    d = d.rename({k: v for k, v in {"latitude": "lat", "longitude": "lon"}.items() if k in d.dims})
    if float(d.lon.max()) > 180: d = d.assign_coords(lon=((d.lon + 180) % 360) - 180).sortby("lon")
    d = d.sortby("lat"); ano = d.time.dt.year
    d = d.sel(time=(ano >= anos[0]) & (ano <= anos[1])).groupby("time.month").mean("time")
    return d.interp(lat=lat, lon=lon, method="linear", kwargs={"fill_value": "extrapolate"}).values

cp_fut = {}
for modelo in MODELOS:
    hist = {v: clim(modelo, v, "historical", (1991, 2014)) for v in ("tas", "tasmin", "tasmax", "pr")}
    for exp, nome_exp in CENARIOS.items():
        for nome_per, anos in PERIODOS.items():
            d = {v: clim(modelo, v, exp, anos) - hist[v] for v in ("tas", "tasmin", "tasmax")}
            razao = np.clip(clim(modelo, "pr", exp, anos).sum(0) / np.maximum(hist["pr"].sum(0), 1e-12), 0.3, 1.5)
            tm, tn, tx, pr = tmean_m + d["tas"], tmin_m + d["tasmin"], tmax_m + d["tasmax"], precip_anual * razao
            frio = frio_seguro(tn, tx)
            rot = {"cenario": nome_exp, "periodo": nome_per, "modelo": modelo}
            linhas += [linha(c, rot, tm, tn, tx, pr, frio, nv) for nv in NIVEIS for c in PAR]
            curvas += curva(frio, rot)
            k = f"{nome_exp}|{nome_per}"; cp_fut[k] = cp_fut.get(k, 0) + frio["cp_seguro"] / len(MODELOS)
    print("processado:", modelo)

tab = pd.DataFrame(linhas).round(3); tab.to_csv(f"{V4}/cenario_cultivares_v4.csv", index=False)
cur = pd.DataFrame(curvas).round(3); cur.to_csv(f"{V4}/frio_curva_exigencia_v4.csv", index=False)
fut = tab[tab.cenario != "atual"]
res = fut.groupby(["nivel", "cultura", "cenario", "periodo"], sort=False).agg(
    apta_MapBiomas_max=("apta_MapBiomas_Mha", "max"), termica_media=("termica_MapBiomas_Mha", "mean"),
    termica_min=("termica_MapBiomas_Mha", "min"), termica_max=("termica_MapBiomas_Mha", "max"),
    frio_atendido_media=("frio_atendido_MapBiomas_Mha", "mean"), so_chuva_media=("so_chuva_impede_MapBiomas_Mha", "mean")).reset_index()
at = tab[tab.cenario == "atual"].set_index(["nivel", "cultura"])
chave = list(zip(res.nivel, res.cultura))
res.insert(4, "termica_atual", [at.termica_MapBiomas_Mha[k] for k in chave])
res.insert(5, "apta_atual", [at.apta_MapBiomas_Mha[k] for k in chave])
res.insert(6, "apta_atual_bruta", [at.apta_bruta_Mha[k] for k in chave])
res["apta_media"] = fut.groupby(["nivel", "cultura", "cenario", "periodo"], sort=False).apta_MapBiomas_Mha.mean().values
res["apta_min"] = fut.groupby(["nivel", "cultura", "cenario", "periodo"], sort=False).apta_MapBiomas_Mha.min().values
res = res.round(2); res.to_csv(f"{V4}/cenario_cultivares_resumo_v4.csv", index=False)

mapas = {"porcoes_seguras_atual": FRIO_ATUAL["cp_seguro"], "porcoes_medias_atual": FRIO_ATUAL["cp_medio"],
         "horas_seguras_atual": FRIO_ATUAL["ch_seguro"]}
mapas.update({f"porcoes_seguras|{k}": v for k, v in cp_fut.items()})
mapas.update({f"apta_frio+chuva_atual|{c}": (v & agri).astype(float) for c, v in APTA_N2.items()})
xr.Dataset({k: (("lat", "lon"), np.where(br, v, np.nan)) for k, v in mapas.items()},
           coords={"lat": lat, "lon": lon}).to_netcdf(f"{V4}/porcoes_frio_v4.nc", mode="w", engine="h5netcdf")

# ── Figura: frio seguro atual e área que atende cada exigência ─────────────────
T = {"en": ("(a) Safe winter chill, 1991-2020 (chill portions)", "(b) Farmland meeting a chilling requirement",
            "Chilling requirement (chill portions, safe winter chill)", "Farmland (Mha, MapBiomas)",
            "Current", "almond, lowest local cultivar", "almond, lowest foreign cultivar", "pistachio, lowest cultivar"),
     "pt": ("(a) Frio seguro, 1991-2020 (porções de frio)", "(b) Área agrícola que atende cada exigência de frio",
            "Exigência de frio (porções de frio, frio seguro)", "Área agrícola (Mha, MapBiomas)",
            "Atual", "amêndoa, cultivar local de menor exigência", "amêndoa, cultivar estrangeira de menor exigência",
            "pistache, cultivar de menor exigência")}[IDIOMA]
fig, axs = plt.subplots(1, 2, figsize=(12, 5.4), dpi=300, gridspec_kw={"width_ratios": [1, 1.15]})
m = np.where(br, FRIO_ATUAL["cp_seguro"], np.nan)
im = axs[0].pcolormesh(lon, lat, np.ma.masked_invalid(np.where(m > 0, m, np.nan)), cmap="Blues", shading="auto", vmin=0, vmax=40)
axs[0].contour(lon, lat, np.where(br, 1, 0), levels=[0.5], colors="#777777", linewidths=0.4)
estados.boundary.plot(ax=axs[0], color="#999999", lw=0.3)
axs[0].set_xlim(-58.5, -38); axs[0].set_ylim(-34, -14); axs[0].set_aspect("equal")
axs[0].set_title(T[0], fontsize=10, loc="left"); axs[0].set_xticks([]); axs[0].set_yticks([]); axs[0].set_xlabel(""); axs[0].set_ylabel("")
fig.colorbar(im, ax=axs[0], shrink=0.75, extend="max")
c = cur[(cur.metrica == "porcoes") & (cur.exigencia >= 1)]                 # a partir de 1 porção
a0 = c[c.cenario == "atual"]; axs[1].plot(a0.exigencia, a0.area_MapBiomas_Mha, color="#1D3D48", lw=2.4, label=T[4])
cores = {"SSP2-4.5": "#2E6DB4", "SSP3-7.0": "#E07B39", "SSP5-8.5": "#C8423B"}
for cen, cor in cores.items():
    for per, ls in (("2041-2060", "--"), ("2071-2090", "-")):
        g = c[(c.cenario == cen) & (c.periodo == per)].groupby("exigencia").area_MapBiomas_Mha.mean()
        axs[1].plot(g.index, g.values, color=cor, lw=1.4, ls=ls, label=f"{cen}, {per}")
axs[1].set_xlabel(T[2]); axs[1].set_ylabel(T[3]); axs[1].set_title(T[1], fontsize=10, loc="left")
axs[1].set_xlim(0, 60); axs[1].set_ylim(0, c.area_MapBiomas_Mha.max() * 1.25); axs[1].legend(fontsize=7, frameon=False, loc="upper right")
for s in ("top", "right"): axs[1].spines[s].set_visible(False)
for x, txt in ((3.4, T[5]), (6.7, T[6]), (32.1, T[7])):
    axs[1].axvline(x, color="#888888", lw=0.8, ls=":")
    axs[1].text(x + 0.4, axs[1].get_ylim()[1] * 0.97, txt, rotation=90, va="top", fontsize=7, color="#555555")
fig.tight_layout(); fig.savefig(f"{V4}/figuras/fig8_frio_cultivares.png"); plt.show()

# ── Lúpulo: os 90 municípios produtores (célula 3) no cenário com luz suplementar ─
mun = pd.read_csv(f"{V4}/lupulo_municipios_v4.csv")
p = NIVEIS["frio"]["Lúpulo"]
sm = np.column_stack([trap(mun.tmean.values, *p["tmean"]), trap(mun.tmin.values, *p["tmin"]),
                      trap(mun.tmax.values, *p["tmax"]), trap(mun.precip.values, *p["precip"]), np.ones(len(mun))])
mun["cenario_todos_criterios"] = sm.min(1) > 0
mun["cenario_apto"] = mun.cenario_todos_criterios & (sm.mean(1) > LIMIAR)
mun["cenario_zerados"] = [", ".join(k for k, v in zip(CRIT, row) if v == 0) for row in sm]
mun.to_csv(f"{V4}/lupulo_municipios_cenario_v4.csv", index=False)
print(f"\nLúpulo, cenário com luz suplementar: {int(mun.cenario_apto.sum())} de {len(mun)} municípios produtores aptos; "
      f"critérios que ainda excluem: {mun.cenario_zerados[mun.cenario_zerados != ''].value_counts().to_dict()}")

pd.set_option("display.width", 250)
print("\nRESUMO DO CENÁRIO DE CULTIVARES (áreas em Mha, com filtro MapBiomas)\n" + res.to_string(index=False))
print("\nPARCELA DA ÁREA AGRÍCOLA EXCLUÍDA POR CRITÉRIO, CLIMA ATUAL (%)\n" +
      tab[tab.cenario == "atual"][["nivel", "cultura"] + [f"excluido_{k}_%agricola" for k in CRIT]].round(1).to_string(index=False))
print("Célula 11 concluída. Arquivos em", V4)
