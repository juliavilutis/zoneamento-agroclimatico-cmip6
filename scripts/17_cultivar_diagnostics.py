# ═══ CÉLULA 12: diagnóstico do cenário de cultivares (lê os arquivos da célula 11; 1 a 2 minutos) ═══
# 1. Onde fica a área do nível frio+chuva no clima atual (por UF) e como a chuva se distribui no ano lá
# 2. Sensibilidade da avelã à métrica de frio: 365 horas convertidas em porções equivalentes
# 3. Área do nível frio+chuva por modelo CMIP6
# 4. Sensibilidade aos dois modelos com sensibilidade climática acima da faixa muito provável do AR6
import glob, zipfile, requests, numpy as np, pandas as pd, xarray as xr, geopandas as gpd
from rasterio import features
from rasterio.transform import from_origin

DIR = "/content/drive/MyDrive/era5_brasil"; V4 = f"{DIR}/v4"
QUENTES = ["ukesm1_0_ll", "ipsl_cm6a_lr"]
CHAVE = ["nivel", "cultura", "cenario", "periodo"]
pd.set_option("display.width", 250)

ds = xr.open_dataset(f"{DIR}/climatologia_completa_brasil.nc", engine="h5netcdf", decode_timedelta=False)
lat, lon = ds.lat.values, ds.lon.values
pr = ds.precip.transpose("month", ...).values                       # mm por mês, janeiro a dezembro
area_ha = np.repeat(((111.32 * 0.1) ** 2 * np.cos(np.deg2rad(lat)) * 100)[:, None], lon.size, axis=1)
if not glob.glob("/tmp/estados_shp/*.shp"):
    r = requests.get("https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_1_states_provinces.zip", stream=True, timeout=120)
    with open("/tmp/estados.zip", "wb") as f:
        for parte in r.iter_content(1 << 20): f.write(parte)
    with zipfile.ZipFile("/tmp/estados.zip") as z: z.extractall("/tmp/estados_shp/")
est = gpd.read_file(glob.glob("/tmp/estados_shp/*.shp")[0]); est = est[est["iso_a2"] == "BR"].reset_index(drop=True)
uf = features.rasterize([(g, i + 1) for i, g in enumerate(est.geometry)], out_shape=(lat.size, lon.size),
                        transform=from_origin(lon[0] - 0.05, lat[0] + 0.05, 0.1, 0.1))
sigla = dict(enumerate(est["postal"], start=1))

with xr.open_dataset(f"{V4}/porcoes_frio_v4.nc", engine="h5netcdf") as mp:     # fecha o arquivo ao final do bloco
    mp = mp.load()

# ── 1. Área do nível frio+chuva por UF e sazonalidade da chuva ──────────────────
anual = pr.sum(0)
indic = {"chuva_anual_mm": anual,
         "%_out_mar": pr[[9, 10, 11, 0, 1, 2]].sum(0) / anual * 100,   # parcela da chuva na estação quente
         "jul_set_mm": pr[[6, 7, 8]].sum(0),                           # florada
         "jan_mar_mm": pr[[0, 1, 2]].sum(0)}                           # maturação e colheita
saida = []
for c in ("Avelã", "Amêndoa"):
    ap = mp[f"apta_frio+chuva_atual|{c}"].values == 1
    df = pd.DataFrame({"UF": [sigla.get(u, "?") for u in uf[ap]], "ha": area_ha[ap], **{k: v[ap] for k, v in indic.items()}})
    g = df.groupby("UF")[["ha", *indic]].apply(lambda x: pd.Series({"Mha": x.ha.sum() / 1e6,
                                                                    **{k: np.average(x[k], weights=x.ha) for k in indic}}))
    g = g.sort_values("Mha", ascending=False); g.insert(0, "cultura", c); saida.append(g.reset_index())
    verao = df["%_out_mar"] > 65
    print(f"\n{c}, nível frio+chuva, clima atual: {df.ha.sum() / 1e6:.2f} Mha "
          f"(chuva concentrada de outubro a março, > 65%: {df.ha[verao].sum() / 1e6:.2f} Mha)")
    print(g.drop(columns="cultura").round(1).to_string())
pd.concat(saida).round(2).to_csv(f"{V4}/cenario_frio_chuva_uf_v4.csv", index=False)

# ── 2. Avelã: 365 horas em porções equivalentes ────────────────────────────────
ch, cp = mp["horas_seguras_atual"].values, mp["porcoes_seguras_atual"].values
faixa = (ch >= 340) & (ch <= 390)
cp_eq = float(np.nanmedian(cp[faixa]))
ap = mp["apta_frio+chuva_atual|Avelã"].values == 1
print(f"\nAvelã: 365 h equivalem a ~{cp_eq:.1f} porções (mediana de {int(faixa.sum())} pixels entre 340 e 390 h)")
sens = []
for v in [k for k in mp.data_vars if k.startswith("porcoes_seguras|")]:
    fica = ap & (mp[v].values >= cp_eq)
    sens.append({"cenario_periodo": v.split("|", 1)[1], "porcoes_equivalentes": round(cp_eq, 1),
                 "apta_atual_Mha": area_ha[ap].sum() / 1e6, "mantem_porcoes_Mha": area_ha[fica].sum() / 1e6})
    print(f"  {sens[-1]['cenario_periodo']}: {sens[-1]['mantem_porcoes_Mha']:.2f} de {sens[-1]['apta_atual_Mha']:.2f} Mha "
          f"mantêm {cp_eq:.1f} porções (média do ensemble)")
pd.DataFrame(sens).round(2).to_csv(f"{V4}/avela_horas_porcoes_v4.csv", index=False)

# ── 3. Área do nível frio+chuva por modelo ─────────────────────────────────────
t = pd.read_csv(f"{V4}/cenario_cultivares_v4.csv")
q = t[(t.nivel == "frio+chuva") & t.cultura.isin(["Avelã", "Amêndoa"]) & (t.cenario != "atual")]
pm = q.pivot_table(index=["cultura", "cenario", "periodo"], columns="modelo", values="apta_MapBiomas_Mha").round(2)
pm.to_csv(f"{V4}/cenario_frio_chuva_modelos_v4.csv")
print("\nNÍVEL FRIO+CHUVA POR MODELO (Mha)\n" + pm.to_string())

# ── 4. Medianas com e sem os modelos quentes ────────────────────────────────────
f = t[t.cenario != "atual"]; d = f[~f.modelo.isin(QUENTES)]
g, gd = f.groupby(CHAVE), d.groupby(CHAVE)
out = pd.DataFrame({"apta_mediana": g.apta_MapBiomas_Mha.median(), "apta_min": g.apta_MapBiomas_Mha.min(),
                    "apta_max": g.apta_MapBiomas_Mha.max(), "apta_mediana_sem_quentes": gd.apta_MapBiomas_Mha.median(),
                    "termica_mediana": g.termica_MapBiomas_Mha.median(),
                    "termica_mediana_sem_quentes": gd.termica_MapBiomas_Mha.median()}).round(2)
out.to_csv(f"{V4}/sensibilidade_modelos_quentes_v4.csv")
print("\nMEDIANAS COM E SEM OS MODELOS QUENTES (Mha)\n" + out.to_string())
print("Célula 12 concluída. Arquivos em", V4)
