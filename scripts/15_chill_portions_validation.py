# ═══ CÉLULA 10: porções de frio estimadas pela climatologia, validadas nas estações do INMET ═══
# Gera temperaturas horárias sintéticas a partir de Tmin e Tmax mensais: ciclo diário senoidal
# (o mesmo das horas de frio) mais uma anomalia diária com desvio-padrão σ = 2,75 °C (calibrado na
# célula 8, sem novo ajuste) e autocorrelação de um dia φ estimada na célula 9.
# Compara as porções de frio simuladas com as observadas nas estações. Demora poucos minutos.
import os, json, numpy as np, pandas as pd, xarray as xr, numba as nb
import matplotlib.pyplot as plt

DIR = os.environ.get("DIR_ERA5", "/content/drive/MyDrive/era5_brasil")
V4  = f"{DIR}/v4"; os.makedirs(f"{V4}/figuras", exist_ok=True)
IDIOMA = "en"
SIGMA = json.load(open(f"{V4}/frio_sigma_v4.json"))["sigma"]
PHI   = json.load(open(f"{V4}/inmet_autocorrelacao_v4.json"))["phi"]
ANOS_SIM, SEMENTE = 50, 2026
MIN_VALIDO, MIN_ANOS = 0.90, 5

# ── Simulador: tabela do Modelo Dinâmico e laço horário em numba ────────────────
E0, E1, A0, A1, SLP, TF = 4153.5, 12888.8, 139500.0, 2.567e18, 1.6, 277.0
TGRADE = np.arange(-40.0, 60.0, 0.01)
TK = TGRADE + 273.0
_sr = np.exp(SLP * TF * (TK - TF) / TK)
XI, XS, EAK1 = _sr / (1 + _sr), A0 / A1 * np.exp((E1 - E0) / TK), np.exp(-A1 * np.exp(-E1 / TK))
H = np.cos(2 * np.pi * (np.arange(24) + 0.5) / 24)
DIAS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])

def anomalias(anos, phi, semente=SEMENTE):
    """Série diária padronizada AR(1), contínua entre anos (mesma para todos os pixels e climas)."""
    rng = np.random.default_rng(semente); e = rng.standard_normal(anos * 365 + 365)
    a = np.zeros(e.size); a[0] = e[0]
    for i in range(1, e.size): a[i] = phi * a[i - 1] + np.sqrt(1 - phi ** 2) * e[i]
    return a[365:].reshape(anos, 365)          # descarta o primeiro ano (aquecimento da série)

@nb.njit(parallel=True, cache=True)
def simular(tmin, tmax, anom, sigma, H, DIAS, XI, XS, EAK1):
    """tmin, tmax: (12, n) em °C. Devolve porções e horas de frio por ano e pixel: (anos, n)."""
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

def chill(tmin, tmax, phi=PHI, anos=ANOS_SIM):
    return simular(np.ascontiguousarray(tmin, dtype=np.float64), np.ascontiguousarray(tmax, dtype=np.float64),
                   anomalias(anos, phi), SIGMA, H, DIAS, XI, XS, EAK1)

# ── Observado por estação (mesmos filtros da célula 7) ──────────────────────────
reg = pd.read_csv(f"{V4}/frio_porcoes_inmet_anual_v4.csv", dtype={"codigo": str})
ok = reg.dropna(subset=["porcoes_obs"])
est = ok.groupby("codigo").agg(lat=("lat", "last"), lon=("lon", "last"), anos=("ano", "count"),
                                porcoes_obs=("porcoes_obs", "mean"), horas_obs=("horas_obs", "mean")).reset_index()
est = est[(est.anos >= MIN_ANOS) & est.lat.notna()].reset_index(drop=True)

# ── Simulado no pixel de cada estação ───────────────────────────────────────────
ds = xr.open_dataset(f"{DIR}/climatologia_completa_brasil.nc", engine="h5netcdf", decode_timedelta=False)
lat, lon, tn, tx = ds.lat.values, ds.lon.values, ds.tmin.values, ds.tmax.values
valido = np.where(~np.isnan(tn[0]))
def pixel(la, lo):
    q = ((lat[valido[0]] - la) ** 2 + (lon[valido[1]] - lo) ** 2).argmin(); return valido[0][q], valido[1][q]
ij = np.array([pixel(a, b) for a, b in zip(est.lat, est.lon)])
TN, TX = tn[:, ij[:, 0], ij[:, 1]], tx[:, ij[:, 0], ij[:, 1]]

for rotulo, phi in (("phi", PHI), ("phi0", 0.0)):
    CP, CH = chill(TN, TX, phi)
    est[f"porcoes_sim_{rotulo}"] = CP.mean(0); est[f"horas_sim_{rotulo}"] = CH.mean(0)
    if rotulo == "phi":
        est["porcoes_seguras_sim"] = np.percentile(CP, 10, axis=0)     # frio seguro: atingido em 90% dos anos
est = est.round(2); est.to_csv(f"{V4}/validacao_porcoes_inmet_v4.csv", index=False)

def metricas(obs, sim):
    e = sim - obs
    return {"vies": e.mean(), "erro_abs_medio": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "r": np.corrcoef(sim, obs)[0, 1]}
linhas = []
for rotulo, txt in (("phi", f"anomalia diária AR(1), phi = {PHI:.2f}"), ("phi0", "anomalia diária independente (phi = 0)")):
    linhas.append({"metrica": "porcoes de frio", "metodo": txt, "n": len(est), **metricas(est.porcoes_obs, est[f"porcoes_sim_{rotulo}"])})
    linhas.append({"metrica": "horas de frio", "metodo": txt, "n": len(est), **metricas(est.horas_obs, est[f"horas_sim_{rotulo}"])})
tab = pd.DataFrame(linhas).round(2); tab.to_csv(f"{V4}/validacao_porcoes_resumo_v4.csv", index=False)
print(f"{len(est)} estações\n\n" + tab.to_string(index=False))

# ── Figura ──────────────────────────────────────────────────────────────────────
T = {"en": ("Observed chill portions (INMET, mean 2008-2020)", "Estimated chill portions",
            f"Sinusoidal cycle + daily anomaly (σ = {SIGMA:.2f} °C, φ = {PHI:.2f})", "1:1 line"),
     "pt": ("Porções de frio observadas (INMET, média 2008-2020)", "Porções de frio estimadas",
            f"Ciclo senoidal + anomalia diária (σ = {SIGMA:.2f} °C, φ = {PHI:.2f})", "Linha 1:1")}[IDIOMA]
m = tab.iloc[0]
fig, ax = plt.subplots(figsize=(6.2, 5.8), dpi=300)
ax.scatter(est.porcoes_obs, est.porcoes_sim_phi, s=16, color="#2E6DB4", alpha=0.75, edgecolor="none", label=T[2])
lim = max(est.porcoes_obs.max(), est.porcoes_sim_phi.max()) * 1.05
ax.plot([0, lim], [0, lim], color="#555555", lw=1, ls="--", label=T[3])
ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_xlabel(T[0]); ax.set_ylabel(T[1])
ax.text(0.03, 0.97, f"n = {int(m.n)}\nbias = {m.vies:+.1f}\nRMSE = {m.RMSE:.1f}\nr = {m.r:.2f}", transform=ax.transAxes, va="top", fontsize=9)
ax.legend(loc="lower right", fontsize=8, frameon=False)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{V4}/figuras/fig7_validacao_porcoes.png"); plt.show()
print("Célula 10 concluída. Arquivos em", V4)
