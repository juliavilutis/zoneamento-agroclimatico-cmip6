# ═══ CÉLULA 9: porções de frio (Modelo Dinâmico) observadas nas estações do INMET ═══
# Lê os dados horários das mesmas estações da célula 7 (2008-2020) e calcula, por estação e ano:
#   porções de frio (Modelo Dinâmico; Fishman et al., 1987, como no pacote chillR) e horas de frio (0-7,2 °C).
# Também estima a autocorrelação diária das anomalias de temperatura no inverno, usada nas células 10 e 11.
# Demora de 20 a 40 minutos (13 arquivos anuais do INMET).
import os, io, json, zipfile, requests, numpy as np, pandas as pd
import numba as nb

DIR = os.environ.get("DIR_ERA5", "/content/drive/MyDrive/era5_brasil")
V4  = f"{DIR}/v4"
TMP = os.environ.get("TMP_INMET", "/content/tmp_inmet"); os.makedirs(TMP, exist_ok=True)
ANOS = range(2008, 2021)
UFS  = {"RS", "SC", "PR", "SP", "MG", "RJ", "ES", "MS"}
MIN_VALIDO = 0.90          # fração mínima de horas válidas no ano (igual à célula 7)
MAX_LACUNA = 6             # lacunas de até 6 h são interpoladas; anos com lacunas maiores entre abril e outubro são descartados

# ── Modelo Dinâmico (Fishman et al., 1987; mesmos parâmetros do chillR) ─────────
E0, E1, A0, A1, SLP, TF = 4153.5, 12888.8, 139500.0, 2.567e18, 1.6, 277.0

@nb.njit(cache=True)
def porcoes_e_horas(T):
    """T: temperaturas horárias em ordem (°C). Devolve (porções de frio, horas de frio 0-7,2 °C)."""
    x = 0.0; cp = 0.0; ch = 0.0; xi_ant = 0.0
    for l in range(T.size):
        t = T[l]
        if t > 0.0 and t <= 7.2: ch += 1.0
        TK = t + 273.0
        sr = np.exp(SLP * TF * (TK - TF) / TK); xi = sr / (1.0 + sr)
        xs = A0 / A1 * np.exp((E1 - E0) / TK); ak1 = A1 * np.exp(-E1 / TK)
        S = x if x < 1.0 else x - x * xi_ant
        x = xs - (xs - S) * np.exp(-ak1)
        if x >= 1.0: cp += x * xi
        xi_ant = xi
    return cp, ch

# Teste do modelo: a acumulação máxima ocorre perto de 6-8 °C e cessa acima de ~13 °C
for t in (6.0, 13.0):
    print(f"Teste: {t:.0f} °C constante por 100 dias -> {porcoes_e_horas(np.full(2400, t))[0] / 100:.2f} porções/dia")

# ── Leitura de um arquivo horário do INMET ──────────────────────────────────────
def ler_estacao(bruto):
    texto = bruto.decode("latin-1"); linhas = texto.split("\n", 15)
    ini = next(i for i, l in enumerate(linhas[:15]) if "BULBO SECO" in l.upper())
    meta = {l.split(";")[0].upper(): l.split(";")[1].strip() for l in linhas[:ini] if ";" in l}
    achar = lambda p: next((v for k, v in meta.items() if p in k), "")
    num = lambda v: float(v.replace(",", ".")) if v not in ("", "F") else np.nan
    cab = linhas[ini].split(";")
    c_t = next(i for i, c in enumerate(cab) if "BULBO SECO" in c.upper())
    c_d = next(i for i, c in enumerate(cab) if c.strip().upper().startswith("DATA"))
    tab = pd.read_csv(io.StringIO(texto), sep=";", skiprows=ini, usecols=[c_d, c_t], dtype=str)
    t = pd.to_numeric(tab.iloc[:, 1].str.replace(",", "."), errors="coerce").values.astype(float)
    t[t < -90] = np.nan
    mes = pd.to_datetime(tab.iloc[:, 0].str.replace("-", "/"), format="%Y/%m/%d", errors="coerce").dt.month.values
    return {"codigo": achar("CODIGO") or achar("CÓDIGO"), "uf": achar("UF"),
            "lat": num(achar("LATITUDE")), "lon": num(achar("LONGITUDE"))}, t, mes

def maior_lacuna(v):
    nan = np.isnan(v).astype(int)
    if nan.sum() == 0: return 0
    blocos = np.diff(np.r_[0, nan, 0]); ini, fim = np.where(blocos == 1)[0], np.where(blocos == -1)[0]
    return int((fim - ini).max())

registros, anomalias = [], []
for ano in ANOS:
    z = f"{TMP}/{ano}.zip"
    if not os.path.exists(z):
        with requests.get(f"https://portal.inmet.gov.br/uploads/dadoshistoricos/{ano}.zip", stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(z, "wb") as f:
                for parte in r.iter_content(1 << 22): f.write(parte)
    n = 0
    with zipfile.ZipFile(z) as arq:
        for nome in arq.namelist():
            base = os.path.basename(nome).upper().split("_")
            if not nome.upper().endswith(".CSV") or len(base) < 4 or base[2] not in UFS: continue
            try:
                meta, t, mes = ler_estacao(arq.read(nome))
            except Exception as ex:
                print("  não lido:", nome, "|", ex); continue
            if t.size < 8700: continue
            valido = np.mean(~np.isnan(t))
            s = pd.Series(t).interpolate(limit=MAX_LACUNA, limit_area="inside").values
            inverno = (mes >= 4) & (mes <= 10)
            lac = maior_lacuna(s[inverno])
            rec = {"ano": ano, **meta, "valido": valido, "maior_lacuna_inverno_h": lac}
            if valido >= MIN_VALIDO and lac == 0:
                s = pd.Series(s).interpolate(limit_direction="both").values      # lacunas no verão: sem efeito no frio
                cp, ch = porcoes_e_horas(s.astype(np.float64))
                rec.update({"porcoes_obs": cp, "horas_obs": ch})
                # anomalias diárias de temperatura média, maio a setembro (para a autocorrelação)
                d = pd.DataFrame({"t": s[: (s.size // 24) * 24].reshape(-1, 24).mean(1),
                                  "mes": mes[: (s.size // 24) * 24].reshape(-1, 24)[:, 0]})
                d = d[(d.mes >= 5) & (d.mes <= 9)].copy()
                d["anom"] = d.t - d.groupby("mes").t.transform("mean")
                a = d.anom.values
                if a.size > 100:
                    anomalias.append({"codigo": meta["codigo"], "ano": ano, "dp": a.std(),
                                      "r1": np.corrcoef(a[:-1], a[1:])[0, 1]})
            registros.append(rec); n += 1
    print(f"{ano}: {n} estações lidas")

reg = pd.DataFrame(registros); reg.to_csv(f"{V4}/frio_porcoes_inmet_anual_v4.csv", index=False)
an = pd.DataFrame(anomalias)
auto = {"phi": float(an.r1.median()), "phi_p25": float(an.r1.quantile(0.25)), "phi_p75": float(an.r1.quantile(0.75)),
        "dp_anomalia_diaria_C": float(an.dp.median()), "n_estacao_ano": int(len(an))}
json.dump(auto, open(f"{V4}/inmet_autocorrelacao_v4.json", "w"), indent=2)

ok = reg.dropna(subset=["porcoes_obs"])
print(f"\nEstação-anos com porções de frio calculadas: {len(ok)} de {len(reg)}")
print(f"Autocorrelação diária no inverno (mediana): {auto['phi']:.2f} "
      f"(P25-P75: {auto['phi_p25']:.2f}-{auto['phi_p75']:.2f}); "
      f"desvio-padrão diário: {auto['dp_anomalia_diaria_C']:.2f} °C")
print("Célula 9 concluída. Arquivos em", V4)
