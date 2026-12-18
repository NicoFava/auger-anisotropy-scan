# Cosmic Ray Anisotropy & Statistical Analysis (Pierre Auger)

> :it: **[Italiano](#italiano)** | :uk: **[English](#english)**

<p align="center">
  <img src="plotsNGC5128_Scan2D/fig5_centaurus_2d_scan.png" alt="2D Energy-Radius Local P-Value Scan around Centaurus A" width="46%" />
  <img src="progressione_definitiva_v2.png" alt="Global P-Value Convergence over 60M Monte Carlo Trials" width="52%" />
</p>
<p align="center"><i>2D energy–radius local p-value scan around Centaurus A (left) and global p-value convergence over 60,000,000 Monte Carlo trials correcting for the look-elsewhere effect (right).</i></p>

---

<a name="italiano"></a>
# :it: Analisi Statistica di Raggi Cosmici

## Panoramica

**auger-anisotropy-scan** è una suite di strumenti Python per l'analisi statistica di dati pubblici di raggi cosmici ad altissima energia (UHECR) del **Pierre Auger Observatory**. Il progetto implementa simulazioni Monte Carlo pesate sull'esposizione strumentale (accelerate via Numba JIT) per cercare correlazioni angolari tra gli eventi osservati e potenziali sorgenti astrofisiche extragalattiche, con focus principale su **Centaurus A (NGC 5128)**.

### Obiettivi Scientifici

- **Anisotropie cosmiche**: Identificare clustering non-isotropi di raggi cosmici attorno a sorgenti extragalattiche
- **Test statistici robusti**: Implementazione di test Monte Carlo pesati sulla mappa di esposizione strumentale
- **Analisi multi-scala**: Scan simultanei su 40 raggi angolari (da 1° a 40°) e soglie energetiche
- **Penalizzazione statistica globale**: Correzione del *look-elsewhere effect* su decine di milioni di cieli isotropi simulati

## Struttura del Progetto

```text
auger-anisotropy-scan/
├── astro.py                      # Analisi base globale - test Monte Carlo
├── astroNGC5128.py               # Analisi ottimizzata con Numba (NGC 5128)
├── astroNGC5128CutE.py           # Analisi con filtro energetico
├── astroNGC5128sEDscan.py        # Scan bidimensionale energia-raggio
├── penalizzazione.py             # Motore Monte Carlo a batch per p-value globale (Numba)
├── global_pvalue.py              # Visualizzazione convergenza p-value globale da log
├── auger.txt                     # Dataset eventi (RA, Dec, Energia)
├── penalizzazione_log.txt        # Risultati cumulativi dei batch di simulazione (60M trial)
├── progressione_definitiva_v2.png # Grafico convergenza p-value globale
├── requirements.txt              # Dipendenze Python
├── plotsNGC5128/                 # Output analisi NGC 5128
├── plotsNGC5128_CutE/            # Output analisi NGC 5128 con filtro energetico
└── plotsNGC5128_Scan2D/          # Output scan bidimensionali
```

> **Nota su `exposure.fits`:** la mappa HEALPix FITS dell'esposizione strumentale del Pierre Auger Observatory è esclusa dal tracciamento Git (`.gitignore`) per limiti di dimensione; va collocata nella directory principale per rieseguire le simulazioni da zero.

## Descrizione dei Moduli

### 1. `astro.py` — Analisi Globale Monte Carlo
Implementa il test statistico di riferimento per l'identificazione di anisotropie:
- Caricamento e pulizia del dataset Auger (`RA`, `Dec`, `Energia`)
- Generazione di cieli isotropi simulati secondo la mappa di esposizione
- Conteggio eventi su raggi angolari 1°–40° e calcolo dei p-value locali

### 2. `astroNGC5128.py` — Analisi Ottimizzata (Numba JIT)
Versione accelerata tramite compilazione JIT (`@njit(parallel=True)`) e *Inverse Transform Sampling* sulla CDF dell'esposizione:
- 10–100× più veloce di `astro.py` a parità di statistica
- Supporta centinaia di migliaia di cieli simulati in pochi minuti

### 3. `astroNGC5128CutE.py` — Analisi con Filtro Energetico
Estende `astroNGC5128.py` applicando soglie energetiche (es. $E > 60\ \text{EeV}$) per studiare la dipendenza della significanza dall'energia degli eventi.

### 4. `astroNGC5128sEDscan.py` — Scan Bidimensionale Energia–Raggio
Esegue uno scan 2D simultaneo su soglia energetica $E_{\text{th}}$ e raggio top-hat $\Psi$, producendo la mappa 2D dei p-value locali (`plotsNGC5128_Scan2D/fig5_centaurus_2d_scan.png`).

### 5. `penalizzazione.py` — Penalizzazione Statistica Globale (Monte Carlo a Batch)
Calcola il p-value globale corretto per il *look-elsewhere effect*:
- Esegue batch sequenziali di simulazioni Monte Carlo parallele con Numba
- Registra progressivamente i risultati in `penalizzazione_log.txt` per permettere run incrementali fino a decine di milioni di trial

### 6. `global_pvalue.py` — Visualizzazione Convergenza
Legge `penalizzazione_log.txt` e genera il grafico `progressione_definitiva_v2.png` con l'andamento del p-value globale cumulativo e la banda d'incertezza statistica $1\sigma$.

## Sorgente Principale Analizzata

- **Centaurus A (NGC 5128):** RA `201.36°`, Dec `-43.02°`, radio-galassia attiva (AGN) a ~3.7 Mpc, principale candidata sorgente vicina di raggi cosmici ad altissima energia.
- **Altre sorgenti testate:** M87 (Virgo A), Fornax A, NGC 253, M83, Vela SNR, Sagittarius A.

## Installazione e Utilizzo

```bash
pip install -r requirements.txt
```

```bash
# Analisi base multi-sorgente
python astro.py

# Analisi ottimizzata su Centaurus A (Numba)
python astroNGC5128.py

# Analisi con taglio energetico
python astroNGC5128CutE.py

# Scan 2D energia-raggio
python astroNGC5128sEDscan.py

# Penalizzazione globale Monte Carlo (aggiorna penalizzazione_log.txt)
python penalizzazione.py

# Grafico di convergenza del p-value globale (legge penalizzazione_log.txt)
python global_pvalue.py
```

## Metodologia e Note Scientifiche

- **Ipotesi nulla ($H_0$):** distribuzione isotropa dei raggi cosmici pesata dalla mappa di esposizione strumentale.
- **Approccio Monte Carlo:** costruzione della CDF sull'esposizione HEALPix, estrazione tramite *Inverse Transform Sampling* di $N_{\text{eventi}}$ per ciascun cielo simulato, calcolo del p-value locale $P(N_{\text{sim}} \ge n_{\text{oss}} \mid H_0)$ e penalizzazione globale per test multipli.
- **Limitazioni note:** risoluzione angolare finita dell'osservatorio, bassa statistica a energie estreme ($E > 100\ \text{EeV}$), possibili sistematiche nella mappa di esposizione e riduzione della significanza dovuta al *look-elsewhere effect*.

**Autore:** Nicolò Favagrossa • **Licenza:** [MIT](LICENSE)

---

<a name="english"></a>
# :uk: Cosmic Ray Statistical Analysis

## Overview

**auger-anisotropy-scan** is a Python toolkit for statistical anisotropy analysis of public ultra-high-energy cosmic ray (UHECR) data from the **Pierre Auger Observatory**. It implements exposure-weighted Monte Carlo simulations (accelerated with Numba JIT) to test for angular clustering around candidate extragalactic astrophysical sources, with a primary focus on **Centaurus A (NGC 5128)**.

### Scientific Goals

- **Cosmic anisotropies**: Detect non-isotropic clustering of cosmic rays around extragalactic sources
- **Robust statistical tests**: Exposure-weighted Monte Carlo null-hypothesis testing on the sphere
- **Multi-scale scans**: Simultaneous scans across 40 angular radii (1°–40°) and energy thresholds
- **Global statistical penalization**: Look-elsewhere effect correction over tens of millions of simulated isotropic skies

## Project Structure

```text
auger-anisotropy-scan/
├── astro.py                      # Baseline multi-source Monte Carlo analysis
├── astroNGC5128.py               # Numba-accelerated analysis (NGC 5128)
├── astroNGC5128CutE.py           # Energy-filtered analysis
├── astroNGC5128sEDscan.py        # 2D energy-radius local p-value scan
├── penalizzazione.py             # Batched Numba Monte Carlo global penalization engine
├── global_pvalue.py              # Global p-value convergence plotting from log
├── auger.txt                     # Event dataset (RA, Dec, Energy)
├── penalizzazione_log.txt        # Cumulative simulation batch log (60M trials)
├── progressione_definitiva_v2.png # Global p-value convergence plot
├── requirements.txt              # Python dependencies
├── plotsNGC5128/                 # NGC 5128 analysis outputs
├── plotsNGC5128_CutE/            # Energy-filtered analysis outputs
└── plotsNGC5128_Scan2D/          # 2D scan outputs
```

> **Note on `exposure.fits`:** the Pierre Auger HEALPix FITS instrumental exposure map is excluded from Git tracking (`.gitignore`) due to file size; place it in the repository root to re-run the Monte Carlo simulations from scratch.

## Module Descriptions

### 1. `astro.py` — Baseline Global Monte Carlo Analysis
Implements the baseline isotropic sky simulation and local p-value scan across 1°–40° angular windows for multiple candidate sources.

### 2. `astroNGC5128.py` — Numba-Accelerated Analysis
Parallelized JIT implementation (`@njit(parallel=True)`) using Inverse Transform Sampling on the HEALPix exposure CDF (10–100× speedup over `astro.py`).

### 3. `astroNGC5128CutE.py` — Energy-Filtered Analysis
Extends `astroNGC5128.py` with energy threshold cuts (e.g., $E > 60\ \text{EeV}$) to probe energy-dependent correlation around Centaurus A.

### 4. `astroNGC5128sEDscan.py` — 2D Energy–Radius Scan
Performs a simultaneous 2D scan over energy threshold $E_{\text{th}}$ and top-hat radius $\Psi$, producing `plotsNGC5128_Scan2D/fig5_centaurus_2d_scan.png`.

### 5. `penalizzazione.py` — Global Look-Elsewhere Penalization (Batched MC)
Computes the globally penalized p-value by running sequential multi-million-sky Numba Monte Carlo batches and logging cumulative exceedances to `penalizzazione_log.txt`.

### 6. `global_pvalue.py` — Convergence Visualization
Reads `penalizzazione_log.txt` and generates `progressione_definitiva_v2.png`, showing global p-value convergence and binomial $1\sigma$ uncertainty bands.

## Analyzed Sources

- **Primary target:** Centaurus A (NGC 5128, RA `201.36°`, Dec `-43.02°`, AGN at ~3.7 Mpc).
- **Additional targets:** M87 (Virgo A), Fornax A, NGC 253, M83, Vela SNR, Sagittarius A.

## Installation & Usage

```bash
pip install -r requirements.txt
```

```bash
# Baseline multi-source analysis
python astro.py

# Numba-accelerated Centaurus A analysis
python astroNGC5128.py

# Energy-filtered analysis
python astroNGC5128CutE.py

# 2D energy-radius scan
python astroNGC5128sEDscan.py

# Global Monte Carlo penalization (writes penalizzazione_log.txt)
python penalizzazione.py

# Plot global p-value convergence (reads penalizzazione_log.txt)
python global_pvalue.py
```

## Methodology & Scientific Notes

- **Null hypothesis ($H_0$):** Cosmic-ray arrival directions follow an isotropic distribution weighted by the instrumental exposure map.
- **Monte Carlo approach:** Build the HEALPix exposure CDF, draw simulated skies via Inverse Transform Sampling, evaluate local p-values $P(N_{\text{sim}} \ge n_{\text{obs}} \mid H_0)$, and penalize for multiple trials across radii.
- **Known limitations:** Finite angular resolution, low statistics at extreme energies ($E > 100\ \text{EeV}$), potential exposure systematics, and look-elsewhere trial penalties.

**Author:** Nicolò Favagrossa • **License:** [MIT](LICENSE)
