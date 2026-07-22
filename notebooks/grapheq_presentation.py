# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "marimo>=0.23.3",
#     "numpy>=2.5.1",
#     "plotly>=6.9.0",
#     "torch>=2.13.0",
# ]
# ///

# ---------------------------------------------------------------------------
# GraphEQ — Physics-informed Graph Neural Operators für seismologische Inversion
# ---------------------------------------------------------------------------
# Interaktives Marimo-Notebook: Theorie-Präsentation, publikationsfähige
# interaktive Abbildungen und Anwendung des trainierten Netzes.
#
# Start (lokal):        marimo edit grapheq_praesentation.py
# Präsentationsmodus:   marimo run  grapheq_praesentation.py
#                       (oder in der Editor-Ansicht rechts oben "App view";
#                        über das Layout-Menü lässt sich der "Slides"-Modus
#                        aktivieren -> jede Zelle wird eine Folie)
#
# Abhängigkeiten (Kern):      pip install marimo plotly numpy scipy
# Für die Modell-Anwendung:   pip install torch  &&  pip install -e <GraphEQ-Repo>
#
# Repo: https://github.com/laumanpa/GraphEQ
# ---------------------------------------------------------------------------

import marimo

__generated_with = "0.23.9"
app = marimo.App(width="full", app_title="GraphEQ — Operator-Framework")


@app.cell
def _():
    import os
    import sys
    import glob
    import json
    import textwrap
    import subprocess
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    # Einheitliches, publikationstaugliches Plotly-Layout
    PUB_LAYOUT = dict(
        template="simple_white",
        font=dict(family="STIX Two Text, CMU Serif, Georgia, serif", size=15),
        margin=dict(l=60, r=30, t=60, b=55),
    )

    def pubfig(fig: "go.Figure", title: str | None = None, height: int = 480) -> "go.Figure":
        """Wendet das Publikations-Layout konsistent auf eine Figur an."""
        fig.update_layout(**PUB_LAYOUT, height=height)
        if title:
            fig.update_layout(title=dict(text=title, x=0.02, font=dict(size=17)))
        return fig

    return Path, glob, go, make_subplots, mo, np, os, pubfig, sys, textwrap


@app.cell
def _(mo):
    mo.md(r"""
    # Physics-informed Graph Neural Operators für seismologische Inversion

    ### Ein differentielles probabilistisches Operator-Framework auf Graphen — Theorie, interaktive Abbildungen und Anwendung

    ---

    **Kernthese.** Seismologische Inversionsprobleme — Momententensor-Inversion, Lokalisierung,
    Tremor-/DLF-Detektion, Tomographie — teilen eine gemeinsame mathematische Struktur:

    1. eine **Wellengleichung** als Vorwärtsmodell,
    2. ein **irreguläres Stationsnetz**, das natürlich als **Graph** repräsentiert wird,
    3. **Nicht-Eindeutigkeit**, die den inversen Operator zwingend **probabilistisch** macht.

    Der Repräsentationssatz macht die Beobachtung zu einem Integraloperator mit Kernel
    $\partial_\xi G$; Message Passing auf dem Stationsgraphen ist dessen **Quadratur**,
    und Neural Posterior Estimation (NPE) lernt den bedingten inversen Operator
    $d \mapsto p(\vartheta \mid d)$.

    **Code:** [`github.com/laumanpa/GraphEQ`](https://github.com/laumanpa/GraphEQ) —
    GNN-Framework zur Multi-Stations-Detektion und -Klassifikation vulkanischer Seismizität
    (NOISE / VT / LF / DLF / HYBRID).

    *Grundlage: „Mathematische Formalisierung — Physics-informed Graph Neural Operators für
    die Momententensor-Inversion" (20.05.2026) und „A Differential Probabilistic Operator
    Framework for Coupled Wavefield Inversion on Graphs" (21.05.2026).*
    """)
    return


@app.cell
def _(mo, os):
    cfg_repo = mo.ui.text(
        value=os.environ.get("GRAPHEQ_REPO", "./GraphEQ"),
        label="GraphEQ-Repo (Pfad)", full_width=True,
    )
    cfg_ckpt = mo.ui.text(
        value=os.environ.get("GRAPHEQ_CKPT", "./GraphEQ/model.pt"),
        label="Checkpoint (model.pt)", full_width=True,
    )
    cfg_data = mo.ui.text(
        value=os.environ.get("GRAPHEQ_DATA", "./GraphEQ/dataset"),
        label="Dataset-Verzeichnis (event_*.npz)", full_width=True,
    )
    cfg_device = mo.ui.dropdown(
        options=["auto", "cuda", "cpu"], value="auto", label="Gerät",
    )
    mo.vstack([
        mo.md("## ⚙️ Konfiguration\nPfade können auch über die Umgebungsvariablen "
              "`GRAPHEQ_REPO`, `GRAPHEQ_CKPT`, `GRAPHEQ_DATA` gesetzt werden "
              "(praktisch auf dem HPC-Cluster)."),
        mo.hstack([cfg_repo, cfg_ckpt], widths=[1, 1]),
        mo.hstack([cfg_data, cfg_device], widths=[2, 1]),
    ])
    return cfg_ckpt, cfg_data, cfg_device, cfg_repo


@app.cell
def _(mo):
    mo.md(r"""
    ## Inhalt

    | § | Thema | Interaktive Abbildung |
    |---|-------|----------------------|
    | 1 | Vorwärtsproblem & Repräsentationssatz — die Schlüsselrolle von $\partial_\xi G$ | Abstrahlmuster $\gamma^\top M \gamma$ (3-D + Beachball) |
    | 2 | Bilinearität: linear in $\mathbf m$, nichtlinear im Medium | Wellenformen als Linearkombination |
    | 3 | Zwei Graphen: $\mathcal G_{\mathrm{geo}}$ vs. $\mathcal G_{\mathrm{cov}}$ | Stationsgraphen-Explorer |
    | 4 | Graph-Quadratur: Konsistenz & singulärer Kernel | Monte-Carlo-Konvergenzexperiment |
    | 5 | Identifizierbarkeit: azimutale Lücke & Konditionierung | Singulärwertspektrum von $A_{\phi,x_0}$ |
    | 6 | Warum probabilistisch: multimodale Posteriors | Tiefe–ISO-Trade-off |
    | 7 | SBI/NPE als Lernziel, Amortisierungslücke, Residual-Operator | — |
    | 8 | **Anwendung:** GraphEQ-Netz laden & auf Ereignisse anwenden | Klassenwahrscheinlichkeiten, P-Onsets |
    | 9 | HPC/GPU-Betrieb & Figuren-Export | — |
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## § 1 — Das Vorwärtsproblem als Operator

    Elastodynamik auf $\Omega \subset \mathbb{R}^3$ mit Dichte $\rho(\mathbf x)$ und
    Steifigkeitstensor $c_{ijkl}(\mathbf x)$:

    $$
    \rho(\mathbf x)\,\partial_t^2 u_i(\mathbf x,t)
      \;=\; \partial_j\!\bigl(c_{ijkl}(\mathbf x)\,\partial_l u_k(\mathbf x,t)\bigr) + f_i(\mathbf x,t).
    $$

    Für eine Momententensor-Punktquelle $f_i = -\partial_j\!\bigl(M_{ij}(t)\,\delta(\mathbf x - \mathbf x_0)\bigr)$
    liefert der Repräsentationssatz (Aki & Richards):

    $$
    \boxed{\;u_n(\mathbf x, t) \;=\; M_{ij}(t) \,*\, \partial_{\xi_j} G_{ni}(\mathbf x, \mathbf x_0, t)\;}
    $$

    **Korrektur 1 (die Singularität trägt Last).** Beobachtet wird nicht $G$, sondern die
    **räumliche Ableitung** $\partial_{\xi_j} G_{ni}$ — hochfrequenter, singulärer und
    empfindlicher gegenüber Geometrie, Bandbegrenzung und Medium-Mismatch als $G$ selbst.
    Das zu lernende Kernobjekt ist also die **Kernel-Ableitung**. Diese Singularität ist der
    Grund, warum das Quadratur-Argument in § 4 nur im *regularisierten* (bandbegrenzten)
    Regime gilt.

    **Fernfeld-P-Abstrahlung.** In Richtung $\boldsymbol\gamma$ (Einheitsvektor Quelle→Empfänger)
    skaliert die P-Amplitude mit dem **Abstrahlmuster**
    $R_P(\boldsymbol\gamma) = \gamma_i\, M_{ij}\, \gamma_j$ — genau die Größe, die die
    azimutale Auflösbarkeit in § 5 bestimmt. Die Abbildung unten zeigt $R_P$ interaktiv für
    einen aus Streichen/Fallen/Rake komponierten Double-Couple plus ISO- und CLVD-Anteilen.
    """)
    return


@app.cell
def _(np):
    def mt_from_sdr(strike_deg: float, dip_deg: float, rake_deg: float) -> "np.ndarray":
        """Double-Couple-Momententensor (NED-Konvention, Aki & Richards Box 4.4)."""
        p, d, l = np.deg2rad([strike_deg, dip_deg, rake_deg])
        sd, cd = np.sin(d), np.cos(d)
        s2d, c2d = np.sin(2 * d), np.cos(2 * d)
        sp, cp = np.sin(p), np.cos(p)
        s2p, c2p = np.sin(2 * p), np.cos(2 * p)
        sl, cl = np.sin(l), np.cos(l)
        mxx = -(sd * cl * s2p + s2d * sl * sp ** 2)
        mxy = sd * cl * c2p + 0.5 * s2d * sl * s2p
        mxz = -(cd * cl * cp + c2d * sl * sp)
        myy = sd * cl * s2p - s2d * sl * cp ** 2
        myz = -(cd * cl * sp - c2d * sl * cp)
        mzz = s2d * sl
        return np.array([[mxx, mxy, mxz], [mxy, myy, myz], [mxz, myz, mzz]])

    def mt_compose(strike, dip, rake, f_iso, f_clvd):
        """M = (1-|iso|-|clvd|)·DC + iso·ISO + clvd·CLVD  (jeweils Frobenius-normiert)."""
        m_dc = mt_from_sdr(strike, dip, rake)
        m_dc /= np.linalg.norm(m_dc) + 1e-12
        m_iso = np.eye(3) / np.sqrt(3.0)
        m_clvd = np.diag([1.0, 1.0, -2.0]) / np.sqrt(6.0)
        w_dc = max(0.0, 1.0 - abs(f_iso) - abs(f_clvd))
        m = w_dc * m_dc + f_iso * m_iso + f_clvd * m_clvd
        return m / (np.linalg.norm(m) + 1e-12)

    return mt_compose, mt_from_sdr


@app.cell
def _(mo):
    rad_strike = mo.ui.slider(0, 360, value=30, step=5, label="Streichen φ [°]")
    rad_dip = mo.ui.slider(0, 90, value=60, step=5, label="Fallen δ [°]")
    rad_rake = mo.ui.slider(-180, 180, value=-90, step=5, label="Rake λ [°]")
    rad_iso = mo.ui.slider(-0.6, 0.6, value=0.0, step=0.05, label="ISO-Anteil")
    rad_clvd = mo.ui.slider(-0.6, 0.6, value=0.0, step=0.05, label="CLVD-Anteil")
    return rad_clvd, rad_dip, rad_iso, rad_rake, rad_strike


@app.cell
def _(
    go,
    make_subplots,
    mo,
    mt_compose,
    np,
    pubfig,
    rad_clvd,
    rad_dip,
    rad_iso,
    rad_rake,
    rad_strike,
):
    _M = mt_compose(rad_strike.value, rad_dip.value, rad_rake.value,
                    rad_iso.value, rad_clvd.value)

    # --- 3-D-Abstrahlfläche r(γ) = |γᵀMγ|, Farbe = Vorzeichen -----------------
    _th = np.linspace(0, np.pi, 90)          # Polarwinkel (von Nord/x aus: hier von +z)
    _ph = np.linspace(0, 2 * np.pi, 180)
    _TH, _PH = np.meshgrid(_th, _ph, indexing="ij")
    _gx = np.sin(_TH) * np.cos(_PH)
    _gy = np.sin(_TH) * np.sin(_PH)
    _gz = np.cos(_TH)
    _R = (_gx * (_M[0, 0] * _gx + _M[0, 1] * _gy + _M[0, 2] * _gz)
          + _gy * (_M[1, 0] * _gx + _M[1, 1] * _gy + _M[1, 2] * _gz)
          + _gz * (_M[2, 0] * _gx + _M[2, 1] * _gy + _M[2, 2] * _gz))
    _r = np.abs(_R)

    fig_radiation = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "surface"}, {"type": "contour"}]],
        subplot_titles=("P-Abstrahlmuster |γᵀMγ| (3-D)",
                        "Beachball: sgn(γᵀMγ), untere Halbkugel"),
        horizontal_spacing=0.06,
    )
    fig_radiation.add_trace(
        go.Surface(
            x=_r * _gx, y=_r * _gy, z=_r * _gz,
            surfacecolor=np.sign(_R),
            colorscale=[[0.0, "#3b6ea5"], [0.5, "#f5f2ec"], [1.0, "#b3462f"]],
            cmin=-1, cmax=1, showscale=False,
        ),
        row=1, col=1,
    )

    # --- Beachball: Lambert-Projektion der unteren Halbkugel ------------------
    _n = 301
    _xx = np.linspace(-1, 1, _n)
    _X, _Y = np.meshgrid(_xx, _xx)
    _rr2 = _X ** 2 + _Y ** 2
    _mask = _rr2 <= 1.0
    # Lambert equal-area: r = sqrt(2)·sin(i/2), untere Halbkugel (γz > 0 in NED)
    _inc = 2.0 * np.arcsin(np.sqrt(np.clip(_rr2, 0, 1) / 2.0) * np.sqrt(2) / np.sqrt(2))
    _inc = 2.0 * np.arcsin(np.clip(np.sqrt(_rr2 / 2.0), 0, 1))
    _azi = np.arctan2(_X, _Y)  # Azimut von Nord (y-Achse als Nord im Plot)
    _bgx = np.sin(_inc) * np.cos(_azi)
    _bgy = np.sin(_inc) * np.sin(_azi)
    _bgz = np.cos(_inc)
    _BR = (_bgx * (_M[0, 0] * _bgx + _M[0, 1] * _bgy + _M[0, 2] * _bgz)
           + _bgy * (_M[1, 0] * _bgx + _M[1, 1] * _bgy + _M[1, 2] * _bgz)
           + _bgz * (_M[2, 0] * _bgx + _M[2, 1] * _bgy + _M[2, 2] * _bgz))
    _BR = np.where(_mask, _BR, np.nan)
    fig_radiation.add_trace(
        go.Contour(
            x=_xx, y=_xx, z=np.sign(_BR),
            colorscale=[[0.0, "#3b6ea5"], [0.5, "#f5f2ec"], [1.0, "#b3462f"]],
            contours=dict(start=-1, end=1, size=1), line_width=0.5,
            showscale=False,
        ),
        row=1, col=2,
    )
    fig_radiation.add_shape(type="circle", x0=-1, y0=-1, x1=1, y1=1,
                            line=dict(color="black", width=2), row=1, col=2)
    fig_radiation.update_xaxes(visible=False, scaleanchor="y", row=1, col=2)
    fig_radiation.update_yaxes(visible=False, row=1, col=2)
    fig_radiation.update_scenes(aspectmode="data",
                                xaxis_visible=False, yaxis_visible=False,
                                zaxis_visible=False)
    pubfig(fig_radiation,
           "Abb. 1 — Abstrahlmuster des Momententensors (rot: Kompression, blau: Dilatation)",
           height=520)

    mo.vstack([
        mo.hstack([rad_strike, rad_dip, rad_rake], justify="start", gap=2),
        mo.hstack([rad_iso, rad_clvd], justify="start", gap=2),
        mo.ui.plotly(fig_radiation),
        mo.md(
            "*ISO- und CLVD-Anteile verändern die Knotenlinien des Musters — genau die "
            "Komponenten, die bei lückenhafter azimutaler Abdeckung schlecht bestimmt "
            "sind (§ 5).*"
        ),
    ])
    return (fig_radiation,)


@app.cell
def _(mo):
    mo.md(r"""
    ## § 2 — Bilineare Struktur des Vorwärtsproblems

    Mit dem Beobachtungskernel
    $\Gamma_{n,ij}(\mathbf x_r, t;\mathbf x_0,\phi_{\mathrm{med}}) := \partial_{\xi_j} G_{ni}\big|_{\phi_{\mathrm{med}}}$,
    der Voigt-Reduktion $\mathbf m = (m_1,\dots,m_6)^\top$ und einer Quellzeitfunktion $s(t)$
    ist jede Station **linear in $\mathbf m$**:

    $$
    d_r(t) \;=\; \sum_{a=1}^{6} \bigl(g_{r,a}(\,\cdot\,;\mathbf x_0,\phi_{\mathrm{med}}) * s\bigr)(t)\; m_a \;+\; \varepsilon_r(t),
    $$

    während $(\mathbf x_0, \phi_{\mathrm{med}}) \mapsto g_{r,a}$ **nichtlinear** ist
    (*Proposition 2.1*). Klassisch: bei bekanntem Medium ist MT-Inversion ein lineares
    Kleinste-Quadrate-Problem; die gemeinsame Quell-Medium-Bestimmung bleibt nichtlinear und
    schlecht gestellt.

    Die Demo unten macht die Linearität greifbar: die Wellenform an jeder Station ist eine
    **Superposition** der sechs Elementar-Antworten $g_{r,a}*s$, gewichtet mit $m_a$ — hier mit
    synthetischen Ricker-Kernen und Amplituden aus dem Abstrahlmuster von Abb. 1.
    """)
    return


@app.cell
def _(mo):
    bil_strike = mo.ui.slider(0, 360, value=30, step=5, label="Streichen φ [°]")
    bil_dip = mo.ui.slider(0, 90, value=60, step=5, label="Fallen δ [°]")
    bil_rake = mo.ui.slider(-180, 180, value=-90, step=5, label="Rake λ [°]")
    bil_depth = mo.ui.slider(2.0, 15.0, value=6.0, step=0.5,
                             label="Quelltiefe z₀ [km] (nichtlinear!)")
    return bil_depth, bil_dip, bil_rake, bil_strike


@app.cell
def _(
    bil_depth,
    bil_dip,
    bil_rake,
    bil_strike,
    go,
    mo,
    mt_from_sdr,
    np,
    pubfig,
):
    _rng = np.random.default_rng(7)
    _n_st = 6
    _az = np.deg2rad(np.linspace(0, 300, _n_st))          # Stationsazimute
    _dist = _rng.uniform(20, 60, _n_st)                    # Epizentraldistanz [km]
    _vp = 5.8                                              # km/s
    _z0 = bil_depth.value
    _hyp = np.sqrt(_dist ** 2 + _z0 ** 2)                  # Hypozentraldistanz
    _take = np.arctan2(_dist, _z0)                         # Abstrahl-/Takeoff-Winkel

    _M = mt_from_sdr(bil_strike.value, bil_dip.value, bil_rake.value)
    # Richtungsvektor Quelle→Station (NED: x=N, y=E, z=unten -> nach oben = -z)
    _gx = np.sin(_take) * np.cos(_az)
    _gy = np.sin(_take) * np.sin(_az)
    _gz = -np.cos(_take)
    _amp = (_gx * (_M[0, 0] * _gx + _M[0, 1] * _gy + _M[0, 2] * _gz)
            + _gy * (_M[1, 0] * _gx + _M[1, 1] * _gy + _M[1, 2] * _gz)
            + _gz * (_M[2, 0] * _gx + _M[2, 1] * _gy + _M[2, 2] * _gz))
    _amp = _amp / (_hyp / _hyp.min())                      # geometrische Dämpfung

    _t = np.linspace(0, 25, 1200)

    def _ricker(t, t0, f0=1.2):
        a = (np.pi * f0 * (t - t0)) ** 2
        return (1 - 2 * a) * np.exp(-a)

    fig_bilinear = go.Figure()
    _off = 2.4
    for _r in range(_n_st):
        _tp = _hyp[_r] / _vp + 1.5
        _w = _amp[_r] * _ricker(_t, _tp) + 0.05 * _rng.standard_normal(_t.size)
        fig_bilinear.add_trace(go.Scatter(
            x=_t, y=_w + _off * _r, mode="lines",
            line=dict(width=1.4, color="#2b2b2b"),
            name=f"St {_r+1} · Az {np.rad2deg(_az[_r]):.0f}°",
        ))
        fig_bilinear.add_annotation(
            x=0.4, y=_off * _r + 0.65,
            text=f"St {_r+1} — Az {np.rad2deg(_az[_r]):.0f}°, R={_dist[_r]:.0f} km, "
                 f"R_P={_amp[_r]:+.2f}",
            showarrow=False, font=dict(size=12), xanchor="left",
        )
    fig_bilinear.update_layout(showlegend=False,
                               xaxis_title="Zeit t [s]",
                               yaxis=dict(visible=False))
    pubfig(fig_bilinear,
           "Abb. 2 — d_r(t) = Σₐ (g_{r,a}∗s)(t)·mₐ: Amplituden linear in M, "
           "Laufzeiten nichtlinear in (x₀, φ_med)", height=520)

    mo.vstack([
        mo.hstack([bil_strike, bil_dip, bil_rake, bil_depth], justify="start", gap=2),
        mo.ui.plotly(fig_bilinear),
        mo.md(
            "*Mechanismus-Regler → nur die **Amplituden** ändern sich (Linearität in "
            "$\\mathbf m$). Tiefen-Regler → **Laufzeiten und Winkel** ändern sich "
            "(Nichtlinearität in $\\mathbf x_0$): die bilineare Struktur von Prop. 2.1.*"
        ),
    ])
    return (fig_bilinear,)


@app.cell
def _(mo):
    mo.md(r"""
    ## § 3 — Zwei Graphen, nicht einer

    **Korrektur 2.** Der ursprüngliche Entwurf vermengte zwei Objekte, die getrennt gehören
    (*Definition 5.1, Remark 5.1*):

    - **Geometrischer Stationsgraph** $\mathcal G_{\mathrm{geo}}$ — Kanten a priori fixiert
      durch Geometrie und Nominal-Medium (Distanz, Azimut, prädizierter Moveout).
      → **Träger des Message Passing.**
    - **Kovarianz-/Kohärenzgraph** $\mathcal G_{\mathrm{cov}}$ — Kantengewichte a posteriori
      aus den Daten, $C_{ij}(f,t) = \tfrac1M \sum_m u_{m,i}(f)\,\overline{u_{m,j}(f)}$.
      → hängt von Quelle und Medium ab, also **zirkulär**: er ist eine **Beobachtung**
      (Kanten-/Knotenmerkmal), **kein** fester Operator. Sonst ko-adaptieren Operator und
      Schätzung ans Rauschen.

    **Symmetrien** (*Remark 5.2*): das Message-Passing-Backbone muss permutations-**äquivariant**
    sein, das Pooling zum globalen Summary $\mathbf z$ permutations-**invariant** — beides,
    auf verschiedenen Stufen.

    > In **GraphEQ** entspricht das exakt der Implementierung: `features/geometry.py`
    > (Kantenmerkmal `geodesic` → $\mathcal G_{\mathrm{geo}}$) und `features/coherence.py`
    > (`coherence_cc` → $\mathcal G_{\mathrm{cov}}$ als *Feature*), Aggregation via
    > `scatter_mean/max` (äquivariant), Graph-Readout mean+max (invariant).
    """)
    return


@app.cell
def _(mo):
    gr_nst = mo.ui.slider(5, 25, value=12, step=1, label="Anzahl Stationen N_s")
    gr_snr = mo.ui.slider(0.0, 2.0, value=0.6, step=0.1,
                          label="Rauschpegel im Kohärenzgraphen")
    gr_seed = mo.ui.slider(0, 20, value=3, step=1, label="Geometrie-Seed")
    return gr_nst, gr_seed, gr_snr


@app.cell
def _(go, gr_nst, gr_seed, gr_snr, make_subplots, mo, np, pubfig):
    _rng = np.random.default_rng(int(gr_seed.value))
    _N = int(gr_nst.value)
    _pos = _rng.uniform(-1, 1, size=(_N, 2))
    _src = np.array([0.15, -0.1])                          # latente Quelle
    _d_src = np.linalg.norm(_pos - _src, axis=1)

    # G_geo: k-nächste Nachbarn nach Distanz
    _D = np.linalg.norm(_pos[:, None, :] - _pos[None, :, :], axis=-1)
    _k = min(4, _N - 1)
    _geo_edges = set()
    for _i in range(_N):
        for _j in np.argsort(_D[_i])[1:_k + 1]:
            _geo_edges.add((min(_i, int(_j)), max(_i, int(_j))))

    # G_cov: Kohärenz ~ ähnliche Quelldistanz (gleiche Wellenfront) + Rauschen
    _coh = np.exp(-((_d_src[:, None] - _d_src[None, :]) ** 2) / 0.05)
    _coh += gr_snr.value * _rng.uniform(0, 1, size=(_N, _N))
    _coh = 0.5 * (_coh + _coh.T)
    np.fill_diagonal(_coh, 0.0)
    _thr = np.quantile(_coh[np.triu_indices(_N, 1)], 0.75)

    fig_graphs = make_subplots(
        rows=1, cols=2,
        subplot_titles=("𝒢_geo — fest, quellunabhängig (Message-Passing-Träger)",
                        "𝒢_cov — datenabhängig, zirkulär (→ nur Feature)"),
        horizontal_spacing=0.08,
    )
    for (_i, _j) in _geo_edges:
        fig_graphs.add_trace(go.Scatter(
            x=[_pos[_i, 0], _pos[_j, 0]], y=[_pos[_i, 1], _pos[_j, 1]],
            mode="lines", line=dict(color="#9aa3ad", width=1.2),
            showlegend=False, hoverinfo="skip"), row=1, col=1)
    for _i in range(_N):
        for _j in range(_i + 1, _N):
            if _coh[_i, _j] > _thr:
                fig_graphs.add_trace(go.Scatter(
                    x=[_pos[_i, 0], _pos[_j, 0]], y=[_pos[_i, 1], _pos[_j, 1]],
                    mode="lines",
                    line=dict(color="#b3462f", width=0.5 + 3.0 * _coh[_i, _j]),
                    opacity=0.55, showlegend=False, hoverinfo="skip"), row=1, col=2)
    for _c in (1, 2):
        fig_graphs.add_trace(go.Scatter(
            x=_pos[:, 0], y=_pos[:, 1], mode="markers+text",
            text=[f"{_i+1}" for _i in range(_N)], textposition="top center",
            marker=dict(size=13, color="#20313f", symbol="triangle-up"),
            showlegend=False), row=1, col=_c)
        fig_graphs.add_trace(go.Scatter(
            x=[_src[0]], y=[_src[1]], mode="markers",
            marker=dict(size=15, color="#e2a72e", symbol="star"),
            name="latente Quelle", showlegend=(_c == 1)), row=1, col=_c)
    fig_graphs.update_xaxes(visible=False)
    fig_graphs.update_yaxes(visible=False, scaleanchor="x")
    pubfig(fig_graphs, "Abb. 3 — Geometrischer Graph vs. Kohärenzgraph", height=470)

    mo.vstack([
        mo.hstack([gr_nst, gr_snr, gr_seed], justify="start", gap=2),
        mo.ui.plotly(fig_graphs),
        mo.md("*Mehr Rauschen → 𝒢_cov degeneriert und würde als fester "
              "Propagations-Graph Rauschstruktur in den Operator einbauen; als "
              "**Beobachtungsfeature** bleibt er informativ, ohne die Inferenz "
              "zirkulär zu machen.*"),
    ])
    return (fig_graphs,)


@app.cell
def _(mo):
    mo.md(r"""
    ## § 4 — Message Passing = Quadratur des Integraloperators

    Integraloperatoren $(\mathcal K v)(\mathbf x) = \int_\Omega \kappa(\mathbf x,\boldsymbol\xi)\,v(\boldsymbol\xi)\,d\boldsymbol\xi$
    werden auf dem Graphen zu

    $$
    (\mathcal K_{\mathcal G} v)_r \;=\; \sum_{s\in\mathcal N(r)} w_{rs}\,
    \kappa_{\boldsymbol\theta}(\mathbf h_r, \mathbf h_s, \mathbf e_{rs})\, v_s,
    $$

    also **Message Passing mit lernbarem Kernel und Quadraturgewichten** — nicht bloß
    heuristische Merkmalsaggregation. **Korrektur 3:** Die Monte-Carlo-Konvergenz
    $\mathcal O(|\mathcal N(r)|^{-1/2})$ (RMSE) gilt nur unter **Annahme 6.1**
    (mollifizierter / bandbegrenzter Kernel $\kappa^{(\eta)} = \kappa * \psi_\eta$), denn der
    physikalische Kernel $\partial_\xi G$ ist **singulär** — für ihn divergiert die
    Schätzer-Varianz und die naive Rate gilt nicht.

    *Remark 6.1:* Konvergiert wird gegen $\mathcal K^{(\eta)}$, nicht gegen $\mathcal K$ —
    kein Graph-Operator repräsentiert Ausbreitung oberhalb des aufgelösten Bandes. Auswege:
    Multiskalen-Nachbarschaften, singuläre Basisfunktionen, oder der **Residual-Operator**
    $G_{\mathrm{eff}} = G_{\mathrm{physics}} + \Delta G_{\boldsymbol\theta}$ (§ 7).

    **Numerisches Experiment** (unten, live berechnet): MC-Quadratur von
    $\int_\Omega \kappa(\mathbf x_0,\boldsymbol\xi)\,v(\boldsymbol\xi)\,d\boldsymbol\xi$ über
    $\Omega=[-1,1]^3$ für (a) glatten Kernel, (b) singulären Kernel
    $\cos(kr)/r^2$ (Nahfeld-Charakter von $\partial_\xi G$), (c) dessen Mollifizierung
    $\cos(kr)/(r^2+\eta^2)$.

    **Korrektur 4 (FNO vs. Graph):** Translationsinvariante Fourier-Operatoren gehören an die
    **Zeitachse** (regulär, translationsinvariant — Propagatoren sind dort frequenzabhängige
    Multiplikatoren), nicht an die irreguläre Stationsgeometrie. In GraphEQ: 1-D-CNN/WST-Encoder
    entlang der Zeit, Graph-Operator über die Stationen.
    """)
    return


@app.cell
def _(mo):
    quad_eta = mo.ui.slider(0.02, 0.5, value=0.12, step=0.02,
                            label="Mollifier-Breite η (≙ Bandbegrenzung)")
    quad_k = mo.ui.slider(1.0, 12.0, value=6.0, step=1.0, label="Wellenzahl k")
    return quad_eta, quad_k


@app.cell
def _(go, mo, np, pubfig, quad_eta, quad_k):
    _rng = np.random.default_rng(0)
    _eta = float(quad_eta.value)
    _k = float(quad_k.value)
    _x0 = np.array([0.35, -0.2, 0.1])

    def _v(xi):                                   # glattes Testfeld v(ξ)
        return np.cos(1.7 * xi[:, 0]) * np.exp(-0.4 * (xi[:, 1] ** 2 + xi[:, 2] ** 2))

    def _kern(xi, mode):
        r = np.linalg.norm(xi - _x0, axis=1)
        if mode == "glatt":
            return np.cos(_k * r) * np.exp(-r ** 2)
        if mode == "singulär (∂G-artig)":
            return np.cos(_k * r) / np.maximum(r, 1e-9) ** 2
        return np.cos(_k * r) / (r ** 2 + _eta ** 2)          # mollifiziert

    # Referenzwerte mit sehr großem N (für singulär: nur nominell)
    _Nref = 400_000
    _xiref = _rng.uniform(-1, 1, size=(_Nref, 3))
    _vol = 8.0
    _ref = {m: _vol * np.mean(_kern(_xiref, m) * _v(_xiref))
            for m in ("glatt", "singulär (∂G-artig)", "mollifiziert κ^(η)")}

    _Ns = np.array([4, 8, 16, 32, 64, 128, 256, 512])
    _trials = 300
    fig_quad = go.Figure()
    _colors = {"glatt": "#20313f", "singulär (∂G-artig)": "#b3462f",
               "mollifiziert κ^(η)": "#3b6ea5"}
    for _mode, _col in _colors.items():
        _rmse = []
        for _N in _Ns:
            _est = np.empty(_trials)
            for _tr in range(_trials):
                _xi = _rng.uniform(-1, 1, size=(_N, 3))
                _est[_tr] = _vol * np.mean(_kern(_xi, _mode) * _v(_xi))
            _rmse.append(np.sqrt(np.mean((_est - _ref[_mode]) ** 2)))
        fig_quad.add_trace(go.Scatter(
            x=_Ns, y=_rmse, mode="lines+markers", name=_mode,
            line=dict(color=_col, width=2.2)))
    # Referenzgerade N^{-1/2}
    _c0 = fig_quad.data[0].y[0] * np.sqrt(_Ns[0])
    fig_quad.add_trace(go.Scatter(
        x=_Ns, y=_c0 / np.sqrt(_Ns), mode="lines", name="∝ |𝒩(r)|^(−1/2)",
        line=dict(color="#888", dash="dash", width=1.5)))
    fig_quad.update_xaxes(type="log", title="Nachbarschaftsgröße |𝒩(r)|")
    fig_quad.update_yaxes(type="log", title="RMSE der Graph-Quadratur")
    pubfig(fig_quad,
           "Abb. 4 — Prop. 6.1: MC-Konvergenz nur im regularisierten Regime "
           "(κ^(η)); der singuläre ∂G-Kernel hat divergente Varianz", height=500)

    mo.vstack([
        mo.hstack([quad_eta, quad_k], justify="start", gap=2),
        mo.ui.plotly(fig_quad),
        mo.md("*Kleineres η → höhere Bandbreite, aber größere Varianzkonstante: der "
              "Preis der Auflösung. Genau deshalb sind Multiskalen-Architekturen und "
              "der Residual-Operator **notwendig**, nicht optional (Remark 6.1).*"),
    ])
    return (fig_quad,)


@app.cell
def _(mo):
    mo.md(r"""
    ## § 5 — Identifizierbarkeit: der lineare Kern $A_{\phi,x_0}$

    Bei bekanntem Medium ist $\mathbf m \mapsto \mathbf d$ linear mit Operator
    $A_{\phi,x_0}: \mathbb R^6 \to \mathcal H_{\mathcal D}$. Die Auflösbarkeit hängt an den
    **Singulärwerten** von $A$. *Proposition 6.1:* bei lückenhafter azimutaler Abdeckung wird
    $A$ schlecht konditioniert; die kleinen Singulärwerte korrespondieren mit den schlecht
    bestimmten Linearkombinationen — typischerweise **CLVD- und ISO-Anteile**.

    Unten: Stationen auf einem Ring mit einstellbarer **azimutaler Lücke**; $A$ wird aus den
    P-Abstrahlkoeffizienten aufgebaut, dazu die Posterior-Standardabweichungen
    $\operatorname{diag}\bigl((A^\top A/\sigma^2 + \tau^{-2} I)^{-1}\bigr)^{1/2}$
    (Gauß-Priori, Gl. 15: *Datenterm = Likelihood*).
    """)
    return


@app.cell
def _(mo):
    gap_slider = mo.ui.slider(0, 300, value=120, step=10,
                              label="Azimutale Lücke [°]")
    gap_nst = mo.ui.slider(6, 30, value=14, step=1, label="Stationen N_s")
    gap_noise = mo.ui.slider(0.02, 0.5, value=0.1, step=0.02,
                             label="Rauschpegel σ")
    return gap_noise, gap_nst, gap_slider


@app.cell
def _(gap_noise, gap_nst, gap_slider, go, make_subplots, mo, np, pubfig):
    _N = int(gap_nst.value)
    _gap = np.deg2rad(gap_slider.value)
    _sig = float(gap_noise.value)
    _tau = 1.0
    _az = np.linspace(0, 2 * np.pi - _gap, _N, endpoint=True)
    _take = np.deg2rad(35.0)                                # fester Takeoff-Winkel

    _gx = np.sin(_take) * np.cos(_az)
    _gy = np.sin(_take) * np.sin(_az)
    _gz = -np.cos(_take) * np.ones_like(_az)

    # Design-Matrix A: A[r, a] = ∂(γᵀMγ)/∂m_a, Voigt m = (m11,m22,m33,√2·m12,√2·m13,√2·m23)
    _A = np.stack([
        _gx * _gx, _gy * _gy, _gz * _gz,
        np.sqrt(2) * _gx * _gy, np.sqrt(2) * _gx * _gz, np.sqrt(2) * _gy * _gz,
    ], axis=1)

    _sv = np.linalg.svd(_A, compute_uv=False)
    _post_cov = np.linalg.inv(_A.T @ _A / _sig ** 2 + np.eye(6) / _tau ** 2)
    _post_std = np.sqrt(np.diag(_post_cov))
    _labels = ["m₁₁", "m₂₂", "m₃₃", "m₁₂", "m₁₃", "m₂₃"]

    fig_gap = make_subplots(
        rows=1, cols=3, column_widths=[0.28, 0.36, 0.36],
        subplot_titles=("Stationsgeometrie",
                        "Singulärwerte von A",
                        "Posterior-Streuung je MT-Komponente"),
        specs=[[{"type": "scatter"}, {"type": "scatter"}, {"type": "bar"}]],
        horizontal_spacing=0.08,
    )
    fig_gap.add_trace(go.Scatter(
        x=np.cos(_az), y=np.sin(_az), mode="markers",
        marker=dict(size=11, symbol="triangle-up", color="#20313f"),
        showlegend=False), row=1, col=1)
    fig_gap.add_trace(go.Scatter(
        x=[0], y=[0], mode="markers",
        marker=dict(size=14, symbol="star", color="#e2a72e"),
        showlegend=False), row=1, col=1)
    fig_gap.update_xaxes(visible=False, range=[-1.3, 1.3], row=1, col=1)
    fig_gap.update_yaxes(visible=False, range=[-1.3, 1.3],
                         scaleanchor="x", row=1, col=1)

    fig_gap.add_trace(go.Scatter(
        x=np.arange(1, 7), y=_sv, mode="lines+markers",
        line=dict(color="#b3462f", width=2.2), showlegend=False), row=1, col=2)
    fig_gap.update_yaxes(type="log", title="σᵢ(A)", row=1, col=2)
    fig_gap.update_xaxes(title="Index i", dtick=1, row=1, col=2)

    fig_gap.add_trace(go.Bar(
        x=_labels, y=_post_std, marker_color="#3b6ea5", showlegend=False),
        row=1, col=3)
    fig_gap.update_yaxes(title="posterior std", row=1, col=3)

    pubfig(fig_gap,
           f"Abb. 5 — Azimutale Lücke {gap_slider.value}°: "
           f"cond(A) = {_sv[0]/_sv[-1]:.1f}", height=430)

    mo.vstack([
        mo.hstack([gap_slider, gap_nst, gap_noise], justify="start", gap=2),
        mo.ui.plotly(fig_gap),
        mo.md(
            "*Lücke aufziehen → kleinste Singulärwerte fallen, die Posterior-Streuung "
            "der zugehörigen Komponenten explodiert. **Prop. 6.2:** existiert eine "
            "nichttriviale Menge {ϑ : ℱ(ϑ,φ) ≈ d}, ist der wahre Posterior breit oder "
            "multimodal — ein deterministischer Schätzer mittelt die Moden und ist "
            "systematisch verzerrt. Die probabilistische Formulierung ist damit "
            "**notwendig, nicht optional**.*"
        ),
    ])
    return (fig_gap,)


@app.cell
def _(mo):
    mo.md(r"""
    ## § 6 — Warum der inverse Operator eine Verteilung ist

    Strukturelle Mehrdeutigkeiten (§ 6.2 der Formalisierung):

    - **Tiefe ↔ Mechanismus** — bei flachen Quellen koppeln Tiefe und ISO/CLVD-Anteile,
    - **Quellzeit ↔ Dämpfung** — $s(t)$ und $Q$ erzeugen ähnliche spektrale Abfälle,
    - **Quelle ↔ Medium** — $G_{\mathrm{true}} \neq G_{\mathrm{nominal}}$ wird durch einen
      modifizierten Momententensor teilkompensiert.

    Der mathematisch korrekte inverse Gegenstand ist daher der **bedingte Operator**

    $$
    \mathcal F^\dagger : \mathcal H_{\mathcal D} \to \mathcal P(\Theta), \qquad
    \mathcal F^\dagger(d) = p(\vartheta \mid d),
    $$

    kein Punktschätzer. Unten ein ehrlicher Grid-Posterior eines Spielzeug-Vorwärtsmodells
    mit Tiefe–ISO-Degeneration: der **Posterior-Mittelwert** (Kreuz) liegt zwischen den Moden —
    in einer Region, der **keine physikalische Quelle** entspricht.
    """)
    return


@app.cell
def _(mo):
    post_noise = mo.ui.slider(0.05, 0.6, value=0.18, step=0.01,
                              label="Rauschpegel σ (Likelihood-Breite)")
    post_deg = mo.ui.slider(0.0, 1.0, value=0.75, step=0.05,
                            label="Stärke der Tiefe–ISO-Kopplung")
    return post_deg, post_noise


@app.cell
def _(go, mo, np, post_deg, post_noise, pubfig):
    _sig = float(post_noise.value)
    _c = float(post_deg.value)
    _z = np.linspace(0, 10, 220)             # Tiefe [km]
    _i = np.linspace(-1, 1, 220)             # ISO-Anteil
    _Z, _I = np.meshgrid(_z, _i, indexing="ij")

    # Spielzeug-Vorwärtsmodell mit gekrümmter Degenerationsrichtung:
    _f1 = np.cos(0.9 * _Z) + _c * _I ** 2 * 2.0
    _f2 = 0.35 * _Z - _c * 1.8 * _I
    _z_true, _i_true = 3.2, 0.35
    _d1 = np.cos(0.9 * _z_true) + _c * _i_true ** 2 * 2.0
    _d2 = 0.35 * _z_true - _c * 1.8 * _i_true
    _nll = ((_f1 - _d1) ** 2 + (_f2 - _d2) ** 2) / (2 * _sig ** 2)
    _post = np.exp(-(_nll - _nll.min()))
    _post /= _post.sum()

    _mean_z = float((_post * _Z).sum())
    _mean_i = float((_post * _I).sum())

    fig_post = go.Figure()
    fig_post.add_trace(go.Contour(
        x=_i, y=_z, z=_post, colorscale="Blues", ncontours=24,
        colorbar=dict(title="p(ϑ|d)", len=0.8)))
    fig_post.add_trace(go.Scatter(
        x=[_i_true], y=[_z_true], mode="markers", name="wahre Quelle ϑ*",
        marker=dict(symbol="star", size=16, color="#e2a72e",
                    line=dict(color="black", width=1))))
    fig_post.add_trace(go.Scatter(
        x=[_mean_i], y=[_mean_z], mode="markers", name="Posterior-Mittel (Punktschätzer)",
        marker=dict(symbol="x", size=14, color="#b3462f", line=dict(width=3))))
    fig_post.update_xaxes(title="ISO-Anteil")
    fig_post.update_yaxes(title="Tiefe z₀ [km]", autorange="reversed")
    fig_post.update_layout(legend=dict(x=0.02, y=0.02, xanchor="left",
                                       yanchor="bottom",
                                       bgcolor="rgba(255,255,255,0.7)"))
    pubfig(fig_post, "Abb. 6 — Multimodaler Posterior: der Mittelwert liegt "
                     "zwischen den Moden (Prop. 6.2)", height=520)

    mo.vstack([
        mo.hstack([post_noise, post_deg], justify="start", gap=2),
        mo.ui.plotly(fig_post),
        mo.md("*Physikalische Nebenbedingungen (z. B. tr M = 0) und informative Priori "
              "verkleinern den Träger des Posteriors, entfernen die Mehrdeutigkeit aber "
              "nicht vollständig — das Verteilungsmodell muss erhalten bleiben (§ 6.3).*"),
    ])
    return (fig_post,)


@app.cell
def _(mo):
    mo.md(r"""
    ## § 7 — Simulationsbasierte Inferenz als Lernziel

    **Neural Posterior Estimation.** Mit Simulator-Paaren
    $(\vartheta^{(n)}, d^{(n)}) \sim p(\vartheta)\,p(d\mid\vartheta)$ und bedingter Dichte
    $q_{\boldsymbol\theta}(\vartheta \mid d)$ (normalizing flow / Diffusions-Sampler /
    Mixture-Density-Kopf auf $\mathbf z = \mathrm{Enc}_{\boldsymbol\theta}(d)$):

    $$
    \boldsymbol\theta^\star = \arg\min_{\boldsymbol\theta}\;
    \mathbb E_{p(\vartheta, d)}\bigl[-\log q_{\boldsymbol\theta}(\vartheta \mid d)\bigr]
    \;=\; \arg\min_{\boldsymbol\theta}\;
    \mathbb E_{p(d)}\bigl[D_{\mathrm{KL}}\!\bigl(p(\vartheta\mid d)\,\|\,q_{\boldsymbol\theta}(\vartheta\mid d)\bigr)\bigr] + \mathrm{const}
    $$

    (*Prop. 5.1*: Konsistenz — bei genügend Kapazität konvergiert $q_{\boldsymbol\theta}$ gegen
    den wahren Posterior). **Amortisierung:** einmal trainieren, danach für jedes neue $d$
    sofort ein Posterior — ohne ereignisweises MCMC.

    **Gesamtziel** (jeder Term nur aktiv, wenn seine Eingaben existieren):

    $$
    \mathcal L \;=\; \underbrace{\mathcal L_{\mathrm{NPE}}}_{\text{Posterior}}
    \;+\; \lambda_{\mathrm{phys}}\,
    \underbrace{\mathbb E_{\hat\vartheta\sim q_{\boldsymbol\theta}}
    \bigl[\tfrac12\|d - \mathcal F(\hat\vartheta)\|^2_{C_\varepsilon^{-1}}\bigr]}_{\text{Forward-Konsistenz = Likelihood}}
    \;+\; \lambda_{\mathrm{PDE}}\,\underbrace{\|\mathcal R[\hat u, \hat f]\|^2}_{\text{nur falls } \hat u \text{ ausgegeben wird}}
    \;+\; \lambda_{\mathrm{graph}}\!\!\sum_{(r,s)\in E_{\mathrm{geo}}}\!\! w_{rs}\,\|\mathbf z_r - \mathbf z_s\|^2 .
    $$

    **Korrektur 5:** Der „Datenterm" ist kein Ad-hoc-Verlust, sondern die **Likelihood**
    (Gl. 15); Forward-Konsistenz und PDE-Residual sind likelihood-fundierte Regularisierer.

    ### Die Amortisierungslücke — wo die Universalitäts-These bricht (*Remark 7.1*)

    | Aufgabe | Latente Größe | Vorwärtsabbildung | Backbone-Eignung |
    |---|---|---|---|
    | Momententensor | endl. Vektor $(M, x_0, t_0)$ | linear in $M$, nichtlinear in $(x_0,\phi)$ | **stark** — amortisierte NPE adäquat |
    | Lokalisierung | $(x_0, t_0)$ | nichtlinear, moveout-getrieben | **stark** |
    | Relative Inversion | Parameterdifferenzen | nahezu linear | **stark** (paarweise Köpfe) |
    | Tremor / DLF(E) | kohärente Wellenfeld-Organisation | kovarianz-vermittelt | **moderat** — braucht $\mathcal G_{\mathrm{cov}}$ als Feature |
    | Tomographie | Geschwindigkeits-/Q-Feld | nichtlinear, PDE-beschränkt | **moderat** — PDE-Residual aktiv |
    | Full-Waveform-Inv. | hochdim. Feld | stark nichtlinear, cycle-skipping | **schwach** as-is — sequentielle NPE und/oder Residual-Operator |

    **Residual-Operator — der Hebel gegen die harten Fälle:**

    $$
    G_{\mathrm{eff}} \;=\; G_{\mathrm{physics}} \;+\; \Delta G_{\boldsymbol\theta}.
    $$

    $G_{\mathrm{physics}}$ trägt die analytische Singularität (löst § 4), und das Netz lernt
    nur den glatten Medium-Mismatch $G_{\mathrm{true}} - G_{\mathrm{nominal}}$ — ein weit
    kleineres Objekt (verkleinert die Amortisierungslücke). *Das gehört in die Theorie, nicht
    in eine Implementierungs-Fußnote.*

    > **GraphEQ-Einordnung:** Die aktuelle Codebasis realisiert das Framework für die
    > **Detektions-/Klassifikationsaufgabe** (Zeile „Tremor/DLF" der Tabelle): Encoder
    > (`wave`-CNN / WST) entlang der Zeitachse, `EdgeMessagePassing` auf
    > $\mathcal G_{\mathrm{geo}}$ mit `coherence_cc` als Kantenfeature, mean+max-Readout,
    > Köpfe `classify` / `p_onset` / `magnitude` — Letzterer bereits **heteroskedastisch**
    > (Gauß-NLL), also ein erster probabilistischer Kopf im Sinne von § 6. Ein
    > NPE-Flow-Kopf für die MT-Inversion ist über die Registry
    > (`@register("head", ...)` + `@register("loss", ...)`) als Erweiterung vorgesehen.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## § 8 — Anwendung: das trainierte GraphEQ-Netz

    Ablauf dieses Abschnitts:

    1. **Umgebung prüfen** — `torch` und das `grapheq`-Paket (aus dem Repo) importieren.
    2. **Checkpoint laden** — vortrainiertes `model.pt` (lokal oder vom Cluster kopiert).
    3. **Inferenz** — Ereignis-Graph aus `event_*.npz` bauen und durch das Netz schicken:
       Klassenwahrscheinlichkeiten (NOISE/VT/LF/DLF/HYBRID), P-Onset je Station, Magnitude
       mit Unsicherheit.

    Fehlt eine Komponente (kein Torch, kein Repo, kein Checkpoint), zeigt jede Zelle eine
    präzise Diagnose mit dem nächsten Schritt an, statt zu scheitern — das Notebook bleibt
    als Theorie-Präsentation voll lauffähig.
    """)
    return


@app.cell
def _(Path, cfg_device, cfg_repo, mo, sys):
    # --- Umgebung: torch + grapheq importieren --------------------------------
    env_msgs = []
    torch = None
    grapheq_ok = False
    device = "cpu"

    try:
        import torch  # noqa: F811
        _want = cfg_device.value
        if _want == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = _want
        _gpu = torch.cuda.get_device_name(0) if device == "cuda" else "—"
        env_msgs.append(f"✅ **torch {torch.__version__}** · Gerät: `{device}` "
                        f"(GPU: {_gpu})")
    except ImportError:
        env_msgs.append("❌ **torch fehlt** → `pip install torch` "
                        "(auf dem Cluster: passendes CUDA-Wheel).")

    _repo = Path(cfg_repo.value).expanduser()
    _src = _repo / "src"
    if _src.exists() and str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

    CLASSES = ["NOISE", "VT", "LF", "DLF", "HYBRID"]        # Fallback
    build_graph = SeismoGraphDataset = SeismoGNN = None
    if torch is not None:
        try:
            from grapheq.data.schema import CLASSES as _CLS   # type: ignore
            from grapheq.data.io import (                     # type: ignore
                build_graph as _bg, SeismoGraphDataset as _ds,
            )
            from grapheq.models.gnn import SeismoGNN as _gnn  # type: ignore
            CLASSES, build_graph, SeismoGraphDataset, SeismoGNN = _CLS, _bg, _ds, _gnn
            grapheq_ok = True
            env_msgs.append(f"✅ **grapheq** importiert aus `{_repo}` · "
                            f"Klassen: {list(CLASSES)}")
        except Exception as _e:
            env_msgs.append(
                f"⚠️ **grapheq nicht importierbar** ({type(_e).__name__}: {_e}).\n\n"
                f"```bash\ngit clone https://github.com/laumanpa/GraphEQ {_repo}\n"
                f"pip install -e '{_repo}[viz]'\n```"
            )
    mo.md("### Umgebungs-Check\n\n" + "\n\n".join(env_msgs))
    return CLASSES, SeismoGNN, build_graph, device, grapheq_ok, torch


@app.cell
def _(Path, SeismoGNN, cfg_ckpt, device, grapheq_ok, mo, torch):
    # --- Checkpoint laden (robust gegenüber verschiedenen Speicherformaten) ---
    model = None
    ckpt_info = "—"
    _lines = ["### Checkpoint laden"]
    _p = Path(cfg_ckpt.value).expanduser()

    if torch is None:
        _lines.append("⏸ Ohne `torch` kein Modell — siehe Umgebungs-Check.")
    elif not _p.exists():
        _lines.append(
            f"⏸ **Kein Checkpoint unter `{_p}`.** Zwei Wege zum trainierten Netz:\n\n"
            "1. **Vortrainiertes Netz kopieren** (z. B. vom Cluster):\n"
            "   ```bash\n   scp cluster:/scratch/$USER/grapheq/model.pt ./GraphEQ/model.pt\n   ```\n"
            "2. **Selbst trainieren** — lokal oder per SLURM (§ 9):\n"
            "   ```bash\n   python scripts/train.py --config configs/default.yaml --epochs 60\n   ```"
        )
    else:
        try:
            _ck = torch.load(_p, map_location=device, weights_only=False)
            if isinstance(_ck, torch.nn.Module):
                model = _ck
                ckpt_info = "vollständiges nn.Module"
            elif isinstance(_ck, dict):
                _state = None
                for _key in ("model_state", "state_dict", "model", "model_state_dict"):
                    if _key in _ck and hasattr(_ck[_key], "keys"):
                        _state = _ck[_key]
                        break
                if _state is None and all(hasattr(v, "shape") for v in _ck.values()):
                    _state = _ck                      # nacktes state_dict
                if _state is not None and grapheq_ok and SeismoGNN is not None:
                    _mcfg = _ck.get("model_cfg", _ck.get("config", {}).get("model", {})) \
                        if isinstance(_ck.get("config", {}), dict) else {}
                    try:
                        model = SeismoGNN(**_mcfg) if _mcfg else SeismoGNN()
                        model.load_state_dict(_state, strict=False)
                        ckpt_info = (f"state_dict ({len(_state)} Tensoren)"
                                     + (f" + Konfig {list(_mcfg)[:4]}…" if _mcfg else ""))
                    except Exception as _e2:
                        _lines.append(
                            f"⚠️ `SeismoGNN`-Konstruktion fehlgeschlagen "
                            f"({type(_e2).__name__}: {_e2}). Bitte die Modell-"
                            f"Hyperparameter aus `configs/default.yaml` als "
                            f"`model_cfg` im Checkpoint mitspeichern oder hier "
                            f"explizit übergeben."
                        )
            if model is not None:
                model = model.to(device).eval()
                _n_par = sum(p.numel() for p in model.parameters())
                _lines.append(
                    f"✅ **Modell geladen:** `{_p.name}` · {ckpt_info} · "
                    f"{_n_par/1e6:.2f} M Parameter · Gerät `{device}`."
                )
        except Exception as _e:
            _lines.append(f"❌ Laden fehlgeschlagen ({type(_e).__name__}: {_e}).")
    mo.md("\n\n".join(_lines))
    return (model,)


@app.cell
def _(Path, cfg_data, glob, mo):
    _dd = Path(cfg_data.value).expanduser()
    event_files = sorted(glob.glob(str(_dd / "**" / "event_*.npz"), recursive=True))
    ev_select = mo.ui.dropdown(
        options={Path(f).name: f for f in event_files} or {"— keine gefunden —": ""},
        value=(Path(event_files[0]).name if event_files else "— keine gefunden —"),
        label=f"Ereignis ({len(event_files)} Dateien in {_dd})",
    )
    run_infer = mo.ui.run_button(label="▶ Inferenz ausführen")
    mo.hstack([ev_select, run_infer], justify="start", gap=2)
    return ev_select, run_infer


@app.cell
def _(
    CLASSES,
    build_graph,
    device,
    ev_select,
    go,
    grapheq_ok,
    make_subplots,
    mo,
    model,
    np,
    pubfig,
    run_infer,
    torch,
):
    fig_probs = None
    _out = []
    if not run_infer.value:
        _out.append(mo.md("*Ereignis wählen und **Inferenz ausführen** klicken. "
                          "Ohne Modell/Daten wird unten eine Demo-Vorhersage auf "
                          "synthetischem Rauschen gezeigt, sobald das Modell "
                          "verfügbar ist.*"))
    elif model is None:
        _out.append(mo.md("⏸ Kein geladenes Modell — erst § 8 abschließen."))
    elif not ev_select.value:
        _out.append(mo.md("⏸ Keine `event_*.npz` im Dataset-Verzeichnis gefunden — "
                          "Pfad in der Konfiguration prüfen oder Datensatz mit "
                          "`scripts/build_dataset.py` erzeugen."))
    else:
        try:
            _ev = np.load(ev_select.value, allow_pickle=True)
            _keys = list(_ev.keys())
            _g = None
            if grapheq_ok and build_graph is not None:
                try:
                    _g = build_graph(ev_select.value)     # übliche Signatur: Pfad
                except TypeError:
                    _g = build_graph(_ev)                 # alternativ: npz-Objekt
            with torch.no_grad():
                if isinstance(_g, dict):
                    _batch = {k: (v.to(device) if hasattr(v, "to") else v)
                              for k, v in _g.items()}
                    _res = model(_batch)
                else:
                    _res = model(_g)
            _logits = _res["logits"] if isinstance(_res, dict) else _res
            _probs = torch.softmax(_logits.float().squeeze(), dim=-1).cpu().numpy()

            fig_probs = make_subplots(
                rows=1, cols=2, column_widths=[0.45, 0.55],
                subplot_titles=("Klassen-Posterior q(Klasse | Graph)",
                                "P-Onset je Station (falls Kopf aktiv)"),
            )
            fig_probs.add_trace(go.Bar(
                x=list(CLASSES), y=_probs,
                marker_color=["#9aa3ad", "#b3462f", "#3b6ea5", "#20313f", "#e2a72e"],
                showlegend=False), row=1, col=1)
            fig_probs.update_yaxes(range=[0, 1], title="Wahrscheinlichkeit",
                                   row=1, col=1)
            _onset = _res.get("node_onset") if isinstance(_res, dict) else None
            if _onset is not None:
                _on = _onset.float().squeeze().cpu().numpy()
                fig_probs.add_trace(go.Bar(
                    x=[f"St {i+1}" for i in range(len(_on))], y=_on,
                    marker_color="#3b6ea5", showlegend=False), row=1, col=2)
                fig_probs.update_yaxes(title="P-Onset (Fensteranteil)", row=1, col=2)
            pubfig(fig_probs, f"Abb. 7 — GraphEQ-Vorhersage: "
                              f"{ev_select.selected_key}", height=440)
            _pred = CLASSES[int(np.argmax(_probs))]
            _mag = _res.get("mag_pred") if isinstance(_res, dict) else None
            _mlv = _res.get("mag_logvar") if isinstance(_res, dict) else None
            _magtxt = ""
            if _mag is not None:
                _m = float(_mag.float().squeeze().cpu())
                _s = (float(torch.exp(0.5 * _mlv.float().squeeze()).cpu())
                      if _mlv is not None else float("nan"))
                _magtxt = f" · **M = {_m:.2f} ± {_s:.2f}** (heteroskedastische NLL)"
            _out += [
                mo.md(f"**Klassifikation: `{_pred}`** "
                      f"(p = {_probs.max():.2f}){_magtxt} — npz-Felder: "
                      f"`{', '.join(_keys[:8])}…`"),
                mo.ui.plotly(fig_probs),
            ]
        except Exception as _e:
            _out.append(mo.md(
                f"❌ Inferenz fehlgeschlagen ({type(_e).__name__}: {_e}).\n\n"
                "Häufigste Ursache: die `build_graph`-Signatur bzw. das Batch-Format "
                "haben sich geändert — dann den Aufruf in dieser Zelle an "
                "`src/grapheq/data/io.py` anpassen (eine Zeile). Alternativ die "
                "fertige Pipeline nutzen: "
                "`python scripts/evaluate.py --config configs/evaluate.yaml "
                "--ckpt model.pt`."
            ))
    mo.vstack(_out)
    return (fig_probs,)


@app.cell
def _(mo, textwrap):
    slurm_script = textwrap.dedent(
        """\
        #!/bin/bash
        #SBATCH --job-name=grapheq_train
        #SBATCH --partition=gpu
        #SBATCH --gres=gpu:1
        #SBATCH --cpus-per-task=16
        #SBATCH --mem=64G
        #SBATCH --time=24:00:00
        #SBATCH --output=logs/%x_%j.out

        module load cuda/12.4 python/3.11          # an das Cluster anpassen
        source $HOME/venvs/grapheq/bin/activate

        REPO=$HOME/GraphEQ
        cd $REPO

        # 1) Datensatz in einem Schritt bauen (Noise-Pool, Synthetik, NOISE-Graphen)
        python scripts/build_dataset.py --config configs/build_dataset.yaml

        # 2) Training (Graph-Cache + parallele Graph-Erstellung nutzen)
        python scripts/train.py --config configs/default.yaml \\
            --epochs 60 --lr 3e-4
        #   configs/default.yaml:  device: cuda
        #                          dataset: {cache: true, num_workers: 12}
        #   Finale Läufe:          features: {edge: [geodesic, coherence_cc]}

        # 3) Evaluation
        python scripts/evaluate.py --config configs/evaluate.yaml \\
            --ckpt model.pt --target-fpr 0.05
        """
    )
    mo.vstack([
        mo.md(
            r"""
    ## § 9 — Betrieb auf dem HPC-Cluster (GPU)

    **Zwei gleichwertige Wege zum angewandten Netz:**

    **A — Vortrainiertes Netz laden** (empfohlen für die Präsentation): `model.pt` vom
    Cluster kopieren, Pfad oben in der Konfiguration setzen — § 8 lädt und wendet es an.
    Dieses Notebook läuft dann vollständig auf CPU.

    **B — Notebook direkt auf dem Cluster ausführen:** Marimo lässt sich headless auf einem
    GPU-Knoten starten und per SSH-Tunnel bedienen:

    ```bash
    # auf dem Login-Knoten: interaktiven GPU-Job anfordern
    srun --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=04:00:00 --pty bash

    # auf dem GPU-Knoten:
    source $HOME/venvs/grapheq/bin/activate
    GRAPHEQ_REPO=$HOME/GraphEQ GRAPHEQ_CKPT=$HOME/GraphEQ/model.pt \
    GRAPHEQ_DATA=/scratch/$USER/grapheq/dataset \
    marimo run grapheq_praesentation.py --host 0.0.0.0 --port 8765 --headless

    # lokal: Tunnel öffnen und http://localhost:8765 aufrufen
    ssh -L 8765:<gpu-node>:8765 cluster
    ```

    **Batch-Training per SLURM** (erzeugt den Checkpoint für Weg A):
    """
        ),
        mo.accordion({"📄 submit_train.slurm (anzeigen)":
                      mo.md(f"```bash\n{slurm_script}\n```")}),
        mo.download(data=slurm_script.encode(), filename="submit_train.slurm",
                    label="submit_train.slurm herunterladen"),
        mo.md(
            "*Performance-Hinweise aus dem Repo: `dataset.cache: true` macht den "
            "Graph-Aufbau zum Einmalaufwand; `num_workers: 12` skaliert den Erst-Build "
            "nahezu linear; die FFT-Kreuzkorrelation für `coherence_cc` ist "
            "$\\mathcal O(T\\log T)$ statt $\\mathcal O(T^2)$. Für die "
            "Modellentwicklung `edge: [geodesic]`, für finale Läufe "
            "`[geodesic, coherence_cc]`.*"
        ),
    ])
    return


@app.cell
def _(mo):
    export_fmt = mo.ui.multiselect(options=["pdf", "svg", "png", "html"],
                                   value=["pdf", "html"], label="Formate")
    export_btn = mo.ui.run_button(label="💾 Alle Abbildungen exportieren")
    mo.vstack([
        mo.md("## Export der Abbildungen\nInteraktiv → `html`; für die Publikation "
              "→ vektorbasiert `pdf`/`svg` (benötigt `pip install -U kaleido`). "
              "Ablage unter `./figures/`."),
        mo.hstack([export_fmt, export_btn], justify="start", gap=2),
    ])
    return export_btn, export_fmt


@app.cell
def _(
    Path,
    export_btn,
    export_fmt,
    fig_bilinear,
    fig_gap,
    fig_graphs,
    fig_post,
    fig_probs,
    fig_quad,
    fig_radiation,
    mo,
):
    _msg = "*Noch nichts exportiert.*"
    if export_btn.value:
        _figs = {
            "fig1_abstrahlmuster": fig_radiation,
            "fig2_bilinearitaet": fig_bilinear,
            "fig3_zwei_graphen": fig_graphs,
            "fig4_quadratur_konvergenz": fig_quad,
            "fig5_azimutale_luecke": fig_gap,
            "fig6_multimodaler_posterior": fig_post,
            "fig7_grapheq_vorhersage": fig_probs,
        }
        _dir = Path("figures")
        _dir.mkdir(exist_ok=True)
        _ok, _fail = [], []
        for _name, _fig in _figs.items():
            if _fig is None:
                continue
            for _fmt in export_fmt.value:
                _f = _dir / f"{_name}.{_fmt}"
                try:
                    if _fmt == "html":
                        _fig.write_html(_f, include_plotlyjs="cdn")
                    else:
                        _fig.write_image(_f, scale=3, width=1200, height=560)
                    _ok.append(_f.name)
                except Exception as _e:
                    _fail.append(f"{_f.name} ({type(_e).__name__})")
        _msg = f"✅ Exportiert: {', '.join(_ok) or '—'}"
        if _fail:
            _msg += (f"\n\n⚠️ Fehlgeschlagen: {', '.join(_fail)} — für PDF/SVG "
                     f"`pip install -U kaleido` ausführen.")
    mo.md(_msg)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Zusammenfassung — der formale Kern in sechs Punkten

    1. **$\partial_\xi G$, nicht $G$** — die Beobachtung koppelt an die Kernel-Ableitung;
       sie ist singulär, und diese Singularität trägt Last (Abb. 1, § 4).
    2. **Bilinearität** — linear in $\mathbf m$, nichtlinear in $(\mathbf x_0, \phi_{\mathrm{med}})$
       (Abb. 2).
    3. **Fourier an die Zeitachse, Graph an die Geometrie** — Translationsinvarianz nur dort
       annehmen, wo sie gilt; Message Passing ist konsistente Quadratur **im bandbegrenzten
       Regime** mit Rate $\mathcal O(|\mathcal N(r)|^{-1/2})$ (Abb. 4).
    4. **Zwei Graphen** — $\mathcal G_{\mathrm{geo}}$ trägt den Operator,
       $\mathcal G_{\mathrm{cov}}$ ist Beobachtung (Abb. 3); Äquivarianz im Backbone,
       Invarianz im Pooling.
    5. **Der inverse Operator ist eine Verteilung** — $d \mapsto p(\vartheta\mid d)$, per NPE
       konsistent lernbar; Datenterm = Likelihood, Physik als fundierte Regularisierung
       (Abb. 5, 6). Probabilistik ist **notwendig, nicht optional**.
    6. **Geltungsbereich ehrlich benannt** — die Struktur ist universell, die Praxis nicht:
       Amortisierungslücke und Residual-Operator $G_{\mathrm{eff}} = G_{\mathrm{phys}} +
       \Delta G_{\boldsymbol\theta}$ markieren die Grenze zwischen „ein Backbone" und
       „ein Backbone plus aufgabenspezifischer Maschinerie".

    $$
    \vartheta = (M, \mathbf x_0, t_0)\,[\,,\delta\phi_{\mathrm{med}}]
    \;\xrightleftharpoons[\;q_{\boldsymbol\theta}(\vartheta\mid d)\,\approx\,p(\vartheta\mid d)\;]{\;d = \mathcal F(\vartheta, \phi_{\mathrm{med}}) + \varepsilon\;}\;
    d
    $$

    **GraphEQ** implementiert dieses Framework heute für die Multi-Stations-Klassifikation
    vulkanischer Seismizität — und ist über seine Registry so gebaut, dass NPE-Köpfe für die
    Momententensor-Inversion die nächste, im Formalismus bereits angelegte Ausbaustufe sind.
    """)
    return


if __name__ == "__main__":
    app.run()
