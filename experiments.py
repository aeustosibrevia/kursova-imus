# -*- coding: utf-8 -*-
"""
Верифікація та дослідження імітаційної моделі залізничного сполучення
між трьома містами: тести верифікації, визначення перехідного періоду та
кількості прогонів, повний факторний експеримент 2^4 з регресійним аналізом
(критерії Кохрена, Стьюдента, Фішера), дослідження інтервалу руху.
"""
import json
import math
import os
import sys
from itertools import combinations, product

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from railway_sim import simulate, A, B, C, DEFAULT_PARAMS  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12,
                     "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
RES = {}

BASE_OD = DEFAULT_PARAMS["od_rates"]
LAM_TOTAL = sum(BASE_OD.values())


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)


# ============================================================= 1. ВЕРИФІКАЦІЯ
print("1. Верифікація")
# 1.1 Порівняння з аналітичним розв'язком (детермінований рух поїздів,
#     необмежена місткість та терплячість)
ideal = dict(p_incident=0.0, travel_sd={(A, B): 0.0, (B, C): 0.0},
             prep_min=25.0, prep_max=25.0, infinite_patience=True, capacity=100000)
v_analytic = []
for H in (60, 90, 120):
    r = simulate(headway=H, seed=11, **ideal)
    v_analytic.append(dict(
        H=H, W_theor=H / 2, W_sim=r["mean_wait"],
        N_theor=LAM_TOTAL * DEFAULT_PARAMS["t_run"], N_sim=r["arrived"],
        load_theor=(BASE_OD[(A, B)] + BASE_OD[(A, C)]) * H,
        delay=r["mean_delay"], punct=r["punctuality_pct"], lost=r["lost"]))
RES["v_analytic"] = v_analytic

# 1.2 Повністю детермінований режим - покрокова перевірка руху першого поїзда
import railway_sim as rs  # noqa: E402
sim = rs.RailwaySimulation(deterministic=True, headway=90, t_warmup=0, t_run=700)
log = []
_arr, _rdy, _dw, _dep = sim.on_arrive, sim.on_ready, sim.on_dwell_end, sim.depart_terminal


def w_arr(tid, st):
    tr = sim.trains[tid]
    if tid == 0:
        log.append(dict(t=sim.t, ev="Прибуття", st=rs.NAMES[st], load=tr.load,
                        alight=tr.onboard[st]))
    _arr(tid, st)


def w_dw(tid, st):
    if tid == 0:
        log.append(dict(t=sim.t, ev="Відправлення", st=rs.NAMES[st], load=sim.trains[tid].load))
    _dw(tid, st)


def w_rdy(tid, st):
    if tid == 0:
        log.append(dict(t=sim.t, ev="Готовність", st=rs.NAMES[st], load=sim.trains[tid].load))
    _rdy(tid, st)


def w_dep(term, tr, slot):
    _dep(term, tr, slot)
    if tr.tid == 0:
        log.append(dict(t=sim.t, ev="Відправлення", st=rs.NAMES[term.station], load=tr.load))


sim.on_arrive, sim.on_dwell_end, sim.on_ready, sim.depart_terminal = w_arr, w_dw, w_rdy, w_dep
sim.run()
RES["v_trace"] = log

# 1.3 Перевірка генератора вхідного потоку (A->B, λ = 1 пас./хв)
r = simulate(seed=5, trace=True, t_warmup=0, t_run=2880)
ia = np.array(r["trace"]["interarrivals"])
ks = stats.kstest(ia, "expon", args=(0, 1.0))
# критерій хі-квадрат
edges = np.array([0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, np.inf])
obs, _ = np.histogram(ia, bins=edges)
exp_p = np.diff(1 - np.exp(-edges))
exp_n = exp_p * len(ia)
chi2 = float(((obs - exp_n) ** 2 / exp_n).sum())
chi2_crit = float(stats.chi2.ppf(0.95, len(obs) - 1 - 1))
RES["v_stream"] = dict(n=len(ia), mean=float(ia.mean()), sd=float(ia.std(ddof=1)),
                       ks_D=float(ks.statistic), ks_p=float(ks.pvalue),
                       chi2=chi2, chi2_crit=chi2_crit, k=len(obs),
                       obs=obs.tolist(), exp=exp_n.round(1).tolist(),
                       edges=["0", "0,25", "0,5", "0,75", "1,0", "1,5", "2,0", "3,0", "∞"])
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(ia, bins=40, range=(0, 6), density=True, alpha=0.6, color="#4472C4",
        edgecolor="white", label="Імітація")
xx = np.linspace(0, 6, 200)
ax.plot(xx, np.exp(-xx), "r-", lw=2, label="Теоретична щільність f(τ) = λe^(-λτ), λ = 1")
ax.set_xlabel("Інтервал між надходженнями пасажирів τ, хв")
ax.set_ylabel("Щільність")
ax.legend()
save(fig, "fig_stream.png")

# Динаміка черг на станціях (дві доби)
tr = r["trace"]
t = np.array(tr["t"]) / 60
fig, ax = plt.subplots(figsize=(7.5, 4))
m = t <= 24
ax.plot(t[m], np.array(tr["queue_A"])[m], label="Станція A (напрямок A→C)")
ax.plot(t[m], np.array(tr["queue_B"])[m], label="Станція B (обидва напрямки)")
ax.plot(t[m], np.array(tr["queue_C"])[m], label="Станція C (напрямок C→A)")
ax.set_xlabel("Модельний час, год")
ax.set_ylabel("Кількість пасажирів у черзі, осіб")
ax.legend(loc="upper right", fontsize=10)
save(fig, "fig_queues.png")

# 1.4 Однофакторні прогони (логічна перевірка напрямку змін)
base = dict(demand=1.0, headway=90, capacity=450, p_incident=0.05)
variants = [
    ("Базовий варіант", {}),
    ("Збільшено пасажиропотік (k = 1,5)", dict(demand=1.5)),
    ("Зменшено інтервал руху (H = 60 хв)", dict(headway=60)),
    ("Збільшено інтервал руху (H = 120 хв)", dict(headway=120)),
    ("Зменшено місткість (Q = 300 місць)", dict(capacity=300)),
    ("Збільшено ймовірність збоїв (p = 0,20)", dict(p_incident=0.20)),
    ("Необмежена терплячість пасажирів", dict(infinite_patience=True)),
]
v_runs = []
for name, ch in variants:
    prm = dict(base)
    prm.update(ch)
    rr = [simulate(seed=s, **prm) for s in (21, 22, 23)]
    agg = {k: float(np.mean([x[k] for x in rr])) for k in
           ("arrived", "boarded", "lost", "loss_pct", "mean_wait", "mean_load_pct",
            "full_runs_pct", "mean_delay", "punctuality_pct", "fleet", "cancelled", "extra_runs")}
    agg["name"] = name
    agg["params"] = prm
    v_runs.append(agg)
RES["v_runs"] = v_runs

# ======================================================= 2. ПЕРЕХІДНИЙ ПЕРІОД
print("2. Перехідний період")
fig, ax = plt.subplots(figsize=(7.5, 4))
for s in range(1, 6):
    rr = simulate(seed=s, demand=1.25, headway=90, capacity=450, p_incident=0.06,
                  trace=True, t_warmup=0, t_run=4320)
    tt = np.array(rr["trace"]["t"]) / 60
    ax.plot(tt, rr["trace"]["cum_wait"], lw=1.2, label=f"Прогін {s}")
ax.axvline(24, color="k", ls="--", lw=1)
ax.text(24.5, 20, "кінець перехідного\nперіоду (24 год)", fontsize=10)
ax.set_xlabel("Модельний час, год")
ax.set_ylabel("Накопичене середнє очікування, хв")
ax.set_ylim(0, 70)
ax.legend(fontsize=9, ncol=3, loc="lower right")
save(fig, "fig_warmup.png")

# ==================================================== 3. КІЛЬКІСТЬ ПРОГОНІВ
print("3. Кількість прогонів")
center = dict(demand=1.25, headway=90, capacity=450, p_incident=0.06)
pilot = [simulate(seed=500 + s, **center) for s in range(10)]
pw = np.array([x["mean_wait"] for x in pilot])
pl = np.array([x["loss_pct"] for x in pilot])
eps_w = 0.01 * pw.mean()   # допустима похибка W - 1 % від середнього
eps_l = 0.25               # допустима похибка L - 0,25 відсоткового пункту
t10 = stats.t.ppf(0.975, 9)
n_req_w = (t10 * pw.std(ddof=1) / eps_w) ** 2
n_req_l = (t10 * pl.std(ddof=1) / eps_l) ** 2
RES["pilot"] = dict(W=pw.round(3).tolist(), L=pl.round(3).tolist(), W_mean=float(pw.mean()),
                    W_sd=float(pw.std(ddof=1)), L_mean=float(pl.mean()), L_sd=float(pl.std(ddof=1)),
                    eps_w=float(eps_w), t=float(t10), n_req_w=float(n_req_w),
                    eps_l=eps_l, n_req_l=float(n_req_l))
M_REP = max(3, int(math.ceil(max(n_req_w, n_req_l))))
RES["m_rep"] = M_REP
print("   повторів:", M_REP)

# ================================================= 4. ФАКТОРНИЙ ЕКСПЕРИМЕНТ
print("4. Факторний експеримент 2^4")
FACTORS = [
    ("x1", "Інтенсивність пасажиропотоку k", "demand", 1.0, 1.5, ""),
    ("x2", "Інтервал відправлення поїздів H", "headway", 60, 120, "хв"),
    ("x3", "Місткість поїзда Q", "capacity", 360, 540, "місць"),
    ("x4", "Імовірність позаштатної затримки p", "p_incident", 0.02, 0.10, ""),
]
RES["factors"] = [dict(code=f[0], name=f[1], key=f[2], lo=f[3], hi=f[4], unit=f[5],
                       x0=(f[3] + f[4]) / 2, dx=(f[4] - f[3]) / 2) for f in FACTORS]
K = 4
N = 2 ** K
X = np.array(list(product([-1, 1], repeat=K)))[:, ::-1]  # стандартний порядок: x1 змінюється найшвидше
terms = [()] + [c for r_ in range(1, K + 1) for c in combinations(range(K), r_)]
names = ["b0" if not tm else "b" + "".join(str(i + 1) for i in tm) for tm in terms]
Xfull = np.array([[np.prod(row[list(tm)]) if tm else 1 for tm in terms] for row in X])

RESP = [("mean_wait", "Середній час очікування пасажира", "хв"),
        ("loss_pct", "Частка втрачених пасажирів", "%"),
        ("mean_load_pct", "Середній коефіцієнт заповнення поїздів", "%"),
        ("mean_delay", "Середнє запізнення відправлення", "хв")]

Y = {k: np.zeros((N, M_REP)) for k, _, _ in RESP}
raw = []
for u in range(N):
    prm = {f[2]: (f[3] if X[u, i] < 0 else f[4]) for i, f in enumerate(FACTORS)}
    for j in range(M_REP):
        r = simulate(seed=100 + j, **prm)    # спільні випадкові числа для всіх рядків
        for k, _, _ in RESP:
            Y[k][u, j] = r[k]
    raw.append(dict(u=u + 1, x=X[u].tolist(), prm=prm, fleet=r["fleet"]))
RES["plan"] = raw

f1 = M_REP - 1
f2 = N
fr = N * (M_REP - 1)
q = 0.05
Fq = stats.f.ppf(1 - q / N, f1, (N - 1) * f1)
G_crit = Fq / (Fq + N - 1)
t_crit = stats.t.ppf(1 - q / 2, fr)
RES["crit"] = dict(G=float(G_crit), t=float(t_crit), f1=f1, f2=f2, fr=fr)

analysis = {}
for key, title, unit in RESP:
    y = Y[key]
    ym = y.mean(axis=1)
    s2 = y.var(axis=1, ddof=1)
    G = float(s2.max() / s2.sum()) if s2.sum() > 0 else 0.0
    s2_repr = float(s2.mean())
    b = Xfull.T @ ym / N
    s_b = math.sqrt(s2_repr / (N * M_REP))
    tst = np.abs(b) / s_b if s_b > 0 else np.full_like(b, np.inf)
    signif = tst > t_crit
    d = int(signif.sum())
    yhat = Xfull[:, signif] @ b[signif]
    if d < N:
        s2_ad = M_REP * float(((ym - yhat) ** 2).sum()) / (N - d)
        Fst = s2_ad / s2_repr if s2_repr > 0 else float("inf")
        F_crit = float(stats.f.ppf(1 - q, N - d, fr))
    else:
        s2_ad, Fst, F_crit = 0.0, float("nan"), float("nan")
    ss_tot = float(((ym - ym.mean()) ** 2).sum())
    R2 = 1 - float(((ym - yhat) ** 2).sum()) / ss_tot if ss_tot > 0 else 1.0
    contrib = (b[1:] ** 2) / (b[1:] ** 2).sum() * 100
    analysis[key] = dict(title=title, unit=unit, ym=ym.tolist(), s2=s2.tolist(),
                         y=y.tolist(), G=G, s2_repr=s2_repr, b=b.tolist(), s_b=s_b,
                         t=tst.tolist(), signif=signif.tolist(), d=d, s2_ad=s2_ad,
                         F=Fst, F_crit=F_crit, R2=R2, yhat=yhat.tolist(),
                         contrib=contrib.tolist())
RES["names"] = names
RES["analysis"] = analysis

# Діаграми Парето ефектів для W та L
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, key, ttl in zip(axes, ("mean_wait", "loss_pct"), ("а) відгук W", "б) відгук L")):
    an = analysis[key]
    bb = np.array(an["b"][1:])
    nm = names[1:]
    order = np.argsort(np.abs(bb))[::-1]
    cols = ["#C00000" if an["signif"][i + 1] else "#A6A6A6" for i in order]
    ax.bar([nm[i] for i in order], np.abs(bb[order]), color=cols)
    ax.axhline(t_crit * an["s_b"], color="k", ls="--", lw=1,
               label=f"t·s(b) = {t_crit * an['s_b']:.3f}".replace(".", ","))
    ax.set_ylabel(f"|b|, {an['unit']}")
    ax.set_title(ttl, fontsize=11)
    ax.tick_params(axis="x", rotation=70, labelsize=9)
    ax.legend(fontsize=9)
save(fig, "fig_pareto.png")

# Графіки головних ефектів
fig, axes = plt.subplots(2, 2, figsize=(8, 6))
for ax, (key, title, unit) in zip(axes.ravel(), RESP):
    ym = np.array(analysis[key]["ym"])
    for i, f in enumerate(FACTORS):
        lo = ym[X[:, i] < 0].mean()
        hi = ym[X[:, i] > 0].mean()
        ax.plot([-1, 1], [lo, hi], "o-", label=f"{f[0]}")
    ax.set_title(f"{title}, {unit}", fontsize=11)
    ax.set_xticks([-1, 1])
    ax.set_xticklabels(["-1", "+1"])
    ax.legend(fontsize=9, ncol=2)
save(fig, "fig_main_effects.png")

# Взаємодія x2 (H) та x3 (Q) за високого пасажиропотоку
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
for ax, key in zip(axes, ("mean_wait", "loss_pct")):
    ym = np.array(analysis[key]["ym"])
    for q_lvl, lbl in ((-1, "Q = 360 місць"), (1, "Q = 540 місць")):
        vals = [ym[(X[:, 0] > 0) & (X[:, 1] == h) & (X[:, 2] == q_lvl)].mean() for h in (-1, 1)]
        ax.plot([60, 120], vals, "o-", label=lbl)
    ax.set_xlabel("Інтервал H, хв")
    ax.set_ylabel(f"{analysis[key]['title']}, {analysis[key]['unit']}", fontsize=10)
    ax.set_xticks([60, 120])
    ax.legend(fontsize=9)
save(fig, "fig_interaction.png")

# ====================================== 5. ДОСЛІДЖЕННЯ ІНТЕРВАЛУ ВІДПРАВЛЕННЯ
print("5. Дослідження інтервалу руху")
sweep = []
for H in (45, 60, 75, 90, 105, 120, 135):
    rr = [simulate(seed=700 + s, demand=1.5, headway=H, capacity=450, p_incident=0.05)
          for s in range(3)]
    sweep.append(dict(H=H, fleet=rr[0]["fleet"],
                      W=float(np.mean([x["mean_wait"] for x in rr])),
                      L=float(np.mean([x["loss_pct"] for x in rr])),
                      load=float(np.mean([x["mean_load_pct"] for x in rr])),
                      full=float(np.mean([x["full_runs_pct"] for x in rr])),
                      delay=float(np.mean([x["mean_delay"] for x in rr])),
                      punct=float(np.mean([x["punctuality_pct"] for x in rr])),
                      runs_day=2 * 1440 / H))
RES["sweep"] = sweep
fig, ax1 = plt.subplots(figsize=(7.5, 4))
Hs = [s["H"] for s in sweep]
ax1.plot(Hs, [s["W"] for s in sweep], "o-", color="#4472C4", label="Середнє очікування W, хв")
ax1.plot(Hs, [s["load"] for s in sweep], "s-", color="#70AD47", label="Заповнення поїздів, %")
ax1.set_xlabel("Інтервал відправлення H, хв")
ax1.set_ylabel("W, хв;  заповнення, %")
ax2 = ax1.twinx()
ax2.plot(Hs, [s["L"] for s in sweep], "^-", color="#C00000", label="Втрачені пасажири, %")
ax2.set_ylabel("Втрачені пасажири, %")
ax2.grid(False)
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper left")
save(fig, "fig_sweep.png")

# ============================ 6. ПОРІВНЯННЯ СТРАТЕГІЙ ДИСПЕТЧЕРСЬКОГО УПРАВЛІННЯ
print("6. Стратегії управління резервом")
scen = [("k = 1,5; H = 60 хв; Q = 360; p = 0,02", dict(demand=1.5, headway=60, capacity=360, p_incident=0.02)),
        ("k = 1,25; H = 90 хв; Q = 450; p = 0,06", dict(demand=1.25, headway=90, capacity=450, p_incident=0.06)),
        ("k = 1,0; H = 60 хв; Q = 450; p = 0,10", dict(demand=1.0, headway=60, capacity=450, p_incident=0.10))]
control = []
for nm, prm in scen:
    row = dict(name=nm)
    for rb in (False, True):
        rr = [simulate(seed=s, rebalance=rb, **prm) for s in range(1, 13)]
        tag = "on" if rb else "off"
        row[tag] = dict(delay=float(np.mean([x["mean_delay"] for x in rr])),
                        delay_max=float(np.max([x["mean_delay"] for x in rr])),
                        punct=float(np.mean([x["punctuality_pct"] for x in rr])),
                        punct_min=float(np.min([x["punctuality_pct"] for x in rr])),
                        W=float(np.mean([x["mean_wait"] for x in rr])),
                        cancelled=float(np.mean([x["cancelled"] for x in rr])),
                        extra=float(np.mean([x["extra_runs"] for x in rr])))
    control.append(row)
RES["control"] = control

with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
    json.dump(RES, f, ensure_ascii=False, indent=1, default=float)
print("Готово:", OUT)
