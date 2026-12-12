# -*- coding: utf-8 -*-
"""
Імітаційна модель управління залізничним сполученням між трьома містами A, B, C.

Лінія A - B - C (B - проміжна станція). Поїзди курсують у прямому (A->B->C)
та зворотному (C->B->A) напрямках за розкладом з інтервалом H. Пасажири
надходять на станції найпростішими (пуассонівськими) потоками з матрицею
кореспонденцій, очікують поїзд у черзі обмеженої терплячості та займають
вільні місця у поїзді місткістю Q. На перегонах можливі позаштатні затримки.

Просування модельного часу - за особливими станами (подійний принцип):
календар подій реалізовано бінарною купою (heapq).
"""
import heapq
import math
import random
from collections import deque

A, B, C = 0, 1, 2
NAMES = {A: "A", B: "B", C: "C"}
FWD, BWD = 0, 1           # прямий (A->C) та зворотний (C->A) напрямки

# Типи подій
EV_PASS = 0       # надходження пасажира
EV_SLOT = 1       # настав час відправлення за розкладом (диспетчер)
EV_READY = 2      # поїзд підготовлено до рейсу на кінцевій станції
EV_ARRIVE = 3     # прибуття поїзда на станцію
EV_DWELL_END = 4  # завершення стоянки на проміжній станції


DEFAULT_PARAMS = dict(
    demand=1.0,             # множник інтенсивності пасажиропотоку k
    headway=90.0,           # інтервал відправлення поїздів H, хв
    capacity=450,           # місткість поїзда Q, місць
    p_incident=0.05,        # імовірність позаштатної затримки на перегоні
    incident_mean=30.0,     # середня тривалість позаштатної затримки, хв
    # базові інтенсивності кореспонденцій, пас./хв
    od_rates={(A, B): 1.0, (A, C): 2.0, (B, A): 0.8,
              (B, C): 0.8, (C, A): 2.0, (C, B): 1.0},
    travel_mean={(A, B): 110.0, (B, C): 150.0},   # час ходу по перегону, хв
    travel_sd={(A, B): 6.0, (B, C): 8.0},
    block_headway=8.0,      # мінімальний інтервал між поїздами на перегоні, хв
    dwell_base=3.0,         # базова стоянка на проміжній станції, хв
    t_per_pass=0.02,        # час посадки/висадки на одного пасажира, хв
    prep_min=20.0,          # тривалість підготовки поїзда на кінцевій, хв
    prep_max=30.0,
    patience_min=90.0,      # межі терплячості пасажира, хв
    patience_max=210.0,
    reserve_trains=1,       # кількість резервних складів
    fleet=None,             # кількість складів (None - розрахувати автоматично)
    rebalance=True,         # диспетчерське перерозподілення резервних складів
    rebalance_streak=2,     # поріг стійкого дефіциту (запізнень поспіль)
    deterministic=False,    # режим без випадковості (для верифікації)
    infinite_patience=False,
    t_warmup=1440.0,        # тривалість перехідного періоду, хв
    t_run=10080.0,          # тривалість збору статистики, хв (7 діб)
    seed=1,
    trace=False,            # збирати часові ряди для графіків
)


class Passenger:
    __slots__ = ("t_arr", "deadline", "dest", "counted")

    def __init__(self, t_arr, deadline, dest, counted):
        self.t_arr = t_arr
        self.deadline = deadline
        self.dest = dest
        self.counted = counted


class Train:
    __slots__ = ("tid", "direction", "onboard", "station", "sched_dep")

    def __init__(self, tid):
        self.tid = tid
        self.direction = FWD
        self.onboard = {A: 0, B: 0, C: 0}   # кількість пасажирів за пунктом призначення
        self.station = None
        self.sched_dep = None

    @property
    def load(self):
        return self.onboard[A] + self.onboard[B] + self.onboard[C]


class Terminal:
    """Кінцева станція з диспетчером відправлення поїздів."""

    def __init__(self, station, direction):
        self.station = station
        self.direction = direction       # напрямок рейсів, що відправляються звідси
        self.ready = deque()             # поїзди, готові до відправлення
        self.pending_slot = None         # час відправлення, що очікує поїзд
        self.late_streak = 0             # кількість запізнілих відправлень поспіль


class RailwaySimulation:
    def __init__(self, **kw):
        p = dict(DEFAULT_PARAMS)
        p.update(kw)
        self.p = p
        self.rng = random.Random(p["seed"])
        self.t = 0.0
        self.events = []
        self._seq = 0
        self.t_end = p["t_warmup"] + p["t_run"]

        # черги пасажирів: (станція, напрямок) -> deque
        self.queues = {(A, FWD): deque(), (B, FWD): deque(),
                       (B, BWD): deque(), (C, BWD): deque()}
        self.terminals = {A: Terminal(A, FWD), C: Terminal(C, BWD)}
        # блок-ділянки перегонів: (перегін, напрямок) -> [час останнього входу, час останнього виходу]
        self.block = {((A, B), FWD): [-1e9, -1e9], ((A, B), BWD): [-1e9, -1e9],
                      ((B, C), FWD): [-1e9, -1e9], ((B, C), BWD): [-1e9, -1e9]}
        self._init_stats()
        self._init_fleet()
        self._init_streams()

    # ------------------------------------------------------------------ сервіс
    def schedule(self, t, ev_type, *data):
        self._seq += 1
        heapq.heappush(self.events, (t, self._seq, ev_type, data))

    def collecting(self):
        return self.t >= self.p["t_warmup"]

    def nominal_cycle(self):
        p = self.p
        travel = 2 * (p["travel_mean"][(A, B)] + p["travel_mean"][(B, C)])
        dwell = 2 * (p["dwell_base"] + 3.0)
        prep = 2 * (p["prep_min"] + p["prep_max"]) / 2
        return travel + dwell + prep

    # ------------------------------------------------------------ ініціалізація
    def _init_stats(self):
        self.st = dict(arrived=0, boarded=0, lost=0, sum_wait=0.0, sum_wait2=0.0,
                       max_wait=0.0, left_behind=0, seg_runs=0, sum_load=0.0,
                       full_runs=0, max_load=0, departures=0, sum_delay=0.0,
                       on_time=0, cancelled=0, incidents=0, extra_runs=0,
                       q_area=0.0, q_last_t=self.p["t_warmup"], q_total=0,
                       q_max=0, delivered=0, sum_trip=0.0)
        self.trace = dict(t=[], queue_A=[], queue_B=[], queue_C=[], cum_wait=[],
                          waits=[], interarrivals=[], loads_AB=[], loads_BC=[])
        self._last_arr_AB = None
        self._cum_n = 0
        self._cum_w = 0.0

    def _init_fleet(self):
        p = self.p
        if p["fleet"] is None:
            n = math.ceil(self.nominal_cycle() / p["headway"]) + p["reserve_trains"]
        else:
            n = p["fleet"]
        self.fleet_size = n
        self.trains = [Train(i) for i in range(n)]
        # розподіл складів між кінцевими станціями
        for i, tr in enumerate(self.trains):
            term = self.terminals[A] if i % 2 == 0 else self.terminals[C]
            tr.station = term.station
            tr.direction = term.direction
            term.ready.append(tr)
        # перші відправлення за розкладом
        self.schedule(0.0, EV_SLOT, A)
        self.schedule(p["headway"] / 2, EV_SLOT, C)

    def _init_streams(self):
        for (o, d), rate in self.p["od_rates"].items():
            lam = rate * self.p["demand"]
            if lam > 0:
                self.schedule(self._exp(1.0 / lam), EV_PASS, o, d)

    # ------------------------------------------------------------ генератори ВВ
    def _exp(self, mean):
        if self.p["deterministic"]:
            return mean
        return self.rng.expovariate(1.0 / mean)

    def _uniform(self, a, b):
        if self.p["deterministic"]:
            return (a + b) / 2
        return self.rng.uniform(a, b)

    def _travel_time(self, seg):
        m = self.p["travel_mean"][seg]
        sd = self.p["travel_sd"][seg]
        if self.p["deterministic"]:
            return m
        t = max(0.8 * m, self.rng.gauss(m, sd))
        if self.rng.random() < self.p["p_incident"]:
            t += self.rng.expovariate(1.0 / self.p["incident_mean"])
            if self.collecting():
                self.st["incidents"] += 1
        return t

    # ---------------------------------------------------------- статистика черг
    def _queue_change(self, delta):
        """Оновлення інтеграла сумарної довжини черг (для середньої довжини)."""
        if self.collecting():
            self.st["q_area"] += self.st["q_total"] * (self.t - max(self.st["q_last_t"], self.p["t_warmup"]))
            self.st["q_last_t"] = self.t
        self.st["q_total"] += delta
        if self.collecting():
            self.st["q_max"] = max(self.st["q_max"], self.st["q_total"])

    # ---------------------------------------------------------- обробники подій
    def on_passenger(self, o, d):
        lam = self.p["od_rates"][(o, d)] * self.p["demand"]
        self.schedule(self.t + self._exp(1.0 / lam), EV_PASS, o, d)
        direction = FWD if d > o else BWD
        if self.p["infinite_patience"]:
            deadline = math.inf
        else:
            deadline = self.t + self._uniform(self.p["patience_min"], self.p["patience_max"])
        counted = self.collecting()
        self.queues[(o, direction)].append(Passenger(self.t, deadline, d, counted))
        self._queue_change(+1)
        if counted:
            self.st["arrived"] += 1
        if self.p["trace"] and (o, d) == (A, B):
            if self._last_arr_AB is not None:
                self.trace["interarrivals"].append(self.t - self._last_arr_AB)
            self._last_arr_AB = self.t

    def board(self, train, station):
        """Посадка пасажирів з черги станції у поїзд (FIFO, з урахуванням відмов)."""
        q = self.queues[(station, train.direction)]
        free = self.p["capacity"] - train.load
        remaining = deque()
        boarded = 0
        while q:
            ps = q.popleft()
            if ps.deadline < self.t:          # пасажир не дочекався і залишив станцію
                self._queue_change(-1)
                if ps.counted:
                    self.st["lost"] += 1
                continue
            if free > 0:
                free -= 1
                boarded += 1
                train.onboard[ps.dest] += 1
                self._queue_change(-1)
                if ps.counted:
                    w = self.t - ps.t_arr
                    self.st["boarded"] += 1
                    self.st["sum_wait"] += w
                    self.st["sum_wait2"] += w * w
                    self.st["max_wait"] = max(self.st["max_wait"], w)
                    if self.p["trace"]:
                        self.trace["waits"].append(w)
                        self._cum_n += 1
                        self._cum_w += w
            else:
                remaining.append(ps)
                if ps.counted:
                    self.st["left_behind"] += 1
        self.queues[(station, train.direction)] = remaining
        return boarded

    def enter_segment(self, train, from_st):
        to_st = from_st + 1 if train.direction == FWD else from_st - 1
        seg = (min(from_st, to_st), max(from_st, to_st))
        blk = self.block[(seg, train.direction)]
        hb = self.p["block_headway"]
        t_in = max(self.t, blk[0] + hb)                  # умова вільності блок-ділянки
        t_out = max(t_in + self._travel_time(seg), blk[1] + hb)   # без обгону
        blk[0], blk[1] = t_in, t_out
        if self.collecting():
            ld = train.load
            self.st["seg_runs"] += 1
            self.st["sum_load"] += ld / self.p["capacity"]
            self.st["max_load"] = max(self.st["max_load"], ld)
            if ld >= self.p["capacity"]:
                self.st["full_runs"] += 1
            if self.p["trace"]:
                (self.trace["loads_AB"] if seg == (A, B) else self.trace["loads_BC"]).append(ld)
        self.schedule(t_out, EV_ARRIVE, train.tid, to_st)

    def depart_terminal(self, term, train, slot_time):
        train.station = None
        self.board(train, term.station)
        delay = self.t - slot_time
        term.late_streak = term.late_streak + 1 if delay > 5.0 else 0
        if self.collecting():
            self.st["departures"] += 1
            self.st["sum_delay"] += delay
            if delay <= 5.0:
                self.st["on_time"] += 1
        self.enter_segment(train, term.station)

    def on_slot(self, station):
        """Диспетчер: настав час відправлення за розкладом."""
        term = self.terminals[station]
        self.schedule(self.t + self.p["headway"], EV_SLOT, station)
        if term.pending_slot is not None:
            # попередній рейс так і не отримав склад - скасовується
            if self.collecting():
                self.st["cancelled"] += 1
            term.pending_slot = None
        if term.ready:
            self.depart_terminal(term, term.ready.popleft(), self.t)
        else:
            term.pending_slot = self.t
            self.rebalance()

    def on_ready(self, tid, station):
        term = self.terminals[station]
        train = self.trains[tid]
        train.direction = term.direction
        if term.pending_slot is not None:
            slot = term.pending_slot
            term.pending_slot = None
            self.depart_terminal(term, train, slot)
        else:
            term.ready.append(train)
            self.rebalance()

    def rebalance(self):
        """Правило управління резервом: якщо на одній кінцевій станції виник
        стійкий дефіцит складів (рейс очікує склад, а щонайменше
        rebalance_streak попередніх відправлень запізнилися), а на іншій є
        більше одного готового складу, зайвий склад відправляється
        позачерговим (додатковим) рейсом."""
        if not self.p["rebalance"]:
            return
        for st_from, st_to in ((A, C), (C, A)):
            src, dst = self.terminals[st_from], self.terminals[st_to]
            if (dst.pending_slot is not None and dst.late_streak >= self.p["rebalance_streak"]
                    and len(src.ready) >= 2):
                train = src.ready.pop()
                train.station = None
                self.board(train, src.station)
                if self.collecting():
                    self.st["extra_runs"] += 1
                self.enter_segment(train, src.station)

    def on_arrive(self, tid, station):
        train = self.trains[tid]
        alight = train.onboard[station]
        train.onboard[station] = 0
        if self.collecting():
            self.st["delivered"] += alight
        if station == B:
            boarded = self.board(train, B)
            dwell = self.p["dwell_base"] + self.p["t_per_pass"] * (alight + boarded)
            self.schedule(self.t + dwell, EV_DWELL_END, tid, B)
        else:
            prep = self._uniform(self.p["prep_min"], self.p["prep_max"])
            self.schedule(self.t + self.p["t_per_pass"] * alight + prep, EV_READY, tid, station)

    def on_dwell_end(self, tid, station):
        self.enter_segment(self.trains[tid], station)

    # ------------------------------------------------------------- основний цикл
    def run(self):
        handlers = {EV_PASS: self.on_passenger, EV_SLOT: self.on_slot,
                    EV_READY: self.on_ready, EV_ARRIVE: self.on_arrive,
                    EV_DWELL_END: self.on_dwell_end}
        next_trace = self.p["t_warmup"] if not self.p["trace"] else 0.0
        while self.events:
            t, _, ev, data = heapq.heappop(self.events)
            if t > self.t_end:
                break
            if self.p["trace"] and t >= next_trace:
                self._record_trace(next_trace)
                next_trace += 30.0
            self.t = t
            handlers[ev](*data)
        self.t = self.t_end
        self._queue_change(0)
        return self.results()

    def _record_trace(self, tt):
        tr = self.trace
        tr["t"].append(tt)
        tr["queue_A"].append(len(self.queues[(A, FWD)]))
        tr["queue_B"].append(len(self.queues[(B, FWD)]) + len(self.queues[(B, BWD)]))
        tr["queue_C"].append(len(self.queues[(C, BWD)]))
        tr["cum_wait"].append(self._cum_w / self._cum_n if self._cum_n else float("nan"))

    def results(self):
        s = self.st
        served = s["boarded"]
        decided = served + s["lost"]
        mean_w = s["sum_wait"] / served if served else 0.0
        var_w = (s["sum_wait2"] / served - mean_w ** 2) if served else 0.0
        return dict(
            fleet=self.fleet_size,
            arrived=s["arrived"],
            boarded=served,
            lost=s["lost"],
            loss_pct=100.0 * s["lost"] / decided if decided else 0.0,
            mean_wait=mean_w,
            sd_wait=math.sqrt(max(var_w, 0.0)),
            max_wait=s["max_wait"],
            left_behind=s["left_behind"],
            mean_load_pct=100.0 * s["sum_load"] / s["seg_runs"] if s["seg_runs"] else 0.0,
            full_runs_pct=100.0 * s["full_runs"] / s["seg_runs"] if s["seg_runs"] else 0.0,
            max_load=s["max_load"],
            departures=s["departures"],
            mean_delay=s["sum_delay"] / s["departures"] if s["departures"] else 0.0,
            punctuality_pct=100.0 * s["on_time"] / s["departures"] if s["departures"] else 0.0,
            cancelled=s["cancelled"],
            extra_runs=s["extra_runs"],
            incidents=s["incidents"],
            mean_queue=s["q_area"] / self.p["t_run"],
            max_queue=s["q_max"],
            delivered=s["delivered"],
        )


def simulate(**kw):
    sim = RailwaySimulation(**kw)
    res = sim.run()
    if kw.get("trace"):
        res["trace"] = sim.trace
    return res


LABELS = [
    ("fleet", "Кількість складів в обороті N"),
    ("arrived", "Надійшло пасажирів"),
    ("boarded", "Перевезено пасажирів"),
    ("lost", "Втрачено пасажирів"),
    ("loss_pct", "Частка втрачених пасажирів L, %"),
    ("mean_wait", "Середній час очікування W, хв"),
    ("sd_wait", "СКВ часу очікування, хв"),
    ("max_wait", "Максимальний час очікування, хв"),
    ("left_behind", "Випадків «не вмістився в поїзд»"),
    ("mean_load_pct", "Середнє заповнення поїздів η, %"),
    ("full_runs_pct", "Частка повністю заповнених рейсів, %"),
    ("max_load", "Максимальне завантаження поїзда, пас."),
    ("departures", "Відправлень з кінцевих станцій"),
    ("mean_delay", "Середнє запізнення відправлення D, хв"),
    ("punctuality_pct", "Пунктуальність П, %"),
    ("cancelled", "Скасовано рейсів"),
    ("extra_runs", "Позачергових рейсів"),
    ("incidents", "Позаштатних затримок на перегонах"),
    ("mean_queue", "Середня сумарна довжина черг, пас."),
    ("max_queue", "Максимальна сумарна довжина черг, пас."),
]


def report(params, res):
    print("Параметри: " + ", ".join(f"{k} = {v}" for k, v in params.items()))
    for key, label in LABELS:
        v = res[key]
        print(f"  {label:40s}: {v:10.3f}" if isinstance(v, float) else f"  {label:40s}: {v:10d}")


if __name__ == "__main__":
    for prm in (dict(demand=1.0, headway=90, capacity=450, p_incident=0.05, seed=1),
                dict(demand=1.5, headway=120, capacity=360, p_incident=0.02, seed=1)):
        print("=" * 60)
        report(prm, simulate(**prm))
