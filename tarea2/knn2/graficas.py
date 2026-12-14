#!/usr/bin/env python3
"""Resumen y gráficas de las mediciones de run_all.sh (Tarea 2, kNN con tareas OpenMP).

Uso:  python3 graficas.py <carpeta_resultados>

Lee resultados.csv (secuencial y tareas por tamaño e hilos) y, si existe, granos.csv
(barrido del grano). Usa la MEDIANA de las repeticiones como medida representativa y
da también mínimo, máximo y desviación típica como variabilidad.

Siempre escribe resumen.txt (solo usa la biblioteca estándar). Si está matplotlib,
dibuja además tiempos.png, speedup.png, eficiencia.png y granos.png.
"""
import csv
import os
import statistics
import sys
from collections import defaultdict


def leer(ruta):
    if not os.path.exists(ruta):
        return []
    with open(ruta, newline="") as f:
        return list(csv.DictReader(f))


def stats(valores):
    return {
        "med": statistics.median(valores),
        "min": min(valores),
        "max": max(valores),
        "std": statistics.stdev(valores) if len(valores) > 1 else 0.0,
        "n": len(valores),
    }


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "resultados"
    filas = leer(os.path.join(out, "resultados.csv"))
    granos = leer(os.path.join(out, "granos.csv"))
    if not filas:
        sys.exit(f"No hay datos en {out}/resultados.csv")

    # (version, N, hilos, grano) -> lista de tiempos
    tiempos = defaultdict(lambda: defaultdict(list))
    for r in filas:
        clave = (r["version"], int(r["tuning"]), int(r["threads"]), r["grano"])
        for campo in ("total_s", "tune_s", "final_s", "load_s"):
            tiempos[clave][campo].append(float(r[campo]))

    tamanos = sorted({k[1] for k in tiempos})
    lineas = []
    lineas.append("Medida representativa: mediana de las repeticiones. S(p) = Tseq / Tp, E(p) = S(p) / p.")
    lineas.append("Intervalo medido: tiempo total del programa (carga de MNIST + ajuste de K + evaluación final).")
    lineas.append("")

    serie = {}   # N -> [(p, Tp, S, E, S_ajuste)]
    for N in tamanos:
        seq = tiempos.get(("knn_seq", N, 1, ""))
        if not seq:
            continue
        tseq = stats(seq["total_s"])
        tseq_tune = stats(seq["tune_s"])["med"]
        lineas.append(f"== N = {N} (test = {N // 2}, entrenamiento final = {min(3 * N, 60000)}) ==")
        lineas.append(f"Secuencial: total {tseq['med']:.3f} s  [min {tseq['min']:.3f}, max {tseq['max']:.3f}, "
                      f"desv {tseq['std']:.3f}, n={tseq['n']}]  ajuste {tseq_tune:.3f} s")
        lineas.append(f"{'hilos':>5} {'grano':>6} {'total(s)':>9} {'min':>8} {'max':>8} {'desv':>7} "
                      f"{'ajuste(s)':>9} {'final(s)':>8} {'S(p)':>6} {'E(p)':>6} {'S_ajuste':>8}")
        pts = []
        claves = sorted((k for k in tiempos if k[0] == "knn_omp_tareas" and k[1] == N), key=lambda k: k[2])
        for k in claves:
            t = stats(tiempos[k]["total_s"])
            tune = stats(tiempos[k]["tune_s"])["med"]
            fin = stats(tiempos[k]["final_s"])["med"]
            p = k[2]
            S = tseq["med"] / t["med"]
            E = S / p
            S_t = tseq_tune / tune
            pts.append((p, t["med"], S, E, S_t))
            lineas.append(f"{p:>5} {k[3]:>6} {t['med']:>9.3f} {t['min']:>8.3f} {t['max']:>8.3f} {t['std']:>7.3f} "
                          f"{tune:>9.3f} {fin:>8.3f} {S:>6.2f} {E:>6.2f} {S_t:>8.2f}")
        serie[N] = (tseq["med"], pts)
        lineas.append("")

    # Barrido del grano
    gserie = defaultdict(list)   # hilos -> [(grano, total, ajuste, final)]
    if granos:
        g = defaultdict(lambda: defaultdict(list))
        for r in granos:
            clave = (int(r["threads"]), int(r["grano"]), int(r["tuning"]))
            for campo in ("total_s", "tune_s", "final_s"):
                g[clave][campo].append(float(r[campo]))
        Ng = sorted({k[2] for k in g})
        lineas.append(f"== Barrido del grano (N = {', '.join(map(str, Ng))}) ==")
        lineas.append(f"{'hilos':>5} {'grano':>7} {'total(s)':>9} {'min':>8} {'max':>8} {'ajuste(s)':>9} {'final(s)':>8}")
        for k in sorted(g):
            t = stats(g[k]["total_s"])
            tune = statistics.median(g[k]["tune_s"])
            fin = statistics.median(g[k]["final_s"])
            gserie[k[0]].append((k[1], t["med"], tune, fin))
            lineas.append(f"{k[0]:>5} {k[1]:>7} {t['med']:>9.3f} {t['min']:>8.3f} {t['max']:>8.3f} {tune:>9.3f} {fin:>8.3f}")
        lineas.append("")

    with open(os.path.join(out, "resumen.txt"), "w") as f:
        f.write("\n".join(lineas) + "\n")
    print("\n".join(lineas))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[AVISO] No está matplotlib (pip install --user matplotlib): solo se genera resumen.txt")
        return

    def figura(nombre, ylabel, idx, ideal=None, logy=False):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        maxp = 1
        for N, (tseq, pts) in sorted(serie.items()):
            if not pts:
                continue
            ps = [x[0] for x in pts]
            maxp = max(maxp, max(ps))
            ax.plot(ps, [x[idx] for x in pts], marker="o", label=f"N = {N}")
            if idx == 1:
                ax.axhline(tseq, linestyle=":", linewidth=1, color=ax.lines[-1].get_color())
        if ideal == "lineal":
            ax.plot([1, maxp], [1, maxp], "k--", linewidth=1, label="ideal")
        elif ideal == "uno":
            ax.axhline(1.0, color="k", linestyle="--", linewidth=1, label="ideal")
        ax.set_xlabel("Número de hilos (p)")
        ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out, nombre), dpi=150)
        plt.close(fig)

    figura("tiempos.png", "Tiempo total (s)  [punteado: secuencial]", 1, logy=True)
    figura("speedup.png", "Speed-up S(p) = Tseq / Tp", 2, ideal="lineal")
    figura("eficiencia.png", "Eficiencia E(p) = S(p) / p", 3, ideal="uno")

    if gserie:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
        for p, pts in sorted(gserie.items()):
            pts.sort()
            xs = [x[0] for x in pts]
            axs[0].plot(xs, [x[2] for x in pts], marker="o", label=f"{p} hilos")
            axs[1].plot(xs, [x[3] for x in pts], marker="o", label=f"{p} hilos")
        for ax, t in zip(axs, ("Ajuste de K", "Evaluación final")):
            ax.set_xscale("log")
            ax.set_xlabel("Grano (muestras por tarea hoja)")
            ax.set_ylabel("Tiempo (s)")
            ax.set_title(t)
            ax.grid(True, alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out, "granos.png"), dpi=150)
        plt.close(fig)

    print(f"Gráficas en {out}/: tiempos.png speedup.png eficiencia.png" + (" granos.png" if gserie else ""))


if __name__ == "__main__":
    main()
