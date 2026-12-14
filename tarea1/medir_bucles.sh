#!/usr/bin/env bash
# Medidas de la Tarea 1 (versión con bucles) frente a la secuencial.
#
#   cd tarea1 && bash medir_bucles.sh            # todo: compilar, verificar, medir y resumir
#   bash medir_bucles.sh verify                  # solo una fase: build | verify | bench | sched | resumen
#
# Fases:
#   build    compila knn_seq y knn_omp_bucles con CMake (-O2) en build/ y deja MNIST en build/.
#   verify   comprueba con N pequeño que knn_omp_bucles da las mismas precisiones por K, el mismo
#            mejor K y el mismo acierto de test que knn_seq, con varios hilos y planificaciones.
#   bench    tiempos de knn_seq y knn_omp_bucles para cada tamaño, número de hilos y repetición.
#   sched    comparación de planificaciones (OMP_SCHEDULE) con un tamaño y varios hilos.
#   resumen  mediana de las repeticiones, ganancia y eficiencia (resultados/resumen.txt).
#
# Las planificaciones se cambian con OMP_SCHEDULE, así que el bucle paralelo tiene que usar
# schedule(runtime); si no, todas las filas de "sched" medirían lo mismo y el script avisa.
#
# Variables para cambiar lo que se mide (valores por defecto entre paréntesis):
#   SIZES       tamaños N de ajuste; el test es N/2 y el entrenamiento final 3N ("2000 4000 8000")
#   THREADS     hilos ("1 2 4 <núcleos físicos> <lógicos>")
#   REPS        repeticiones de cada configuración (3)
#   SCHEDULE    planificación usada en "bench" ("static")
#   SCHEDULES   planificaciones de "sched" ("static static,1 static,16 dynamic,1 dynamic,16 dynamic,64 guided,1 guided,16")
#   SCHED_N     tamaño de "sched" (4000)
#   SCHED_THREADS  hilos de "sched" ("<físicos> <lógicos>")
#   VERIFY_N    tamaño de "verify" (1000)
#   MAXK, FOLDS (10, 5)
#   CXX         compilador (en Mac: CXX=g++-16)
#
# Afinidad fija en todas las medidas (la misma que el run_all.sh de la Tarea 2):
#   OMP_PROC_BIND=spread OMP_PLACES=cores
# No uses el ordenador mientras mide.

set -euo pipefail
cd "$(dirname "$0")"
DIR=$PWD
BUILD=$DIR/build
RES=$DIR/resultados
LOGS=$RES/logs
mkdir -p "$LOGS"

log()  { printf '\n== %s ==\n' "$*"; }
info() { printf '   %s\n' "$*"; }
warn() { printf '   [AVISO] %s\n' "$*" >&2; }
die()  { printf '[ERROR] %s\n' "$*" >&2; exit 1; }

# ------------------------------------------------------------ configuración
if [[ $(uname) == Darwin ]]; then
    PHYSICAL=$(sysctl -n hw.physicalcpu); LOGICAL=$(sysctl -n hw.logicalcpu)
else
    LOGICAL=$(nproc)
    PHYSICAL=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l)
    (( PHYSICAL > 0 )) || PHYSICAL=$LOGICAL
fi
uniq_sorted() { printf '%s\n' "$@" | sort -n -u | tr '\n' ' '; }

SIZES=${SIZES:-"2000 4000 8000"}
THREADS=${THREADS:-$(uniq_sorted 1 2 4 "$PHYSICAL" "$LOGICAL")}
REPS=${REPS:-3}
SCHEDULE=${SCHEDULE:-static}
SCHEDULES=${SCHEDULES:-"static static,1 static,16 dynamic,1 dynamic,16 dynamic,64 guided,1 guided,16"}
SCHED_N=${SCHED_N:-4000}
SCHED_THREADS=${SCHED_THREADS:-$(uniq_sorted "$PHYSICAL" "$LOGICAL")}
VERIFY_N=${VERIFY_N:-1000}
MAXK=${MAXK:-10}
FOLDS=${FOLDS:-5}
export OMP_PROC_BIND=${OMP_PROC_BIND:-spread}
export OMP_PLACES=${OMP_PLACES:-cores}

test_of()  { local t=$(( $1 / 2 )); (( t > 10000 )) && t=10000; echo "$t"; }
final_of() { local f=$(( 3 * $1 )); (( f > 60000 )) && f=60000; echo "$f"; }

# run <programa> <hilos> <planificación> <N>  -> salida filtrada (sin la línea de progreso i/N)
run() {
    local prog=$1 t=$2 s=$3 n=$4
    (cd "$BUILD" && OMP_NUM_THREADS=$t OMP_SCHEDULE=$s "./$prog" "$MAXK" "$FOLDS" "$n" "$(test_of "$n")" "$(final_of "$n")") 2>&1 \
        | tr '\r' '\n' | sed -E 's#[0-9]+/[0-9]+##g' | grep -v '^[[:space:]]*$' || true
}

# Cabecera de los CSV. Las columnas desde best_k son las de la línea CSV del programa.
# La planificación se escribe con ":" (dynamic:16) para no meter comas en el CSV.
CSV_HEAD="fase,version,hilos,planificacion,rep,N,test,final_train,best_k,test_acc,total_s,load_s,tune_s,final_s"
# csv_row <fase> <version> <hilos> <planificación> <rep> <fichero de log>
csv_row() {
    local line
    line=$(grep '^CSV,' "$6" | tail -1) || die "No hay línea CSV en $6 (mira el log)"
    # CSV,version,np,tuning,test,final_train,max_k,folds,best_k,test_acc,total_s,load_s,tune_s,final_s,...
    echo "$line" | awk -F, -v f="$1" -v v="$2" -v t="$3" -v s="$4" -v r="$5" \
        'BEGIN{OFS=","} {gsub(",", ":", s); print f,v,t,s,r,$4,$5,$6,$9,$10,$11,$12,$13,$14}'
}

# ------------------------------------------------------------ fases
stage_build() {
    log "Compilación"
    local cmake_args=(-S "$DIR" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF)
    [[ -n ${CXX:-} ]] && cmake_args+=(-DCMAKE_CXX_COMPILER="$CXX")
    cmake "${cmake_args[@]}" >"$LOGS/build.log" 2>&1 || { cat "$LOGS/build.log"; die "Falló cmake"; }
    cmake --build "$BUILD" --target knn_seq knn_omp_bucles -j >>"$LOGS/build.log" 2>&1 \
        || { cat "$LOGS/build.log"; die "Falló la compilación"; }
    info "knn_seq y knn_omp_bucles compilados con -O2 (log: resultados/logs/build.log)"

    grep -q 'schedule(runtime)' knn_omp_bucles.cpp knn.cc crossValidation.cc 2>/dev/null \
        || warn "No se encuentra schedule(runtime): OMP_SCHEDULE no tendrá efecto y la fase sched no compara nada."
    [[ $(grep -c 'pragma omp parallel' knn_omp_bucles.cpp knn.cc crossValidation.cc | awk -F: '{s+=$2} END{print s}') -le 1 ]] \
        || warn "Hay más de un 'pragma omp parallel': revisa que no haya paralelismo anidado."

    if [[ ! -s $BUILD/train/train-images-idx3-ubyte || ! -s $BUILD/test/t10k-images-idx3-ubyte ]]; then
        local src
        for src in "$DIR/../knn2/build" "$DIR/../tarea2/knn2/build"; do
            if [[ -s $src/train/train-images-idx3-ubyte && -s $src/test/t10k-images-idx3-ubyte ]]; then
                mkdir -p "$BUILD/train" "$BUILD/test"
                cp "$src"/train/*-ubyte "$BUILD/train/"; cp "$src"/test/*-ubyte "$BUILD/test/"
                info "MNIST copiado de $src"; break
            fi
        done
        [[ -s $BUILD/train/train-images-idx3-ubyte ]] || (cd "$BUILD" && bash ../get_dataset.sh) \
            || die "No se pudo obtener MNIST (get_dataset.sh necesita wget y gzip)"
    fi

    {   echo "Fecha: $(date '+%F %T')"; echo "Equipo: $(hostname)"
        if [[ $(uname) == Darwin ]]; then sysctl -n machdep.cpu.brand_string; else lscpu; free -h; fi
        echo "Núcleos físicos: $PHYSICAL  Procesadores lógicos: $LOGICAL"
        "${CXX:-g++}" --version | head -1
        echo "OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"
    } >"$RES/arquitectura.txt" 2>&1
    info "Datos del equipo en resultados/arquitectura.txt"
}

need_build() {
    [[ -x $BUILD/knn_seq && -x $BUILD/knn_omp_bucles && -s $BUILD/train/train-images-idx3-ubyte ]] || stage_build
}

# precisiones por K ordenadas + mejor K + acierto de test
firma() { { grep -oE 'K: [0-9]+ Accuracy: [0-9.]+%' "$1" | sort -t' ' -k2 -n; grep '^CSV,' "$1" | cut -d, -f9,10; }; }

stage_verify() {
    need_build
    log "Verificación con N = $VERIFY_N"
    local ref=$LOGS/verify_seq.log out t s ok=1
    run knn_seq 1 static "$VERIFY_N" >"$ref"
    firma "$ref" >"$LOGS/verify_seq.firma"
    {   echo "Referencia knn_seq (N = $VERIFY_N):"; cat "$LOGS/verify_seq.firma"; echo; } >"$RES/verificacion.txt"
    for t in $(uniq_sorted 1 2 4 "$LOGICAL"); do
        for s in static dynamic,1 guided; do
            out=$LOGS/verify_${t}h_${s/,/_}.log
            run knn_omp_bucles "$t" "$s" "$VERIFY_N" >"$out"
            if diff -q <(firma "$out") "$LOGS/verify_seq.firma" >/dev/null; then
                echo "OK     $t hilos, $s" | tee -a "$RES/verificacion.txt" | sed 's/^/   /'
            else
                ok=0
                echo "DISTINTO $t hilos, $s" | tee -a "$RES/verificacion.txt" | sed 's/^/   /'
                diff <(firma "$out") "$LOGS/verify_seq.firma" >>"$RES/verificacion.txt" || true
            fi
        done
    done
    (( ok )) || die "knn_omp_bucles no da lo mismo que knn_seq (detalles en resultados/verificacion.txt)"
    info "Todo coincide con la secuencial (resultados/verificacion.txt)"
}

stage_bench() {
    need_build
    local csv=$RES/tiempos.csv r n t out
    log "Tiempos: N = $SIZES; hilos = $THREADS; $REPS repeticiones; planificación $SCHEDULE"
    echo "$CSV_HEAD" >"$csv"
    # Las repeticiones van en el bucle exterior: un pico de carga no se concentra en una configuración.
    for r in $(seq 1 "$REPS"); do
        for n in $SIZES; do
            out=$LOGS/bench_seq_N${n}_r$r.log
            run knn_seq 1 static "$n" >"$out"
            csv_row bench knn_seq 1 - "$r" "$out" >>"$csv"
            info "rep $r  N=$n  knn_seq: $(tail -1 "$csv" | cut -d, -f11) s"
            for t in $THREADS; do
                out=$LOGS/bench_bucles_N${n}_${t}h_r$r.log
                run knn_omp_bucles "$t" "$SCHEDULE" "$n" >"$out"
                csv_row bench knn_omp_bucles "$t" "$SCHEDULE" "$r" "$out" >>"$csv"
                info "rep $r  N=$n  $t hilos: $(tail -1 "$csv" | cut -d, -f11) s"
            done
        done
    done
    info "resultados/tiempos.csv"
}

stage_sched() {
    need_build
    local csv=$RES/planificaciones.csv r t s out
    log "Planificaciones con N = $SCHED_N; hilos = $SCHED_THREADS; $REPS repeticiones"
    echo "$CSV_HEAD" >"$csv"
    for r in $(seq 1 "$REPS"); do
        for t in $SCHED_THREADS; do
            for s in $SCHEDULES; do
                out=$LOGS/sched_${t}h_${s/,/_}_r$r.log
                run knn_omp_bucles "$t" "$s" "$SCHED_N" >"$out"
                csv_row sched knn_omp_bucles "$t" "$s" "$r" "$out" >>"$csv"
                info "rep $r  $t hilos  $s: $(tail -1 "$csv" | cut -d, -f11) s"
            done
        done
    done
    info "resultados/planificaciones.csv"
}

stage_resumen() {
    log "Resumen"
    command -v python3 >/dev/null || die "Hace falta python3 para el resumen"
    python3 - "$RES" <<'PY'
import csv, os, statistics, sys
res = sys.argv[1]
def leer(nombre):
    p = os.path.join(res, nombre)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []
def agrupar(filas, claves):
    g = {}
    for f in filas:
        g.setdefault(tuple(f[c] for c in claves), []).append(float(f["total_s"]))
    return g
lineas = []
tiempos = leer("tiempos.csv")
if tiempos:
    g = agrupar(tiempos, ["version", "N", "hilos"])
    lineas.append("TIEMPOS (mediana de las repeticiones; min-max entre paréntesis)")
    lineas.append(f"{'N':>6} {'versión':>15} {'hilos':>5} {'total (s)':>10} {'min-max':>17} {'S(p)':>6} {'E(p)':>6}")
    for n in sorted({k[1] for k in g}, key=int):
        seq = statistics.median(g[("knn_seq", n, "1")]) if ("knn_seq", n, "1") in g else None
        for (v, nn, t), ts in sorted(g.items(), key=lambda kv: (kv[0][0] != "knn_seq", int(kv[0][2]))):
            if nn != n: continue
            m = statistics.median(ts)
            s = seq / m if seq else float("nan")
            e = s / int(t)
            lineas.append(f"{n:>6} {v:>15} {t:>5} {m:>10.3f} {min(ts):>8.3f}-{max(ts):<8.3f} {s:>6.2f} {e:>6.2f}")
    lineas.append("")
sched = leer("planificaciones.csv")
if sched:
    g = agrupar(sched, ["hilos", "planificacion"])
    lineas.append("PLANIFICACIONES (mediana de las repeticiones)")
    for (t, s), ts in sorted(g.items(), key=lambda kv: (int(kv[0][0]), statistics.median(kv[1]))):
        lineas.append(f"{t:>3} hilos  {s:<12} {statistics.median(ts):8.3f} s  ({min(ts):.3f}-{max(ts):.3f})")
texto = "\n".join(lineas) if lineas else "No hay resultados todavía."
open(os.path.join(res, "resumen.txt"), "w").write(texto + "\n")
print(texto)
PY
}

# ------------------------------------------------------------ principal
case ${1:-all} in
    build)   stage_build ;;
    verify)  stage_verify ;;
    bench)   stage_bench ;;
    sched)   stage_sched ;;
    resumen) stage_resumen ;;
    all)     stage_build; stage_verify; stage_bench; stage_sched; stage_resumen ;;
    *)       die "Fase desconocida: $1 (build | verify | bench | sched | resumen)" ;;
esac
