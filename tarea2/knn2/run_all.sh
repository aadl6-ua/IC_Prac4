#!/usr/bin/env bash
# =============================================================================
# run_all.sh  -  Práctica 4, Tarea 2 (kNN con tareas OpenMP)  -  TODO EN UN SOLO SCRIPT
#
# Desde esta carpeta (tarea2/knn2):
#
#     bash run_all.sh                  # todo: arquitectura, compila, verifica, mide y dibuja
#     SIZES="2000 4000 8000" REPS=3 bash run_all.sh
#     bash run_all.sh bench plots      # solo algunas etapas
#
# Compila con g++ (no necesita cmake), descarga MNIST si no está en build/train y
# build/test, comprueba que la versión de tareas da EXACTAMENTE lo mismo que la
# secuencial y mide la secuencial y la de tareas con 1..nº de hilos lógicos.
#
# Si sale "$'\r': command not found" (fichero con saltos de línea de Windows):
#     sed -i 's/\r$//' run_all.sh
#
# ETAPAS (sin argumentos: build arch verify bench granos plots; clean solo si se pide):
#   arch     arquitectura.txt: CPU, núcleos físicos/lógicos, cachés, memoria, compilador,
#            variables OMP_* y bibliotecas enlazadas (para comprobar que no hay OpenCV
#            ni otras bibliotecas con hilos propios)
#   build    comprueba herramientas, descarga MNIST si falta y compila en build/
#   verify   verificacion.txt: precisión por K, mejor K y precisión de test idénticos
#            al secuencial con varios hilos y granos. Si falla, no se mide (salvo FORCE=1)
#   bench    resultados.csv + logs/: secuencial y tareas para cada tamaño, nº de hilos y repetición
#   granos   granos.csv: barrido del grano con un tamaño fijo y los hilos de GRAIN_THREADS
#   plots    resumen.txt (mediana, mín, máx, desviación, S(p), E(p)) y, si hay matplotlib,
#            tiempos.png, speedup.png, eficiencia.png y granos.png
#   clean    borra build/ (binarios; conserva el dataset) y, con CLEAN_RESULTS=1, los resultados
#
# VARIABLES (todas opcionales)
#   SIZES="2000 4000 8000"   tamaños N del ajuste. Para cada N: test = N/2 y entrenamiento
#                            final = 3N (los mismos que en la Práctica 3, para poder comparar con MPI).
#                            N=20000 es el problema completo (el secuencial tarda ~10-20 min).
#   THREADS=                 hilos a medir. Por defecto: 1, potencias de 2, nº de núcleos físicos
#                            y nº de procesadores lógicos (p. ej. "1 2 4 8 16" en 8 núcleos/16 hilos).
#   REPS=3                   repeticiones de cada medida
#   GRANO=50                 grano de las mediciones de bench (muestras por tarea hoja)
#   GRAIN_N=4000  GRAIN_LIST="1 10 50 200 1000 100000"  GRAIN_THREADS="<físicos> <lógicos>"
#   VERIFY_N=1000  VERIFY_THREADS="1 2 4 <lógicos>"  VERIFY_GRAINS="1 50 100000"
#   MAXK=10 FOLDS=5          rango de K y número de folds
#   OMP_PROC_BIND=spread OMP_PLACES=cores   afinidad (constante en todos los experimentos):
#                            con p <= núcleos físicos, un hilo por núcleo; por encima, SMT.
#   OUT=resultados           carpeta de salida
#   FORCE=0                  con FORCE=1 se mide aunque la verificación falle
#   CXX=g++  CXXFLAGS="-O2"  compilador y optimización (los mismos para secuencial y tareas)
# =============================================================================

set -u -o pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
ROOT="$(cd "$(dirname "$SELF")" && pwd)"
cd "$ROOT" || exit 1

log()  { printf '\n== %s ==\n' "$*"; }
info() { printf '   %s\n' "$*"; }
warn() { printf '   [AVISO] %s\n' "$*" >&2; }
die()  { printf '[ERROR] %s\n' "$*" >&2; exit 1; }

LOGICAL=$(nproc 2>/dev/null || echo 1)
PHYSICAL=$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)
(( PHYSICAL >= 1 )) || PHYSICAL=$LOGICAL

default_threads() {
    local l=() p=1
    while (( p <= LOGICAL )); do l+=("$p"); p=$(( p * 2 )); done
    l+=("$PHYSICAL" "$LOGICAL")
    printf '%s\n' "${l[@]}" | sort -n -u | tr '\n' ' '
}

SIZES=${SIZES:-"2000 4000 8000"}
THREADS=${THREADS:-$(default_threads)}
REPS=${REPS:-3}
GRANO=${GRANO:-50}
GRAIN_N=${GRAIN_N:-4000}
GRAIN_LIST=${GRAIN_LIST:-"1 10 50 200 1000 100000"}
GRAIN_THREADS=${GRAIN_THREADS:-$(printf '%s\n' "$PHYSICAL" "$LOGICAL" | sort -n -u | tr '\n' ' ')}
VERIFY_N=${VERIFY_N:-1000}
VERIFY_THREADS=${VERIFY_THREADS:-$(printf '%s\n' 1 2 4 "$LOGICAL" | sort -n -u | tr '\n' ' ')}
VERIFY_GRAINS=${VERIFY_GRAINS:-"1 50 100000"}
MAXK=${MAXK:-10}
FOLDS=${FOLDS:-5}
OUT=${OUT:-resultados}
FORCE=${FORCE:-0}
CLEAN_RESULTS=${CLEAN_RESULTS:-0}
CXX=${CXX:-g++}
CXXFLAGS=${CXXFLAGS:-"-O2"}

# Condiciones de ejecución constantes para todos los experimentos.
export OMP_PROC_BIND=${OMP_PROC_BIND:-spread}
export OMP_PLACES=${OMP_PLACES:-cores}
export OMP_DYNAMIC=false
export OMP_MAX_ACTIVE_LEVELS=1   # sin regiones parallel anidadas (el programa tampoco las crea)

case "$OUT" in /*) OUT_DIR="$OUT" ;; *) OUT_DIR="$ROOT/$OUT" ;; esac
BUILD="$ROOT/build"
CSV_HEADER="version,rep,threads,grano,tuning,test,final_train,max_k,folds,best_k,test_acc,total_s,load_s,tune_s,final_s"

test_of()  { local t=$(( $1 / 2 )); (( t > 10000 )) && t=10000; echo "$t"; }
final_of() { local f=$(( 3 * $1 )); (( f > 60000 )) && f=60000; echo "$f"; }

# Ejecuta un programa desde build/ (lee train/ y test/ con rutas relativas) y quita los
# contadores de progreso "i/N\r" que imprime KNN::classifyAndEvaluate en el secuencial.
run_prog() {  # run_prog <hilos> <programa> <args...>
    local t=$1 prog=$2; shift 2
    (cd "$BUILD" && OMP_NUM_THREADS="$t" "./$prog" "$@") 2>&1 | tr '\r' '\n' | grep -vE '^[0-9]+/[0-9]+$'
}

launch() {  # launch <version> <hilos> <N> <grano>
    local ver=$1 t=$2 N=$3 g=$4
    case "$ver" in
        knn_seq)        run_prog 1 knn_seq "$MAXK" "$FOLDS" "$N" "$(test_of "$N")" "$(final_of "$N")" ;;
        knn_omp_tareas) run_prog "$t" knn_omp_tareas "$MAXK" "$FOLDS" "$N" "$(test_of "$N")" "$(final_of "$N")" "$g" ;;
        *) die "Versión desconocida: $ver" ;;
    esac
}

# Líneas que deben coincidir entre versiones: precisión por K, mejor K y precisión de test.
extract_res() {
    grep -E '^(K:|Best k|Test accuracy)' | sed -E 's/ completed in.*//; s/Best k: ([0-9]+).*/Best k: \1/'
}

# Convierte la línea "CSV,..." del programa en una fila de resultados.csv.
#   Campos del programa: 2 version, 3 np, 4 tuning, 5 test, 6 final_train, 7 max_k, 8 folds,
#   9 best_k, 10 test_acc, 11 total, 12 load, 13 tune, 14 final, 15 comm, 16 nT (= grano en tareas)
csv_row() {  # csv_row <rep>
    awk -F, -v rep="$1" '/^CSV,/ {
        g = ($2 == "knn_seq") ? "" : $16
        printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n", $2, rep, $3, g, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14
    }'
}

# ------------------------------------------------------------------------------
stage_arch() {
    log "Arquitectura -> $OUT_DIR/arquitectura.txt"
    mkdir -p "$OUT_DIR"
    {
        echo "Fecha: $(date)"
        echo "Equipo: $(hostname)"
        echo "Sistema: $(uname -srmo 2>/dev/null)"
        [[ -r /etc/os-release ]] && grep -E '^PRETTY_NAME=' /etc/os-release
        echo
        echo "Núcleos físicos: $PHYSICAL    Procesadores lógicos: $LOGICAL"
        echo
        lscpu 2>/dev/null
        echo
        echo "--- Memoria ---"
        free -h 2>/dev/null
        echo
        echo "--- Compilador ---"
        "$CXX" --version 2>/dev/null | head -1
        echo "Flags: $CXXFLAGS -std=c++17 (tareas: + -fopenmp)"
        echo
        echo "--- Entorno OpenMP de los experimentos ---"
        env | grep -E '^OMP_' | sort
        echo "Hilos medidos: $THREADS   Tamaños N: $SIZES   Repeticiones: $REPS   Grano: $GRANO"
        echo
        echo "--- Bibliotecas enlazadas (no hay OpenCV ni otras bibliotecas con hilos propios) ---"
        for b in knn_seq knn_omp_tareas; do
            echo "$b:"; [[ -x "$BUILD/$b" ]] && ldd "$BUILD/$b" 2>/dev/null | sed 's/^/   /' || echo "   (aún no compilado)"
        done
    } > "$OUT_DIR/arquitectura.txt"
    info "$PHYSICAL núcleos físicos, $LOGICAL lógicos. Hilos a medir: $THREADS"
}

download_mnist() {
    local base="https://storage.googleapis.com/cvdf-datasets/mnist" n dir
    for n in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
        case "$n" in train-*) dir="$BUILD/train" ;; *) dir="$BUILD/test" ;; esac
        mkdir -p "$dir"
        [[ -s "$dir/$n" ]] && continue
        info "Descargando $n"
        if command -v wget >/dev/null 2>&1; then
            wget -q --tries=8 --waitretry=5 --timeout=30 -O "$dir/$n.gz" "$base/$n.gz" || die "No se pudo descargar $n"
        elif command -v curl >/dev/null 2>&1; then
            curl -fsSL --retry 8 -o "$dir/$n.gz" "$base/$n.gz" || die "No se pudo descargar $n"
        else
            die "No hay wget ni curl: copia MNIST a build/train y build/test"
        fi
        gzip -dc "$dir/$n.gz" > "$dir/$n.tmp" && mv "$dir/$n.tmp" "$dir/$n" && rm -f "$dir/$n.gz" || die "No se pudo descomprimir $n"
    done
}

stage_build() {
    log "Compilación -> $BUILD"
    command -v "$CXX" >/dev/null 2>&1 || die "No se encuentra el compilador '$CXX'"
    mkdir -p "$BUILD" "$OUT_DIR"
    download_mnist
    local src="crossValidation.cc mnist.cc knn.cc sample.cc" log="$OUT_DIR/compilacion.log"
    : > "$log"
    # shellcheck disable=SC2086
    "$CXX" $CXXFLAGS -std=c++17 -I. knn_seq.cpp $src -o "$BUILD/knn_seq" >>"$log" 2>&1 \
        || { cat "$log"; die "Falló la compilación de knn_seq"; }
    # shellcheck disable=SC2086
    "$CXX" $CXXFLAGS -std=c++17 -fopenmp -I. knn_omp_tareas.cpp $src -o "$BUILD/knn_omp_tareas" >>"$log" 2>&1 \
        || { cat "$log"; die "Falló la compilación de knn_omp_tareas"; }
    info "knn_seq y knn_omp_tareas compilados con $CXXFLAGS (log: $log)"
}

need_bins() {
    [[ -x "$BUILD/knn_seq" && -x "$BUILD/knn_omp_tareas" && -s "$BUILD/train/train-images-idx3-ubyte" ]] || stage_build
}

stage_verify() {
    need_bins
    local f="$OUT_DIR/verificacion.txt" ref t g ok=1 r
    log "Verificación (N=$VERIFY_N) -> $f"
    mkdir -p "$OUT_DIR"
    ref=$(launch knn_seq 1 "$VERIFY_N" 0 | extract_res)
    {
        echo "Tamaño: N=$VERIFY_N, test=$(test_of "$VERIFY_N"), entrenamiento final=$(final_of "$VERIFY_N"), K 1..$MAXK, $FOLDS folds"
        echo "Referencia (knn_seq):"; echo "$ref" | sed 's/^/   /'; echo
    } > "$f"
    for t in $VERIFY_THREADS; do
        for g in $VERIFY_GRAINS; do
            r=$(launch knn_omp_tareas "$t" "$VERIFY_N" "$g" | extract_res)
            if [[ -n "$r" && "$r" == "$ref" ]]; then
                echo "hilos=$t grano=$g: IGUAL" | tee -a "$f" | sed 's/^/   /'
            else
                ok=0
                { echo "hilos=$t grano=$g: DISTINTO"; diff <(echo "$ref") <(echo "$r"); } | tee -a "$f" | sed 's/^/   /'
            fi
        done
    done
    if (( ok )); then
        echo "RESULTADO: la versión de tareas coincide exactamente con la secuencial" >> "$f"; info "Todo coincide"
    else
        echo "RESULTADO: hay diferencias" >> "$f"
        (( FORCE )) || die "La verificación falla (ver $f). Usa FORCE=1 para medir igualmente."
    fi
}

run_one() {  # run_one <csv> <version> <hilos> <N> <grano> <rep>
    local csv=$1 ver=$2 t=$3 N=$4 g=$5 rep=$6 lf row
    lf="$OUT_DIR/logs/${ver}_N${N}_t${t}_g${g}_r${rep}.log"
    launch "$ver" "$t" "$N" "$g" > "$lf"
    row=$(csv_row "$rep" < "$lf")
    if [[ -z "$row" ]]; then warn "Sin línea CSV en $lf"; return; fi
    echo "$row" >> "$csv"
    printf '   rep %s  %-15s N=%-6s hilos=%-3s grano=%-6s total=%ss\n' "$rep" "$ver" "$N" "$t" "$g" "$(echo "$row" | cut -d, -f12)"
}

stage_bench() {
    need_bins
    local csv="$OUT_DIR/resultados.csv" rep N t
    log "Mediciones -> $csv   (N: $SIZES | hilos: $THREADS | grano: $GRANO | $REPS rep.)"
    mkdir -p "$OUT_DIR/logs"
    echo "$CSV_HEADER" > "$csv"
    # Las repeticiones van en el bucle exterior para que un cambio temporal de carga del
    # equipo afecte a todas las configuraciones por igual y no a una sola.
    for (( rep = 1; rep <= REPS; rep++ )); do
        for N in $SIZES; do
            run_one "$csv" knn_seq 1 "$N" 0 "$rep"
            for t in $THREADS; do
                run_one "$csv" knn_omp_tareas "$t" "$N" "$GRANO" "$rep"
            done
        done
    done
}

stage_granos() {
    need_bins
    local csv="$OUT_DIR/granos.csv" rep t g
    log "Barrido del grano -> $csv   (N=$GRAIN_N | hilos: $GRAIN_THREADS | granos: $GRAIN_LIST | $REPS rep.)"
    mkdir -p "$OUT_DIR/logs"
    echo "$CSV_HEADER" > "$csv"
    for (( rep = 1; rep <= REPS; rep++ )); do
        for t in $GRAIN_THREADS; do
            for g in $GRAIN_LIST; do
                run_one "$csv" knn_omp_tareas "$t" "$GRAIN_N" "$g" "$rep"
            done
        done
    done
}

stage_plots() {
    log "Resumen y gráficas -> $OUT_DIR"
    [[ -s "$OUT_DIR/resultados.csv" ]] || die "No hay $OUT_DIR/resultados.csv (ejecuta antes la etapa bench)"
    command -v python3 >/dev/null 2>&1 || die "No hay python3"
    python3 "$ROOT/graficas.py" "$OUT_DIR"
}

stage_clean() {
    log "Limpieza"
    rm -f "$BUILD/knn_seq" "$BUILD/knn_omp_tareas"
    info "Binarios borrados (el dataset de build/train y build/test se conserva)"
    if (( CLEAN_RESULTS )); then rm -rf "$OUT_DIR"; info "Borrado $OUT_DIR"; fi
}

# Estimación grosera para avisar de la duración (el ajuste crece con N^2).
estimate() {
    local tot=0 N s
    for N in $SIZES; do
        s=$(( N * N * 28 / 16000000 + 1 ))           # ~28 s el secuencial con N=4000 en un portátil
        tot=$(( tot + s * 3 ))                       # secuencial + todas las ejecuciones con hilos (~2x)
    done
    echo $(( tot * REPS / 60 + 1 ))
}

# ------------------------------------------------------------------------------
STAGES=("$@")
if (( ${#STAGES[@]} == 0 )); then
    STAGES=(build arch verify bench granos plots)
    info "Ejecución completa. Duración orientativa: ~$(estimate) min (más el barrido del grano)."
fi
START=$(date +%s)
for st in "${STAGES[@]}"; do
    case "$st" in
        arch|build|verify|bench|granos|plots|clean) "stage_$st" ;;
        *) die "Etapa desconocida: $st (arch build verify bench granos plots clean)" ;;
    esac
done
log "Terminado en $(( $(date +%s) - START )) s. Resultados en $OUT_DIR"
