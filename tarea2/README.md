# Tarea 2. Segunda estrategia: paralelismo de tareas

Todo está en `knn2/`, que es autocontenido: lleva una copia sin modificar del código del profesorado y los ficheros siguientes.

| Fichero | Qué es |
|---|---|
| `knn_omp_tareas.cpp` | Versión con tareas OpenMP (esta tarea) |
| `knn_seq.cpp` | Secuencial parametrizado (referencia, el mismo de la Práctica 3) |
| `run_all.sh` | Compila, verifica, mide y dibuja: todo de una vez |
| `graficas.py` | Resumen (mediana, variabilidad, S(p), E(p)) y gráficas; lo llama `run_all.sh` |
| `CMakeLists.txt` | Alternativa a `run_all.sh` para compilar con CMake |

## Ejecutarlo en el ordenador de clase

```sh
cd IC_Prac4/tarea2/knn2
bash run_all.sh
```

No necesita nada más que `g++`, `python3` y conexión a internet: descarga MNIST en `build/` si no está. Si no hay conexión, copia las carpetas `train/` y `test/` en `build/` antes de ejecutarlo. Sin argumentos ejecuta, en orden:

1. **build**: compila `knn_seq` y `knn_omp_tareas` con `-O2` (con `-fopenmp` solo la segunda).
2. **arch**: genera `arquitectura.txt` con la CPU, los núcleos físicos y lógicos, la memoria, el compilador, las variables `OMP_*` y las bibliotecas enlazadas (así se comprueba que no hay OpenCV ni otras bibliotecas con hilos propios).
3. **verify**: genera `verificacion.txt` comparando la precisión por K, el mejor K y la precisión de test con la secuencial, con 1, 2, 4 y el máximo de hilos y con granos 1, 50 y 100 000. Si algo no coincide, se para.
4. **bench**: genera `resultados.csv` con la secuencial y la de tareas para N = 2000, 4000 y 8000 (test N/2 y entrenamiento final 3N, los mismos tamaños que en MPI). Mide con 1, 2, 4, …, núcleos físicos y procesadores lógicos, 3 repeticiones cada uno.
5. **granos**: genera `granos.csv`, un barrido del grano (1, 10, 50, 200, 1000 y 100 000) con N = 4000, usando tantos hilos como núcleos físicos y como procesadores lógicos.
6. **plots**: genera `resumen.txt` y, si hay matplotlib, `tiempos.png`, `speedup.png`, `eficiencia.png` y `granos.png`. Si no hay matplotlib, se instala con `pip install --user matplotlib` y luego se ejecuta `bash run_all.sh plots`.

Todo queda en `knn2/resultados/` (y la salida de cada ejecución, en `resultados/logs/`). Al empezar, el script muestra una duración orientativa, unos 30 min con los valores por defecto. Para que las medidas sean fiables, no hay que usar el ordenador mientras tanto.

Mientras dura el experimento, la afinidad se mantiene fija (`OMP_PROC_BIND=spread`, `OMP_PLACES=cores`): hasta el número de núcleos físicos va un hilo por núcleo y, por encima, entran los hilos SMT. Las repeticiones están en el bucle exterior, para que un pico de carga del equipo no afecte a una sola configuración.

Se puede cambiar casi todo con variables, por ejemplo:

```sh
SIZES="4000 8000 20000" REPS=5 bash run_all.sh       # otros tamaños / repeticiones
THREADS="1 2 4 6 8 12" bash run_all.sh                # otros números de hilos
bash run_all.sh verify                                # solo una etapa
```

Las demás variables están explicadas en la cabecera de `run_all.sh`. Para ejecutar el programa a mano, desde `knn2/build`:

```sh
OMP_NUM_THREADS=8 ./knn_omp_tareas [maxK] [folds] [muestras_ajuste] [muestras_test] [entrenamiento_final] [grano]
# por defecto: 10 5 20000 todas todas 50  (mismos argumentos que knn_seq, más el grano)
```

## 1. Qué nivel se paraleliza y por qué

En la secuencial, el ajuste de K es un doble bucle: `fineTuning` recorre los K y, para cada uno, `CrossValidation::validate` recorre los folds. Cada par **(fold f, valor k)** es una evaluación completa: se construye un `KNN` con la parte de entrenamiento del fold y se clasifican todas sus muestras de validación. Las evaluaciones son **independientes entre sí**: leen los mismos datos y cada una produce un solo número (su precisión). Con los valores por defecto hay 5 × 10 = 50 evaluaciones, que suponen la mayor parte del tiempo de ejecución (en el perfil de la Práctica 3, casi todo el tiempo está en `euclidean` y en el `sort` de `KNN::classify`, que se ejecutan dentro de estas evaluaciones).

La Tarea 1 reparte iteraciones de bucle, es decir, las muestras que se clasifican dentro de **una** evaluación. Aquí se explota un nivel distinto, el que el enunciado sugiere: las evaluaciones de **distintos folds y distintos K** se ejecutan concurrentemente como tareas. Las tareas encajan mejor que un `parallel for` por tres motivos:

* hay una dependencia real (para evaluar el fold f, antes hay que construir su partición) que `depend` expresa directamente;
* hay dos niveles con tamaños muy distintos (50 evaluaciones y, dentro de cada una, miles de muestras) que se pueden combinar dentro del **mismo equipo de hilos** sin abrir regiones `parallel` anidadas;
* el número de evaluaciones (50) no es múltiplo del número de hilos, así que con un reparto estático de evaluaciones habría hilos sin trabajo al final. Las tareas se asignan dinámicamente.

## 2. Descomposición en tareas

```
parallel (OMP_NUM_THREADS hilos, una sola región en todo el programa)
└─ single  ← un hilo genera las tareas; los demás las ejecutan desde el principio
   ├─ taskgroup ───────────────────────────────────────────────── AJUSTE DE K
   │   ├─ split(0)  depend(out: train[0])
   │   │   ├─ eval(0,1)  depend(in: train[0]) ─ taskloop ─ t t t … t   (hojas de "grano" muestras)
   │   │   ├─ eval(0,2)  depend(in: train[0]) ─ taskloop ─ t t t … t
   │   │   └─ … eval(0,10)
   │   ├─ split(1) → eval(1,1) … eval(1,10)
   │   └─ … split(F-1) → eval(F-1,·)
   │  fin del taskgroup: esperan split, eval y todas sus hijas
   ├─ combinación secuencial: media por K en orden de folds y elección del mejor K
   └─ evaluación final: KNN(train, bestK) ─ taskloop sobre el test ─ t t t … t
barrera implícita (fin de single / parallel)
```

| Tarea | Cuántas | Qué hace | Lee | Escribe |
|---|---|---|---|---|
| `split(f)` | F | Construye `train[f]` y `valid[f]` con la misma fórmula que `CrossValidation::splitDataset` | `dataset` (shared, solo lectura) | `train[f]`, `valid[f]`: solo esta tarea |
| `eval(f,k)` | F × nK | Construye su `KNN(train[f], k)` y cuenta los aciertos sobre `valid[f]` | `train[f]`, `valid[f]` (solo lectura) | `aciertos[f][k]`: celda propia |
| hoja del `taskloop` | ⌈\|valid\|/grano⌉ por eval | `knn.classify` de `grano` muestras | `knn` de su eval padre y `valid[f]` (solo lectura) | copia privada de la reducción `aciertos` |
| final (`taskloop`) | ⌈\|test\|/grano⌉ | Lo mismo con el clasificador final | `knn` final, `test` | copia privada de la reducción |

### Granularidad

Hay dos niveles de granularidad:

* **Gruesa, `eval(f,k)`**: con el problema por defecto, cada una clasifica 4000 muestras contra 16 000, alrededor de 1/50 del ajuste. Con solo este nivel (grano ≥ tamaño de la validación) hay 50 tareas, poco paralelismo y desequilibrio en la última ronda: con 8 hilos, 50/8 = 6,25 rondas, de modo que la séptima solo ocupa 2 hilos y la eficiencia máxima es 50/56 ≈ 89 %. Además, la evaluación final (una sola) se quedaría en un hilo.
* **Fina, hojas del `taskloop`**: `grainsize(grano)` divide cada evaluación en bloques de `grano` muestras. Con `grano = 50`, cada eval genera 80 hojas (4000/50) y la final 200 (10 000/50). Cada hoja hace 50 × 16 000 distancias de 196 componentes y 50 ordenaciones de 16 000 elementos (del orden de decenas de ms), mientras que crear y planificar una tarea cuesta del orden de µs. El sobrecoste es despreciable y hay suficientes tareas para equilibrar la carga.

La granularidad no se elige a ciegas. Más tareas no siempre es mejor: en libgomp (GCC), si un `taskloop` va a dejar más de **64 × nº de hilos** tareas pendientes, no se reparte y lo ejecuta entero el hilo que lo encuentra. Se ve en las medidas (sección 5): con `grano = 1`, la fase final (1000 muestras → 1000 tareas) tarda lo mismo que en secuencial con 2–12 hilos (límites de 128 a 768 tareas), y solo se paraleliza con 16 hilos (límite 1024).

## 3. Dependencias y sincronización

* **`depend(out: train[f])` en `split(f)` y `depend(in: train[f])` en `eval(f,k)`**: es la única dependencia real (lectura después de escritura sobre la partición f). Al ser todas las `eval(f,·)` de tipo `in`, no se ordenan entre sí y se ejecutan en paralelo. Las de un fold pueden empezar en cuanto termina **su** `split`, sin esperar a las particiones de los demás folds: el `depend` es más fino que poner un `taskwait` después de crear todas las particiones. `valid[f]` lo escribe la misma tarea, así que queda cubierto por la misma dependencia. Se usa la dirección del objeto `train[f]` como ancla de la dependencia, no una variable ficticia.
* **`taskloop` (taskgroup implícito)**: la `eval(f,k)` no termina hasta que acaban sus hojas. Esto hace falta porque las hojas usan el `KNN` local de la eval, que se destruye al salir. Mientras espera, el hilo ejecuta hojas de su propio `taskloop` en lugar de quedarse parado.
* **`taskgroup` alrededor del ajuste**: espera a **todas** las tareas descendientes (split, eval y hojas) antes de combinar. Aquí no bastaría un `taskwait`, porque solo espera a las hijas directas y no a las nietas.
* **Barrera implícita al final de `single`/`parallel`**: garantiza que `k`, `aciertosTest`, `tTune` y `tFinal` (escritas por el hilo del `single`) son visibles para el hilo maestro.
* La evaluación final depende del K elegido, así que no puede solaparse con el ajuste. Es una dependencia real que impone el algoritmo.

No hace falta `critical` ni `atomic`: ninguna posición de memoria la escriben dos tareas.

## 4. Ámbito de las variables y acumulación de resultados

| Variable | Ámbito | Por qué es seguro |
|---|---|---|
| `dataset`, `train[f]`, `valid[f]`, `test`, `finalTrain` | shared | Solo lectura una vez construidos (`train[f]`/`valid[f]` solo se leen tras su `split`, garantizado por `depend`) |
| `trainF`, `validF` (punteros), `f`, `k`, `grano`, `minK`, `nK`, `folds` | firstprivate | Las tareas se ejecutan después de que avance el bucle que las crea: necesitan el valor que tenían **al crearlas** |
| `knn` (en `eval`) | privado de cada eval y compartido (solo lectura) por sus hojas | `KNN::classify` es `const` y solo usa variables locales (`results`, el `map` del histograma) |
| `i` del `taskloop` | private | Variable de iteración |
| `aciertos` (local a `countMatches`) | `reduction(+)` del `taskloop` | Cada hoja suma en su copia y OpenMP las combina al final del taskloop |
| `aciertos[f*nK + k]` (matriz del ajuste) | shared | Cada celda la escribe una sola eval, así que no hay carrera. Celdas contiguas pueden estar en la misma línea de caché, pero cada eval escribe una vez al final y el falso compartimiento es despreciable |

Las tareas usan `default(none)` para obligar a declarar el ámbito de todo lo que usan, así que un olvido da error de compilación.

**Resultados idénticos a la secuencial.** Se cuentan aciertos enteros, y la suma de enteros no depende del orden. La conversión a precisión (`aciertos / |valid|`) y la media por K se hacen después, de forma secuencial, **en el mismo orden de folds** que `CrossValidation::validate` (`accuracy += acc; … accuracy /= folds`). El K se elige con el mismo criterio que `fineTuning` (recorrido creciente con `>` estricto, así que en caso de empate gana el K menor). Por tanto, las precisiones por K, el mejor K y la precisión de test coinciden bit a bit con `knn_seq`, no solo salvo redondeo. Se ha comprobado con 1, 4 y 16 hilos y con granos 1, 50 y 100 000 (sección 5).

Cambios respecto a la secuencial que no alteran el algoritmo:

* No se imprime el progreso `i/N\r` de `classifyAndEvaluate`. Con muchas tareas a la vez saldría mezclado y obligaría a serializar la salida, lo que añadiría un punto de sincronización por muestra. Por eso, con 1 hilo la versión de tareas es incluso algo más rápida que `knn_seq`.
* Las líneas `K: … Accuracy: …` se imprimen después del ajuste, en orden, sin el tiempo de cada K, que deja de tener sentido cuando todos los K se evalúan a la vez.
* El tiempo se mide con `omp_get_wtime()`, sobre el mismo intervalo que `knn_seq` (desde antes de cargar MNIST hasta después de la evaluación final).

**Sin sobresuscripción.** Hay una sola región `parallel` en todo el programa. Las tareas anidadas (eval → hojas) se ejecutan en el mismo equipo de `OMP_NUM_THREADS` hilos, nunca crean hilos nuevos. knn2 no usa OpenCV ni otra biblioteca con hilos propios.

## 5. Medidas preliminares

Las medidas completas corresponden a la Tarea 3. Estas sirven para justificar la granularidad. Equipo: AMD Ryzen 7 4800HS (8 núcleos, 16 hilos lógicos), Ubuntu 22.04 en WSL2, g++ 11.4 `-O2`. Tamaño `10 5 4000 1000 8000` (4000 muestras de ajuste, 1000 de test, 8000 de entrenamiento final). Una sola ejecución por configuración.

Secuencial (`knn_seq`): total 27,68 s (carga 0,36 s, ajuste 25,68 s, final 1,64 s).

| Hilos | Grano | Total (s) | Ajuste (s) | Final (s) | S(p) total | E(p) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50 | 26,74 | 24,70 | 1,57 | 1,04 | 1,04 |
| 2 | 50 | 13,68 | 12,58 | 0,81 | 2,02 | 1,01 |
| 4 | 10 | 7,90 | 7,16 | 0,45 | 3,50 | 0,88 |
| 4 | 50 | 7,99 | 7,22 | 0,48 | 3,46 | 0,87 |
| 8 | 1 | 6,45 | 4,59 | **1,58** | 4,29 | 0,54 |
| 8 | 10 | 4,76 | 4,18 | 0,29 | 5,82 | 0,73 |
| 8 | 50 | 4,98 | 4,39 | 0,30 | 5,56 | 0,69 |
| 8 | 200 | 5,09 | 4,42 | 0,38 | 5,44 | 0,68 |
| 8 | 100 000 (1 tarea/eval) | 6,78 | 4,86 | **1,63** | 4,08 | 0,51 |
| 12 | 1 | 5,77 | 3,88 | **1,60** | 4,80 | 0,40 |
| 12 | 10 | 3,97 | 3,47 | 0,22 | 6,97 | 0,58 |
| 16 | 1 | 4,22 | 3,78 | 0,15 | 6,56 | 0,41 |
| 16 | 10 | 3,83 | 3,35 | 0,19 | 7,23 | 0,45 |
| 16 | 50 | 3,92 | 3,39 | 0,24 | 7,06 | 0,44 |
| 16 | 100 000 | 5,65 | 3,77 | **1,58** | 4,90 | 0,31 |

Conclusiones:

* **Solo granularidad gruesa (1 tarea por eval)**: el ajuste escala razonablemente, aunque peor que con hojas por el desequilibrio de la última ronda (4,86 s frente a 4,18 s con 8 hilos). La fase final, en cambio, queda secuencial (≈1,6 s) y la ley de Amdahl limita el speed-up total a ≈4–5.
* **Grano 10–50**: es el mejor equilibrio. El ajuste y la fase final escalan, y el sobrecoste de crear tareas no se nota (grano 10 y 50 dan prácticamente lo mismo).
* **Grano 1**: el ajuste sigue bien porque hay muchas eval en paralelo, pero la fase final cae en el límite de libgomp descrito en la sección 2 y se ejecuta en un solo hilo hasta 12 hilos.
* De 8 a 16 hilos la ganancia es pequeña (5,8 → 7,2) porque los hilos 9–16 son SMT y comparten núcleo y unidades de coma flotante con los 8 primeros. La parte secuencial (carga de MNIST ≈ 0,3 s, combinación y salida) también pesa más a medida que el resto se acelera.
* Por eso el valor por defecto es `grano = 50`. Con el problema completo genera 80 hojas por eval y 200 en la final, muy por debajo del límite y con bloques de decenas de ms.

## 6. Comparación con la estrategia de bucles (Tarea 1)

| Aspecto | Bucles (`parallel for` sobre las muestras de una evaluación) | Tareas (evaluaciones (f,k) concurrentes + taskloop) |
|---|---|---|
| Nivel de paralelismo | Dentro de cada evaluación. Las 50 evaluaciones siguen siendo secuenciales | Entre evaluaciones y dentro de ellas |
| Sincronización | Una barrera implícita al final de cada uno de los 50 bucles (más la final) | Solo al final del ajuste (`taskgroup`) y al final de cada eval (taskloop). Los hilos que acaban una eval pasan a otra sin esperar a los demás |
| Partición | Se construye `train[f]` secuencialmente antes de cada bucle (parte secuencial ×50) | Las `split(f)` se ejecutan en paralelo entre sí y con las eval de otros folds |
| Memoria | Un solo `KNN` (una copia del entrenamiento) a la vez | Hasta un `KNN` por eval en curso (≤ nº de hilos copias de ~16 000 muestras) y las F particiones a la vez. Más presión sobre caché y memoria |
| Equilibrio de carga | Depende de `schedule`. Todas las muestras cuestan lo mismo, así que `static` ya equilibra bien | Dinámico por naturaleza. Hay que elegir el grano: demasiado grueso desequilibra y deja la fase final secuencial, demasiado fino choca con el límite de libgomp |
| Sobrecoste | Mínimo (reparto de iteraciones) | Creación y planificación de tareas, despreciable con grano ≥ 10 |
| Complejidad | Baja: una directiva | Mayor: grafo de tareas, `depend`, vida del `KNN` compartido por las hojas y matriz de resultados |
| Fase final | Se paraleliza igual (un bucle) | Necesita igualmente paralelismo de datos (taskloop): con una sola evaluación no hay paralelismo de tareas que explotar |

En resumen, la versión de tareas reduce las sincronizaciones y las partes secuenciales repetidas 50 veces, y genera más concurrencia. Cuanto mayor es la relación hilos/muestras (problemas pequeños o muchos hilos), más se nota la ventaja. A cambio consume más memoria y es más difícil de razonar. En la fase final las dos estrategias acaban siendo equivalentes. *(Completar con las medidas de `knn_omp_bucles` cuando esté la Tarea 1, con el mismo tamaño y número de hilos.)*
