# Práctica 4: kNN con OpenMP

Paralelización con OpenMP del clasificador kNN del profesorado (el mismo de la Práctica 3).

## Estructura

- `tarea0/hola_omp.cpp`: comprobación de que OpenMP compila y de que se puede cambiar el número de hilos.
- `knn2/`: código del profesorado sin modificar, más:
  - `knn_seq.cpp`: versión secuencial de referencia con el tamaño del problema como parámetro.
  - `knn_omp_bucles.cpp`: estrategia basada en bucles (Tarea 1).
  - `CMakeLists.txt`: compila todas las versiones con `-O2` y añade OpenMP a las versiones paralelas.
- `tarea2/`: estrategia basada en tareas (Tarea 2), autocontenida como en la Práctica 3. `tarea2/knn2/` lleva su propia copia del código, `knn_omp_tareas.cpp` y `run_all.sh`, que compila, verifica, mide y dibuja de una vez (`cd tarea2/knn2 && bash run_all.sh`). En `tarea2/README.md` están el diseño y la justificación.

## Compilar

En Linux (sala de prácticas), con gcc:

```sh
cd knn2
cmake -S . -B build
cmake --build build -j
```

En macOS, el clang de Apple no trae OpenMP; hay que usar el gcc de Homebrew:

```sh
cmake -S . -B build -DCMAKE_CXX_COMPILER=g++-16
```

## Datos

El programa lee MNIST de `train/` y `test/` en el directorio desde el que se ejecuta. Se descarga con:

```sh
cd build && ../get_dataset.sh
```

## Ejecutar

Desde `knn2/build`:

```sh
./knn_seq [maxK] [folds] [muestras_ajuste] [muestras_test] [entrenamiento_final]
OMP_NUM_THREADS=4 ./knn_omp_bucles [mismos parámetros]
```

Sin parámetros se resuelve el problema completo del enunciado (k de 1 a 10, 5 particiones, 20 000 muestras de ajuste y el test completo con las 60 000 de entrenamiento). Los tamaños usados en la Práctica 3 son N, N/2 y 3N, por ejemplo `10 5 8000 4000 24000`.
