// =============================================================================
// knn_omp_tareas.cpp  -  Tarea 2: segunda estrategia, PARALELISMO DE TAREAS
//
// Misma entrada, mismos algoritmos y mismas particiones que knn_seq.cpp. Lo que
// cambia es el nivel que se paraleliza: en lugar de repartir las iteraciones de
// un bucle (Tarea 1), se descompone la búsqueda de K en un grafo de tareas.
//
//   Fase de ajuste (fineTuning), un único productor crea:
//     * F tareas "partición"   split(f):  construyen train[f] y valid[f].
//                                          depend(out: particion[f])
//     * F x K tareas "evaluación" eval(f,k): validan K sobre la partición f.
//                                          depend(in: particion[f])
//       Cada eval(f,k) crea su clasificador KNN y reparte las muestras de
//       validación con un taskloop (grainsize = grano), es decir, tareas hijas
//       de grano configurable que comparten ese clasificador. Escribe su
//       resultado en una celda propia aciertos[f][k] (sin carreras).
//     * taskgroup: espera a que terminen todas las tareas anteriores (y sus
//       descendientes) antes de combinar resultados.
//   Combinación (secuencial, coste despreciable): para cada k se suman las
//   precisiones de los folds EN EL MISMO ORDEN que CrossValidation::validate,
//   así que la media y el K elegido son idénticos bit a bit a la versión
//   secuencial.
//
//   Fase final: un KNN con el K elegido y un taskloop sobre las muestras de
//   test (también con el mismo grano). Es una sola evaluación, de modo que aquí
//   la única concurrencia posible está dentro de ella.
//
// Uso (mismos 5 primeros argumentos que knn_seq, más el grano):
//     OMP_NUM_THREADS=8 ./knn_omp_tareas [maxK] [folds] [muestras_ajuste]
//                                        [muestras_test] [entrenamiento_final] [grano]
//     por defecto: 10 5 20000 todas todas 50
//     grano = muestras de validación/test que clasifica cada tarea hoja.
//             grano >= tamaño de la validación  ->  una tarea por evaluación (f,k).
//             Ojo con granos muy finos: si un taskloop va a dejar más de 64 x hilos
//             tareas pendientes, libgomp (GCC) lo ejecuta entero en la hebra que lo
//             encuentra, sin repartirlo (ver docs/tarea2_tareas.md).
//
// Compilar:  g++ -O2 -std=c++17 -fopenmp -I. knn_omp_tareas.cpp crossValidation.cc mnist.cc knn.cc sample.cc -o build/knn_omp_tareas
// =============================================================================

#include "sample.h"
#include "knn.h"
#include "mnist.h"

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace knn;
using namespace mnist;

// Igual que CrossValidation::splitDataset (es privado, por eso se replica con la
// misma fórmula): el fold f valida con [size*f/F, size*(f+1)/F) y entrena con el resto.
static void splitDataset(const std::vector<TSample> &dataset, unsigned folds, unsigned fold,
                         std::vector<TSample> &train, std::vector<TSample> &validation)
{
    const std::size_t start = dataset.size() * fold / folds;
    const std::size_t end = dataset.size() * (fold + 1) / folds;
    for (std::size_t i = 0; i < dataset.size(); i++)
    {
        if (i < start || i >= end)
            train.push_back(dataset[i]);
        else
            validation.push_back(dataset[i]);
    }
}

// Equivalente a KNN::classifyAndEvaluate, pero repartiendo las muestras entre
// tareas con taskloop. Devuelve el número de aciertos (entero: la suma no depende
// del orden, así que el resultado coincide exactamente con el secuencial).
//
// Ámbito de datos de las tareas que crea el taskloop:
//   knn, test   -> shared (solo lectura; KNN::classify es const y solo usa variables locales)
//   i           -> private (variable de iteración del taskloop)
//   aciertos    -> reduction(+): cada tarea acumula en su copia privada y OpenMP las combina
// No se imprime el progreso "i/N\r" de classifyAndEvaluate: con varias tareas a la vez
// saldría mezclado y obligaría a serializar la salida.
static long countMatches(const KNN &knn, const std::vector<TSample> &test, long grano)
{
    long aciertos = 0;
    const long n = static_cast<long>(test.size());
    // taskloop lleva un taskgroup implícito: al salir, todas sus tareas han terminado.
    #pragma omp taskloop grainsize(grano) reduction(+ : aciertos) default(none) shared(knn, test) firstprivate(n)
    for (long i = 0; i < n; i++)
    {
        if (knn.classify(test[i]) == test[i].label)
            aciertos++;
    }
    return aciertos;
}

// Versión con tareas de fineTuning de knn_seq/main.cc. Debe llamarse desde una
// única hebra de una región paralela (el productor de tareas).
static int fineTuningTareas(unsigned minK, unsigned maxK, const std::vector<TSample> &dataset,
                            unsigned folds, long grano)
{
    std::cout << "Starting search for best K parameter in range [" << minK << ", " << maxK << "] using "
              << folds << "-Folds Cross Validation with " << dataset.size() << " samples." << std::endl;

    const unsigned nK = maxK - minK + 1;

    // Datos compartidos entre tareas. Cada posición la escribe UNA sola tarea.
    std::vector<std::vector<TSample>> train(folds), valid(folds);   // los escribe split(f)
    std::vector<long> aciertos(static_cast<std::size_t>(folds) * nK, 0);   // aciertos[f*nK + (k-minK)]: eval(f,k)
    // Las dependencias se expresan sobre el propio objeto train[f] (dirección trainF + f):
    // split(f) lo escribe (out) y las eval(f,k) lo leen (in). valid[f] se escribe en la
    // misma tarea, así que queda cubierto por la misma dependencia.
    std::vector<TSample> *trainF = train.data();
    std::vector<TSample> *validF = valid.data();

    #pragma omp taskgroup
    {
        for (unsigned f = 0; f < folds; f++)
        {
            // split(f): productor de la partición f.
            #pragma omp task default(none) shared(dataset) firstprivate(trainF, validF, f, folds) depend(out : trainF[f])
            splitDataset(dataset, folds, f, trainF[f], validF[f]);

            for (unsigned k = minK; k <= maxK; k++)
            {
                // eval(f,k): solo puede empezar cuando split(f) ha terminado (dependencia RAW
                // sobre train[f]/valid[f]). Las eval de un mismo fold son independientes entre sí
                // (todas son "in"), así que se ejecutan concurrentemente.
                #pragma omp task default(none) shared(aciertos) firstprivate(trainF, validF, f, k, minK, nK, grano) depend(in : trainF[f])
                {
                    KNN knn(trainF[f], static_cast<int>(k));   // privado de esta tarea; lo comparten sus hijas
                    aciertos[f * nK + (k - minK)] = countMatches(knn, validF[f], grano);
                }
            }
        }
    }   // fin del taskgroup: todas las split, eval y tareas hijas han terminado

    // Combinación en el mismo orden que CrossValidation::validate + fineTuning.
    unsigned bestK = minK;
    double bestAccuracy = 0.0;
    for (unsigned k = minK; k <= maxK; k++)
    {
        double accuracy = 0.0;
        for (unsigned f = 0; f < folds; f++)
        {
            const double acc = aciertos[f * nK + (k - minK)] / static_cast<double>(valid[f].size());
            accuracy += acc;
        }
        accuracy /= folds;
        std::cout << "K: " << k << " Accuracy: " << accuracy * 100 << "%" << std::endl;
        if (accuracy > bestAccuracy)
        {
            bestAccuracy = accuracy;
            bestK = k;
        }
    }
    return static_cast<int>(bestK);
}

// Igual que loadDataset de main.cc.
static bool loadDataset(std::vector<TSample> &train, std::vector<TSample> &test)
{
    std::string img_path = "train/train-images-idx3-ubyte";
    std::string label_path = "train/train-labels-idx1-ubyte";
    if (!loadMnist(img_path.c_str(), label_path.c_str(), train))
    {
        std::cout << "The training data could not be read" << std::endl;
        return false;
    }

    img_path = "test/t10k-images-idx3-ubyte";
    label_path = "test/t10k-labels-idx1-ubyte";
    if (!loadMnist(img_path.c_str(), label_path.c_str(), test))
    {
        std::cout << "The test data could not be read" << std::endl;
        return false;
    }
    return true;
}

int main(int argc, char **argv)
{
    const unsigned minK = 1;
    unsigned maxK = 10, folds = 5;
    std::size_t tuningSamples = 20000;
    std::size_t testSamples = std::numeric_limits<std::size_t>::max();
    std::size_t finalTrainSamples = std::numeric_limits<std::size_t>::max();
    long grano = 50;
    try
    {
        if (argc > 1) maxK = std::stoul(argv[1]);
        if (argc > 2) folds = std::stoul(argv[2]);
        if (argc > 3) tuningSamples = std::stoul(argv[3]);
        if (argc > 4) testSamples = std::stoul(argv[4]);
        if (argc > 5) finalTrainSamples = std::stoul(argv[5]);
        if (argc > 6) grano = std::stol(argv[6]);
    }
    catch (const std::exception &)
    {
        std::cerr << "Uso: knn_omp_tareas [maxK] [folds] [muestras_ajuste] [muestras_test] [entrenamiento_final] [grano]" << std::endl;
        return 1;
    }
    if (maxK <= minK || folds < 2 || grano < 1)
    {
        std::cerr << "Se necesita maxK > 1, folds >= 2 y grano >= 1" << std::endl;
        return 1;
    }

    // Intervalo medido: desde antes de cargar MNIST hasta después de la evaluación final
    // (lo mismo que mide knn_seq), con omp_get_wtime().
    const double totalStart = omp_get_wtime();
    std::vector<TSample> train, test;
    if (!loadDataset(train, test))
        return 1;
    const double tLoad = omp_get_wtime() - totalStart;

    const std::size_t nTuning = std::min(train.size(), tuningSamples);
    const std::size_t nTest = std::min(test.size(), testSamples);
    const std::size_t nFinalTrain = std::min(train.size(), finalTrainSamples);
    if (folds > nTuning)
    {
        std::cerr << "folds must be between 2 and dataset size" << std::endl;
        return 1;
    }

    const std::vector<TSample> tuningSet(train.begin(), train.begin() + nTuning);
    std::vector<TSample> reducedTrain, reducedTest;
    const std::vector<TSample> *finalTrain = &train;
    const std::vector<TSample> *finalTest = &test;
    if (nFinalTrain < train.size())
    {
        reducedTrain.assign(train.begin(), train.begin() + nFinalTrain);
        finalTrain = &reducedTrain;
    }
    if (nTest < test.size())
    {
        reducedTest.assign(test.begin(), test.begin() + nTest);
        finalTest = &reducedTest;
    }

    int k = 0, hilos = 1;
    long aciertosTest = 0;
    double tTune = 0.0, tFinal = 0.0;

    // Una sola región paralela para todo el programa: los hilos se crean una vez y
    // consumen tareas; una hebra (single) las genera. No hay "parallel" anidados,
    // así que nunca hay más hilos que OMP_NUM_THREADS (sin sobresuscripción).
    // Todas las variables usadas dentro son shared (valor por defecto), pero solo las
    // escribe la hebra del single: k, hilos, aciertosTest, tTune y tFinal se leen tras
    // la barrera final, que garantiza su visibilidad.
    #pragma omp parallel
    #pragma omp single
    {
        hilos = omp_get_num_threads();

        double start = omp_get_wtime();
        k = fineTuningTareas(minK, maxK, tuningSet, folds, grano);
        tTune = omp_get_wtime() - start;
        std::cout << "Best k: " << k << " found in " << tTune << " seconds" << std::endl;

        // La evaluación final depende del K elegido: no puede solaparse con el ajuste.
        start = omp_get_wtime();
        KNN knn(*finalTrain, k);
        aciertosTest = countMatches(knn, *finalTest, grano);
        tFinal = omp_get_wtime() - start;
    }   // barrera implícita del single y de la región paralela

    const double accuracy = aciertosTest / static_cast<double>(finalTest->size());
    std::cout << "Test accuracy: " << accuracy << " completed in " << tFinal << " seconds" << std::endl;

    const double total = omp_get_wtime() - totalStart;
    std::cout << "Total elapsed time " << total << " seconds" << std::endl;

    // Misma línea CSV que knn_seq. np = número de hilos; la columna nT lleva el grano.
    char csv[512];
    std::snprintf(csv, sizeof csv, "CSV,knn_omp_tareas,%d,%zu,%zu,%zu,%u,%u,%d,%.6f,%.6f,%.6f,%.6f,%.6f,0.000000,%ld,,,",
                  hilos, nTuning, nTest, nFinalTrain, maxK, folds, k, accuracy, total, tLoad, tTune, tFinal, grano);
    std::cout << csv << std::endl;

    return 0;
}
