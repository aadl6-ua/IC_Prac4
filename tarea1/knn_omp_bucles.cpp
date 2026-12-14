// =============================================================================
// knn_omp_bucles.cpp  -  Tarea 1: paralelización basada en bucles (OpenMP)
//
// Mismo algoritmo y mismos argumentos que knn_seq.cpp:
//
//     ./knn_omp_bucles [maxK] [folds] [muestras_ajuste] [muestras_test] [entrenamiento_final]
//     por defecto: 10 5 20000 todas todas   (= el problema de main.cc)
//
// Nivel paralelizado: el bucle de muestras de KNN::classifyAndEvaluate, es decir,
// la clasificación de cada muestra de validación (y de test en la evaluación final).
// Es paralelismo de datos de grano medio: cada iteración clasifica una muestra
// (unos milisegundos) y solo lee datos compartidos. Los bucles exteriores (valores
// de k y particiones) se dejan secuenciales: así hay un único nivel paralelo, sin
// paralelismo anidado, y el paralelismo de tareas sobre (k, partición) es la Tarea 2.
//
// knn.cc y crossValidation.cc se quedan como los del profesorado: los dos bucles que
// hay que cambiar (validate y classifyAndEvaluate) se reescriben aquí con la misma
// lógica, porque splitDataset es privado y classifyAndEvaluate imprime el progreso
// en cada iteración.
//
// La planificación se elige en ejecución (schedule(runtime)) con OMP_SCHEDULE,
// por ejemplo OMP_SCHEDULE="dynamic,16". Por defecto, en libgomp es static.
//
// Las precisiones por k, el k elegido y el acierto de test coinciden bit a bit con
// knn_seq: se cuentan aciertos enteros (la suma no depende del orden) y la media
// de cada k se hace después, secuencialmente y en el mismo orden de particiones.
// =============================================================================

#include "sample.h"
#include "knn.h"
#include "mnist.h"

#include <omp.h>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace knn;
using namespace mnist;

// Clasifica las muestras de test con el clasificador dado y devuelve la precisión.
// Equivale a KNN::classifyAndEvaluate sin la línea de progreso "i/N", que desde
// varios hilos saldría mezclada y obligaría a serializar la salida.
//
// Ámbito de las variables:
//   knn, test        compartidas, solo lectura (classify es const y solo usa locales)
//   labels           compartida; cada iteración escribe solo su posición i (sin carrera)
//   matches          reduction(+): cada hilo suma en su copia y se combinan al final
//   i, label         privadas
double classifyAndEvaluate(const KNN &knn, const std::vector<TSample> &test, std::vector<int> &labels)
{
    if (test.empty()) throw std::invalid_argument("Test set is empty");
    const long n = static_cast<long>(test.size());
    labels.assign(test.size(), 0);   // tamaño fijo antes del bucle: nada de push_back concurrente
    long matches = 0;

    #pragma omp parallel for schedule(runtime) default(none) shared(knn, test, labels, n) reduction(+:matches)
    for (long i = 0; i < n; i++)
    {
        const int label = knn.classify(test[i]);
        labels[i] = label;
        if (label == test[i].label) matches++;
    }

    return matches / (double)test.size();
}

// Misma fórmula que CrossValidation::splitDataset (que es privado).
void splitDataset(const std::vector<TSample> &dataset, unsigned int folds, unsigned int fold,
                  std::vector<TSample> &train, std::vector<TSample> &validation)
{
    assert(fold < folds && "Invalid fold");
    int start = dataset.size() * fold / folds;
    int end = dataset.size() * (fold + 1) / folds;
    for (int i = 0; i < (int)dataset.size(); i++)
    {
        if (i < start || i >= end)
            train.push_back(dataset[i]);
        else
            validation.push_back(dataset[i]);
    }
}

// Igual que CrossValidation::validate, con el bucle de muestras en paralelo.
double validate(const std::vector<TSample> &dataset, unsigned int folds, unsigned int k)
{
    double accuracy = 0.0;
    std::cout<<"Starting "<<folds<<"-Folds Cross Validation"<<std::endl;
    for (unsigned int fold = 0; fold < folds; fold++)
    {
        std::vector<TSample> train, test;
        splitDataset(dataset, folds, fold, train, test);

        std::cout<<"Testing fold "<<fold<<std::endl;
        double start = omp_get_wtime();
        KNN knn(train, k);
        std::vector<int> labels;
        double acc = classifyAndEvaluate(knn, test, labels);
        accuracy += acc;
        std::cout<<"Fold: "<<fold<<" Accuracy: "<<acc * 100<<"% completed in "<<omp_get_wtime() - start<<" seconds"<<std::endl;
    }

    return accuracy /= folds;
}

// Igual que fineTuning de main.cc. Recorre los k en orden y con ">" estricto, así que
// en caso de empate se queda con el k menor, como la secuencial.
int fineTuning(unsigned int minK, unsigned int maxK, const std::vector<TSample> &dataset, unsigned int folds)
{
    assert(minK >= 1 && maxK > minK);
    std::cout<<"Starting search for best K parameter in range ["<<minK<<", "<<maxK<<"] using "
             <<folds<<"-Folds Cross Validation with "<<dataset.size()<<" samples."<<std::endl;

    unsigned int bestK = minK;
    double bestAccuracy = 0.0;
    for (unsigned int k = minK; k <= maxK; k++)
    {
        std::cout<<"Testing k "<<k<<std::endl;
        double start = omp_get_wtime();
        double accuracy = validate(dataset, folds, k);
        std::cout<<"K: "<<k<<" Accuracy: "<<accuracy * 100<<"% completed in "<<omp_get_wtime() - start<<" seconds"<<std::endl;
        if (accuracy > bestAccuracy)
        {
            bestAccuracy = accuracy;
            bestK = k;
        }
    }

    return bestK;
}

// Igual que loadDataset de main.cc.
bool loadDataset(std::vector<TSample> &train, std::vector<TSample> &test)
{
    std::string img_path = "train/train-images-idx3-ubyte";
    std::string label_path = "train/train-labels-idx1-ubyte";
    if(!loadMnist(img_path.c_str(), label_path.c_str(), train))
    {
        std::cout<<"The training data could not be read"<<std::endl;
        return false;
    }

    img_path = "test/t10k-images-idx3-ubyte";
    label_path = "test/t10k-labels-idx1-ubyte";
    if(!loadMnist(img_path.c_str(), label_path.c_str(), test))
    {
        std::cout<<"The test data could not be read"<<std::endl;
        return false;
    }

    return true;
}

int main(int argc, char** argv)
{
    const unsigned minK = 1;
    unsigned maxK = 10, folds = 5;
    std::size_t tuningSamples = 20000;
    std::size_t testSamples = std::numeric_limits<std::size_t>::max();
    std::size_t finalTrainSamples = std::numeric_limits<std::size_t>::max();
    try
    {
        if (argc > 1) maxK = std::stoul(argv[1]);
        if (argc > 2) folds = std::stoul(argv[2]);
        if (argc > 3) tuningSamples = std::stoul(argv[3]);
        if (argc > 4) testSamples = std::stoul(argv[4]);
        if (argc > 5) finalTrainSamples = std::stoul(argv[5]);
    }
    catch (const std::exception &)
    {
        std::cerr << "Uso: knn_omp_bucles [maxK] [folds] [muestras_ajuste] [muestras_test] [entrenamiento_final]" << std::endl;
        return 1;
    }
    if (maxK <= minK || folds < 2)
    {
        std::cerr << "Se necesita maxK > 1 y folds >= 2" << std::endl;
        return 1;
    }

    omp_sched_t sched; int chunk;
    omp_get_schedule(&sched, &chunk);
    const char *schedName = sched == omp_sched_static ? "static" : sched == omp_sched_dynamic ? "dynamic"
                          : sched == omp_sched_guided ? "guided" : "auto";
    const int threads = omp_get_max_threads();
    std::cout<<"OpenMP: "<<threads<<" hilos, schedule("<<schedName<<", "<<chunk<<")"<<std::endl;

    // Load MNIST dataset.
    double totalStart = omp_get_wtime();
    std::vector<TSample> train;
    std::vector<TSample> test;
    if(!loadDataset(train, test))
    {
        return 1;
    }
    const double tLoad = omp_get_wtime() - totalStart;

    const std::size_t nTuning = std::min(train.size(), tuningSamples);
    const std::size_t nTest = std::min(test.size(), testSamples);
    const std::size_t nFinalTrain = std::min(train.size(), finalTrainSamples);
    if (folds > nTuning)
    {
        std::cerr << "Hay más particiones que muestras de ajuste" << std::endl;
        return 1;
    }

    // Fine tune the KNN classifier with training data.
    double start = omp_get_wtime();
    int k = fineTuning(minK, maxK, std::vector<TSample>(train.begin(), train.begin() + nTuning), folds);
    const double tTune = omp_get_wtime() - start;
    std::cout<<"Best k: "<<k<<" found in "<<tTune<<" seconds"<<std::endl;

    // Test the classifier with testing data.
    start = omp_get_wtime();
    std::vector<TSample> reducedTrain, reducedTest;
    const std::vector<TSample> *finalTrain = &train;
    const std::vector<TSample> *finalTest = &test;
    if(nFinalTrain < train.size())
    {
        reducedTrain.assign(train.begin(), train.begin() + nFinalTrain);
        finalTrain = &reducedTrain;
    }
    if(nTest < test.size())
    {
        reducedTest.assign(test.begin(), test.begin() + nTest);
        finalTest = &reducedTest;
    }
    std::vector<int> labels;
    KNN knn(*finalTrain, k);
    double accuracy = classifyAndEvaluate(knn, *finalTest, labels);
    const double tFinal = omp_get_wtime() - start;

    std::cout<<"Test accuracy: "<<accuracy<<" completed in "<<tFinal<<" seconds"<<std::endl;

    const double total = omp_get_wtime() - totalStart;
    std::cout<<"Total elapsed time "<<total<<" seconds"<<std::endl;

    // Línea legible por máquina, mismas columnas que knn_seq (np = número de hilos):
    // version,np,tuning,test,final_train,max_k,folds,best_k,test_acc,total_s,
    // load_s,tune_s,final_s,comm_s,nT,nE,restarts,wasted_s   (comm_s..wasted_s no aplican)
    char csv[512];
    std::snprintf(csv, sizeof csv, "CSV,knn_omp_bucles,%d,%zu,%zu,%zu,%u,%u,%d,%.6f,%.6f,%.6f,%.6f,%.6f,0.000000,,,,",
                  threads, nTuning, nTest, nFinalTrain, maxK, folds, k, accuracy, total, tLoad, tTune, tFinal);
    std::cout<<csv<<std::endl;

    return 0;
}
