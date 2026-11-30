// Tarea 0: comprobar que se compila y ejecuta con OpenMP y que se puede cambiar el número de hilos.
// Es el ejemplo del enunciado más una línea por hilo.
// Compilar:  g++ -O2 -fopenmp hola_omp.cpp -o hola_omp      (en el Mac: g++-16)
// Ejecutar:  OMP_NUM_THREADS=4 ./hola_omp
#include <omp.h>
#include <vector>
#include <iostream>

int main() {
    #pragma omp parallel
    {
        #pragma omp critical
        std::cout << "Hilo " << omp_get_thread_num() << " de " << omp_get_num_threads() << "\n";
    }

    const int N = 100000;
    std::vector<double> valores(N);
    double inicio = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i)
        valores[i] = 2.0 * i;
    std::cout << "Tiempo: " << omp_get_wtime() - inicio << " s\n";
}
