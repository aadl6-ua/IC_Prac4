cmake_minimum_required(VERSION 3.15)
project(knn2_tareas LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Mismas optimizaciones que en la Práctica 3 (-O2) para todas las versiones.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")

find_package(OpenMP REQUIRED)

# Código del profesorado, común a todas las versiones (sin modificar).
set(KNN_SRC crossValidation.cc mnist.cc knn.cc sample.cc)

# Programa original del profesorado.
add_executable(cv main.cc ${KNN_SRC})
target_include_directories(cv PRIVATE ${PROJECT_SOURCE_DIR})

# Versión secuencial de referencia con el tamaño del problema como parámetro.
add_executable(knn_seq knn_seq.cpp ${KNN_SRC})
target_include_directories(knn_seq PRIVATE ${PROJECT_SOURCE_DIR})

# Tarea 2: estrategia basada en tareas OpenMP.
add_executable(knn_omp_tareas knn_omp_tareas.cpp ${KNN_SRC})
target_include_directories(knn_omp_tareas PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(knn_omp_tareas PRIVATE OpenMP::OpenMP_CXX)

include(CTest)
if(BUILD_TESTING)
  add_executable(knn2_tests tests.cc ${KNN_SRC})
  add_test(NAME knn2_tests COMMAND knn2_tests)
endif()
