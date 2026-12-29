# NeuroCore

Librería de redes neuronales multicapa en C++17, sin dependencias externas.

## Compilar e instalar (Linux)

```bash
g++ -std=c++17 -c -O3 NeuroCore.cpp -o neurocore.o
ar rcs libneurocore.a neurocore.o
sudo cp NeuroCore.hpp /usr/local/include/
sudo cp libneurocore.a /usr/local/lib/
<<<<<<< HEAD
```
=======
2. Para compilar cualquier proyecto que use NeuroCore:bash
g++ -O3 tu_programa.cpp -lneurocore -o programa
Usa el código con precaución.
>>>>>>> 1f3070f2b63ed4638e2861915f5b9d6688354476

Para compilar un programa que use la librería:

```bash
g++ -std=c++17 -O3 tu_programa.cpp -lneurocore -o programa
```

## Crear la red

```cpp
#include <NeuroCore.hpp>

int main() {
    std::vector<double> entradas = {0, 0};     // ejemplo de entrada
    std::vector<double> esperadas = {0};       // ejemplo de salida
    std::vector<double> neuronas = {2, 6, 1};  // neuronas por capa

    net::network red("ReLU", entradas, esperadas, neuronas, "LINEAL");
    red.asignar();  // crea los pesos y sesgos iniciales
}
```

| Dato | Qué es | Valores |
|---|---|---|
| 1 | Activación de las capas ocultas | `"ReLU"` o `"LINEAL"` |
| 2 | Entradas | Vector de números |
| 3 | Salidas esperadas | Vector de números |
| 4 | Neuronas por capa | Por ejemplo `{2, 6, 1}` |
| 5 | Activación de la salida | `"LINEAL"` o `"SOFTMAX"` |
