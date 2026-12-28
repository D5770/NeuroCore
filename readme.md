NeuroCore

Librería ligera de redes neuronales multicapa escrita desde cero en C++17, sin dependencias externas. Diseñada para ser rápida, minimalista y compilable como librería estática del sistema (libneurocore.a).

Instalación en Linux

1. Compila la librería estática e instala el encabezado y el binario en /usr/local/:bash
g++ -std=c++17 -c -O3 NeuroCore.cpp -o neurocore.o
ar rcs libneurocore.a neurocore.o
sudo cp NeuroCore.hpp /usr/local/include/
sudo cp libneurocore.a /usr/local/lib/
Usa el código con precaución.
2. Para compilar cualquier proyecto que use NeuroCore:bash
g++ -O3 tu_programa.cpp -lneurocore -o programa
Usa el código con precaución.

Cómo usarla


1. Incluir la librería e instanciar la red

Todo vive dentro del espacio de nombres net. Para crear una red necesitas definir:
• Función de activación: "ReLU" (usa Leaky ReLU en capas ocultas y salida lineal) o "LINEAL".
• Vectores iniciales: Un ejemplo de entradas y esperadas.
• Arquitectura (n_xcapa): Un vector con la cantidad de neuronas por capa (ej. {2, 6, 1} crea 2 entradas, 1 capa oculta de 6 neuronas y 1 neurona de salida).
cpp
#include <NeuroCore.hpp>
#include <iostream>
#include <vector>

int main() {
    // Dataset de ejemplo: Compuerta lógica XOR
    std::vector<std::vector<double>> X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    std::vector<std::vector<double>> Y = {{0},    {1},    {1},    {0}};

    // Arquitectura: 2 entradas -> 6 neuronas ocultas -> 1 salida
    std::vector<double> arquitectura = {2, 6, 1};

    // Crear la red e inicializar pesos y sesgos aleatorios
    net::network red("ReLU", X[0], Y[0], arquitectura);
    red.asignar();

    // Entrenamiento
    int epocas = 10000;
    double lr = 0.01;

    for (int e = 0; e < epocas; e++) {
        for (size_t i = 0; i < X.size(); i++) {
            red.entradas = X[i];
            red.esperadas = Y[i];
            std::vector<double> prediccion = red.procesar();
            red.entrenar(prediccion, lr);
        }
    }

    // Inferencia / Predicción
    for (size_t i = 0; i < X.size(); i++) {
        red.entradas = X[i];
        std::cout << X[i][0] << " XOR " << X[i][1] << " = " << red.procesar()[0] << "\n";
    }

    return 0;
}
Usa el código con precaución.

Métodos principales de net::network

• asignar(): Dimensiona la matriz 3D de pesos y genera los pesos ([-1, 1]) y sesgos ([-0.5, 0.5]) iniciales usando un generador congruencial lineal (LCG) integrado.
• procesar(): Ejecuta la propagación hacia adelante (forward pass) y devuelve un std::vector<double> con la predicción de la última capa.
• entrenar(prediccion, lr): Calcula el error, ejecuta backpropagation y actualiza todos los pesos y sesgos según la tasa de aprendizaje (lr).
• mostrar() / mostrar_pesos(): Imprime en consola la salida actual o los valores de los pesos por capa y neurona.

Cómo funciona por dentro


1. Estructura de datos

• Pesos (c_completa): Tensor 3D (std::vector<std::vector<std::vector<double>>>) indexado como [capa][neurona][peso_entrada].
• Sesgos (sesgos): Matriz 2D (std::vector<std::vector<double>>) donde cada neurona posee su propio sesgo independiente [capa][neurona].
• Historial de activaciones (salidas_capas): Matriz 2D que guarda la entrada inicial en el índice 0 y la salida activada de cada capa en capa + 1, permitiendo calcular derivadas y gradientes exactos en redes de cualquier profundidad.

2. Propagación hacia adelante (procesar)

Para cada neurona f de la capa cc, se calcula la suma ponderada más su sesgo individual:
\(z=\sum (w_{cc,f,c}\cdot x_{c})+b_{cc,f}\)
• Si funcion == "ReLU", las capas ocultas aplican Leaky ReLU (f(z) = z si z > 0, o 0.01z si z ≤ 0) para evitar el problema de neuronas muertas (Dying ReLU), mientras que la capa de salida permanece lineal.
• Si funcion == "LINEAL", todas las capas aplican la función identidad f(z) = z.

3. Retropropagación y entrenamiento (entrenar)

1. Delta de salida: Se calcula el error directo multiplicado por la derivada de la capa final:
\(\delta _{\text{salida}}=(\text{prediccion}-\text{esperado})\cdot f^{\prime }(z_{\text{salida}})\)
2. Propagación hacia atrás (Backpropagation): Recorriendo las capas ocultas desde c_completa.size() - 2 hasta 0, el error de la capa siguiente se multiplica por los pesos transpuestos y por la derivada de la capa oculta actual:
\(\delta _{cc,f}=\left(\sum _{c}w_{cc+1,c,f}\cdot \delta _{cc+1,c}\right)\cdot f^{\prime }(z_{cc+1,f})\)
3. Descenso de gradiente: Finalmente, cada peso y sesgo se ajusta en sentido opuesto al gradiente:
\(w_{cc,f,c}\leftarrow w_{cc,f,c}-(\text{lr}\cdot \delta _{cc,f}\cdot \text{entrada}_{cc,c})\)
\(b_{cc,f}\leftarrow b_{cc,f}-(\text{lr}\cdot \delta _{cc,f})\)
