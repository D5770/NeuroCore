#pragma once
#include <iostream>
#include <vector>
#include <string>
#include <cstdint>
#include <type_traits>

namespace net {
	double sum(std::vector<double> entry);
	uint64_t elevar(uint64_t a, int b);
	double radom(float min, float max, uint64_t semilla);

	class network {
		private:
			std::vector<std::vector<std::vector<double>>> c_completa;
			int c_pesos;
			std::string funcion;
			std::vector<double> sesgos;
			std::vector<double> n_xcapa;
			std::vector<std::vector<double>> salidas_capas;
		public:
		std::vector<double> esperadas;
		std::vector<double> entradas;
    		network();
    		network(int c_p, std::string func, std::vector<double> ent, std::vector<double> esp,
			 std::vector<double> sesg, std::vector<double> cxc);

			void colocar_pesos();
			std::vector<double> procesar();

			template <typename T>
			T relu(T entry) {
				if constexpr (std::is_arithmetic_v<T>) {
					if (entry <= static_cast<T>(0)) {
						entry = static_cast<T>(0);
					}
				} else if constexpr (std::is_same_v<T, std::vector<double>> || std::is_same_v<T, std::vector<float>>) {
					for (size_t i = 0; i < entry.size(); i++) {
						if (entry[i] <= 0) {
							entry[i] = 0;
						}
					}
				}
				return entry;
			}

			double lineal(double entry);
			// DERIVADAS
			std::vector<double> relu_derivada(std::vector<double> entry);
			std::vector<double> lineal_derivada(std::vector<double> entry);
			// ENTRENAR
			void entrenar(std::vector<double> prediccion, double lr);
			void mostrar();
			void mostrar_pesos();
	};
}
