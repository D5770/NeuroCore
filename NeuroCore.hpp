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
			std::string funcion;
			std::vector<std::vector<double>> sesgos;
			std::vector<double> n_xcapa;
			std::vector<std::vector<double>> salidas_capas;
			std::string funcion_final;
		public:
		std::vector<double> esperadas;
		std::vector<double> entradas;
    		network();
    		network(std::string func, std::vector<double> ent, std::vector<double> esp, std::vector<double> cxc,std::string ff);

			void asignar();
			std::vector<double> procesar();
			// FUNCIONES DE ACTIVACIÓN

			double relu(double entry);
			double lineal(double entry);
			std::vector<double> softmax(std::vector<double> entry);
			// DERIVADAS
			std::vector<double> relu_derivada(std::vector<double> entry);
			std::vector<double> lineal_derivada(std::vector<double> entry);
			std::vector<double> softmax_derivada(const std::vector<double>& salida);
			// ENTRENAR
			void entrenar(std::vector<double> prediccion, double lr);
			void mostrar();
			void mostrar_pesos();
	};
}
