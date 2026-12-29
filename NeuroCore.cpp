#include "NeuroCore.hpp"
#include <vector>
#include <string>
#include <cstdint>
#include <type_traits>
#include <iostream>
#include <cmath>
namespace net{
double sum(std::vector<double> entry){
	double suma = 0;
	for(int i=0;i<entry.size();i++){
		suma+=entry[i];
	}
	return suma;
}
uint64_t elevar(uint64_t a, int b){
	uint64_t a2 = a;
	if(b <= 0) return 1;
	for(int i = 0; i < b; i++){
		a *= a2;
	}
	return a;
}
uint64_t x = 0;
double radom(float min, float max, uint64_t semilla){
        uint64_t a = 1103515245;
        uint64_t c = 12345;
	static uint64_t m = 0;
	static int ini = 0;
	if(ini == 0){
		ini = 1;
		m = elevar(2,32);
		x = semilla;
	}
	x = (a * x + c) % m;
	double randint = min + ((double)x / m) * (max - min);
	return randint;
}

// CLASS
	std::vector<std::vector<std::vector<double>>> c_completa;
	std::string funcion;
	std::vector<double> entradas;
	std::vector<double> esperadas;
	std::vector<double> sesgos;
	std::vector<double> n_xcapa;
	std::vector<std::vector<double>> salidas_capas;
	std::string funcion_final;

	network::network() {}
	network::network(std::string func, std::vector<double> ent, std::vector<double> esp,std::vector<double> nxc,std::string ff){
		funcion = func;entradas = ent; esperadas = esp;
		n_xcapa = nxc;funcion_final = ff;
	}
	// FUNCIONES
	void network::asignar(){
		uint64_t semilla = 1798235580000;
		c_completa.resize(n_xcapa.size() - 1);
		for(int cc=0;cc<c_completa.size();cc++){
			c_completa[cc].resize(n_xcapa[cc + 1], std::vector<double>(n_xcapa[cc]));
			for(int f=0;f<c_completa[cc].size();f++){
				for(int c=0;c<c_completa[cc][f].size();c++){
					c_completa[cc][f][c] = radom(-0.05,0.5,semilla);
				}
			}
		}
		sesgos.clear();
		sesgos.resize(c_completa.size());
		for(size_t cc=0;cc<c_completa.size();cc++){
			sesgos[cc].resize(c_completa[cc].size());
			for(size_t f=0;f<c_completa[cc].size();f++){
				sesgos[cc][f] = radom(-0.5,0.5,semilla);
			}
		}
	}
	std::vector<double> network::procesar(){
		salidas_capas.clear();
		salidas_capas.push_back(entradas);
		std::vector<double> salida_actual = entradas;
		for(int cc = 0; cc < c_completa.size();cc++){
			std::vector<double> final = {};
			for(int f = 0; f < c_completa[cc].size();f++){
				double actual = 0;
				for(int c = 0; c < c_completa[cc][f].size();c++){
					actual += c_completa[cc][f][c] * salida_actual[c];
				}
				actual += sesgos[cc][f];
				if(funcion == "ReLU" && cc < c_completa.size()-1){
					actual = relu(actual);
				}else if(funcion == "LINEAL"){
					actual = lineal(actual);
				}
				final.push_back(actual);
			}
			salida_actual = final;
			salidas_capas.push_back(salida_actual);
			if(cc == c_completa.size()-1){
				if(funcion_final == "SOFTMAX"){
					salida_actual = softmax(salida_actual);
				}
			}
		}
		salidas_capas.push_back(salida_actual);
		return salida_actual;
	}
	// ACTIVACION
	double network::relu(double entry){
		if(entry <= 0){
			entry = 0.01 * entry;
		}
		return entry;
	}
	double network::lineal(double entry){
		return entry;
	}
	std::vector<double> network::softmax(std::vector<double> entry){
		std::vector<double> guarda = {};
		double max_value = entry[0];
		for(int i=0;i<entry.size();i++){
			if(entry[i] > max_value){
				max_value = entry[i];
			}
		}
		for(int i=0;i<entry.size();i++){
			guarda.push_back(std::exp(entry[i] - max_value));
		}
		double suma = sum(guarda);
		for(int i=0;i<guarda.size();i++){
			guarda[i] /= suma;
		}
		return guarda;
	}
	// DERIVADAS
	std::vector<double> network::relu_derivada(std::vector<double> entry){
		for(int i=0;i<entry.size();i++){
			if(entry[i] <= 0){
				entry[i] = 0.01;
			}else{
				entry[i] = 1.0;
			}
		}
		return entry;
	}
	std::vector<double> network::lineal_derivada(std::vector<double> entry){
		for(int i=0;i<entry.size();i++){
			entry[i] = 1;
		}
		return entry;
	}
	std::vector<double> network::softmax_derivada(const std::vector<double>& salida) {
    		std::vector<double> derivadas(salida.size(), 0.0);
    		for (int i = 0; i < salida.size(); i++) {
        		derivadas[i] = salida[i] * (1.0 - salida[i]);
    		}
    		return derivadas;
	}



	// ENTRENAR
	void network::entrenar(std::vector<double> prediccion,double lr){ //LR = LEARNING RATE
//		CONSEGUIR EL ERROR
		std::vector<double> errores = {};
		for(int i=0;i<esperadas.size();i++){
			double error_actual = prediccion[i] - esperadas[i];
			errores.push_back(error_actual);
		}

//		CONSEGUIR DERIVADAS
		std::vector<double> derivada_ne = {}; // PROBAMOS CAMBIAR VECTOR 2D A 1D
		if(funcion_final == "LINEAL"){
	 		derivada_ne = lineal_derivada(prediccion);
		}else if(funcion_final == "SOFTMAX"){
			derivada_ne = softmax_derivada(prediccion);
		}
//		CONSEGUIR DELTA FINAL
		std::vector<double> deltas_salidas;
		for(int i=0;i<prediccion.size();i++){
			double delta_actual = 0.0;
			if(funcion_final == "SOFTMAX"){
				delta_actual = prediccion[i] - esperadas[i];
			}else if(funcion_final == "LINEAL"){
				delta_actual = (prediccion[i] - esperadas[i]) * derivada_ne[i];
			}
			deltas_salidas.push_back(delta_actual);
		}
//		CONSEGUIR DELTAS DE CAPAS DE ATRAS
		std::vector<double> all_deltas = deltas_salidas;
		std::vector<double> sumado = {};
		std::vector<double> pre_suma = {};
		std::vector<double> capa_deltas_siguientes = deltas_salidas;
		double actual = 0;
		for(int cc=(int)c_completa.size()-2;cc>=0;cc--){
			sumado.clear();
			std::vector<double> derivada_oculta = {};
			if(funcion == "ReLU"){
				derivada_oculta = relu_derivada(salidas_capas[cc + 1]);
			}else if(funcion == "LINEAL"){
				derivada_oculta = lineal_derivada(salidas_capas[cc + 1]);
			}
			for(int f=0;f<c_completa[cc].size();f++){
				double delta_actual = 0;
				for(int c=0;c<capa_deltas_siguientes.size();c++){
					double error_prop = 0.0;
					error_prop = c_completa[cc+1][c][f] * capa_deltas_siguientes[c];
					pre_suma.push_back(error_prop);
				}
				actual = sum(pre_suma) * derivada_oculta[f];
				sumado.push_back(actual);
				pre_suma.clear();
			}
			capa_deltas_siguientes = sumado;
			all_deltas.insert(all_deltas.begin(), sumado.begin(), sumado.end());
		}
//		ENTRENAR PESOS Y SESGOS
		int idx_delta = 0;
		for(int cc=0;cc<(int)c_completa.size();cc++){
			double suma_delta_capa = 0;
			for(int f=0;f<(int)c_completa[cc].size();f++){
				double delta_actual = all_deltas[idx_delta++];
				suma_delta_capa += delta_actual;
				for(int c=0;c<(int)c_completa[cc][f].size();c++){
					c_completa[cc][f][c] -= (lr * delta_actual * salidas_capas[cc][c]);
					//if(cc == 0){
						//c_completa[cc][f][c] -= (lr * delta_actual * entradas[c]);
					//}else{
						//c_completa[cc][f][c] -= (lr * delta_actual * prediccion[c]);
					//}
				}
			sesgos[cc][f] -= (lr * delta_actual);
			}
		}
	}
	void network::mostrar(){
		std::vector<double> procesado = procesar();
		for(int i=0;i<procesado.size();i++){
			std::cout<<procesado[i]<<"\n";
		}
	}
	void network::mostrar_pesos(){
		for(int cc=0;cc<c_completa.size();cc++){
			std::cout<<"[CPP] Capa # "<<cc<<"\n";
			for(int f=0;f<c_completa[cc].size();f++){
				std::cout<<"[CPP] Neurona # "<<f<<"\n";
				for(int c=0;c<c_completa[cc][f].size();c++){
					std::cout<<"[CPP] Peso # "<<c<<"\n";
					std::cout<<c_completa[cc][f][c]<<"\n";
				}
			}
		}
	}

}



