/*
 * Tsunami-HySEA Monte Carlo Edition
 * Copyright (C) 2010-2026 Universidad de Málaga (EDANYA Research Group), Spain
 * https://www.uma.es/edanya - edanya@uma.es
 *
 * SPDX-FileCopyrightText: 2010-2026 Universidad de Málaga (EDANYA Research Group)
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-EDANYA-Commercial
 *
 * Free for noncommercial use under the PolyForm Noncommercial License 1.0.0.
 * Commercial use requires a license from the Universidad de Málaga.
 * See LICENSE and LICENSING.md in the root of the repository.
 */

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <fstream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include "Timestep.cu"
#include "Metrics.cu"
#include "Deformacion.cu"
#include "FriccionVariable.cu"
#include "netcdf.cu"

/*******************************/
/* Hebra de guardado en NetCDF */
/*******************************/

std::thread hebraNetCDF;
std::mutex mtx;
bool terminarHebraNetCDF;
double tiempoAGuardar;
// Si los datos que se van a escribir en NetCDF ya están en datosVolumenesNivel
bool datosPreparados;
std::condition_variable cv_datosPreparados;
// Si ya se han terminado de escribir los datos en el fichero NetCDF
bool escrituraTerminada;
std::condition_variable cv_escrituraTerminada;

void guardarNetCDFNivel(int nivel, int submalla, VariablesGuardado guardarVariables[MAX_LEVELS][MAX_GRIDS_LEVEL],
			double2 *datosVolumenes_1, double2 *datosVolumenes_2, float *vec1, float *vec2, float *vec3, int num,
			int num_volx, int nx_nc, int ny_nc, int inix, int iniy, int inix_nc, int iniy_nc, int npics, double Hmin,
			double tiempo_act, double epsilon_h, double H, double Q, double T)
{
	double tiempo = tiempo_act*T;
	double h, ux, uy;
	double maxheps, factor;
	double2 datos, q;
	VariablesGuardado *var;
	int i, j;
	int pos, ind;
	int desp;

	num_volx = num_volx + 4;
	desp = 2*num_volx;
	writeTimeNC(nivel, submalla, num, tiempo);
	var = &(guardarVariables[nivel][submalla]);
	// eta
	if (var->eta != 0) {
		for (j=0; j<ny_nc; j++) {
			pos = desp + (iniy + j*npics)*num_volx + 2;  // El último 2 es el offsetX
			for (i=0; i<nx_nc; i++) {
				datos = datosVolumenes_1[pos + (inix + i*npics)];
				vec1[j*nx_nc + i] = (float) ((datos.x < epsilon_h) ? -9999.0 : (datos.x - datos.y - Hmin)*H);
			}
		}
		writeEtaNC(nivel, submalla, nx_nc, ny_nc, inix_nc, iniy_nc, num, vec1);
	}
	// Velocidades
	if ((var->velocidades != 0) || (var->modulo_velocidades != 0) || (var->flujo_momento != 0)) {
		for (j=0; j<ny_nc; j++) {
			pos = desp + (iniy + j*npics)*num_volx + 2;
			for (i=0; i<nx_nc; i++) {
				ind = pos + (inix + i*npics);
				h = datosVolumenes_1[ind].x;
				q = datosVolumenes_2[ind];
				if (h < epsilon_h) {
					maxheps = epsilon_h;  // maxheps = max(h,epsilon_h)
					factor = M_SQRT2*h / sqrt(h*h*h*h + maxheps*maxheps*maxheps*maxheps)*(Q/H);
				}
				else {
					factor = Q/(h*H);
				}
				vec1[j*nx_nc + i] = (float) (factor*q.x);
				vec2[j*nx_nc + i] = (float) (factor*q.y);
			}
		}
	}
	if (var->velocidades != 0) {
		writeUxNC(nivel, submalla, nx_nc, ny_nc, inix_nc, iniy_nc, num, vec1);
		writeUyNC(nivel, submalla, nx_nc, ny_nc, inix_nc, iniy_nc, num, vec2);
	}
	// Módulo de la velocidad
	if (var->modulo_velocidades != 0) {
		for (j=0; j<ny_nc; j++) {
			for (i=0; i<nx_nc; i++) {
				ind = j*nx_nc + i;
				ux = (double) vec1[ind];
				uy = (double) vec2[ind];
				vec3[ind] = (float) sqrt(ux*ux + uy*uy);
			}
		}
		writeUNC(nivel, submalla, nx_nc, ny_nc, inix_nc, iniy_nc, num, vec3);
	}
	// Flujo de momento
	if (var->flujo_momento != 0) {
		for (j=0; j<ny_nc; j++) {
			pos = desp + (iniy + j*npics)*num_volx + 2;
			for (i=0; i<nx_nc; i++) {
				q = datosVolumenes_2[pos + (inix + i*npics)];
				vec1[j*nx_nc + i] *= q.x*Q;
				vec2[j*nx_nc + i] *= q.y*Q;
			}
		}
		writeFluxxNC(nivel, submalla, nx_nc, ny_nc, inix_nc, iniy_nc, num, vec1);
		writeFluxyNC(nivel, submalla, nx_nc, ny_nc, inix_nc, iniy_nc, num, vec2);
	}
}

void funcionHebraNetCDF(TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL], int numNiveles, double2 **datosVolumenesNivel_1,
			double2 **datosVolumenesNivel_2, int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numSubmallasNivel,
			bool crearFicheroNetCDF[MAX_LEVELS][MAX_GRIDS_LEVEL], VariablesGuardado guardarVariables[MAX_LEVELS][MAX_GRIDS_LEVEL],
			bool *guardarEstadoActualNetCDF, float *vec1, float *vec2, float *vec3, int *num, int nx_nc[MAX_LEVELS][MAX_GRIDS_LEVEL],
			int ny_nc[MAX_LEVELS][MAX_GRIDS_LEVEL], int inix[MAX_LEVELS][MAX_GRIDS_LEVEL], int iniy[MAX_LEVELS][MAX_GRIDS_LEVEL],
			int inix_nc[MAX_LEVELS][MAX_GRIDS_LEVEL], int iniy_nc[MAX_LEVELS][MAX_GRIDS_LEVEL], int npics, double Hmin,
			double epsilon_h, double H, double Q, double T)
{
	int l, i, pos;
	int nvx, nvy;

#if (FILE_WRITING_MODE == 1)
	// Escritura síncrona de ficheros NetCDF
	for (l=0; l<numNiveles; l++) {
		if (guardarEstadoActualNetCDF[l]) {
			pos = 0;
			for (i=0; i<numSubmallasNivel[l]; i++) {
				if (datosClusterCPU[l][i].iniy != -1) {
					nvx = datosClusterCPU[l][i].numVolx;
					nvy = datosClusterCPU[l][i].numVoly;
					if (crearFicheroNetCDF[l][i]) {
						guardarNetCDFNivel(l, i, guardarVariables, datosVolumenesNivel_1[l]+pos, datosVolumenesNivel_2[l]+pos,
							vec1, vec2, vec3, num[l], nvx, nx_nc[l][i], ny_nc[l][i], inix[l][i], iniy[l][i], inix_nc[l][i],
							iniy_nc[l][i], npics, Hmin, tiempoAGuardar, epsilon_h, H, Q, T);
					}
					pos += (nvx+4)*(nvy+4);
				}
			}
			num[l] = num[l] + 1;
		}
	}
#else
	// Escritura asíncrona de ficheros NetCDF
	while (! terminarHebraNetCDF) {
		std::unique_lock<std::mutex> lock(mtx);
		cv_datosPreparados.wait(lock, [](){ return datosPreparados; });
		datosPreparados = false;

		if (! terminarHebraNetCDF) {
			for (l=0; l<numNiveles; l++) {
				if (guardarEstadoActualNetCDF[l]) {
					pos = 0;
					for (i=0; i<numSubmallasNivel[l]; i++) {
						if (datosClusterCPU[l][i].iniy != -1) {
							nvx = datosClusterCPU[l][i].numVolx;
							nvy = datosClusterCPU[l][i].numVoly;
							if (crearFicheroNetCDF[l][i]) {
								guardarNetCDFNivel(l, i, guardarVariables, datosVolumenesNivel_1[l]+pos, datosVolumenesNivel_2[l]+pos,
									vec1, vec2, vec3, num[l], nvx, nx_nc[l][i], ny_nc[l][i], inix[l][i], iniy[l][i], inix_nc[l][i],
									iniy_nc[l][i], npics, Hmin, tiempoAGuardar, epsilon_h, H, Q, T);
							}
							pos += (nvx+4)*(nvy+4);
						}
					}
					num[l] = num[l] + 1;
				}
			}
		}

		escrituraTerminada = true;
		lock.unlock();
		cv_escrituraTerminada.notify_one();
	}
#endif
}

bool hayQueGuardarEstadoActualEnAlgunNivel(int numNiveles, double tiempoAct, double *sigTiempoGuardarNetCDF,
			double *tiempoGuardarNetCDF, bool hayQueCrearAlgunFicheroNetCDF)
{
	bool guardar = false;
	int l;

	if (hayQueCrearAlgunFicheroNetCDF) {
		l = 0;
		while ((l < numNiveles) && (! guardar)) {
			if ((tiempoGuardarNetCDF[l] >= 0.0) && (tiempoAct >= sigTiempoGuardarNetCDF[l]))
				guardar = true;
			else
				l++;
		}
	}

	return guardar;
}

void asignarGuardarEstadoActualNetCDF(int numNiveles, double tiempoAct, double *sigTiempoGuardarNetCDF,
			double *tiempoGuardarNetCDF, bool *guardarEstadoActualNetCDF)
{
	int l;

	for (l=0; l<numNiveles; l++) {
		if ((tiempoGuardarNetCDF[l] >= 0.0) && (tiempoAct >= sigTiempoGuardarNetCDF[l])) {
			sigTiempoGuardarNetCDF[l] += tiempoGuardarNetCDF[l];
			guardarEstadoActualNetCDF[l] = true;
		}
		else {
			guardarEstadoActualNetCDF[l] = false;
		}
	}
}

/*********************/
/* Series de tiempos */
/*********************/

#if (INGV == 1)
// Formato del fichero NetCDF de serie de tiempos:
// Para cada punto:
//   <longitud>
//   <latitud>
//   <batimetría (original si okada_flag es SEA_SURFACE_FROM_FILE o GAUSSIAN; deformada si okada_flag es OKADA_STANDARD, OKADA_STANDARD_FROM_FILE,
//                OKADA_TRIANGULAR, OKADA_TRIANGULAR_FROM_FILE o DEFORMATION_FROM_FILE)
//   <eta mínima>
//   <eta máxima>
// Para cada tiempo:
//   Para cada punto:
//     <eta punto 1> <u punto 1> <v punto 1> ... <eta punto n> <u punto n> <v punto n>
#else
// Formato del fichero NetCDF de serie de tiempos:
// Para cada punto:
//   <longitud>
//   <latitud>
//   <batimetría (original si okada_flag es SEA_SURFACE_FROM_FILE; deformada si okada_flag es OKADA_STANDARD o OKADA_STANDARD_FROM_FILE)
//   <eta mínima>
//   <eta máxima>
// Para cada tiempo:
//   Para cada punto:
//     <eta punto 1> <u punto 1> <v punto 1> ... <eta punto n> <u punto n> <v punto n>
#endif
void obtenerBatimetriaParaSerieTiempos(double2 *datosVolumenesNivel_1, int numPuntosGuardar, int2 *posicionesVolumenesGuardado,
			float *profPuntosGuardado, float *profPuntosGuardadoGlobal, double Hmin, double H, int id_hebra, MPI_Comm comm_cartesiano)
{
	float val = -9999.0f;
	int i;

	for (i=0; i<numPuntosGuardar; i++) {
		if (posicionesVolumenesGuardado[i].x != -1)
			profPuntosGuardado[i] = (float) ((datosVolumenesNivel_1[i].y + Hmin)*H);
	}

	// La hebra 0 obtiene la batimetría de cada punto de guardado y actualiza el fichero
//	MPI_Reduce(profPuntosGuardado, profPuntosGuardadoGlobal, numPuntosGuardar, MPI_FLOAT, MPI_MIN, 0, comm_cartesiano);

	if (id_hebra == 0) {
		for (i=0; i<numPuntosGuardar; i++) {
profPuntosGuardadoGlobal[i] = profPuntosGuardado[i];
			if (profPuntosGuardadoGlobal[i] > 1e20f)
				profPuntosGuardadoGlobal[i] = val;
		}
	}
}

void guardarSerieTiemposNivel0(double2 *datosVolumenesNivel_1, double2 *datosVolumenesNivel_2,
			int numPuntosGuardar, int2 *posicionesVolumenesGuardado, float *etaPuntosGuardado,
			float *etaPuntosGuardadoGlobal, float *uPuntosGuardado, float *uPuntosGuardadoGlobal,
			float *vPuntosGuardado, float *vPuntosGuardadoGlobal, float *etaMinPuntosGuardadoGlobal,
			float *etaMaxPuntosGuardadoGlobal, double Hmin, int num_ts, double tiempo_act,
			double H, double Q, double T, int id_hebra, MPI_Comm comm_cartesiano)
{
	double tiempo = tiempo_act*T;
	float val = -9999.0f;
	double h;
	int i;

	for (i=0; i<numPuntosGuardar; i++) {
		if (posicionesVolumenesGuardado[i].x != -1) {
			h = datosVolumenesNivel_1[i].x;
			etaPuntosGuardado[i] = (float) ((h - datosVolumenesNivel_1[i].y - Hmin)*H);
			uPuntosGuardado[i] = (float) (datosVolumenesNivel_2[i].x*Q/H);
			vPuntosGuardado[i] = (float) (datosVolumenesNivel_2[i].y*Q/H);
		}
	}

	// La hebra 0 obtiene la eta, u y v de cada punto de guardado y actualiza el fichero, etaMinPuntosGuardadoGlobal
	// y etaMaxPuntosGuardadoGlobal
//	MPI_Reduce(etaPuntosGuardado, etaPuntosGuardadoGlobal, numPuntosGuardar, MPI_FLOAT, MPI_MIN, 0, comm_cartesiano);
//	MPI_Reduce(uPuntosGuardado, uPuntosGuardadoGlobal, numPuntosGuardar, MPI_FLOAT, MPI_MIN, 0, comm_cartesiano);
//	MPI_Reduce(vPuntosGuardado, vPuntosGuardadoGlobal, numPuntosGuardar, MPI_FLOAT, MPI_MIN, 0, comm_cartesiano);

	if (id_hebra == 0) {
		for (i=0; i<numPuntosGuardar; i++) {
etaPuntosGuardadoGlobal[i] = etaPuntosGuardado[i];
uPuntosGuardadoGlobal[i] = uPuntosGuardado[i];
vPuntosGuardadoGlobal[i] = vPuntosGuardado[i];
			if (etaPuntosGuardadoGlobal[i] < 1e20f) {
				etaMinPuntosGuardadoGlobal[i] = min(etaPuntosGuardadoGlobal[i], etaMinPuntosGuardadoGlobal[i]);
				etaMaxPuntosGuardadoGlobal[i] = max(etaPuntosGuardadoGlobal[i], etaMaxPuntosGuardadoGlobal[i]);
			}
			else {
				etaPuntosGuardadoGlobal[i] = val;
				uPuntosGuardadoGlobal[i] = val;
				vPuntosGuardadoGlobal[i] = val;
				etaMinPuntosGuardadoGlobal[i] = val;
				etaMaxPuntosGuardadoGlobal[i] = val;
			}
		}
		writeStateTimeSeriesNC(num_ts, (float) tiempo, numPuntosGuardar, etaPuntosGuardadoGlobal,
			uPuntosGuardadoGlobal, vPuntosGuardadoGlobal);
	}
}

/*********************/
/* Tamaños de bloque */
/*********************/

void obtenerTamBloquesKernel(int num_volx, int num_voly, dim3 *blockGridVer1, dim3 *blockGridVer2, dim3 *blockGridVerCom,
			dim3 *blockGridHor1, dim3 *blockGridHor2, dim3 *blockGridHorCom, dim3 *blockGridEst)
{
	int num_aristas_ver1, num_aristas_ver2;
	int num_aristas_hor1, num_aristas_hor2;

	// Número de aristas verticales y horizontales
	num_aristas_ver1 = (num_volx/2 + 1)*num_voly;
	num_aristas_ver2 = (num_volx&1 == 0) ? num_volx*num_voly/2 : num_aristas_ver1;
	num_aristas_hor1 = (num_voly/2 + 1)*num_volx;
	num_aristas_hor2 = (num_voly&1 == 0) ? num_volx*num_voly/2 : num_aristas_hor1;

	blockGridVer1->x = iDivUp(num_aristas_ver1/num_voly, NUM_HEBRAS_ANCHO_ARI);
	blockGridVer1->y = iDivUp(num_voly, NUM_HEBRAS_ALTO_ARI);
	blockGridVer2->x = iDivUp(num_aristas_ver2/num_voly, NUM_HEBRAS_ANCHO_ARI);
	blockGridVer2->y = iDivUp(num_voly, NUM_HEBRAS_ALTO_ARI);
	blockGridVerCom->x = 1;
	blockGridVerCom->y = iDivUp(num_voly, NUM_HEBRAS_ALTO_ARI_COM);

	blockGridHor1->x = iDivUp(num_volx, NUM_HEBRAS_ANCHO_ARI);
	blockGridHor1->y = iDivUp(num_aristas_hor1/num_volx, NUM_HEBRAS_ALTO_ARI);
	blockGridHor2->x = iDivUp(num_volx, NUM_HEBRAS_ANCHO_ARI);
	blockGridHor2->y = iDivUp(num_aristas_hor2/num_volx, NUM_HEBRAS_ALTO_ARI);
	blockGridHorCom->x = iDivUp(num_volx, NUM_HEBRAS_ANCHO_ARI_COM);
	blockGridHorCom->y = 1;

	// Tamaño del grid en el cálculo del nuevo estado
	blockGridEst->x = iDivUp(num_volx, NUM_HEBRAS_ANCHO_EST);
	blockGridEst->y = iDivUp(num_voly, NUM_HEBRAS_ALTO_EST);
}

void obtenerTamBloqueKernelFan(int num_volx, int num_voly, dim3 *blockGridFan)
{
	// Tamaño del grid en el cálculo de los volúmenes fantasma del nivel 1
	blockGridFan->x = iDivUp(num_volx, NUM_HEBRAS_ANCHO_EST);
	blockGridFan->y = iDivUp(num_voly, NUM_HEBRAS_ALTO_EST);
}

#if (INGV == 1)

/*************/
/* Gaussiana */
/*************/

void aplicarGaussiana(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
		tipoDatosSubmalla datosNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		int *numSubmallasNivel, double2 **d_datosVolumenesNivel_1, double lonGauss, double latGauss, double heightGauss,
		double sigmaGauss, dim3 blockGridEstNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], dim3 threadBlockEst,
		double H, cudaStream_t *streams, int nstreams)
{
	int i, l;
	int pos, nvx, nvy;
	int inix, iniy;
	tipoDatosSubmalla *tds;

	for (l=0; l<numNiveles; l++) {
		pos = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			inix = datosClusterCPU[l][i].inix;
			iniy = datosClusterCPU[l][i].iniy;
			if (iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				tds = &(datosNivel[l][i]);
				aplicarGaussianaGPU<<<blockGridEstNivel[l][i], threadBlockEst, 0, streams[i&nstreams]>>>(d_datosVolumenesNivel_1[l]+pos,
					nvx, nvy, tds->longitud[inix], tds->longitud[inix+nvx-1], tds->latitud[iniy], tds->latitud[iniy+nvy-1],
					lonGauss, latGauss, heightGauss, sigmaGauss, H);
				pos += (nvx + 4)*(nvy + 4);
			}
		}
	}
}

#endif

/************************/
/* Continuar simulación */
/************************/

void cargarDatosMetricasGPU(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL], int okada_flag,
		double *datosGRD, float *vec1, float *vec2, double **d_eta1MaximaNivel, double **d_moduloVelocidadMaximaNivel,
		double **d_moduloCaudalMaximoNivel, double **d_flujoMomentoMaximoNivel, double **d_eta1InicialNivel,
		double **d_tiemposLlegadaNivel, bool reservarEta1Inicial, double Hmin, double H, double Q, double T,
		int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numSubmallasNivel, bool guardarEtaMax,
		bool guardarModuloVelocidadMax, bool guardarModuloCaudalMax, bool guardarFlujoMomentoMax, bool guardarTiemposLlegada,
		string prefijo[MAX_LEVELS][MAX_GRIDS_LEVEL], VariablesGuardado guardarVariables[MAX_LEVELS][MAX_GRIDS_LEVEL],
		int64_t *tam_datosVolDoubleNivel, dim3 blockGridEstNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		MPI_Comm comunicadores[MAX_LEVELS][MAX_GRIDS_LEVEL], dim3 threadBlockEst, cudaStream_t *streams, int nstreams)
{
	int l, i, j, pos;
	int nvx, nvy;
	double eta_max, eta;
	double bati_orig, bati_deform;

	for (l=0; l<numNiveles; l++) {
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1)
				abrirGRD(((prefijo[l][i])+".nc").c_str(), l, i, comunicadores[l][i]);
		}
	}
	if (guardarEtaMax) {
		// Eta1 máxima
		for (l=0; l<numNiveles; l++) {
			pos = 0;
			for (i=0; i<numSubmallasNivel[l]; i++) {
				if (datosClusterCPU[l][i].iniy != -1) {
					nvx = datosClusterCPU[l][i].numVolx;
					nvy = datosClusterCPU[l][i].numVoly;
					if (guardarVariables[l][i].eta_max != 0) {
						leerAmplitudMaximaNetCDF(l, i, datosClusterCPU[l][i].inix, datosClusterCPU[l][i].iniy, nvx, nvy, vec1);
						for (j=0; j<nvx*nvy; j++) {
							eta_max = (double) vec1[j];
							datosGRD[pos+j] = ((fabs(eta_max + 9999.0) < EPSILON) ? -1e30 : eta_max/H + Hmin);
						}
					}
					pos += (nvx + 4)*(nvy + 4);
				}
			}
			cudaMemcpy(d_eta1MaximaNivel[l], datosGRD, tam_datosVolDoubleNivel[l], cudaMemcpyHostToDevice);
		}
	}
	if (guardarModuloVelocidadMax) {
		// Módulo de velocidad máxima
		for (l=0; l<numNiveles; l++) {
			pos = 0;
			for (i=0; i<numSubmallasNivel[l]; i++) {
				if (datosClusterCPU[l][i].iniy != -1) {
					nvx = datosClusterCPU[l][i].numVolx;
					nvy = datosClusterCPU[l][i].numVoly;
					if (guardarVariables[l][i].modulo_velocidades_max != 0) {
						leerModuloVelocidadMaximaNetCDF(l, i, datosClusterCPU[l][i].inix, datosClusterCPU[l][i].iniy, nvx, nvy, vec1);
						for (j=0; j<nvx*nvy; j++)
							datosGRD[pos+j] = (double) (vec1[j]*(Q/H));
					}
					pos += (nvx + 4)*(nvy + 4);
				}
			}
			cudaMemcpy(d_moduloVelocidadMaximaNivel[l], datosGRD, tam_datosVolDoubleNivel[l], cudaMemcpyHostToDevice);
		}
	}
	if (guardarModuloCaudalMax) {
		// Módulo de caudal máximo
		for (l=0; l<numNiveles; l++) {
			pos = 0;
			for (i=0; i<numSubmallasNivel[l]; i++) {
				if (datosClusterCPU[l][i].iniy != -1) {
					nvx = datosClusterCPU[l][i].numVolx;
					nvy = datosClusterCPU[l][i].numVoly;
					if (guardarVariables[l][i].modulo_caudales_max != 0) {
						leerModuloCaudalMaximoNetCDF(l, i, datosClusterCPU[l][i].inix, datosClusterCPU[l][i].iniy, nvx, nvy, vec1);
						for (j=0; j<nvx*nvy; j++)
							datosGRD[pos+j] = (double) (vec1[j]*Q);
					}
					pos += (nvx + 4)*(nvy + 4);
				}
			}
			cudaMemcpy(d_moduloCaudalMaximoNivel[l], datosGRD, tam_datosVolDoubleNivel[l], cudaMemcpyHostToDevice);
		}
	}
	if (guardarFlujoMomentoMax) {
		// Flujo de momento máximo
		for (l=0; l<numNiveles; l++) {
			pos = 0;
			for (i=0; i<numSubmallasNivel[l]; i++) {
				if (datosClusterCPU[l][i].iniy != -1) {
					nvx = datosClusterCPU[l][i].numVolx;
					nvy = datosClusterCPU[l][i].numVoly;
					if (guardarVariables[l][i].flujo_momento_max != 0) {
						leerFlujoMomentoMaximoNetCDF(l, i, datosClusterCPU[l][i].inix, datosClusterCPU[l][i].iniy, nvx, nvy, vec1);
						for (j=0; j<nvx*nvy; j++)
							datosGRD[pos+j] = (double) (vec1[j]*H/(Q*Q));
					}
					pos += (nvx + 4)*(nvy + 4);
				}
			}
			cudaMemcpy(d_flujoMomentoMaximoNivel[l], datosGRD, tam_datosVolDoubleNivel[l], cudaMemcpyHostToDevice);
		}
	}
	if (guardarTiemposLlegada || reservarEta1Inicial) {
		if ((okada_flag == OKADA_STANDARD) || (okada_flag == OKADA_STANDARD_FROM_FILE) || (okada_flag == OKADA_TRIANGULAR) ||
			(okada_flag == OKADA_TRIANGULAR_FROM_FILE) || (okada_flag == DEFORMATION_FROM_FILE)) {
			// Se ha aplicado Okada
			// Eta1 inicial con las deformaciones de Okada hasta el tiempo de continuación
			// Obtenemos las deformaciones de Okada como la diferencia entre la batimetría original y la deformada
			for (l=0; l<numNiveles; l++) {
				pos = 0;
				for (i=0; i<numSubmallasNivel[l]; i++) {
					if (datosClusterCPU[l][i].iniy != -1) {
						nvx = datosClusterCPU[l][i].numVolx;
						nvy = datosClusterCPU[l][i].numVoly;
						leerBatimetriaOriginalNetCDF(l, i, datosClusterCPU[l][i].inix, datosClusterCPU[l][i].iniy, nvx, nvy, vec1+pos);
						pos += (nvx + 4)*(nvy + 4);
					}
				}
				pos = 0;
				for (i=0; i<numSubmallasNivel[l]; i++) {
					if (datosClusterCPU[l][i].iniy != -1) {
						nvx = datosClusterCPU[l][i].numVolx;
						nvy = datosClusterCPU[l][i].numVoly;
						leerBatimetriaDeformadaNetCDF(l, i, datosClusterCPU[l][i].inix, datosClusterCPU[l][i].iniy, nvx, nvy, vec2+pos);
						for (j=0; j<nvx*nvy; j++) {
							bati_orig = (double) vec1[pos+j]/H;
							bati_deform = (double) vec2[pos+j]/H;
							eta = max(-bati_orig, 0.0);
							// Aplicamos las deformaciones de Okada a la eta inicial
							eta += bati_orig - bati_deform;
							datosGRD[pos+j] = eta + Hmin;
						}
						pos += (nvx + 4)*(nvy + 4);
					}
				}
				cudaMemcpy(d_eta1InicialNivel[l], datosGRD, tam_datosVolDoubleNivel[l], cudaMemcpyHostToDevice);
			}
		}
		else {
			// No se ha aplicado Okada
			// Eta1 inicial
			for (l=0; l<numNiveles; l++) {
				pos = 0;
				for (i=0; i<numSubmallasNivel[l]; i++) {
					if (datosClusterCPU[l][i].iniy != -1) {
						nvx = datosClusterCPU[l][i].numVolx;
						nvy = datosClusterCPU[l][i].numVoly;
						leerEtaNetCDF(l, i, datosClusterCPU[l][i].inix, datosClusterCPU[l][i].iniy, nvx, nvy, 0, vec1);
						for (j=0; j<nvx*nvy; j++)
							datosGRD[pos+j] = (double) (vec1[j]/H + Hmin);
						pos += (nvx + 4)*(nvy + 4);
					}
				}
				cudaMemcpy(d_eta1InicialNivel[l], datosGRD, tam_datosVolDoubleNivel[l], cudaMemcpyHostToDevice);
			}
		}
		// Tiempos de llegada
		for (l=0; l<numNiveles; l++) {
			pos = 0;
			for (i=0; i<numSubmallasNivel[l]; i++) {
				if (datosClusterCPU[l][i].iniy != -1) {
					nvx = datosClusterCPU[l][i].numVolx;
					nvy = datosClusterCPU[l][i].numVoly;
					if (guardarVariables[l][i].tiempos_llegada != 0) {
						leerTiemposLlegadaNetCDF(l, i, datosClusterCPU[l][i].inix, datosClusterCPU[l][i].iniy, nvx, nvy, vec1);
						for (j=0; j<nvx*nvy; j++)
							datosGRD[pos+j] = (double) ((vec1[j] >= 0.0f) ? vec1[j]/T : -1.0);
					}
					pos += (nvx + 4)*(nvy + 4);
				}
			}
			cudaMemcpy(d_tiemposLlegadaNivel[l], datosGRD, tam_datosVolDoubleNivel[l], cudaMemcpyHostToDevice);
		}
	}
	for (l=0; l<numNiveles; l++) {
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1)
				cerrarGRD(l, i);
		}
	}
}

/****************/
/* Aplicar paso */
/****************/

void aplicarPaso(int l, int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
		TDatosClusterGPU datosClusterGPU[MAX_LEVELS][MAX_GRIDS_LEVEL], double2 **d_datosVolumenesNivel_1, double2 **d_datosVolumenesNivel_2,
		double2 **d_datosVolumenesNivelSig_1, double2 **d_datosVolumenesNivelSig_2, bool **d_refinarNivel, double Hmin,
		tipoDatosSubmalla d_datosNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], double *d_deltaTVolumenesNivel, double **d_correccionEtaNivel,
		double2 **d_correccionNivel_2, double2 *d_acumuladorNivel_1, double2 *d_acumuladorNivel_2, double **d_mediaEtaNivel,
		double2 **d_mediaNivel_2, double borde_sup, double borde_inf, double borde_izq, double borde_der, int tam_spongeSup,
		int tam_spongeInf, int tam_spongeIzq, int tam_spongeDer, double sea_level, double tiempoAntSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL],
		double tiempoActSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL], double deltaTNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		double deltaTNivelSinTruncar[MAX_LEVELS][MAX_GRIDS_LEVEL], double **d_friccionesNivel, double vmax, double CFL, double epsilon_h,
		double hpos, double *cvisNivel, int *ratioRefNivel, int *ratioRefAcumNivel, double *factorCorreccionNivel, double L, double H,
		int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numSubmallasNivel, int2 iniGlobalSubmallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		int submallaNivelSuperior[MAX_LEVELS][MAX_GRIDS_LEVEL], int posSubmallaNivelSuperior[MAX_LEVELS][MAX_GRIDS_LEVEL],
		int **d_posCopiaNivel, bool *haySubmallasAdyacentesNivel, int64_t *tam_datosVolDoubleNivel, int64_t *tam_datosVolDouble2Nivel,
		bool finNivelSup, dim3 blockGridVer1Nivel[MAX_LEVELS][MAX_GRIDS_LEVEL], dim3 blockGridVer2Nivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		dim3 blockGridHor1Nivel[MAX_LEVELS][MAX_GRIDS_LEVEL], dim3 blockGridHor2Nivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		dim3 threadBlockAri, dim3 blockGridEstNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], dim3 blockGridFanNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		dim3 threadBlockEst, cudaStream_t *streams, int nstreams, cudaStream_t streamMemcpy, double T,
		MPI_Datatype tipo_filas[MAX_LEVELS][MAX_GRIDS_LEVEL], MPI_Datatype tipo_columnas[MAX_LEVELS][MAX_GRIDS_LEVEL],
		int id_hebra, bool ultimaHebraXSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL], bool ultimaHebraYSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL],
		MPI_Comm comm_cartesiano, int hebra_izq, int hebra_der, int hebra_sup, int hebra_inf)
{
	bool fin;
	int i;

	obtenerDeltaTTruncados(l, datosClusterCPU[l], datosClusterGPU[l], deltaTNivel[l], deltaTNivelSinTruncar[l], tiempoActSubmalla,
		submallasNivel, numSubmallasNivel[l], submallaNivelSuperior[l], haySubmallasAdyacentesNivel[l], T, id_hebra, comm_cartesiano);
	if (l < numNiveles-1) {
		// l es un nivel intermedio
		cudaMemset(d_correccionEtaNivel[l], 0, tam_datosVolDoubleNivel[l]);
		cudaMemset(d_correccionNivel_2[l], 0, tam_datosVolDouble2Nivel[l]);
		fin = siguientePasoNivel(l, numNiveles, datosClusterCPU, datosClusterGPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2,
				d_datosVolumenesNivelSig_1[l-1], d_datosVolumenesNivelSig_2[l-1], d_datosVolumenesNivelSig_1[l], d_datosVolumenesNivelSig_2[l],
				d_datosNivel[l], d_refinarNivel, Hmin, d_deltaTVolumenesNivel, d_correccionEtaNivel, d_correccionNivel_2, d_acumuladorNivel_1,
				d_acumuladorNivel_2, borde_sup, borde_inf, borde_izq, borde_der, tam_spongeSup, tam_spongeInf, tam_spongeIzq, tam_spongeDer,
				sea_level, tiempoAntSubmalla, tiempoActSubmalla, deltaTNivel[l], deltaTNivelSinTruncar[l], d_friccionesNivel, vmax, CFL, epsilon_h,
				hpos, cvisNivel[l], ratioRefNivel[l], ratioRefAcumNivel[l], L, H, submallasNivel, numSubmallasNivel, iniGlobalSubmallasNivel,
				submallaNivelSuperior[l], posSubmallaNivelSuperior[l], d_posCopiaNivel[l], false, haySubmallasAdyacentesNivel[l], tam_datosVolDouble2Nivel[l],
				blockGridVer1Nivel[l], blockGridVer2Nivel[l], blockGridHor1Nivel[l], blockGridHor2Nivel[l], threadBlockAri, blockGridEstNivel[l],
				blockGridFanNivel[l], threadBlockEst, streams, nstreams, streamMemcpy, T, tipo_filas[l], tipo_columnas[l], id_hebra,
				ultimaHebraXSubmalla, ultimaHebraYSubmalla, comm_cartesiano, hebra_izq, hebra_der, hebra_sup, hebra_inf);
		aplicarPaso(l+1, numNiveles, datosClusterCPU, datosClusterGPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2, d_datosVolumenesNivelSig_1,
			d_datosVolumenesNivelSig_2, d_refinarNivel, Hmin, d_datosNivel, d_deltaTVolumenesNivel, d_correccionEtaNivel, d_correccionNivel_2,
			d_acumuladorNivel_1, d_acumuladorNivel_2, d_mediaEtaNivel, d_mediaNivel_2, borde_sup, borde_inf, borde_izq, borde_der, tam_spongeSup,
			tam_spongeInf, tam_spongeIzq, tam_spongeDer, sea_level, tiempoAntSubmalla, tiempoActSubmalla, deltaTNivel, deltaTNivelSinTruncar,
			d_friccionesNivel, vmax, CFL, epsilon_h, hpos, cvisNivel, ratioRefNivel, ratioRefAcumNivel, factorCorreccionNivel, L, H, submallasNivel,
			numSubmallasNivel, iniGlobalSubmallasNivel, submallaNivelSuperior, posSubmallaNivelSuperior, d_posCopiaNivel, haySubmallasAdyacentesNivel,
			tam_datosVolDoubleNivel, tam_datosVolDouble2Nivel, fin, blockGridVer1Nivel, blockGridVer2Nivel, blockGridHor1Nivel, blockGridHor2Nivel,
			threadBlockAri, blockGridEstNivel, blockGridFanNivel, threadBlockEst, streams, nstreams, streamMemcpy, T, tipo_filas, tipo_columnas,
			id_hebra, ultimaHebraXSubmalla, ultimaHebraYSubmalla, comm_cartesiano, hebra_izq, hebra_der, hebra_sup, hebra_inf);
		while (! fin) {
			cudaMemset(d_correccionEtaNivel[l], 0, tam_datosVolDoubleNivel[l]);
			cudaMemset(d_correccionNivel_2[l], 0, tam_datosVolDouble2Nivel[l]);
			fin = siguientePasoNivel(l, numNiveles, datosClusterCPU, datosClusterGPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2,
					d_datosVolumenesNivelSig_1[l-1], d_datosVolumenesNivelSig_2[l-1], d_datosVolumenesNivelSig_1[l], d_datosVolumenesNivelSig_2[l],
					d_datosNivel[l], d_refinarNivel, Hmin, d_deltaTVolumenesNivel, d_correccionEtaNivel, d_correccionNivel_2, d_acumuladorNivel_1,
					d_acumuladorNivel_2, borde_sup, borde_inf, borde_izq, borde_der, tam_spongeSup, tam_spongeInf, tam_spongeIzq, tam_spongeDer,
					sea_level, tiempoAntSubmalla, tiempoActSubmalla, deltaTNivel[l], deltaTNivelSinTruncar[l], d_friccionesNivel, vmax, CFL, epsilon_h,
					hpos, cvisNivel[l], ratioRefNivel[l], ratioRefAcumNivel[l], L, H, submallasNivel, numSubmallasNivel, iniGlobalSubmallasNivel,
					submallaNivelSuperior[l], posSubmallaNivelSuperior[l], d_posCopiaNivel[l], true, haySubmallasAdyacentesNivel[l], tam_datosVolDouble2Nivel[l],
					blockGridVer1Nivel[l], blockGridVer2Nivel[l], blockGridHor1Nivel[l], blockGridHor2Nivel[l], threadBlockAri, blockGridEstNivel[l],
					blockGridFanNivel[l], threadBlockEst, streams, nstreams, streamMemcpy, T, tipo_filas[l], tipo_columnas[l], id_hebra,
					ultimaHebraXSubmalla, ultimaHebraYSubmalla, comm_cartesiano, hebra_izq, hebra_der, hebra_sup, hebra_inf);
			aplicarPaso(l+1, numNiveles, datosClusterCPU, datosClusterGPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2, d_datosVolumenesNivelSig_1,
				d_datosVolumenesNivelSig_2, d_refinarNivel, Hmin, d_datosNivel, d_deltaTVolumenesNivel, d_correccionEtaNivel, d_correccionNivel_2,
				d_acumuladorNivel_1, d_acumuladorNivel_2, d_mediaEtaNivel, d_mediaNivel_2, borde_sup, borde_inf, borde_izq, borde_der, tam_spongeSup,
				tam_spongeInf, tam_spongeIzq, tam_spongeDer, sea_level, tiempoAntSubmalla, tiempoActSubmalla, deltaTNivel, deltaTNivelSinTruncar,
				d_friccionesNivel, vmax, CFL, epsilon_h, hpos, cvisNivel, ratioRefNivel, ratioRefAcumNivel, factorCorreccionNivel, L, H, submallasNivel,
				numSubmallasNivel, iniGlobalSubmallasNivel, submallaNivelSuperior, posSubmallaNivelSuperior, d_posCopiaNivel, haySubmallasAdyacentesNivel,
				tam_datosVolDoubleNivel, tam_datosVolDouble2Nivel, fin, blockGridVer1Nivel, blockGridVer2Nivel, blockGridHor1Nivel, blockGridHor2Nivel,
				threadBlockAri, blockGridEstNivel, blockGridFanNivel, threadBlockEst, streams, nstreams, streamMemcpy, T, tipo_filas, tipo_columnas,
				id_hebra, ultimaHebraXSubmalla, ultimaHebraYSubmalla, comm_cartesiano, hebra_izq, hebra_der, hebra_sup, hebra_inf);
		}
	}
	else {
		// l es el último nivel
		fin = siguientePasoNivel(l, numNiveles, datosClusterCPU, datosClusterGPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2,
				d_datosVolumenesNivelSig_1[l-1], d_datosVolumenesNivelSig_2[l-1], d_datosVolumenesNivel_1[l], d_datosVolumenesNivel_2[l],
				d_datosNivel[l], d_refinarNivel, Hmin, d_deltaTVolumenesNivel, d_correccionEtaNivel, d_correccionNivel_2, d_acumuladorNivel_1,
				d_acumuladorNivel_2, borde_sup, borde_inf, borde_izq, borde_der, tam_spongeSup, tam_spongeInf, tam_spongeIzq, tam_spongeDer,
				sea_level, tiempoAntSubmalla, tiempoActSubmalla, deltaTNivel[l], deltaTNivelSinTruncar[l], d_friccionesNivel, vmax, CFL, epsilon_h,
				hpos, cvisNivel[l], ratioRefNivel[l], ratioRefAcumNivel[l], L, H, submallasNivel, numSubmallasNivel, iniGlobalSubmallasNivel,
				submallaNivelSuperior[l], posSubmallaNivelSuperior[l], d_posCopiaNivel[l], false, haySubmallasAdyacentesNivel[l], tam_datosVolDouble2Nivel[l],
				blockGridVer1Nivel[l], blockGridVer2Nivel[l], blockGridHor1Nivel[l], blockGridHor2Nivel[l], threadBlockAri, blockGridEstNivel[l],
				blockGridFanNivel[l], threadBlockEst, streams, nstreams, streamMemcpy, T, tipo_filas[l], tipo_columnas[l], id_hebra,
				ultimaHebraXSubmalla, ultimaHebraYSubmalla, comm_cartesiano, hebra_izq, hebra_der, hebra_sup, hebra_inf);
		while (! fin) {
			fin = siguientePasoNivel(l, numNiveles, datosClusterCPU, datosClusterGPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2,
					d_datosVolumenesNivelSig_1[l-1], d_datosVolumenesNivelSig_2[l-1], d_datosVolumenesNivel_1[l], d_datosVolumenesNivel_2[l],
					d_datosNivel[l], d_refinarNivel, Hmin, d_deltaTVolumenesNivel, d_correccionEtaNivel, d_correccionNivel_2, d_acumuladorNivel_1,
					d_acumuladorNivel_2, borde_sup, borde_inf, borde_izq, borde_der, tam_spongeSup, tam_spongeInf, tam_spongeIzq, tam_spongeDer,
					sea_level, tiempoAntSubmalla, tiempoActSubmalla, deltaTNivel[l], deltaTNivelSinTruncar[l], d_friccionesNivel, vmax, CFL, epsilon_h,
					hpos, cvisNivel[l], ratioRefNivel[l], ratioRefAcumNivel[l], L, H, submallasNivel, numSubmallasNivel, iniGlobalSubmallasNivel,
					submallaNivelSuperior[l], posSubmallaNivelSuperior[l], d_posCopiaNivel[l], true, haySubmallasAdyacentesNivel[l], tam_datosVolDouble2Nivel[l],
					blockGridVer1Nivel[l], blockGridVer2Nivel[l], blockGridHor1Nivel[l], blockGridHor2Nivel[l], threadBlockAri, blockGridEstNivel[l],
					blockGridFanNivel[l], threadBlockEst, streams, nstreams, streamMemcpy, T, tipo_filas[l], tipo_columnas[l], id_hebra,
					ultimaHebraXSubmalla, ultimaHebraYSubmalla, comm_cartesiano, hebra_izq, hebra_der, hebra_sup, hebra_inf);
		}
	}
#if (NESTED_ALGORITHM == 1)
	corregirSolucionDiferenciasNivelGPU(l-1, datosClusterCPU, datosClusterGPU, d_datosVolumenesNivel_1[l-1], d_datosVolumenesNivel_2[l-1],
		d_datosVolumenesNivelSig_1[l-1], d_datosVolumenesNivelSig_2[l-1], d_mediaEtaNivel[l], d_mediaNivel_2[l], d_correccionEtaNivel[l-1],
		d_correccionNivel_2[l-1], d_datosVolumenesNivel_1[l], d_datosVolumenesNivel_2[l], ratioRefNivel[l], factorCorreccionNivel[l],
		epsilon_h, submallasNivel, numSubmallasNivel, submallaNivelSuperior, blockGridEstNivel, blockGridFanNivel, threadBlockEst,
		streams, nstreams, ultimaHebraXSubmalla[l], ultimaHebraYSubmalla[l]);
#else
	corregirSolucionValoresNivelGPU(l-1, datosClusterCPU, d_datosVolumenesNivelSig_1[l-1], d_datosVolumenesNivelSig_2[l-1],
		d_correccionEtaNivel[l-1], d_correccionNivel_2[l-1], d_datosVolumenesNivel_1[l], d_datosVolumenesNivel_2[l], ratioRefNivel[l],
		factorCorreccionNivel[l], epsilon_h, submallasNivel, numSubmallasNivel, submallaNivelSuperior, blockGridEstNivel,
		threadBlockEst, streams, nstreams);
#endif

	// Copiamos el siguiente estado en el actual
	cudaMemcpy(d_datosVolumenesNivel_1[l-1], d_datosVolumenesNivelSig_1[l-1], tam_datosVolDouble2Nivel[l-1], cudaMemcpyDeviceToDevice);
	cudaMemcpy(d_datosVolumenesNivel_2[l-1], d_datosVolumenesNivelSig_2[l-1], tam_datosVolDouble2Nivel[l-1], cudaMemcpyDeviceToDevice);

	if (! finNivelSup) {
		// Copiamos los volúmenes de comunicación del nivel l-1 a memoria CPU de forma asíncrona
		for (i=0; i<numSubmallasNivel[l-1]; i++) {
			if (datosClusterCPU[l-1][i].iniy != -1) {
				copiarVolumenesComAsincACPU(&(datosClusterCPU[l-1][i]), &(datosClusterGPU[l-1][i]), streamMemcpy,
					datosClusterCPU[l-1][i].inix, datosClusterCPU[l-1][i].iniy, ultimaHebraXSubmalla[l-1][i], ultimaHebraYSubmalla[l-1][i]);
			}
		}
	}
}

/*******************/
/* Liberar memoria */
/*******************/

#if (INGV == 1)

void liberarMemoria(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL], double2 **d_datosVolumenesNivel_1,
		double2 **d_datosVolumenesNivel_2, double **d_friccionesNivel, tipoDatosSubmalla d_datosNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		double2 **d_datosVolumenesNivelSig_1, double2 **d_datosVolumenesNivelSig_2, int *numSubmallasNivel, int **d_posCopiaNivel,
		bool *d_activacionMallasAnidadas, double *d_deltaTVolumenesNivel, double2 *d_acumuladorNivel_1, double2 *d_acumuladorNivel_2,
		bool **d_refinarNivel, double **d_correccionEtaNivel, double2 **d_correccionNivel_2, double **d_mediaEtaNivel, double2 **d_mediaNivel_2,
		int leer_fichero_puntos, int2 *d_posicionesVolumenesGuardado, double2 *d_datosVolumenesGuardado_1, double2 *d_datosVolumenesGuardado_2,
		double2 **d_datosVolumenesNivelGPU_1, double2 **d_datosVolumenesNivelGPU_2, bool guardarEtaMax, bool guardarModuloVelocidadMax,
		bool guardarModuloCaudalMax, bool guardarFlujoMomentoMax, bool guardarTiemposLlegada, double **d_eta1InicialNivel,
		bool reservarEta1Inicial, double **d_eta1MaximaNivel, double **d_moduloVelocidadMaximaNivel, double **d_moduloCaudalMaximoNivel,
		double **d_flujoMomentoMaximoNivel, double **d_tiemposLlegadaNivel, int okada_flag, int kajiura_flag, int numFaults,
		double **d_deformacionNivel0, double **d_deformacionAcumuladaNivel, double2 **d_vc, double **d_vz, double **d_SLIPVEC,
		cuDoubleComplex *d_datosKajiura, double **d_F2Sx, double **d_F2Sy)
{
	int l, i;

	for (l=0; l<numNiveles; l++) {
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				cudaFree(d_datosNivel[l][i].areaYCosPhi);
				cudaFree(d_datosNivel[l][i].anchoVolumenes);
				cudaFree(d_datosNivel[l][i].altoVolumenes);
			}
		}
		cudaFree(d_datosVolumenesNivel_1[l]);
		cudaFree(d_datosVolumenesNivel_2[l]);
		cudaFree(d_friccionesNivel[l]);
		if (l > 0) {
			cudaFree(d_posCopiaNivel[l]);
			cudaFree(d_mediaEtaNivel[l]);
			cudaFree(d_mediaNivel_2[l]);
		}
		if ((numNiveles > 1) && (l < numNiveles-1)) {
			cudaFree(d_datosVolumenesNivelSig_1[l]);
			cudaFree(d_datosVolumenesNivelSig_2[l]);
			cudaFree(d_refinarNivel[l]);
			cudaFree(d_correccionEtaNivel[l]);
			cudaFree(d_correccionNivel_2[l]);
		}
		if (l < numNiveles-1)
			cudaFree(d_deformacionAcumuladaNivel[l]);
		if (guardarEtaMax)
			cudaFree(d_eta1MaximaNivel[l]);
		if (guardarModuloVelocidadMax)
			cudaFree(d_moduloVelocidadMaximaNivel[l]);
		if (guardarModuloCaudalMax)
			cudaFree(d_moduloCaudalMaximoNivel[l]);
		if (guardarFlujoMomentoMax)
			cudaFree(d_flujoMomentoMaximoNivel[l]);
		if (guardarTiemposLlegada || reservarEta1Inicial) {
			cudaFree(d_tiemposLlegadaNivel[l]);
			cudaFree(d_eta1InicialNivel[l]);
		}
	}
	cudaFree(d_deltaTVolumenesNivel);
	cudaFree(d_acumuladorNivel_1);
	cudaFree(d_acumuladorNivel_2);
	if (numNiveles > 1) {
		cudaFree(d_activacionMallasAnidadas);
	}
	if (leer_fichero_puntos == 1) {
		cudaFree(d_posicionesVolumenesGuardado);
		cudaFree(d_datosVolumenesGuardado_1);
		cudaFree(d_datosVolumenesGuardado_2);
		cudaFree(d_datosVolumenesNivelGPU_1);
		cudaFree(d_datosVolumenesNivelGPU_2);
	}
	if ((okada_flag == OKADA_STANDARD) || (okada_flag == OKADA_STANDARD_FROM_FILE)) {
		cudaFree(d_deformacionNivel0[0]);
	}
	else if (okada_flag == DEFORMATION_FROM_FILE) {
		for (i=0; i<numFaults; i++)
			cudaFree(d_deformacionNivel0[i]);
	}
	else if ((okada_flag == OKADA_TRIANGULAR) || (okada_flag == OKADA_TRIANGULAR_FROM_FILE)) {
		cudaFree(d_deformacionNivel0[0]);
		for (i=0; i<numFaults; i++) {
			cudaFree(d_vc[i]);
			cudaFree(d_vz[i]);
			cudaFree(d_SLIPVEC[i]);
		}
	}
	if (kajiura_flag == 1) {
		cudaFree(d_datosKajiura);
		for (i=0; i<numFaults; i++) {
			cudaFree(d_F2Sx[i]);
			cudaFree(d_F2Sy[i]);
		}
	}
}

#else

void liberarMemoria(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL], double2 **d_datosVolumenesNivel_1,
		double2 **d_datosVolumenesNivel_2, double **d_friccionesNivel, tipoDatosSubmalla d_datosNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		double2 **d_datosVolumenesNivelSig_1, double2 **d_datosVolumenesNivelSig_2, int *numSubmallasNivel, int **d_posCopiaNivel,
		bool *d_activacionMallasAnidadas, double *d_deltaTVolumenesNivel, double2 *d_acumuladorNivel_1, double2 *d_acumuladorNivel_2,
		bool **d_refinarNivel, double **d_correccionEtaNivel, double2 **d_correccionNivel_2, double **d_mediaEtaNivel, double2 **d_mediaNivel_2,
		int leer_fichero_puntos, int2 *d_posicionesVolumenesGuardado, double2 *d_datosVolumenesGuardado_1, double2 *d_datosVolumenesGuardado_2,
		double2 **d_datosVolumenesNivelGPU_1, double2 **d_datosVolumenesNivelGPU_2, bool guardarEtaMax, bool guardarModuloVelocidadMax,
		bool guardarModuloCaudalMax, bool guardarFlujoMomentoMax, bool guardarTiemposLlegada, double **d_eta1InicialNivel,
		bool reservarEta1Inicial, double **d_eta1MaximaNivel, double **d_moduloVelocidadMaximaNivel, double **d_moduloCaudalMaximoNivel,
		double **d_flujoMomentoMaximoNivel, double **d_tiemposLlegadaNivel, int okada_flag, int numFaults, double **d_deformacionNivel0,
		double **d_deformacionAcumuladaNivel)
{
	int l, i;

	for (l=0; l<numNiveles; l++) {
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				cudaFree(d_datosNivel[l][i].areaYCosPhi);
				cudaFree(d_datosNivel[l][i].anchoVolumenes);
				cudaFree(d_datosNivel[l][i].altoVolumenes);
			}
		}
		cudaFree(d_datosVolumenesNivel_1[l]);
		cudaFree(d_datosVolumenesNivel_2[l]);
		cudaFree(d_friccionesNivel[l]);
		if (l > 0) {
			cudaFree(d_posCopiaNivel[l]);
			cudaFree(d_mediaEtaNivel[l]);
			cudaFree(d_mediaNivel_2[l]);
		}
		if ((numNiveles > 1) && (l < numNiveles-1)) {
			cudaFree(d_datosVolumenesNivelSig_1[l]);
			cudaFree(d_datosVolumenesNivelSig_2[l]);
			cudaFree(d_refinarNivel[l]);
			cudaFree(d_correccionEtaNivel[l]);
			cudaFree(d_correccionNivel_2[l]);
		}
		if (l < numNiveles-1)
			cudaFree(d_deformacionAcumuladaNivel[l]);
		if (guardarEtaMax)
			cudaFree(d_eta1MaximaNivel[l]);
		if (guardarModuloVelocidadMax)
			cudaFree(d_moduloVelocidadMaximaNivel[l]);
		if (guardarModuloCaudalMax)
			cudaFree(d_moduloCaudalMaximoNivel[l]);
		if (guardarFlujoMomentoMax)
			cudaFree(d_flujoMomentoMaximoNivel[l]);
		if (guardarTiemposLlegada || reservarEta1Inicial) {
			cudaFree(d_tiemposLlegadaNivel[l]);
			cudaFree(d_eta1InicialNivel[l]);
		}
	}
	cudaFree(d_deltaTVolumenesNivel);
	cudaFree(d_acumuladorNivel_1);
	cudaFree(d_acumuladorNivel_2);
	if (numNiveles > 1) {
		cudaFree(d_activacionMallasAnidadas);
	}
	if (leer_fichero_puntos == 1) {
		cudaFree(d_posicionesVolumenesGuardado);
		cudaFree(d_datosVolumenesGuardado_1);
		cudaFree(d_datosVolumenesGuardado_2);
		cudaFree(d_datosVolumenesNivelGPU_1);
		cudaFree(d_datosVolumenesNivelGPU_2);
	}
	if ((okada_flag == OKADA_STANDARD) || (okada_flag == OKADA_STANDARD_FROM_FILE)) {
		cudaFree(d_deformacionNivel0[0]);
	}
}

#endif

/*********************/
/* Función principal */
/*********************/

// Devuelve 0 si todo ha ido bien, 1 si no hay memoria GPU suficiente, y 2 si no hay memoria CPU suficiente
#if (INGV == 1)
extern "C" int shallowWater(TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL], int numNiveles, int okada_flag, int kajiura_flag,
			double depth_kajiura, char *fich_okada, int numFaults, double *LON_C, double *LAT_C, double *DEPTH_C, double *FAULT_L, double *FAULT_W,
			double *STRIKE, double *DIP, double *RAKE, double *SLIP, double *defTime, double DEPTH_v[MAX_FAULTS][4], double2 vc[MAX_FAULTS][4],
			double *LONCTRI, double *LATCTRI, double SLIPVEC[MAX_FAULTS][3], double **deformacionNivel0, string *fich_def, double lonGauss, double latGauss,
			double heightGauss, double sigmaGauss, float *batiOriginal[MAX_LEVELS], double2 **datosVolumenesNivel_1, double2 **datosVolumenesNivel_2,
			double *datosGRD, tipoDatosSubmalla datosNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int **posCopiaNivel, int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
			int *numSubmallasNivel, int2 iniGlobalSubmallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int4 *submallasDeformacion, bool **refinarNivel,
			int submallaNivelSuperior[MAX_LEVELS][MAX_GRIDS_LEVEL], int posSubmallaNivelSuperior[MAX_LEVELS][MAX_GRIDS_LEVEL], int leer_fichero_puntos,
			double2 *bufferEnviosMPISupInf_1, double2 *bufferEnviosMPISupInf_2, int2 *posicionesVolumenesGuardado, int numPuntosGuardarAnt,
			int numPuntosGuardarTotal, double *lonPuntos, double *latPuntos, int numVolxTotalNivel0, int numVolyTotalNivel0, int64_t *numVolumenesNivel,
			double Hmin, char *nombre_bati, string prefijo[MAX_LEVELS][MAX_GRIDS_LEVEL], double borde_sup, double borde_inf, double borde_izq,
			double borde_der, int tam_spongeSup, int tam_spongeInf, int tam_spongeIzq, int tam_spongeDer, double tiempo_tot, double *tiempoGuardarNetCDF,
			VariablesGuardado guardarVariables[MAX_LEVELS][MAX_GRIDS_LEVEL], double tiempoGuardarSeries, double CFL, int tipo_friccion, char *fich_friccion,
			double *friccionesNivel0, double vmax, double epsilon_h, double hpos, double *cvisNivel, int continuar_simulacion, double tiempo_continuar,
			int *numEstadoNetCDF, int *ratioRefNivel, int *ratioRefAcumNivel, bool *haySubmallasAdyacentesNivel, double L, double H, double Q,
			double T, int num_procs, int num_procsX, int num_procsY, int id_hebra_orig, int id_hebra, MPI_Comm comm_cartesiano, char *version,
			double *tiempo, double *dT_inicial, double *tiempoActivMallas)
#else
extern "C" int shallowWater(TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL], int numNiveles, int okada_flag, char *fich_okada, int numFaults,
			double *LON_C, double *LAT_C, double *DEPTH_C, double *FAULT_L, double *FAULT_W, double *STRIKE, double *DIP, double *RAKE, double *SLIP,
			double *defTime, double **deformacionNivel0, string *fich_def, float *batiOriginal[MAX_LEVELS], double2 **datosVolumenesNivel_1,
			double2 **datosVolumenesNivel_2, double *datosGRD, tipoDatosSubmalla datosNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int **posCopiaNivel,
			int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numSubmallasNivel, int2 iniGlobalSubmallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
			int4 *submallasDeformacion, bool **refinarNivel, int submallaNivelSuperior[MAX_LEVELS][MAX_GRIDS_LEVEL],
			int posSubmallaNivelSuperior[MAX_LEVELS][MAX_GRIDS_LEVEL], int leer_fichero_puntos, double2 *bufferEnviosMPISupInf_1,
			double2 *bufferEnviosMPISupInf_2, int2 *posicionesVolumenesGuardado, int numPuntosGuardarAnt, int numPuntosGuardarTotal, double *lonPuntos,
			double *latPuntos, int numVolxTotalNivel0, int numVolyTotalNivel0, int64_t *numVolumenesNivel, double Hmin, char *nombre_bati,
			string prefijo[MAX_LEVELS][MAX_GRIDS_LEVEL], double borde_sup, double borde_inf, double borde_izq, double borde_der, int tam_spongeSup,
			int tam_spongeInf, int tam_spongeIzq, int tam_spongeDer, double tiempo_tot, double *tiempoGuardarNetCDF,
			VariablesGuardado guardarVariables[MAX_LEVELS][MAX_GRIDS_LEVEL], double tiempoGuardarSeries, double CFL, int tipo_friccion, char *fich_friccion,
			double *friccionesNivel0, double vmax, double epsilon_h, double hpos, double *cvisNivel, int continuar_simulacion, double tiempo_continuar,
			int *numEstadoNetCDF, int *ratioRefNivel, int *ratioRefAcumNivel, bool *haySubmallasAdyacentesNivel, double L, double H, double Q, double T,
			int num_procs, int num_procsX, int num_procsY, int id_hebra_orig, int id_hebra, MPI_Comm comm_cartesiano, char *version, double *tiempo,
			double *dT_inicial, double *tiempoActivMallas)
#endif
{
	double2 *d_datosVolumenesNivel_1[MAX_LEVELS];
	double2 *d_datosVolumenesNivel_2[MAX_LEVELS];
	double2 *d_datosVolumenesNivelSig_1[MAX_LEVELS];
	double2 *d_datosVolumenesNivelSig_2[MAX_LEVELS];
	double *d_friccionesNivel[MAX_LEVELS];
	double2 *d_acumuladorNivel_1, *d_acumuladorNivel_2;
	double  *d_correccionEtaNivel[MAX_LEVELS];
	double2 *d_correccionNivel_2[MAX_LEVELS];
	double  *d_mediaEtaNivel[MAX_LEVELS];
	double2 *d_mediaNivel_2[MAX_LEVELS];
	tipoDatosSubmalla d_datosNivel[MAX_LEVELS][MAX_GRIDS_LEVEL];
	int *d_posCopiaNivel[MAX_LEVELS];
	bool *d_refinarNivel[MAX_LEVELS];
	double factorCorreccionNivel[MAX_LEVELS];
	double *d_deltaTVolumenesNivel;
	int2 *d_posicionesVolumenesGuardado;
	// Vectores para obtener datos de series de tiempos y valores máximos que se guardarán en NetCDF
	double2 *d_datosVolumenesGuardado_1, *d_datosVolumenesGuardado_2;
	double *d_eta1MaximaNivel[MAX_LEVELS];
	double *d_moduloVelocidadMaximaNivel[MAX_LEVELS];
	double *d_moduloCaudalMaximoNivel[MAX_LEVELS];
	double *d_flujoMomentoMaximoNivel[MAX_LEVELS];
	double *d_tiemposLlegadaNivel[MAX_LEVELS];
	double *d_eta1InicialNivel[MAX_LEVELS];
	// Vector y variables para la activación del procesamiento de las mallas anidadas
	bool *d_activacionMallasAnidadas;
	int mallasAnidadasActivadas = 0;
	int mallasAnidadasActivadas_global = 0;
	// Si siempre se reserva e inicializa d_eta1InicialNivel (true tras añadir la activación
	// de las mallas anidadas porque se utiliza al comprobar si deben activarse)
	bool reservarEta1Inicial = true;
	// Vectores y variables para comprobar el guardado de datos
	// en NetCDF para cada submalla y variable
	bool crearFicheroNetCDF[MAX_LEVELS][MAX_GRIDS_LEVEL];
	bool guardarEstadoActualNetCDF[MAX_LEVELS];
	bool hayQueGuardarEstadoAct;
	bool guardarEtaMax;
	bool guardarModuloVelocidadMax;
	bool guardarModuloCaudalMax;
	bool guardarFlujoMomentoMax;
	bool guardarTiemposLlegada;
	VariablesGuardado *p_var;
	// Vectores para las series de tiempos
	float *etaPuntosGuardado, *etaPuntosGuardadoGlobal;
	float *uPuntosGuardado, *uPuntosGuardadoGlobal;
	float *vPuntosGuardado, *vPuntosGuardadoGlobal;
	float *etaMinPuntosGuardadoGlobal;
	float *etaMaxPuntosGuardadoGlobal;
	double2 *datosGRD_double2 = (double2 *) datosGRD;
	// Otros vectores
	float *vec1, *vec2, *vec3;
	short int *vec_short;
	double *p_eta, *p_flujo;
	cudaError_t err_cuda;
	// Vectores usados en el guardado de puntos. d_datosVolumenesNivelGPU_i
	// es una copia en GPU del vector d_datosVolumenesNivel_i
	double2 **d_datosVolumenesNivelGPU_1;
	double2 **d_datosVolumenesNivelGPU_2;
	// Número del estado que se va guardando en el fichero NetCDF de series de tiempos
	int num_ts = 0;
	// Variables para Okada estándar
	int fallaOkada = 0;
	bool encontrado, okada_aplicado;
	double *d_deformacionNivel0[MAX_FAULTS];
	double *d_deformacionAcumuladaNivel[MAX_LEVELS];
#if (INGV == 1)
	// Variables para Kajiura
	cuDoubleComplex *d_datosKajiura;
	double *d_F2Sx[MAX_FAULTS], *d_F2Sy[MAX_FAULTS];
	double *F2Sx[MAX_FAULTS], *F2Sy[MAX_FAULTS];
	// Variables para Okada triangular
	double2 *d_vc[MAX_FAULTS];
	double *d_vz[MAX_FAULTS];
	double *d_SLIPVEC[MAX_FAULTS];
#endif
	// nvolx y nvoly que se guardan en NetCDF
	int nx_nc[MAX_LEVELS][MAX_GRIDS_LEVEL];
	int ny_nc[MAX_LEVELS][MAX_GRIDS_LEVEL];
	int npics = 1;
	double sea_level = SEA_LEVEL/H;
	// mf0 solo se usa si la fricción es fija para guardar su valor en los ficheros NetCDF
	double mf0 = friccionesNivel0[0];
	// inix[l][i], iniy[l][i]: coordenadas x, y locales a datosVolumenesNivel[l] a partir de las que se guardarán
	// puntos de la submalla (por si npics != 1)
	int inix[MAX_LEVELS][MAX_GRIDS_LEVEL];
	int iniy[MAX_LEVELS][MAX_GRIDS_LEVEL];
	int inix_nc[MAX_LEVELS][MAX_GRIDS_LEVEL];
	int iniy_nc[MAX_LEVELS][MAX_GRIDS_LEVEL];
	// Rango, scale y offset de las variables que se guardarán como short int en NetCDF
	double min_etamax = 0.0;
	double max_etamax = 100.0;
	double scale_etamax, offset_etamax;
	double min_fluxmax = 0.0;
	double max_fluxmax = 10000.0;
	double scale_fluxmax, offset_fluxmax;
	double min_def = -50.0;
	double max_def = 50.0;
	double scale_def, offset_def;
	// Tamaños del grid y de bloque para cada nivel
	dim3 blockGridOkada[MAX_FAULTS];
	dim3 blockGridVer1Nivel[MAX_LEVELS][MAX_GRIDS_LEVEL];
	dim3 blockGridVer2Nivel[MAX_LEVELS][MAX_GRIDS_LEVEL];
	dim3 blockGridVerComNivel[MAX_LEVELS][MAX_GRIDS_LEVEL];
	dim3 blockGridHor1Nivel[MAX_LEVELS][MAX_GRIDS_LEVEL];
	dim3 blockGridHor2Nivel[MAX_LEVELS][MAX_GRIDS_LEVEL];
	dim3 blockGridHorComNivel[MAX_LEVELS][MAX_GRIDS_LEVEL];
	dim3 blockGridEstNivel[MAX_LEVELS][MAX_GRIDS_LEVEL];
	dim3 blockGridFanNivel[MAX_LEVELS][MAX_GRIDS_LEVEL];
	dim3 threadBlockAri(NUM_HEBRAS_ANCHO_ARI, NUM_HEBRAS_ALTO_ARI);
	dim3 threadBlockAriVerCom(2, NUM_HEBRAS_ALTO_ARI_COM);
	dim3 threadBlockAriHorCom(NUM_HEBRAS_ANCHO_ARI_COM, 2);
	dim3 threadBlockEst(NUM_HEBRAS_ANCHO_EST, NUM_HEBRAS_ALTO_EST);
	// Tamaños del grid y de bloque para el guardado de puntos
	dim3 blockGridPuntos(iDivUp(numPuntosGuardarTotal, NUM_HEBRAS_PUNTOS), 1);
	dim3 threadBlockPuntos(NUM_HEBRAS_PUNTOS, 1);
	// Streams para procesar las submallas
	cudaStream_t streams[32];
	// Stream para las transferencias asíncronas de GPU a CPU
	cudaStream_t streamMemcpy;
	int nstreams;
	TDatosClusterGPU datosClusterGPU[MAX_LEVELS][MAX_GRIDS_LEVEL];
	// Variables MPI
	int err, err_total;
	MPI_Datatype tipo_filas[MAX_LEVELS][MAX_GRIDS_LEVEL];
	MPI_Datatype tipo_columnas[MAX_LEVELS][MAX_GRIDS_LEVEL];
	MPI_Datatype tipo_double2, tipo_int2;
	MPI_Datatype tipo[2];
	int blocklen[2] = {1, 1};
	MPI_Aint disp[2];
	bool ultimaHebraXSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL];
	bool ultimaHebraYSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL];
	MPI_Comm comunicadores[MAX_LEVELS][MAX_GRIDS_LEVEL];
	int hebra_izq, hebra_der;
	int hebra_sup, hebra_inf;
	// Coordenadas de la hebra en X e Y
	int coord_proc[2];
	int id_hebraX, id_hebraY;
	// Variables para los warnings de los valores de la deformación
	int2 avisoNaNEnDef, avisoValorGrandeEnDef;
	dim3 blockGridWarning(1,1);
	dim3 threadBlockWarning(1,1);

	int64_t tam_datosVolDoubleNivel[MAX_LEVELS];
	int64_t tam_datosVolDouble2Nivel[MAX_LEVELS];
	int64_t tam_datosCopiaNivel[MAX_LEVELS];
	int64_t tam_datosRefinarNivel[MAX_LEVELS];
	int64_t tam_datosDeltaTDouble;
	int64_t tam_datosAcumDouble2Nivel;
	int64_t tam_datosAltoVolDouble2Nivel;
	int64_t tam_datosVolGuardadoDouble2 = ((int64_t) numPuntosGuardarTotal)*sizeof(double2);
	double tiempo_ini, tiempo_fin;
	double deltaTNivelSinTruncar[MAX_LEVELS][MAX_GRIDS_LEVEL];
	double deltaTNivel[MAX_LEVELS][MAX_GRIDS_LEVEL];
	double tiempoAntSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL];
	double tiempoActSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL];
	double sigTiempoGuardarNetCDF[MAX_LEVELS];
	double sigTiempoGuardarSeries = 0.0;
	bool hayQueCrearAlgunFicheroNetCDF = false;
	int l, i, j, k;
	int nvx, nvy;
	int nvxNivelSup, nvyNivelSup;
	int pos, pos_sup, iter;
	// Usada solo como índice en las últimas escrituras en NetCDF
	int num;

	// El cudaSetDevice se hizo al reservar memoria en Problema.cxx
	// Tipo tipo_double2
	tipo[0] = MPI_DOUBLE;
	tipo[1] = MPI_DOUBLE;
	disp[0] = 0;
	disp[1] = sizeof(double);
	MPI_Type_create_struct(2, blocklen, disp, tipo, &tipo_double2);
	MPI_Type_commit(&tipo_double2);

	// Tipo tipo_int2 (el dato que se envía para los warnings de los valores de la deformación)
	tipo[0] = MPI_INT;
	tipo[1] = MPI_INT;
	disp[0] = 0;
	disp[1] = sizeof(int);
	MPI_Type_create_struct(2, blocklen, disp, tipo, &tipo_int2);
	MPI_Type_commit(&tipo_int2);

	// Tipos tipo_filas y tipo_columnas para cada submalla (los datos que se envían con MPI)
	for (l=0; l<numNiveles; l++) {
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				MPI_Type_vector(1, 2*(nvx+4), nvx+4, tipo_double2, &(tipo_filas[l][i]));
				MPI_Type_vector(nvy, 2, 8, tipo_double2, &(tipo_columnas[l][i]));
				MPI_Type_commit(&(tipo_filas[l][i]));
				MPI_Type_commit(&(tipo_columnas[l][i]));
			}
		}
	}

	// Obtenemos id_hebraX, id_hebraY y los identificadores de las hebras adyacentes
//	MPI_Cart_coords(comm_cartesiano, id_hebra, 2, coord_proc);
coord_proc[0] = coord_proc[1] = 0;
	id_hebraX = coord_proc[0];
	id_hebraY = coord_proc[1];
//	MPI_Cart_shift(comm_cartesiano, 0, 1, &hebra_izq, &hebra_der);
//	MPI_Cart_shift(comm_cartesiano, 1, 1, &hebra_sup, &hebra_inf);
hebra_izq = hebra_der = -2;
hebra_sup = hebra_inf = -2;

	// Asignamos el número de streams y los creamos
	k = 1;
	for (l=1; l<numNiveles; l++)
		k = max(k, numSubmallasNivel[l]);
	if (k > 8) nstreams = 16;
	else if (k > 4) nstreams = 8;
	else if (k > 2) nstreams = 4;
	else if (k > 1) nstreams = 2;
	else nstreams = 1;
	cudaStreamCreate(&streamMemcpy);
	for (i=0; i<nstreams; i++)
		cudaStreamCreate(streams+i);
	nstreams--;  // Para que funcione el AND bitwise (potencia de 2 menos 1)

	// Creamos los comunicadores de las submallas
	comunicadores[0][0] = comm_cartesiano;
/*	for (l=1; l<numNiveles; l++) {
		for (i=0; i<numSubmallasNivel[l]; i++) {
			k = ((datosClusterCPU[l][i].iniy != -1) ? 1 : 0);
			MPI_Comm_split(comm_cartesiano, k, id_hebra, &(comunicadores[l][i]));
		}
	}*/

	ultimaHebraXSubmalla[0][0] = ((id_hebraX == num_procsX-1) ? true : false);
	ultimaHebraYSubmalla[0][0] = ((id_hebraY == num_procsY-1) ? true : false);
	for (i=0; i<numFaults; i++) {
		blockGridOkada[i].x = iDivUp(submallasDeformacion[i].z, NUM_HEBRAS_ANCHO_EST);
		blockGridOkada[i].y = iDivUp(submallasDeformacion[i].w, NUM_HEBRAS_ALTO_EST);
	}
	nvx = datosClusterCPU[0][0].numVolx;
	nvy = datosClusterCPU[0][0].numVoly;
	obtenerTamBloquesKernel(nvx, nvy, &(blockGridVer1Nivel[0][0]), &(blockGridVer2Nivel[0][0]), &(blockGridVerComNivel[0][0]),
		&(blockGridHor1Nivel[0][0]), &(blockGridHor2Nivel[0][0]), &(blockGridHorComNivel[0][0]), &(blockGridEstNivel[0][0]));
	obtenerTamBloqueKernelFan(nvx+4, nvy+4, &(blockGridFanNivel[0][0]));
	for (l=1; l<numNiveles; l++) {
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				if (datosClusterCPU[l][i].inix + nvx == submallasNivel[l][i].z)
					ultimaHebraXSubmalla[l][i] = true;
				else
					ultimaHebraXSubmalla[l][i] = false;
				if (datosClusterCPU[l][i].iniy + nvy == submallasNivel[l][i].w)
					ultimaHebraYSubmalla[l][i] = true;
				else
					ultimaHebraYSubmalla[l][i] = false;
				obtenerTamBloquesKernel(nvx, nvy, &(blockGridVer1Nivel[l][i]), &(blockGridVer2Nivel[l][i]), &(blockGridVerComNivel[l][i]),
					&(blockGridHor1Nivel[l][i]), &(blockGridHor2Nivel[l][i]), &(blockGridHorComNivel[l][i]), &(blockGridEstNivel[l][i]));
				obtenerTamBloqueKernelFan(nvx+4, nvy+4, &(blockGridFanNivel[l][i]));
			}
			else {
				deltaTNivelSinTruncar[l][i] = DBL_MAX;
				deltaTNivel[l][i] = DBL_MAX;
			}
		}
	}

	// Inicializamos sigTiempoGuardarNetCDF y comprobamos si hay que crear el fichero NetCDF para cada submalla
	guardarEtaMax = false;
	guardarModuloVelocidadMax = false;
	guardarModuloCaudalMax = false;
	guardarFlujoMomentoMax = false;
	guardarTiemposLlegada = false;
	for (l=0; l<numNiveles; l++) {
		sigTiempoGuardarNetCDF[l] = 0.0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			crearFicheroNetCDF[l][i] = false;
			if ((datosClusterCPU[l][i].iniy != -1) && (tiempoGuardarNetCDF[l] >= 0.0)) {
				hayQueCrearAlgunFicheroNetCDF = true;
				p_var = &(guardarVariables[l][i]);
				if ((p_var->eta != 0) || (p_var->eta_max != 0) || (p_var->velocidades != 0) || (p_var->modulo_velocidades != 0) ||
					(p_var->flujo_momento != 0) || (p_var->modulo_velocidades_max != 0) || (p_var->modulo_caudales_max != 0) ||
					(p_var->flujo_momento_max != 0) || (p_var->tiempos_llegada != 0)) {
					crearFicheroNetCDF[l][i] = true;
				}
				if (p_var->eta_max != 0)
					 guardarEtaMax = true;
				if (p_var->modulo_velocidades_max != 0)
					 guardarModuloVelocidadMax = true;
				if (p_var->modulo_caudales_max != 0)
					 guardarModuloCaudalMax = true;
				if (p_var->flujo_momento_max != 0)
					 guardarFlujoMomentoMax = true;
				if (p_var->tiempos_llegada != 0)
					 guardarTiemposLlegada = true;
			}
		}
	}

	// Reservamos memoria en GPU
	err = 0;
	tam_datosDeltaTDouble = 0;
	tam_datosAcumDouble2Nivel = 0;
	for (l=0; l<numNiveles; l++) {
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				cudaMalloc((void **)&(d_datosNivel[l][i].areaYCosPhi), (nvy+2)*sizeof(double2));
				cudaMalloc((void **)&(d_datosNivel[l][i].anchoVolumenes), (nvy+1)*sizeof(double));
				cudaMalloc((void **)&(d_datosNivel[l][i].altoVolumenes), nvy*sizeof(double));
			}
		}
		factorCorreccionNivel[l] = 1.0/(ratioRefNivel[l]*ratioRefNivel[l]);
		tam_datosVolDoubleNivel[l] = numVolumenesNivel[l]*sizeof(double);
		tam_datosVolDouble2Nivel[l] = numVolumenesNivel[l]*sizeof(double2);
		tam_datosDeltaTDouble = max(tam_datosDeltaTDouble, tam_datosVolDoubleNivel[l]);
		tam_datosAcumDouble2Nivel = max(tam_datosAcumDouble2Nivel, tam_datosVolDouble2Nivel[l]);
		cudaMalloc((void **)&(d_datosVolumenesNivel_1[l]), tam_datosVolDouble2Nivel[l]);
		cudaMalloc((void **)&(d_datosVolumenesNivel_2[l]), tam_datosVolDouble2Nivel[l]);
		cudaMalloc((void **)&(d_friccionesNivel[l]), tam_datosVolDoubleNivel[l]);
		if (l > 0) {
			tam_datosCopiaNivel[l] = numVolumenesNivel[l]*sizeof(int);
			cudaMalloc((void **)&(d_posCopiaNivel[l]), tam_datosCopiaNivel[l]);
#if (NESTED_ALGORITHM == 1)
			cudaMalloc((void **)&(d_mediaEtaNivel[l]), numVolumenesNivel[l]*sizeof(double)/(ratioRefNivel[l]*ratioRefNivel[l]));
			cudaMalloc((void **)&(d_mediaNivel_2[l]), numVolumenesNivel[l]*sizeof(double2)/(ratioRefNivel[l]*ratioRefNivel[l]));
#else
			d_mediaEtaNivel[l] = 0;
			d_mediaNivel_2[l] = 0;
#endif
		}
		if ((numNiveles > 1) && (l < numNiveles-1)) {
			tam_datosRefinarNivel[l] = numVolumenesNivel[l]*sizeof(bool);
			cudaMalloc((void **)&(d_datosVolumenesNivelSig_1[l]), tam_datosVolDouble2Nivel[l]);
			cudaMalloc((void **)&(d_datosVolumenesNivelSig_2[l]), tam_datosVolDouble2Nivel[l]);
			cudaMalloc((void **)&(d_refinarNivel[l]), tam_datosRefinarNivel[l]);
			cudaMalloc((void **)&(d_correccionEtaNivel[l]), tam_datosVolDoubleNivel[l]);
			cudaMalloc((void **)&(d_correccionNivel_2[l]), tam_datosVolDouble2Nivel[l]);
		}
		if (l < numNiveles-1)
			cudaMalloc((void **)&(d_deformacionAcumuladaNivel[l]), tam_datosVolDoubleNivel[l]);
		if (guardarEtaMax)
			cudaMalloc((void **)&(d_eta1MaximaNivel[l]), tam_datosVolDoubleNivel[l]);
		if (guardarModuloVelocidadMax)
			cudaMalloc((void **)&(d_moduloVelocidadMaximaNivel[l]), tam_datosVolDoubleNivel[l]);
		if (guardarModuloCaudalMax)
			cudaMalloc((void **)&(d_moduloCaudalMaximoNivel[l]), tam_datosVolDoubleNivel[l]);
		if (guardarFlujoMomentoMax)
			cudaMalloc((void **)&(d_flujoMomentoMaximoNivel[l]), tam_datosVolDoubleNivel[l]);
		if (guardarTiemposLlegada || reservarEta1Inicial) {
			cudaMalloc((void **)&(d_tiemposLlegadaNivel[l]), tam_datosVolDoubleNivel[l]);
			cudaMalloc((void **)&(d_eta1InicialNivel[l]), tam_datosVolDoubleNivel[l]);
		}
	}
	if ((okada_flag == OKADA_STANDARD) || (okada_flag == OKADA_STANDARD_FROM_FILE)) {
		cudaMalloc((void **)&(d_deformacionNivel0[0]), (int64_t) submallasDeformacion[0].z*submallasDeformacion[0].w*sizeof(double));
	}
#if (INGV == 1)
	else if (okada_flag == DEFORMATION_FROM_FILE) {
		for (i=0; i<numFaults; i++)
			cudaMalloc((void **)&(d_deformacionNivel0[i]), (int64_t) submallasDeformacion[i].z*submallasDeformacion[i].w*sizeof(double));
	}
	else if ((okada_flag == OKADA_TRIANGULAR) || (okada_flag == OKADA_TRIANGULAR_FROM_FILE)) {
		cudaMalloc((void **)&(d_deformacionNivel0[0]), (int64_t) submallasDeformacion[0].z*submallasDeformacion[0].w*sizeof(double));
		for (i=0; i<numFaults; i++) {
			cudaMalloc((void **)&(d_vc[i]), 4*sizeof(double2));
			cudaMalloc((void **)&(d_vz[i]), 4*sizeof(double));
			cudaMalloc((void **)&(d_SLIPVEC[i]), 3*sizeof(double));
		}
	}
	if (kajiura_flag == 1) {
		int64_t tam_datosKajiura = 0;
		int64_t tam2;
		for (i=0; i<numFaults; i++) {
			tam2 = (int64_t) submallasDeformacion[i].z*submallasDeformacion[i].w*sizeof(cuDoubleComplex);
			tam_datosKajiura = max(tam_datosKajiura, tam2);
			cudaMalloc((void **)&(d_F2Sx[i]), submallasDeformacion[i].z*sizeof(double));
			cudaMalloc((void **)&(d_F2Sy[i]), submallasDeformacion[i].w*sizeof(double));
		}
		cudaMalloc((void **)&d_datosKajiura, tam_datosKajiura);
	}
#endif
	if (numNiveles > 1) {
		cudaMalloc((void **)&d_activacionMallasAnidadas, numVolumenesNivel[0]*sizeof(bool));
	}
	cudaMalloc((void **)&d_deltaTVolumenesNivel, tam_datosDeltaTDouble);
	cudaMalloc((void **)&d_acumuladorNivel_1, tam_datosAcumDouble2Nivel);
	err_cuda = cudaMalloc( (void **)&d_acumuladorNivel_2, tam_datosAcumDouble2Nivel);
	if ((err_cuda != cudaErrorMemoryAllocation) && (kajiura_flag == 1)) {
		// Comprobamos si hay memoria suficiente para crear los planes para el Kajiura
		cufftHandle plan;
		if ((okada_flag == OKADA_STANDARD) || (okada_flag == OKADA_STANDARD_FROM_FILE) || (okada_flag == OKADA_TRIANGULAR) ||
			(okada_flag == OKADA_TRIANGULAR_FROM_FILE)) {
			if (cufftPlan2d(&plan, submallasDeformacion[0].w, submallasDeformacion[0].z, CUFFT_Z2Z) != CUFFT_ALLOC_FAILED)
				cufftDestroy(plan);
			else
				err_cuda = cudaErrorMemoryAllocation;
		}
		else if (okada_flag == DEFORMATION_FROM_FILE) {
			encontrado = false;
			i = 0;
			while ((i < numFaults) && (! encontrado)) {
				if (cufftPlan2d(&plan, submallasDeformacion[i].w, submallasDeformacion[i].z, CUFFT_Z2Z) != CUFFT_ALLOC_FAILED) {
					cufftDestroy(plan);
					i++;
				}
				else {
					err_cuda = cudaErrorMemoryAllocation;
					encontrado = true;
				}
			}
		}
	}
	if (err_cuda == cudaErrorMemoryAllocation) {
		for (l=0; l<numNiveles; l++) {
			for (i=0; i<numSubmallasNivel[l]; i++) {
				if (datosClusterCPU[l][i].iniy != -1) {
					cudaFree(d_datosNivel[l][i].areaYCosPhi);
					cudaFree(d_datosNivel[l][i].anchoVolumenes);
					cudaFree(d_datosNivel[l][i].altoVolumenes);
				}
			}
			cudaFree(d_datosVolumenesNivel_1[l]);
			cudaFree(d_datosVolumenesNivel_2[l]);
			cudaFree(d_friccionesNivel[l]);
			if (l > 0) {
				cudaFree(d_posCopiaNivel[l]);
				cudaFree(d_mediaEtaNivel[l]);
				cudaFree(d_mediaNivel_2[l]);
			}
			if ((numNiveles > 1) && (l < numNiveles-1)) {
				cudaFree(d_datosVolumenesNivelSig_1[l]);
				cudaFree(d_datosVolumenesNivelSig_2[l]);
				cudaFree(d_refinarNivel[l]);
				cudaFree(d_correccionEtaNivel[l]);
				cudaFree(d_correccionNivel_2[l]);
			}
			if (l < numNiveles-1)
				cudaFree(d_deformacionAcumuladaNivel[l]);
			if (guardarEtaMax)
				cudaFree(d_eta1MaximaNivel[l]);
			if (guardarModuloVelocidadMax)
				cudaFree(d_moduloVelocidadMaximaNivel[l]);
			if (guardarModuloCaudalMax)
				cudaFree(d_moduloCaudalMaximoNivel[l]);
			if (guardarFlujoMomentoMax)
				cudaFree(d_flujoMomentoMaximoNivel[l]);
			if (guardarTiemposLlegada || reservarEta1Inicial) {
				cudaFree(d_tiemposLlegadaNivel[l]);
				cudaFree(d_eta1InicialNivel[l]);
			}
		}
		if ((okada_flag == OKADA_STANDARD) || (okada_flag == OKADA_STANDARD_FROM_FILE)) {
			cudaFree(d_deformacionNivel0[0]);
		}
#if (INGV == 1)
		else if (okada_flag == DEFORMATION_FROM_FILE) {
			for (i=0; i<numFaults; i++)
				cudaFree(d_deformacionNivel0[i]);
		}
		else if ((okada_flag == OKADA_TRIANGULAR) || (okada_flag == OKADA_TRIANGULAR_FROM_FILE)) {
			cudaFree(d_deformacionNivel0[0]);
			for (i=0; i<numFaults; i++) {
				cudaFree(d_vc[i]);
				cudaFree(d_vz[i]);
				cudaFree(d_SLIPVEC[i]);
			}
		}
		if (kajiura_flag == 1) {
			cudaFree(d_datosKajiura);
			for (i=0; i<numFaults; i++) {
				cudaFree(d_F2Sx[i]);
				cudaFree(d_F2Sy[i]);
			}
		}
#endif
		if (numNiveles > 1) {
			cudaFree(d_activacionMallasAnidadas);
		}
		cudaFree(d_deltaTVolumenesNivel);
		cudaFree(d_acumuladorNivel_1);
		err = 1;
	}
	if (leer_fichero_puntos == 1) {
		cudaMalloc((void **)&d_datosVolumenesNivelGPU_1, numNiveles*sizeof(double2 *));
		cudaMalloc((void **)&d_datosVolumenesNivelGPU_2, numNiveles*sizeof(double2 *));
		cudaMalloc((void **)&d_posicionesVolumenesGuardado, (int64_t) numPuntosGuardarTotal*sizeof(int2));
		cudaMalloc((void **)&d_datosVolumenesGuardado_1, tam_datosVolGuardadoDouble2);
		err_cuda = cudaMalloc((void **)&d_datosVolumenesGuardado_2, tam_datosVolGuardadoDouble2);
		if (err_cuda == cudaErrorMemoryAllocation) {
			cudaFree(d_datosVolumenesNivelGPU_1);
			cudaFree(d_datosVolumenesNivelGPU_2);
			cudaFree(d_posicionesVolumenesGuardado);
			cudaFree(d_datosVolumenesGuardado_1);
#if (INGV == 1)
			liberarMemoria(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2, d_friccionesNivel, d_datosNivel,
				d_datosVolumenesNivelSig_1, d_datosVolumenesNivelSig_2, numSubmallasNivel, d_posCopiaNivel, d_activacionMallasAnidadas,
				d_deltaTVolumenesNivel, d_acumuladorNivel_1, d_acumuladorNivel_2, d_refinarNivel, d_correccionEtaNivel, d_correccionNivel_2,
				d_mediaEtaNivel, d_mediaNivel_2, 0, d_posicionesVolumenesGuardado, d_datosVolumenesGuardado_1, d_datosVolumenesGuardado_2,
				d_datosVolumenesNivelGPU_1, d_datosVolumenesNivelGPU_2, guardarEtaMax, guardarModuloVelocidadMax, guardarModuloCaudalMax,
				guardarFlujoMomentoMax, guardarTiemposLlegada, d_eta1InicialNivel, reservarEta1Inicial, d_eta1MaximaNivel,
				d_moduloVelocidadMaximaNivel, d_moduloCaudalMaximoNivel, d_flujoMomentoMaximoNivel, d_tiemposLlegadaNivel,
				okada_flag, kajiura_flag, numFaults, d_deformacionNivel0, d_deformacionAcumuladaNivel, d_vc, d_vz, d_SLIPVEC,
				d_datosKajiura, d_F2Sx, d_F2Sy);
#else
			liberarMemoria(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2, d_friccionesNivel, d_datosNivel,
				d_datosVolumenesNivelSig_1, d_datosVolumenesNivelSig_2, numSubmallasNivel, d_posCopiaNivel, d_activacionMallasAnidadas,
				d_deltaTVolumenesNivel, d_acumuladorNivel_1, d_acumuladorNivel_2, d_refinarNivel, d_correccionEtaNivel, d_correccionNivel_2,
				d_mediaEtaNivel, d_mediaNivel_2, 0, d_posicionesVolumenesGuardado, d_datosVolumenesGuardado_1, d_datosVolumenesGuardado_2,
				d_datosVolumenesNivelGPU_1, d_datosVolumenesNivelGPU_2, guardarEtaMax, guardarModuloVelocidadMax, guardarModuloCaudalMax,
				guardarFlujoMomentoMax, guardarTiemposLlegada, d_eta1InicialNivel, reservarEta1Inicial, d_eta1MaximaNivel,
				d_moduloVelocidadMaximaNivel, d_moduloCaudalMaximoNivel, d_flujoMomentoMaximoNivel, d_tiemposLlegadaNivel,
				okada_flag, numFaults, d_deformacionNivel0, d_deformacionAcumuladaNivel);
#endif
			err = 1;
		}
	}

	// Comprobamos si se ha producido un error en algún proceso
//	MPI_Allreduce(&err, &err_total, 1, MPI_INT, MPI_MAX, comm_cartesiano);
err_total = 0;

	// Asignamos los punteros de datosClusterGPU
	for (l=0; l<numNiveles; l++) {
		pos = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				// j = número de volúmenes en una fila contando los volúmenes fantasma
				j = nvx + 4;
				if (l == numNiveles-1) {
					datosClusterGPU[l][i].d_datosVolumenesComClusterIzq_1 = d_datosVolumenesNivel_1[l] + pos + 2*j + 2;
					datosClusterGPU[l][i].d_datosVolumenesComClusterIzq_2 = d_datosVolumenesNivel_2[l] + pos + 2*j + 2;
					datosClusterGPU[l][i].d_datosVolumenesComClusterDer_1 = d_datosVolumenesNivel_1[l] + pos + 2*j + nvx;
					datosClusterGPU[l][i].d_datosVolumenesComClusterDer_2 = d_datosVolumenesNivel_2[l] + pos + 2*j + nvx;
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterIzq_1 = d_datosVolumenesNivel_1[l] + pos + 2*j + nvx + 2;
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterIzq_2 = d_datosVolumenesNivel_2[l] + pos + 2*j + nvx + 2;
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterDer_1 = d_datosVolumenesNivel_1[l] + pos + 2*j;
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterDer_2 = d_datosVolumenesNivel_2[l] + pos + 2*j;

					datosClusterGPU[l][i].d_datosVolumenesComClusterSup_1 = d_datosVolumenesNivel_1[l] + pos + 2*j;
					datosClusterGPU[l][i].d_datosVolumenesComClusterSup_2 = d_datosVolumenesNivel_2[l] + pos + 2*j;
					datosClusterGPU[l][i].d_datosVolumenesComClusterInf_1 = d_datosVolumenesNivel_1[l] + pos + j*nvy;
					datosClusterGPU[l][i].d_datosVolumenesComClusterInf_2 = d_datosVolumenesNivel_2[l] + pos + j*nvy;
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterSup_1 = d_datosVolumenesNivel_1[l] + pos + j*(nvy + 2);
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterSup_2 = d_datosVolumenesNivel_2[l] + pos + j*(nvy + 2);
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterInf_1 = d_datosVolumenesNivel_1[l] + pos;
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterInf_2 = d_datosVolumenesNivel_2[l] + pos;
				}
				else {
					datosClusterGPU[l][i].d_datosVolumenesComClusterIzq_1 = d_datosVolumenesNivelSig_1[l] + pos + 2*j + 2;
					datosClusterGPU[l][i].d_datosVolumenesComClusterIzq_2 = d_datosVolumenesNivel_2[l]    + pos + 2*j + 2;
					datosClusterGPU[l][i].d_datosVolumenesComClusterDer_1 = d_datosVolumenesNivelSig_1[l] + pos + 2*j + nvx;
					datosClusterGPU[l][i].d_datosVolumenesComClusterDer_2 = d_datosVolumenesNivel_2[l]    + pos + 2*j + nvx;
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterIzq_1 = d_datosVolumenesNivelSig_1[l] + pos + 2*j + nvx + 2;
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterIzq_2 = d_datosVolumenesNivel_2[l]    + pos + 2*j + nvx + 2;
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterDer_1 = d_datosVolumenesNivelSig_1[l] + pos + 2*j;
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterDer_2 = d_datosVolumenesNivel_2[l]    + pos + 2*j;

					datosClusterGPU[l][i].d_datosVolumenesComClusterSup_1 = d_datosVolumenesNivelSig_1[l] + pos + 2*j;
					datosClusterGPU[l][i].d_datosVolumenesComClusterSup_2 = d_datosVolumenesNivel_2[l]    + pos + 2*j;
					datosClusterGPU[l][i].d_datosVolumenesComClusterInf_1 = d_datosVolumenesNivelSig_1[l] + pos + j*nvy;
					datosClusterGPU[l][i].d_datosVolumenesComClusterInf_2 = d_datosVolumenesNivel_2[l]    + pos + j*nvy;
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterSup_1 = d_datosVolumenesNivelSig_1[l] + pos + j*(nvy + 2);
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterSup_2 = d_datosVolumenesNivel_2[l]    + pos + j*(nvy + 2);
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterInf_1 = d_datosVolumenesNivelSig_1[l] + pos;
					datosClusterGPU[l][i].d_datosVolumenesComOtroClusterInf_2 = d_datosVolumenesNivel_2[l]    + pos;
				}
				pos += (nvx + 4)*(nvy + 4);
			}
		}
	}

	// Fijamos los tamaños relativos de la caché L1 y la memoria compartida
	cudaFuncSetCacheConfig(procesarAristasVerDeltaTInicialNivel0GPU, cudaFuncCachePreferL1);
	cudaFuncSetCacheConfig(procesarAristasHorDeltaTInicialNivel0GPU, cudaFuncCachePreferL1);
	cudaFuncSetCacheConfig(procesarAristasVerNivel0Paso1GPU, cudaFuncCachePreferL1);
	cudaFuncSetCacheConfig(procesarAristasVerNivel0Paso2GPU, cudaFuncCachePreferL1);
	cudaFuncSetCacheConfig(procesarAristasHorNivel0Paso1GPU, cudaFuncCachePreferL1);
	cudaFuncSetCacheConfig(procesarAristasHorNivel0Paso2GPU, cudaFuncCachePreferL1);
	cudaFuncSetCacheConfig(procesarAristasVerDeltaTInicialNivel1GPU, cudaFuncCachePreferL1);
	cudaFuncSetCacheConfig(procesarAristasHorDeltaTInicialNivel1GPU, cudaFuncCachePreferL1);
	cudaFuncSetCacheConfig(procesarAristasVerNivel1Paso1GPU, cudaFuncCachePreferL1);
	cudaFuncSetCacheConfig(procesarAristasVerNivel1Paso2GPU, cudaFuncCachePreferL1);
	cudaFuncSetCacheConfig(procesarAristasHorNivel1Paso1GPU, cudaFuncCachePreferL1);
	cudaFuncSetCacheConfig(procesarAristasHorNivel1Paso2GPU, cudaFuncCachePreferL1);
	cudaFuncSetCacheConfig(obtenerMediaSubmallaNivel1GPU, cudaFuncCachePreferShared);
	cudaFuncSetCacheConfig(corregirSolucionSubmallaDiferenciasNivel1GPU, cudaFuncCachePreferShared);

	if (err_total != 1) {
#if (INGV == 1)
		if (kajiura_flag == 1) {
			iter = crearDatosCPUKajiura(datosNivel, numFaults, submallasDeformacion, F2Sx, F2Sy, H);
			if (iter == 1) {
				liberarMemoria(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2, d_friccionesNivel, d_datosNivel,
					d_datosVolumenesNivelSig_1, d_datosVolumenesNivelSig_2, numSubmallasNivel, d_posCopiaNivel, d_activacionMallasAnidadas,
					d_deltaTVolumenesNivel, d_acumuladorNivel_1, d_acumuladorNivel_2, d_refinarNivel, d_correccionEtaNivel, d_correccionNivel_2,
					d_mediaEtaNivel, d_mediaNivel_2, leer_fichero_puntos, d_posicionesVolumenesGuardado, d_datosVolumenesGuardado_1,
					d_datosVolumenesGuardado_2, d_datosVolumenesNivelGPU_1, d_datosVolumenesNivelGPU_2, guardarEtaMax, guardarModuloVelocidadMax,
					guardarModuloCaudalMax, guardarFlujoMomentoMax, guardarTiemposLlegada, d_eta1InicialNivel, reservarEta1Inicial,
					d_eta1MaximaNivel, d_moduloVelocidadMaximaNivel, d_moduloCaudalMaximoNivel, d_flujoMomentoMaximoNivel,
					d_tiemposLlegadaNivel, okada_flag, kajiura_flag, numFaults, d_deformacionNivel0, d_deformacionAcumuladaNivel,
					d_vc, d_vz, d_SLIPVEC, d_datosKajiura, d_F2Sx, d_F2Sy);
				return 2;
			}
		}
#endif
		// Copiamos los datos de CPU a GPU
		// j y k = Desplazamiento a aplicar en areaYCosPhi en los datos de GPU y CPU, respectivamente
		j = ((id_hebraY == 0) ? 1 : 0);
		k = datosClusterCPU[0][0].iniy;
		if (id_hebraY != 0)
			k--;
		if (num_procsY == 1)
			tam_datosAltoVolDouble2Nivel = (datosClusterCPU[0][0].numVoly)*sizeof(double2);
		else if ((id_hebraY == 0) || (id_hebraY == num_procsY-1))
			tam_datosAltoVolDouble2Nivel = (datosClusterCPU[0][0].numVoly + 1)*sizeof(double2);
		else
			tam_datosAltoVolDouble2Nivel = (datosClusterCPU[0][0].numVoly + 2)*sizeof(double2);

		for (l=0; l<numNiveles; l++) {
			for (i=0; i<numSubmallasNivel[l]; i++) {
				if (datosClusterCPU[l][i].iniy != -1) {
					if (l > 0) {
						// j y k = Desplazamiento a aplicar en areaYCosPhi en los datos de GPU y CPU, respectivamente
						j = ((datosClusterCPU[l][i].iniy == 0) ? 1 : 0);
						k = datosClusterCPU[l][i].iniy;
						if (k != 0)
							k--;
						if ((datosClusterCPU[l][i].iniy == 0) && ultimaHebraYSubmalla[l][i])
							tam_datosAltoVolDouble2Nivel = (datosClusterCPU[l][i].numVoly)*sizeof(double2);
						else if ((datosClusterCPU[l][i].iniy == 0) || ultimaHebraYSubmalla[l][i])
							tam_datosAltoVolDouble2Nivel = (datosClusterCPU[l][i].numVoly + 1)*sizeof(double2);
						else
							tam_datosAltoVolDouble2Nivel = (datosClusterCPU[l][i].numVoly + 2)*sizeof(double2);
					}
					nvy = datosClusterCPU[l][i].numVoly;
					cudaMemcpy(d_datosNivel[l][i].areaYCosPhi+j, datosNivel[l][i].areaYCosPhi+k, tam_datosAltoVolDouble2Nivel, cudaMemcpyHostToDevice);
					cudaMemcpy(d_datosNivel[l][i].anchoVolumenes, datosNivel[l][i].anchoVolumenes+(datosClusterCPU[l][i].iniy),
						(nvy+1)*sizeof(double), cudaMemcpyHostToDevice);
					cudaMemcpy(d_datosNivel[l][i].altoVolumenes, datosNivel[l][i].altoVolumenes+(datosClusterCPU[l][i].iniy),
						nvy*sizeof(double), cudaMemcpyHostToDevice);
				}
			}
			cudaMemcpy(d_datosVolumenesNivel_1[l], datosVolumenesNivel_1[l], tam_datosVolDouble2Nivel[l], cudaMemcpyHostToDevice);
			cudaMemcpy(d_datosVolumenesNivel_2[l], datosVolumenesNivel_2[l], tam_datosVolDouble2Nivel[l], cudaMemcpyHostToDevice);
			if (l > 0)
				cudaMemcpy(d_posCopiaNivel[l], posCopiaNivel[l], tam_datosCopiaNivel[l], cudaMemcpyHostToDevice);
			if ((numNiveles > 1) && (l < numNiveles-1))
				cudaMemcpy(d_refinarNivel[l], refinarNivel[l], tam_datosRefinarNivel[l], cudaMemcpyHostToDevice);
			if (l < numNiveles-1)
				cudaMemset(d_deformacionAcumuladaNivel[l], 0, tam_datosVolDoubleNivel[l]);
		}
#if (INGV == 1)
		if (okada_flag == DEFORMATION_FROM_FILE) {
			for (i=0; i<numFaults; i++) {
				int64_t tam2 = (int64_t) submallasDeformacion[i].z*submallasDeformacion[i].w*sizeof(double);
				cudaMemcpy(d_deformacionNivel0[i], deformacionNivel0[i], tam2, cudaMemcpyHostToDevice);
			}
		}
		else if ((okada_flag == OKADA_TRIANGULAR) || (okada_flag == OKADA_TRIANGULAR_FROM_FILE)) {
			for (i=0; i<numFaults; i++) {
				cudaMemcpy(d_vc[i], vc[i], 4*sizeof(double2), cudaMemcpyHostToDevice);
				cudaMemcpy(d_vz[i], DEPTH_v[i], 4*sizeof(double), cudaMemcpyHostToDevice);
				cudaMemcpy(d_SLIPVEC[i], SLIPVEC[i], 3*sizeof(double), cudaMemcpyHostToDevice);
			}
		}
		if (kajiura_flag == 1) {
			for (i=0; i<numFaults; i++) {
				cudaMemcpy(d_F2Sx[i], F2Sx[i], submallasDeformacion[i].z*sizeof(double), cudaMemcpyHostToDevice);
				cudaMemcpy(d_F2Sy[i], F2Sy[i], submallasDeformacion[i].w*sizeof(double), cudaMemcpyHostToDevice);
			}
		}
#endif
		if (leer_fichero_puntos == 1) {
			cudaMemcpy(d_datosVolumenesNivelGPU_1, d_datosVolumenesNivel_1, numNiveles*sizeof(double2 *), cudaMemcpyHostToDevice);
			cudaMemcpy(d_datosVolumenesNivelGPU_2, d_datosVolumenesNivel_2, numNiveles*sizeof(double2 *), cudaMemcpyHostToDevice);
			cudaMemcpy(d_posicionesVolumenesGuardado, posicionesVolumenesGuardado, (int64_t) numPuntosGuardarTotal*sizeof(int2), cudaMemcpyHostToDevice);
		}
		cudaMemcpy(d_friccionesNivel[0], friccionesNivel0, tam_datosVolDoubleNivel[0], cudaMemcpyHostToDevice);
		normalizarEInterpolarFricciones(numNiveles, datosClusterCPU, submallasNivel, numSubmallasNivel, d_friccionesNivel,
			submallaNivelSuperior, ratioRefNivel, blockGridEstNivel, blockGridFanNivel[0][0], threadBlockEst,
			L, H, streams, nstreams, id_hebraX, id_hebraY, ultimaHebraXSubmalla[0][0], ultimaHebraYSubmalla[0][0]);
		if (numNiveles > 1) {
			cudaMemset(d_activacionMallasAnidadas, 0, numVolumenesNivel[0]*sizeof(bool));
			inicializarActivacionMallasAnidadasGPU<<<blockGridEstNivel[0][0], threadBlockEst>>>(d_activacionMallasAnidadas,
				d_refinarNivel[0], datosClusterCPU[0][0].numVolx, datosClusterCPU[0][0].numVoly);
		}
		cudaDeviceSynchronize();

		if (continuar_simulacion == 1) {
			// Continuación de una simulación anterior
			// Asignamos el tiempo inicial (tiempo_continuar se asignó en Problema.cxx)
			for (l=0; l<numNiveles; l++) {
				for (i=0; i<numSubmallasNivel[l]; i++) {
					tiempoAntSubmalla[l][i] = tiempo_continuar;
					tiempoActSubmalla[l][i] = tiempo_continuar;
				}
			}

/*			if (id_hebra == 0) {
				fprintf(stdout, "\nNetCDF result files found with the specified stored variables and parameter values. ");
				fprintf(stdout, "Resuming the simulation at %g sec\n", tiempoActSubmalla[0][0]*T);
			}*/

			sigTiempoGuardarSeries = tiempoActSubmalla[0][0] + tiempoGuardarSeries;
			for (l=0; l<numNiveles; l++)
				sigTiempoGuardarNetCDF[l] = tiempoActSubmalla[0][0] + tiempoGuardarNetCDF[l];
			// Saltamos las fallas de Okada anteriores al tiempo actual
			while ((defTime[fallaOkada] <= 0.0) || (defTime[fallaOkada] < tiempoActSubmalla[0][0]*T))
				fallaOkada++;
		}
		else {
			// Nueva simulación
			// Asignamos el tiempo inicial
			for (l=0; l<numNiveles; l++) {
				for (i=0; i<numSubmallasNivel[l]; i++) {
					tiempoAntSubmalla[l][i] = 0.0;
					tiempoActSubmalla[l][i] = 0.0;
				}
			}

/*			if (id_hebra == 0) {
				if (continuar_simulacion == 2)
					fprintf(stdout, "\nNetCDF result files found but eta, ux or uy were not found in some of them. Starting a new simulation.\n");
				else if (continuar_simulacion == 3)
					fprintf(stdout, "\nNetCDF result files found but stored variables do not agree. Starting a new simulation.\n");
				else if (continuar_simulacion == 4)
					fprintf(stdout, "\nNetCDF result files found but the values of some parameters do not agree. Starting a new simulation.\n");
				else if (continuar_simulacion == 5)
					fprintf(stdout, "\nSome NetCDF result files not found. Starting a new simulation.\n");
			}*/

			// Aplicamos Okada o gaussiana si es necesario
#if (INGV == 1)
			if ((okada_flag == OKADA_STANDARD) || (okada_flag == OKADA_STANDARD_FROM_FILE) || (okada_flag == OKADA_TRIANGULAR) ||
				(okada_flag == OKADA_TRIANGULAR_FROM_FILE) || (okada_flag == DEFORMATION_FROM_FILE)) {
				// Calculamos scale y offset de la deformación
				scale_def = (max_def - min_def) / (pow(2,16) - 1);
				offset_def = min_def + pow(2,15) * scale_def;
				// Aplicamos Okada
				encontrado = true;
				inicializarFlagsWarningsDef<<<blockGridWarning, threadBlockWarning>>>();
				while ((fallaOkada < numFaults) && encontrado) {
					if (defTime[fallaOkada] <= 0.0) {
/*						if (id_hebra == 0)
							fprintf(stdout, "Applying Okada with fault %d\n", fallaOkada+1);*/
						aplicarOkada(numNiveles, okada_flag, fallaOkada, kajiura_flag, depth_kajiura, datosClusterCPU, datosNivel,
							submallasNivel, numSubmallasNivel, submallasDeformacion[fallaOkada], d_datosVolumenesNivel_1, d_eta1InicialNivel,
							false, d_deformacionNivel0, d_deformacionAcumuladaNivel, d_datosKajiura, d_F2Sx[fallaOkada], d_F2Sy[fallaOkada],
							submallaNivelSuperior, ratioRefNivel, LON_C[fallaOkada], LAT_C[fallaOkada], DEPTH_C[fallaOkada], FAULT_L[fallaOkada],
							FAULT_W[fallaOkada], STRIKE[fallaOkada], DIP[fallaOkada], RAKE[fallaOkada], SLIP[fallaOkada], d_vc[fallaOkada],
							d_vz[fallaOkada], LONCTRI[fallaOkada], LATCTRI[fallaOkada], d_SLIPVEC[fallaOkada], blockGridOkada[fallaOkada],
							blockGridEstNivel, threadBlockEst, H, streams, nstreams);
						fallaOkada++;
					}
					else encontrado = false;
				}
				// Comprobación de warnings de los valores de la deformación
				cudaMemcpyFromSymbol(&avisoNaNEnDef, d_avisoNaNEnDef, sizeof(int2), 0, cudaMemcpyDeviceToHost);
				cudaMemcpyFromSymbol(&avisoValorGrandeEnDef, d_avisoValorGrandeEnDef, sizeof(int2), 0, cudaMemcpyDeviceToHost);
//				MPI_Bcast(&avisoNaNEnDef, 1, tipo_int2, 0, comm_cartesiano);
//				MPI_Bcast(&avisoValorGrandeEnDef, 1, tipo_int2, 0, comm_cartesiano);
				if (avisoNaNEnDef.x)
					fprintf(stdout, "Warning, process %d: NaN set to zero in fault %d\n", id_hebra, avisoNaNEnDef.y+1);
				if (avisoValorGrandeEnDef.x)
					fprintf(stdout, "Warning, process %d: Value out of [-500,500] meters interval in fault %d\n", id_hebra, avisoValorGrandeEnDef.y+1);
			}
			else if (okada_flag == GAUSSIAN) {
				// Aplicamos la gaussiana inicial
/*				if (id_hebra == 0)
					fprintf(stdout, "Applying gaussian\n");*/
				aplicarGaussiana(numNiveles, datosClusterCPU, datosNivel, submallasNivel, numSubmallasNivel, d_datosVolumenesNivel_1,
					lonGauss, latGauss, heightGauss, sigmaGauss, blockGridEstNivel, threadBlockEst, H, streams, nstreams);
			}
#else
			if ((okada_flag == OKADA_STANDARD) || (okada_flag == OKADA_STANDARD_FROM_FILE)) {
				// Aplicamos Okada
				// Calculamos scale y offset de la deformación
				scale_def = (max_def - min_def) / (pow(2,16) - 1);
				offset_def = min_def + pow(2,15) * scale_def;
				encontrado = true;
				inicializarFlagsWarningsDef<<<blockGridWarning, threadBlockWarning>>>();
				while ((fallaOkada < numFaults) && encontrado) {
					if (defTime[fallaOkada] <= 0.0) {
/*						if (id_hebra == 0)
							fprintf(stdout, "Applying Okada with fault %d\n", fallaOkada+1);*/
						aplicarOkada(numNiveles, okada_flag, fallaOkada, datosClusterCPU, datosNivel, submallasNivel, numSubmallasNivel,
							submallasDeformacion[fallaOkada], d_datosVolumenesNivel_1, d_eta1InicialNivel, false, d_deformacionNivel0,
							d_deformacionAcumuladaNivel, submallaNivelSuperior, ratioRefNivel, LON_C[fallaOkada], LAT_C[fallaOkada],
							DEPTH_C[fallaOkada], FAULT_L[fallaOkada], FAULT_W[fallaOkada], STRIKE[fallaOkada], DIP[fallaOkada],
							RAKE[fallaOkada], SLIP[fallaOkada], blockGridOkada[fallaOkada], blockGridEstNivel, threadBlockEst,
							H, streams, nstreams);
						fallaOkada++;
					}
					else encontrado = false;
				}
				// Comprobación de warnings de los valores de la deformación
				cudaMemcpyFromSymbol(&avisoNaNEnDef, d_avisoNaNEnDef, sizeof(int2), 0, cudaMemcpyDeviceToHost);
				cudaMemcpyFromSymbol(&avisoValorGrandeEnDef, d_avisoValorGrandeEnDef, sizeof(int2), 0, cudaMemcpyDeviceToHost);
//				MPI_Bcast(&avisoNaNEnDef, 1, tipo_int2, 0, comm_cartesiano);
//				MPI_Bcast(&avisoValorGrandeEnDef, 1, tipo_int2, 0, comm_cartesiano);
				if (avisoNaNEnDef.x)
					fprintf(stdout, "Warning, process %d: NaN set to zero in fault %d\n", id_hebra, avisoNaNEnDef.y+1);
				if (avisoValorGrandeEnDef.x)
					fprintf(stdout, "Warning, process %d: Value out of [-500,500] meters interval in fault %d\n", id_hebra, avisoValorGrandeEnDef.y+1);
			}
#endif
			cudaDeviceSynchronize();

			if (guardarEtaMax) {
				// Calculamos scale y offset de eta_max
				scale_etamax = (max_etamax - min_etamax) / (pow(2,16) - 1);
				offset_etamax = min_etamax + pow(2,15) * scale_etamax;
				inicializarEta1Maxima(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_eta1MaximaNivel, submallasNivel,
					numSubmallasNivel, epsilon_h, blockGridEstNivel, threadBlockEst, streams, nstreams);
			}
			if (guardarModuloVelocidadMax) {
				inicializarModuloVelocidadMaxima(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2,
					d_moduloVelocidadMaximaNivel, submallasNivel, numSubmallasNivel, epsilon_h, blockGridEstNivel,
					threadBlockEst, streams, nstreams);
			}
			if (guardarModuloCaudalMax) {
				inicializarModuloCaudalMaximo(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2,
					d_moduloCaudalMaximoNivel, submallasNivel, numSubmallasNivel, blockGridEstNivel, threadBlockEst, streams, nstreams);
			}
			if (guardarFlujoMomentoMax) {
				// Calculamos scale y offset de max_momentum_flux
				scale_fluxmax = (max_fluxmax - min_fluxmax) / (pow(2,16) - 1);
				offset_fluxmax = min_fluxmax + pow(2,15) * scale_fluxmax;
				inicializarFlujoMomentoMaximo(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2,
					d_flujoMomentoMaximoNivel, submallasNivel, numSubmallasNivel, epsilon_h, blockGridEstNivel,
					threadBlockEst, streams, nstreams);
			}
			if (guardarTiemposLlegada || reservarEta1Inicial) {
				inicializarEta1Maxima(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_eta1InicialNivel, submallasNivel,
					numSubmallasNivel, epsilon_h, blockGridEstNivel, threadBlockEst, streams, nstreams);
				inicializarTiemposLlegada(numNiveles, datosClusterCPU, d_tiemposLlegadaNivel, submallasNivel, numSubmallasNivel,
					blockGridEstNivel, threadBlockEst, streams, nstreams);
			}
		}

		for (l=1; l<numNiveles; l++) {
			pos = k = 0;
			for (i=0; i<numSubmallasNivel[l]; i++) {
				if (datosClusterCPU[l][i].iniy != -1) {
					nvx = datosClusterCPU[l][i].numVolx;
					nvy = datosClusterCPU[l][i].numVoly;
					j = submallaNivelSuperior[l][i];
					pos_sup = posSubmallaNivelSuperior[l][i];
					nvxNivelSup = submallasNivel[l-1][j].z;
					nvyNivelSup = submallasNivel[l-1][j].w;
					// Inicializamos el fondo de los volúmenes fantasma de las submallas del nivel 1
					obtenerFondoVolumenesFantasmaNivel1GPU<<<blockGridFanNivel[l][i], threadBlockEst, 0, streams[i&nstreams]>>>(
						d_datosVolumenesNivel_1[l-1]+pos_sup, d_datosVolumenesNivel_1[l]+pos, nvxNivelSup, nvyNivelSup, submallasNivel[l][i].x,
						submallasNivel[l][i].y, nvx, nvy, d_posCopiaNivel[l]+pos, d_datosVolumenesNivel_1[l], ratioRefNivel[l],
						datosClusterCPU[l-1][j].inix, datosClusterCPU[l-1][j].iniy, datosClusterCPU[l-1][j].numVolx,
						datosClusterCPU[l-1][j].numVoly, datosClusterCPU[l][i].inix, datosClusterCPU[l][i].iniy,
						ultimaHebraXSubmalla[l-1][j], ultimaHebraYSubmalla[l-1][j], ultimaHebraXSubmalla[l][i],
						ultimaHebraYSubmalla[l][i], l-1);
#if (NESTED_ALGORITHM == 1)
					// Obtenemos los valores medios iniciales para cada celda gruesa
					obtenerMediaSubmallaNivel1GPU<<<blockGridEstNivel[l][i], threadBlockEst, 0, streams[i&nstreams]>>>(d_mediaEtaNivel[l]+k,
						d_mediaNivel_2[l]+k, d_datosVolumenesNivel_1[l]+pos, d_datosVolumenesNivel_2[l]+pos, nvx, nvy,
						ratioRefNivel[l], factorCorreccionNivel[l]);
#endif
					// Inicializamos las celdas fantasma de la submalla
					obtenerSiguientesDatosVolumenesFantasmaSecoMojadoNivel1GPU<<<blockGridFanNivel[l][i], threadBlockEst, 0, streams[i&nstreams]>>>(
						d_datosVolumenesNivel_1[l-1]+pos_sup, d_datosVolumenesNivel_2[l-1]+pos_sup, d_datosVolumenesNivel_1[l-1]+pos_sup,
						d_datosVolumenesNivel_2[l-1]+pos_sup, d_datosVolumenesNivel_1[l]+pos, d_datosVolumenesNivel_2[l]+pos,
						nvxNivelSup, nvyNivelSup, submallasNivel[l][i].x, submallasNivel[l][i].y, nvx, nvy, d_posCopiaNivel[l]+pos,
						d_datosVolumenesNivel_1[l], d_datosVolumenesNivel_2[l], 1.0, ratioRefNivel[l], borde_sup, borde_inf,
						borde_izq, borde_der, datosClusterCPU[l-1][j].inix, datosClusterCPU[l-1][j].iniy, datosClusterCPU[l-1][j].numVolx,
						datosClusterCPU[l-1][j].numVoly, datosClusterCPU[l][i].inix, datosClusterCPU[l][i].iniy, ultimaHebraXSubmalla[l-1][j],
						ultimaHebraYSubmalla[l-1][j], ultimaHebraXSubmalla[l][i], ultimaHebraYSubmalla[l][i], l-1);
					pos += (nvx + 4)*(nvy + 4);
					k += (nvx*nvy)/(ratioRefNivel[l]*ratioRefNivel[l]);
				}
			}
		}
		if (numNiveles > 1) {
			// Copiamos los datos en datosVolumenesNivelSig para que el fondo esté inicializado
			// al interpolar los espesores de las celdas fantasma en siguientePasoNivel
			for (l=0; l<numNiveles-1; l++) {
				cudaMemcpy(d_datosVolumenesNivelSig_1[l], d_datosVolumenesNivel_1[l], tam_datosVolDouble2Nivel[l], cudaMemcpyDeviceToDevice);
				cudaMemcpy(d_datosVolumenesNivelSig_2[l], d_datosVolumenesNivel_2[l], tam_datosVolDouble2Nivel[l], cudaMemcpyDeviceToDevice);
			}
		}
		cudaDeviceSynchronize();
//		MPI_Barrier(comm_cartesiano);

		// INICIO NETCDF
		if ((continuar_simulacion == 1) || hayQueCrearAlgunFicheroNetCDF) {
			vec1 = (float *) malloc(tam_datosDeltaTDouble);
			vec2 = (float *) malloc(tam_datosDeltaTDouble);
			vec3 = (float *) malloc(tam_datosDeltaTDouble);
			vec_short = (short int *) malloc(tam_datosDeltaTDouble/4);
			if (vec_short == NULL) {
				if (vec1 != NULL) free(vec1);
				if (vec2 != NULL) free(vec2);
				if (vec3 != NULL) free(vec3);
#if (INGV == 1)
				if (kajiura_flag == 1) {
					for (i=0; i<numFaults; i++) {
						free(F2Sx[i]);
						free(F2Sy[i]);
					}
				}
				liberarMemoria(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2, d_friccionesNivel, d_datosNivel,
					d_datosVolumenesNivelSig_1, d_datosVolumenesNivelSig_2, numSubmallasNivel, d_posCopiaNivel, d_activacionMallasAnidadas,
					d_deltaTVolumenesNivel, d_acumuladorNivel_1, d_acumuladorNivel_2, d_refinarNivel, d_correccionEtaNivel, d_correccionNivel_2,
					d_mediaEtaNivel, d_mediaNivel_2, leer_fichero_puntos, d_posicionesVolumenesGuardado, d_datosVolumenesGuardado_1,
					d_datosVolumenesGuardado_2, d_datosVolumenesNivelGPU_1, d_datosVolumenesNivelGPU_2, guardarEtaMax, guardarModuloVelocidadMax,
					guardarModuloCaudalMax, guardarFlujoMomentoMax, guardarTiemposLlegada, d_eta1InicialNivel, reservarEta1Inicial,
					d_eta1MaximaNivel, d_moduloVelocidadMaximaNivel, d_moduloCaudalMaximoNivel, d_flujoMomentoMaximoNivel,
					d_tiemposLlegadaNivel, okada_flag, kajiura_flag, numFaults, d_deformacionNivel0, d_deformacionAcumuladaNivel,
					d_vc, d_vz, d_SLIPVEC, d_datosKajiura, d_F2Sx, d_F2Sy);
#else
				liberarMemoria(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2, d_friccionesNivel, d_datosNivel,
					d_datosVolumenesNivelSig_1, d_datosVolumenesNivelSig_2, numSubmallasNivel, d_posCopiaNivel, d_activacionMallasAnidadas,
					d_deltaTVolumenesNivel, d_acumuladorNivel_1, d_acumuladorNivel_2, d_refinarNivel, d_correccionEtaNivel, d_correccionNivel_2,
					d_mediaEtaNivel, d_mediaNivel_2, leer_fichero_puntos, d_posicionesVolumenesGuardado, d_datosVolumenesGuardado_1,
					d_datosVolumenesGuardado_2, d_datosVolumenesNivelGPU_1, d_datosVolumenesNivelGPU_2, guardarEtaMax, guardarModuloVelocidadMax,
					guardarModuloCaudalMax, guardarFlujoMomentoMax, guardarTiemposLlegada, d_eta1InicialNivel, reservarEta1Inicial,
					d_eta1MaximaNivel, d_moduloVelocidadMaximaNivel, d_moduloCaudalMaximoNivel, d_flujoMomentoMaximoNivel,
					d_tiemposLlegadaNivel, okada_flag, numFaults, d_deformacionNivel0, d_deformacionAcumuladaNivel);
#endif
				return 2;
			}
			// Creamos o abrimos los ficheros NetCDF
			if (continuar_simulacion == 1) {
				// Continuación de una simulación anterior
				// Cargamos eta1 máxima, la velocidad máxima, el caudal máximo, el flujo de momento máximo y los tiempos de llegada
				// del fichero NetCDF resultado, si es necesario
				if (guardarEtaMax || guardarModuloVelocidadMax || guardarModuloCaudalMax || guardarFlujoMomentoMax || guardarTiemposLlegada) {
					cargarDatosMetricasGPU(numNiveles, datosClusterCPU, okada_flag, datosGRD, vec1, vec2, d_eta1MaximaNivel,
						d_moduloVelocidadMaximaNivel, d_moduloCaudalMaximoNivel, d_flujoMomentoMaximoNivel, d_eta1InicialNivel,
						d_tiemposLlegadaNivel, reservarEta1Inicial, Hmin, H, Q, T, submallasNivel, numSubmallasNivel, guardarEtaMax,
						guardarModuloVelocidadMax, guardarModuloCaudalMax, guardarFlujoMomentoMax, guardarTiemposLlegada, prefijo,
						guardarVariables, tam_datosVolDoubleNivel, blockGridEstNivel, comunicadores, threadBlockEst, streams, nstreams);
				}

				// Abrimos los ficheros NetCDF
				for (l=0; l<numNiveles; l++) {
					for (i=0; i<numSubmallasNivel[l]; i++) {
						if (datosClusterCPU[l][i].iniy != -1) {
							if (crearFicheroNetCDF[l][i]) {
								readNC(l, i, guardarVariables, (char *) prefijo[l][i].c_str(), submallasNivel[l][i].z, submallasNivel[l][i].w,
									&(nx_nc[l][i]), &(ny_nc[l][i]), npics, okada_flag, tiempo_tot*T, comunicadores[l][i]);
							}
						}
					}
				}
			}
			else {
				// Nueva simulación. Creamos los ficheros NetCDF
				for (l=0; l<numNiveles; l++) {
					pos = 0;
					for (i=0; i<numSubmallasNivel[l]; i++) {
						if (datosClusterCPU[l][i].iniy != -1) {
							nvx = datosClusterCPU[l][i].numVolx;
							nvy = datosClusterCPU[l][i].numVoly;
							if (crearFicheroNetCDF[l][i]) {
								iter = initNC(numNiveles, l, i, guardarVariables, nombre_bati, (char *) prefijo[l][i].c_str(), nvx, nvy,
											datosClusterCPU[l][i].inix, datosClusterCPU[l][i].iniy, submallasNivel[l][i].z, submallasNivel[l][i].w,
											&(nx_nc[l][i]), &(ny_nc[l][i]), npics, datosNivel[l][i].longitud, datosNivel[l][i].latitud, tiempo_tot*T,
											CFL, epsilon_h*H, tipo_friccion, fich_friccion, mf0, vmax*Q/H, hpos*H, cvisNivel, borde_sup, borde_inf,
											borde_izq, borde_der, okada_flag, fich_okada, numFaults, defTime, LON_C, LAT_C, DEPTH_C, FAULT_L,
											FAULT_W, STRIKE, DIP, RAKE, SLIP, LONCTRI, LATCTRI, fich_def, kajiura_flag, depth_kajiura*H, lonGauss,
											latGauss, heightGauss, sigmaGauss, batiOriginal[l]+pos, scale_def, offset_def, scale_etamax,
											offset_etamax, scale_fluxmax, offset_fluxmax, version, comunicadores[l][i]);
								if (iter == 1) {
									free(vec1);
									free(vec2);
									free(vec3);
									free(vec_short);
#if (INGV == 1)
									if (kajiura_flag == 1) {
										for (j=0; j<numFaults; j++) {
											free(F2Sx[j]);
											free(F2Sy[j]);
										}
									}
									liberarMemoria(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2, d_friccionesNivel, d_datosNivel,
										d_datosVolumenesNivelSig_1, d_datosVolumenesNivelSig_2, numSubmallasNivel, d_posCopiaNivel, d_activacionMallasAnidadas,
										d_deltaTVolumenesNivel, d_acumuladorNivel_1, d_acumuladorNivel_2, d_refinarNivel, d_correccionEtaNivel, d_correccionNivel_2,
										d_mediaEtaNivel, d_mediaNivel_2, leer_fichero_puntos, d_posicionesVolumenesGuardado, d_datosVolumenesGuardado_1,
										d_datosVolumenesGuardado_2, d_datosVolumenesNivelGPU_1, d_datosVolumenesNivelGPU_2, guardarEtaMax, guardarModuloVelocidadMax,
										guardarModuloCaudalMax, guardarFlujoMomentoMax, guardarTiemposLlegada, d_eta1InicialNivel, reservarEta1Inicial,
										d_eta1MaximaNivel, d_moduloVelocidadMaximaNivel, d_moduloCaudalMaximoNivel, d_flujoMomentoMaximoNivel,
										d_tiemposLlegadaNivel, okada_flag, kajiura_flag, numFaults, d_deformacionNivel0, d_deformacionAcumuladaNivel,
										d_vc, d_vz, d_SLIPVEC, d_datosKajiura, d_F2Sx, d_F2Sy);
#else
									liberarMemoria(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2, d_friccionesNivel, d_datosNivel,
										d_datosVolumenesNivelSig_1, d_datosVolumenesNivelSig_2, numSubmallasNivel, d_posCopiaNivel, d_activacionMallasAnidadas,
										d_deltaTVolumenesNivel, d_acumuladorNivel_1, d_acumuladorNivel_2, d_refinarNivel, d_correccionEtaNivel,
										d_correccionNivel_2, d_mediaEtaNivel, d_mediaNivel_2, leer_fichero_puntos, d_posicionesVolumenesGuardado,
										d_datosVolumenesGuardado_1, d_datosVolumenesGuardado_2, d_datosVolumenesNivelGPU_1, d_datosVolumenesNivelGPU_2,
										guardarEtaMax, guardarModuloVelocidadMax, guardarModuloCaudalMax, guardarFlujoMomentoMax, guardarTiemposLlegada,
										d_eta1InicialNivel, reservarEta1Inicial, d_eta1MaximaNivel, d_moduloVelocidadMaximaNivel, d_moduloCaudalMaximoNivel,
										d_flujoMomentoMaximoNivel, d_tiemposLlegadaNivel, okada_flag, numFaults, d_deformacionNivel0, d_deformacionAcumuladaNivel);
#endif
									return 2;
								}
							}
							pos += (nvx + 4)*(nvy + 4);
						}
					}
				}
			}
			// Reasignamos nx_nc y ny_nc para que sean locales al cluster, y asignamos inix, iniy, inix_nc e iniy_nc
			if (hayQueCrearAlgunFicheroNetCDF) {
				for (l=0; l<numNiveles; l++) {
					for (i=0; i<numSubmallasNivel[l]; i++) {
						if ((datosClusterCPU[l][i].iniy != -1) && (crearFicheroNetCDF[l][i])) {
							// Dimensión X
							nvx = datosClusterCPU[l][i].numVolx;
							for (inix[l][i]=datosClusterCPU[l][i].inix; (inix[l][i])%npics != 0; (inix[l][i])++);
							inix[l][i] = inix[l][i] - datosClusterCPU[l][i].inix;
							if (datosClusterCPU[l][i].inix == 0)
								inix_nc[l][i] = 0;
							else
								inix_nc[l][i] = (datosClusterCPU[l][i].inix-1)/npics + 1;
							nx_nc[l][i] = (datosClusterCPU[l][i].numVolx-1-inix[l][i])/npics + 1;
							// Dimensión Y
							nvy = datosClusterCPU[l][i].numVoly;
							for (iniy[l][i]=datosClusterCPU[l][i].iniy; (iniy[l][i])%npics != 0; (iniy[l][i])++);
							iniy[l][i] = iniy[l][i] - datosClusterCPU[l][i].iniy;
							if (datosClusterCPU[l][i].iniy == 0)
								iniy_nc[l][i] = 0;
							else
								iniy_nc[l][i] = (datosClusterCPU[l][i].iniy-1)/npics + 1;
							ny_nc[l][i] = (datosClusterCPU[l][i].numVoly-1-iniy[l][i])/npics + 1;
						}
					}
				}
			}
		}
		if (leer_fichero_puntos == 1) {
			etaPuntosGuardado = (float *) malloc(numPuntosGuardarTotal*sizeof(float));
			etaPuntosGuardadoGlobal = (float *) malloc(numPuntosGuardarTotal*sizeof(float));
			uPuntosGuardado = (float *) malloc(numPuntosGuardarTotal*sizeof(float));
			uPuntosGuardadoGlobal = (float *) malloc(numPuntosGuardarTotal*sizeof(float));
			vPuntosGuardado = (float *) malloc(numPuntosGuardarTotal*sizeof(float));
			vPuntosGuardadoGlobal = (float *) malloc(numPuntosGuardarTotal*sizeof(float));
			etaMinPuntosGuardadoGlobal = (float *) malloc(numPuntosGuardarTotal*sizeof(float));
			etaMaxPuntosGuardadoGlobal = (float *) malloc(numPuntosGuardarTotal*sizeof(float));
			if (etaMaxPuntosGuardadoGlobal == NULL) {
				if (etaPuntosGuardado != NULL)			free(etaPuntosGuardado);
				if (etaPuntosGuardadoGlobal != NULL)	free(etaPuntosGuardadoGlobal);
				if (uPuntosGuardado != NULL)			free(uPuntosGuardado);
				if (uPuntosGuardadoGlobal != NULL)		free(uPuntosGuardadoGlobal);
				if (vPuntosGuardado != NULL)			free(vPuntosGuardado);
				if (vPuntosGuardadoGlobal != NULL)		free(vPuntosGuardadoGlobal);
				if (etaMinPuntosGuardadoGlobal != NULL) free(etaMinPuntosGuardadoGlobal);
				if ((continuar_simulacion == 1) || hayQueCrearAlgunFicheroNetCDF) {
					free(vec1);
					free(vec2);
					free(vec3);
					free(vec_short);
				}
#if (INGV == 1)
				if (kajiura_flag == 1) {
					for (i=0; i<numFaults; i++) {
						free(F2Sx[i]);
						free(F2Sy[i]);
					}
				}
				liberarMemoria(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2, d_friccionesNivel, d_datosNivel,
					d_datosVolumenesNivelSig_1, d_datosVolumenesNivelSig_2, numSubmallasNivel, d_posCopiaNivel, d_activacionMallasAnidadas,
					d_deltaTVolumenesNivel, d_acumuladorNivel_1, d_acumuladorNivel_2, d_refinarNivel, d_correccionEtaNivel, d_correccionNivel_2,
					d_mediaEtaNivel, d_mediaNivel_2, leer_fichero_puntos, d_posicionesVolumenesGuardado, d_datosVolumenesGuardado_1,
					d_datosVolumenesGuardado_2, d_datosVolumenesNivelGPU_1, d_datosVolumenesNivelGPU_2, guardarEtaMax, guardarModuloVelocidadMax,
					guardarModuloCaudalMax, guardarFlujoMomentoMax, guardarTiemposLlegada, d_eta1InicialNivel, reservarEta1Inicial,
					d_eta1MaximaNivel, d_moduloVelocidadMaximaNivel, d_moduloCaudalMaximoNivel, d_flujoMomentoMaximoNivel,
					d_tiemposLlegadaNivel, okada_flag, kajiura_flag, numFaults, d_deformacionNivel0, d_deformacionAcumuladaNivel,
					d_vc, d_vz, d_SLIPVEC, d_datosKajiura, d_F2Sx, d_F2Sy);
#else
				liberarMemoria(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2, d_friccionesNivel, d_datosNivel,
					d_datosVolumenesNivelSig_1, d_datosVolumenesNivelSig_2, numSubmallasNivel, d_posCopiaNivel, d_activacionMallasAnidadas,
					d_deltaTVolumenesNivel, d_acumuladorNivel_1, d_acumuladorNivel_2, d_refinarNivel, d_correccionEtaNivel, d_correccionNivel_2,
					d_mediaEtaNivel, d_mediaNivel_2, leer_fichero_puntos, d_posicionesVolumenesGuardado, d_datosVolumenesGuardado_1,
					d_datosVolumenesGuardado_2, d_datosVolumenesNivelGPU_1, d_datosVolumenesNivelGPU_2, guardarEtaMax, guardarModuloVelocidadMax,
					guardarModuloCaudalMax, guardarFlujoMomentoMax, guardarTiemposLlegada, d_eta1InicialNivel, reservarEta1Inicial,
					d_eta1MaximaNivel, d_moduloVelocidadMaximaNivel, d_moduloCaudalMaximoNivel, d_flujoMomentoMaximoNivel,
					d_tiemposLlegadaNivel, okada_flag, numFaults, d_deformacionNivel0, d_deformacionAcumuladaNivel);
#endif
				return 2;
			}

			if (continuar_simulacion == 1) {
				// Continuación de una simulación anterior.
				// Renombramos el fichero de series de tiempos de la simulación anterior, creamos el nuevo fichero de series de tiempos,
				// traspasamos los datos del fichero antiguo al nuevo, y borramos el fichero antiguo.
				if (id_hebra == 0) {
					rename( ((prefijo[0][0])+"_ts.nc").c_str(), ((prefijo[0][0])+"_ts_old.nc").c_str() );
					initTimeSeriesNC(numNiveles, nombre_bati, (char *) prefijo[0][0].c_str(), numPuntosGuardarTotal, lonPuntos, latPuntos,
						tiempo_tot*T, CFL, epsilon_h*H, tipo_friccion, fich_friccion, mf0, vmax*Q/H, hpos*H, cvisNivel, borde_sup, borde_inf,
						borde_izq, borde_der, okada_flag, fich_okada, numFaults, defTime, LON_C, LAT_C, DEPTH_C, FAULT_L, FAULT_W, STRIKE, DIP,
						RAKE, SLIP, LONCTRI, LATCTRI, fich_def, kajiura_flag, depth_kajiura*H, lonGauss, latGauss, heightGauss, sigmaGauss, version);
				}
//				MPI_Barrier(comm_cartesiano);
				abrirTimeSeriesOldNC(((prefijo[0][0])+"_ts_old.nc").c_str());
				num_ts = obtenerNumEstadosTimeSeriesOldNC();
				leerAmplitudesTimeSeriesOldNC(etaMinPuntosGuardadoGlobal, etaMaxPuntosGuardadoGlobal);
				if (id_hebra == 0) {
					traspasarDatosTimeSeriesNC(numPuntosGuardarAnt, numPuntosGuardarTotal, num_ts, etaPuntosGuardado, uPuntosGuardado, vPuntosGuardado);
				}
				cerrarTimeSeriesOldNC();
//				MPI_Barrier(comm_cartesiano);
				if (id_hebra == 0) {
					remove( ((prefijo[0][0])+"_ts_old.nc").c_str() );
				}
			}
			else {
				// Nueva simulación
				// Creamos el fichero de series de tiempos
				if (id_hebra == 0) {
					initTimeSeriesNC(numNiveles, nombre_bati, (char *) prefijo[0][0].c_str(), numPuntosGuardarTotal, lonPuntos, latPuntos,
						tiempo_tot*T, CFL, epsilon_h*H, tipo_friccion, fich_friccion, mf0, vmax*Q/H, hpos*H, cvisNivel, borde_sup, borde_inf,
						borde_izq, borde_der, okada_flag, fich_okada, numFaults, defTime, LON_C, LAT_C, DEPTH_C, FAULT_L, FAULT_W, STRIKE, DIP,
						RAKE, SLIP, LONCTRI, LATCTRI, fich_def, kajiura_flag, depth_kajiura*H, lonGauss, latGauss, heightGauss, sigmaGauss, version);
				}
			}

			for (i=0; i<numPuntosGuardarTotal; i++) {
				if (posicionesVolumenesGuardado[i].x == -1) {
					etaPuntosGuardado[i] = FLT_MAX;
					uPuntosGuardado[i] = FLT_MAX;
					vPuntosGuardado[i] = FLT_MAX;
				}
				if (i >= numPuntosGuardarAnt) {
					etaMinPuntosGuardadoGlobal[i] = 1e30f;
					etaMaxPuntosGuardadoGlobal[i] = -1e30f;
				}
			}
		}
		// FIN NETCDF

#if (FILE_WRITING_MODE == 2)
		// Lanzamos la hebra de guardado de datos en NetCDF
		if (hayQueCrearAlgunFicheroNetCDF) {
			terminarHebraNetCDF = false;
			datosPreparados = false;
			escrituraTerminada = true;
			hebraNetCDF = std::thread(funcionHebraNetCDF, datosClusterCPU, numNiveles, datosVolumenesNivel_1, datosVolumenesNivel_2,
							submallasNivel, numSubmallasNivel, crearFicheroNetCDF, guardarVariables, guardarEstadoActualNetCDF, vec1,
							vec2, vec3, numEstadoNetCDF, nx_nc, ny_nc, inix, iniy, inix_nc, iniy_nc, npics, Hmin, epsilon_h, H, Q, T);
		}
#endif

//		MPI_Barrier(comm_cartesiano);
		// Inicializamos los acumuladores del nivel 0
		cudaMemset(d_acumuladorNivel_1, 0, tam_datosVolDouble2Nivel[0]);
		cudaMemset(d_acumuladorNivel_2, 0, tam_datosVolDouble2Nivel[0]);
		// Copiamos los volúmenes de comunicación del nivel 0 a memoria CPU de forma asíncrona
		copiarVolumenesComAsincACPU(&(datosClusterCPU[0][0]), &(datosClusterGPU[0][0]), streamMemcpy, id_hebraX, id_hebraY,
			ultimaHebraXSubmalla[0][0], ultimaHebraYSubmalla[0][0]);

		// CÁLCULO DEL DELTA_T INICIAL
		deltaTNivel[0][0] = obtenerDeltaTInicialNivel0(d_datosVolumenesNivel_1[0], d_datosVolumenesNivel_2[0], &(d_datosNivel[0][0]),
								d_deltaTVolumenesNivel, d_acumuladorNivel_1, datosClusterCPU[0][0].numVolx, datosClusterCPU[0][0].numVoly,
								numVolxTotalNivel0, borde_izq, borde_der, borde_sup, borde_inf, CFL, epsilon_h, blockGridVer1Nivel[0][0],
								blockGridVer2Nivel[0][0], blockGridHor1Nivel[0][0], blockGridHor2Nivel[0][0], threadBlockAri,
								blockGridEstNivel[0][0], threadBlockEst, id_hebraX, id_hebraY, ultimaHebraXSubmalla[0][0],
								ultimaHebraYSubmalla[0][0], comm_cartesiano);
		for (l=1; l<numNiveles; l++) {
			obtenerDeltaTInicialNivel(l, datosClusterCPU[l], d_datosVolumenesNivel_1[l], d_datosVolumenesNivel_2[l], d_datosNivel[l],
				deltaTNivelSinTruncar[l], d_deltaTVolumenesNivel, d_acumuladorNivel_1, CFL, epsilon_h, submallasNivel[l],
				numSubmallasNivel[l], tam_datosVolDouble2Nivel[l], blockGridVer1Nivel[l], blockGridVer2Nivel[l], blockGridHor1Nivel[l],
				blockGridHor2Nivel[l], threadBlockAri, blockGridEstNivel[l], threadBlockEst, streams, nstreams, T);
		}
//		fprintf(stdout, "Process %d, initial deltaT = %e sec\n", id_hebra_orig, deltaTNivel[0][0]*T);
		*dT_inicial = deltaTNivel[0][0]*T;
		*tiempoActivMallas = 0.0;

		// Reinicializamos el acumulador del nivel 0
		cudaMemset(d_acumuladorNivel_1, 0, tam_datosVolDouble2Nivel[0]);

//		MPI_Barrier(comm_cartesiano);
		iter = 1;
		tiempo_ini = MPI_Wtime();
		while (tiempoActSubmalla[0][0] < tiempo_tot) {
			// Comprobamos si hay que aplicar alguna deformación en el tiempo actual
			encontrado = true;
			okada_aplicado = false;
			inicializarFlagsWarningsDef<<<blockGridWarning, threadBlockWarning>>>();
			while ((fallaOkada < numFaults) && encontrado) {
				if (tiempoActSubmalla[0][0]*T >= defTime[fallaOkada]) {
/*					if (id_hebra == 0)
						fprintf(stdout, "Applying Okada with fault %d\n", fallaOkada+1);*/
#if (INGV == 1)
					aplicarOkada(numNiveles, okada_flag, fallaOkada, kajiura_flag, depth_kajiura, datosClusterCPU, datosNivel,
						submallasNivel, numSubmallasNivel, submallasDeformacion[fallaOkada], d_datosVolumenesNivel_1, d_eta1InicialNivel,
						true, d_deformacionNivel0, d_deformacionAcumuladaNivel, d_datosKajiura, d_F2Sx[fallaOkada], d_F2Sy[fallaOkada],
						submallaNivelSuperior, ratioRefNivel, LON_C[fallaOkada], LAT_C[fallaOkada], DEPTH_C[fallaOkada], FAULT_L[fallaOkada],
						FAULT_W[fallaOkada], STRIKE[fallaOkada], DIP[fallaOkada], RAKE[fallaOkada], SLIP[fallaOkada], d_vc[fallaOkada],
						d_vz[fallaOkada], LONCTRI[fallaOkada], LATCTRI[fallaOkada], d_SLIPVEC[fallaOkada], blockGridOkada[fallaOkada],
						blockGridEstNivel, threadBlockEst, H, streams, nstreams);
#else
					aplicarOkada(numNiveles, okada_flag, fallaOkada, datosClusterCPU, datosNivel, submallasNivel, numSubmallasNivel,
						submallasDeformacion[fallaOkada], d_datosVolumenesNivel_1, d_eta1InicialNivel, true, d_deformacionNivel0,
						d_deformacionAcumuladaNivel, submallaNivelSuperior, ratioRefNivel, LON_C[fallaOkada], LAT_C[fallaOkada],
						DEPTH_C[fallaOkada], FAULT_L[fallaOkada], FAULT_W[fallaOkada], STRIKE[fallaOkada], DIP[fallaOkada], RAKE[fallaOkada],
						SLIP[fallaOkada], blockGridOkada[fallaOkada], blockGridEstNivel, threadBlockEst, H, streams, nstreams);
#endif
					okada_aplicado = true;
					fallaOkada++;
				}
				else encontrado = false;
			}
			if (okada_aplicado) {
				obtenerMediasEtaYFondoVolumenesFantasma(numNiveles, datosClusterCPU, submallasNivel, numSubmallasNivel, d_datosVolumenesNivel_1,
					submallaNivelSuperior, posSubmallaNivelSuperior, d_posCopiaNivel, d_mediaEtaNivel, ratioRefNivel, factorCorreccionNivel,
					blockGridEstNivel, blockGridFanNivel, threadBlockEst, ultimaHebraXSubmalla, ultimaHebraYSubmalla, streams, nstreams);
				// Comprobación de warnings de los valores de la deformación
				cudaMemcpyFromSymbol(&avisoNaNEnDef, d_avisoNaNEnDef, sizeof(int2), 0, cudaMemcpyDeviceToHost);
				cudaMemcpyFromSymbol(&avisoValorGrandeEnDef, d_avisoValorGrandeEnDef, sizeof(int2), 0, cudaMemcpyDeviceToHost);
//				MPI_Bcast(&avisoNaNEnDef, 1, tipo_int2, 0, comm_cartesiano);
//				MPI_Bcast(&avisoValorGrandeEnDef, 1, tipo_int2, 0, comm_cartesiano);
				if (avisoNaNEnDef.x)
					fprintf(stdout, "Warning in process %d: NaN set to zero in fault %d\n", id_hebra, avisoNaNEnDef.y+1);
				if (avisoValorGrandeEnDef.x)
					fprintf(stdout, "Warning in process %d: Value out of [-500,500] meters interval in fault %d\n", id_hebra, avisoValorGrandeEnDef.y+1);
			}

			// Guardamos el estado actual, si procede
			// INICIO NETCDF
			hayQueGuardarEstadoAct = hayQueGuardarEstadoActualEnAlgunNivel(numNiveles, tiempoActSubmalla[0][0], sigTiempoGuardarNetCDF,
										tiempoGuardarNetCDF, hayQueCrearAlgunFicheroNetCDF);
			if (hayQueGuardarEstadoAct) {
#if (FILE_WRITING_MODE == 1)
				// Escritura síncrona de ficheros NetCDF
				tiempoAGuardar = tiempoActSubmalla[0][0];
				asignarGuardarEstadoActualNetCDF(numNiveles, tiempoAGuardar, sigTiempoGuardarNetCDF, tiempoGuardarNetCDF, guardarEstadoActualNetCDF);
				for (l=0; l<numNiveles; l++) {
					if (guardarEstadoActualNetCDF[l]) {
						cudaMemcpy(datosVolumenesNivel_1[l], d_datosVolumenesNivel_1[l], tam_datosVolDouble2Nivel[l], cudaMemcpyDeviceToHost);
						cudaMemcpy(datosVolumenesNivel_2[l], d_datosVolumenesNivel_2[l], tam_datosVolDouble2Nivel[l], cudaMemcpyDeviceToHost);
					}
				}
				funcionHebraNetCDF(datosClusterCPU, numNiveles, datosVolumenesNivel_1, datosVolumenesNivel_2, submallasNivel,
					numSubmallasNivel, crearFicheroNetCDF, guardarVariables, guardarEstadoActualNetCDF, vec1, vec2, vec3,
					numEstadoNetCDF, nx_nc, ny_nc, inix, iniy, inix_nc, iniy_nc, npics, Hmin, epsilon_h, H, Q, T);
#else
				// Escritura asíncrona de ficheros NetCDF
				std::unique_lock<std::mutex> lock(mtx);
				cv_escrituraTerminada.wait(lock, [](){ return escrituraTerminada; });
				asignarGuardarEstadoActualNetCDF(numNiveles, tiempoActSubmalla[0][0], sigTiempoGuardarNetCDF, tiempoGuardarNetCDF, guardarEstadoActualNetCDF);
				for (l=0; l<numNiveles; l++) {
					if (guardarEstadoActualNetCDF[l]) {
						cudaMemcpy(datosVolumenesNivel_1[l], d_datosVolumenesNivel_1[l], tam_datosVolDouble2Nivel[l], cudaMemcpyDeviceToHost);
						cudaMemcpy(datosVolumenesNivel_2[l], d_datosVolumenesNivel_2[l], tam_datosVolDouble2Nivel[l], cudaMemcpyDeviceToHost);
					}
				}
				tiempoAGuardar = tiempoActSubmalla[0][0];
				escrituraTerminada = false;
				datosPreparados = true;
				lock.unlock();
				cv_datosPreparados.notify_one();
#endif
			}
			if ((tiempoGuardarSeries >= 0.0) && (tiempoActSubmalla[0][0] >= sigTiempoGuardarSeries)) {
				sigTiempoGuardarSeries += tiempoGuardarSeries;
				escribirVolumenesGuardadoGPU<<<blockGridPuntos, threadBlockPuntos>>>(d_datosVolumenesNivelGPU_1, d_datosVolumenesNivelGPU_2,
					d_datosVolumenesGuardado_1, d_datosVolumenesGuardado_2, d_posicionesVolumenesGuardado, numPuntosGuardarTotal, epsilon_h);
				cudaMemcpy(datosGRD_double2, d_datosVolumenesGuardado_1, tam_datosVolGuardadoDouble2, cudaMemcpyDeviceToHost);
				cudaMemcpy(datosGRD_double2+numPuntosGuardarTotal, d_datosVolumenesGuardado_2, tam_datosVolGuardadoDouble2, cudaMemcpyDeviceToHost);
				guardarSerieTiemposNivel0(datosGRD_double2, datosGRD_double2+numPuntosGuardarTotal, numPuntosGuardarTotal, posicionesVolumenesGuardado,
					etaPuntosGuardado, etaPuntosGuardadoGlobal, uPuntosGuardado, uPuntosGuardadoGlobal, vPuntosGuardado, vPuntosGuardadoGlobal,
					etaMinPuntosGuardadoGlobal, etaMaxPuntosGuardadoGlobal, Hmin, num_ts, tiempoActSubmalla[0][0], H, Q, T, id_hebra, comm_cartesiano);
				num_ts++;
//				MPI_Barrier(comm_cartesiano);
			}
			// FIN NETCDF
			if (guardarEtaMax) {
				actualizarEta1Maxima(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_eta1MaximaNivel, submallasNivel,
					numSubmallasNivel, epsilon_h, blockGridEstNivel, threadBlockEst, streams, nstreams);
			}
			if (guardarModuloVelocidadMax) {
				actualizarModuloVelocidadMaxima(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2,
					d_moduloVelocidadMaximaNivel, submallasNivel, numSubmallasNivel, epsilon_h, blockGridEstNivel,
					threadBlockEst, streams, nstreams);
			}
			if (guardarModuloCaudalMax) {
				actualizarModuloCaudalMaximo(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2,
					d_moduloCaudalMaximoNivel, submallasNivel, numSubmallasNivel, blockGridEstNivel, threadBlockEst, streams, nstreams);
			}
			if (guardarFlujoMomentoMax) {
				actualizarFlujoMomentoMaximo(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2,
					d_flujoMomentoMaximoNivel, submallasNivel, numSubmallasNivel, epsilon_h, blockGridEstNivel,
					threadBlockEst, streams, nstreams);
			}
			if (guardarTiemposLlegada) {
				actualizarTiemposLlegada(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_tiemposLlegadaNivel,
					d_eta1InicialNivel, submallasNivel, numSubmallasNivel, tiempoActSubmalla[0][0],
					epsilon_h, blockGridEstNivel, threadBlockEst, streams, nstreams);
			}

			if (numNiveles == 1) {
				deltaTNivel[0][0] = siguientePasoNivel0(numNiveles, datosClusterCPU, datosClusterGPU, d_datosVolumenesNivel_1[0],
									d_datosVolumenesNivel_2[0], &(d_datosNivel[0][0]), d_datosVolumenesNivel_1[0], d_datosVolumenesNivel_2[0],
									d_refinarNivel[0], datosClusterCPU[0][0].numVolx, datosClusterCPU[0][0].numVoly, numVolxTotalNivel0, numVolyTotalNivel0,
									Hmin, d_deltaTVolumenesNivel, d_correccionEtaNivel[0], d_correccionNivel_2[0], d_acumuladorNivel_1, d_acumuladorNivel_2,
									borde_sup, borde_inf, borde_izq, borde_der, tam_spongeSup, tam_spongeInf, tam_spongeIzq, tam_spongeDer, sea_level,
									&(tiempoActSubmalla[0][0]), CFL, deltaTNivel[0][0], d_friccionesNivel[0], vmax, epsilon_h, hpos, cvisNivel[0],
									numSubmallasNivel[1], iniGlobalSubmallasNivel[0][0], blockGridVer1Nivel[0][0], blockGridVer2Nivel[0][0],
									blockGridHor1Nivel[0][0], blockGridHor2Nivel[0][0], threadBlockAri, blockGridVerComNivel[0][0], blockGridHorComNivel[0][0],
									threadBlockAriVerCom, threadBlockAriHorCom, blockGridEstNivel[0][0], threadBlockEst, streamMemcpy, tipo_filas[0][0],
									tipo_columnas[0][0], tam_datosVolDouble2Nivel[0], id_hebraX, id_hebraY, ultimaHebraXSubmalla, ultimaHebraYSubmalla,
									comm_cartesiano, hebra_izq, hebra_der, hebra_sup, hebra_inf);
			}
			else {
				// Inicializamos los vectores de corrección de flujos
				cudaMemset(d_correccionEtaNivel[0], 0, tam_datosVolDoubleNivel[0]);
				cudaMemset(d_correccionNivel_2[0], 0, tam_datosVolDouble2Nivel[0]);

				tiempoAntSubmalla[0][0] = tiempoActSubmalla[0][0];
				deltaTNivel[0][0] = siguientePasoNivel0(numNiveles, datosClusterCPU, datosClusterGPU, d_datosVolumenesNivel_1[0],
									d_datosVolumenesNivel_2[0], &(d_datosNivel[0][0]), d_datosVolumenesNivelSig_1[0], d_datosVolumenesNivelSig_2[0],
									d_refinarNivel[0], datosClusterCPU[0][0].numVolx, datosClusterCPU[0][0].numVoly, numVolxTotalNivel0, numVolyTotalNivel0,
									Hmin, d_deltaTVolumenesNivel, d_correccionEtaNivel[0], d_correccionNivel_2[0], d_acumuladorNivel_1, d_acumuladorNivel_2,
									borde_sup, borde_inf, borde_izq, borde_der, tam_spongeSup, tam_spongeInf, tam_spongeIzq, tam_spongeDer, sea_level,
									&(tiempoActSubmalla[0][0]), CFL, deltaTNivel[0][0], d_friccionesNivel[0], vmax, epsilon_h, hpos, cvisNivel[0],
									numSubmallasNivel[1], iniGlobalSubmallasNivel[0][0], blockGridVer1Nivel[0][0], blockGridVer2Nivel[0][0],
									blockGridHor1Nivel[0][0], blockGridHor2Nivel[0][0], threadBlockAri, blockGridVerComNivel[0][0], blockGridHorComNivel[0][0],
									threadBlockAriVerCom, threadBlockAriHorCom, blockGridEstNivel[0][0], threadBlockEst, streamMemcpy, tipo_filas[0][0],
									tipo_columnas[0][0], tam_datosVolDouble2Nivel[0], id_hebraX, id_hebraY, ultimaHebraXSubmalla, ultimaHebraYSubmalla,
									comm_cartesiano, hebra_izq, hebra_der, hebra_sup, hebra_inf);

				if (mallasAnidadasActivadas_global) {
					aplicarPaso(1, numNiveles, datosClusterCPU, datosClusterGPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2,
						d_datosVolumenesNivelSig_1, d_datosVolumenesNivelSig_2, d_refinarNivel, Hmin, d_datosNivel, d_deltaTVolumenesNivel,
						d_correccionEtaNivel, d_correccionNivel_2, d_acumuladorNivel_1, d_acumuladorNivel_2, d_mediaEtaNivel, d_mediaNivel_2,
						borde_sup, borde_inf, borde_izq, borde_der, tam_spongeSup, tam_spongeInf, tam_spongeIzq, tam_spongeDer, sea_level,
						tiempoAntSubmalla, tiempoActSubmalla, deltaTNivel, deltaTNivelSinTruncar, d_friccionesNivel, vmax, CFL, epsilon_h, hpos,
						cvisNivel, ratioRefNivel, ratioRefAcumNivel, factorCorreccionNivel, L, H, submallasNivel, numSubmallasNivel, iniGlobalSubmallasNivel,
						submallaNivelSuperior, posSubmallaNivelSuperior, d_posCopiaNivel, haySubmallasAdyacentesNivel, tam_datosVolDoubleNivel,
						tam_datosVolDouble2Nivel, false, blockGridVer1Nivel, blockGridVer2Nivel, blockGridHor1Nivel, blockGridHor2Nivel, threadBlockAri,
						blockGridEstNivel, blockGridFanNivel, threadBlockEst, streams, nstreams, streamMemcpy, T, tipo_filas, tipo_columnas, id_hebra,
						ultimaHebraXSubmalla, ultimaHebraYSubmalla, comm_cartesiano, hebra_izq, hebra_der, hebra_sup, hebra_inf);
				}
				else {
					// Averiguamos si hay que procesar las mallas anidadas en la iteración actual
					obtenerActivacionMallasAnidadasGPU<<<blockGridEstNivel[0][0], threadBlockEst>>>(d_datosVolumenesNivelSig_1[0], d_eta1InicialNivel[0],
						d_activacionMallasAnidadas, datosClusterCPU[0][0].numVolx, datosClusterCPU[0][0].numVoly, epsilon_h);
					cudaMemcpyFromSymbol(&mallasAnidadasActivadas, d_mallasAnidadasActivadas, sizeof(int), 0, cudaMemcpyDeviceToHost);
//					MPI_Allreduce(&mallasAnidadasActivadas, &mallasAnidadasActivadas_global, 1, MPI_INT, MPI_MAX, comm_cartesiano);
mallasAnidadasActivadas_global = mallasAnidadasActivadas;

					if (mallasAnidadasActivadas_global) {
						// Sincronizamos los tiempos de las mallas anidadas con el tiempo del nivel 0 y procesamos las mallas anidadas
						for (l=1; l<numNiveles; l++) {
							for (i=0; i<numSubmallasNivel[l]; i++) {
								tiempoAntSubmalla[l][i] = tiempoAntSubmalla[0][0];
								tiempoActSubmalla[l][i] = tiempoAntSubmalla[l][i];
							}
						}
						*tiempoActivMallas = tiempoActSubmalla[0][0]*T;
						aplicarPaso(1, numNiveles, datosClusterCPU, datosClusterGPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2,
							d_datosVolumenesNivelSig_1, d_datosVolumenesNivelSig_2, d_refinarNivel, Hmin, d_datosNivel, d_deltaTVolumenesNivel,
							d_correccionEtaNivel, d_correccionNivel_2, d_acumuladorNivel_1, d_acumuladorNivel_2, d_mediaEtaNivel, d_mediaNivel_2,
							borde_sup, borde_inf, borde_izq, borde_der, tam_spongeSup, tam_spongeInf, tam_spongeIzq, tam_spongeDer, sea_level,
							tiempoAntSubmalla, tiempoActSubmalla, deltaTNivel, deltaTNivelSinTruncar, d_friccionesNivel, vmax, CFL, epsilon_h, hpos,
							cvisNivel, ratioRefNivel, ratioRefAcumNivel, factorCorreccionNivel, L, H, submallasNivel, numSubmallasNivel, iniGlobalSubmallasNivel,
							submallaNivelSuperior, posSubmallaNivelSuperior, d_posCopiaNivel, haySubmallasAdyacentesNivel, tam_datosVolDoubleNivel,
							tam_datosVolDouble2Nivel, false, blockGridVer1Nivel, blockGridVer2Nivel, blockGridHor1Nivel, blockGridHor2Nivel, threadBlockAri,
							blockGridEstNivel, blockGridFanNivel, threadBlockEst, streams, nstreams, streamMemcpy, T, tipo_filas, tipo_columnas, id_hebra,
							ultimaHebraXSubmalla, ultimaHebraYSubmalla, comm_cartesiano, hebra_izq, hebra_der, hebra_sup, hebra_inf);
					}
					else {
						// Copiamos el siguiente estado del nivel 0 en el actual
						cudaMemcpy(d_datosVolumenesNivel_1[0], d_datosVolumenesNivelSig_1[0], tam_datosVolDouble2Nivel[0], cudaMemcpyDeviceToDevice);
						cudaMemcpy(d_datosVolumenesNivel_2[0], d_datosVolumenesNivelSig_2[0], tam_datosVolDouble2Nivel[0], cudaMemcpyDeviceToDevice);

						// Copiamos los volúmenes de comunicación del nivel 0 a memoria CPU de forma asíncrona
						copiarVolumenesComAsincACPU(&(datosClusterCPU[0][0]), &(datosClusterGPU[0][0]), streamMemcpy, id_hebraX, id_hebraY,
							ultimaHebraXSubmalla[0][0], ultimaHebraYSubmalla[0][0]);
					}
				}
			}
//			if (tiempoActSubmalla[0][0]+deltaTNivel[0][0] > sigTiempoGuardarNetCDF[0]) deltaTNivel[0][0] = sigTiempoGuardarNetCDF[0]-tiempoActSubmalla[0][0];
			if (deltaTNivel[0][0]*T <= 0.0) {
				tiempoActSubmalla[0][0] = 1e20/T;
				*tiempoActivMallas = -1.0;
			}

			// Inicializamos los acumuladores del nivel 0 para la siguiente iteración
			cudaMemset(d_acumuladorNivel_1, 0, tam_datosVolDouble2Nivel[0]);
			cudaMemset(d_acumuladorNivel_2, 0, tam_datosVolDouble2Nivel[0]);

			if (id_hebra == 0) {
//				fprintf(stdout, "Iteration %4d, deltaT = %e sec, ", iter, deltaTNivel[0][0]*T);
//				fprintf(stdout, "Time = %g sec\n", tiempoActSubmalla[0][0]*T);
				iter++;
			}
		}
		cudaDeviceSynchronize();
		tiempo_fin = MPI_Wtime();
		*tiempo = tiempo_fin - tiempo_ini;  // En segundos

		// INICIO NETCDF
		if (hayQueCrearAlgunFicheroNetCDF) {
#if (FILE_WRITING_MODE == 2)
			// Sincronizamos con la hebra de guardado de datos en NetCDF
			terminarHebraNetCDF = true;
			datosPreparados = true;
			cv_datosPreparados.notify_one();
			if (hebraNetCDF.joinable())
				hebraNetCDF.join();
#endif

			for (l=0; l<numNiveles; l++) {
				// Amplitud máxima
				if (guardarEtaMax) {
					cudaMemcpy(datosVolumenesNivel_1[l], d_eta1MaximaNivel[l], tam_datosVolDoubleNivel[l], cudaMemcpyDeviceToHost);
					p_eta = (double *) datosVolumenesNivel_1[l];
					pos = 0;
					for (k=0; k<numSubmallasNivel[l]; k++) {
						if (datosClusterCPU[l][k].iniy != -1) {
							nvx = datosClusterCPU[l][k].numVolx;
							nvy = datosClusterCPU[l][k].numVoly;
							if (guardarVariables[l][k].eta_max != 0) {
								for (j=0; j<ny_nc[l][k]; j++) {
									num = pos + (iniy[l][k] + j*npics)*nvx;
									for (i=0; i<nx_nc[l][k]; i++) {
										int m = j*nx_nc[l][k] + i;
										double eta_max = p_eta[num + (inix[l][k] + i*npics)];
										if (eta_max < -1e20)
											vec_short[m] = (short int) 32767;
										else if (eta_max < min_etamax)
											vec_short[m] = (short int) -32768;
										else if (eta_max > max_etamax)
											vec_short[m] = (short int) 32766;
										else {
											eta_max = max((eta_max - Hmin)*H, 0.0);
											eta_max = (eta_max - offset_etamax)/scale_etamax;  // Aplicar scale y offset
											vec_short[m] = (short int) eta_max;
										}
									}
								}
								guardarAmplitudMaximaNC(l, k, nx_nc[l][k], ny_nc[l][k], inix_nc[l][k], iniy_nc[l][k], vec_short);
							}
							pos += (nvx+4)*(nvy+4);
						}
					}
				}
				// Módulo de velocidad máxima
				if (guardarModuloVelocidadMax) {
					cudaMemcpy(datosVolumenesNivel_1[l], d_moduloVelocidadMaximaNivel[l], tam_datosVolDoubleNivel[l], cudaMemcpyDeviceToHost);
					p_flujo = (double *) datosVolumenesNivel_1[l];
					pos = 0;
					for (k=0; k<numSubmallasNivel[l]; k++) {
						if (datosClusterCPU[l][k].iniy != -1) {
							nvx = datosClusterCPU[l][k].numVolx;
							nvy = datosClusterCPU[l][k].numVoly;
							if (guardarVariables[l][k].modulo_velocidades_max != 0) {
								for (j=0; j<ny_nc[l][k]; j++) {
									num = pos + (iniy[l][k] + j*npics)*nvx;
									for (i=0; i<nx_nc[l][k]; i++)
										vec1[j*nx_nc[l][k] + i] = (float) (p_flujo[num + (inix[l][k] + i*npics)]*Q/H);
								}
								guardarModuloVelocidadMaximaNC(l, k, nx_nc[l][k], ny_nc[l][k], inix_nc[l][k], iniy_nc[l][k], vec1);
							}
							pos += (nvx+4)*(nvy+4);
						}
					}
				}
				// Módulo de caudal máximo
				if (guardarModuloCaudalMax) {
					cudaMemcpy(datosVolumenesNivel_1[l], d_moduloCaudalMaximoNivel[l], tam_datosVolDoubleNivel[l], cudaMemcpyDeviceToHost);
					p_flujo = (double *) datosVolumenesNivel_1[l];
					pos = 0;
					for (k=0; k<numSubmallasNivel[l]; k++) {
						if (datosClusterCPU[l][k].iniy != -1) {
							nvx = datosClusterCPU[l][k].numVolx;
							nvy = datosClusterCPU[l][k].numVoly;
							if (guardarVariables[l][k].modulo_caudales_max != 0) {
								for (j=0; j<ny_nc[l][k]; j++) {
									num = pos + (iniy[l][k] + j*npics)*nvx;
									for (i=0; i<nx_nc[l][k]; i++)
										vec1[j*nx_nc[l][k] + i] = (float) (p_flujo[num + (inix[l][k] + i*npics)]*Q);
								}
								guardarModuloCaudalMaximoNC(l, k, nx_nc[l][k], ny_nc[l][k], inix_nc[l][k], iniy_nc[l][k], vec1);
							}
							pos += (nvx+4)*(nvy+4);
						}
					}
				}
				// Flujo de momento máximo
				if (guardarFlujoMomentoMax) {
					cudaMemcpy(datosVolumenesNivel_1[l], d_flujoMomentoMaximoNivel[l], tam_datosVolDoubleNivel[l], cudaMemcpyDeviceToHost);
					p_flujo = (double *) datosVolumenesNivel_1[l];
					pos = 0;
					for (k=0; k<numSubmallasNivel[l]; k++) {
						if (datosClusterCPU[l][k].iniy != -1) {
							nvx = datosClusterCPU[l][k].numVolx;
							nvy = datosClusterCPU[l][k].numVoly;
							if (guardarVariables[l][k].flujo_momento_max != 0) {
								for (j=0; j<ny_nc[l][k]; j++) {
									num = pos + (iniy[l][k] + j*npics)*nvx;
									for (i=0; i<nx_nc[l][k]; i++) {
										int m = j*nx_nc[l][k] + i;
										double flux_max = p_flujo[num + (inix[l][k] + i*npics)]*Q*Q/H;
										if (flux_max < min_fluxmax)
											vec_short[m] = (short int) -32768;
										else if (flux_max > max_fluxmax)
											vec_short[m] = (short int) 32766;
										else {
											flux_max = (flux_max - offset_fluxmax)/scale_fluxmax;  // Aplicar scale y offset
											vec_short[m] = (short int) flux_max;
										}
									}
								}
								guardarFlujoMomentoMaximoNC(l, k, nx_nc[l][k], ny_nc[l][k], inix_nc[l][k], iniy_nc[l][k], vec_short);
							}
							pos += (nvx+4)*(nvy+4);
						}
					}
				}
				// Tiempos de llegada del tsunami
				if (guardarTiemposLlegada) {
					cudaMemcpy(datosVolumenesNivel_1[l], d_tiemposLlegadaNivel[l], tam_datosVolDoubleNivel[l], cudaMemcpyDeviceToHost);
					p_eta = (double *) datosVolumenesNivel_1[l];
					pos = 0;
					for (k=0; k<numSubmallasNivel[l]; k++) {
						if (datosClusterCPU[l][k].iniy != -1) {
							nvx = datosClusterCPU[l][k].numVolx;
							nvy = datosClusterCPU[l][k].numVoly;
							if (guardarVariables[l][k].tiempos_llegada != 0) {
								for (j=0; j<ny_nc[l][k]; j++) {
									num = pos + (iniy[l][k] + j*npics)*nvx;
									for (i=0; i<nx_nc[l][k]; i++) {
										double t = p_eta[num + (inix[l][k] + i*npics)]*T;
										vec1[j*nx_nc[l][k] + i] = (float) ((t < 0.0) ? -1.0 : t);
									}
								}
								guardarTiemposLlegadaNC(l, k, nx_nc[l][k], ny_nc[l][k], inix_nc[l][k], iniy_nc[l][k], vec1);
							}
							pos += (nvx+4)*(nvy+4);
						}
					}
				}
				// Batimetría deformada con Okada
#if (INGV == 1)
				if ((okada_flag == OKADA_STANDARD) || (okada_flag == OKADA_STANDARD_FROM_FILE) || (okada_flag == OKADA_TRIANGULAR) ||
					(okada_flag == OKADA_TRIANGULAR_FROM_FILE) || (okada_flag == DEFORMATION_FROM_FILE)) {
#else
				if ((okada_flag == OKADA_STANDARD) || (okada_flag == OKADA_STANDARD_FROM_FILE)) {
#endif
					if (l == numNiveles-1) {
						// Obtenemos la batimetría deformada directamente de d_datosVolumenesNivel
						cudaMemcpy(datosVolumenesNivel_1[l], d_datosVolumenesNivel_1[l], tam_datosVolDouble2Nivel[l], cudaMemcpyDeviceToHost);
						pos = 0;
						for (k=0; k<numSubmallasNivel[l]; k++) {
							if (datosClusterCPU[l][k].iniy != -1) {
								nvx = datosClusterCPU[l][k].numVolx;
								nvy = datosClusterCPU[l][k].numVoly;
								if (crearFicheroNetCDF[l][k]) {
									for (j=0; j<nvy; j++) {
										num = pos + (j+2)*(nvx+4);
										for (i=0; i<nvx; i++) {
											iter = num + (i + 2);  // El último 2 es el offsetX
											double bati_def = (datosVolumenesNivel_1[l][iter].y + Hmin)*H;
											double bati_orig = batiOriginal[l][pos + j*nvx+i];
											double def = bati_def - bati_orig;
											if (def < min_def)
												vec_short[j*nvx+i] = (short int) -32768;
											else if (def > max_def)
												vec_short[j*nvx+i] = (short int) 32766;
											else {
												def = (def - offset_def)/scale_def;  // Aplicar scale y offset
												vec_short[j*nvx+i] = (short int) def;
											}
										}
									}
									guardarBatimetriaModificadaNC(l, k, nvx, nvy, datosClusterCPU[l][k].inix, datosClusterCPU[l][k].iniy, vec_short);
								}
								pos += (nvx+4)*(nvy+4);
							}
						}
					}
					else {
						// Obtenemos la batimetría deformada sumando batiOriginal y d_deformacionAcumuladaNivel
						cudaMemcpy(datosGRD, d_deformacionAcumuladaNivel[l], tam_datosVolDoubleNivel[l], cudaMemcpyDeviceToHost);
						pos = 0;
						for (k=0; k<numSubmallasNivel[l]; k++) {
							if (datosClusterCPU[l][k].iniy != -1) {
								nvx = datosClusterCPU[l][k].numVolx;
								nvy = datosClusterCPU[l][k].numVoly;
								if (crearFicheroNetCDF[l][k]) {
									for (j=0; j<nvy; j++) {
										num = pos + j*nvx;
										for (i=0; i<nvx; i++) {
											iter = num + i;
											double def = datosGRD[iter]*H;
											if (def < min_def)
												vec_short[j*nvx+i] = (short int) -32768;
											else if (def > max_def)
												vec_short[j*nvx+i] = (short int) 32766;
											else {
												def = (def - offset_def)/scale_def;  // Aplicar scale y offset
												vec_short[j*nvx+i] = (short int) def;
											}
										}
									}
									guardarBatimetriaModificadaNC(l, k, nvx, nvy, datosClusterCPU[l][k].inix, datosClusterCPU[l][k].iniy, vec_short);
								}
								pos += (nvx+4)*(nvy+4);
							}
						}
					}
				}
				for (k=0; k<numSubmallasNivel[l]; k++) {
					if ((datosClusterCPU[l][k].iniy != -1) && (crearFicheroNetCDF[l][k]))
						closeNC(l, k);
				}
			}
			free(vec1);
			free(vec2);
			free(vec3);
		}
		else if (continuar_simulacion == 1) {
			for (l=0; l<numNiveles; l++) {
				for (k=0; k<numSubmallasNivel[l]; k++)
					closeNC(l, k);
			}
			free(vec1);
			free(vec2);
			free(vec3);
			free(vec_short);
		}
		if (leer_fichero_puntos == 1) {
#if (INGV == 1)
			// Batimetría (original si okada_flag es SEA_SURFACE_FROM_FILE o GAUSSIAN; deformada si okada_flag es OKADA_STANDARD, OKADA_STANDARD_FROM_FILE,
			// OKADA_TRIANGULAR, OKADA_TRIANGULAR_FROM_FILE o DEFORMATION_FROM_FILE)
#else
			// Batimetría (original si okada_flag es SEA_SURFACE_FROM_FILE; deformada si okada_flag es OKADA_STANDARD o OKADA_STANDARD_FROM_FILE)
#endif
			escribirVolumenesGuardadoGPU<<<blockGridPuntos, threadBlockPuntos>>>(d_datosVolumenesNivelGPU_1, d_datosVolumenesNivelGPU_2,
				d_datosVolumenesGuardado_1, d_datosVolumenesGuardado_2, d_posicionesVolumenesGuardado, numPuntosGuardarTotal, epsilon_h);
			cudaMemcpy(datosGRD_double2, d_datosVolumenesGuardado_1, tam_datosVolGuardadoDouble2, cudaMemcpyDeviceToHost);
			obtenerBatimetriaParaSerieTiempos(datosGRD_double2, numPuntosGuardarTotal, posicionesVolumenesGuardado,
				etaPuntosGuardado, etaPuntosGuardadoGlobal, Hmin, H, id_hebra, comm_cartesiano);
			if (id_hebra == 0) {
				guardarBatimetriaModificadaTimeSeriesNC(etaPuntosGuardadoGlobal);
				guardarAmplitudesTimeSeriesNC(etaMinPuntosGuardadoGlobal, etaMaxPuntosGuardadoGlobal);
				closeTimeSeriesNC();
			}
			free(etaPuntosGuardado);
			free(etaPuntosGuardadoGlobal);
			free(uPuntosGuardado);
			free(uPuntosGuardadoGlobal);
			free(vPuntosGuardado);
			free(vPuntosGuardadoGlobal);
			free(etaMinPuntosGuardadoGlobal);
			free(etaMaxPuntosGuardadoGlobal);
		}
		// FIN NETCDF

#if (INGV == 1)
		if (kajiura_flag == 1) {
			for (i=0; i<numFaults; i++) {
				free(F2Sx[i]);
				free(F2Sy[i]);
			}
		}
		liberarMemoria(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2, d_friccionesNivel, d_datosNivel,
			d_datosVolumenesNivelSig_1, d_datosVolumenesNivelSig_2, numSubmallasNivel, d_posCopiaNivel, d_activacionMallasAnidadas,
			d_deltaTVolumenesNivel, d_acumuladorNivel_1, d_acumuladorNivel_2, d_refinarNivel, d_correccionEtaNivel, d_correccionNivel_2,
			d_mediaEtaNivel, d_mediaNivel_2, leer_fichero_puntos, d_posicionesVolumenesGuardado, d_datosVolumenesGuardado_1,
			d_datosVolumenesGuardado_2, d_datosVolumenesNivelGPU_1, d_datosVolumenesNivelGPU_2, guardarEtaMax, guardarModuloVelocidadMax,
			guardarModuloCaudalMax, guardarFlujoMomentoMax, guardarTiemposLlegada, d_eta1InicialNivel, reservarEta1Inicial,
			d_eta1MaximaNivel, d_moduloVelocidadMaximaNivel, d_moduloVelocidadMaximaNivel, d_flujoMomentoMaximoNivel,
			d_tiemposLlegadaNivel, okada_flag, kajiura_flag, numFaults, d_deformacionNivel0, d_deformacionAcumuladaNivel,
			d_vc, d_vz, d_SLIPVEC, d_datosKajiura, d_F2Sx, d_F2Sy);
#else
		liberarMemoria(numNiveles, datosClusterCPU, d_datosVolumenesNivel_1, d_datosVolumenesNivel_2, d_friccionesNivel, d_datosNivel,
			d_datosVolumenesNivelSig_1, d_datosVolumenesNivelSig_2, numSubmallasNivel, d_posCopiaNivel, d_activacionMallasAnidadas,
			d_deltaTVolumenesNivel, d_acumuladorNivel_1, d_acumuladorNivel_2, d_refinarNivel, d_correccionEtaNivel, d_correccionNivel_2,
			d_mediaEtaNivel, d_mediaNivel_2, leer_fichero_puntos, d_posicionesVolumenesGuardado, d_datosVolumenesGuardado_1,
			d_datosVolumenesGuardado_2, d_datosVolumenesNivelGPU_1, d_datosVolumenesNivelGPU_2, guardarEtaMax, guardarModuloVelocidadMax,
			guardarModuloCaudalMax, guardarFlujoMomentoMax, guardarTiemposLlegada, d_eta1InicialNivel, reservarEta1Inicial,
			d_eta1MaximaNivel, d_moduloVelocidadMaximaNivel, d_moduloVelocidadMaximaNivel, d_flujoMomentoMaximoNivel,
			d_tiemposLlegadaNivel, okada_flag, numFaults, d_deformacionNivel0, d_deformacionAcumuladaNivel);
#endif

/*cudaError_t err = cudaDeviceSynchronize();
if (err != (cudaError_t) CUDA_SUCCESS)  printf("Error: %s\n", cudaGetErrorString(err));*/
	}
	// Si err_total == 1, el proceso termina

	return err;
}

