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

#ifndef _TIMESTEP_H_
#define _TIMESTEP_H_

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <mpi.h>
#include "Reduccion_kernel.cu"
#include "Volumen_kernel.cu"
#include "AristaVer_kernel.cu"
#include "AristaHor_kernel.cu"
#include "NestedMeshesDif.cu"
#include "NestedMeshesVal.cu"

/******************/
/* DeltaT inicial */
/******************/

double obtenerDeltaTInicialNivel0(double2 *d_datosVolumenesNivel0_1, double2 *d_datosVolumenesNivel0_2, tipoDatosSubmalla *d_datosNivel0,
		double *d_deltaTVolumenesNivel0, double2 *d_acumulador_1, int numVolxNivel0, int numVolyNivel0, int numVolxTotalNivel0,
		double borde_izq, double borde_der, double borde_sup, double borde_inf, double CFL, double epsilon_h, dim3 blockGridVer1,
		dim3 blockGridVer2, dim3 blockGridHor1, dim3 blockGridHor2, dim3 threadBlockAri, dim3 blockGridEst, dim3 threadBlockEst,
		int id_hebraX, int id_hebraY, bool ultima_hebraX, bool ultima_hebraY, MPI_Comm comm_cartesiano)
{
	double dT_min, delta_T;

	// Procesamos las aristas horizontales
	procesarAristasHorDeltaTInicialNivel0GPU<<<blockGridHor1, threadBlockAri>>>(d_datosVolumenesNivel0_1, d_datosVolumenesNivel0_2,
		numVolxNivel0, numVolyNivel0, borde_sup, borde_inf, d_datosNivel0->anchoVolumenes, d_acumulador_1,
		epsilon_h, 1, id_hebraY, ultima_hebraY);
	procesarAristasHorDeltaTInicialNivel0GPU<<<blockGridHor2, threadBlockAri>>>(d_datosVolumenesNivel0_1, d_datosVolumenesNivel0_2,
		numVolxNivel0, numVolyNivel0, borde_sup, borde_inf, d_datosNivel0->anchoVolumenes, d_acumulador_1,
		epsilon_h, 2, id_hebraY, ultima_hebraY);
	// Procesamos las aristas verticales
	procesarAristasVerDeltaTInicialNivel0GPU<<<blockGridVer1, threadBlockAri>>>(d_datosVolumenesNivel0_1, d_datosVolumenesNivel0_2,
		d_datosNivel0->areaYCosPhi, numVolxNivel0, numVolyNivel0, borde_izq, borde_der, d_datosNivel0->altoVolumenes,
		d_acumulador_1, epsilon_h, 1, id_hebraX, ultima_hebraX);
	procesarAristasVerDeltaTInicialNivel0GPU<<<blockGridVer2, threadBlockAri>>>(d_datosVolumenesNivel0_1, d_datosVolumenesNivel0_2,
		d_datosNivel0->areaYCosPhi, numVolxNivel0, numVolyNivel0, borde_izq, borde_der, d_datosNivel0->altoVolumenes,
		d_acumulador_1, epsilon_h, 2, id_hebraX, ultima_hebraX);
	// Obtenemos el delta T local de cada volumen
	obtenerDeltaTVolumenesGPU<<<blockGridEst, threadBlockEst>>>(d_datosNivel0->areaYCosPhi, d_acumulador_1,
		d_deltaTVolumenesNivel0, numVolxNivel0, numVolyNivel0, CFL);
	// Obtenemos el mínimo delta T del cluster aplicando un algoritmo de reducción
	dT_min = obtenerMinimoReduccion<double>(d_deltaTVolumenesNivel0, numVolxNivel0*numVolyNivel0);
	// Obtenemos el mínimo delta T de todos los clusters por reducción
//	MPI_Allreduce (&dT_min, &delta_T, 1, MPI_DOUBLE, MPI_MIN, comm_cartesiano);
delta_T = dT_min;

	return delta_T;
}

void obtenerDeltaTInicialNivel(int l, TDatosClusterCPU *datosClusterCPU, double2 *d_datosVolumenesNivel1_1,
		double2 *d_datosVolumenesNivel1_2, tipoDatosSubmalla *d_datosNivel1, double *deltaTNivel1,
		double *d_deltaTVolumenesNivel1, double2 *d_acumulador_1, double CFL, double epsilon_h, int4 *submallasNivel1,
		int numSubmallasNivel1, int64_t tam_datosVolDouble2Nivel1, dim3 *blockGridVer1Nivel1, dim3 *blockGridVer2Nivel1,
		dim3 *blockGridHor1Nivel1, dim3 *blockGridHor2Nivel1, dim3 threadBlockAri, dim3 *blockGridEstNivel1,
		dim3 threadBlockEst, cudaStream_t *streams, int nstreams, double T)
{
	int j, pos;
	int nvx, nvy;

	// Inicializamos el acumulador
	cudaMemset(d_acumulador_1, 0, tam_datosVolDouble2Nivel1);

	pos = 0;
	for (j=0; j<numSubmallasNivel1; j++) {
		if (datosClusterCPU[j].iniy != -1) {
			nvx = datosClusterCPU[j].numVolx;
			nvy = datosClusterCPU[j].numVoly;
			// Procesamos las aristas verticales pares
			procesarAristasVerDeltaTInicialNivel1GPU<<<blockGridVer1Nivel1[j], threadBlockAri, 0, streams[j&nstreams]>>>(d_datosVolumenesNivel1_1+pos,
				d_datosVolumenesNivel1_2+pos, d_datosNivel1[j].areaYCosPhi, nvx, nvy, datosClusterCPU[j].inix,
				d_datosNivel1[j].altoVolumenes, d_acumulador_1+pos, epsilon_h, 1);
			pos += (nvx + 4)*(nvy + 4);
		}
	}
	pos = 0;
	for (j=0; j<numSubmallasNivel1; j++) {
		if (datosClusterCPU[j].iniy != -1) {
			nvx = datosClusterCPU[j].numVolx;
			nvy = datosClusterCPU[j].numVoly;
			// Procesamos las aristas verticales impares
			procesarAristasVerDeltaTInicialNivel1GPU<<<blockGridVer2Nivel1[j], threadBlockAri, 0, streams[j&nstreams]>>>(d_datosVolumenesNivel1_1+pos,
				d_datosVolumenesNivel1_2+pos, d_datosNivel1[j].areaYCosPhi, nvx, nvy, datosClusterCPU[j].inix,
				d_datosNivel1[j].altoVolumenes, d_acumulador_1+pos, epsilon_h, 2);
			pos += (nvx + 4)*(nvy + 4);
		}
	}
	pos = 0;
	for (j=0; j<numSubmallasNivel1; j++) {
		if (datosClusterCPU[j].iniy != -1) {
			nvx = datosClusterCPU[j].numVolx;
			nvy = datosClusterCPU[j].numVoly;
			// Procesamos las aristas horizontales pares
			procesarAristasHorDeltaTInicialNivel1GPU<<<blockGridHor1Nivel1[j], threadBlockAri, 0, streams[j&nstreams]>>>(d_datosVolumenesNivel1_1+pos,
				d_datosVolumenesNivel1_2+pos, nvx, nvy, datosClusterCPU[j].inix, datosClusterCPU[j].iniy,
				d_datosNivel1[j].anchoVolumenes, d_acumulador_1+pos, epsilon_h, 1);
			pos += (nvx + 4)*(nvy + 4);
		}
	}
	pos = 0;
	for (j=0; j<numSubmallasNivel1; j++) {
		if (datosClusterCPU[j].iniy != -1) {
			nvx = datosClusterCPU[j].numVolx;
			nvy = datosClusterCPU[j].numVoly;
			// Procesamos las aristas horizontales impares
			procesarAristasHorDeltaTInicialNivel1GPU<<<blockGridHor2Nivel1[j], threadBlockAri, 0, streams[j&nstreams]>>>(d_datosVolumenesNivel1_1+pos,
				d_datosVolumenesNivel1_2+pos, nvx, nvy, datosClusterCPU[j].inix, datosClusterCPU[j].iniy,
				d_datosNivel1[j].anchoVolumenes, d_acumulador_1+pos, epsilon_h, 2);
			pos += (nvx + 4)*(nvy + 4);
		}
	}

	pos = 0;
	for (j=0; j<numSubmallasNivel1; j++) {
		if (datosClusterCPU[j].iniy != -1) {
			nvx = datosClusterCPU[j].numVolx;
			nvy = datosClusterCPU[j].numVoly;
			// Obtenemos el delta T local de cada volumen
			obtenerDeltaTVolumenesGPU<<<blockGridEstNivel1[j], threadBlockEst, 0, streams[j&nstreams]>>>(d_datosNivel1[j].areaYCosPhi,
				d_acumulador_1+pos, d_deltaTVolumenesNivel1+pos, nvx, nvy, CFL);
			pos += (nvx + 4)*(nvy + 4);
		}
	}
	pos = 0;
	for (j=0; j<numSubmallasNivel1; j++) {
		deltaTNivel1[j] = DBL_MAX;
		if (datosClusterCPU[j].iniy != -1) {
			nvx = datosClusterCPU[j].numVolx;
			nvy = datosClusterCPU[j].numVoly;
			// Obtenemos el mínimo delta T aplicando un algoritmo de reducción
			deltaTNivel1[j] = obtenerMinimoReduccion<double>(d_deltaTVolumenesNivel1+pos, nvx*nvy);
			pos += (nvx + 4)*(nvy + 4);
		}
	}

	// En este punto, cada hebra tiene en deltaTNivel[j] el deltaT local de su subdominio para la submalla j,
	// DBL_MAX si la hebra no tiene la submalla. La reducción de los deltaT se hará en obtenerDeltaTTruncados
}

// Pone en deltaTNivel los deltaT truncados almacenados en deltaTNivelSinTruncar
void obtenerDeltaTTruncados(int l, TDatosClusterCPU *datosClusterCPU, TDatosClusterGPU *datosClusterGPU, double *deltaTNivel,
		double *deltaTNivelSinTruncar, double tiempoActSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL], int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		int numSubmallasNivel, int *submallaNivelSuperior, bool haySubmallasAdyacentesNivel, double T, int id_hebra, MPI_Comm comm_cartesiano)
{
	int j, k;
	double tiempo_corte;
	double min_deltaT;

	// Truncamos los deltaT en deltaTNivelSinTruncar y los sobreescribimos
	for (j=0; j<numSubmallasNivel; j++) {
		if (datosClusterCPU[j].iniy != -1) {
			k = submallaNivelSuperior[j];
			tiempo_corte = tiempoActSubmalla[l-1][k];
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
				if (tiempoActSubmalla[l][j] + deltaTNivelSinTruncar[j] > tiempo_corte)
					deltaTNivelSinTruncar[j] = tiempo_corte - tiempoActSubmalla[l][j];
			}
		}
	}

	// Ponemos en deltaTNivel los deltaT truncados globales de cada submalla
//	MPI_Allreduce(deltaTNivelSinTruncar, deltaTNivel, numSubmallasNivel, MPI_DOUBLE, MPI_MIN, comm_cartesiano);
memcpy(deltaTNivel, deltaTNivelSinTruncar, numSubmallasNivel*sizeof(double));

	if (haySubmallasAdyacentesNivel) {
		// Si hay submallas adyacentes, asignamos a todas las submallas el mínimo deltaT de las submallas
		min_deltaT = deltaTNivel[0];
		for (j=1; j<numSubmallasNivel; j++)
			min_deltaT = min(min_deltaT, deltaTNivel[j]);
		for (j=0; j<numSubmallasNivel; j++)
			deltaTNivel[j] = min_deltaT;
	}
/*	if (id_hebra == 0) {
		for (j=0; j<numSubmallasNivel; j++) {
			for (k=0; k<l; k++)
				fprintf(stdout, "  ");
			fprintf(stdout, "Level %d, Submesh %d, initial deltaT = %e sec\n", l, j+1, deltaTNivel[j]*T);
		}
	}*/
}

/**************************/
/* Siguiente paso nivel 0 */
/**************************/

// d_acumuladorNivel1_1 y d_acumuladorNivel1_2 se usan como acumuladores.
// El nuevo estado se escribe en d_datosVolumenesNivel0Sig_1 y d_datosVolumenesNivel0Sig_2.
double siguientePasoNivel0(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
		TDatosClusterGPU datosClusterGPU[MAX_LEVELS][MAX_GRIDS_LEVEL], double2 *d_datosVolumenesNivel0_1, double2 *d_datosVolumenesNivel0_2,
		tipoDatosSubmalla *d_datosNivel0, double2 *d_datosVolumenesNivel0Sig_1, double2 *d_datosVolumenesNivel0Sig_2, bool *d_refinarNivel0,
		int numVolxNivel0, int numVolyNivel0, int numVolxTotalNivel0, int numVolyTotalNivel0, double Hmin, double *d_deltaTVolumenesNivel0,
		double *d_correccionEtaNivel0, double2 *d_correccionNivel0_2, double2 *d_acumuladorNivel1_1, double2 *d_acumuladorNivel1_2,
		double borde_sup, double borde_inf, double borde_izq, double borde_der, int tam_spongeSup, int tam_spongeInf, int tam_spongeIzq,
		int tam_spongeDer, double sea_level, double *tiempo_act, double CFL, double delta_T, double *d_friccionesNivel0, double vmax,
		double epsilon_h, double hpos, double cvis, int numSubmallasNivel1, int2 iniGlobalSubmallaNivel0, dim3 blockGridVer1, dim3 blockGridVer2,
		dim3 blockGridHor1, dim3 blockGridHor2, dim3 threadBlockAri, dim3 blockGridVerCom, dim3 blockGridHorCom, dim3 threadBlockAriVerCom,
		dim3 threadBlockAriHorCom, dim3 blockGridEst, dim3 threadBlockEst, cudaStream_t streamMemcpy, MPI_Datatype tipo_filas, MPI_Datatype tipo_columnas,
		int64_t tam_datosVolDouble2Nivel0, int id_hebraX, int id_hebraY, bool ultimaHebraXSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL],
		bool ultimaHebraYSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL], MPI_Comm comm_cartesiano, int hebra_izq, int hebra_der, int hebra_sup, int hebra_inf)
{
	double dT_min;
	TDatosClusterCPU *datosClusterCPUNivel0 = &(datosClusterCPU[0][0]);
	TDatosClusterGPU *datosClusterGPUNivel0 = &(datosClusterGPU[0][0]);
	bool ultima_hebraX = ultimaHebraXSubmalla[0][0];
	bool ultima_hebraY = ultimaHebraYSubmalla[0][0];
	int tam_pitch = (numVolxNivel0+4)*sizeof(double2);
	int tam_pitch2 = 8*sizeof(double2);
	int tamEnviosFilas = 2*tam_pitch;
	MPI_Request reqSend_izq, reqSend_der;
	MPI_Request reqSend_sup, reqSend_inf;
	MPI_Request reqRecv_izq, reqRecv_der;
	MPI_Request reqRecv_sup, reqRecv_inf;
	int j;

	// ENVIOS MPI DEL PASO 1
	// Esperamos a que lleguen los volúmenes de comunicación a CPU y los enviamos al cluster que corresponda
	cudaStreamSynchronize(streamMemcpy);
	if (! ultima_hebraX) {
		// Recibimos los volúmenes de comunicación izquierdos del cluster derecho
		MPI_Irecv(datosClusterCPUNivel0->datosVolumenesComOtroClusterIzq_2, 1, tipo_columnas, hebra_der, 21, comm_cartesiano, &reqRecv_der);
		// Enviamos los volúmenes de comunicación derechos al cluster derecho
		MPI_Isend(datosClusterCPUNivel0->datosVolumenesComClusterDer_2, 1, tipo_columnas, hebra_der, 21, comm_cartesiano, &reqSend_der);
	}
	if (id_hebraX != 0) {
		// Recibimos los volúmenes de comunicación derechos del cluster izquierdo
		MPI_Irecv(datosClusterCPUNivel0->datosVolumenesComOtroClusterDer_2, 1, tipo_columnas, hebra_izq, 21, comm_cartesiano, &reqRecv_izq);
		// Enviamos los volúmenes de comunicación izquierdos al cluster izquierdo
		MPI_Isend(datosClusterCPUNivel0->datosVolumenesComClusterIzq_2, 1, tipo_columnas, hebra_izq, 21, comm_cartesiano, &reqSend_izq);
	}
	if (! ultima_hebraY) {
		// Recibimos los volúmenes de comunicación superiores del cluster inferior
		MPI_Irecv(datosClusterCPUNivel0->datosVolumenesComOtroClusterSup_2, 1, tipo_filas, hebra_inf, 22, comm_cartesiano, &reqRecv_inf);
		// Enviamos los volúmenes de comunicación inferiores al cluster inferior
		MPI_Isend(datosClusterCPUNivel0->datosVolumenesComClusterInf_2, 1, tipo_filas, hebra_inf, 22, comm_cartesiano, &reqSend_inf);
	}
	if (id_hebraY != 0) {
		// Recibimos los volúmenes de comunicación inferiores del cluster superior
		MPI_Irecv(datosClusterCPUNivel0->datosVolumenesComOtroClusterInf_2, 1, tipo_filas, hebra_sup, 22, comm_cartesiano, &reqRecv_sup);
		// Enviamos los volúmenes de comunicación superiores al cluster superior
		MPI_Isend(datosClusterCPUNivel0->datosVolumenesComClusterSup_2, 1, tipo_filas, hebra_sup, 22, comm_cartesiano, &reqSend_sup);
	}

	// PASO 1
	// Procesamos las aristas que no son de comunicación
	procesarAristasVerParesNoComNivel0Paso1GPU<<<blockGridVer1, threadBlockAri>>>(numNiveles, d_datosVolumenesNivel0_1,
		d_datosVolumenesNivel0_2, d_datosNivel0->areaYCosPhi, d_datosNivel0->altoVolumenes, numVolxNivel0, numVolyNivel0,
		numVolxTotalNivel0, borde_izq, borde_der, delta_T, d_acumuladorNivel1_1, d_refinarNivel0, d_correccionEtaNivel0,
		CFL, epsilon_h, hpos, id_hebraX, ultima_hebraX);
	procesarAristasVerNivel0Paso1GPU<<<blockGridVer2, threadBlockAri>>>(numNiveles, d_datosVolumenesNivel0_1, d_datosVolumenesNivel0_2,
		d_datosNivel0->areaYCosPhi, d_datosNivel0->altoVolumenes, numVolxNivel0, numVolyNivel0, numVolxTotalNivel0, borde_izq, borde_der,
		delta_T, d_acumuladorNivel1_1, d_refinarNivel0, d_correccionEtaNivel0, CFL, epsilon_h, hpos, 2, id_hebraX, ultima_hebraX);
	procesarAristasHorParesNoComNivel0Paso1GPU<<<blockGridHor1, threadBlockAri>>>(numNiveles, d_datosVolumenesNivel0_1,
		d_datosVolumenesNivel0_2, d_datosNivel0->areaYCosPhi, d_datosNivel0->anchoVolumenes, numVolxNivel0, numVolyNivel0,
		numVolxTotalNivel0, borde_sup, borde_inf, delta_T, d_acumuladorNivel1_1, d_refinarNivel0, d_correccionEtaNivel0,
		CFL, epsilon_h, hpos, id_hebraY, ultima_hebraY);
	procesarAristasHorNivel0Paso1GPU<<<blockGridHor2, threadBlockAri>>>(numNiveles, d_datosVolumenesNivel0_1, d_datosVolumenesNivel0_2,
		d_datosNivel0->areaYCosPhi, d_datosNivel0->anchoVolumenes, numVolxNivel0, numVolyNivel0, numVolxTotalNivel0, borde_sup, borde_inf,
		delta_T, d_acumuladorNivel1_1, d_refinarNivel0, d_correccionEtaNivel0, CFL, epsilon_h, hpos, 2, id_hebraY, ultima_hebraY);

	// Esperamos a que lleguen los volúmenes de comunicación de todos los clusters adyacentes
	// y copiamos los volúmenes de comunicación recibidos a memoria GPU
	if (id_hebraX != 0) {
		MPI_Wait(&reqRecv_izq, MPI_STATUS_IGNORE);
		cudaMemcpy2D(datosClusterGPUNivel0->d_datosVolumenesComOtroClusterDer_2, tam_pitch, datosClusterCPUNivel0->datosVolumenesComOtroClusterDer_2,
			tam_pitch2, 2*sizeof(double2), numVolyNivel0, cudaMemcpyHostToDevice);
	}
	if (! ultima_hebraX) {
		MPI_Wait(&reqRecv_der, MPI_STATUS_IGNORE);
		cudaMemcpy2D(datosClusterGPUNivel0->d_datosVolumenesComOtroClusterIzq_2, tam_pitch, datosClusterCPUNivel0->datosVolumenesComOtroClusterIzq_2,
			tam_pitch2, 2*sizeof(double2), numVolyNivel0, cudaMemcpyHostToDevice);
	}
	if (id_hebraY != 0) {
		MPI_Wait(&reqRecv_sup, MPI_STATUS_IGNORE);
		cudaMemcpy(datosClusterGPUNivel0->d_datosVolumenesComOtroClusterInf_2, datosClusterCPUNivel0->datosVolumenesComOtroClusterInf_2,
			tamEnviosFilas, cudaMemcpyHostToDevice);
	}
	if (! ultima_hebraY) {
		MPI_Wait(&reqRecv_inf, MPI_STATUS_IGNORE);
		cudaMemcpy(datosClusterGPUNivel0->d_datosVolumenesComOtroClusterSup_2, datosClusterCPUNivel0->datosVolumenesComOtroClusterSup_2,
			tamEnviosFilas, cudaMemcpyHostToDevice);
	}

	procesarAristasVerParesComNivel0Paso1GPU<<<blockGridVerCom, threadBlockAriVerCom>>>(d_datosVolumenesNivel0_1,
		d_datosVolumenesNivel0_2, d_datosNivel0->areaYCosPhi, d_datosNivel0->altoVolumenes, numVolxNivel0, numVolyNivel0,
		numVolxTotalNivel0, delta_T, d_acumuladorNivel1_1, CFL, epsilon_h, hpos, id_hebraX, ultima_hebraX);
	procesarAristasHorParesComNivel0Paso1GPU<<<blockGridHorCom, threadBlockAriHorCom>>>(d_datosVolumenesNivel0_1,
		d_datosVolumenesNivel0_2, d_datosNivel0->areaYCosPhi, d_datosNivel0->anchoVolumenes, numVolxNivel0, numVolyNivel0,
		numVolxTotalNivel0, delta_T, d_acumuladorNivel1_1, CFL, epsilon_h, hpos, id_hebraY, ultima_hebraY);
	obtenerEstadosPaso1NivelGPU<<<blockGridEst, threadBlockEst>>>(d_datosVolumenesNivel0_1, d_datosNivel0->areaYCosPhi,
		d_datosNivel0->anchoVolumenes, d_datosNivel0->altoVolumenes, d_acumuladorNivel1_1, d_datosVolumenesNivel0Sig_1,
		numVolxNivel0, numVolyNivel0, delta_T, Hmin, iniGlobalSubmallaNivel0, 1, datosClusterCPUNivel0->inix, datosClusterCPUNivel0->iniy,
		tam_spongeSup, tam_spongeInf, tam_spongeIzq, tam_spongeDer, sea_level, numVolxTotalNivel0, numVolyTotalNivel0);

	// Reinicializamos el acumulador1 para el siguiente paso
	cudaMemset(d_acumuladorNivel1_1, 0, tam_datosVolDouble2Nivel0);

	// ENVIOS MPI DEL PASO 2
	// Copiamos los volúmenes de comunicación a memoria CPU y los enviamos al cluster que corresponda
	if (! ultima_hebraX) {
		// Recibimos los volúmenes de comunicación izquierdos del cluster derecho
		MPI_Irecv(datosClusterCPUNivel0->datosVolumenesComOtroClusterIzq_1, 1, tipo_columnas, hebra_der, 23, comm_cartesiano, &reqRecv_der);
		// Enviamos los volúmenes de comunicación derechos al cluster derecho
		MPI_Wait(&reqSend_der, MPI_STATUS_IGNORE);
		cudaMemcpy2D(datosClusterCPUNivel0->datosVolumenesComClusterDer_1, tam_pitch2, datosClusterGPUNivel0->d_datosVolumenesComClusterDer_1,
			tam_pitch, 2*sizeof(double2), numVolyNivel0, cudaMemcpyDeviceToHost);
		MPI_Isend(datosClusterCPUNivel0->datosVolumenesComClusterDer_1, 1, tipo_columnas, hebra_der, 23, comm_cartesiano, &reqSend_der);
	}
	if (id_hebraX != 0) {
		// Recibimos los volúmenes de comunicación derechos del cluster izquierdo
		MPI_Irecv(datosClusterCPUNivel0->datosVolumenesComOtroClusterDer_1, 1, tipo_columnas, hebra_izq, 23, comm_cartesiano, &reqRecv_izq);
		// Enviamos los volúmenes de comunicación izquierdos al cluster izquierdo
		MPI_Wait(&reqSend_izq, MPI_STATUS_IGNORE);
		cudaMemcpy2D(datosClusterCPUNivel0->datosVolumenesComClusterIzq_1, tam_pitch2, datosClusterGPUNivel0->d_datosVolumenesComClusterIzq_1,
			tam_pitch, 2*sizeof(double2), numVolyNivel0, cudaMemcpyDeviceToHost);
		MPI_Isend(datosClusterCPUNivel0->datosVolumenesComClusterIzq_1, 1, tipo_columnas, hebra_izq, 23, comm_cartesiano, &reqSend_izq);
	}
	if (! ultima_hebraY) {
		// Recibimos los volúmenes de comunicación superiores del cluster inferior
		MPI_Irecv(datosClusterCPUNivel0->datosVolumenesComOtroClusterSup_1, 1, tipo_filas, hebra_inf, 24, comm_cartesiano, &reqRecv_inf);
		// Enviamos los volúmenes de comunicación inferiores al cluster inferior
		MPI_Wait(&reqSend_inf, MPI_STATUS_IGNORE);
		cudaMemcpy(datosClusterCPUNivel0->datosVolumenesComClusterInf_1, datosClusterGPUNivel0->d_datosVolumenesComClusterInf_1,
			tamEnviosFilas, cudaMemcpyDeviceToHost);
		MPI_Isend(datosClusterCPUNivel0->datosVolumenesComClusterInf_1, 1, tipo_filas, hebra_inf, 24, comm_cartesiano, &reqSend_inf);
	}
	if (id_hebraY != 0) {
		// Recibimos los volúmenes de comunicación inferiores del cluster superior
		MPI_Irecv(datosClusterCPUNivel0->datosVolumenesComOtroClusterInf_1, 1, tipo_filas, hebra_sup, 24, comm_cartesiano, &reqRecv_sup);
		// Enviamos los volúmenes de comunicación superiores al cluster superior
		MPI_Wait(&reqSend_sup, MPI_STATUS_IGNORE);
		cudaMemcpy(datosClusterCPUNivel0->datosVolumenesComClusterSup_1, datosClusterGPUNivel0->d_datosVolumenesComClusterSup_1,
			tamEnviosFilas, cudaMemcpyDeviceToHost);
		MPI_Isend(datosClusterCPUNivel0->datosVolumenesComClusterSup_1, 1, tipo_filas, hebra_sup, 24, comm_cartesiano, &reqSend_sup);
	}

	// PASO 2
	// Procesamos las aristas que no son de comunicación
	procesarAristasVerParesNoComNivel0Paso2GPU<<<blockGridVer1, threadBlockAri>>>(numNiveles, d_datosVolumenesNivel0Sig_1,
		d_datosVolumenesNivel0_2, d_datosNivel0->areaYCosPhi, d_datosNivel0->altoVolumenes, numVolxNivel0, numVolyNivel0,
		numVolxTotalNivel0, borde_izq, borde_der, delta_T, d_acumuladorNivel1_1, d_acumuladorNivel1_2, d_refinarNivel0,
		d_correccionNivel0_2, CFL, epsilon_h, hpos, cvis, id_hebraX, ultima_hebraX);
	procesarAristasVerNivel0Paso2GPU<<<blockGridVer2, threadBlockAri>>>(numNiveles, d_datosVolumenesNivel0Sig_1, d_datosVolumenesNivel0_2,
		d_datosNivel0->areaYCosPhi, d_datosNivel0->altoVolumenes, numVolxNivel0, numVolyNivel0, numVolxTotalNivel0, borde_izq,
		borde_der, delta_T, d_acumuladorNivel1_1, d_acumuladorNivel1_2, d_refinarNivel0, d_correccionNivel0_2, CFL, epsilon_h,
		hpos, cvis, 2, id_hebraX, ultima_hebraX);
	procesarAristasHorParesNoComNivel0Paso2GPU<<<blockGridHor1, threadBlockAri>>>(numNiveles, d_datosVolumenesNivel0Sig_1,
		d_datosVolumenesNivel0_2, d_datosNivel0->areaYCosPhi, d_datosNivel0->anchoVolumenes, numVolxNivel0, numVolyNivel0,
		numVolxTotalNivel0, borde_sup, borde_inf, delta_T, d_acumuladorNivel1_1, d_acumuladorNivel1_2, d_refinarNivel0,
		d_correccionNivel0_2, CFL, epsilon_h, hpos, cvis, id_hebraY, ultima_hebraY);
	procesarAristasHorNivel0Paso2GPU<<<blockGridHor2, threadBlockAri>>>(numNiveles, d_datosVolumenesNivel0Sig_1, d_datosVolumenesNivel0_2,
		d_datosNivel0->areaYCosPhi, d_datosNivel0->anchoVolumenes, numVolxNivel0, numVolyNivel0, numVolxTotalNivel0, borde_sup,
		borde_inf, delta_T, d_acumuladorNivel1_1, d_acumuladorNivel1_2, d_refinarNivel0, d_correccionNivel0_2, CFL, epsilon_h,
		hpos, cvis, 2, id_hebraY, ultima_hebraY);

	// Esperamos a que lleguen los volúmenes de comunicación de todos los clusters adyacentes
	// y copiamos los volúmenes de comunicación recibidos a memoria GPU
	if (id_hebraX != 0) {
		MPI_Wait(&reqRecv_izq, MPI_STATUS_IGNORE);
		cudaMemcpy2D(datosClusterGPUNivel0->d_datosVolumenesComOtroClusterDer_1, tam_pitch, datosClusterCPUNivel0->datosVolumenesComOtroClusterDer_1,
			tam_pitch2, 2*sizeof(double2), numVolyNivel0, cudaMemcpyHostToDevice);
	}
	if (! ultima_hebraX) {
		MPI_Wait(&reqRecv_der, MPI_STATUS_IGNORE);
		cudaMemcpy2D(datosClusterGPUNivel0->d_datosVolumenesComOtroClusterIzq_1, tam_pitch, datosClusterCPUNivel0->datosVolumenesComOtroClusterIzq_1,
			tam_pitch2, 2*sizeof(double2), numVolyNivel0, cudaMemcpyHostToDevice);
	}
	if (id_hebraY != 0) {
		MPI_Wait(&reqRecv_sup, MPI_STATUS_IGNORE);
		cudaMemcpy(datosClusterGPUNivel0->d_datosVolumenesComOtroClusterInf_1, datosClusterCPUNivel0->datosVolumenesComOtroClusterInf_1,
			tamEnviosFilas, cudaMemcpyHostToDevice);
	}
	if (! ultima_hebraY) {
		MPI_Wait(&reqRecv_inf, MPI_STATUS_IGNORE);
		cudaMemcpy(datosClusterGPUNivel0->d_datosVolumenesComOtroClusterSup_1, datosClusterCPUNivel0->datosVolumenesComOtroClusterSup_1,
			tamEnviosFilas, cudaMemcpyHostToDevice);
	}

	procesarAristasVerParesComNivel0Paso2GPU<<<blockGridVerCom, threadBlockAriVerCom>>>(d_datosVolumenesNivel0Sig_1,
		d_datosVolumenesNivel0_2, d_datosNivel0->areaYCosPhi, d_datosNivel0->altoVolumenes, numVolxNivel0, numVolyNivel0,
		numVolxTotalNivel0, delta_T, d_acumuladorNivel1_1, d_acumuladorNivel1_2, CFL, epsilon_h, hpos, cvis, id_hebraX, ultima_hebraX);
	procesarAristasHorParesComNivel0Paso2GPU<<<blockGridHorCom, threadBlockAriHorCom>>>(d_datosVolumenesNivel0Sig_1, d_datosVolumenesNivel0_2,
		d_datosNivel0->areaYCosPhi, d_datosNivel0->anchoVolumenes, numVolxNivel0, numVolyNivel0, numVolxTotalNivel0,
		delta_T, d_acumuladorNivel1_1, d_acumuladorNivel1_2, CFL, epsilon_h, hpos, cvis, id_hebraY, ultima_hebraY);
	obtenerEstadoYDeltaTVolumenesNivelGPU<<<blockGridEst, threadBlockEst>>>(d_datosVolumenesNivel0Sig_1, d_datosVolumenesNivel0_2,
		d_datosNivel0->areaYCosPhi, d_datosNivel0->anchoVolumenes, d_datosNivel0->altoVolumenes, d_acumuladorNivel1_1, d_acumuladorNivel1_2,
		d_deltaTVolumenesNivel0, d_datosVolumenesNivel0Sig_2, numVolxNivel0, numVolyNivel0, CFL, delta_T, d_friccionesNivel0, vmax,
		hpos, epsilon_h, Hmin, iniGlobalSubmallaNivel0, 1, datosClusterCPUNivel0->inix, datosClusterCPUNivel0->iniy, tam_spongeSup,
		tam_spongeInf, tam_spongeIzq, tam_spongeDer, sea_level, numVolxTotalNivel0, numVolyTotalNivel0);

	// Esperamos a que se hayan enviado los volúmenes de comunicación a todos los clusters adyacentes
	if (id_hebraX != 0) {
		MPI_Wait(&reqSend_izq, MPI_STATUS_IGNORE);
	}
	if (! ultima_hebraX) {
		MPI_Wait(&reqSend_der, MPI_STATUS_IGNORE);
	}
	if (id_hebraY != 0) {
		MPI_Wait(&reqSend_sup, MPI_STATUS_IGNORE);
	}
	if (! ultima_hebraY) {
		MPI_Wait(&reqSend_inf, MPI_STATUS_IGNORE);
	}

	if (numNiveles == 1) {
		// Copiamos los volúmenes de comunicación del nivel 0 a memoria CPU de forma asíncrona
		cudaStreamSynchronize(0);
		copiarVolumenesComAsincACPU(datosClusterCPUNivel0, datosClusterGPUNivel0, streamMemcpy, id_hebraX, id_hebraY,
			ultima_hebraX, ultima_hebraY);
	}
	else {
		// Copiamos los volúmenes de comunicación del nivel 1 a memoria CPU de forma asíncrona
		for (j=0; j<numSubmallasNivel1; j++) {
			if (datosClusterCPU[1][j].iniy != -1) {
				copiarVolumenesComAsincACPU(&(datosClusterCPU[1][j]), &(datosClusterGPU[1][j]), streamMemcpy,
					datosClusterCPU[1][j].inix, datosClusterCPU[1][j].iniy, ultimaHebraXSubmalla[1][j], ultimaHebraYSubmalla[1][j]);
			}
		}
	}

	// Actualizamos el tiempo actual
	*tiempo_act += delta_T;

	// Obtenemos el mínimo delta T del cluster aplicando un algoritmo de reducción
	dT_min = obtenerMinimoReduccion<double>(d_deltaTVolumenesNivel0, numVolxNivel0*numVolyNivel0);

	// Obtenemos el mínimo delta T de todos los clusters por reducción
//	MPI_Allreduce(&dT_min, &delta_T, 1, MPI_DOUBLE, MPI_MIN, comm_cartesiano);
delta_T = dT_min;

	return delta_T;
}

/**************************/
/* Siguiente paso nivel 1 */
/**************************/

// Devuelve true si se ha alcanzado el tiempo de corte en todas las submallas, false en otro caso
bool siguientePasoNivel(int l, int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
		TDatosClusterGPU datosClusterGPU[MAX_LEVELS][MAX_GRIDS_LEVEL], double2 **d_datosVolumenesNivel_1, double2 **d_datosVolumenesNivel_2,
		double2 *d_datosVolumenesNivelSupSig_1, double2 *d_datosVolumenesNivelSupSig_2, double2 *d_escrituraDatosVolumenes_1,
		double2 *d_escrituraDatosVolumenes_2, tipoDatosSubmalla *d_datosNivel1, bool **d_refinarNivel, double Hmin, double *d_deltaTVolumenesNivel1,
		double **d_correccionEtaNivel, double2 **d_correccionNivel_2, double2 *d_acumuladorNivel1_1, double2 *d_acumuladorNivel1_2,
		double borde_sup, double borde_inf, double borde_izq, double borde_der, int tam_spongeSup, int tam_spongeInf, int tam_spongeIzq,
		int tam_spongeDer, double sea_level, double tiempoAntSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL], double tiempoActSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL],
		double *deltaTNivel1, double *deltaTNivelSinTruncar, double **d_friccionesNivel, double vmax, double CFL, double epsilon_h,
		double hpos, double cvis, int ratioRefNivel1, int ratioRefAcumNivel1, double L, double H, int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
		int *numSubmallasNivel, int2 iniGlobalSubmallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *submallaNivelSuperior, int *posSubmallaNivelSuperior,
		int *d_posCopiaNivel1, bool inicializar_fantasma, bool haySubmallasAdyacentesNivel1, int64_t tam_datosVolDouble2Nivel1,
		dim3 *blockGridVer1Nivel1, dim3 *blockGridVer2Nivel1, dim3 *blockGridHor1Nivel1, dim3 *blockGridHor2Nivel1, dim3 threadBlockAri,
		dim3 *blockGridEstNivel1, dim3 *blockGridFanNivel1, dim3 threadBlockEst, cudaStream_t *streams, int nstreams,
		cudaStream_t streamMemcpy, double T, MPI_Datatype *tipo_filas, MPI_Datatype *tipo_columnas, int id_hebra,
		bool ultimaHebraXSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL], bool ultimaHebraYSubmalla[MAX_LEVELS][MAX_GRIDS_LEVEL],
		MPI_Comm comm_cartesiano, int hebra_izq, int hebra_der, int hebra_sup, int hebra_inf)
{
	int j, k;
	int pos, pos_sup;
	int nvx, nvy;
	double peso1;
	double min_deltaT;
	double dT_min[MAX_GRIDS_LEVEL];
	double tiempo_corte;
	bool fin;
	int tam_pitch;
	int tam_pitch2 = 8*sizeof(double2);
	int nvxTotalNivelSup, nvyTotalNivelSup;
	int4 *submallasNivelAct = submallasNivel[l];
	int numSubmallasNivelAct = numSubmallasNivel[l];
	int2 *iniGlobalSubmallasNivelAct = iniGlobalSubmallasNivel[l];
	bool *d_refinarNivelSup = d_refinarNivel[l-1];
	bool *d_refinarNivel1 = d_refinarNivel[l];
	double *d_friccionesNivel1 = d_friccionesNivel[l];
	double *d_correccionEtaNivelSup = d_correccionEtaNivel[l-1];
	double *d_correccionEtaNivel1 = d_correccionEtaNivel[l];
	double2 *d_correccionNivelSup_2 = d_correccionNivel_2[l-1];
	double2 *d_correccionNivel1_2 = d_correccionNivel_2[l];
	double2 *d_datosVolumenesNivelSup_1 = d_datosVolumenesNivel_1[l-1];
	double2 *d_datosVolumenesNivelSup_2 = d_datosVolumenesNivel_2[l-1];
	double2 *d_datosVolumenesNivel1_1 = d_datosVolumenesNivel_1[l];
	double2 *d_datosVolumenesNivel1_2 = d_datosVolumenesNivel_2[l];
	TDatosClusterCPU *datosClusterCPUNivelSup = datosClusterCPU[l-1];
	TDatosClusterCPU *datosClusterCPUNivelAct = datosClusterCPU[l];
	TDatosClusterCPU *datosClusterCPUNivelInf;
	TDatosClusterGPU *datosClusterGPUNivelAct = datosClusterGPU[l];
	bool *ultimaHebraXSubmallaNivelAct = ultimaHebraXSubmalla[l];
	bool *ultimaHebraYSubmallaNivelAct = ultimaHebraYSubmalla[l];
	int numVolxTotalNivel0 = submallasNivel[0][0].z;
	int numVolyTotalNivel0 = submallasNivel[0][0].w;
	// Variables para MPI
	MPI_Request reqSend_sup[MAX_GRIDS_LEVEL], reqSend_inf[MAX_GRIDS_LEVEL];
	MPI_Request reqSend_izq[MAX_GRIDS_LEVEL], reqSend_der[MAX_GRIDS_LEVEL];
	MPI_Request reqRecv_sup[MAX_GRIDS_LEVEL], reqRecv_inf[MAX_GRIDS_LEVEL];
	MPI_Request reqRecv_izq[MAX_GRIDS_LEVEL], reqRecv_der[MAX_GRIDS_LEVEL];
	int num_req_izq, num_req_der;
	int num_req_sup, num_req_inf;

	// ENVIOS MPI DEL PASO 1
	num_req_izq = num_req_der = 0;
	num_req_sup = num_req_inf = 0;
	cudaStreamSynchronize(streamMemcpy);
	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			tam_pitch = (nvx+4)*sizeof(double2);
			if (datosClusterCPUNivelAct[j].inix != 0) {
				// Recibimos los volúmenes de comunicación derechos del cluster izquierdo
				MPI_Irecv(datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterDer_2, 1, tipo_columnas[j], hebra_izq, 21,
					comm_cartesiano, reqRecv_izq+num_req_izq);
				// Enviamos los volúmenes de comunicación izquierdos al cluster izquierdo
				MPI_Isend(datosClusterCPUNivelAct[j].datosVolumenesComClusterIzq_2, 1, tipo_columnas[j], hebra_izq, 21,
					comm_cartesiano, reqSend_izq+num_req_izq);
				num_req_izq++;
			}
			if (! ultimaHebraXSubmallaNivelAct[j]) {
				// Recibimos los volúmenes de comunicación izquierdos del cluster derecho
				MPI_Irecv(datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterIzq_2, 1, tipo_columnas[j], hebra_der, 21,
					comm_cartesiano, reqRecv_der+num_req_der);
				// Enviamos los volúmenes de comunicación derechos al cluster derecho
				MPI_Isend(datosClusterCPUNivelAct[j].datosVolumenesComClusterDer_2, 1, tipo_columnas[j], hebra_der, 21,
					comm_cartesiano, reqSend_der+num_req_der);
				num_req_der++;
			}
			if (datosClusterCPUNivelAct[j].iniy != 0) {
				// Recibimos los volúmenes de comunicación inferiores del cluster superior
				MPI_Irecv(datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterInf_2, 1, tipo_filas[j], hebra_sup, 22,
					comm_cartesiano, reqRecv_sup+num_req_sup);
				// Enviamos los volúmenes de comunicación superiores al cluster superior
				MPI_Isend(datosClusterCPUNivelAct[j].datosVolumenesComClusterSup_2, 1, tipo_filas[j], hebra_sup, 22,
					comm_cartesiano, reqSend_sup+num_req_sup);
				num_req_sup++;
			}
			if (! ultimaHebraYSubmallaNivelAct[j]) {
				// Recibimos los volúmenes de comunicación superiores del cluster inferior
				MPI_Irecv(datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterSup_2, 1, tipo_filas[j], hebra_inf, 22,
					comm_cartesiano, reqRecv_inf+num_req_inf);
				// Enviamos los volúmenes de comunicación inferiores al cluster inferior
				MPI_Isend(datosClusterCPUNivelAct[j].datosVolumenesComClusterInf_2, 1, tipo_filas[j], hebra_inf, 22,
					comm_cartesiano, reqSend_inf+num_req_inf);
				num_req_inf++;
			}
		}
	}

	// Inicializamos los acumuladores
	cudaMemset(d_acumuladorNivel1_1, 0, tam_datosVolDouble2Nivel1);
	cudaMemset(d_acumuladorNivel1_2, 0, tam_datosVolDouble2Nivel1);

	if (inicializar_fantasma) {
		pos = 0;
		for (j=0; j<numSubmallasNivelAct; j++) {
			if (datosClusterCPUNivelAct[j].iniy != -1) {
				nvx = datosClusterCPUNivelAct[j].numVolx;
				nvy = datosClusterCPUNivelAct[j].numVoly;
				k = submallaNivelSuperior[j];
				tiempo_corte = tiempoActSubmalla[l-1][k];
				if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
					// Inicializamos los caudales de los volúmenes fantasma de la submalla
					nvxTotalNivelSup = submallasNivel[l-1][k].z;
					nvyTotalNivelSup = submallasNivel[l-1][k].w;
					pos_sup = posSubmallaNivelSuperior[j];
#if (NESTED_ALGORITHM == 1)
					peso1 = (tiempoActSubmalla[l][j] - tiempoAntSubmalla[l][j]) / (tiempo_corte - tiempoAntSubmalla[l-1][k]);
					obtenerSiguientesCaudalesVolumenesFantasmaDiferenciasNivel1GPU<<<blockGridFanNivel1[j], threadBlockEst, 0, streams[j&nstreams]>>>(
						d_datosVolumenesNivelSup_2+pos_sup, d_datosVolumenesNivelSupSig_2+pos_sup, d_datosVolumenesNivel1_1+pos,
						d_datosVolumenesNivel1_2+pos, nvxTotalNivelSup, nvyTotalNivelSup, submallasNivelAct[j].x, submallasNivelAct[j].y,
						nvx, nvy, d_posCopiaNivel1+pos, d_datosVolumenesNivel1_2, peso1, ratioRefNivel1, borde_sup, borde_inf, borde_izq,
						borde_der, datosClusterCPUNivelSup[k].inix, datosClusterCPUNivelSup[k].iniy, datosClusterCPUNivelSup[k].numVolx,
						datosClusterCPUNivelAct[j].inix, datosClusterCPUNivelAct[j].iniy, ultimaHebraXSubmallaNivelAct[j], ultimaHebraYSubmallaNivelAct[j]);
#else
					peso1 = 1.0 - (tiempoActSubmalla[l][j] - tiempoAntSubmalla[l-1][k]) / (tiempo_corte - tiempoAntSubmalla[l-1][k]);
					obtenerSiguientesCaudalesVolumenesFantasmaValoresNivel1GPU<<<blockGridFanNivel1[j], threadBlockEst, 0, streams[j&nstreams]>>>(
						d_datosVolumenesNivelSup_2+pos_sup, d_datosVolumenesNivelSupSig_2+pos_sup, d_datosVolumenesNivel1_1+pos,
						d_datosVolumenesNivel1_2+pos, nvxTotalNivelSup, nvyTotalNivelSup, submallasNivelAct[j].x, submallasNivelAct[j].y,
						nvx, nvy, d_posCopiaNivel1+pos, d_datosVolumenesNivel1_2, peso1, ratioRefNivel1, borde_sup, borde_inf, borde_izq,
						borde_der, datosClusterCPUNivelSup[k].inix, datosClusterCPUNivelSup[k].iniy, datosClusterCPUNivelSup[k].numVolx,
						datosClusterCPUNivelAct[j].inix, datosClusterCPUNivelAct[j].iniy, ultimaHebraXSubmallaNivelAct[j], ultimaHebraYSubmallaNivelAct[j]);
#endif
				}
				pos += (nvx + 4)*(nvy + 4);
			}
		}
	}

	// PASO 1

	pos = 0;
	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			k = submallaNivelSuperior[j];
			tiempo_corte = tiempoActSubmalla[l-1][k];
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
				// Procesamos las aristas verticales impares
				nvxTotalNivelSup = submallasNivel[l-1][k].z;
				pos_sup = posSubmallaNivelSuperior[j];
				procesarAristasVerNivel1Paso1GPU<<<blockGridVer2Nivel1[j], threadBlockAri, 0, streams[j&nstreams]>>>(l, numNiveles,
					d_datosVolumenesNivel1_1+pos, d_datosVolumenesNivel1_2+pos, d_datosNivel1[j].areaYCosPhi, d_datosNivel1[j].altoVolumenes,
					datosClusterCPUNivelSup[k].numVolx, nvxTotalNivelSup, submallasNivelAct[j].x, submallasNivelAct[j].y, nvx, nvy,
					submallasNivelAct[j].z, deltaTNivel1[j], d_acumuladorNivel1_1+pos, d_refinarNivelSup+pos_sup, d_refinarNivel1+pos,
					d_correccionEtaNivelSup+pos_sup, d_correccionEtaNivel1+pos, CFL, epsilon_h, hpos, ratioRefNivel1, datosClusterCPUNivelSup[k].inix,
					datosClusterCPUNivelSup[k].iniy, datosClusterCPUNivelAct[j].inix, datosClusterCPUNivelAct[j].iniy, 2, ultimaHebraXSubmallaNivelAct[j]);
			}
			pos += (nvx + 4)*(nvy + 4);
		}
	}
	pos = 0;
	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			k = submallaNivelSuperior[j];
			tiempo_corte = tiempoActSubmalla[l-1][k];
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
				// Procesamos las aristas horizontales impares
				nvxTotalNivelSup = submallasNivel[l-1][k].z;
				nvyTotalNivelSup = submallasNivel[l-1][k].w;
				pos_sup = posSubmallaNivelSuperior[j];
				procesarAristasHorNivel1Paso1GPU<<<blockGridHor2Nivel1[j], threadBlockAri, 0, streams[j&nstreams]>>>(l, numNiveles,
					d_datosVolumenesNivel1_1+pos, d_datosVolumenesNivel1_2+pos, d_datosNivel1[j].areaYCosPhi, d_datosNivel1[j].anchoVolumenes,
					datosClusterCPUNivelSup[k].numVolx, nvxTotalNivelSup, nvyTotalNivelSup, submallasNivelAct[j].x, submallasNivelAct[j].y,
					nvx, nvy, submallasNivelAct[j].z, deltaTNivel1[j], d_acumuladorNivel1_1+pos, d_refinarNivelSup+pos_sup, d_refinarNivel1+pos,
					d_correccionEtaNivelSup+pos_sup, d_correccionEtaNivel1+pos, CFL, epsilon_h, hpos, ratioRefNivel1, datosClusterCPUNivelSup[k].inix,
					datosClusterCPUNivelSup[k].iniy, datosClusterCPUNivelAct[j].inix, datosClusterCPUNivelAct[j].iniy, 2, ultimaHebraYSubmallaNivelAct[j]);
			}
			pos += (nvx + 4)*(nvy + 4);
		}
	}

	// Esperamos a que lleguen los volúmenes de comunicación de todos los clusters adyacentes
	MPI_Waitall(num_req_izq, reqRecv_izq, MPI_STATUS_IGNORE);
	MPI_Waitall(num_req_der, reqRecv_der, MPI_STATUS_IGNORE);
	MPI_Waitall(num_req_sup, reqRecv_sup, MPI_STATUS_IGNORE);
	MPI_Waitall(num_req_inf, reqRecv_inf, MPI_STATUS_IGNORE);

	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			tam_pitch = (nvx+4)*sizeof(double2);
			// Copiamos los volúmenes de comunicación recibidos a memoria GPU
			if (datosClusterCPUNivelAct[j].inix != 0) {
				cudaMemcpy2D(datosClusterGPUNivelAct[j].d_datosVolumenesComOtroClusterDer_2, tam_pitch, datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterDer_2,
					tam_pitch2, 2*sizeof(double2), nvy, cudaMemcpyHostToDevice);
			}
			if (! ultimaHebraXSubmallaNivelAct[j]) {
				cudaMemcpy2D(datosClusterGPUNivelAct[j].d_datosVolumenesComOtroClusterIzq_2, tam_pitch, datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterIzq_2,
					tam_pitch2, 2*sizeof(double2), nvy, cudaMemcpyHostToDevice);
			}
			if (datosClusterCPUNivelAct[j].iniy != 0) {
				cudaMemcpy(datosClusterGPUNivelAct[j].d_datosVolumenesComOtroClusterInf_2, datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterInf_2,
					2*tam_pitch, cudaMemcpyHostToDevice);
			}
			if (! ultimaHebraYSubmallaNivelAct[j]) {
				cudaMemcpy(datosClusterGPUNivelAct[j].d_datosVolumenesComOtroClusterSup_2, datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterSup_2,
					2*tam_pitch, cudaMemcpyHostToDevice);
			}
		}
	}
	if (l < numNiveles-1) {
		cudaMemcpy(d_escrituraDatosVolumenes_1, d_datosVolumenesNivel1_1, tam_datosVolDouble2Nivel1, cudaMemcpyDeviceToDevice);
		cudaMemcpy(d_escrituraDatosVolumenes_2, d_datosVolumenesNivel1_2, tam_datosVolDouble2Nivel1, cudaMemcpyDeviceToDevice);
	}

	pos = 0;
	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			k = submallaNivelSuperior[j];
			tiempo_corte = tiempoActSubmalla[l-1][k];
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
				// Procesamos las aristas verticales pares
				nvxTotalNivelSup = submallasNivel[l-1][k].z;
				pos_sup = posSubmallaNivelSuperior[j];
				procesarAristasVerNivel1Paso1GPU<<<blockGridVer1Nivel1[j], threadBlockAri, 0, streams[j&nstreams]>>>(l, numNiveles,
					d_datosVolumenesNivel1_1+pos, d_datosVolumenesNivel1_2+pos, d_datosNivel1[j].areaYCosPhi, d_datosNivel1[j].altoVolumenes,
					datosClusterCPUNivelSup[k].numVolx, nvxTotalNivelSup, submallasNivelAct[j].x, submallasNivelAct[j].y, nvx, nvy,
					submallasNivelAct[j].z, deltaTNivel1[j], d_acumuladorNivel1_1+pos, d_refinarNivelSup+pos_sup, d_refinarNivel1+pos,
					d_correccionEtaNivelSup+pos_sup, d_correccionEtaNivel1+pos, CFL, epsilon_h, hpos, ratioRefNivel1, datosClusterCPUNivelSup[k].inix,
					datosClusterCPUNivelSup[k].iniy, datosClusterCPUNivelAct[j].inix, datosClusterCPUNivelAct[j].iniy, 1, ultimaHebraXSubmallaNivelAct[j]);
			}
			pos += (nvx + 4)*(nvy + 4);
		}
	}
	pos = 0;
	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			k = submallaNivelSuperior[j];
			tiempo_corte = tiempoActSubmalla[l-1][k];
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
				// Procesamos las aristas horizontales pares
				nvxTotalNivelSup = submallasNivel[l-1][k].z;
				nvyTotalNivelSup = submallasNivel[l-1][k].w;
				pos_sup = posSubmallaNivelSuperior[j];
				procesarAristasHorNivel1Paso1GPU<<<blockGridHor1Nivel1[j], threadBlockAri, 0, streams[j&nstreams]>>>(l, numNiveles,
					d_datosVolumenesNivel1_1+pos, d_datosVolumenesNivel1_2+pos, d_datosNivel1[j].areaYCosPhi, d_datosNivel1[j].anchoVolumenes,
					datosClusterCPUNivelSup[k].numVolx, nvxTotalNivelSup, nvyTotalNivelSup, submallasNivelAct[j].x, submallasNivelAct[j].y,
					nvx, nvy, submallasNivelAct[j].z, deltaTNivel1[j], d_acumuladorNivel1_1+pos, d_refinarNivelSup+pos_sup, d_refinarNivel1+pos,
					d_correccionEtaNivelSup+pos_sup, d_correccionEtaNivel1+pos, CFL, epsilon_h, hpos, ratioRefNivel1, datosClusterCPUNivelSup[k].inix,
					datosClusterCPUNivelSup[k].iniy, datosClusterCPUNivelAct[j].inix, datosClusterCPUNivelAct[j].iniy, 1, ultimaHebraYSubmallaNivelAct[j]);
			}
			pos += (nvx + 4)*(nvy + 4);
		}
	}
	pos = 0;
	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			k = submallaNivelSuperior[j];
			tiempo_corte = tiempoActSubmalla[l-1][k];
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
				// Actualizamos h en cada volumen
				obtenerEstadosPaso1NivelGPU<<<blockGridEstNivel1[j], threadBlockEst, 0, streams[j&nstreams]>>>(
					d_datosVolumenesNivel1_1+pos, d_datosNivel1[j].areaYCosPhi, d_datosNivel1[j].anchoVolumenes,
					d_datosNivel1[j].altoVolumenes, d_acumuladorNivel1_1+pos, d_escrituraDatosVolumenes_1+pos, nvx, nvy,
					deltaTNivel1[j], Hmin, iniGlobalSubmallasNivelAct[j], ratioRefAcumNivel1, datosClusterCPUNivelAct[j].inix,
					datosClusterCPUNivelAct[j].iniy, tam_spongeSup, tam_spongeInf, tam_spongeIzq, tam_spongeDer,
					sea_level, numVolxTotalNivel0, numVolyTotalNivel0);
			}
			pos += (nvx + 4)*(nvy + 4);
		}
	}

	// Reinicializamos el acumulador1
	cudaMemset(d_acumuladorNivel1_1, 0, tam_datosVolDouble2Nivel1);

	// Esperamos a que se hayan enviado los volúmenes de comunicación a todos los clusters adyacentes
	MPI_Waitall(num_req_izq, reqSend_izq, MPI_STATUS_IGNORE);
	MPI_Waitall(num_req_der, reqSend_der, MPI_STATUS_IGNORE);
	MPI_Waitall(num_req_sup, reqSend_sup, MPI_STATUS_IGNORE);
	MPI_Waitall(num_req_inf, reqSend_inf, MPI_STATUS_IGNORE);

	// ENVIOS MPI DEL PASO 2
	num_req_izq = num_req_der = 0;
	num_req_sup = num_req_inf = 0;
	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			tam_pitch = (nvx+4)*sizeof(double2);
			if (datosClusterCPUNivelAct[j].inix != 0) {
				// Recibimos los volúmenes de comunicación derechos del cluster izquierdo
				MPI_Irecv(datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterDer_1, 1, tipo_columnas[j], hebra_izq, 23,
					comm_cartesiano, reqRecv_izq+num_req_izq);
				// Enviamos los volúmenes de comunicación izquierdos al cluster izquierdo
				cudaMemcpy2D(datosClusterCPUNivelAct[j].datosVolumenesComClusterIzq_1, tam_pitch2, datosClusterGPUNivelAct[j].d_datosVolumenesComClusterIzq_1,
					tam_pitch, 2*sizeof(double2), nvy, cudaMemcpyDeviceToHost);
				MPI_Isend(datosClusterCPUNivelAct[j].datosVolumenesComClusterIzq_1, 1, tipo_columnas[j], hebra_izq, 23,
					comm_cartesiano, reqSend_izq+num_req_izq);
				num_req_izq++;
			}
			if (! ultimaHebraXSubmallaNivelAct[j]) {
				// Recibimos los volúmenes de comunicación izquierdos del cluster derecho
				MPI_Irecv(datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterIzq_1, 1, tipo_columnas[j], hebra_der, 23,
					comm_cartesiano, reqRecv_der+num_req_der);
				// Enviamos los volúmenes de comunicación derechos al cluster derecho
				cudaMemcpy2D(datosClusterCPUNivelAct[j].datosVolumenesComClusterDer_1, tam_pitch2, datosClusterGPUNivelAct[j].d_datosVolumenesComClusterDer_1,
					tam_pitch, 2*sizeof(double2), nvy, cudaMemcpyDeviceToHost);
				MPI_Isend(datosClusterCPUNivelAct[j].datosVolumenesComClusterDer_1, 1, tipo_columnas[j], hebra_der, 23,
					comm_cartesiano, reqSend_der+num_req_der);
				num_req_der++;
			}
			if (datosClusterCPUNivelAct[j].iniy != 0) {
				// Recibimos los volúmenes de comunicación inferiores del cluster superior
				MPI_Irecv(datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterInf_1, 1, tipo_filas[j], hebra_sup, 24,
					comm_cartesiano, reqRecv_sup+num_req_sup);
				// Enviamos los volúmenes de comunicación superiores al cluster superior
				cudaMemcpy(datosClusterCPUNivelAct[j].datosVolumenesComClusterSup_1, datosClusterGPUNivelAct[j].d_datosVolumenesComClusterSup_1,
					2*tam_pitch, cudaMemcpyDeviceToHost);
				MPI_Isend(datosClusterCPUNivelAct[j].datosVolumenesComClusterSup_1, 1, tipo_filas[j], hebra_sup, 24,
					comm_cartesiano, reqSend_sup+num_req_sup);
				num_req_sup++;
			}
			if (! ultimaHebraYSubmallaNivelAct[j]) {
				// Recibimos los volúmenes de comunicación superiores del cluster inferior
				MPI_Irecv(datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterSup_1, 1, tipo_filas[j], hebra_inf, 24,
					comm_cartesiano, reqRecv_inf+num_req_inf);
				// Enviamos los volúmenes de comunicación inferiores al cluster inferior
				cudaMemcpy(datosClusterCPUNivelAct[j].datosVolumenesComClusterInf_1, datosClusterGPUNivelAct[j].d_datosVolumenesComClusterInf_1,
					2*tam_pitch, cudaMemcpyDeviceToHost);
				MPI_Isend(datosClusterCPUNivelAct[j].datosVolumenesComClusterInf_1, 1, tipo_filas[j], hebra_inf, 24,
					comm_cartesiano, reqSend_inf+num_req_inf);
				num_req_inf++;
			}
		}
	}

	pos = 0;
	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			k = submallaNivelSuperior[j];
			tiempo_corte = tiempoActSubmalla[l-1][k];
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
				// Inicializamos los espesores de los volúmenes fantasma de la submalla
				nvxTotalNivelSup = submallasNivel[l-1][k].z;
				nvyTotalNivelSup = submallasNivel[l-1][k].w;
				pos_sup = posSubmallaNivelSuperior[j];
#if (NESTED_ALGORITHM == 1)
				peso1 = deltaTNivel1[j] / (tiempo_corte - tiempoAntSubmalla[l-1][k]);
				obtenerSiguientesEspesoresVolumenesFantasmaDiferenciasNivel1GPU<<<blockGridFanNivel1[j], threadBlockEst, 0, streams[j&nstreams]>>>(
					d_datosVolumenesNivelSup_1+pos_sup, d_datosVolumenesNivelSupSig_1+pos_sup, d_escrituraDatosVolumenes_1+pos,
					nvxTotalNivelSup, nvyTotalNivelSup, submallasNivelAct[j].x, submallasNivelAct[j].y, nvx, nvy, d_posCopiaNivel1+pos,
					d_escrituraDatosVolumenes_1, peso1, ratioRefNivel1, borde_sup, borde_inf, borde_izq, borde_der, datosClusterCPUNivelSup[k].inix,
					datosClusterCPUNivelSup[k].iniy, datosClusterCPUNivelSup[k].numVolx, datosClusterCPUNivelAct[j].inix,
					datosClusterCPUNivelAct[j].iniy, ultimaHebraXSubmallaNivelAct[j], ultimaHebraYSubmallaNivelAct[j]);
#else
				peso1 = 1.0 - (tiempoActSubmalla[l][j] - tiempoAntSubmalla[l-1][k]) / (tiempo_corte - tiempoAntSubmalla[l-1][k]);
				obtenerSiguientesEspesoresVolumenesFantasmaValoresNivel1GPU<<<blockGridFanNivel1[j], threadBlockEst, 0, streams[j&nstreams]>>>(
					d_datosVolumenesNivelSup_1+pos_sup, d_datosVolumenesNivelSupSig_1+pos_sup, d_escrituraDatosVolumenes_1+pos,
					nvxTotalNivelSup, nvyTotalNivelSup, submallasNivelAct[j].x, submallasNivelAct[j].y, nvx, nvy, d_posCopiaNivel1+pos,
					d_escrituraDatosVolumenes_1, peso1, ratioRefNivel1, borde_sup, borde_inf, borde_izq, borde_der, datosClusterCPUNivelSup[k].inix,
					datosClusterCPUNivelSup[k].iniy, datosClusterCPUNivelSup[k].numVolx, datosClusterCPUNivelAct[j].inix,
					datosClusterCPUNivelAct[j].iniy, ultimaHebraXSubmallaNivelAct[j], ultimaHebraYSubmallaNivelAct[j]);
#endif
			}
			pos += (nvx + 4)*(nvy + 4);
		}
	}

	// PASO 2

	pos = 0;
	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			k = submallaNivelSuperior[j];
			tiempo_corte = tiempoActSubmalla[l-1][k];
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
				// Procesamos las aristas verticales impares
				nvxTotalNivelSup = submallasNivel[l-1][k].z;
				pos_sup = posSubmallaNivelSuperior[j];
				procesarAristasVerNivel1Paso2GPU<<<blockGridVer2Nivel1[j], threadBlockAri, 0, streams[j&nstreams]>>>(l, numNiveles,
					d_escrituraDatosVolumenes_1+pos, d_datosVolumenesNivel1_2+pos, d_datosNivel1[j].areaYCosPhi,
					d_datosNivel1[j].altoVolumenes, datosClusterCPUNivelSup[k].numVolx, nvxTotalNivelSup, submallasNivelAct[j].x,
					submallasNivelAct[j].y, nvx, nvy, submallasNivelAct[j].z, deltaTNivel1[j], d_acumuladorNivel1_1+pos,
					d_acumuladorNivel1_2+pos, d_refinarNivelSup+pos_sup, d_refinarNivel1+pos, d_correccionNivelSup_2+pos_sup,
					d_correccionNivel1_2+pos, CFL, epsilon_h, hpos, cvis, ratioRefNivel1, datosClusterCPUNivelSup[k].inix,
					datosClusterCPUNivelSup[k].iniy, datosClusterCPUNivelAct[j].inix, datosClusterCPUNivelAct[j].iniy, 2, ultimaHebraXSubmallaNivelAct[j]);
			}
			pos += (nvx + 4)*(nvy + 4);
		}
	}
	pos = 0;
	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			k = submallaNivelSuperior[j];
			tiempo_corte = tiempoActSubmalla[l-1][k];
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
				// Procesamos las aristas horizontales impares
				nvxTotalNivelSup = submallasNivel[l-1][k].z;
				nvyTotalNivelSup = submallasNivel[l-1][k].w;
				pos_sup = posSubmallaNivelSuperior[j];
				procesarAristasHorNivel1Paso2GPU<<<blockGridHor2Nivel1[j], threadBlockAri, 0, streams[j&nstreams]>>>(l, numNiveles,
					d_escrituraDatosVolumenes_1+pos, d_datosVolumenesNivel1_2+pos, d_datosNivel1[j].areaYCosPhi,
					d_datosNivel1[j].anchoVolumenes, datosClusterCPUNivelSup[k].numVolx, nvxTotalNivelSup, nvyTotalNivelSup,
					submallasNivelAct[j].x, submallasNivelAct[j].y, nvx, nvy, submallasNivelAct[j].z, deltaTNivel1[j],
					d_acumuladorNivel1_1+pos, d_acumuladorNivel1_2+pos, d_refinarNivelSup+pos_sup, d_refinarNivel1+pos,
					d_correccionNivelSup_2+pos_sup, d_correccionNivel1_2+pos, CFL, epsilon_h, hpos, cvis, ratioRefNivel1,
					datosClusterCPUNivelSup[k].inix, datosClusterCPUNivelSup[k].iniy, datosClusterCPUNivelAct[j].inix,
					datosClusterCPUNivelAct[j].iniy, 2, ultimaHebraYSubmallaNivelAct[j]);
			}
			pos += (nvx + 4)*(nvy + 4);
		}
	}

	// Esperamos a que lleguen los volúmenes de comunicación de todos los clusters adyacentes
	MPI_Waitall(num_req_izq, reqRecv_izq, MPI_STATUS_IGNORE);
	MPI_Waitall(num_req_der, reqRecv_der, MPI_STATUS_IGNORE);
	MPI_Waitall(num_req_sup, reqRecv_sup, MPI_STATUS_IGNORE);
	MPI_Waitall(num_req_inf, reqRecv_inf, MPI_STATUS_IGNORE);

	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			tam_pitch = (nvx+4)*sizeof(double2);
			// Copiamos los volúmenes de comunicación recibidos a memoria GPU
			if (datosClusterCPUNivelAct[j].inix != 0) {
				cudaMemcpy2D(datosClusterGPUNivelAct[j].d_datosVolumenesComOtroClusterDer_1, tam_pitch, datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterDer_1,
					tam_pitch2, 2*sizeof(double2), nvy, cudaMemcpyHostToDevice);
			}
			if (! ultimaHebraXSubmallaNivelAct[j]) {
				cudaMemcpy2D(datosClusterGPUNivelAct[j].d_datosVolumenesComOtroClusterIzq_1, tam_pitch, datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterIzq_1,
					tam_pitch2, 2*sizeof(double2), nvy, cudaMemcpyHostToDevice);
			}
			if (datosClusterCPUNivelAct[j].iniy != 0) {
				cudaMemcpy(datosClusterGPUNivelAct[j].d_datosVolumenesComOtroClusterInf_1, datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterInf_1,
					2*tam_pitch, cudaMemcpyHostToDevice);
			}
			if (! ultimaHebraYSubmallaNivelAct[j]) {
				cudaMemcpy(datosClusterGPUNivelAct[j].d_datosVolumenesComOtroClusterSup_1, datosClusterCPUNivelAct[j].datosVolumenesComOtroClusterSup_1,
					2*tam_pitch, cudaMemcpyHostToDevice);
			}
		}
	}

	pos = 0;
	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			k = submallaNivelSuperior[j];
			tiempo_corte = tiempoActSubmalla[l-1][k];
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
				// Procesamos las aristas verticales pares
				nvxTotalNivelSup = submallasNivel[l-1][k].z;
				pos_sup = posSubmallaNivelSuperior[j];
				procesarAristasVerNivel1Paso2GPU<<<blockGridVer1Nivel1[j], threadBlockAri, 0, streams[j&nstreams]>>>(l, numNiveles,
					d_escrituraDatosVolumenes_1+pos, d_datosVolumenesNivel1_2+pos, d_datosNivel1[j].areaYCosPhi,
					d_datosNivel1[j].altoVolumenes, datosClusterCPUNivelSup[k].numVolx, nvxTotalNivelSup, submallasNivelAct[j].x,
					submallasNivelAct[j].y, nvx, nvy, submallasNivelAct[j].z, deltaTNivel1[j], d_acumuladorNivel1_1+pos,
					d_acumuladorNivel1_2+pos, d_refinarNivelSup+pos_sup, d_refinarNivel1+pos, d_correccionNivelSup_2+pos_sup,
					d_correccionNivel1_2+pos, CFL, epsilon_h, hpos, cvis, ratioRefNivel1, datosClusterCPUNivelSup[k].inix,
					datosClusterCPUNivelSup[k].iniy, datosClusterCPUNivelAct[j].inix, datosClusterCPUNivelAct[j].iniy, 1, ultimaHebraXSubmallaNivelAct[j]);
			}
			pos += (nvx + 4)*(nvy + 4);
		}
	}
	pos = 0;
	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			k = submallaNivelSuperior[j];
			tiempo_corte = tiempoActSubmalla[l-1][k];
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
				// Procesamos las aristas horizontales pares
				nvxTotalNivelSup = submallasNivel[l-1][k].z;
				nvyTotalNivelSup = submallasNivel[l-1][k].w;
				pos_sup = posSubmallaNivelSuperior[j];
				procesarAristasHorNivel1Paso2GPU<<<blockGridHor1Nivel1[j], threadBlockAri, 0, streams[j&nstreams]>>>(l, numNiveles,
					d_escrituraDatosVolumenes_1+pos, d_datosVolumenesNivel1_2+pos, d_datosNivel1[j].areaYCosPhi,
					d_datosNivel1[j].anchoVolumenes, datosClusterCPUNivelSup[k].numVolx, nvxTotalNivelSup, nvyTotalNivelSup,
					submallasNivelAct[j].x, submallasNivelAct[j].y, nvx, nvy, submallasNivelAct[j].z, deltaTNivel1[j],
					d_acumuladorNivel1_1+pos, d_acumuladorNivel1_2+pos, d_refinarNivelSup+pos_sup, d_refinarNivel1+pos,
					d_correccionNivelSup_2+pos_sup, d_correccionNivel1_2+pos, CFL, epsilon_h, hpos, cvis, ratioRefNivel1,
					datosClusterCPUNivelSup[k].inix, datosClusterCPUNivelSup[k].iniy, datosClusterCPUNivelAct[j].inix,
					datosClusterCPUNivelAct[j].iniy, 1, ultimaHebraYSubmallaNivelAct[j]);
			}
			pos += (nvx + 4)*(nvy + 4);
		}
	}
	pos = 0;
	for (j=0; j<numSubmallasNivelAct; j++) {
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			k = submallaNivelSuperior[j];
			tiempo_corte = tiempoActSubmalla[l-1][k];
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
				// Actualizamos los caudales y obtenemos el delta T local de cada volumen
				obtenerEstadoYDeltaTVolumenesNivelGPU<<<blockGridEstNivel1[j], threadBlockEst, 0, streams[j&nstreams]>>>(
					d_escrituraDatosVolumenes_1+pos, d_datosVolumenesNivel1_2+pos, d_datosNivel1[j].areaYCosPhi,
					d_datosNivel1[j].anchoVolumenes, d_datosNivel1[j].altoVolumenes, d_acumuladorNivel1_1+pos,
					d_acumuladorNivel1_2+pos, d_deltaTVolumenesNivel1+pos, d_escrituraDatosVolumenes_2+pos,
					nvx, nvy, CFL, deltaTNivel1[j], d_friccionesNivel1+pos, vmax, hpos, epsilon_h, Hmin,
					iniGlobalSubmallasNivelAct[j], ratioRefAcumNivel1, datosClusterCPUNivelAct[j].inix,
					datosClusterCPUNivelAct[j].iniy, tam_spongeSup, tam_spongeInf, tam_spongeIzq, tam_spongeDer,
					sea_level, numVolxTotalNivel0, numVolyTotalNivel0);
			}
			pos += (nvx + 4)*(nvy + 4);
		}
	}

	// Esperamos a que se hayan enviado los volúmenes de comunicación a todos los clusters adyacentes
	MPI_Waitall(num_req_izq, reqSend_izq, MPI_STATUS_IGNORE);
	MPI_Waitall(num_req_der, reqSend_der, MPI_STATUS_IGNORE);
	MPI_Waitall(num_req_sup, reqSend_sup, MPI_STATUS_IGNORE);
	MPI_Waitall(num_req_inf, reqSend_inf, MPI_STATUS_IGNORE);

	memcpy(tiempoAntSubmalla[l], tiempoActSubmalla[l], numSubmallasNivelAct*sizeof(double));
	memcpy(dT_min, deltaTNivel1, numSubmallasNivelAct*sizeof(double));

	fin = true;
	pos = 0;
	for (j=0; j<numSubmallasNivelAct; j++) {
		k = submallaNivelSuperior[j];
		tiempo_corte = tiempoActSubmalla[l-1][k];
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
				tiempoActSubmalla[l][j] += deltaTNivel1[j];
				// Obtenemos el mínimo delta T aplicando un algoritmo de reducción
				dT_min[j] = obtenerMinimoReduccion<double>(d_deltaTVolumenesNivel1+pos, nvx*nvy);
				deltaTNivelSinTruncar[j] = dT_min[j];
				if (tiempoActSubmalla[l][j] + dT_min[j] > tiempo_corte)
					dT_min[j] = tiempo_corte - tiempoActSubmalla[l][j];
			}
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON) {
				fin = false;
			}
			pos += (nvx + 4)*(nvy + 4);
		}
		else {
			dT_min[j] = DBL_MAX;
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON)
				tiempoActSubmalla[l][j] += deltaTNivel1[j];
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) > EPSILON)
				fin = false;
		}
	}

	if ((l == numNiveles-1) && (! fin)) {
		// Copiamos los volúmenes de comunicación del nivel l a memoria CPU de forma asíncrona
		for (j=0; j<numSubmallasNivelAct; j++) {
			if (datosClusterCPUNivelAct[j].iniy != -1) {
				copiarVolumenesComAsincACPU(&(datosClusterCPUNivelAct[j]), &(datosClusterGPUNivelAct[j]), streamMemcpy,
					datosClusterCPUNivelAct[j].inix, datosClusterCPUNivelAct[j].iniy, ultimaHebraXSubmallaNivelAct[j], ultimaHebraYSubmallaNivelAct[j]);
			}
		}
	}
	else if (l < numNiveles-1) {
		// Copiamos los volúmenes de comunicación del nivel l+1 a memoria CPU de forma asíncrona
		datosClusterCPUNivelInf = datosClusterCPU[l+1];
		for (j=0; j<numSubmallasNivel[l+1]; j++) {
			if (datosClusterCPUNivelInf[j].iniy != -1) {
				copiarVolumenesComAsincACPU(&(datosClusterCPUNivelInf[j]), &(datosClusterGPU[l+1][j]), streamMemcpy,
					datosClusterCPUNivelInf[j].inix, datosClusterCPUNivelInf[j].iniy, ultimaHebraXSubmalla[l+1][j], ultimaHebraYSubmalla[l+1][j]);
			}
		}
	}

	// Obtenemos el mínimo delta T de cada submalla por reducción
//	MPI_Allreduce (dT_min, deltaTNivel1, numSubmallasNivelAct, MPI_DOUBLE, MPI_MIN, comm_cartesiano);
memcpy(deltaTNivel1, dT_min, numSubmallasNivelAct*sizeof(double));

	if (haySubmallasAdyacentesNivel1) {
		// Si hay submallas adyacentes, asignamos a todas las submallas el mínimo deltaT de las submallas
		min_deltaT = deltaTNivel1[0];
		for (j=1; j<numSubmallasNivelAct; j++)
			min_deltaT = min(min_deltaT, deltaTNivel1[j]);
		for (j=0; j<numSubmallasNivelAct; j++)
			deltaTNivel1[j] = min_deltaT;
	}
/*	if (id_hebra == 0) {
		for (j=0; j<numSubmallasNivelAct; j++) {
			for (k=0; k<l; k++)
				fprintf(stdout, "  ");
			fprintf(stdout, "Level %d, Submesh %d, deltaT = %e sec\n", l, j+1, deltaTNivel1[j]*T);
		}
	}*/

	pos = 0;
	for (j=0; j<numSubmallasNivelAct; j++) {
		k = submallaNivelSuperior[j];
		tiempo_corte = tiempoActSubmalla[l-1][k];
		if (datosClusterCPUNivelAct[j].iniy != -1) {
			nvx = datosClusterCPUNivelAct[j].numVolx;
			nvy = datosClusterCPUNivelAct[j].numVoly;
			if (fabs(tiempo_corte - tiempoActSubmalla[l][j]) <= EPSILON) {
				// Inicializamos los caudales de los volúmenes fantasma de la submalla para la siguiente iteración
				if (fabs(tiempoActSubmalla[l][j] - tiempoAntSubmalla[l][j]) > EPSILON) {
					nvxTotalNivelSup = submallasNivel[l-1][k].z;
					nvyTotalNivelSup = submallasNivel[l-1][k].w;
					pos_sup = posSubmallaNivelSuperior[j];
#if (NESTED_ALGORITHM == 1)
					peso1 = (tiempoActSubmalla[l][j] - tiempoAntSubmalla[l][j]) / (tiempo_corte - tiempoAntSubmalla[l-1][k]);
					obtenerSiguientesCaudalesVolumenesFantasmaDiferenciasNivel1GPU<<<blockGridFanNivel1[j], threadBlockEst, 0, streams[j&nstreams]>>>(
						d_datosVolumenesNivelSup_2+pos_sup, d_datosVolumenesNivelSupSig_2+pos_sup, d_escrituraDatosVolumenes_1+pos,
						d_escrituraDatosVolumenes_2+pos, nvxTotalNivelSup, nvyTotalNivelSup, submallasNivelAct[j].x, submallasNivelAct[j].y,
						nvx, nvy, d_posCopiaNivel1+pos, d_escrituraDatosVolumenes_2, peso1, ratioRefNivel1, borde_sup, borde_inf, borde_izq,
						borde_der, datosClusterCPUNivelSup[k].inix, datosClusterCPUNivelSup[k].iniy, datosClusterCPUNivelSup[k].numVolx,
						datosClusterCPUNivelAct[j].inix, datosClusterCPUNivelAct[j].iniy, ultimaHebraXSubmallaNivelAct[j], ultimaHebraYSubmallaNivelAct[j]);
#else
					peso1 = 1.0 - (tiempoActSubmalla[l][j] - tiempoAntSubmalla[l-1][k]) / (tiempo_corte - tiempoAntSubmalla[l-1][k]);
					obtenerSiguientesCaudalesVolumenesFantasmaValoresNivel1GPU<<<blockGridFanNivel1[j], threadBlockEst, 0, streams[j&nstreams]>>>(
						d_datosVolumenesNivelSup_2+pos_sup, d_datosVolumenesNivelSupSig_2+pos_sup, d_escrituraDatosVolumenes_1+pos,
						d_escrituraDatosVolumenes_2+pos, nvxTotalNivelSup, nvyTotalNivelSup, submallasNivelAct[j].x, submallasNivelAct[j].y,
						nvx, nvy, d_posCopiaNivel1+pos, d_escrituraDatosVolumenes_2, peso1, ratioRefNivel1, borde_sup, borde_inf, borde_izq,
						borde_der, datosClusterCPUNivelSup[k].inix, datosClusterCPUNivelSup[k].iniy, datosClusterCPUNivelSup[k].numVolx,
						datosClusterCPUNivelAct[j].inix, datosClusterCPUNivelAct[j].iniy, ultimaHebraXSubmallaNivelAct[j], ultimaHebraYSubmallaNivelAct[j]);
#endif
				}
			}
			pos += (nvx + 4)*(nvy + 4);
		}
	}

	return fin;
}

#endif
