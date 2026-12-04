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

#ifndef _METRICS_H_
#define _METRICS_H

#include <stdio.h>
#include "Constantes.hxx"

// AMPLITUD MÁXIMA

__global__ void inicializarEta1MaximaNivelGPU(double2 *d_datosVolumenes_1, double *d_eta1_maxima,
					int num_volx, int num_voly, double epsilon_h)
{
	double2 W;
	int pos, pos_eta;
	int pos_x_hebra, pos_y_hebra;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_EST + threadIdx.x;
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_EST + threadIdx.y;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra < num_voly)) {
		pos = (pos_y_hebra+2)*(num_volx + 4) + pos_x_hebra+2;
		pos_eta = pos_y_hebra*num_volx + pos_x_hebra;

		W = d_datosVolumenes_1[pos];
		d_eta1_maxima[pos_eta] = ((W.x < epsilon_h) ? -1e30 : W.x - W.y);
	}
}

__global__ void actualizarEta1MaximaNivelGPU(double2 *d_datosVolumenes_1, double *d_eta1_maxima,
					int num_volx, int num_voly, double epsilon_h)
{
	double2 W;
	double val, eta1;
	int pos, pos_eta;
	int pos_x_hebra, pos_y_hebra;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_EST + threadIdx.x;
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_EST + threadIdx.y;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra < num_voly)) {
		pos = (pos_y_hebra+2)*(num_volx + 4) + pos_x_hebra+2;
		pos_eta = pos_y_hebra*num_volx + pos_x_hebra;

		eta1 = d_eta1_maxima[pos_eta];
		W = d_datosVolumenes_1[pos];
		val = W.x - W.y;
		if ((val > eta1) && (W.x > epsilon_h))
			d_eta1_maxima[pos_eta] = val;
	}
}

void inicializarEta1Maxima(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
			double2 **d_datosVolumenesNivel_1, double **d_eta1MaximaNivel, int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
			int *numSubmallasNivel, double epsilon_h, dim3 blockGridEstNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
			dim3 threadBlockEst, cudaStream_t *streams, int nstreams)
{
	int i, l, pos;
	int nvx, nvy;

	for (l=0; l<numNiveles; l++) {
		pos = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				inicializarEta1MaximaNivelGPU<<<blockGridEstNivel[l][i], threadBlockEst, 0, streams[i&nstreams]>>>(
					d_datosVolumenesNivel_1[l]+pos, d_eta1MaximaNivel[l]+pos, nvx, nvy, epsilon_h);
				pos += (nvx + 4)*(nvy + 4);
			}
		}
	}
}

void actualizarEta1Maxima(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
			double2 **d_datosVolumenesNivel_1, double **d_eta1MaximaNivel, int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
			int *numSubmallasNivel, double epsilon_h, dim3 blockGridEstNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
			dim3 threadBlockEst, cudaStream_t *streams, int nstreams)
{
	int i, l, pos;
	int nvx, nvy;

	for (l=0; l<numNiveles; l++) {
		pos = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				actualizarEta1MaximaNivelGPU<<<blockGridEstNivel[l][i], threadBlockEst, 0, streams[i&nstreams]>>>(
					d_datosVolumenesNivel_1[l]+pos, d_eta1MaximaNivel[l]+pos, nvx, nvy, epsilon_h);
				pos += (nvx + 4)*(nvy + 4);
			}
		}
	}
}

// MODULO DE VELOCIDAD MAXIMA

__global__ void inicializarModuloVelocidadMaximaNivelGPU(double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
					double *d_velocidad_maxima, int num_volx, int num_voly, double epsilon_h)
{
	double h, ux, uy, u;
	double maxheps, factor;
	double2 q;
	int pos, pos_vel;
	int pos_x_hebra, pos_y_hebra;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_EST + threadIdx.x;
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_EST + threadIdx.y;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra < num_voly)) {
		pos = (pos_y_hebra+2)*(num_volx + 4) + pos_x_hebra+2;
		pos_vel = pos_y_hebra*num_volx + pos_x_hebra;

		h = d_datosVolumenes_1[pos].x;
		q = d_datosVolumenes_2[pos];
		if (h < epsilon_h) {
			maxheps = epsilon_h;  // maxheps = max(h,epsilon_h)
			factor = (M_SQRT2*h / sqrt(h*h*h*h + maxheps*maxheps*maxheps*maxheps));
		}
		else {
			factor = 1.0/h;
		}
		ux = factor*q.x;
		uy = factor*q.y;
		u = sqrt(ux*ux + uy*uy);
		d_velocidad_maxima[pos_vel] = u;
	}
}

__global__ void actualizarModuloVelocidadMaximaNivelGPU(double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
					double *d_velocidad_maxima, int num_volx, int num_voly, double epsilon_h)
{
	double h, ux, uy, u;
	double val;
	double maxheps, factor;
	double2 q;
	int pos, pos_vel;
	int pos_x_hebra, pos_y_hebra;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_EST + threadIdx.x;
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_EST + threadIdx.y;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra < num_voly)) {
		pos = (pos_y_hebra+2)*(num_volx + 4) + pos_x_hebra+2;
		pos_vel = pos_y_hebra*num_volx + pos_x_hebra;

		h = d_datosVolumenes_1[pos].x;
		if (h > EPSILON) {
			q = d_datosVolumenes_2[pos];
			u = d_velocidad_maxima[pos_vel];
			if (h < epsilon_h) {
				maxheps = epsilon_h;  // maxheps = max(h,epsilon_h)
				factor = (M_SQRT2*h / sqrt(h*h*h*h + maxheps*maxheps*maxheps*maxheps));
			}
			else {
				factor = 1.0/h;
			}
			ux = factor*q.x;
			uy = factor*q.y;
			val = sqrt(ux*ux + uy*uy);
			if (val > u)
				d_velocidad_maxima[pos_vel] = val;
		}
	}
}

void inicializarModuloVelocidadMaxima(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
			double2 **d_datosVolumenesNivel_1, double2 **d_datosVolumenesNivel_2, double **d_moduloVelocidadMaximaNivel,
			int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numSubmallasNivel, double epsilon_h,
			dim3 blockGridEstNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], dim3 threadBlockEst,
			cudaStream_t *streams, int nstreams)
{
	int i, l, pos;
	int nvx, nvy;

	for (l=0; l<numNiveles; l++) {
		pos = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				inicializarModuloVelocidadMaximaNivelGPU<<<blockGridEstNivel[l][i], threadBlockEst, 0, streams[i&nstreams]>>>(
					d_datosVolumenesNivel_1[l]+pos, d_datosVolumenesNivel_2[l]+pos, d_moduloVelocidadMaximaNivel[l]+pos,
					nvx, nvy, epsilon_h);
				pos += (nvx + 4)*(nvy + 4);
			}
		}
	}
}

void actualizarModuloVelocidadMaxima(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
			double2 **d_datosVolumenesNivel_1, double2 **d_datosVolumenesNivel_2, double **d_moduloVelocidadMaximaNivel,
			int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numSubmallasNivel, double epsilon_h,
			dim3 blockGridEstNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], dim3 threadBlockEst,
			cudaStream_t *streams, int nstreams)
{
	int i, l, pos;
	int nvx, nvy;

	for (l=0; l<numNiveles; l++) {
		pos = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				actualizarModuloVelocidadMaximaNivelGPU<<<blockGridEstNivel[l][i], threadBlockEst, 0, streams[i&nstreams]>>>(
					d_datosVolumenesNivel_1[l]+pos, d_datosVolumenesNivel_2[l]+pos, d_moduloVelocidadMaximaNivel[l]+pos,
					nvx, nvy, epsilon_h);
				pos += (nvx + 4)*(nvy + 4);
			}
		}
	}
}

// MODULO DE CAUDAL MAXIMO

__global__ void inicializarModuloCaudalMaximoNivelGPU(double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
					double *d_caudal_maximo, int num_volx, int num_voly)
{
	double caudal;
	double2 q;
	int pos, pos_caudal;
	int pos_x_hebra, pos_y_hebra;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_EST + threadIdx.x;
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_EST + threadIdx.y;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra < num_voly)) {
		pos = (pos_y_hebra+2)*(num_volx + 4) + pos_x_hebra+2;
		pos_caudal = pos_y_hebra*num_volx + pos_x_hebra;

		q = d_datosVolumenes_2[pos];
		caudal = sqrt(q.x*q.x + q.y*q.y);
		d_caudal_maximo[pos_caudal] = caudal;
	}
}

__global__ void actualizarModuloCaudalMaximoNivelGPU(double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
					double *d_caudal_maximo, int num_volx, int num_voly)
{
	double h, caudal;
	double val;
	double2 q;
	int pos, pos_caudal;
	int pos_x_hebra, pos_y_hebra;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_EST + threadIdx.x;
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_EST + threadIdx.y;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra < num_voly)) {
		pos = (pos_y_hebra+2)*(num_volx + 4) + pos_x_hebra+2;
		pos_caudal = pos_y_hebra*num_volx + pos_x_hebra;

		h = d_datosVolumenes_1[pos].x;
		if (h > EPSILON) {
			q = d_datosVolumenes_2[pos];
			caudal = d_caudal_maximo[pos_caudal];
			val = sqrt(q.x*q.x + q.y*q.y);
			if (val > caudal)
				d_caudal_maximo[pos_caudal] = val;
		}
	}
}

void inicializarModuloCaudalMaximo(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
			double2 **d_datosVolumenesNivel_1, double2 **d_datosVolumenesNivel_2, double **d_moduloCaudalMaximoNivel,
			int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numSubmallasNivel,
			dim3 blockGridEstNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], dim3 threadBlockEst,
			cudaStream_t *streams, int nstreams)
{
	int i, l, pos;
	int nvx, nvy;

	for (l=0; l<numNiveles; l++) {
		pos = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				inicializarModuloCaudalMaximoNivelGPU<<<blockGridEstNivel[l][i], threadBlockEst, 0, streams[i&nstreams]>>>(
					d_datosVolumenesNivel_1[l]+pos, d_datosVolumenesNivel_2[l]+pos, d_moduloCaudalMaximoNivel[l]+pos, nvx, nvy);
				pos += (nvx + 4)*(nvy + 4);
			}
		}
	}
}

void actualizarModuloCaudalMaximo(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
			double2 **d_datosVolumenesNivel_1, double2 **d_datosVolumenesNivel_2, double **d_moduloCaudalMaximoNivel,
			int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numSubmallasNivel,
			dim3 blockGridEstNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], dim3 threadBlockEst,
			cudaStream_t *streams, int nstreams)
{
	int i, l, pos;
	int nvx, nvy;

	for (l=0; l<numNiveles; l++) {
		pos = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				actualizarModuloCaudalMaximoNivelGPU<<<blockGridEstNivel[l][i], threadBlockEst, 0, streams[i&nstreams]>>>(
					d_datosVolumenesNivel_1[l]+pos, d_datosVolumenesNivel_2[l]+pos, d_moduloCaudalMaximoNivel[l]+pos, nvx, nvy);
				pos += (nvx + 4)*(nvy + 4);
			}
		}
	}
}

// FLUJO DE MOMENTO

__global__ void inicializarFlujoMomentoMaximoNivelGPU(double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
					double *d_flujo_maximo, int num_volx, int num_voly, double epsilon_h)
{
	double h, u, v;
	double flujo;
	double maxheps, factor;
	double2 q;
	int pos, pos_flujo;
	int pos_x_hebra, pos_y_hebra;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_EST + threadIdx.x;
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_EST + threadIdx.y;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra < num_voly)) {
		pos = (pos_y_hebra+2)*(num_volx + 4) + pos_x_hebra+2;
		pos_flujo = pos_y_hebra*num_volx + pos_x_hebra;

		h = d_datosVolumenes_1[pos].x;
		q = d_datosVolumenes_2[pos];
		if (h < epsilon_h) {
			maxheps = epsilon_h;  // maxheps = max(h,epsilon_h)
			factor = (M_SQRT2*h / sqrt(h*h*h*h + maxheps*maxheps*maxheps*maxheps));
		}
		else {
			factor = 1.0/h;
		}
		u = factor*q.x;
		v = factor*q.y;
		flujo = q.x*u + q.y*v;
		d_flujo_maximo[pos_flujo] = flujo;
	}
}

__global__ void actualizarFlujoMomentoMaximoNivelGPU(double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
					double *d_flujo_maximo, int num_volx, int num_voly, double epsilon_h)
{
	double h, u, v;
	double flujo, val;
	double maxheps, factor;
	double2 q;
	int pos, pos_flujo;
	int pos_x_hebra, pos_y_hebra;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_EST + threadIdx.x;
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_EST + threadIdx.y;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra < num_voly)) {
		pos = (pos_y_hebra+2)*(num_volx + 4) + pos_x_hebra+2;
		pos_flujo = pos_y_hebra*num_volx + pos_x_hebra;

		h = d_datosVolumenes_1[pos].x;
		q = d_datosVolumenes_2[pos];
		if (h > EPSILON) {
			flujo = d_flujo_maximo[pos_flujo];
			if (h < epsilon_h) {
				maxheps = epsilon_h;  // maxheps = max(h,epsilon_h)
				factor = (M_SQRT2*h / sqrt(h*h*h*h + maxheps*maxheps*maxheps*maxheps));
			}
			else {
				factor = 1.0/h;
			}
			u = factor*q.x;
			v = factor*q.y;
			val = q.x*u + q.y*v;
			if (val > flujo)
				d_flujo_maximo[pos_flujo] = val;
		}
	}
}

void inicializarFlujoMomentoMaximo(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
			double2 **d_datosVolumenesNivel_1, double2 **d_datosVolumenesNivel_2, double **d_flujoMomentoMaximoNivel,
			int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numSubmallasNivel, double epsilon_h,
			dim3 blockGridEstNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], dim3 threadBlockEst,
			cudaStream_t *streams, int nstreams)
{
	int i, l, pos;
	int nvx, nvy;

	for (l=0; l<numNiveles; l++) {
		pos = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				inicializarFlujoMomentoMaximoNivelGPU<<<blockGridEstNivel[l][i], threadBlockEst, 0, streams[i&nstreams]>>>(
					d_datosVolumenesNivel_1[l]+pos, d_datosVolumenesNivel_2[l]+pos, d_flujoMomentoMaximoNivel[l]+pos,
					nvx, nvy, epsilon_h);
				pos += (nvx + 4)*(nvy + 4);
			}
		}
	}
}

void actualizarFlujoMomentoMaximo(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
			double2 **d_datosVolumenesNivel_1, double2 **d_datosVolumenesNivel_2, double **d_flujoMomentoMaximoNivel,
			int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numSubmallasNivel, double epsilon_h,
			dim3 blockGridEstNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], dim3 threadBlockEst,
			cudaStream_t *streams, int nstreams)
{
	int i, l, pos;
	int nvx, nvy;

	for (l=0; l<numNiveles; l++) {
		pos = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				actualizarFlujoMomentoMaximoNivelGPU<<<blockGridEstNivel[l][i], threadBlockEst, 0, streams[i&nstreams]>>>(
					d_datosVolumenesNivel_1[l]+pos, d_datosVolumenesNivel_2[l]+pos, d_flujoMomentoMaximoNivel[l]+pos,
					nvx, nvy, epsilon_h);
				pos += (nvx + 4)*(nvy + 4);
			}
		}
	}
}

// TIEMPOS DE LLEGADA

__global__ void inicializarTiemposLlegadaNivelGPU(double *d_tiempos_llegada, int num_volx, int num_voly)
{
	int pos, pos_x_hebra, pos_y_hebra;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_EST + threadIdx.x;
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_EST + threadIdx.y;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra < num_voly)) {
		pos = pos_y_hebra*num_volx + pos_x_hebra;
		d_tiempos_llegada[pos] = -1.0;
	}
}

__global__ void actualizarTiemposLlegadaNivelGPU(double2 *d_datosVolumenes_1, double *d_tiempos_llegada,
				double *d_eta1_inicial, int num_volx, int num_voly, double tiempo_act, double epsilon_h)
{
	double2 W;
	double eta_act, eta_ini, t;
	int pos, pos2;
	int pos_x_hebra, pos_y_hebra;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_EST + threadIdx.x;
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_EST + threadIdx.y;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra < num_voly)) {
		pos = (pos_y_hebra+2)*(num_volx + 4) + pos_x_hebra+2;
		pos2 = pos_y_hebra*num_volx + pos_x_hebra;

		t = d_tiempos_llegada[pos2];
		eta_ini = d_eta1_inicial[pos2];
		W = d_datosVolumenes_1[pos];
		eta_act = W.x - W.y;
		if ((t < 0.0) && (fabs(eta_act - eta_ini) > epsilon_h) && (W.x > epsilon_h))
			d_tiempos_llegada[pos2] = tiempo_act;
	}
}

void inicializarTiemposLlegada(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
			double **d_tiemposLlegadaNivel, int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
			int *numSubmallasNivel, dim3 blockGridEstNivel[MAX_LEVELS][MAX_GRIDS_LEVEL],
			dim3 threadBlockEst, cudaStream_t *streams, int nstreams)
{
	int i, l, pos;
	int nvx, nvy;

	for (l=0; l<numNiveles; l++) {
		pos = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				inicializarTiemposLlegadaNivelGPU<<<blockGridEstNivel[l][i], threadBlockEst, 0, streams[i&nstreams]>>>(
					d_tiemposLlegadaNivel[l]+pos, nvx, nvy);
				pos += (nvx + 4)*(nvy + 4);
			}
		}
	}
}

void actualizarTiemposLlegada(int numNiveles, TDatosClusterCPU datosClusterCPU[MAX_LEVELS][MAX_GRIDS_LEVEL],
			double2 **d_datosVolumenesNivel_1, double **d_tiemposLlegadaNivel, double **d_eta1InicialNivel,
			int4 submallasNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], int *numSubmallasNivel, double tiempo_act,
			double epsilon_h, dim3 blockGridEstNivel[MAX_LEVELS][MAX_GRIDS_LEVEL], dim3 threadBlockEst,
			cudaStream_t *streams, int nstreams)
{
	int i, l, pos;
	int nvx, nvy;

	for (l=0; l<numNiveles; l++) {
		pos = 0;
		for (i=0; i<numSubmallasNivel[l]; i++) {
			if (datosClusterCPU[l][i].iniy != -1) {
				nvx = datosClusterCPU[l][i].numVolx;
				nvy = datosClusterCPU[l][i].numVoly;
				actualizarTiemposLlegadaNivelGPU<<<blockGridEstNivel[l][i], threadBlockEst, 0, streams[i&nstreams]>>>(
					d_datosVolumenesNivel_1[l]+pos, d_tiemposLlegadaNivel[l]+pos, d_eta1InicialNivel[l]+pos,
					nvx, nvy, tiempo_act, epsilon_h);
				pos += (nvx + 4)*(nvy + 4);
			}
		}
	}
}

#endif
