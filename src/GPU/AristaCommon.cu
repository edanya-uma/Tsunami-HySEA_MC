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

#ifndef _ARISTA_COMMON_H_
#define _ARISTA_COMMON_H_

#include <stdio.h>
#include "Matriz.cu"

/****************************/
/* Procesamiento de aristas */
/****************************/

__device__ double atomicAdd2(double *address, double val)
{
	unsigned long long int *address_as_ull = (unsigned long long int *) address;
	unsigned long long int old = *address_as_ull, assumed;

	do {
		assumed = old;
		old = atomicCAS(address_as_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
	} while (assumed != old);

	return __longlong_as_double(old);
}

__device__ double limitador(double p0m, double p0, double p1, double p1p, double S)
{
	double chi;
	double vs;
	double c0,c1;
	double aux;

	c0 = fabs(p1-p0);
	c1 = fabs((p1p-p1)*(S<0.0) + (p0-p0m)*(S>0.0) + 0.5*(p1p-p0m)*(S==0.0));
   
	if (c0 < EPSILON)
		chi = 1.0;
	else {
		aux = fabs((c1-c0)/(c1+c0));
		c1 = 0.5*(c1+c0)*(1.0-aux*aux*aux);
		vs = c1/c0*(c0>c1) + (c0/c1)*(c1>=c0);
		chi = vs*(1.0+vs)/(1.0+vs*vs);
	}

	return chi;
}

__device__ double limitador_monotono(double p0m, double p0, double p1, double p1p, double S)
{
	double chi;
	double vs;
	double c0,c1;
	double aux,sg;

	c0 = p1-p0;
	c1 = (p1p-p1)*(S<0.0) + (p0-p0m)*(S>0.0) + 0.5*(p1p-p0m)*(S==0.0);
	sg = 1.0*(c0*c1>=0.0);
	c0 = fabs(c0);
	c1 = fabs(c1);
   
	if (c0 < EPSILON)
		chi = 1.0;
	else {
		aux = fabs((c1-c0)/(c1+c0));
		c1 = 0.5*(c1+c0)*(1.0-aux*aux*aux);
		vs = c1/c0*(c0>c1) + (c0/c1)*(c1>=c0);
		chi = sg*vs*(1.0+vs)/(1.0+vs*vs);
	}

	return chi;
}

__device__ void tratamientoSecoMojado(double h0, double h1, double eta0, double eta1, double H0, double H1,
				double epsilon_h, double *q0n, double *q1n)
{
	if ((h0 < epsilon_h) && (-eta1 > H0))
		*q1n = 0.0;
	if ((h1 < epsilon_h) && (-eta0 > H1))
		*q0n = 0.0;
}

__device__ void positividad(double h0, double h1, double delta_T, double area0, double area1, double *Fmenos)
{
	double dt0;
	double factor = 0.25;
	double alpha;

	if (*Fmenos > 0.0) {
		dt0 = factor*h0*area0/((*Fmenos) + EPSILON);
	}
	else {
		dt0 = factor*h1*area1/(-(*Fmenos) + EPSILON);
	}
	if (delta_T > dt0) {
		alpha = dt0/(delta_T + EPSILON);
		*Fmenos *= alpha;
	}
}

__device__ void positividad_H(double h0, double h1, double cosPhi0, double cosPhi1, double delta_T,
				double area0, double area1, double *Fmenos)
{
	double dt0;
	double factor = 0.25;
	double alpha;

	if (*Fmenos > 0.0) {
		dt0 = factor*h0*cosPhi0*area0/((*Fmenos) + EPSILON);
	}
	else {
		dt0 = factor*h1*cosPhi1*area1/(-(*Fmenos) + EPSILON);
	}
	if (delta_T > dt0) {
		alpha = dt0/(delta_T + EPSILON);
		*Fmenos *= alpha;
	}
}


/**************************/
/* Correcciones de flujos */
/**************************/

__device__ void escribirCorreccionVol0DesdeNivel0Paso1(double *d_correccionEta, int pos_vol0,
				double Fmenos, double deltaTNivel0, double area0)
{
	double val = deltaTNivel0/area0;

	atomicAdd2(&(d_correccionEta[pos_vol0]), val*Fmenos);
}

__device__ void escribirCorreccionVol1DesdeNivel0Paso1(double *d_correccionEta, int pos_vol1,
				double Fmas, double deltaTNivel0, double area1)
{
	double val = deltaTNivel0/area1;

	atomicAdd2(&(d_correccionEta[pos_vol1]), val*Fmas);
}

__device__ void escribirCorreccionVol0DesdeNivel0Paso2(double2 *d_correccion_2, int pos_vol0,
				TVec2 *Fmenos2, double deltaTNivel0, double area0)
{
	double val = deltaTNivel0/area0;

	atomicAdd2(&(d_correccion_2[pos_vol0].x), val*Fmenos2->x);
	atomicAdd2(&(d_correccion_2[pos_vol0].y), val*Fmenos2->y);
}

__device__ void escribirCorreccionVol1DesdeNivel0Paso2(double2 *d_correccion_2, int pos_vol1,
				TVec2 *Fmas2, double deltaTNivel0, double area1)
{
	double val = deltaTNivel0/area1;

	atomicAdd2(&(d_correccion_2[pos_vol1].x), val*Fmas2->x);
	atomicAdd2(&(d_correccion_2[pos_vol1].y), val*Fmas2->y);
}

__device__ void escribirCorreccionDesdeNivel1Paso1(double *d_correccionEta, int pos_vol1, double Fmas,
												double deltaTNivel1, double area1Nivel0)
{
	double val = deltaTNivel1/area1Nivel0;

	atomicAdd2(&(d_correccionEta[pos_vol1]), -val*Fmas);
}

__device__ void escribirCorreccionDesdeNivel1Paso2(double2 *d_correccion_2, int pos_vol1, TVec2 *Fmas2,
												double deltaTNivel1, double area1Nivel0)
{
	double val = deltaTNivel1/area1Nivel0;

	atomicAdd2(&(d_correccion_2[pos_vol1].x), -val*Fmas2->x);
	atomicAdd2(&(d_correccion_2[pos_vol1].y), -val*Fmas2->y);
}

/******************************/
/* Cálculo del deltaT inicial */
/******************************/

__device__ void procesarAristaDeltaTInicial(TVec3 *W0, TVec3 *W1, double H0, double H1, double normal1_x, double normal1_y,
			double longitud, double2 *d_acumulador_2, int pos_vol0, int pos_vol1, double epsilon_h, double cosPhi0)
{
	double h1ij, u1ij_n;
	double max_autovalor;
	double u0n, u1n, maxheps;
	double h0, h1, sqrt_h0, sqrt_h1;
	TVec2 W0_rot, W1_rot;
	double2 acum0, acum1;

	W0_rot.x = W0->x;
	W0_rot.y = W0->y*normal1_x + W0->z*normal1_y;
	W1_rot.x = W1->x;
	W1_rot.y = W1->y*normal1_x + W1->z*normal1_y;

	h0 = W0_rot.x;
	h1 = W1_rot.x;
	h1ij = 0.5*(h0 + h1);

	maxheps = max(h0,epsilon_h);
	u0n = M_SQRT2*h0*W0_rot.y / sqrt(h0*h0*h0*h0 + maxheps*maxheps*maxheps*maxheps);
	maxheps = max(h1,epsilon_h);
	u1n = M_SQRT2*h1*W1_rot.y / sqrt(h1*h1*h1*h1 + maxheps*maxheps*maxheps*maxheps);
	sqrt_h0 = sqrt(h0);
	sqrt_h1 = sqrt(h1);
	u1ij_n = (sqrt_h0*u0n + sqrt_h1*u1n) / (sqrt_h0 + sqrt_h1 + EPSILON);

	max_autovalor = fabs(u1ij_n)+sqrt(h1ij);

	if (max_autovalor < epsilon_h)
		max_autovalor += epsilon_h;

	h0 = longitud*max_autovalor/cosPhi0;
	if (pos_vol0 >= 0) {
		acum0 = d_acumulador_2[pos_vol0];
		acum0.y += h0;
		d_acumulador_2[pos_vol0] = acum0;
	}
	if (pos_vol1 != -1) {
		acum1 = d_acumulador_2[pos_vol1];
		acum1.y += h0;
		d_acumulador_2[pos_vol1] = acum1;
	}
}

// NIVEL 0

__global__ void procesarAristasVerDeltaTInicialNivel0GPU(double2 *d_datosVolumenesNivel0_1, double2 *d_datosVolumenesNivel0_2,
				double2 *d_datosVolumenes_3, int numVolxNivel0, int numVolyNivel0, double borde1, double borde2,
				double *d_altoVolumenesNivel0, double2 *d_acumulador_1, double epsilon_h, int tipo, int id_hebraX,
				bool ultima_hebraX)
{
	double2 datos_vol0, datos_vol1;
	double longitud, cosPhi0;
	double H0, H1;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	TVec3 W0, W1;

	// Multiplicamos pos_x_hebra por 2 porque se procesan aristas alternas
	pos_x_hebra = 2*(blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x);
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y;
	if (tipo == 2) pos_x_hebra++;

	// Comprobamos si la hebra (arista) está dentro de los límites de la malla
	if ((pos_x_hebra <= numVolxNivel0) && (pos_y_hebra < numVolyNivel0)) {
		// Obtenemos los datos de los volúmenes 0 y 1
		longitud = d_altoVolumenesNivel0[pos_y_hebra];
		cosPhi0 = d_datosVolumenes_3[pos_y_hebra+1].y;
		if ((pos_x_hebra == 0) && (id_hebraX == 0)) {
			// Frontera izquierda
			// normal_x = -1.0
			// El volumen 0 de la arista está situado a la derecha de la arista
			pos = (pos_y_hebra+2)*(numVolxNivel0+4) + pos_x_hebra+2;
			datos_vol0 = d_datosVolumenesNivel0_1[pos];
			W0.x = datos_vol0.x;
			H0 = datos_vol0.y;
			datos_vol0 = d_datosVolumenesNivel0_2[pos];
			W0.y = datos_vol0.x;
			W0.z = datos_vol0.y;
			// El volumen 1 es fantasma
			W1.x = W0.x;
			W1.y = W0.y*borde1;
			W1.z = W0.z;

			pos_vol0 = pos_y_hebra*numVolxNivel0;
			procesarAristaDeltaTInicial(&W0, &W1, H0, H0, -1.0, 0.0, longitud,
				d_acumulador_1, pos_vol0, -1, epsilon_h, cosPhi0);
		}
		else {
			// normal_x = 1.0
			// El volumen 0 de la arista está situado a la izquierda de la arista
			pos = (pos_y_hebra+2)*(numVolxNivel0+4) + pos_x_hebra+1;
			datos_vol0 = d_datosVolumenesNivel0_1[pos];
			W0.x = datos_vol0.x;
			H0 = datos_vol0.y;
			datos_vol0 = d_datosVolumenesNivel0_2[pos];
			W0.y = datos_vol0.x;
			W0.z = datos_vol0.y;
			if ((pos_x_hebra == numVolxNivel0) && ultima_hebraX) {
				// Frontera derecha. El volumen 1 es fantasma
				W1.x = W0.x;
				W1.y = W0.y*borde2;
				W1.z = W0.z;

				pos_vol0 = (pos_y_hebra+1)*numVolxNivel0 - 1;
				procesarAristaDeltaTInicial(&W0, &W1, H0, H0, 1.0, 0.0, longitud,
					d_acumulador_1, pos_vol0, -1, epsilon_h, cosPhi0);
			}
			else {
				// Arista interna
				// El volumen 1 de la arista está situado a la derecha de la arista
				pos = (pos_y_hebra+2)*(numVolxNivel0+4) + pos_x_hebra+2;
				datos_vol1 = d_datosVolumenesNivel0_1[pos];
				W1.x = datos_vol1.x;
				H1 = datos_vol1.y;
				datos_vol1 = d_datosVolumenesNivel0_2[pos];
				W1.y = datos_vol1.x;
				W1.z = datos_vol1.y;

				pos_vol0 = pos_y_hebra*numVolxNivel0 + pos_x_hebra - 1;
				pos_vol1 = pos_vol0+1;
				// Evitamos que escriba en posiciones del acumulador que se salen del cluster
				if (pos_x_hebra == 0)
					pos_vol0 = -1;
				else if (pos_x_hebra == numVolxNivel0)
					pos_vol1 = -1;
				procesarAristaDeltaTInicial(&W0, &W1, H0, H1, 1.0, 0.0, longitud,
					d_acumulador_1, pos_vol0, pos_vol1, epsilon_h, cosPhi0);
			}
		}
	}
}

__global__ void procesarAristasHorDeltaTInicialNivel0GPU(double2 *d_datosVolumenesNivel0_1, double2 *d_datosVolumenesNivel0_2,
				int numVolxNivel0, int numVolyNivel0, double borde1, double borde2, double *d_anchoVolumenesNivel0,
				double2 *d_acumulador_1, double epsilon_h, int tipo, int id_hebraY, bool ultima_hebraY)
{
	double2 datos_vol0, datos_vol1;
	double H0, H1;
	double longitud;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	TVec3 W0, W1;

	// Multiplicamos pos_y_hebra por 2 porque se procesan aristas alternas
	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x;
	pos_y_hebra = 2*(blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y);
	if (tipo == 2) pos_y_hebra++;

	if ((pos_x_hebra < numVolxNivel0) && (pos_y_hebra <= numVolyNivel0)) {
		longitud = d_anchoVolumenesNivel0[pos_y_hebra];
		// Obtenemos los datos de los volúmenes 0 y 1
		if ((pos_y_hebra == 0) && (id_hebraY == 0)) {
			// Frontera superior
			// normal_y = -1.0
			// El volumen 0 de la arista está situado debajo de la arista
			pos = (pos_y_hebra+2)*(numVolxNivel0+4) + pos_x_hebra+2;
			datos_vol0 = d_datosVolumenesNivel0_1[pos];
			W0.x = datos_vol0.x;
			H0 = datos_vol0.y;
			datos_vol0 = d_datosVolumenesNivel0_2[pos];
			W0.y = datos_vol0.x;
			W0.z = datos_vol0.y;
			// El volumen 1 es fantasma
			W1.x = W0.x;
			W1.y = W0.y;
			W1.z = W0.z*borde1;

			procesarAristaDeltaTInicial(&W0, &W1, H0, H0, 0.0, -1.0, longitud,
				d_acumulador_1, pos_x_hebra, -1, epsilon_h, 1.0);
		}
		else {
			// normal_y = 1.0
			// El volumen 0 de la arista está situado arriba de la arista
			pos = (pos_y_hebra+1)*(numVolxNivel0+4) + pos_x_hebra+2;  // (pos_y_hebra-1)+2
			datos_vol0 = d_datosVolumenesNivel0_1[pos];
			W0.x = datos_vol0.x;
			H0 = datos_vol0.y;
			datos_vol0 = d_datosVolumenesNivel0_2[pos];
			W0.y = datos_vol0.x;
			W0.z = datos_vol0.y;
			if ((pos_y_hebra == numVolyNivel0) && ultima_hebraY) {
				// Frontera inferior. El volumen 1 es fantasma
				W1.x = W0.x;
				W1.y = W0.y;
				W1.z = W0.z*borde2;

				pos_vol0 = (pos_y_hebra-1)*numVolxNivel0 + pos_x_hebra;
				procesarAristaDeltaTInicial(&W0, &W1, H0, H0, 0.0, 1.0, longitud,
					d_acumulador_1, pos_vol0, -1, epsilon_h, 1.0);
			}
			else {
				// Arista interna
				// El volumen 1 de la arista está situado debajo de la arista
				pos = (pos_y_hebra+2)*(numVolxNivel0+4) + pos_x_hebra+2;
				datos_vol1 = d_datosVolumenesNivel0_1[pos];
				W1.x = datos_vol1.x;
				H1 = datos_vol1.y;
				datos_vol1 = d_datosVolumenesNivel0_2[pos];
				W1.y = datos_vol1.x;
				W1.z = datos_vol1.y;

				pos_vol1 = pos_y_hebra*numVolxNivel0 + pos_x_hebra;
				pos_vol0 = pos_vol1 - numVolxNivel0;
				procesarAristaDeltaTInicial(&W0, &W1, H0, H1, 0.0, 1.0, longitud,
					d_acumulador_1, pos_vol0, pos_vol1, epsilon_h, 1.0);
			}
		}
	}
}

// NIVEL 1

__global__ void procesarAristasVerDeltaTInicialNivel1GPU(double2 *d_datosVolumenesNivel1_1, double2 *d_datosVolumenesNivel1_2,
				double2 *d_datosVolumenes_3, int numVolxNivel1, int numVolyNivel1, int inix,
				double *d_altoVolumenesNivel1, double2 *d_acumulador_1, double epsilon_h, int tipo)
{
	double2 datos_vol;
	double longitud, cosPhi0;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	double normal1_x;
	int front;
	TVec3 W0, W1, vaux;
	double H0, H1, Haux;

	pos_x_hebra = 2*(blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x);
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y;
	if (tipo == 2) pos_x_hebra++;

	if ((pos_x_hebra <= numVolxNivel1) && (pos_y_hebra < numVolyNivel1)) {
		pos_vol0 = pos_y_hebra*numVolxNivel1 + pos_x_hebra-1;
		pos_vol1 = pos_vol0 + 1;
		longitud = d_altoVolumenesNivel1[pos_y_hebra];
		cosPhi0 = d_datosVolumenes_3[pos_y_hebra+1].y;
		front = 0;
		normal1_x = 1.0;

		pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra+1;
		datos_vol = d_datosVolumenesNivel1_1[pos];
		W0.x = datos_vol.x;
		H0 = datos_vol.y;
		datos_vol = d_datosVolumenesNivel1_2[pos];
		W0.y = datos_vol.x;
		W0.z = datos_vol.y;
		if ((pos_x_hebra == 0) && (inix == 0)) {
			// Frontera izquierda
			pos_vol0 = pos_y_hebra*numVolxNivel1;
			pos_vol1 = -1;
			front = 1;
			normal1_x = -1.0;
		}

		pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenesNivel1_1[pos];
		W1.x = datos_vol.x;
		H1 = datos_vol.y;
		datos_vol = d_datosVolumenesNivel1_2[pos];
		W1.y = datos_vol.x;
		W1.z = datos_vol.y;
		if (front == 1) {
			// Frontera izquierda.
			// Intercambiamos W0 por W1
			v_copy3(&W0, &vaux);  v_copy3(&W1, &W0);   v_copy3(&vaux, &W1);
			Haux = H0;  H0 = H1;   H1 = Haux;
		}
		// Evitamos que escriba en posiciones del acumulador que se salen del cluster
		if ((pos_x_hebra == 0) && (inix != 0))
			pos_vol0 = -1;
		else if (pos_x_hebra == numVolxNivel1)
			pos_vol1 = -1;

		procesarAristaDeltaTInicial(&W0, &W1, H0, H1, normal1_x, 0.0, longitud,
			d_acumulador_1, pos_vol0, pos_vol1, epsilon_h, cosPhi0);
	}
}

__global__ void procesarAristasHorDeltaTInicialNivel1GPU(double2 *d_datosVolumenesNivel1_1, double2 *d_datosVolumenesNivel1_2,
				int numVolxNivel1, int numVolyNivel1, int inix, int iniy, double *d_anchoVolumenesNivel1,
				double2 *d_acumulador_1, double epsilon_h, int tipo)
{
	double2 datos_vol;
	double longitud;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_vol0, pos_vol1;
	double normal1_y;
	int front;
	TVec3 W0, W1, vaux;
	double H0, H1, Haux;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_ARI + threadIdx.x;
	pos_y_hebra = 2*(blockIdx.y*NUM_HEBRAS_ALTO_ARI + threadIdx.y);
	if (tipo == 2) pos_y_hebra++;

	if ((pos_x_hebra < numVolxNivel1) && (pos_y_hebra <= numVolyNivel1)) {
		pos_vol0 = (pos_y_hebra-1)*numVolxNivel1 + pos_x_hebra;
		pos_vol1 = pos_vol0 + numVolxNivel1;
		longitud = d_anchoVolumenesNivel1[pos_y_hebra];
		front = 0;
		normal1_y = 1.0;

		pos = (pos_y_hebra+1)*(numVolxNivel1+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenesNivel1_1[pos];
		W0.x = datos_vol.x;
		H0 = datos_vol.y;
		datos_vol = d_datosVolumenesNivel1_2[pos];
		W0.y = datos_vol.x;
		W0.z = datos_vol.y;
		if ((pos_y_hebra == 0) && (iniy == 0)) {
			// Frontera superior
			pos_vol0 = pos_x_hebra;
			pos_vol1 = -1;
			front = 1;
			normal1_y = -1.0;
		}

		pos = (pos_y_hebra+2)*(numVolxNivel1+4) + pos_x_hebra+2;
		datos_vol = d_datosVolumenesNivel1_1[pos];
		W1.x = datos_vol.x;
		H1 = datos_vol.y;
		datos_vol = d_datosVolumenesNivel1_2[pos];
		W1.y = datos_vol.x;
		W1.z = datos_vol.y;
		if (pos_y_hebra == numVolyNivel1) {
			// Frontera inferior
			pos_vol1 = -1;
		}
		if (front == 1) {
			// Frontera superior.
			// Intercambiamos W0 por W1
			v_copy3(&W0, &vaux);  v_copy3(&W1, &W0);   v_copy3(&vaux, &W1);
			Haux = H0;  H0 = H1;   H1 = Haux;
		}

		procesarAristaDeltaTInicial(&W0, &W1, H0, H1, 0.0, normal1_y, longitud,
			d_acumulador_1, pos_vol0, pos_vol1, epsilon_h, 1.0);
	}
}

#endif
