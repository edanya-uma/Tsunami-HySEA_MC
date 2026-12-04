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

#ifndef _VOLUMEN_KERNEL_H_
#define _VOLUMEN_KERNEL_H_

#include <stdio.h>
#include "Constantes.hxx"

#if (INGV == 1)

/*************/
/* Gaussiana */
/*************/

__device__ double geodistance(double lon1, double lat1, double lon2, double lat2, double grad2rad)
{
	double lo1, lo2, la1, la2;
	double val, dist;

	lo1 = lon1*grad2rad;
	la1 = lat1*grad2rad;
	lo2 = lon2*grad2rad;
	la2 = lat2*grad2rad;

	val = sin(la1)*sin(la2) + cos(la1)*cos(la2)*cos(lo2-lo1);
	dist = 1e-3*EARTH_RADIUS*acos(val);

	return dist;
}

__global__ void aplicarGaussianaGPU(double2 *d_datosVolumenes_1, int num_volx, int num_voly, double lon_ini,
				double lon_fin, double lat_ini, double lat_fin, double lonGauss, double latGauss, double heightGauss,
				double sigmaGauss, double H)
{
	double grad2rad = M_PI/180.0;
	double LON_P, LAT_P;
	double inc, dist, eta;
	int pos, pos_x_hebra, pos_y_hebra;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_EST + threadIdx.x;
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_EST + threadIdx.y;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra < num_voly)) {
		pos = (pos_y_hebra+2)*(num_volx+4) + pos_x_hebra+2;

		// Obtenemos longitud y latitud del punto asociado a la hebra
		inc = (lon_fin - lon_ini)/(num_volx-1);
		LON_P = lon_ini + pos_x_hebra*inc;
		inc = (lat_fin - lat_ini)/(num_voly-1);
		LAT_P = lat_ini + pos_y_hebra*inc;

		dist = geodistance(LON_P, LAT_P, lonGauss, latGauss, grad2rad);
		eta = dist/sigmaGauss;
		eta = heightGauss*exp(-0.5*eta*eta);

		// Aplicamos la gaussiana al agua
		d_datosVolumenes_1[pos].x += eta/H;
	}
}

#endif

/****************/
/* Sponge layer */
/****************/

__device__ void spongeLayerPaso1(double *h, double dist, double ls, double h0)
{
	double co, val;

	val = dist/ls;
	co = 0.9*val*val;
	*h -= co*((*h)-h0);
	*h *= (*h >= 0);
}

__device__ void spongeLayerPaso2(double *q, double dist, double ls, double h0, double v0)
{
	double co, val;

	val = dist/ls;
	co = 0.9*val*val;
	*q -= co*((*q)-h0*v0);
}

/**********/
/* DeltaT */
/**********/

// Esta función también sirve para el nivel 1
__global__ void obtenerDeltaTVolumenesGPU(double2 *d_datosVolumenesNivel0_3, double2 *d_acumulador_1,
				double *d_deltaTVolumenes, int numVolxNivel0, int numVolyNivel0, float CFL)
{
	double deltaT, area, paso;
	int pos, pos_x_hebra, pos_y_hebra;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_EST + threadIdx.x;
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_EST + threadIdx.y;

	if ((pos_x_hebra < numVolxNivel0) && (pos_y_hebra < numVolyNivel0)) {
		pos = pos_y_hebra*numVolxNivel0 + pos_x_hebra;
		deltaT = d_acumulador_1[pos].y;
		area = d_datosVolumenesNivel0_3[pos_y_hebra+1].x;
		paso = ((deltaT < EPSILON) ? 1e30 : (2.0*CFL*area)/deltaT);
		d_deltaTVolumenes[pos] = paso;
	}
}

/*******************/
/* Estado y deltaT */
/*******************/

__device__ void disImplicita(double2 Want1, double2 Want2, double2 *acum1, double2 *acum2,
							double delta_T, double mf0, double epsilon_h)
{
	double h1, h1m;
	double u1x, u1y;
	double u1, val, maxheps;

	h1 = acum1->x;
	maxheps = max(h1,epsilon_h);
	h1m = sqrt(h1*h1*h1*h1 + maxheps*maxheps*maxheps*maxheps);
	val = M_SQRT2*h1/h1m;
	u1x = acum2->x*val;
	u1y = acum2->y*val;
	maxheps = max(Want1.x,epsilon_h);
	u1 = M_SQRT2*sqrt(Want2.x*Want2.x + Want2.y*Want2.y)*Want1.x/sqrt(Want1.x*Want1.x*Want1.x*Want1.x + maxheps*maxheps*maxheps*maxheps);

	if (h1 > 0.0)  {
		double c1 = delta_T*mf0*fabs(u1) / (pow(h1,4.0/3.0) + EPSILON);
		val = h1/(1.0+c1);
		acum2->x = u1x*val;
		acum2->y = u1y*val;
	}
}

__device__ void filtroEstado(double2 *acum1, double2 *acum2, double vmax, double delta_T, double epsilon_h)
{
	double aux, aux0;
	double h, hm;
	double ux, uy, u;
	double factor, maxheps;

	factor = acum1->x/epsilon_h;
	aux0 = 1.0/(factor*factor*factor*factor + EPSILON);
	aux = exp(-delta_T*aux0);
	acum2->x *= aux;
	acum2->y *= aux;
	if (vmax > 0.0) {
		h = acum1->x;
		maxheps = max(h,epsilon_h);
		hm = sqrt(h*h*h*h + maxheps*maxheps*maxheps*maxheps);
		factor = M_SQRT2*h/hm;
		ux = acum2->x*factor;
		uy = acum2->y*factor;
		u = sqrt(ux*ux + uy*uy);
		if (u > vmax) {
			ux *= vmax/u;  
			uy *= vmax/u;
		}
		acum2->x = ux*h;
		acum2->y = uy*h;
	}
}

// PASO 1

// El nuevo estado se escribe en d_datosVolumenesNivel0Sig_1
__global__ void obtenerEstadosPaso1NivelGPU(double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_3, double *d_anchoVolumenes,
				double *d_altoVolumenes, double2 *d_acumulador_1, double2 *d_datosVolumenesNivel0Sig_1, int num_volx,
				int num_voly, double delta_T, double Hmin, int2 iniGlobalSubmalla, int ratio_acumulado, int inixSubmallaCluster,
				int iniySubmallaCluster, int tam_spongeSup, int tam_spongeInf, int tam_spongeIzq, int tam_spongeDer,
				double sea_level, int numVolxTotalNivel0, int numVolyTotalNivel0)
{
	double2 W1, acum1;
	double val, area;
	int pos, pos_datos;
	int pos_x_hebra, pos_y_hebra;
	// Variables del sponge layer
	double dist, dx, dy;
	double h0_sponge;
	int pos_global;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_EST + threadIdx.x;
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_EST + threadIdx.y;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra < num_voly)) {
		pos = pos_y_hebra*num_volx + pos_x_hebra;
		area = d_datosVolumenes_3[pos_y_hebra+1].x;
		val = delta_T / area;
		acum1 = d_acumulador_1[pos];

		// Actualizamos h
		pos_datos = (pos_y_hebra+2)*(num_volx+4) + pos_x_hebra+2;
		W1 = d_datosVolumenes_1[pos_datos];
		acum1.x = W1.x + val*acum1.x;
		acum1.y = W1.y;
		acum1.x *= (acum1.x > 0.0);
		// Inicio sponge layer
		h0_sponge = max(W1.y+Hmin+sea_level, 0.0);
		if (tam_spongeIzq > 0) {
			tam_spongeIzq *= ratio_acumulado;
			pos_global = iniGlobalSubmalla.x+inixSubmallaCluster+pos_x_hebra;
			if (pos_global < tam_spongeIzq) {
				dx = d_anchoVolumenes[pos_y_hebra];
				dist = (tam_spongeIzq-pos_global-0.5)*dx;
				spongeLayerPaso1(&(acum1.x), dist, dx*tam_spongeIzq, h0_sponge);
			}
		}
		if (tam_spongeDer > 0) {
			tam_spongeDer *= ratio_acumulado;
			numVolxTotalNivel0 *= ratio_acumulado;
			pos_global = iniGlobalSubmalla.x+inixSubmallaCluster+pos_x_hebra;
			if (pos_global >= numVolxTotalNivel0-tam_spongeDer) {
				dx = d_anchoVolumenes[pos_y_hebra];
				dist = (pos_global-(numVolxTotalNivel0-1-tam_spongeDer)-0.5)*dx;
				spongeLayerPaso1(&(acum1.x), dist, dx*tam_spongeDer, h0_sponge);
			}
		}
		if (tam_spongeSup > 0) {
			tam_spongeSup *= ratio_acumulado;
			pos_global = iniGlobalSubmalla.y+iniySubmallaCluster+pos_y_hebra;
			if (pos_global < tam_spongeSup) {
				dy = d_altoVolumenes[pos_y_hebra];
				dist = (tam_spongeSup-pos_global-0.5)*dy;
				spongeLayerPaso1(&(acum1.x), dist, dy*tam_spongeSup, h0_sponge);
			}
		}
		if (tam_spongeInf > 0) {
			tam_spongeInf *= ratio_acumulado;
			numVolyTotalNivel0 *= ratio_acumulado;
			pos_global = iniGlobalSubmalla.y+iniySubmallaCluster+pos_y_hebra;
			if (pos_global >= numVolyTotalNivel0-tam_spongeInf) {
				dy = d_altoVolumenes[pos_y_hebra];
				dist = (pos_global-(numVolyTotalNivel0-1-tam_spongeInf)-0.5)*dy;
				spongeLayerPaso1(&(acum1.x), dist, dy*tam_spongeInf, h0_sponge);
			}
		}
		// Fin sponge layer
		d_datosVolumenesNivel0Sig_1[pos_datos] = acum1;
	}
}

// PASO 2

// El nuevo estado se escribe en d_datosVolumenesNivel0Sig_2
__global__ void obtenerEstadoYDeltaTVolumenesNivelGPU(double2 *d_datosVolumenes_1, double2 *d_datosVolumenes_2,
				double2 *d_datosVolumenes_3, double *d_anchoVolumenes, double *d_altoVolumenes, double2 *d_acumulador_1,
				double2 *d_acumulador_2, double *d_deltaTVolumenes, double2 *d_datosVolumenesNivel0Sig_2, int num_volx,
				int num_voly, double CFL, double delta_T, double *d_fricciones, double vmax, double hpos, double epsilon_h,
				double Hmin, int2 iniGlobalSubmalla, int ratio_acumulado, int inixSubmallaCluster, int iniySubmallaCluster,
				int tam_spongeSup, int tam_spongeInf, int tam_spongeIzq, int tam_spongeDer, double sea_level,
				int numVolxTotalNivel0, int numVolyTotalNivel0)
{
	double2 W1, W2, acum1, acum2;
	double area, paso;
	double val, mf0;
	int pos_x_hebra, pos_y_hebra;
	int pos, pos_datos;
	// Variables del sponge layer
	double dist, dx, dy;
	double h0_sponge, v0_sponge;
	int pos_global;

	pos_x_hebra = blockIdx.x*NUM_HEBRAS_ANCHO_EST + threadIdx.x;
	pos_y_hebra = blockIdx.y*NUM_HEBRAS_ALTO_EST + threadIdx.y;

	if ((pos_x_hebra < num_volx) && (pos_y_hebra < num_voly)) {
		pos = pos_y_hebra*num_volx + pos_x_hebra;
		area = d_datosVolumenes_3[pos_y_hebra+1].x;
		val = delta_T / area;

		// Contribución al delta T
		acum1 = d_acumulador_1[pos];
		paso = ((acum1.y < EPSILON) ? 1e30 : (2.0*CFL*area)/acum1.y);
		d_deltaTVolumenes[pos] = paso;

		// Actualizamos el estado
		pos_datos = (pos_y_hebra+2)*(num_volx+4) + pos_x_hebra+2;
		acum2 = d_acumulador_2[pos];
		W1 = d_datosVolumenes_1[pos_datos];
		W2 = d_datosVolumenes_2[pos_datos];
		acum2.x = W2.x + val*acum2.x;
		acum2.y = W2.y + val*acum2.y;
		// Inicio sponge layer
		h0_sponge = max(W1.y+Hmin+sea_level, 0.0);
		v0_sponge = 0.0;
		if (tam_spongeIzq > 0) {
			tam_spongeIzq *= ratio_acumulado;
			pos_global = iniGlobalSubmalla.x+inixSubmallaCluster+pos_x_hebra;
			if (pos_global < tam_spongeIzq) {
				dx = d_anchoVolumenes[pos_y_hebra];
				dist = (tam_spongeIzq-pos_global-0.5)*dx;
				spongeLayerPaso2(&(acum2.x), dist, dx*tam_spongeIzq, h0_sponge, v0_sponge);
			}
		}
		if (tam_spongeDer > 0) {
			tam_spongeDer *= ratio_acumulado;
			numVolxTotalNivel0 *= ratio_acumulado;
			pos_global = iniGlobalSubmalla.x+inixSubmallaCluster+pos_x_hebra;
			if (pos_global >= numVolxTotalNivel0-tam_spongeDer) {
				dx = d_anchoVolumenes[pos_y_hebra];
				dist = (pos_global-(numVolxTotalNivel0-1-tam_spongeDer)-0.5)*dx;
				spongeLayerPaso2(&(acum2.x), dist, dx*tam_spongeDer, h0_sponge, v0_sponge);
			}
		}
		if (tam_spongeSup > 0) {
			tam_spongeSup *= ratio_acumulado;
			pos_global = iniGlobalSubmalla.y+iniySubmallaCluster+pos_y_hebra;
			if (pos_global < tam_spongeSup) {
				dy = d_altoVolumenes[pos_y_hebra];
				dist = (tam_spongeSup-pos_global-0.5)*dy;
				spongeLayerPaso2(&(acum2.y), dist, dy*tam_spongeSup, h0_sponge, v0_sponge);
			}
		}
		if (tam_spongeInf > 0) {
			tam_spongeInf *= ratio_acumulado;
			numVolyTotalNivel0 *= ratio_acumulado;
			pos_global = iniGlobalSubmalla.y+iniySubmallaCluster+pos_y_hebra;
			if (pos_global >= numVolyTotalNivel0-tam_spongeInf) {
				dy = d_altoVolumenes[pos_y_hebra];
				dist = (pos_global-(numVolyTotalNivel0-1-tam_spongeInf)-0.5)*dy;
				spongeLayerPaso2(&(acum2.y), dist, dy*tam_spongeInf, h0_sponge, v0_sponge);
			}
		}
		// Fin sponge layer

		if (W1.x <= hpos) {
			mf0 = d_fricciones[pos_datos];
			filtroEstado(&W1, &acum2, vmax, delta_T, epsilon_h);
			disImplicita(W1, W2, &W1, &acum2, delta_T, mf0, epsilon_h);
		}

		d_datosVolumenesNivel0Sig_2[pos_datos] = acum2;
	}
}

__global__ void escribirVolumenesGuardadoGPU(double2 **d_datosVolumenesNivelGPU_1, double2 **d_datosVolumenesNivelGPU_2,
					double2 *d_datosVolumenesGuardado_1, double2 *d_datosVolumenesGuardado_2,
					int2 *d_posicionesVolumenesGuardado, int num_puntos_guardar, double epsilon_h)
{
	int pos_hebra;
	int2 pos;
	double2 W1, W2;
	double h;
	double maxheps, factor;

	pos_hebra = blockIdx.x*NUM_HEBRAS_PUNTOS + threadIdx.x;

	if (pos_hebra < num_puntos_guardar) {
		pos = d_posicionesVolumenesGuardado[pos_hebra];
		if (pos.x >= 0) {
			W1 = d_datosVolumenesNivelGPU_1[pos.x][pos.y];
			W2 = d_datosVolumenesNivelGPU_2[pos.x][pos.y];
			h = W1.x;
			if (h < epsilon_h) {
				maxheps = epsilon_h;  // maxheps = max(h,epsilon_h)
				factor = M_SQRT2*h / sqrt(h*h*h*h + maxheps*maxheps*maxheps*maxheps);
			}
			else {
				factor = 1.0/h;
			}
			W2.x = factor*W2.x;
			W2.y = factor*W2.y;
			d_datosVolumenesGuardado_1[pos_hebra] = W1;
			d_datosVolumenesGuardado_2[pos_hebra] = W2;
		}
	}
}

/**************************************/
/* Transferencias asíncronas GPU->CPU */
/**************************************/

void copiarVolumenesComAsincACPU(TDatosClusterCPU *datosClusterCPU, TDatosClusterGPU *datosClusterGPU, cudaStream_t streamMemcpy,
		int id_hebraX, int id_hebraY, bool ultima_hebraX, bool ultima_hebraY)
{
	int tam_pitch = (datosClusterCPU->numVolx+4)*sizeof(double2);
	int tam_pitch2 = 8*sizeof(double2);

	if (! ultima_hebraX) {
		// Volúmenes de comunicación derechos
		cudaMemcpy2DAsync(datosClusterCPU->datosVolumenesComClusterDer_2, tam_pitch2, datosClusterGPU->d_datosVolumenesComClusterDer_2,
			tam_pitch, 2*sizeof(double2), datosClusterCPU->numVoly, cudaMemcpyDeviceToHost, streamMemcpy);
	}
	if (id_hebraX != 0) {
		// Volúmenes de comunicación izquierdos
		cudaMemcpy2DAsync(datosClusterCPU->datosVolumenesComClusterIzq_2, tam_pitch2, datosClusterGPU->d_datosVolumenesComClusterIzq_2,
			tam_pitch, 2*sizeof(double2), datosClusterCPU->numVoly, cudaMemcpyDeviceToHost, streamMemcpy);
	}
	if (! ultima_hebraY) {
		// Volúmenes de comunicación inferiores
		cudaMemcpyAsync(datosClusterCPU->datosVolumenesComClusterInf_2, datosClusterGPU->d_datosVolumenesComClusterInf_2,
			2*tam_pitch, cudaMemcpyDeviceToHost, streamMemcpy);
	}
	if (id_hebraY != 0) {
		// Volúmenes de comunicación superiores
		cudaMemcpyAsync(datosClusterCPU->datosVolumenesComClusterSup_2, datosClusterGPU->d_datosVolumenesComClusterSup_2,
			2*tam_pitch, cudaMemcpyDeviceToHost, streamMemcpy);
	}
}

#endif
