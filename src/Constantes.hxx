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

#ifndef _CONSTANTES_H_
#define _CONSTANTES_H_

#include <iostream>
#include <iomanip>
#define _USE_MATH_DEFINES
#include <math.h>
#include <float.h>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

#define EPSILON           DBL_EPSILON
#define EARTH_RADIUS      6378136.6
#define MAX_LEVELS        4      // Maximum number of levels
#define MAX_GRIDS_LEVEL   200    // Maximum number of grids per level
#define MAX_FAULTS        5000   // Maximum number of Okada faults
#define DATA_FILE_FORMAT  1      // 1: grd files
#define GPUS_PER_NODE     2      // Number of GPUs per node
#define FILE_WRITING_MODE 1      // 1: synchronous, 2: asynchronous
#define SPONGE_SIZE       4      // Size of the sponge layer (>= 0)
#define SEA_LEVEL         0.0    // Sea level in meters. Used in sponge layer
#define DEFLATE_LEVEL     5      // Level of compression of the NetCDF files (0-9)

// Add or remove features
#define INGV              1      // 0: do not use gaussian nor triangular Okada nor Kajiura filter; 1: use gaussian, triangular Okada and Kajiura filter
#define USE_VAR_FRICTION  1      // 0: do not use variable friction; 1: use variable friction

// Algorithm to process the nested meshes
// 1: assign fluctuations of state values; 2: assign state values
#define NESTED_ALGORITHM  2

// Values of the initialization flag
#define SEA_SURFACE_FROM_FILE      0
#define OKADA_STANDARD             1
#define OKADA_STANDARD_FROM_FILE   2
#define OKADA_TRIANGULAR           3
#define OKADA_TRIANGULAR_FROM_FILE 4
#define DEFORMATION_FROM_FILE      5
#define GAUSSIAN                   6

// Values of the friction type flag
#define FIXED_FRICTION    0
#define VARIABLE_FRICTION 1

using namespace std;

// Punteros a datos de un cluster
typedef struct {
	// inix, iniy: Coordenadas x e y de la submalla donde empiezan los datos del cluster,
	// sin contar los volúmenes de comunicación de los clusters superior e izquierdo
	int inix, iniy;
	int numVolx, numVoly;
	int numVolumenes;
	int iniLeerX, numVolsLeerX;
	int iniLeerY, numVolsLeerY;

	// Punteros que apuntan al principio de los volúmenes de comunicación
	// izquierdos y derechos, respectivamente, del cluster
	double2 *datosVolumenesComClusterIzq_1, *datosVolumenesComClusterIzq_2;
	double2 *datosVolumenesComClusterDer_1, *datosVolumenesComClusterDer_2;
	// Punteros que apuntan al principio de los volúmenes de comunicación
	// superiores e inferiores, respectivamente, del cluster
	double2 *datosVolumenesComClusterSup_1, *datosVolumenesComClusterSup_2;
	double2 *datosVolumenesComClusterInf_1, *datosVolumenesComClusterInf_2;
	// Punteros que apuntan al principio de los volúmenes de comunicación
	// del cluster adyacente izquierdo y derecho, respectivamente
	double2 *datosVolumenesComOtroClusterIzq_1, *datosVolumenesComOtroClusterIzq_2;
	double2 *datosVolumenesComOtroClusterDer_1, *datosVolumenesComOtroClusterDer_2;
	// Punteros que apuntan al principio de los volúmenes de comunicación
	// del cluster adyacente superior e inferior, respectivamente
	double2 *datosVolumenesComOtroClusterSup_1, *datosVolumenesComOtroClusterSup_2;
	double2 *datosVolumenesComOtroClusterInf_1, *datosVolumenesComOtroClusterInf_2;
} TDatosClusterCPU;

typedef struct {
	double2 *d_datosVolumenesComClusterIzq_1, *d_datosVolumenesComClusterIzq_2;
	double2 *d_datosVolumenesComClusterDer_1, *d_datosVolumenesComClusterDer_2;
	double2 *d_datosVolumenesComClusterSup_1, *d_datosVolumenesComClusterSup_2;
	double2 *d_datosVolumenesComClusterInf_1, *d_datosVolumenesComClusterInf_2;
	double2 *d_datosVolumenesComOtroClusterIzq_1, *d_datosVolumenesComOtroClusterIzq_2;
	double2 *d_datosVolumenesComOtroClusterDer_1, *d_datosVolumenesComOtroClusterDer_2;
	double2 *d_datosVolumenesComOtroClusterSup_1, *d_datosVolumenesComOtroClusterSup_2;
	double2 *d_datosVolumenesComOtroClusterInf_1, *d_datosVolumenesComOtroClusterInf_2;
} TDatosClusterGPU;

// Tamaño de un bloque en el procesamiento de las aristas
#define NUM_HEBRAS_ANCHO_ARI 8
#define NUM_HEBRAS_ALTO_ARI  8
// Ancho de un bloque en el procesamiento de las aristas de comunicación (alto==2)
#define NUM_HEBRAS_ANCHO_ARI_COM 32
// Alto de un bloque en el procesamiento de las aristas de comunicación (ancho==2)
#define NUM_HEBRAS_ALTO_ARI_COM 32
// Tamaño de un bloque en el cálculo del nuevo estado y el delta_T
#define NUM_HEBRAS_ANCHO_EST 16
#define NUM_HEBRAS_ALTO_EST  16
// Tamaño de un bloque en el guardado de puntos
#define NUM_HEBRAS_PUNTOS    128

// Redondea a / b al mayor entero más cercano
#define iDivUp(a,b)  (((a)%(b) != 0) ? ((a)/(b) + 1) : ((a)/(b)))

// Redondea a / b al menor entero más cercano
#define iDivDown(a,b)  ((a)/(b))

// Alinea a al mayor entero múltiplo de b más cercano
#define iAlignUp(a,b)  (((a)%(b) != 0) ? ((a)-(a) % (b)+(b)) : (a))

// Alinea a al menor entero múltiplo de b más cercano
#define iAlignDown(a,b)  ((a)-(a) % (b))

typedef struct {
	double2 *areaYCosPhi;
	double *anchoVolumenes;
	double *altoVolumenes;
	double *longitud;
	double *latitud;
} tipoDatosSubmalla;

typedef struct {
	int eta;
	int eta_max;
	int velocidades;
	int modulo_velocidades;
	int modulo_velocidades_max;
	int modulo_caudales_max;
	int flujo_momento;
	int flujo_momento_max;
	int tiempos_llegada;
} VariablesGuardado;

#endif
